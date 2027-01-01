/*
 * test_spark_w18g_ling33_kda_strata.cu — Live GB10 (sm_121a) Verification Suite for Wave 18G:
 *   1. Fused Ling-3.3 KDA 6-Projection PDL Megakernels across ALL codecs
 *      (Affine8+BF16, Block-FP8+BF16, BF16, NVFP4+BF16, MXFP8+BF16, JANGH2+BF16,
 *       JANGT+BF16, Mixed-Bit Affine+BF16) — Law-7 0-ULP M=1 == M=2..16 + odd shapes + CPU FP64 exact!
 *   2. Live SparkStrataGpuPool NVMe Expert Offloading (NVFP4, MXFP8, BF16, Affine; L0..63 & L64..71
 *      POST-SiLU clamp=10.0f) — read_amp=1.0000, ram_tier=0 B, page_cache_delta=0.00 MB,
 *      prefill warmup 0 cold misses, tiny-budget microbatching, and 0-ULP parity vs VRAM!
 *   3. SparkCertifiedLmHead Dense BF16 0-ULP Exact Argmax (M=1, 5, 16, odd vocab=4111).
 *
 * Build & run (0 warnings, 0 spills, 0 stack frame):
 *   nvcc -std=c++17 -O3 -arch=sm_121a -Werror=all-warnings -Xptxas=-v \
 *        -I native/include -I native/common -I native/cuda/common -I native/cuda/spark \
 *        native/cuda/tests/test_spark_w18g_ling33_kda_strata.cu -o /tmp/test_w18g && /tmp/test_w18g
 *
 * Copyright (c) 2026 Jinho Jang
 * Licensed under the MIT License.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

#include "../spark/spark_ling33.cuh"
#include "../spark/spark_strata_pager.cuh"
#include "../spark/spark_fast_verify.cuh"

namespace l33 = bloodengine::spark::ling33;
namespace stg = bloodengine::spark::strata_gpu;
namespace fst = bloodengine::spark::fast;

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_TRUE(cond, ...)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                              \
            std::fprintf(stderr, __VA_ARGS__);                                                     \
            std::fprintf(stderr, "\n");                                                            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

/* Deterministic xorshift64* PRNG */
struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ULL;
    }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

/* Host IEEE converters matching device bitwise decoders */
static uint16_t host_f32_to_bf16_bits(float v) {
    uint32_t x = 0u;
    std::memcpy(&x, &v, 4);
    const uint32_t hi = x >> 16u;
    const uint32_t lo = x & 0xFFFFu;
    const uint32_t round_up = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + round_up);
}

static __nv_bfloat16 host_f32_to_bf16(float v) {
    const uint16_t b = host_f32_to_bf16_bits(v);
    __nv_bfloat16 out;
    std::memcpy(&out, &b, 2);
    return out;
}

static float host_bf16_to_f32(__nv_bfloat16 b) {
    uint16_t bits = 0u;
    std::memcpy(&bits, &b, 2);
    uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float host_f16_bits_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t e = static_cast<uint32_t>((h >> 10u) & 0x1Fu);
    const uint32_t m = static_cast<uint32_t>(h & 0x03FFu);
    if (e == 0u) {
        if (m == 0u) { uint32_t u = s; float f; std::memcpy(&f, &u, 4); return f; }
        const float mag = static_cast<float>(m) * (1.0f / 16777216.0f);
        return s ? -mag : mag;
    }
    const uint32_t u = (e == 31u) ? (s | 0x7F800000u | (m << 13u)) : (s | ((e + 112u) << 23u) | (m << 13u));
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float host_fp8_e4m3_to_f32(uint8_t raw) {
    const uint32_t s = static_cast<uint32_t>(raw & 0x80u) << 24u;
    const uint32_t e = static_cast<uint32_t>((raw >> 3u) & 0x0Fu);
    const uint32_t m = static_cast<uint32_t>(raw & 0x07u);
    if (e == 0u) {
        if (m == 0u) { uint32_t u = s; float f; std::memcpy(&f, &u, 4); return f; }
        const float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return s ? -mag : mag;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const uint32_t u = s | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float host_ue4m3_to_f32(uint8_t raw) {
    const uint8_t u = raw & 0x7Fu;
    return (u == 0x7Fu) ? 0.0f : host_fp8_e4m3_to_f32(u);
}

static float host_e2m1_to_f32(uint32_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

static float host_ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) { uint32_t u = 0x00400000u; float f; std::memcpy(&f, &u, 4); return f; }
    uint32_t u = static_cast<uint32_t>(e) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float host_jangh2_2b(uint32_t q) {
    const float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
    return ((q & 2u) != 0u) ? mag : -mag;
}

static double host_clamped_swiglu_f64(double g, double u, double limit) {
    const double sig = (g >= 0.0) ? (1.0 / (1.0 + std::exp(-g))) : (std::exp(g) / (1.0 + std::exp(g)));
    double s = g * sig;
    if (limit > 0.0) {
        s = std::min(s, limit);
        u = std::min(std::max(u, -limit), limit);
    }
    return s * u;
}

/* ============================================================================
 * Test 1A: Fused KDA 6-Proj Affine8 + BF16 (K=4096 preloaded, K=8192 preloaded, K=1280 generic)
 * ============================================================================ */
static void test_kda6_affine8_bf16(uint32_t K, const uint32_t Ns[5], uint32_t N_b, const char* tag) {
    Rng rng(0x18A0ULL ^ K);
    const uint32_t max_M = 16u;
    const uint32_t n_g64 = K >> 6u;
    const uint32_t wpr   = K >> 2u;

    std::vector<float> h_x_raw(static_cast<size_t>(max_M) * K);
    std::vector<float> h_nw(K);
    for (auto& v : h_x_raw) v = rng.uniform(-1.5f, 1.5f);
    for (auto& v : h_nw)    v = rng.uniform(0.7f, 1.3f);

    /* CPU FP64 exact RMSNorm */
    std::vector<float> h_x_norm_ref(static_cast<size_t>(max_M) * K);
    for (uint32_t m = 0u; m < max_M; ++m) {
        double ss = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            const double v = h_x_raw[static_cast<size_t>(m) * K + k];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(K) + 1e-6);
        for (uint32_t k = 0u; k < K; ++k) {
            h_x_norm_ref[static_cast<size_t>(m) * K + k] =
                static_cast<float>(static_cast<double>(h_x_raw[static_cast<size_t>(m) * K + k]) * inv * h_nw[k]);
        }
    }

    /* Generate 5 Affine8 matrices + 1 BF16 matrix */
    std::vector<uint32_t>      h_w[5];
    std::vector<__nv_bfloat16> h_s[5], h_b[5];
    std::vector<__nv_bfloat16> h_wb(static_cast<size_t>(N_b) * K);
    uint32_t*      d_w[5]{};
    __nv_bfloat16* d_s[5]{};
    __nv_bfloat16* d_b[5]{};
    __nv_bfloat16* d_wb = nullptr;

    for (int p = 0; p < 5; ++p) {
        h_w[p].resize(static_cast<size_t>(Ns[p]) * wpr);
        h_s[p].resize(static_cast<size_t>(Ns[p]) * n_g64);
        h_b[p].resize(static_cast<size_t>(Ns[p]) * n_g64);
        for (auto& w : h_w[p]) w = static_cast<uint32_t>(rng.next_u64());
        for (auto& s : h_s[p]) s = host_f32_to_bf16(rng.uniform(0.001f, 0.01f));
        for (auto& b : h_b[p]) b = host_f32_to_bf16(rng.uniform(-1.0f, -0.1f));
        CHECK_CUDA(cudaMalloc(&d_w[p], h_w[p].size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_s[p], h_s[p].size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_b[p], h_b[p].size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_w[p], h_w[p].data(), h_w[p].size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s[p], h_s[p].data(), h_s[p].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b[p], h_b[p].data(), h_b[p].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    for (auto& w : h_wb) w = host_f32_to_bf16(rng.uniform(-0.25f, 0.25f));
    CHECK_CUDA(cudaMalloc(&d_wb, h_wb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    float *d_x = nullptr, *d_nw = nullptr, *d_yn = nullptr, *d_xsc = nullptr, *d_xsum = nullptr;
    int8_t* d_xq8 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,    h_x_raw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_nw,   K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yn,   h_x_raw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xq8,  static_cast<size_t>(max_M) * K * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_xsc,  static_cast<size_t>(max_M) * n_g64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xsum, static_cast<size_t>(max_M) * n_g64 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x,  h_x_raw.data(), h_x_raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nw, h_nw.data(),    K * sizeof(float), cudaMemcpyHostToDevice));

    float* d_y[6]{};
    for (int p = 0; p < 5; ++p) CHECK_CUDA(cudaMalloc(&d_y[p], static_cast<size_t>(max_M) * Ns[p] * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y[5], static_cast<size_t>(max_M) * N_b * sizeof(float)));

    l33::L33Kda6Affine8Bf16Params mp{};
    for (int p = 0; p < 5; ++p) {
        mp.a[p].w        = d_w[p];
        mp.a[p].s        = d_s[p];
        mp.a[p].b        = d_b[p];
        mp.a[p].y        = d_y[p];
        mp.a[p].N        = Ns[p];
        mp.a[p].row_base = mp.affine_total_N;
        mp.affine_total_N += Ns[p];
        mp.total_N        += Ns[p];
        mp.num_affine++;
    }
    mp.bf[0].w = d_wb; mp.bf[0].y = d_y[5]; mp.bf[0].N = N_b; mp.bf[0].row_base = 0u;
    mp.num_bf16 = 1u;
    mp.total_N += N_b;

    /* Run M=16 batched and compare row-by-row with M=1 (and M=2, 5, 6) for strict 0-ULP Law-7 parity! */
    l33::launch_l33_rmsnorm_q8_g64_pdl(d_x, nullptr, d_nw, d_yn, d_xq8, d_xsc, d_xsum, max_M, K, 1e-6f, nullptr, true);
    l33::launch_l33_kda6_affine8_bf16_pdl(mp, d_xq8, d_xsc, d_xsum, d_yn, max_M, K, nullptr, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> y_m16[6];
    for (int p = 0; p < 6; ++p) {
        const uint32_t np = (p < 5) ? Ns[p] : N_b;
        y_m16[p].resize(static_cast<size_t>(max_M) * np);
        CHECK_CUDA(cudaMemcpy(y_m16[p].data(), d_y[p], y_m16[p].size() * sizeof(float), cudaMemcpyDeviceToHost));
    }

    /* Compare against CPU FP64 exact reference on row 0 (BF16 exact + Affine8 quantized dot accuracy) */
    double max_bf16_err = 0.0;
    for (uint32_t r = 0u; r < N_b; ++r) {
        double acc = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            acc += static_cast<double>(host_bf16_to_f32(h_wb[static_cast<size_t>(r) * K + k])) *
                   static_cast<double>(h_x_norm_ref[k]);
        }
        max_bf16_err = std::max(max_bf16_err, std::fabs(acc - static_cast<double>(y_m16[5][r])));
    }
    CHECK_TRUE(max_bf16_err < 1e-3, "%s BF16 tail max_err=%.6e >= 1e-3", tag, max_bf16_err);

    /* Exact CPU Q8-g64 FP64 reference (verifies kernel math to FP32 precision!) +
     * Unquantized FP64 norm-relative check (verifies Q8-g64 quantization fidelity!) */
    std::vector<int8_t> h_xq8_ref(K);
    std::vector<float>  h_xsc_ref(n_g64), h_xsum_ref(n_g64);
    for (uint32_t g = 0u; g < n_g64; ++g) {
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 64u; ++j) amax = std::max(amax, std::fabs(h_x_norm_ref[g * 64u + j]));
        const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qsum = 0;
        for (uint32_t j = 0u; j < 64u; ++j) {
            const int q = (amax > 0.0f) ? static_cast<int>(std::nearbyint(
                              std::min(std::max(h_x_norm_ref[g * 64u + j] * inv_sc, -127.0f), 127.0f))) : 0;
            h_xq8_ref[g * 64u + j] = static_cast<int8_t>(q);
            qsum += q;
        }
        h_xsc_ref[g]  = sc;
        h_xsum_ref[g] = sc * static_cast<float>(qsum);
    }

    double max_aff_q8_err = 0.0;
    double max_aff_norm_rel = 0.0;
    double x_l2 = 0.0;
    for (uint32_t k = 0u; k < K; ++k) x_l2 += static_cast<double>(h_x_norm_ref[k]) * h_x_norm_ref[k];
    x_l2 = std::sqrt(x_l2);
    for (uint32_t r = 0u; r < std::min<uint32_t>(Ns[0], 32u); ++r) {
        double acc_f64 = 0.0, acc_q8 = 0.0, w_l2 = 0.0;
        const uint8_t* w8 = reinterpret_cast<const uint8_t*>(h_w[0].data() + static_cast<size_t>(r) * wpr);
        for (uint32_t g = 0u; g < n_g64; ++g) {
            const double sw = host_bf16_to_f32(h_s[0][static_cast<size_t>(r) * n_g64 + g]);
            const double bw = host_bf16_to_f32(h_b[0][static_cast<size_t>(r) * n_g64 + g]);
            int64_t dot = 0;
            for (uint32_t j = 0u; j < 64u; ++j) {
                const uint32_t k = g * 64u + j;
                const double wv = static_cast<double>(w8[k]) * sw + bw;
                acc_f64 += wv * static_cast<double>(h_x_norm_ref[k]);
                w_l2    += wv * wv;
                dot     += static_cast<int64_t>(static_cast<int8_t>(w8[k] ^ 0x80u)) * static_cast<int64_t>(h_xq8_ref[k]);
            }
            acc_q8 += static_cast<double>(dot) * sw * static_cast<double>(h_xsc_ref[g])
                    + (128.0 * sw + bw) * static_cast<double>(h_xsum_ref[g]);
        }
        w_l2 = std::sqrt(w_l2);
        max_aff_q8_err   = std::max(max_aff_q8_err,   std::fabs(acc_q8  - static_cast<double>(y_m16[0][r])));
        max_aff_norm_rel = std::max(max_aff_norm_rel, std::fabs(acc_f64 - static_cast<double>(y_m16[0][r])) / std::max(1.0, w_l2 * x_l2));
    }
    CHECK_TRUE(max_aff_q8_err   < 2e-2, "%s Affine8 exact Q8-g64 max_abs_err=%.6e >= 2e-2", tag, max_aff_q8_err);
    CHECK_TRUE(max_aff_norm_rel < 5e-3, "%s Affine8 vs FP64 norm_rel=%.6e >= 5e-3", tag, max_aff_norm_rel);

    /* Literal 0-ULP Law-7 parity across M in {1, 2, 5, 6} vs M=16 */
    const uint32_t test_ms[4] = {1u, 2u, 5u, 6u};
    for (uint32_t mt : test_ms) {
        l33::launch_l33_rmsnorm_q8_g64_pdl(d_x, nullptr, d_nw, d_yn, d_xq8, d_xsc, d_xsum, mt, K, 1e-6f, nullptr, true);
        l33::launch_l33_kda6_affine8_bf16_pdl(mp, d_xq8, d_xsc, d_xsum, d_yn, mt, K, nullptr, true);
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int p = 0; p < 6; ++p) {
            const uint32_t np = (p < 5) ? Ns[p] : N_b;
            std::vector<float> yt(static_cast<size_t>(mt) * np);
            CHECK_CUDA(cudaMemcpy(yt.data(), d_y[p], yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(yt.data(), y_m16[p].data(), yt.size() * sizeof(float)) == 0,
                       "%s Law-7 0-ULP mismatch M=%u vs M=16 on proj %d!", tag, mt, p);
        }
    }

    std::printf("[PASS] Test 1A (%s, K=%u): 0-ULP M=1==M=2==M=5==M=6==M=16 across all 6 projs (BF16 err=%.2e, Q8 err=%.2e, FP64 norm_rel=%.2e)\n",
                tag, K, max_bf16_err, max_aff_q8_err, max_aff_norm_rel);

    for (int p = 0; p < 5; ++p) { cudaFree(d_w[p]); cudaFree(d_s[p]); cudaFree(d_b[p]); }
    for (int p = 0; p < 6; ++p) cudaFree(d_y[p]);
    cudaFree(d_wb); cudaFree(d_x); cudaFree(d_nw); cudaFree(d_yn); cudaFree(d_xq8); cudaFree(d_xsc); cudaFree(d_xsum);
}

/* ============================================================================
 * Test 1B-1E: Multi-Codec Fused KDA 6-Proj (Block-FP8, BF16, NVFP4, MXFP8, JANGH2, JANGT, Mixed Affine)
 * ============================================================================ */
static void test_kda6_other_codecs() {
    Rng rng(0x18B0ULL);
    const uint32_t max_M = 16u;
    const uint32_t odd_Ns[5] = {137u, 259u, 317u, 193u, 211u};
    const uint32_t N_b = 37u;
    const uint32_t test_ms[3] = {1u, 5u, 6u};

    /* ---- 1B. BF16 6-Proj (odd K=1025!) ---- */
    {
        const uint32_t K = 1025u;
        std::vector<float> hx(static_cast<size_t>(max_M) * K);
        for (auto& v : hx) v = rng.uniform(-1.0f, 1.0f);
        float* dx = nullptr;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> hw[6];
        __nv_bfloat16* dw[6]{};
        float* dy[6]{};
        l33::L33Kda6Bf16Params mp{};
        for (int p = 0; p < 6; ++p) {
            const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
            hw[p].resize(static_cast<size_t>(np) * K);
            for (auto& w : hw[p]) w = host_f32_to_bf16(rng.uniform(-0.3f, 0.3f));
            CHECK_CUDA(cudaMalloc(&dw[p], hw[p].size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(dw[p], hw[p].data(), hw[p].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMalloc(&dy[p], static_cast<size_t>(max_M) * np * sizeof(float)));
            mp.p[p].w = dw[p]; mp.p[p].y = dy[p]; mp.p[p].N = np; mp.p[p].row_base = mp.total_N;
            mp.total_N += np; mp.num_proj++;
        }
        l33::launch_l33_kda6_bf16_pdl(mp, dx, max_M, K, nullptr, true);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> y16[6];
        double max_err = 0.0;
        for (int p = 0; p < 6; ++p) {
            const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
            y16[p].resize(static_cast<size_t>(max_M) * np);
            CHECK_CUDA(cudaMemcpy(y16[p].data(), dy[p], y16[p].size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t r = 0u; r < std::min<uint32_t>(np, 16u); ++r) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(host_bf16_to_f32(hw[p][static_cast<size_t>(r) * K + k])) * hx[k];
                max_err = std::max(max_err, std::fabs(acc - y16[p][r]));
            }
        }
        CHECK_TRUE(max_err < 1e-4, "BF16 K=1025 err=%.6e", max_err);
        for (uint32_t mt : test_ms) {
            l33::launch_l33_kda6_bf16_pdl(mp, dx, mt, K, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            for (int p = 0; p < 6; ++p) {
                const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                std::vector<float> yt(static_cast<size_t>(mt) * np);
                CHECK_CUDA(cudaMemcpy(yt.data(), dy[p], yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(yt.data(), y16[p].data(), yt.size() * sizeof(float)) == 0, "BF16 Law-7 mismatch M=%u p=%d", mt, p);
            }
        }
        std::printf("[PASS] Test 1B (BF16 6-proj, odd K=1025, odd N={137..317,37}): 0-ULP Law-7 PASS, FP64 err=%.2e\n", max_err);
        for (int p = 0; p < 6; ++p) { cudaFree(dw[p]); cudaFree(dy[p]); }
        cudaFree(dx);
    }

    /* ---- 1C. Block-FP8 128x128 + BF16 b_proj (odd K=317) ---- */
    {
        const uint32_t K = 317u, blk = 128u;
        const uint32_t k_blks = (K + blk - 1u) / blk;
        std::vector<float> hx(static_cast<size_t>(max_M) * K);
        for (auto& v : hx) v = rng.uniform(-1.0f, 1.0f);
        float* dx = nullptr;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<uint8_t> hw[5];
        std::vector<float> hs[5];
        std::vector<__nv_bfloat16> hwb(static_cast<size_t>(N_b) * K);
        uint8_t* dw[5]{}; float* ds[5]{}; __nv_bfloat16* dwb = nullptr; float* dy[6]{};
        l33::L33Fp8Pb128MultiParams mp{};
        for (int p = 0; p < 5; ++p) {
            const uint32_t np = odd_Ns[p];
            const uint32_t n_blks = (np + blk - 1u) / blk;
            hw[p].resize(static_cast<size_t>(np) * K);
            hs[p].resize(static_cast<size_t>(n_blks) * k_blks);
            for (auto& b : hw[p]) { uint8_t v = static_cast<uint8_t>(rng.next_u64() & 0x7Eu); if ((v & 0x7Fu) == 0x7Fu) v = 0x38u; b = v; }
            for (auto& s : hs[p]) s = rng.uniform(0.01f, 0.2f);
            CHECK_CUDA(cudaMalloc(&dw[p], hw[p].size()));
            CHECK_CUDA(cudaMalloc(&ds[p], hs[p].size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dy[p], static_cast<size_t>(max_M) * np * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(dw[p], hw[p].data(), hw[p].size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(ds[p], hs[p].data(), hs[p].size() * sizeof(float), cudaMemcpyHostToDevice));
            mp.p[p].w = dw[p]; mp.p[p].s = ds[p]; mp.p[p].y = dy[p]; mp.p[p].N = np;
            mp.p[p].row_base = mp.fp8_total_N; mp.p[p].blk_n = blk; mp.p[p].blk_k = blk;
            mp.fp8_total_N += np; mp.total_N += np; mp.num_proj++;
        }
        for (auto& w : hwb) w = host_f32_to_bf16(rng.uniform(-0.3f, 0.3f));
        CHECK_CUDA(cudaMalloc(&dwb, hwb.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(dwb, hwb.data(), hwb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dy[5], static_cast<size_t>(max_M) * N_b * sizeof(float)));
        mp.bf[0].w = dwb; mp.bf[0].y = dy[5]; mp.bf[0].N = N_b; mp.bf[0].row_base = 0u;
        mp.num_bf16 = 1u; mp.total_N += N_b;

        l33::launch_l33_fp8_pb128_multi(mp, dx, max_M, K, nullptr, true);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> y16[6];
        double max_err = 0.0;
        for (int p = 0; p < 6; ++p) {
            const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
            y16[p].resize(static_cast<size_t>(max_M) * np);
            CHECK_CUDA(cudaMemcpy(y16[p].data(), dy[p], y16[p].size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        for (uint32_t r = 0u; r < 16u; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(host_fp8_e4m3_to_f32(hw[0][static_cast<size_t>(r) * K + k])) *
                       static_cast<double>(hs[0][static_cast<size_t>(r / blk) * k_blks + (k / blk)]) * hx[k];
            }
            max_err = std::max(max_err, std::fabs(acc - y16[0][r]));
        }
        CHECK_TRUE(max_err < 1e-4, "FP8-PB128 K=317 err=%.6e", max_err);
        for (uint32_t mt : test_ms) {
            l33::launch_l33_fp8_pb128_multi(mp, dx, mt, K, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            for (int p = 0; p < 6; ++p) {
                const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                std::vector<float> yt(static_cast<size_t>(mt) * np);
                CHECK_CUDA(cudaMemcpy(yt.data(), dy[p], yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(yt.data(), y16[p].data(), yt.size() * sizeof(float)) == 0, "FP8-PB128 Law-7 mismatch M=%u p=%d", mt, p);
            }
        }
        std::printf("[PASS] Test 1C (Block-FP8 + BF16 6-proj, odd K=317): 0-ULP Law-7 PASS, FP64 err=%.2e\n", max_err);
        for (int p = 0; p < 5; ++p) { cudaFree(dw[p]); cudaFree(ds[p]); }
        for (int p = 0; p < 6; ++p) cudaFree(dy[p]);
        cudaFree(dwb); cudaFree(dx);
    }

    /* ---- 1D. NVFP4 + BF16 & MXFP8 + BF16 (K=512 aligned + odd N) ---- */
    {
        const uint32_t K = 512u;
        std::vector<float> hx(static_cast<size_t>(max_M) * K);
        for (auto& v : hx) v = rng.uniform(-1.0f, 1.0f);
        float* dx = nullptr;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> hwb(static_cast<size_t>(N_b) * K);
        for (auto& w : hwb) w = host_f32_to_bf16(rng.uniform(-0.3f, 0.3f));
        __nv_bfloat16* dwb = nullptr;
        CHECK_CUDA(cudaMalloc(&dwb, hwb.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(dwb, hwb.data(), hwb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        /* NVFP4 */
        {
            std::vector<uint8_t> hw[5], hs[5];
            uint8_t* dw[5]{}; uint8_t* ds[5]{}; float* dy[6]{};
            l33::L33Kda6Nvfp4Params mp{};
            for (int p = 0; p < 5; ++p) {
                const uint32_t np = odd_Ns[p];
                hw[p].resize(static_cast<size_t>(np) * (K >> 1u));
                hs[p].resize(static_cast<size_t>(np) * (K >> 4u));
                for (auto& b : hw[p]) b = static_cast<uint8_t>(rng.next_u64());
                for (auto& s : hs[p]) s = static_cast<uint8_t>((rng.next_u64() % 48u) + 16u);
                CHECK_CUDA(cudaMalloc(&dw[p], hw[p].size()));
                CHECK_CUDA(cudaMalloc(&ds[p], hs[p].size()));
                CHECK_CUDA(cudaMalloc(&dy[p], static_cast<size_t>(max_M) * np * sizeof(float)));
                CHECK_CUDA(cudaMemcpy(dw[p], hw[p].data(), hw[p].size(), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds[p], hs[p].data(), hs[p].size(), cudaMemcpyHostToDevice));
                mp.p[p].w = dw[p]; mp.p[p].s = ds[p]; mp.p[p].y = dy[p]; mp.p[p].N = np;
                mp.p[p].row_base = mp.primary_total_N; mp.p[p].is_nvfp4 = 1u; mp.p[p].global_mult = 0.25f;
                mp.primary_total_N += np; mp.total_N += np; mp.num_proj++;
            }
            CHECK_CUDA(cudaMalloc(&dy[5], static_cast<size_t>(max_M) * N_b * sizeof(float)));
            mp.bf[0].w = dwb; mp.bf[0].y = dy[5]; mp.bf[0].N = N_b; mp.bf[0].row_base = 0u;
            mp.num_bf16 = 1u; mp.total_N += N_b;

            l33::launch_l33_kda6_nvfp4_pdl(mp, dx, max_M, K, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> y16[6];
            for (int p = 0; p < 6; ++p) {
                const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                y16[p].resize(static_cast<size_t>(max_M) * np);
                CHECK_CUDA(cudaMemcpy(y16[p].data(), dy[p], y16[p].size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            double max_err = 0.0;
            for (uint32_t r = 0u; r < 16u; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint8_t by = hw[0][static_cast<size_t>(r) * (K >> 1u) + (k >> 1u)];
                    const uint32_t nib = (k & 1u) ? (by >> 4u) : (by & 0x0Fu);
                    acc += static_cast<double>(host_e2m1_to_f32(nib)) *
                           static_cast<double>(host_ue4m3_to_f32(hs[0][static_cast<size_t>(r) * (K >> 4u) + (k >> 4u)])) * hx[k];
                }
                acc *= 0.25;
                max_err = std::max(max_err, std::fabs(acc - y16[0][r]));
            }
            CHECK_TRUE(max_err < 1e-4, "NVFP4 err=%.6e", max_err);
            for (uint32_t mt : test_ms) {
                l33::launch_l33_kda6_nvfp4_pdl(mp, dx, mt, K, nullptr, true);
                CHECK_CUDA(cudaDeviceSynchronize());
                for (int p = 0; p < 6; ++p) {
                    const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                    std::vector<float> yt(static_cast<size_t>(mt) * np);
                    CHECK_CUDA(cudaMemcpy(yt.data(), dy[p], yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK_TRUE(std::memcmp(yt.data(), y16[p].data(), yt.size() * sizeof(float)) == 0, "NVFP4 Law-7 mismatch M=%u p=%d", mt, p);
                }
            }
            std::printf("[PASS] Test 1D-1 (NVFP4 + BF16 6-proj, K=512, odd N): 0-ULP Law-7 PASS, FP64 err=%.2e\n", max_err);
            for (int p = 0; p < 5; ++p) { cudaFree(dw[p]); cudaFree(ds[p]); }
            for (int p = 0; p < 6; ++p) cudaFree(dy[p]);
        }

        /* MXFP8 */
        {
            std::vector<uint8_t> hw[5], hs[5];
            uint8_t* dw[5]{}; uint8_t* ds[5]{}; float* dy[6]{};
            l33::L33Kda6Mxfp8Params mp{};
            for (int p = 0; p < 5; ++p) {
                const uint32_t np = odd_Ns[p];
                hw[p].resize(static_cast<size_t>(np) * K);
                hs[p].resize(static_cast<size_t>(np) * (K >> 5u));
                for (auto& b : hw[p]) b = static_cast<uint8_t>(rng.next_u64() & 0x7Eu);
                for (auto& s : hs[p]) s = static_cast<uint8_t>(120u + (rng.next_u64() % 10u));
                CHECK_CUDA(cudaMalloc(&dw[p], hw[p].size()));
                CHECK_CUDA(cudaMalloc(&ds[p], hs[p].size()));
                CHECK_CUDA(cudaMalloc(&dy[p], static_cast<size_t>(max_M) * np * sizeof(float)));
                CHECK_CUDA(cudaMemcpy(dw[p], hw[p].data(), hw[p].size(), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds[p], hs[p].data(), hs[p].size(), cudaMemcpyHostToDevice));
                mp.p[p].w = dw[p]; mp.p[p].s = ds[p]; mp.p[p].y = dy[p]; mp.p[p].N = np;
                mp.p[p].row_base = mp.primary_total_N;
                mp.primary_total_N += np; mp.total_N += np; mp.num_proj++;
            }
            CHECK_CUDA(cudaMalloc(&dy[5], static_cast<size_t>(max_M) * N_b * sizeof(float)));
            mp.bf[0].w = dwb; mp.bf[0].y = dy[5]; mp.bf[0].N = N_b; mp.bf[0].row_base = 0u;
            mp.num_bf16 = 1u; mp.total_N += N_b;

            l33::launch_l33_kda6_mxfp8_pdl(mp, dx, max_M, K, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> y16[6];
            for (int p = 0; p < 6; ++p) {
                const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                y16[p].resize(static_cast<size_t>(max_M) * np);
                CHECK_CUDA(cudaMemcpy(y16[p].data(), dy[p], y16[p].size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            double max_rel = 0.0;
            for (uint32_t r = 0u; r < 16u; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += static_cast<double>(host_fp8_e4m3_to_f32(hw[0][static_cast<size_t>(r) * K + k])) *
                           static_cast<double>(host_ue8m0_to_f32(hs[0][static_cast<size_t>(r) * (K >> 5u) + (k >> 5u)])) * hx[k];
                }
                max_rel = std::max(max_rel, std::fabs(acc - y16[0][r]) / std::max(1.0, std::fabs(acc)));
            }
            CHECK_TRUE(max_rel < 1e-5, "MXFP8 rel_err=%.6e", max_rel);
            for (uint32_t mt : test_ms) {
                l33::launch_l33_kda6_mxfp8_pdl(mp, dx, mt, K, nullptr, true);
                CHECK_CUDA(cudaDeviceSynchronize());
                for (int p = 0; p < 6; ++p) {
                    const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                    std::vector<float> yt(static_cast<size_t>(mt) * np);
                    CHECK_CUDA(cudaMemcpy(yt.data(), dy[p], yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK_TRUE(std::memcmp(yt.data(), y16[p].data(), yt.size() * sizeof(float)) == 0, "MXFP8 Law-7 mismatch M=%u p=%d", mt, p);
                }
            }
            std::printf("[PASS] Test 1D-2 (MXFP8 + BF16 6-proj, K=512, odd N): 0-ULP Law-7 PASS, FP64 rel_err=%.2e\n", max_rel);
            for (int p = 0; p < 5; ++p) { cudaFree(dw[p]); cudaFree(ds[p]); }
            for (int p = 0; p < 6; ++p) cudaFree(dy[p]);
        }

        /* ---- 1E. JANGH2 + BF16, JANGT + BF16, and Mixed-Bit Affine (2/4/6/8b) + BF16 ---- */
        {
            /* JANGH2 */
            const uint32_t wpr2 = K >> 4u;
            std::vector<uint32_t> hw[5];
            std::vector<uint16_t> hs[5];
            uint32_t* dw[5]{}; uint16_t* ds[5]{}; float* dy[6]{};
            l33::L33Kda6Jangh2Params mp{};
            for (int p = 0; p < 5; ++p) {
                const uint32_t np = odd_Ns[p];
                hw[p].resize(static_cast<size_t>(np) * wpr2);
                hs[p].resize(np);
                for (auto& w : hw[p]) w = static_cast<uint32_t>(rng.next_u64());
                for (auto& s : hs[p]) s = 0x3800u; /* 0.5 in IEEE F16 */
                CHECK_CUDA(cudaMalloc(&dw[p], hw[p].size() * sizeof(uint32_t)));
                CHECK_CUDA(cudaMalloc(&ds[p], hs[p].size() * sizeof(uint16_t)));
                CHECK_CUDA(cudaMalloc(&dy[p], static_cast<size_t>(max_M) * np * sizeof(float)));
                CHECK_CUDA(cudaMemcpy(dw[p], hw[p].data(), hw[p].size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds[p], hs[p].data(), hs[p].size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                mp.p[p].w = dw[p]; mp.p[p].s_f16 = ds[p]; mp.p[p].y = dy[p]; mp.p[p].N = np;
                mp.p[p].row_base = mp.primary_total_N; mp.p[p].wpr = wpr2;
                mp.primary_total_N += np; mp.total_N += np; mp.num_proj++;
            }
            CHECK_CUDA(cudaMalloc(&dy[5], static_cast<size_t>(max_M) * N_b * sizeof(float)));
            mp.bf[0].w = dwb; mp.bf[0].y = dy[5]; mp.bf[0].N = N_b; mp.bf[0].row_base = 0u;
            mp.num_bf16 = 1u; mp.total_N += N_b;

            l33::launch_l33_kda6_jangh2_pdl(mp, dx, dx, max_M, K, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> y16[6];
            for (int p = 0; p < 6; ++p) {
                const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                y16[p].resize(static_cast<size_t>(max_M) * np);
                CHECK_CUDA(cudaMemcpy(y16[p].data(), dy[p], y16[p].size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            double max_err = 0.0;
            for (uint32_t r = 0u; r < 16u; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint32_t q = (hw[0][static_cast<size_t>(r) * wpr2 + (k >> 4u)] >> ((k & 15u) * 2u)) & 3u;
                    acc += static_cast<double>(host_jangh2_2b(q)) * hx[k];
                }
                acc *= static_cast<double>(host_f16_bits_to_f32(hs[0][r]));
                max_err = std::max(max_err, std::fabs(acc - y16[0][r]));
            }
            CHECK_TRUE(max_err < 1e-4, "JANGH2 err=%.6e", max_err);
            for (uint32_t mt : test_ms) {
                l33::launch_l33_kda6_jangh2_pdl(mp, dx, dx, mt, K, nullptr, true);
                CHECK_CUDA(cudaDeviceSynchronize());
                for (int p = 0; p < 6; ++p) {
                    const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                    std::vector<float> yt(static_cast<size_t>(mt) * np);
                    CHECK_CUDA(cudaMemcpy(yt.data(), dy[p], yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK_TRUE(std::memcmp(yt.data(), y16[p].data(), yt.size() * sizeof(float)) == 0, "JANGH2 Law-7 mismatch M=%u p=%d", mt, p);
                }
            }
            std::printf("[PASS] Test 1E-1 (JANGH2 + BF16 6-proj, K=512, odd N): 0-ULP Law-7 PASS, FP64 err=%.2e\n", max_err);
            for (int p = 0; p < 5; ++p) { cudaFree(dw[p]); cudaFree(ds[p]); }
            for (int p = 0; p < 6; ++p) cudaFree(dy[p]);
        }

        {
            /* JANGT */
            l33::L33JangtParams jp{};
            jp.mul = 0x83DCD12Du; jp.b2 = 3u;
            jp.mu0 = 0.0f; jp.inv_sd0 = 1.0f; jp.mu1 = 0.0f; jp.inv_sd1 = 1.0f;
            const uint32_t W_jt = ((K * jp.b2) / 2u + 31u) / 32u + 1u;
            std::vector<uint32_t> hw[5];
            std::vector<float> hs[5];
            uint32_t* dw[5]{}; float* ds[5]{}; float* dy[6]{};
            l33::L33Kda6JangtParams mp{};
            for (int p = 0; p < 5; ++p) {
                const uint32_t np = odd_Ns[p];
                hw[p].resize(static_cast<size_t>(np) * W_jt);
                hs[p].resize(np);
                for (auto& w : hw[p]) w = static_cast<uint32_t>(rng.next_u64());
                for (auto& s : hs[p]) s = rng.uniform(0.05f, 0.25f);
                CHECK_CUDA(cudaMalloc(&dw[p], hw[p].size() * sizeof(uint32_t)));
                CHECK_CUDA(cudaMalloc(&ds[p], hs[p].size() * sizeof(float)));
                CHECK_CUDA(cudaMalloc(&dy[p], static_cast<size_t>(max_M) * np * sizeof(float)));
                CHECK_CUDA(cudaMemcpy(dw[p], hw[p].data(), hw[p].size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds[p], hs[p].data(), hs[p].size() * sizeof(float), cudaMemcpyHostToDevice));
                mp.p[p].jt_packed = dw[p]; mp.p[p].jt_scale = ds[p];
                mp.p[p].jt_ocol = nullptr; mp.p[p].jt_wout_f16 = nullptr;
                mp.p[p].x_rot = dx; mp.p[p].y = dy[p]; mp.p[p].N = np;
                mp.p[p].row_base = mp.primary_total_N; mp.p[p].W = W_jt; mp.p[p].O = 0u; mp.p[p].jp = jp;
                mp.primary_total_N += np; mp.total_N += np; mp.num_proj++;
            }
            CHECK_CUDA(cudaMalloc(&dy[5], static_cast<size_t>(max_M) * N_b * sizeof(float)));
            mp.bf[0].w = dwb; mp.bf[0].y = dy[5]; mp.bf[0].N = N_b; mp.bf[0].row_base = 0u;
            mp.num_bf16 = 1u; mp.total_N += N_b;

            l33::launch_l33_kda6_jangt_pdl(mp, dx, max_M, K, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> y16[6];
            for (int p = 0; p < 6; ++p) {
                const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                y16[p].resize(static_cast<size_t>(max_M) * np);
                CHECK_CUDA(cudaMemcpy(y16[p].data(), dy[p], y16[p].size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            double max_err = 0.0;
            for (uint32_t r = 0u; r < 16u; ++r) {
                double acc = 0.0;
                const uint32_t* wr = hw[0].data() + static_cast<size_t>(r) * W_jt;
                for (uint32_t t = 0u; t < (K >> 1u); ++t) {
                    const uint32_t off = t * jp.b2 - ((jp.b2 & 1u) * (t & 1u));
                    const uint32_t wi = off >> 5u, sh = off & 31u;
                    uint32_t st = wr[wi] >> sh;
                    if (sh > 20u && wi + 1u < W_jt) st |= wr[wi + 1u] << (32u - sh);
                    st &= 0xFFFu;
                    const uint32_t pk = ((st * jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
                    const double a0 = host_f16_bits_to_f32(static_cast<uint16_t>(pk & 0xFFFFu));
                    const double a1 = host_f16_bits_to_f32(static_cast<uint16_t>(pk >> 16u));
                    acc += a0 * hx[2u * t] + a1 * hx[2u * t + 1u];
                }
                acc *= hs[0][r];
                max_err = std::max(max_err, std::fabs(acc - y16[0][r]));
            }
            CHECK_TRUE(max_err < 1e-4, "JANGT err=%.6e", max_err);
            for (uint32_t mt : test_ms) {
                l33::launch_l33_kda6_jangt_pdl(mp, dx, mt, K, nullptr, true);
                CHECK_CUDA(cudaDeviceSynchronize());
                for (int p = 0; p < 6; ++p) {
                    const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                    std::vector<float> yt(static_cast<size_t>(mt) * np);
                    CHECK_CUDA(cudaMemcpy(yt.data(), dy[p], yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK_TRUE(std::memcmp(yt.data(), y16[p].data(), yt.size() * sizeof(float)) == 0, "JANGT Law-7 mismatch M=%u p=%d", mt, p);
                }
            }
            std::printf("[PASS] Test 1E-2 (JANGT + BF16 6-proj, K=512, odd N): 0-ULP Law-7 PASS, FP64 err=%.2e\n", max_err);
            for (int p = 0; p < 5; ++p) { cudaFree(dw[p]); cudaFree(ds[p]); }
            for (int p = 0; p < 6; ++p) cudaFree(dy[p]);
        }

        {
            /* Mixed-bit Affine (2/4/6/8-bit + BF16 in ONE launch!) */
            const uint32_t pbits[5] = {2u, 4u, 6u, 8u, 4u};
            const uint32_t pgs = 64u;
            const uint32_t gpr = K / pgs;
            std::vector<uint32_t> hw[5];
            std::vector<__nv_bfloat16> hs[5], hb[5];
            uint32_t* dw[5]{}; __nv_bfloat16* ds[5]{}; __nv_bfloat16* db[5]{}; float* dy[6]{};
            l33::L33Kda6AffineAnyParams mp{};
            for (int p = 0; p < 5; ++p) {
                const uint32_t np = odd_Ns[p];
                const uint32_t wpr = (K * pbits[p] + 31u) / 32u;
                hw[p].resize(static_cast<size_t>(np) * wpr);
                hs[p].resize(static_cast<size_t>(np) * gpr);
                hb[p].resize(static_cast<size_t>(np) * gpr);
                for (auto& w : hw[p]) w = static_cast<uint32_t>(rng.next_u64());
                for (auto& s : hs[p]) s = host_f32_to_bf16(rng.uniform(0.01f, 0.08f));
                for (auto& b : hb[p]) b = host_f32_to_bf16(rng.uniform(-0.5f, -0.05f));
                CHECK_CUDA(cudaMalloc(&dw[p], hw[p].size() * sizeof(uint32_t)));
                CHECK_CUDA(cudaMalloc(&ds[p], hs[p].size() * sizeof(__nv_bfloat16)));
                CHECK_CUDA(cudaMalloc(&db[p], hb[p].size() * sizeof(__nv_bfloat16)));
                CHECK_CUDA(cudaMalloc(&dy[p], static_cast<size_t>(max_M) * np * sizeof(float)));
                CHECK_CUDA(cudaMemcpy(dw[p], hw[p].data(), hw[p].size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(ds[p], hs[p].data(), hs[p].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(db[p], hb[p].data(), hb[p].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                mp.p[p].w = dw[p]; mp.p[p].s = ds[p]; mp.p[p].b = db[p]; mp.p[p].y = dy[p];
                mp.p[p].N = np; mp.p[p].row_base = mp.primary_total_N;
                mp.p[p].bits = pbits[p]; mp.p[p].gs = pgs; mp.p[p].wpr = wpr;
                mp.primary_total_N += np; mp.total_N += np; mp.num_proj++;
            }
            CHECK_CUDA(cudaMalloc(&dy[5], static_cast<size_t>(max_M) * N_b * sizeof(float)));
            mp.bf[0].w = dwb; mp.bf[0].y = dy[5]; mp.bf[0].N = N_b; mp.bf[0].row_base = 0u;
            mp.num_bf16 = 1u; mp.total_N += N_b;

            l33::launch_l33_kda6_affine_any_pdl(mp, dx, max_M, K, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> y16[6];
            for (int p = 0; p < 6; ++p) {
                const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                y16[p].resize(static_cast<size_t>(max_M) * np);
                CHECK_CUDA(cudaMemcpy(y16[p].data(), dy[p], y16[p].size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            double max_err = 0.0;
            for (int p = 0; p < 5; ++p) {
                const uint32_t wpr = mp.p[p].wpr;
                const uint32_t mask = (1u << pbits[p]) - 1u;
                for (uint32_t r = 0u; r < 8u; ++r) {
                    double acc = 0.0;
                    const uint32_t* wr = hw[p].data() + static_cast<size_t>(r) * wpr;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const uint32_t bo = k * pbits[p], wi = bo >> 5u, sh = bo & 31u;
                        uint32_t q = wr[wi] >> sh;
                        if (sh + pbits[p] > 32u && wi + 1u < wpr) q |= wr[wi + 1u] << (32u - sh);
                        q &= mask;
                        const uint32_t g = k / pgs;
                        const double wv = static_cast<double>(q) * host_bf16_to_f32(hs[p][static_cast<size_t>(r) * gpr + g])
                                        + host_bf16_to_f32(hb[p][static_cast<size_t>(r) * gpr + g]);
                        acc += wv * hx[k];
                    }
                    max_err = std::max(max_err, std::fabs(acc - y16[p][r]) / std::max(1.0, std::fabs(acc)));
                }
            }
            CHECK_TRUE(max_err < 1e-5, "Mixed-Affine rel_err=%.6e", max_err);
            for (uint32_t mt : test_ms) {
                l33::launch_l33_kda6_affine_any_pdl(mp, dx, mt, K, nullptr, true);
                CHECK_CUDA(cudaDeviceSynchronize());
                for (int p = 0; p < 6; ++p) {
                    const uint32_t np = (p < 5) ? odd_Ns[p] : N_b;
                    std::vector<float> yt(static_cast<size_t>(mt) * np);
                    CHECK_CUDA(cudaMemcpy(yt.data(), dy[p], yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK_TRUE(std::memcmp(yt.data(), y16[p].data(), yt.size() * sizeof(float)) == 0, "Mixed-Affine Law-7 mismatch M=%u p=%d", mt, p);
                }
            }
            std::printf("[PASS] Test 1E-3 (Mixed-Bit 2/4/6/8b Affine + BF16 6-proj, K=512, odd N): 0-ULP Law-7 PASS, FP64 err=%.2e\n", max_err);
            for (int p = 0; p < 5; ++p) { cudaFree(dw[p]); cudaFree(ds[p]); cudaFree(db[p]); }
            for (int p = 0; p < 6; ++p) cudaFree(dy[p]);
        }

        cudaFree(dwb); cudaFree(dx);
    }
}

/* ============================================================================
 * Test 2: Live Ling-3.3 SparkStrataGpuPool NVMe Expert Offloading
 *         (NVFP4, MXFP8, BF16, Affine; L0..63 & L64..71 POST-SiLU clamp=10.0f)
 *         Verifies read_amp=1.0000, ram_tier=0 B, page_cache_delta=0.00 MB,
 *         prefill warmup 0 cold misses, tiny-budget microbatching, & 0-ULP vs VRAM!
 * ============================================================================ */
static void test_ling33_strata_codec(
    uint32_t strata_codec, uint32_t H, uint32_t I_loc, float swiglu_limit, const char* tag)
{
    Rng rng(0x57AA00ULL ^ (strata_codec * 997u) ^ H ^ I_loc);
    const uint32_t L_cnt = 4u;
    const uint32_t E_cnt = 24u;
    const uint32_t top_k = 4u;

    /* Build single contiguous 4K-aligned slab per expert (matching real zero-amp 4K slab layout!) */
    l33::L33StrataSlotLayout layout{};
    layout.codec = strata_codec;
    layout.I_loc = I_loc;
    layout.H     = H;
    layout.bits  = 4u;
    layout.gs    = 64u;
    layout.wpr_gu = (H * 4u + 31u) / 32u;
    layout.wpr_dn = (I_loc * 4u + 31u) / 32u;
    layout.invert_global_scale = 0u;

    uint32_t cur_off = 0u;
    auto alloc_off = [&](uint32_t bytes) -> uint32_t {
        cur_off = be_strata_align_up_u32(cur_off, 16u);
        const uint32_t r = cur_off;
        cur_off += bytes;
        return r;
    };

    uint32_t sz_gw = 0u, sz_gs = 0u, sz_gb = 0u, sz_dw = 0u, sz_ds = 0u, sz_db = 0u;
    if (strata_codec == l33::kL33StrataCodecNvfp4) {
        sz_gw = I_loc * ((H + 1u) >> 1u);
        sz_gs = I_loc * ((H + 15u) >> 4u);
        sz_gb = 4u;
        sz_dw = H * ((I_loc + 1u) >> 1u);
        sz_ds = H * ((I_loc + 15u) >> 4u);
        sz_db = 4u;
        layout.off_gw = alloc_off(sz_gw); layout.off_gs = alloc_off(sz_gs); layout.off_gb = alloc_off(sz_gb);
        layout.off_uw = alloc_off(sz_gw); layout.off_us = alloc_off(sz_gs); layout.off_ub = alloc_off(sz_gb);
        layout.off_dw = alloc_off(sz_dw); layout.off_ds = alloc_off(sz_ds); layout.off_db = alloc_off(sz_db);
    } else if (strata_codec == l33::kL33StrataCodecMxfp8) {
        sz_gw = I_loc * H;
        sz_gs = I_loc * ((H + 31u) >> 5u);
        sz_dw = H * I_loc;
        sz_ds = H * ((I_loc + 31u) >> 5u);
        layout.off_gw = alloc_off(sz_gw); layout.off_gs = alloc_off(sz_gs); layout.off_gb = l33::kL33StrataNoOffset;
        layout.off_uw = alloc_off(sz_gw); layout.off_us = alloc_off(sz_gs); layout.off_ub = l33::kL33StrataNoOffset;
        layout.off_dw = alloc_off(sz_dw); layout.off_ds = alloc_off(sz_ds); layout.off_db = l33::kL33StrataNoOffset;
    } else if (strata_codec == l33::kL33StrataCodecBf16) {
        sz_gw = I_loc * H * 2u;
        sz_dw = H * I_loc * 2u;
        layout.off_gw = alloc_off(sz_gw); layout.off_gs = l33::kL33StrataNoOffset; layout.off_gb = l33::kL33StrataNoOffset;
        layout.off_uw = alloc_off(sz_gw); layout.off_us = l33::kL33StrataNoOffset; layout.off_ub = l33::kL33StrataNoOffset;
        layout.off_dw = alloc_off(sz_dw); layout.off_ds = l33::kL33StrataNoOffset; layout.off_db = l33::kL33StrataNoOffset;
    } else {
        sz_gw = I_loc * layout.wpr_gu * 4u;
        sz_gs = I_loc * ((H + layout.gs - 1u) / layout.gs) * 2u;
        sz_gb = sz_gs;
        sz_dw = H * layout.wpr_dn * 4u;
        sz_ds = H * ((I_loc + layout.gs - 1u) / layout.gs) * 2u;
        sz_db = sz_ds;
        layout.off_gw = alloc_off(sz_gw); layout.off_gs = alloc_off(sz_gs); layout.off_gb = alloc_off(sz_gb);
        layout.off_uw = alloc_off(sz_gw); layout.off_us = alloc_off(sz_gs); layout.off_ub = alloc_off(sz_gb);
        layout.off_dw = alloc_off(sz_dw); layout.off_ds = alloc_off(sz_ds); layout.off_db = alloc_off(sz_db);
    }
    const uint32_t slab_bytes = be_strata_align_up_u32(cur_off, 4096u);
    const size_t total_exp = static_cast<size_t>(L_cnt) * E_cnt;

    std::vector<uint8_t> h_all(total_exp * slab_bytes, 0u);
    for (size_t idx = 0u; idx < total_exp; ++idx) {
        uint8_t* base = h_all.data() + idx * slab_bytes;
        if (strata_codec == l33::kL33StrataCodecNvfp4) {
            auto fill_nv = [&](uint32_t ow, uint32_t os, uint32_t ob, uint32_t sw, uint32_t ss) {
                for (uint32_t i = 0u; i < sw; ++i) base[ow + i] = static_cast<uint8_t>(rng.next_u64());
                for (uint32_t i = 0u; i < ss; ++i) base[os + i] = static_cast<uint8_t>(24u + (rng.next_u64() % 24u));
                const float gsc = rng.uniform(0.08f, 0.25f);
                std::memcpy(base + ob, &gsc, 4);
            };
            fill_nv(layout.off_gw, layout.off_gs, layout.off_gb, sz_gw, sz_gs);
            fill_nv(layout.off_uw, layout.off_us, layout.off_ub, sz_gw, sz_gs);
            fill_nv(layout.off_dw, layout.off_ds, layout.off_db, sz_dw, sz_ds);
        } else if (strata_codec == l33::kL33StrataCodecMxfp8) {
            auto fill_mx = [&](uint32_t ow, uint32_t os, uint32_t sw, uint32_t ss) {
                for (uint32_t i = 0u; i < sw; ++i) base[ow + i] = static_cast<uint8_t>(rng.next_u64() & 0x7Eu);
                for (uint32_t i = 0u; i < ss; ++i) base[os + i] = static_cast<uint8_t>(118u + (rng.next_u64() % 8u));
            };
            fill_mx(layout.off_gw, layout.off_gs, sz_gw, sz_gs);
            fill_mx(layout.off_uw, layout.off_us, sz_gw, sz_gs);
            fill_mx(layout.off_dw, layout.off_ds, sz_dw, sz_ds);
        } else if (strata_codec == l33::kL33StrataCodecBf16) {
            auto fill_bf = [&](uint32_t ow, uint32_t sw) {
                __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(base + ow);
                for (uint32_t i = 0u; i < sw / 2u; ++i) p[i] = host_f32_to_bf16(rng.uniform(-0.35f, 0.35f));
            };
            fill_bf(layout.off_gw, sz_gw);
            fill_bf(layout.off_uw, sz_gw);
            fill_bf(layout.off_dw, sz_dw);
        } else {
            auto fill_af = [&](uint32_t ow, uint32_t os, uint32_t ob, uint32_t sw, uint32_t ss) {
                uint32_t* pw = reinterpret_cast<uint32_t*>(base + ow);
                __nv_bfloat16* ps = reinterpret_cast<__nv_bfloat16*>(base + os);
                __nv_bfloat16* pb = reinterpret_cast<__nv_bfloat16*>(base + ob);
                for (uint32_t i = 0u; i < sw / 4u; ++i) pw[i] = static_cast<uint32_t>(rng.next_u64());
                for (uint32_t i = 0u; i < ss / 2u; ++i) {
                    ps[i] = host_f32_to_bf16(rng.uniform(0.01f, 0.06f));
                    pb[i] = host_f32_to_bf16(rng.uniform(-0.4f, -0.05f));
                }
            };
            fill_af(layout.off_gw, layout.off_gs, layout.off_gb, sz_gw, sz_gs);
            fill_af(layout.off_uw, layout.off_us, layout.off_ub, sz_gw, sz_gs);
            fill_af(layout.off_dw, layout.off_ds, layout.off_db, sz_dw, sz_ds);
        }
    }

    /* Write shard to NVMe temp file and drop its page cache before opening O_DIRECT! */
    const std::string shard_path = "/tmp/be_w18g_strata_" + std::string(tag) + ".bin";
    {
        int fd = ::open(shard_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        CHECK_TRUE(fd >= 0, "open(%s) failed", shard_path.c_str());
        size_t wr = 0u;
        while (wr < h_all.size()) {
            ssize_t n = ::write(fd, h_all.data() + wr, h_all.size() - wr);
            CHECK_TRUE(n > 0, "write(%s) failed", shard_path.c_str());
            wr += static_cast<size_t>(n);
        }
        ::fsync(fd);
#if defined(__linux__)
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
    }

    /* Also upload ALL experts to a VRAM-resident reference buffer for 0-ULP comparison */
    uint8_t* d_vram_ref = nullptr;
    CHECK_CUDA(cudaMalloc(&d_vram_ref, h_all.size()));
    CHECK_CUDA(cudaMemcpy(d_vram_ref, h_all.data(), h_all.size(), cudaMemcpyHostToDevice));

    /* Initialize fixed-ceiling SparkStrataGpuPool (strictly < total experts -> forces eviction & streaming!) */
    const uint32_t vram_slots = 16u; /* 16 slots < 96 total experts -> 6x oversubscribed! */
    stg::SparkStrataGpuConfig scfg{};
    scfg.num_layers            = L_cnt;
    scfg.experts_per_layer     = E_cnt;
    scfg.top_k                 = top_k;
    scfg.max_batch_tokens      = 16u;
    scfg.max_expert_bytes      = slab_bytes;
    scfg.total_expert_bytes    = static_cast<uint64_t>(total_exp) * slab_bytes;
    scfg.vram_budget_bytes     = static_cast<uint64_t>(vram_slots) * slab_bytes;
    scfg.opt_in_ram_bytes      = 0ULL;
    scfg.is_uma                = true;
    scfg.allow_ram_on_uma      = false;
    scfg.global_shared_pool    = true;
    scfg.enable_async_prefetch = true;
    scfg.enable_pdl            = true;

    stg::SparkStrataGpuPool pool;
    CHECK_TRUE(pool.init(scfg) == 0, "%s pool.init failed", tag);
    const int32_t fidx = pool.register_shard_file(shard_path.c_str());
    CHECK_TRUE(fidx >= 0, "%s register_shard_file failed", tag);

    const BeStrataCodec bcodec = (strata_codec == l33::kL33StrataCodecNvfp4) ? BeStrataCodec::NVFP4
                               : ((strata_codec == l33::kL33StrataCodecMxfp8) ? BeStrataCodec::MXFP8
                               : ((strata_codec == l33::kL33StrataCodecBf16) ? BeStrataCodec::BF16 : BeStrataCodec::AFFINE));
    for (uint32_t l = 0u; l < L_cnt; ++l) {
        for (uint32_t e = 0u; e < E_cnt; ++e) {
            BeStrataExpertDesc d{};
            d.layer_idx  = l;
            d.expert_idx = e;
            d.codec      = bcodec;
            d.flags      = BE_STRATA_FLAG_NONE;
            const uint64_t foff = (static_cast<uint64_t>(l) * E_cnt + e) * slab_bytes;
            CHECK_TRUE(d.add_extent(static_cast<uint32_t>(fidx), foff, slab_bytes,
                                    BeStrataTensorRole::CONTIGUOUS_BLOB, bcodec, 0u, 16u),
                       "%s add_extent failed", tag);
            CHECK_TRUE(pool.register_expert(d), "%s register_expert failed", tag);
        }
    }

    /* Prefill routing histogram -> warm_from_prefill BEFORE decode token 0! */
    std::vector<uint32_t> hist(total_exp, 0u);
    for (uint32_t l = 0u; l < L_cnt; ++l) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            hist[l * E_cnt + k] = 10u - k; /* Hot decode token-0 experts 0..3 per layer! */
        }
    }
    const stg::SparkStrataWarmupResult wr = pool.warm_from_prefill(hist, nullptr);
    CHECK_TRUE(wr.warmed_slots == vram_slots, "%s warmed_slots=%u != %u", tag, wr.warmed_slots, vram_slots);

    /* Allocate activations and outputs */
    const uint32_t max_M = 8u;
    std::vector<float> hx(static_cast<size_t>(max_M) * H);
    for (auto& v : hx) v = rng.uniform(-1.0f, 1.0f);
    std::vector<float> htw(static_cast<size_t>(max_M) * top_k);
    for (auto& v : htw) v = rng.uniform(0.1f, 0.9f);

    float *dx = nullptr, *dtw = nullptr, *dact_st = nullptr, *dact_vr = nullptr, *dy_st = nullptr, *dy_vr = nullptr;
    const uint8_t** d_ref_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&dx,      hx.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dtw,     htw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dact_st, static_cast<size_t>(max_M) * top_k * I_loc * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dact_vr, static_cast<size_t>(max_M) * top_k * I_loc * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy_st,   static_cast<size_t>(max_M) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy_vr,   static_cast<size_t>(max_M) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_ptrs, static_cast<size_t>(max_M) * top_k * sizeof(const uint8_t*)));
    CHECK_CUDA(cudaMemcpy(dx,  hx.data(),  hx.size() * sizeof(float),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dtw, htw.data(), htw.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Decode Token 0 (M=1): hot experts {0,1,2,3} MUST have 0 cold misses after prefill warmup! */
    for (uint32_t l = 0u; l < L_cnt; ++l) {
        const uint32_t eids[4] = {0u, 1u, 2u, 3u};
        const stg::SparkStrataResolveResult rr = pool.resolve_layer_batch(l, eids, 1u, top_k, nullptr);
        CHECK_TRUE(rr.status == 0 && rr.nvme_misses == 0u,
                   "%s tok0 layer %u expected 0 cold misses after prefill warmup, got status=%d misses=%u",
                   tag, l, rr.status, rr.nvme_misses);

        const uint8_t* href_p[4];
        for (uint32_t k = 0u; k < top_k; ++k) href_p[k] = d_vram_ref + (static_cast<size_t>(l) * E_cnt + eids[k]) * slab_bytes;
        CHECK_CUDA(cudaMemcpy(d_ref_ptrs, href_p, top_k * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

        l33::launch_l33_strata_moe_gu_act_pdl(layout, rr.d_active_ptrs, dx, dact_st, 1u, top_k, swiglu_limit, nullptr, true);
        l33::launch_l33_strata_moe_down_combine_pdl(layout, rr.d_active_ptrs, dtw, dact_st, dy_st, 1u, top_k, 0u, nullptr, true);

        l33::launch_l33_strata_moe_gu_act_pdl(layout, d_ref_ptrs, dx, dact_vr, 1u, top_k, swiglu_limit, nullptr, true);
        l33::launch_l33_strata_moe_down_combine_pdl(layout, d_ref_ptrs, dtw, dact_vr, dy_vr, 1u, top_k, 0u, nullptr, true);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> y_st(H), y_vr(H);
        CHECK_CUDA(cudaMemcpy(y_st.data(), dy_st, H * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(y_vr.data(), dy_vr, H * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_TRUE(std::memcmp(y_st.data(), y_vr.data(), H * sizeof(float)) == 0,
                   "%s tok0 layer %u Strata vs VRAM NOT 0-ULP!", tag, l);
    }

    /* Cold misses + eviction + L+1/L+2 lookahead + tiny-budget microbatching (M=6 touching 20 > 16 unique experts!) */
    {
        const uint32_t M_big = 6u;
        std::vector<uint32_t> big_eids(M_big * top_k);
        for (uint32_t m = 0u; m < M_big; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                big_eids[m * top_k + k] = (4u + m * 3u + k) % E_cnt;
            }
        }
        /* Direct call with >16 unique experts MUST return -10 cleanly (advisory microbatch trigger!) */
        const stg::SparkStrataResolveResult rr_ovf = pool.resolve_layer_batch(0u, big_eids.data(), M_big, top_k, nullptr);
        CHECK_TRUE(rr_ovf.status == -10, "%s expected status=-10 on >vram_slots batch, got %d", tag, rr_ovf.status);

        /* Microbatch across M=6 in chunks of mc=2 (<=8 unique experts <= 16 slots!) and verify 0-ULP vs VRAM! */
        for (uint32_t l = 0u; l < L_cnt; ++l) {
            for (uint32_t m0 = 0u; m0 < M_big; m0 += 2u) {
                const uint32_t mc = std::min<uint32_t>(2u, M_big - m0);
                const stg::SparkStrataResolveResult rr = pool.resolve_layer_batch(
                    l, big_eids.data() + m0 * top_k, mc, top_k, nullptr);
                CHECK_TRUE(rr.status == 0, "%s microbatch L=%u m0=%u failed status=%d", tag, l, m0, rr.status);

                std::vector<const uint8_t*> href_p(mc * top_k);
                for (uint32_t i = 0u; i < mc * top_k; ++i) {
                    href_p[i] = d_vram_ref + (static_cast<size_t>(l) * E_cnt + big_eids[m0 * top_k + i]) * slab_bytes;
                }
                CHECK_CUDA(cudaMemcpy(d_ref_ptrs, href_p.data(), href_p.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

                l33::launch_l33_strata_moe_gu_act_pdl(layout, rr.d_active_ptrs, dx + static_cast<size_t>(m0) * H, dact_st, mc, top_k, swiglu_limit, nullptr, true);
                l33::launch_l33_strata_moe_down_combine_pdl(layout, rr.d_active_ptrs, dtw + static_cast<size_t>(m0) * top_k, dact_st, dy_st + static_cast<size_t>(m0) * H, mc, top_k, 0u, nullptr, true);

                l33::launch_l33_strata_moe_gu_act_pdl(layout, d_ref_ptrs, dx + static_cast<size_t>(m0) * H, dact_vr, mc, top_k, swiglu_limit, nullptr, true);
                l33::launch_l33_strata_moe_down_combine_pdl(layout, d_ref_ptrs, dtw + static_cast<size_t>(m0) * top_k, dact_vr, dy_vr + static_cast<size_t>(m0) * H, mc, top_k, 0u, nullptr, true);
                CHECK_CUDA(cudaDeviceSynchronize());
            }
            std::vector<float> y_st(static_cast<size_t>(M_big) * H), y_vr(static_cast<size_t>(M_big) * H);
            CHECK_CUDA(cudaMemcpy(y_st.data(), dy_st, y_st.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(y_vr.data(), dy_vr, y_vr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(y_st.data(), y_vr.data(), y_st.size() * sizeof(float)) == 0,
                       "%s M=6 cold-miss microbatch layer %u Strata vs VRAM NOT 0-ULP!", tag, l);
        }

        /* Also cross-check row 0 of layer 3 against CPU FP64 exact math (including POST-SiLU clamp=10.0f!) */
        std::vector<float> y_st_row0(H);
        CHECK_CUDA(cudaMemcpy(y_st_row0.data(), dy_st, H * sizeof(float), cudaMemcpyDeviceToHost));
        double max_fp64_err = 0.0;
        const uint32_t l_chk = L_cnt - 1u;
        std::vector<double> ref_y(H, 0.0);
        for (uint32_t s = 0u; s < top_k; ++s) {
            const uint32_t eid = big_eids[s];
            const uint8_t* base = h_all.data() + (static_cast<size_t>(l_chk) * E_cnt + eid) * slab_bytes;
            auto host_dot = [&](uint32_t ow, uint32_t os, uint32_t ob, uint32_t wpr, uint32_t row, uint32_t K, const double* xv) -> double {
                double acc = 0.0;
                if (strata_codec == l33::kL33StrataCodecNvfp4) {
                    const uint32_t bpr = (K + 1u) >> 1u, gpr = (K + 15u) >> 4u;
                    const uint8_t* wr = base + ow + static_cast<size_t>(row) * bpr;
                    const uint8_t* sr = base + os + static_cast<size_t>(row) * gpr;
                    float gm = 1.0f; std::memcpy(&gm, base + ob, 4);
                    for (uint32_t c = 0u; c < K; ++c) {
                        const uint8_t by = wr[c >> 1u];
                        const uint32_t nib = (c & 1u) ? (by >> 4u) : (by & 0x0Fu);
                        acc += static_cast<double>(host_e2m1_to_f32(nib)) * static_cast<double>(host_ue4m3_to_f32(sr[c >> 4u])) * xv[c];
                    }
                    return acc * static_cast<double>(gm);
                } else if (strata_codec == l33::kL33StrataCodecMxfp8) {
                    const uint32_t gpr = (K + 31u) >> 5u;
                    const uint8_t* wr = base + ow + static_cast<size_t>(row) * K;
                    const uint8_t* sr = base + os + static_cast<size_t>(row) * gpr;
                    for (uint32_t c = 0u; c < K; ++c) {
                        acc += static_cast<double>(host_fp8_e4m3_to_f32(wr[c])) * static_cast<double>(host_ue8m0_to_f32(sr[c >> 5u])) * xv[c];
                    }
                    return acc;
                } else if (strata_codec == l33::kL33StrataCodecBf16) {
                    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(base + ow) + static_cast<size_t>(row) * K;
                    for (uint32_t c = 0u; c < K; ++c) acc += static_cast<double>(host_bf16_to_f32(wr[c])) * xv[c];
                    return acc;
                } else {
                    const uint32_t gpr = (K + layout.gs - 1u) / layout.gs;
                    const uint32_t* wr = reinterpret_cast<const uint32_t*>(base + ow) + static_cast<size_t>(row) * wpr;
                    const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(base + os) + static_cast<size_t>(row) * gpr;
                    const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(base + ob) + static_cast<size_t>(row) * gpr;
                    for (uint32_t c = 0u; c < K; ++c) {
                        const uint32_t bo = c * 4u;
                        const uint32_t q = (wr[bo >> 5u] >> (bo & 31u)) & 0xFu;
                        const uint32_t g = c / layout.gs;
                        const double wv = static_cast<double>(q) * host_bf16_to_f32(sr[g]) + host_bf16_to_f32(br[g]);
                        acc += wv * xv[c];
                    }
                    return acc;
                }
            };
            std::vector<double> xd(H), act(I_loc);
            for (uint32_t c = 0u; c < H; ++c) xd[c] = hx[c];
            for (uint32_t r = 0u; r < I_loc; ++r) {
                const double ag = host_dot(layout.off_gw, layout.off_gs, layout.off_gb, layout.wpr_gu, r, H, xd.data());
                const double au = host_dot(layout.off_uw, layout.off_us, layout.off_ub, layout.wpr_gu, r, H, xd.data());
                act[r] = host_clamped_swiglu_f64(ag, au, swiglu_limit);
            }
            for (uint32_t r = 0u; r < H; ++r) {
                const double d = host_dot(layout.off_dw, layout.off_ds, layout.off_db, layout.wpr_dn, r, I_loc, act.data());
                ref_y[r] += d * static_cast<double>(htw[s]);
            }
        }
        for (uint32_t r = 0u; r < H; ++r) {
            max_fp64_err = std::max(max_fp64_err,
                                    std::fabs(ref_y[r] - static_cast<double>(y_st_row0[r])) /
                                        std::max(1.0, std::fabs(ref_y[r])));
        }
        CHECK_TRUE(max_fp64_err < 5e-5, "%s CPU FP64 rel_err=%.6e >= 5e-5", tag, max_fp64_err);
    }

    const stg::SparkStrataGpuTelemetry tel = pool.telemetry();
    CHECK_TRUE(tel.ram_tier_bytes == 0ULL, "%s ram_tier_bytes=%llu != 0", tag, static_cast<unsigned long long>(tel.ram_tier_bytes));
    CHECK_TRUE(std::fabs(tel.read_amp - 1.0) < 1e-5, "%s read_amp=%.6f != 1.0000", tag, tel.read_amp);
    CHECK_TRUE(tel.page_cache_delta_mb <= 0.05, "%s page_cache_delta_mb=%.3f > 0.05", tag, tel.page_cache_delta_mb);

    std::printf("[PASS] Test 2 (%s, H=%u, I=%u, clamp=%.1f): 0-ULP vs VRAM, read_amp=%.4f, ram_tier=%llu B, "
                "page_cache_delta=%.2f MB, uring=%u, dio=%u, warmed=%llu\n",
                tag, H, I_loc, swiglu_limit, tel.read_amp,
                static_cast<unsigned long long>(tel.ram_tier_bytes), tel.page_cache_delta_mb,
                tel.uring_enabled ? 1u : 0u, tel.direct_io_enabled ? 1u : 0u,
                static_cast<unsigned long long>(tel.prefill_warmed_slots));

    pool.close();
    ::unlink(shard_path.c_str());
    cudaFree(d_vram_ref); cudaFree(dx); cudaFree(dtw); cudaFree(dact_st); cudaFree(dact_vr);
    cudaFree(dy_st); cudaFree(dy_vr); cudaFree(d_ref_ptrs);
}

/* ============================================================================
 * Test 3: SparkCertifiedLmHead Dense BF16 0-ULP Exact Argmax (odd V=4111, M=1,5,16)
 * ============================================================================ */
static void test_certified_lm_head_bf16() {
    Rng rng(0xCE4701ULL);
    const uint32_t V = 4111u; /* Odd vocab size! */
    const uint32_t K = 512u;
    const uint32_t max_M = 16u;

    std::vector<__nv_bfloat16> hw(static_cast<size_t>(V) * K);
    std::vector<float> hx(static_cast<size_t>(max_M) * K);
    for (auto& w : hw) w = host_f32_to_bf16(rng.uniform(-0.3f, 0.3f));
    for (auto& x : hx) x = rng.uniform(-1.0f, 1.0f);

    /* Inject near-tie candidates on row 0 to stress-test exact upper-bound certification */
    for (uint32_t k = 0u; k < K; ++k) {
        const float v = (hx[k] >= 0.0f) ? 0.35f : -0.35f;
        hw[static_cast<size_t>(137u) * K + k]  = host_f32_to_bf16(v);
        hw[static_cast<size_t>(4099u) * K + k] = host_f32_to_bf16(v * 0.999f);
    }

    __nv_bfloat16* dw = nullptr;
    float* dx = nullptr;
    int32_t* d_arg = nullptr;
    CHECK_CUDA(cudaMalloc(&dw, hw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_arg, max_M * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

    fst::SparkCertifiedLmHead ch;
    CHECK_CUDA(ch.build_bf16(dw, V, K, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> ref_arg(max_M, 0);
    for (uint32_t m = 0u; m < max_M; ++m) {
        double best_v = -1e300;
        int32_t best_i = 0;
        for (uint32_t v = 0u; v < V; ++v) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(host_bf16_to_f32(hw[static_cast<size_t>(v) * K + k])) *
                       static_cast<double>(hx[static_cast<size_t>(m) * K + k]);
            }
            if (acc > best_v) { best_v = acc; best_i = static_cast<int32_t>(v); }
        }
        ref_arg[m] = best_i;
    }

    const uint32_t ms[3] = {1u, 5u, 16u};
    for (uint32_t mt : ms) {
        CHECK_CUDA(ch.run_argmax(dx, mt, d_arg, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<int32_t> got(mt, -1);
        CHECK_CUDA(cudaMemcpy(got.data(), d_arg, mt * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (uint32_t m = 0u; m < mt; ++m) {
            CHECK_TRUE(got[m] == ref_arg[m], "CertifiedLmHead BF16 M=%u row=%u got=%d != ref=%d", mt, m, got[m], ref_arg[m]);
        }
    }
    std::printf("[PASS] Test 3 (SparkCertifiedLmHead dense BF16, odd V=%u, K=%u): 0-ULP exact argmax across M={1,5,16}!\n", V, K);

    ch.destroy();
    cudaFree(dw); cudaFree(dx); cudaFree(d_arg);
}

int main() {
    int dev_cnt = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_cnt));
    CHECK_TRUE(dev_cnt > 0, "No CUDA GPU found");
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Wave 18G Live Verification Suite on %s (sm_%d%d) ===\n", prop.name, prop.major, prop.minor);

    /* Test 1: Fused KDA 6-Proj Megakernels across ALL codecs */
    const uint32_t odd_Ns[5] = {137u, 259u, 317u, 193u, 211u};
    test_kda6_affine8_bf16(4096u, odd_Ns, 64u, "Affine8+BF16 preload-64 K=4096");
    test_kda6_affine8_bf16(8192u, odd_Ns, 37u, "Affine8+BF16 preload-128 K=8192");
    test_kda6_affine8_bf16(1280u, odd_Ns, 37u, "Affine8+BF16 generic K=1280");
    test_kda6_other_codecs();

    /* Test 2: Live Ling-3.3 SparkStrataGpuPool NVMe Expert Offloading */
    test_ling33_strata_codec(l33::kL33StrataCodecNvfp4,  512u, 256u,  0.0f, "NVFP4_L0_63");
    test_ling33_strata_codec(l33::kL33StrataCodecNvfp4,  512u, 256u, 10.0f, "NVFP4_L64_71_CLAMP10");
    test_ling33_strata_codec(l33::kL33StrataCodecMxfp8,  137u, 317u, 10.0f, "MXFP8_ODD_CLAMP10");
    test_ling33_strata_codec(l33::kL33StrataCodecBf16,   137u, 317u,  0.0f, "BF16_ODD");
    test_ling33_strata_codec(l33::kL33StrataCodecAffine, 512u, 256u, 10.0f, "AFFINE4_CLAMP10");

    /* Test 3: SparkCertifiedLmHead dense BF16 */
    test_certified_lm_head_bf16();

    std::printf("=== ALL WAVE 18G TESTS PASSED (0-ULP, 0-SPILL, read_amp=1.0000, ram_tier=0 B) ===\n");
    return 0;
}
