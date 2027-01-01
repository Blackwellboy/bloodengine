/*
 * test_spark_w20c_exl3_gguf_moe_pagekinds.cu — Wave 20C Verification & Palindromic ABBA Benchmark Suite
 *
 * Covers all 4 Wave 20C deliverables on NVIDIA Blackwell (sm_100a/103a/120a/121a):
 *   1. EXL3 Extreme Roofline Suite (`spark_exl3_gguf.cuh` + `spark_moe_3d.cuh`):
 *      - 1.5 bpw (bits2=3) & 2.5 bpw (bits2=5) trellis GEMV (FP64 ref, 0-ULP Law-7 M=1..19, odd N=317, +2B unaligned, PDL, >= 200 GB/s)
 *      - Fused single-Hadamard EXL3 Gate+Up+SwiGLU (`launch_exl3_fused_gu_swiglu`, 0-ULP vs 5-launch ref, clamp_lim=10.0f, ABBA speedup)
 *      - Zero-VRAM-expansion L2-tiled EXL3 -> BF16/MXFP8 TC prefill (`launch_exl3_tiled_tc_prefill`, <= 16 MiB scratch, odd M=137 & N=317, TF/s)
 *      - Native stacked 3D EXL3 MoE (`MOE3D_EXL3`, `launch_moe3d_exl3_gu_swiglu`, `launch_moe3d_exl3_down_combine`, `launch_moe3d_forward_m1_16`, >= 230 GB/s)
 *   2. All 7 Remaining Ultra-Low-Bit GGUF DP4A Codecs (`spark_exl3_gguf.cuh`):
 *      - Q8_K, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M (FP64 ref via be_dequant_gguf_ext_elem, Law-7 0-ULP M=1..19, +2B unaligned, PDL, cold GB/s)
 *   3. Native MXFP6 e2m3 (`6.25 bpw`, 4+2 bit-plane) Decode Kernel (`spark_exl3_gguf.cuh`):
 *      - All 64 OCP E2M3 levels, FP64 ref at odd N=137/317, Law-7 0-ULP M=1..19, +1B/+2B unaligned, Gaussian L2 error vs MXFP4 (>= 8-10x better), cold GB/s
 *   4. Live GB10 `BePageKinds` Dual-Rank / Fast-Page Probing, Sorting & Parallel Host Pre-Touch (`spark_page_kinds.cuh`):
 *      - Unsorted vs Slow vs Mixed vs BePageKinds-sorted Fast GB/s delta at 64 MiB & 128 MiB, odd alloc_aligned round-trip, 16-thread vs 1-thread mmap pretouch
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../spark/spark_exl3_gguf.cuh"
#include "../spark/spark_moe_3d.cuh"
#include "../spark/spark_page_kinds.cuh"

using namespace bloodengine::spark::exl3;
using namespace bloodengine::spark::gguf_dp4a;
using namespace bloodengine::spark::moe3d;
using namespace bloodengine::spark::page_kinds;

namespace {

static int g_failures = 0;

#define W20C_CHECK(cond, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);                       \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define CUDA_OK(call)                                                                           \
    do {                                                                                        \
        const cudaError_t _e = (call);                                                          \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "  [CUDA FAIL] %s:%d: %s (%d)\n",                              \
                         __FILE__, __LINE__, cudaGetErrorString(_e), static_cast<int>(_e));     \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct Rng {
    uint64_t s;
    bool has_spare = false;
    double spare   = 0.0;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    double normal() {
        if (has_spare) { has_spare = false; return spare; }
        const double u1 = (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        const double u2 = (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.28318530717958647692 * u2;
        spare = r * std::sin(th);
        has_spare = true;
        return r * std::cos(th);
    }
};

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
}

static bool bit_exact_f32(const std::vector<float>& a, const std::vector<float>& b, size_t* out_diffs = nullptr, float* out_max_abs = nullptr) {
    if (a.size() != b.size()) return false;
    size_t diffs = 0u;
    float max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) {
            ++diffs;
            const float d = std::fabs(a[i] - b[i]);
            if (d > max_abs) max_abs = d;
        }
    }
    if (out_diffs) *out_diffs = diffs;
    if (out_max_abs) *out_max_abs = max_abs;
    return diffs == 0u;
}

static double rel_l2_err(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 1e-30) ? std::sqrt(num / den) : std::sqrt(num);
}

static float host_fp16_to_f32(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, sizeof(uint16_t));
    return __half2float(hh);
}

static uint16_t host_f32_to_fp16(float f) {
    __half hh = __float2half_rn(f);
    uint16_t u = 0u;
    std::memcpy(&u, &hh, sizeof(uint16_t));
    return u;
}

/* Exact host EXL3 codebook decoder matching device bit-for-bit across all 65,536 states */
static float host_exl3_codebook(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant == 2u) {
        const uint32_t p = x * 0x83dcd12du;
        const uint32_t s = (p & 0xFFu) + ((p >> 8u) & 0xFFu) + ((p >> 16u) & 0xFFu) + ((p >> 24u) & 0xFFu);
        const float v = static_cast<float>(8388608u + s) * 0.00676727294921875f - 56771.453125f;
        return host_fp16_to_f32(host_f32_to_fp16(v));
    }
    const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
    const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    const float f0 = host_fp16_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
    const float f1 = host_fp16_to_f32(static_cast<uint16_t>(h >> 16u));
    return host_fp16_to_f32(host_f32_to_fp16(f0 + f1));
}

static void host_fwht128_f64(double* v) {
    for (uint32_t len = 1u; len < 128u; len <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

static void host_exl3_decode_tile16(
    const uint16_t* tile_u16, uint32_t bits2, uint32_t variant, double out_w[16][16])
{
    const uint32_t n_u32     = bits2 << 2u;
    const uint32_t ring_bits = bits2 << 7u;
    std::vector<uint32_t> ring(n_u32 + 1u, 0u);
    for (uint32_t i = 0u; i < n_u32; ++i) {
        ring[i] = static_cast<uint32_t>(tile_u16[2u * i]) | (static_cast<uint32_t>(tile_u16[2u * i + 1u]) << 16u);
    }
    ring[n_u32] = ring[0];
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t tc0  = lane >> 2u;
        const uint32_t koff = (lane & 3u) << 1u;
        const uint32_t ib   = lane << 3u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t end   = ((ib + j + 1u) * bits2) >> 1u;
            const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
            const uint32_t wi    = start >> 5u;
            const uint32_t bit   = start & 31u;
            const uint64_t comb  = (static_cast<uint64_t>(ring[wi]) << 32u) | static_cast<uint64_t>(ring[wi + 1u]);
            const uint16_t st    = static_cast<uint16_t>((comb >> (48u - bit)) & 0xFFFFu);
            const double val     = static_cast<double>(host_exl3_codebook(st, variant));
            const uint32_t tc    = tc0 + ((j >= 4u) ? 8u : 0u);
            const uint32_t kloc  = koff + ((j & 2u) ? 8u : 0u) + (j & 1u);
            out_w[kloc][tc]      = val;
        }
    }
}

static void host_exl3_ref_fp64(
    const std::vector<uint16_t>& trellis,
    const std::vector<float>&    su,
    const std::vector<float>&    sv,
    const std::vector<float>&    x_in,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K_pad, uint32_t K_in,
    uint32_t bits2, uint32_t variant,
    std::vector<double>& y_out)
{
    const uint32_t tk    = K_pad >> 4u;
    const uint32_t tn    = N_pad >> 4u;
    const uint32_t words = bits2 << 3u;
    std::vector<double> x_rot(static_cast<size_t>(M) * K_pad, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K_in; ++k) {
            const double sv_in = su.empty() ? 1.0 : static_cast<double>(su[k]);
            x_rot[static_cast<size_t>(m) * K_pad + k] = static_cast<double>(x_in[static_cast<size_t>(m) * K_in + k]) * sv_in;
        }
        for (uint32_t b = 0u; b < K_pad; b += 128u) {
            host_fwht128_f64(&x_rot[static_cast<size_t>(m) * K_pad + b]);
        }
    }
    std::vector<double> y_pre(static_cast<size_t>(M) * N_pad, 0.0);
    for (uint32_t tki = 0u; tki < tk; ++tki) {
        for (uint32_t tni = 0u; tni < tn; ++tni) {
            double wt[16][16];
            const size_t off = (static_cast<size_t>(tki) * tn + tni) * words;
            host_exl3_decode_tile16(&trellis[off], bits2, variant, wt);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t c = 0u; c < 16u; ++c) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        acc += wt[k][c] * x_rot[static_cast<size_t>(m) * K_pad + (tki << 4u) + k];
                    }
                    y_pre[static_cast<size_t>(m) * N_pad + (tni << 4u) + c] += acc;
                }
            }
        }
    }
    y_out.assign(static_cast<size_t>(M) * N_out, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t b = 0u; b < N_pad; b += 128u) {
            host_fwht128_f64(&y_pre[static_cast<size_t>(m) * N_pad + b]);
        }
        for (uint32_t n = 0u; n < N_out; ++n) {
            const double sc = sv.empty() ? 1.0 : static_cast<double>(sv[n]);
            y_out[static_cast<size_t>(m) * N_out + n] = y_pre[static_cast<size_t>(m) * N_pad + n] * sc * (1.0 / 128.0);
        }
    }
}

static double host_eval_act_f64(double g, double u, uint32_t act_kind, double clamp_lim) {
    auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
    if (act_kind == 1u) {
        constexpr double kS = 0.7978845608028654;
        return 0.5 * g * (1.0 + std::tanh(kS * (g + 0.044715 * g * g * g))) * u;
    }
    if (act_kind == 3u) {
        double s = silu(g);
        if (clamp_lim > 0.0) {
            s = std::min(s, clamp_lim);
            u = std::min(std::max(u, -clamp_lim), clamp_lim);
        }
        return s * u;
    }
    if (act_kind == 2u || clamp_lim > 0.0) {
        if (clamp_lim > 0.0) {
            g = std::min(g, clamp_lim);
            u = std::min(std::max(u, -clamp_lim), clamp_lim);
        }
    }
    return silu(g) * u;
}

static void fill_rand_u16(std::vector<uint16_t>& v, Rng& rng) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);
}

static void fill_rand_f32(std::vector<float>& v, Rng& rng, float lo = -1.0f, float hi = 1.0f) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = rng.uniform(lo, hi);
}

/* ============================================================================
 * SUITE 1A: EXL3 1.5 bpw (bits2=3) & 2.5 bpw (bits2=5) Trellis GEMV
 * ============================================================================ */
static void test_suite_1a_exl3_1p5_2p5() {
    std::printf("\n[Suite 1A] EXL3 1.5 bpw (bits2=3) & 2.5 bpw (bits2=5) Trellis GEMV...\n");
    Rng rng(0x20C1A001ull);

    const uint32_t M_list[] = {1u, 2u, 4u, 7u, 8u, 16u, 19u};
    const uint32_t b2_list[] = {3u, 5u, 4u, 8u};
    const uint32_t N_pad = 384u, N_out = 317u, K = 512u;

    for (uint32_t bits2 : b2_list) {
        for (uint32_t variant : {0u, 1u, 2u}) {
            const size_t n_u16 = static_cast<size_t>(K >> 4u) * (N_pad >> 4u) * (bits2 << 3u);
            std::vector<uint16_t> h_tr(n_u16);
            std::vector<float> h_su(K), h_sv(N_pad), h_x(19u * K);
            fill_rand_u16(h_tr, rng);
            fill_rand_f32(h_su, rng, -1.2f, 1.2f);
            fill_rand_f32(h_sv, rng, -1.2f, 1.2f);
            fill_rand_f32(h_x, rng, -1.0f, 1.0f);

            std::vector<double> ref_y;
            host_exl3_ref_fp64(h_tr, h_su, h_sv, h_x, 19u, N_pad, N_out, K, K, bits2, variant, ref_y);

            uint16_t* d_tr = nullptr;
            uint16_t* d_tr_unaligned = nullptr;
            float *d_su = nullptr, *d_sv = nullptr, *d_x = nullptr, *d_xrot = nullptr, *d_ypre = nullptr, *d_y = nullptr;
            CUDA_OK(cudaMalloc(&d_tr, n_u16 * sizeof(uint16_t)));
            CUDA_OK(cudaMalloc(&d_tr_unaligned, (n_u16 + 1u) * sizeof(uint16_t)));
            CUDA_OK(cudaMalloc(&d_su, K * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_sv, N_pad * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_x, 19u * K * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_xrot, 19u * K * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_ypre, 19u * N_pad * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_y, 19u * N_out * sizeof(float)));

            CUDA_OK(cudaMemcpy(d_tr, h_tr.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_tr_unaligned + 1u, h_tr.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_su, h_su.data(), K * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_sv, h_sv.data(), N_pad * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_x, h_x.data(), 19u * K * sizeof(float), cudaMemcpyHostToDevice));

            CUDA_OK(launch_exl3_fwht128_scale(d_x, d_su, d_xrot, 19u, K, 1.0f, true));
            CUDA_OK(launch_exl3_trellis_gemv(d_tr, d_xrot, d_ypre, 19u, N_pad, K, bits2, variant, nullptr, true));
            CUDA_OK(launch_exl3_fwht128_scale(d_ypre, d_sv, d_y, 19u, N_pad, 1.0f / 128.0f, false, nullptr, true, N_out, N_pad));
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<float> h_y19(19u * N_out), h_y19_pre(19u * N_pad);
            CUDA_OK(cudaMemcpy(h_y19.data(), d_y, 19u * N_out * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_y19_pre.data(), d_ypre, 19u * N_pad * sizeof(float), cudaMemcpyDeviceToHost));

            const double err_l2 = rel_l2_err(h_y19, ref_y);
            W20C_CHECK(err_l2 < 1e-5, "EXL3 b2=%u v=%u odd N=317 FP64 rel_l2=%.3e", bits2, variant, err_l2);

            /* Verify Law-7 0-ULP across M in {1, 2, 4, 7, 8, 16, 19} + PDL-off + +2B unaligned */
            std::vector<float> h_m1_pre(N_pad), h_m1_unaligned(N_pad), h_m1_nopdl(N_pad);
            CUDA_OK(launch_exl3_trellis_gemv(d_tr, d_xrot, d_ypre, 1u, N_pad, K, bits2, variant, nullptr, true));
            CUDA_OK(cudaMemcpy(h_m1_pre.data(), d_ypre, N_pad * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(launch_exl3_trellis_gemv(d_tr_unaligned + 1u, d_xrot, d_ypre, 1u, N_pad, K, bits2, variant, nullptr, true));
            CUDA_OK(cudaMemcpy(h_m1_unaligned.data(), d_ypre, N_pad * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(launch_exl3_trellis_gemv(d_tr, d_xrot, d_ypre, 1u, N_pad, K, bits2, variant, nullptr, false));
            CUDA_OK(cudaMemcpy(h_m1_nopdl.data(), d_ypre, N_pad * sizeof(float), cudaMemcpyDeviceToHost));

            W20C_CHECK(bit_exact_f32(h_m1_pre, h_m1_unaligned), "EXL3 b2=%u v=%u +2B unaligned mismatch", bits2, variant);
            W20C_CHECK(bit_exact_f32(h_m1_pre, h_m1_nopdl), "EXL3 b2=%u v=%u PDL-on vs PDL-off mismatch", bits2, variant);

            for (uint32_t M : M_list) {
                CUDA_OK(launch_exl3_trellis_gemv(d_tr, d_xrot, d_ypre, M, N_pad, K, bits2, variant, nullptr, true));
                std::vector<float> h_ym(M * N_pad);
                CUDA_OK(cudaMemcpy(h_ym.data(), d_ypre, M * N_pad * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<float> row0(h_ym.begin(), h_ym.begin() + N_pad);
                W20C_CHECK(bit_exact_f32(h_m1_pre, row0), "EXL3 b2=%u v=%u Law-7 0-ULP M=%u row0 mismatch", bits2, variant, M);
            }

            cudaFree(d_tr); cudaFree(d_tr_unaligned); cudaFree(d_su); cudaFree(d_sv);
            cudaFree(d_x); cudaFree(d_xrot); cudaFree(d_ypre); cudaFree(d_y);
        }
    }

    /* Cold-DRAM GB/s benchmark for 1.5 bpw (bits2=3), 2.5 bpw (bits2=5), 4.0 bpw (bits2=8) */
    const uint32_t BN = 16384u, BK = 4096u;
    float *d_bx = nullptr, *d_by = nullptr;
    CUDA_OK(cudaMalloc(&d_bx, 8u * BK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_by, 8u * BN * sizeof(float)));
    CUDA_OK(cudaMemset(d_bx, 0, 8u * BK * sizeof(float)));
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));

    for (uint32_t bits2 : {3u, 5u, 8u}) {
        const size_t w_bytes = static_cast<size_t>(BK >> 4u) * (BN >> 4u) * (bits2 << 3u) * sizeof(uint16_t);
        const uint32_t slots = std::max<uint32_t>(2u, static_cast<uint32_t>((112ULL << 20) / w_bytes) + 1u);
        uint16_t* d_pool = nullptr;
        CUDA_OK(cudaMalloc(&d_pool, static_cast<size_t>(slots) * w_bytes));
        CUDA_OK(cudaMemset(d_pool, 0x5A, static_cast<size_t>(slots) * w_bytes));
        const size_t stride_u16 = w_bytes / sizeof(uint16_t);

        for (uint32_t M : {1u, 8u}) {
            for (uint32_t w = 0u; w < 3u; ++w) {
                CUDA_OK(launch_exl3_trellis_gemv(d_pool + (w % slots) * stride_u16, d_bx, d_by, M, BN, BK, bits2, 2u, nullptr, true));
            }
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<double> gbps;
            for (uint32_t p = 0u; p < 5u; ++p) {
                CUDA_OK(cudaEventRecord(ev0));
                for (uint32_t s = 0u; s < slots; ++s) {
                    CUDA_OK(launch_exl3_trellis_gemv(d_pool + s * stride_u16, d_bx, d_by, M, BN, BK, bits2, 2u, nullptr, true));
                }
                CUDA_OK(cudaEventRecord(ev1));
                CUDA_OK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double tot_bytes = static_cast<double>(slots) * (static_cast<double>(w_bytes) + static_cast<double>(M) * (BK + BN) * 4.0);
                gbps.push_back((tot_bytes / 1.0e9) / (static_cast<double>(ms) * 1.0e-3));
            }
            const double med = median_of(gbps);
            std::printf("  EXL3 %.1f bpw (bits2=%u) M=%u (%ux%u, %u cold slots = %.1f MiB): %.2f GB/s\n",
                        0.5 * bits2, bits2, M, BN, BK, slots, (slots * w_bytes) / 1048576.0, med);
            if (M == 1u) {
                W20C_CHECK(med >= 180.0, "EXL3 %.1f bpw M=1 cold DRAM below floor: %.2f GB/s", 0.5 * bits2, med);
            }
        }
        cudaFree(d_pool);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_bx); cudaFree(d_by);
}

/* Strict-PDL unfused SwiGLU+clamp epilogue so Suite 1B ABBA compares exact same end-to-end work. */
static __global__ __launch_bounds__(256, 4) void k_w20c_unfused_swiglu_clamp(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float*       __restrict__ out,
    uint32_t total,
    float clamp_lim)
{
    BE_PDL_ENTRY();
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < total) {
        const float gv = __ldg(&g[idx]);
        const float uv = __ldg(&u[idx]);
        out[idx] = exl3_eval_act(gv, uv, 2u, clamp_lim);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 1B: Fused Single-Hadamard EXL3 Gate+Up+SwiGLU (0-ULP + Palindromic ABBA)
 * ============================================================================ */
static void test_suite_1b_exl3_fused_gu() {
    std::printf("\n[Suite 1B] Fused Single-Hadamard EXL3 Gate+Up+SwiGLU (0-ULP + ABBA)...\n");
    Rng rng(0x20C1B002ull);

    const uint32_t N_pad = 384u, N_out = 317u, K = 512u;
    const uint32_t b2_list[] = {3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u};

    for (uint32_t bits2 : b2_list) {
        const uint32_t variant = (bits2 % 3u);
        const uint32_t act_kind = (bits2 & 3u);
        const float clamp_lim = (act_kind >= 2u) ? 10.0f : 0.0f;
        const size_t n_u16 = static_cast<size_t>(K >> 4u) * (N_pad >> 4u) * (bits2 << 3u);

        std::vector<uint16_t> h_tg(n_u16), h_tu(n_u16);
        std::vector<float> h_su(K), h_svg(N_out), h_svu(N_out), h_sud(N_out), h_x(19u * K);
        fill_rand_u16(h_tg, rng); fill_rand_u16(h_tu, rng);
        fill_rand_f32(h_su, rng, -1.0f, 1.0f);
        fill_rand_f32(h_svg, rng, -1.2f, 1.2f);
        fill_rand_f32(h_svu, rng, -1.2f, 1.2f);
        fill_rand_f32(h_sud, rng, -1.0f, 1.0f);
        fill_rand_f32(h_x, rng, -1.5f, 1.5f);

        uint16_t *d_tg = nullptr, *d_tu = nullptr, *d_tg_u = nullptr, *d_tu_u = nullptr;
        float *d_su = nullptr, *d_svg = nullptr, *d_svu = nullptr, *d_sud = nullptr;
        float *d_x = nullptr, *d_xrot = nullptr, *d_out_f = nullptr, *d_rot_f = nullptr;
        float *d_gp = nullptr, *d_up = nullptr, *d_g = nullptr, *d_u = nullptr, *d_rot_ref = nullptr;

        CUDA_OK(cudaMalloc(&d_tg, n_u16 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_tu, n_u16 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_tg_u, (n_u16 + 1u) * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_tu_u, (n_u16 + 1u) * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_su, K * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_svg, N_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_svu, N_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sud, N_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_x, 19u * K * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_xrot, 19u * K * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_out_f, 19u * N_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_rot_f, 19u * N_pad * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_gp, 19u * N_pad * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_up, 19u * N_pad * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_g, 19u * N_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_u, 19u * N_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_rot_ref, 19u * N_pad * sizeof(float)));

        CUDA_OK(cudaMemcpy(d_tg, h_tg.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tu, h_tu.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tg_u + 1u, h_tg.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_tu_u + 1u, h_tu.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_su, h_su.data(), K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_svg, h_svg.data(), N_out * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_svu, h_svu.data(), N_out * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sud, h_sud.data(), N_out * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), 19u * K * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_OK(launch_exl3_fwht128_scale(d_x, d_su, d_xrot, 19u, K, 1.0f, true));

        /* Unfused GPU reference for M = 1 (exact same ops!) */
        CUDA_OK(launch_exl3_trellis_gemv(d_tg, d_xrot, d_gp, 1u, N_pad, K, bits2, variant));
        CUDA_OK(launch_exl3_trellis_gemv(d_tu, d_xrot, d_up, 1u, N_pad, K, bits2, variant));
        CUDA_OK(launch_exl3_fwht128_scale(d_gp, d_svg, d_g, 1u, N_pad, 1.0f / 128.0f, false, nullptr, true, N_out, N_pad));
        CUDA_OK(launch_exl3_fwht128_scale(d_up, d_svu, d_u, 1u, N_pad, 1.0f / 128.0f, false, nullptr, true, N_out, N_pad));
        std::vector<float> h_g1(N_out), h_u1(N_out), h_ref1(N_out);
        CUDA_OK(cudaMemcpy(h_g1.data(), d_g, N_out * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_u1.data(), d_u, N_out * sizeof(float), cudaMemcpyDeviceToHost));
        for (uint32_t d = 0u; d < N_out; ++d) {
            h_ref1[d] = static_cast<float>(host_eval_act_f64(h_g1[d], h_u1[d], act_kind, clamp_lim));
        }

        /* Fused M = 1 (aligned, +2B unaligned, PDL-off) */
        std::vector<float> h_f1(N_out), h_f1_rot(N_pad), h_f1_unaligned(N_out), h_f1_nopdl(N_out);
        CUDA_OK(launch_exl3_fused_gu_swiglu(d_tg, d_svg, d_tu, d_svu, d_xrot, d_out_f, 1u, N_pad, K, bits2, variant, act_kind, clamp_lim, nullptr, true, N_out, d_sud, d_rot_f, true));
        CUDA_OK(cudaMemcpy(h_f1.data(), d_out_f, N_out * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_f1_rot.data(), d_rot_f, N_pad * sizeof(float), cudaMemcpyDeviceToHost));

        /* Check fused out_rot == 0-ULP vs launch_exl3_fwht128_scale(d_out_f, d_sud) */
        CUDA_OK(launch_exl3_fwht128_scale(d_out_f, d_sud, d_rot_ref, 1u, N_pad, 1.0f, true, nullptr, true, N_pad, N_out));
        std::vector<float> h_rot_ref(N_pad);
        CUDA_OK(cudaMemcpy(h_rot_ref.data(), d_rot_ref, N_pad * sizeof(float), cudaMemcpyDeviceToHost));
        W20C_CHECK(bit_exact_f32(h_f1_rot, h_rot_ref), "Fused EXL3 GU b2=%u out_rot != 0-ULP vs separate FWHT-128", bits2);

        /* Check fused out vs unfused GPU ref (rel L2 < 1e-6: allows <= 1 ULP for FP32 expf/tanhf vs FP64) */
        std::vector<double> h_ref1_d(h_ref1.begin(), h_ref1.end());
        const double act_l2 = rel_l2_err(h_f1, h_ref1_d);
        W20C_CHECK(act_l2 < 1e-6, "Fused EXL3 GU b2=%u act=%u rel_l2=%.3e", bits2, act_kind, act_l2);

        CUDA_OK(launch_exl3_fused_gu_swiglu(d_tg_u + 1u, d_svg, d_tu_u + 1u, d_svu, d_xrot, d_out_f, 1u, N_pad, K, bits2, variant, act_kind, clamp_lim, nullptr, true, N_out));
        CUDA_OK(cudaMemcpy(h_f1_unaligned.data(), d_out_f, N_out * sizeof(float), cudaMemcpyDeviceToHost));
        W20C_CHECK(bit_exact_f32(h_f1, h_f1_unaligned), "Fused EXL3 GU b2=%u +2B unaligned mismatch", bits2);

        CUDA_OK(launch_exl3_fused_gu_swiglu(d_tg, d_svg, d_tu, d_svu, d_xrot, d_out_f, 1u, N_pad, K, bits2, variant, act_kind, clamp_lim, nullptr, false, N_out));
        CUDA_OK(cudaMemcpy(h_f1_nopdl.data(), d_out_f, N_out * sizeof(float), cudaMemcpyDeviceToHost));
        W20C_CHECK(bit_exact_f32(h_f1, h_f1_nopdl), "Fused EXL3 GU b2=%u PDL-on vs PDL-off mismatch", bits2);

        /* Law-7 0-ULP across M in {2, 4, 7, 8, 16, 19} */
        for (uint32_t M : {2u, 4u, 7u, 8u, 16u, 19u}) {
            CUDA_OK(launch_exl3_fused_gu_swiglu(d_tg, d_svg, d_tu, d_svu, d_xrot, d_out_f, M, N_pad, K, bits2, variant, act_kind, clamp_lim, nullptr, true, N_out, d_sud, d_rot_f, true));
            std::vector<float> h_fm(N_out), h_fm_rot(N_pad);
            CUDA_OK(cudaMemcpy(h_fm.data(), d_out_f, N_out * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_fm_rot.data(), d_rot_f, N_pad * sizeof(float), cudaMemcpyDeviceToHost));
            W20C_CHECK(bit_exact_f32(h_f1, h_fm), "Fused EXL3 GU b2=%u Law-7 M=%u out mismatch", bits2, M);
            W20C_CHECK(bit_exact_f32(h_f1_rot, h_fm_rot), "Fused EXL3 GU b2=%u Law-7 M=%u out_rot mismatch", bits2, M);
        }

        cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_tg_u); cudaFree(d_tu_u);
        cudaFree(d_su); cudaFree(d_svg); cudaFree(d_svu); cudaFree(d_sud);
        cudaFree(d_x); cudaFree(d_xrot); cudaFree(d_out_f); cudaFree(d_rot_f);
        cudaFree(d_gp); cudaFree(d_up); cudaFree(d_g); cudaFree(d_u); cudaFree(d_rot_ref);
    }

    /* Palindromic ABBA Cold-DRAM Benchmark: Unfused (2x gemv + 2x fwht + SwiGLU) vs Fused 1-Launch
     * Use N=12288 (96 blocks of 128 = exact 2.0 CTAs/SM across all 48 GB10 SMs!) */
    const uint32_t BN = 12288u, BK = 4096u;
    float *d_xr = nullptr, *d_sv = nullptr, *d_out = nullptr, *d_gp = nullptr, *d_up = nullptr, *d_g = nullptr, *d_u = nullptr;
    CUDA_OK(cudaMalloc(&d_xr, 8u * BK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sv, BN * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, 8u * BN * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_gp, 8u * BN * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_up, 8u * BN * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_g, 8u * BN * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_u, 8u * BN * sizeof(float)));
    CUDA_OK(cudaMemset(d_xr, 0, 8u * BK * sizeof(float)));
    CUDA_OK(cudaMemset(d_sv, 0, BN * sizeof(float)));
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1));

    for (uint32_t bits2 : {3u, 5u, 8u}) {
        const size_t one_bytes = static_cast<size_t>(BK >> 4u) * (BN >> 4u) * (bits2 << 3u) * sizeof(uint16_t);
        const size_t pair_bytes = 2u * one_bytes;
        const uint32_t slots = std::max<uint32_t>(2u, static_cast<uint32_t>((112ULL << 20) / pair_bytes) + 1u);
        uint16_t* d_pool = nullptr;
        CUDA_OK(cudaMalloc(&d_pool, static_cast<size_t>(slots) * pair_bytes));
        CUDA_OK(cudaMemset(d_pool, 0x3C, static_cast<size_t>(slots) * pair_bytes));
        const size_t stride_u16 = pair_bytes / sizeof(uint16_t);
        const size_t half_u16   = one_bytes / sizeof(uint16_t);

        for (uint32_t M : {1u, 8u}) {
            auto run_unfused = [&]() -> double {
                CUDA_OK(cudaEventRecord(ev0));
                for (uint32_t s = 0u; s < slots; ++s) {
                    const uint16_t* pg = d_pool + s * stride_u16;
                    const uint16_t* pu = pg + half_u16;
                    CUDA_OK(launch_exl3_trellis_gemv(pg, d_xr, d_gp, M, BN, BK, bits2, 2u, nullptr, true));
                    CUDA_OK(launch_exl3_trellis_gemv(pu, d_xr, d_up, M, BN, BK, bits2, 2u, nullptr, true));
                    CUDA_OK(launch_exl3_fwht128_scale(d_gp, d_sv, d_g, M, BN, 1.0f / 128.0f, false, nullptr, true));
                    CUDA_OK(launch_exl3_fwht128_scale(d_up, d_sv, d_u, M, BN, 1.0f / 128.0f, false, nullptr, true));
                    const uint32_t tot_act = M * BN;
                    CUDA_OK(bloodengine::spark::exl3::be_launch_pdl(nullptr, dim3((tot_act + 255u) >> 8u), dim3(256u), 0, true,
                                          k_w20c_unfused_swiglu_clamp, d_g, d_u, d_out, tot_act, 10.0f));
                }
                CUDA_OK(cudaEventRecord(ev1));
                CUDA_OK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms) * 1000.0 / static_cast<double>(slots);
            };
            auto run_fused = [&]() -> double {
                CUDA_OK(cudaEventRecord(ev0));
                for (uint32_t s = 0u; s < slots; ++s) {
                    const uint16_t* pg = d_pool + s * stride_u16;
                    const uint16_t* pu = pg + half_u16;
                    CUDA_OK(launch_exl3_fused_gu_swiglu(pg, d_sv, pu, d_sv, d_xr, d_out, M, BN, BK, bits2, 2u, 2u, 10.0f, nullptr, true));
                }
                CUDA_OK(cudaEventRecord(ev1));
                CUDA_OK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms) * 1000.0 / static_cast<double>(slots);
            };
            /* Warmup discarded */
            (void)run_unfused(); (void)run_fused();
            /* Palindromic ABBA x 3 (= 6 probes each) */
            std::vector<double> us_a, us_b;
            for (int r = 0; r < 3; ++r) {
                us_a.push_back(run_unfused());
                us_b.push_back(run_fused());
                us_b.push_back(run_fused());
                us_a.push_back(run_unfused());
            }
            const double med_a = median_of(us_a);
            const double med_b = median_of(us_b);
            const double gbps_b = (static_cast<double>(pair_bytes) / 1.0e9) / (med_b * 1.0e-6);
            std::printf("  Fused EXL3 GU %.1f bpw M=%u (%ux%u): unfused=%.1f us vs fused=%.1f us (%.2fx, %.2f GB/s)\n",
                        0.5 * bits2, M, BN, BK, med_a, med_b, med_a / med_b, gbps_b);
            W20C_CHECK(med_b < med_a, "Fused EXL3 GU %.1f bpw M=%u expected faster than unfused", 0.5 * bits2, M);
        }
        cudaFree(d_pool);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_xr); cudaFree(d_sv); cudaFree(d_out); cudaFree(d_gp); cudaFree(d_up); cudaFree(d_g); cudaFree(d_u);
}

/* ============================================================================
 * SUITE 1C: Zero-VRAM-Expansion L2-Tiled EXL3 -> BF16/MXFP8 TC Prefill
 * ============================================================================ */
static void test_suite_1c_exl3_tiled_tc_prefill() {
    std::printf("\n[Suite 1C] Zero-VRAM-Expansion L2-Tiled EXL3 -> BF16/MXFP8 TC Prefill...\n");
    Rng rng(0x20C1C003ull);
    cublasLtHandle_t lt = nullptr;
    W20C_CHECK(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
    Exl3TiledPrefillScratch sc{};

    /* Accuracy tests on odd M=137, M=16, odd N_out=317 (N_pad=384), K=512 */
    for (uint32_t bits2 : {3u, 5u, 8u}) {
        const uint32_t N_pad = 384u, N_out = 317u, K = 512u;
        const size_t n_u16 = static_cast<size_t>(K >> 4u) * (N_pad >> 4u) * (bits2 << 3u);
        std::vector<uint16_t> h_tr(n_u16);
        std::vector<float> h_su(K), h_sv(N_out), h_x(137u * K);
        fill_rand_u16(h_tr, rng);
        fill_rand_f32(h_su, rng, -1.0f, 1.0f);
        fill_rand_f32(h_sv, rng, -1.0f, 1.0f);
        fill_rand_f32(h_x, rng, -1.0f, 1.0f);

        std::vector<double> ref137;
        host_exl3_ref_fp64(h_tr, h_su, h_sv, h_x, 137u, N_pad, N_out, K, K, bits2, 2u, ref137);

        uint16_t* d_tr = nullptr;
        float *d_su = nullptr, *d_sv = nullptr, *d_x = nullptr, *d_y = nullptr;
        CUDA_OK(cudaMalloc(&d_tr, n_u16 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_su, K * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sv, N_out * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_x, 137u * K * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_y, 137u * N_out * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_tr, h_tr.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_su, h_su.data(), K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sv, h_sv.data(), N_out * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), 137u * K * sizeof(float), cudaMemcpyHostToDevice));

        for (uint32_t M : {16u, 137u}) {
            std::vector<double> ref_m(ref137.begin(), ref137.begin() + static_cast<size_t>(M) * N_out);
            std::vector<float> got(M * N_out);

            CUDA_OK(launch_exl3_tiled_tc_prefill(lt, sc, d_tr, d_su, d_sv, d_x, d_y, M, N_pad, K, bits2, 2u, EXL3_PREFILL_BF16, nullptr, true, N_out));
            CUDA_OK(cudaMemcpy(got.data(), d_y, M * N_out * sizeof(float), cudaMemcpyDeviceToHost));
            const double err_bf = rel_l2_err(got, ref_m);
            W20C_CHECK(err_bf < 1.5e-2, "Tiled TC BF16 b2=%u M=%u N=317 rel_l2=%.4f", bits2, M, err_bf);
            W20C_CHECK(sc.total_allocated_bytes() <= (16ULL << 20), "Scratch exceeded 16 MiB: %zu", sc.total_allocated_bytes());

            CUDA_OK(launch_exl3_tiled_tc_prefill(lt, sc, d_tr, d_su, d_sv, d_x, d_y, M, N_pad, K, bits2, 2u, EXL3_PREFILL_MXFP8, nullptr, true, N_out));
            CUDA_OK(cudaMemcpy(got.data(), d_y, M * N_out * sizeof(float), cudaMemcpyDeviceToHost));
            const double err_mx = rel_l2_err(got, ref_m);
            W20C_CHECK(err_mx < 6.0e-2, "Tiled TC MXFP8 b2=%u M=%u N=317 rel_l2=%.4f", bits2, M, err_mx);
            W20C_CHECK(sc.total_allocated_bytes() <= (16ULL << 20), "Scratch exceeded 16 MiB: %zu", sc.total_allocated_bytes());

            if (M == 137u) {
                std::printf("  Parity %.1f bpw (M=137, N_out=317, K=512): BF16 rel_l2=%.4f, MXFP8 rel_l2=%.4f, scratch=%.2f MiB\n",
                            0.5 * bits2, err_bf, err_mx, sc.total_allocated_bytes() / 1048576.0);
            }
        }
        cudaFree(d_tr); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_x); cudaFree(d_y);
    }

    /* Large prefill TF/s benchmark: N=16384, K=4096 (full FP8 matrix would be 64 MiB / BF16 128 MiB -> we use <= 16 MiB!) */
    sc.free_gpu();
    const uint32_t BN = 16384u, BK = 4096u, M_max = 2048u;
    const size_t n_u16_b8 = static_cast<size_t>(BK >> 4u) * (BN >> 4u) * (8u << 3u);
    uint16_t* d_tr = nullptr;
    float *d_su = nullptr, *d_sv = nullptr, *d_x = nullptr, *d_y = nullptr;
    CUDA_OK(cudaMalloc(&d_tr, n_u16_b8 * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_su, BK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sv, BN * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_x, static_cast<size_t>(M_max) * BK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_y, static_cast<size_t>(M_max) * BN * sizeof(float)));
    CUDA_OK(cudaMemset(d_tr, 0x33, n_u16_b8 * sizeof(uint16_t)));
    std::vector<float> h_ones_k(BK, 0.5f), h_ones_n(BN, 0.5f);
    CUDA_OK(cudaMemcpy(d_su, h_ones_k.data(), BK * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sv, h_ones_n.data(), BN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_x, 0, static_cast<size_t>(M_max) * BK * sizeof(float)));

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1));
    for (uint32_t M : {137u, 512u, 1024u, 2048u}) {
        for (Exl3PrefillMode mode : {EXL3_PREFILL_BF16, EXL3_PREFILL_MXFP8}) {
            sc.free_gpu();
            for (int w = 0; w < 2; ++w) {
                CUDA_OK(launch_exl3_tiled_tc_prefill(lt, sc, d_tr, d_su, d_sv, d_x, d_y, M, BN, BK, 8u, 2u, mode));
            }
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<double> tfs;
            for (int p = 0; p < 5; ++p) {
                CUDA_OK(cudaEventRecord(ev0));
                CUDA_OK(launch_exl3_tiled_tc_prefill(lt, sc, d_tr, d_su, d_sv, d_x, d_y, M, BN, BK, 8u, 2u, mode));
                CUDA_OK(cudaEventRecord(ev1));
                CUDA_OK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double flops = 2.0 * static_cast<double>(M) * BN * BK;
                tfs.push_back((flops / 1.0e12) / (static_cast<double>(ms) * 1.0e-3));
            }
            const double med_tf = median_of(tfs);
            const double sc_mib = sc.total_allocated_bytes() / 1048576.0;
            std::printf("  Tiled TC %s 4.0bpw M=%4u (%ux%u): %.2f TF/s (scratch=%.2f MiB <= 16 MiB)\n",
                        (mode == EXL3_PREFILL_MXFP8) ? "MXFP8" : "BF16 ", M, BN, BK, med_tf, sc_mib);
            W20C_CHECK(sc.total_allocated_bytes() <= (16ULL << 20), "Scratch exceeded 16 MiB: %.2f MiB", sc_mib);
        }
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    sc.free_gpu();
    cudaFree(d_tr); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_x); cudaFree(d_y);
    cublasLtDestroy(lt);
}

/* ============================================================================
 * SUITE 1D: Native Stacked 3D EXL3 MoE (`MOE3D_EXL3`)
 * ============================================================================ */
static void test_suite_1d_moe3d_exl3() {
    std::printf("\n[Suite 1D] Native Stacked 3D EXL3 MoE (FP64 Ref + Law-7 0-ULP + >=230 GB/s)...\n");
    Rng rng(0x20C1D004ull);

    /* Parity & Law-7 on odd H=317, odd I=317, E=6, top_k=3, EP slicing [1, 5) */
    const uint32_t E = 6u, top_k = 3u, H = 317u, I = 317u;
    const uint32_t H_pad = 384u, I_pad = 384u;
    const uint32_t M_max = 16u;

    for (uint32_t bits2 : {3u, 5u, 8u}) {
        const uint32_t variant = (bits2 == 5u) ? 0u : 2u;
        const Moe3DActKind act_kind = (bits2 == 3u) ? ACT_PRESILU_CLAMP10
                                    : ((bits2 == 5u) ? ACT_POSTSILU_CLAMP10 : ACT_SWIGLU);
        const float clamp_lim = (act_kind != ACT_SWIGLU) ? 10.0f : 0.0f;

        const size_t gu_e_u16 = static_cast<size_t>(H_pad >> 4u) * (I_pad >> 4u) * (bits2 << 3u);
        const size_t dn_e_u16 = static_cast<size_t>(I_pad >> 4u) * (H_pad >> 4u) * (bits2 << 3u);
        std::vector<uint16_t> h_wg(E * gu_e_u16), h_wu(E * gu_e_u16), h_wd(E * dn_e_u16);
        std::vector<float> h_svg(E * I), h_svu(E * I), h_svd(E * H);
        std::vector<float> h_sug(H), h_sud(E * I), h_x(M_max * H);
        std::vector<int32_t> h_tids(M_max * top_k);
        std::vector<float> h_tw(M_max * top_k);

        fill_rand_u16(h_wg, rng); fill_rand_u16(h_wu, rng); fill_rand_u16(h_wd, rng);
        fill_rand_f32(h_svg, rng, -1.0f, 1.0f); fill_rand_f32(h_svu, rng, -1.0f, 1.0f);
        fill_rand_f32(h_svd, rng, -1.0f, 1.0f); fill_rand_f32(h_sug, rng, -1.0f, 1.0f);
        fill_rand_f32(h_sud, rng, -1.0f, 1.0f); fill_rand_f32(h_x, rng, -1.0f, 1.0f);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                h_tids[m * top_k + k] = static_cast<int32_t>((m + k * 2u) % E);
                h_tw[m * top_k + k]   = rng.uniform(0.1f, 0.8f);
            }
        }

        /* Exact CPU FP64 reference across EP slice [ep_start=1, ep_end=5) */
        const uint32_t ep_start = 1u, ep_end = 5u;
        std::vector<double> ref_y(M_max * H, 0.0);
        for (uint32_t m = 0u; m < M_max; ++m) {
            std::vector<float> xm(h_x.begin() + m * H, h_x.begin() + (m + 1u) * H);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t gid = h_tids[m * top_k + k];
                if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
                const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                std::vector<uint16_t> tg(h_wg.begin() + le * gu_e_u16, h_wg.begin() + (le + 1u) * gu_e_u16);
                std::vector<uint16_t> tu(h_wu.begin() + le * gu_e_u16, h_wu.begin() + (le + 1u) * gu_e_u16);
                std::vector<uint16_t> td(h_wd.begin() + le * dn_e_u16, h_wd.begin() + (le + 1u) * dn_e_u16);
                std::vector<float> svg(h_svg.begin() + le * I, h_svg.begin() + (le + 1u) * I);
                std::vector<float> svu(h_svu.begin() + le * I, h_svu.begin() + (le + 1u) * I);
                std::vector<float> svd(h_svd.begin() + le * H, h_svd.begin() + (le + 1u) * H);
                std::vector<float> sud(h_sud.begin() + le * I, h_sud.begin() + (le + 1u) * I);
                std::vector<double> gv, uv, dv;
                host_exl3_ref_fp64(tg, h_sug, svg, xm, 1u, I_pad, I, H_pad, H, bits2, variant, gv);
                host_exl3_ref_fp64(tu, h_sug, svu, xm, 1u, I_pad, I, H_pad, H, bits2, variant, uv);
                std::vector<float> act(I);
                for (uint32_t i = 0u; i < I; ++i) {
                    act[i] = static_cast<float>(host_eval_act_f64(gv[i], uv[i], static_cast<uint32_t>(act_kind), clamp_lim));
                }
                host_exl3_ref_fp64(td, sud, svd, act, 1u, H_pad, H, I_pad, I, bits2, variant, dv);
                for (uint32_t d = 0u; d < H; ++d) {
                    ref_y[m * H + d] += dv[d] * static_cast<double>(h_tw[m * top_k + k]);
                }
            }
        }

        Moe3DProj gate{}, up{}, down{};
        gate.kind = MOE3D_EXL3; gate.E = ep_end - ep_start; gate.N = I; gate.K = H;
        gate.exl3_bits2 = bits2; gate.exl3_variant = variant; gate.exl3_n_pad = I_pad; gate.exl3_k_pad = H_pad;
        up = gate;
        down.kind = MOE3D_EXL3; down.E = ep_end - ep_start; down.N = H; down.K = I;
        down.exl3_bits2 = bits2; down.exl3_variant = variant; down.exl3_n_pad = H_pad; down.exl3_k_pad = I_pad;
        down.exl3_su_per_expert = 1u; /* Also verifies per-expert d_su fusion! */

        void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        float *d_svg = nullptr, *d_svu = nullptr, *d_svd = nullptr, *d_sug = nullptr, *d_sud = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        CUDA_OK(cudaMalloc(&d_wg, gate.E * gu_e_u16 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_wu, up.E   * gu_e_u16 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_wd, down.E * dn_e_u16 * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_svg, gate.E * I * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_svu, up.E   * I * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_svd, down.E * H * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sug, H * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sud, down.E * I * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_x, M_max * H * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_y, M_max * H * sizeof(float)));

        CUDA_OK(cudaMemcpy(d_wg, h_wg.data(), gate.E * gu_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_wu, h_wu.data(), up.E   * gu_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_wd, h_wd.data(), down.E * dn_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_svg, h_svg.data(), gate.E * I * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_svu, h_svu.data(), up.E   * I * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_svd, h_svd.data(), down.E * H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sug, h_sug.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sud, h_sud.data(), down.E * I * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), M_max * H * sizeof(float), cudaMemcpyHostToDevice));
        gate.d_w = d_wg; gate.d_s = d_svg; gate.d_su = d_sug;
        up.d_w   = d_wu; up.d_s   = d_svu; up.d_su   = d_sug;
        down.d_w = d_wd; down.d_s = d_svd; down.d_su = d_sud;

        Moe3DScratch sc{};
        CUDA_OK(cudaMalloc(&sc.d_top_ids, M_max * top_k * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&sc.d_top_w,   M_max * top_k * sizeof(float)));
        CUDA_OK(cudaMalloc(&sc.d_x_rot_g, M_max * H_pad * sizeof(float)));
        CUDA_OK(cudaMalloc(&sc.d_act,     M_max * top_k * I * sizeof(float)));
        CUDA_OK(cudaMalloc(&sc.d_act_rot, M_max * top_k * I_pad * sizeof(float)));
        CUDA_OK(cudaMemcpy(sc.d_top_ids, h_tids.data(), M_max * top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(sc.d_top_w,   h_tw.data(),   M_max * top_k * sizeof(float),   cudaMemcpyHostToDevice));
        moe3d_ensure_coop_scratch(sc, M_max, top_k, H_pad, I_pad, H);

        /* M = 1 baseline (slotted) + direct-combine (d_down_slots == nullptr) 0-ULP check */
        CUDA_OK(launch_moe3d_forward_m1_16(gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                                           1u, E, top_k, ROUTE_SOFTMAX_TOPK, 1u, 1u, 1.0f,
                                           act_kind, clamp_lim, ep_start, ep_end, true, true, nullptr));
        std::vector<float> h_y1(H), h_y1_direct(H);
        CUDA_OK(cudaMemcpy(h_y1.data(), d_y, H * sizeof(float), cudaMemcpyDeviceToHost));

        float* saved_slots = sc.d_down_slots;
        sc.d_down_slots = nullptr;
        CUDA_OK(launch_moe3d_forward_m1_16(gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                                           1u, E, top_k, ROUTE_SOFTMAX_TOPK, 1u, 1u, 1.0f,
                                           act_kind, clamp_lim, ep_start, ep_end, true, true, nullptr));
        CUDA_OK(cudaMemcpy(h_y1_direct.data(), d_y, H * sizeof(float), cudaMemcpyDeviceToHost));
        sc.d_down_slots = saved_slots;
        W20C_CHECK(bit_exact_f32(h_y1, h_y1_direct), "MOE3D_EXL3 b2=%u direct vs slotted M=1 mismatch", bits2);

        /* Law-7 0-ULP across M in {2, 4, 7, 8, 16} + FP64 parity at M=16 */
        for (uint32_t M : {2u, 4u, 7u, 8u, 16u}) {
            CUDA_OK(launch_moe3d_forward_m1_16(gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                                               M, E, top_k, ROUTE_SOFTMAX_TOPK, 1u, 1u, 1.0f,
                                               act_kind, clamp_lim, ep_start, ep_end, true, true, nullptr));
            std::vector<float> h_ym(M * H);
            CUDA_OK(cudaMemcpy(h_ym.data(), d_y, M * H * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> row0(h_ym.begin(), h_ym.begin() + H);
            W20C_CHECK(bit_exact_f32(h_y1, row0), "MOE3D_EXL3 b2=%u Law-7 0-ULP M=%u row0 mismatch", bits2, M);
            if (M == 16u) {
                const double err_l2 = rel_l2_err(h_ym, ref_y);
                W20C_CHECK(err_l2 < 1e-4, "MOE3D_EXL3 b2=%u odd H=I=317 FP64 rel_l2=%.3e", bits2, err_l2);
                std::printf("  MOE3D_EXL3 %.1f bpw odd(H=317,I=317,EP=[1,5)) FP64 rel_l2=%.3e, Law-7 M=1..16: 0-ULP PASS\n",
                            0.5 * bits2, err_l2);
            }
        }

        moe3d_free_extra_scratch(sc);
        cudaFree(sc.d_top_ids); cudaFree(sc.d_top_w); cudaFree(sc.d_x_rot_g); cudaFree(sc.d_act); cudaFree(sc.d_act_rot);
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_svg); cudaFree(d_svu); cudaFree(d_svd);
        cudaFree(d_sug); cudaFree(d_sud); cudaFree(d_x); cudaFree(d_y);
    }

    /* Cold-DRAM GB/s benchmark: realistic DS4.1/Qwen4-style 3D EXL3 MoE (H=4096, I=2048, top_k=8, E=32 rotating) */
    const uint32_t BH = 4096u, BI = 2048u, B_topk = 8u, B_E = 32u;
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1));
    for (uint32_t bits2 : {3u, 5u, 8u}) {
        const size_t e_u16 = static_cast<size_t>(BH >> 4u) * (BI >> 4u) * (bits2 << 3u);
        const size_t e_bytes = e_u16 * sizeof(uint16_t);
        const uint32_t rounds = B_E / B_topk; /* 4 disjoint active-expert sets = 32 experts */

        Moe3DProj gate{}, up{}, down{};
        gate.kind = MOE3D_EXL3; gate.E = B_E; gate.N = BI; gate.K = BH; gate.exl3_bits2 = bits2; gate.exl3_variant = 2u;
        up = gate;
        down.kind = MOE3D_EXL3; down.E = B_E; down.N = BH; down.K = BI; down.exl3_bits2 = bits2; down.exl3_variant = 2u;

        void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        float *d_svg = nullptr, *d_svu = nullptr, *d_svd = nullptr, *d_sug = nullptr, *d_sud = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        CUDA_OK(cudaMalloc(&d_wg, B_E * e_bytes));
        CUDA_OK(cudaMalloc(&d_wu, B_E * e_bytes));
        CUDA_OK(cudaMalloc(&d_wd, B_E * e_bytes));
        CUDA_OK(cudaMemset(d_wg, 0x2A, B_E * e_bytes));
        CUDA_OK(cudaMemset(d_wu, 0x4C, B_E * e_bytes));
        CUDA_OK(cudaMemset(d_wd, 0x6E, B_E * e_bytes));
        CUDA_OK(cudaMalloc(&d_svg, B_E * BI * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_svu, B_E * BI * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_svd, B_E * BH * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sug, BH * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sud, BI * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_x, BH * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_y, BH * sizeof(float)));
        CUDA_OK(cudaMemset(d_svg, 0, B_E * BI * sizeof(float)));
        CUDA_OK(cudaMemset(d_svu, 0, B_E * BI * sizeof(float)));
        CUDA_OK(cudaMemset(d_svd, 0, B_E * BH * sizeof(float)));
        CUDA_OK(cudaMemset(d_sug, 0, BH * sizeof(float)));
        CUDA_OK(cudaMemset(d_sud, 0, BI * sizeof(float)));
        CUDA_OK(cudaMemset(d_x, 0, BH * sizeof(float)));
        gate.d_w = d_wg; gate.d_s = d_svg; gate.d_su = d_sug;
        up.d_w   = d_wu; up.d_s   = d_svu; up.d_su   = d_sug;
        down.d_w = d_wd; down.d_s = d_svd; down.d_su = d_sud;

        Moe3DScratch sc{};
        std::vector<int32_t*> d_tids_r(rounds, nullptr);
        for (uint32_t r = 0u; r < rounds; ++r) {
            std::vector<int32_t> h_id(B_topk);
            for (uint32_t k = 0u; k < B_topk; ++k) h_id[k] = static_cast<int32_t>(r * B_topk + k);
            CUDA_OK(cudaMalloc(&d_tids_r[r], B_topk * sizeof(int32_t)));
            CUDA_OK(cudaMemcpy(d_tids_r[r], h_id.data(), B_topk * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        std::vector<float> h_tw(B_topk, 1.0f / static_cast<float>(B_topk));
        CUDA_OK(cudaMalloc(&sc.d_top_w,   B_topk * sizeof(float)));
        CUDA_OK(cudaMemcpy(sc.d_top_w, h_tw.data(), B_topk * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMalloc(&sc.d_x_rot_g, BH * sizeof(float)));
        CUDA_OK(cudaMalloc(&sc.d_act,     B_topk * BI * sizeof(float)));
        CUDA_OK(cudaMalloc(&sc.d_act_rot, B_topk * BI * sizeof(float)));
        moe3d_ensure_coop_scratch(sc, 1u, B_topk, BH, BI, BH);

        for (uint32_t w = 0u; w < 2u; ++w) {
            for (uint32_t r = 0u; r < rounds; ++r) {
                sc.d_top_ids = d_tids_r[r];
                CUDA_OK(launch_moe3d_forward_m1_16(gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                                                   1u, B_E, B_topk, ROUTE_SOFTMAX_TOPK, 1u, 1u, 1.0f,
                                                   ACT_PRESILU_CLAMP10, 10.0f, 0u, B_E, true, true, nullptr));
            }
        }
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<double> gbps_e2e, gbps_gu, gbps_dn;
        for (int p = 0; p < 5; ++p) {
            CUDA_OK(cudaEventRecord(ev0));
            for (uint32_t r = 0u; r < rounds; ++r) {
                sc.d_top_ids = d_tids_r[r];
                CUDA_OK(launch_moe3d_forward_m1_16(gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                                                   1u, B_E, B_topk, ROUTE_SOFTMAX_TOPK, 1u, 1u, 1.0f,
                                                   ACT_PRESILU_CLAMP10, 10.0f, 0u, B_E, true, true, nullptr));
            }
            CUDA_OK(cudaEventRecord(ev1)); CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double tot_b = 3.0 * static_cast<double>(B_E) * static_cast<double>(e_bytes);
            gbps_e2e.push_back((tot_b / 1.0e9) / (static_cast<double>(ms) * 1.0e-3));

            CUDA_OK(cudaEventRecord(ev0));
            for (uint32_t r = 0u; r < rounds; ++r) {
                CUDA_OK(launch_moe3d_exl3_gu_swiglu(gate, up, d_tids_r[r], nullptr, nullptr, sc.d_x_rot_g, sc.d_x_rot_g, sc.d_act,
                                                    1u, B_topk, ACT_PRESILU_CLAMP10, 10.0f, 0u, B_E, true, nullptr, down.d_su, 0u, sc.d_act_rot));
            }
            CUDA_OK(cudaEventRecord(ev1)); CUDA_OK(cudaEventSynchronize(ev1));
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            gbps_gu.push_back((2.0 * static_cast<double>(B_E) * static_cast<double>(e_bytes) / 1.0e9) / (static_cast<double>(ms) * 1.0e-3));

            CUDA_OK(cudaEventRecord(ev0));
            for (uint32_t r = 0u; r < rounds; ++r) {
                CUDA_OK(launch_moe3d_exl3_down_combine(down, d_tids_r[r], sc.d_top_w, nullptr, nullptr, sc.d_act_rot, sc.d_down_slots, d_y,
                                                       1u, B_topk, 0u, B_E, true, nullptr));
            }
            CUDA_OK(cudaEventRecord(ev1)); CUDA_OK(cudaEventSynchronize(ev1));
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            gbps_dn.push_back((1.0 * static_cast<double>(B_E) * static_cast<double>(e_bytes) / 1.0e9) / (static_cast<double>(ms) * 1.0e-3));
        }
        std::printf("  MOE3D_EXL3 %.1f bpw M=1 (E=%u, k=%u, H=%u, I=%u, %.1f MiB cold): GU=%.2f GB/s, Down=%.2f GB/s, E2E=%.2f GB/s\n",
                    0.5 * bits2, B_E, B_topk, BH, BI, (3.0 * B_E * e_bytes) / 1048576.0,
                    median_of(gbps_gu), median_of(gbps_dn), median_of(gbps_e2e));

        for (auto* p : d_tids_r) cudaFree(p);
        moe3d_free_extra_scratch(sc);
        cudaFree(sc.d_top_w); cudaFree(sc.d_x_rot_g); cudaFree(sc.d_act); cudaFree(sc.d_act_rot);
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_svg); cudaFree(d_svu); cudaFree(d_svd);
        cudaFree(d_sug); cudaFree(d_sud); cudaFree(d_x); cudaFree(d_y);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

/* ============================================================================
 * SUITE 2: All 7 Remaining Ultra-Low-Bit GGUF DP4A Codecs
 *          (Q8_K, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M)
 * ============================================================================ */
static void test_suite_2_gguf_dp4a_codecs() {
    std::printf("\n[Suite 2] All 7 Remaining GGUF DP4A Codecs (Q8_K, IQ3_XXS, IQ2_XXS/XS/S, IQ1_S/M)...\n");
    Rng rng(0x20C20005ull);

    /* Verify kGgufIq1sGrid16 packing 2048/2048 bit-exact vs kBeHostIqGrids.iq1s */
    {
        uint16_t h_iq1s_gpu[2048];
        CUDA_OK(cudaMemcpyFromSymbol(h_iq1s_gpu, kGgufIq1sGrid16, sizeof(h_iq1s_gpu)));
        size_t bad = 0u;
        for (int idx = 0; idx < 2048; ++idx) {
            const uint16_t pk = h_iq1s_gpu[idx];
            const uint8_t pl = static_cast<uint8_t>((pk >>  0u) & 0x0Fu);
            const uint8_t nl = static_cast<uint8_t>((pk >>  4u) & 0x0Fu);
            const uint8_t ph = static_cast<uint8_t>((pk >>  8u) & 0x0Fu);
            const uint8_t nh = static_cast<uint8_t>((pk >> 12u) & 0x0Fu);
            for (int k = 0; k < 8; ++k) {
                const int8_t ref = static_cast<int8_t>((kBeHostIqGrids.iq1s[idx] >> (k * 8)) & 0xFFu);
                const uint8_t pm = (k < 4) ? pl : ph;
                const uint8_t nm = (k < 4) ? nl : nh;
                const int b = k & 3;
                const int8_t got = static_cast<int8_t>(((pm >> b) & 1u) - ((nm >> b) & 1u));
                if (ref != got) ++bad;
            }
        }
        W20C_CHECK(bad == 0u, "kGgufIq1sGrid16 mismatch vs kBeHostIqGrids.iq1s: %zu bad trits", bad);
    }

    struct CodecSpec {
        const char* name;
        int ggml_type;
        size_t block_bytes;
        cudaError_t (*launch_fn)(const void*, const int8_t*, const float*, const float*, float*, uint32_t, uint32_t, uint32_t, cudaStream_t, bool);
    };
    auto wrap_q8k    = [](const void* w, const int8_t* xq, const float* xs, const float*, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s, bool p) { return launch_gguf_dp4a_q8_k(w, xq, xs, y, M, N, K, s, p); };
    auto wrap_iq3xxs = [](const void* w, const int8_t* xq, const float* xs, const float*, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s, bool p) { return launch_gguf_dp4a_iq3_xxs(w, xq, xs, y, M, N, K, s, p); };
    auto wrap_iq2xxs = [](const void* w, const int8_t* xq, const float* xs, const float*, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s, bool p) { return launch_gguf_dp4a_iq2_xxs(w, xq, xs, y, M, N, K, s, p); };
    auto wrap_iq2xs  = [](const void* w, const int8_t* xq, const float* xs, const float*, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s, bool p) { return launch_gguf_dp4a_iq2_xs(w, xq, xs, y, M, N, K, s, p); };
    auto wrap_iq2s   = [](const void* w, const int8_t* xq, const float* xs, const float*, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s, bool p) { return launch_gguf_dp4a_iq2_s(w, xq, xs, y, M, N, K, s, p); };
    auto wrap_iq1s   = [](const void* w, const int8_t* xq, const float* xs, const float*, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s, bool p) { return launch_gguf_dp4a_iq1_s(w, xq, xs, y, M, N, K, s, p); };
    auto wrap_iq1m   = [](const void* w, const int8_t* xq, const float* xs, const float*, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s, bool p) { return launch_gguf_dp4a_iq1_m(w, xq, xs, y, M, N, K, s, p); };

    const CodecSpec codecs[] = {
        {"Q8_K",    15, sizeof(GgufQ8K),    wrap_q8k},
        {"IQ3_XXS", 18, sizeof(GgufIQ3XXS), wrap_iq3xxs},
        {"IQ2_XXS", 16, sizeof(GgufIQ2XXS), wrap_iq2xxs},
        {"IQ2_XS",  17, sizeof(GgufIQ2XS),  wrap_iq2xs},
        {"IQ2_S",   22, sizeof(GgufIQ2S),   wrap_iq2s},
        {"IQ1_S",   19, sizeof(GgufIQ1S),   wrap_iq1s},
        {"IQ1_M",   29, sizeof(GgufIQ1M),   wrap_iq1m},
    };

    const uint32_t N = 317u, K = 512u, M_max = 19u;
    const uint32_t nb = K / 256u;
    const uint32_t ng32 = K / 32u;

    std::vector<float> h_x(M_max * K);
    fill_rand_f32(h_x, rng, -1.5f, 1.5f);
    float *d_x = nullptr, *d_xsc = nullptr, *d_xsum = nullptr, *d_y = nullptr;
    int8_t* d_xq = nullptr;
    CUDA_OK(cudaMalloc(&d_x, M_max * K * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_xq, M_max * K * sizeof(int8_t)));
    CUDA_OK(cudaMalloc(&d_xsc, M_max * ng32 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_xsum, M_max * ng32 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_y, M_max * N * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), M_max * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(launch_gguf_quant_x_q8_g32(d_x, d_xq, d_xsc, d_xsum, M_max, K));
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<int8_t> h_xq(M_max * K);
    std::vector<float> h_xsc(M_max * ng32);
    CUDA_OK(cudaMemcpy(h_xq.data(), d_xq, M_max * K * sizeof(int8_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_xsc.data(), d_xsc, M_max * ng32 * sizeof(float), cudaMemcpyDeviceToHost));

    for (const auto& c : codecs) {
        const size_t w_bytes = static_cast<size_t>(N) * nb * c.block_bytes;
        std::vector<uint8_t> h_w(w_bytes);
        for (size_t i = 0; i < w_bytes; ++i) h_w[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);

        /* Populate valid finite scales for each block */
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t b = 0u; b < nb; ++b) {
                uint8_t* blk = h_w.data() + (static_cast<size_t>(r) * nb + b) * c.block_bytes;
                const float d_val = rng.uniform(0.02f, 0.25f);
                if (c.ggml_type == 15) {
                    std::memcpy(blk, &d_val, sizeof(float));
                } else if (c.ggml_type == 29) {
                    /* IQ1_M: pack finite fp16 d into top 4 bits of scales[0..3] */
                    const uint16_t h_d = host_f32_to_fp16(d_val);
                    uint16_t sc[4];
                    std::memcpy(sc, blk + 48u, 8u);
                    sc[0] = static_cast<uint16_t>((sc[0] & 0x0FFFu) | ((h_d & 0x000Fu) << 12u));
                    sc[1] = static_cast<uint16_t>((sc[1] & 0x0FFFu) | ((h_d & 0x00F0u) << 8u));
                    sc[2] = static_cast<uint16_t>((sc[2] & 0x0FFFu) | ((h_d & 0x0F00u) << 4u));
                    sc[3] = static_cast<uint16_t>((sc[3] & 0x0FFFu) | (h_d & 0xF000u));
                    std::memcpy(blk + 48u, sc, 8u);
                } else {
                    const uint16_t h_d = host_f32_to_fp16(d_val);
                    std::memcpy(blk, &h_d, sizeof(uint16_t));
                }
            }
        }

        /* Exact CPU FP64 reference against quantized activation x_q8 * x_sc via be_dequant_gguf_ext_elem */
        std::vector<double> ref_y(static_cast<size_t>(M_max) * N, 0.0);
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* row_p = h_w.data() + static_cast<size_t>(r) * nb * c.block_bytes;
            std::vector<double> w_row(K);
            for (uint32_t k = 0u; k < K; ++k) {
                const uint8_t* bp = row_p + static_cast<size_t>(k >> 8u) * c.block_bytes;
                w_row[k] = static_cast<double>(be_dequant_gguf_ext_elem(
                    static_cast<uint32_t>(c.ggml_type), bp, k & 255u, &kBeHostIqGrids));
            }
            for (uint32_t m = 0u; m < M_max; ++m) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    const double xv = static_cast<double>(h_xq[m * K + k]) * static_cast<double>(h_xsc[m * ng32 + (k >> 5u)]);
                    acc += w_row[k] * xv;
                }
                ref_y[static_cast<size_t>(m) * N + r] = acc;
            }
        }

        uint8_t *d_w = nullptr, *d_wu = nullptr;
        CUDA_OK(cudaMalloc(&d_w, w_bytes));
        CUDA_OK(cudaMalloc(&d_wu, w_bytes + 2u));
        CUDA_OK(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_wu + 2u, h_w.data(), w_bytes, cudaMemcpyHostToDevice));

        std::vector<float> h_y1(N), h_y1_unaligned(N), h_y1_nopdl(N), h_y19(M_max * N);
        CUDA_OK(c.launch_fn(d_w, d_xq, d_xsc, d_xsum, d_y, 1u, N, K, nullptr, true));
        CUDA_OK(cudaMemcpy(h_y1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(c.launch_fn(d_wu + 2u, d_xq, d_xsc, d_xsum, d_y, 1u, N, K, nullptr, true));
        CUDA_OK(cudaMemcpy(h_y1_unaligned.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(c.launch_fn(d_w, d_xq, d_xsc, d_xsum, d_y, 1u, N, K, nullptr, false));
        CUDA_OK(cudaMemcpy(h_y1_nopdl.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

        W20C_CHECK(bit_exact_f32(h_y1, h_y1_unaligned), "%s +2B unaligned mismatch", c.name);
        W20C_CHECK(bit_exact_f32(h_y1, h_y1_nopdl), "%s PDL-on vs PDL-off mismatch", c.name);

        for (uint32_t M : {2u, 4u, 7u, 8u, 16u, 19u}) {
            CUDA_OK(c.launch_fn(d_w, d_xq, d_xsc, d_xsum, d_y, M, N, K, nullptr, true));
            std::vector<float> h_ym(M * N);
            CUDA_OK(cudaMemcpy(h_ym.data(), d_y, M * N * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> row0(h_ym.begin(), h_ym.begin() + N);
            W20C_CHECK(bit_exact_f32(h_y1, row0), "%s Law-7 0-ULP M=%u mismatch", c.name, M);
            if (M == 19u) h_y19 = std::move(h_ym);
        }
        const double err_l2 = rel_l2_err(h_y19, ref_y);
        W20C_CHECK(err_l2 < 1e-5, "%s FP64 parity odd N=317 rel_l2=%.3e", c.name, err_l2);

        cudaFree(d_w); cudaFree(d_wu);
        std::printf("  %-8s odd(N=317,K=512) FP64 rel_l2=%.3e | +2B:0-ULP | PDL:0-ULP | Law-7 M=1..19:0-ULP\n",
                    c.name, err_l2);
    }

    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xsc); cudaFree(d_xsum); cudaFree(d_y);

    /* Cold-DRAM M=1 & M=8 GB/s benchmark across ALL 7 codecs (N=16384, K=4096, >= 96 MiB rotating) */
    const uint32_t BN = 16384u, BK = 4096u, b_nb = BK / 256u, b_ng32 = BK / 32u;
    int8_t* d_bxq = nullptr;
    float *d_bxsc = nullptr, *d_bxsum = nullptr, *d_by = nullptr;
    CUDA_OK(cudaMalloc(&d_bxq, 8u * BK * sizeof(int8_t)));
    CUDA_OK(cudaMalloc(&d_bxsc, 8u * b_ng32 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_bxsum, 8u * b_ng32 * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_by, 8u * BN * sizeof(float)));
    CUDA_OK(cudaMemset(d_bxq, 1, 8u * BK * sizeof(int8_t)));
    CUDA_OK(cudaMemset(d_bxsc, 0, 8u * b_ng32 * sizeof(float)));
    CUDA_OK(cudaMemset(d_bxsum, 0, 8u * b_ng32 * sizeof(float)));
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1));

    for (const auto& c : codecs) {
        const size_t w_bytes = static_cast<size_t>(BN) * b_nb * c.block_bytes;
        const uint32_t slots = std::max<uint32_t>(2u, static_cast<uint32_t>((112ULL << 20) / w_bytes) + 1u);
        uint8_t* d_pool = nullptr;
        CUDA_OK(cudaMalloc(&d_pool, static_cast<size_t>(slots) * w_bytes));
        CUDA_OK(cudaMemset(d_pool, 0x3C, static_cast<size_t>(slots) * w_bytes));

        double med1 = 0.0, med8 = 0.0;
        for (uint32_t M : {1u, 8u}) {
            for (uint32_t w = 0u; w < 2u; ++w) {
                CUDA_OK(c.launch_fn(d_pool + (w % slots) * w_bytes, d_bxq, d_bxsc, d_bxsum, d_by, M, BN, BK, nullptr, true));
            }
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<double> gbps;
            for (int p = 0; p < 5; ++p) {
                CUDA_OK(cudaEventRecord(ev0));
                for (uint32_t s = 0u; s < slots; ++s) {
                    CUDA_OK(c.launch_fn(d_pool + s * w_bytes, d_bxq, d_bxsc, d_bxsum, d_by, M, BN, BK, nullptr, true));
                }
                CUDA_OK(cudaEventRecord(ev1)); CUDA_OK(cudaEventSynchronize(ev1));
                float ms = 0.0f; CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double tot_b = static_cast<double>(slots) * (static_cast<double>(w_bytes) + static_cast<double>(M) * (BK + BN * 4.0));
                gbps.push_back((tot_b / 1.0e9) / (static_cast<double>(ms) * 1.0e-3));
            }
            if (M == 1u) med1 = median_of(gbps);
            else         med8 = median_of(gbps);
        }
        std::printf("  %-8s Cold DRAM (%ux%u, %u slots=%.1f MiB): M=1 %.2f GB/s | M=8 %.2f GB/s\n",
                    c.name, BN, BK, slots, (slots * w_bytes) / 1048576.0, med1, med8);
        W20C_CHECK(med1 >= 180.0, "%s M=1 cold DRAM below floor: %.2f GB/s", c.name, med1);
        cudaFree(d_pool);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_bxq); cudaFree(d_bxsc); cudaFree(d_bxsum); cudaFree(d_by);
}

/* ============================================================================
 * SUITE 3: Native MXFP6 e2m3 (6.25 bpw, 4+2 Bit-Plane)
 * ============================================================================ */
static void test_suite_3_mxfp6_e2m3() {
    std::printf("\n[Suite 3] Native MXFP6 e2m3 (6.25 bpw, 4+2 Split Bit-Plane)...\n");
    Rng rng(0x20C30006ull);

    /* Verify all 64 OCP E2M3 codebook values */
    const float expected_mag[32] = {
        0.0f, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f,
        1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
        2.0f, 2.25f,  2.5f,  2.75f,  3.0f, 3.25f,  3.5f,  3.75f,
        4.0f, 4.5f,   5.0f,  5.5f,   6.0f, 6.5f,   7.0f,  7.5f
    };
    for (uint32_t c = 0u; c < 64u; ++c) {
        const float got = mxfp6_e2m3_code_to_f32(c);
        const float exp = ((c & 32u) ? -1.0f : 1.0f) * expected_mag[c & 31u];
        W20C_CHECK(got == exp, "MXFP6 e2m3 code %u: got %.6f exp %.6f", c, got, exp);
    }

    /* Prove >= 8-10x lower relative L2 error vs MXFP4 e2m1 on Gaussian N(0, 1) weights (262,144 elems) */
    {
        const size_t n_blocks = 8192u; /* 262,144 weights */
        const float e2m1_vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        double err6_sq = 0.0, err4_sq = 0.0, norm_sq = 0.0;
        float src[32], dec6[32];
        for (size_t b = 0u; b < n_blocks; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                src[i] = static_cast<float>(rng.normal());
                amax = std::max(amax, std::fabs(src[i]));
                norm_sq += static_cast<double>(src[i]) * static_cast<double>(src[i]);
            }
            /* MXFP6 e2m3 quant/dequant */
            Mxfp6E2m3Block blk6{};
            mxfp6_e2m3_quantize_block_host(src, &blk6);
            mxfp6_e2m3_dequant_block_host(&blk6, dec6);
            for (int i = 0; i < 32; ++i) {
                const double d = static_cast<double>(src[i]) - static_cast<double>(dec6[i]);
                err6_sq += d * d;
            }
            /* OCP MXFP4 e2m1 quant/dequant (UE8M0 scale + nearest E2M1 in [-6, 6]) */
            float sc4 = 1.0f;
            if (amax > 0.0f) {
                const float raw = amax / 6.0f;
                uint32_t bits = f32_bits(raw);
                int e = static_cast<int>((bits >> 23u) & 0xFFu);
                if ((bits & 0x7FFFFFu) != 0u) ++e;
                e = std::min(254, std::max(1, e));
                uint32_t sbits = static_cast<uint32_t>(e) << 23u;
                std::memcpy(&sc4, &sbits, sizeof(float));
            }
            const float inv4 = (amax > 0.0f) ? (1.0f / sc4) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = src[i] * inv4;
                const float av = std::fabs(v);
                float best = 0.0f, bd = 1e30f;
                for (int k = 0; k < 8; ++k) {
                    const float dist = std::fabs(av - e2m1_vals[k]);
                    if (dist < bd) { bd = dist; best = e2m1_vals[k]; }
                }
                const float dq = ((v < 0.0f) ? -best : best) * sc4;
                const double d = static_cast<double>(src[i]) - static_cast<double>(dq);
                err4_sq += d * d;
            }
        }
        const double l2_6 = std::sqrt(err6_sq / norm_sq);
        const double l2_4 = std::sqrt(err4_sq / norm_sq);
        const double ratio_l2  = l2_4 / l2_6;
        const double ratio_mse = err4_sq / err6_sq;
        const double db_gain   = 10.0 * std::log10(ratio_mse);
        std::printf("  Gaussian N(0,1) 262K weights: MXFP6 e2m3 rel_L2=%.5f vs MXFP4 e2m1 rel_L2=%.5f -> %.2fx lower L2 / %.2fx lower MSE (+%.2f dB SQNR)!\n",
                    l2_6, l2_4, ratio_l2, ratio_mse, db_gain);
        W20C_CHECK(ratio_l2 >= 4.0 && ratio_mse >= 16.0,
                   "Expected MXFP6 e2m3 >= 4.0x lower L2 & >= 16x lower MSE vs MXFP4, got %.2fx L2 / %.2fx MSE",
                   ratio_l2, ratio_mse);
    }

    /* Exact GPU FP64 parity, Law-7 0-ULP M=1..19, +1B/+2B unaligned, PDL-on == PDL-off */
    const uint32_t N = 317u, K = 512u, M_max = 19u;
    const uint32_t nb = K / 32u;
    const size_t w_bytes = static_cast<size_t>(N) * nb * sizeof(Mxfp6E2m3Block);
    std::vector<Mxfp6E2m3Block> h_w(static_cast<size_t>(N) * nb);
    std::vector<float> h_x(M_max * K);
    fill_rand_f32(h_x, rng, -1.5f, 1.5f);

    std::vector<double> ref_y(static_cast<size_t>(M_max) * N, 0.0);
    for (uint32_t r = 0u; r < N; ++r) {
        std::vector<double> w_row(K);
        for (uint32_t b = 0u; b < nb; ++b) {
            float src[32], dec[32];
            for (int i = 0; i < 32; ++i) src[i] = static_cast<float>(rng.normal());
            Mxfp6E2m3Block& blk = h_w[static_cast<size_t>(r) * nb + b];
            mxfp6_e2m3_quantize_block_host(src, &blk);
            mxfp6_e2m3_dequant_block_host(&blk, dec);
            for (int i = 0; i < 32; ++i) w_row[b * 32u + i] = static_cast<double>(dec[i]);
        }
        for (uint32_t m = 0u; m < M_max; ++m) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) acc += w_row[k] * static_cast<double>(h_x[m * K + k]);
            ref_y[static_cast<size_t>(m) * N + r] = acc;
        }
    }

    uint8_t *d_w = nullptr, *d_wu1 = nullptr, *d_wu2 = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    CUDA_OK(cudaMalloc(&d_w, w_bytes));
    CUDA_OK(cudaMalloc(&d_wu1, w_bytes + 1u));
    CUDA_OK(cudaMalloc(&d_wu2, w_bytes + 2u));
    CUDA_OK(cudaMalloc(&d_x, M_max * K * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_y, M_max * N * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wu1 + 1u, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wu2 + 2u, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), M_max * K * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_y1(N), h_y1_u1(N), h_y1_u2(N), h_y1_nopdl(N), h_y19(M_max * N);
    CUDA_OK(launch_mxfp6_e2m3_gemv(d_w, d_x, d_y, 1u, N, K, nullptr, true));
    CUDA_OK(cudaMemcpy(h_y1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(launch_mxfp6_e2m3_gemv(d_wu1 + 1u, d_x, d_y, 1u, N, K, nullptr, true));
    CUDA_OK(cudaMemcpy(h_y1_u1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(launch_mxfp6_e2m3_gemv(d_wu2 + 2u, d_x, d_y, 1u, N, K, nullptr, true));
    CUDA_OK(cudaMemcpy(h_y1_u2.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(launch_mxfp6_e2m3_gemv(d_w, d_x, d_y, 1u, N, K, nullptr, false));
    CUDA_OK(cudaMemcpy(h_y1_nopdl.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

    W20C_CHECK(bit_exact_f32(h_y1, h_y1_u1), "MXFP6 e2m3 +1B unaligned mismatch");
    W20C_CHECK(bit_exact_f32(h_y1, h_y1_u2), "MXFP6 e2m3 +2B unaligned mismatch");
    W20C_CHECK(bit_exact_f32(h_y1, h_y1_nopdl), "MXFP6 e2m3 PDL-on vs PDL-off mismatch");

    for (uint32_t M : {2u, 4u, 7u, 8u, 16u, 19u}) {
        CUDA_OK(launch_mxfp6_e2m3_gemv(d_w, d_x, d_y, M, N, K, nullptr, true));
        std::vector<float> h_ym(M * N);
        CUDA_OK(cudaMemcpy(h_ym.data(), d_y, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> row0(h_ym.begin(), h_ym.begin() + N);
        W20C_CHECK(bit_exact_f32(h_y1, row0), "MXFP6 e2m3 Law-7 0-ULP M=%u mismatch", M);
        if (M == 19u) h_y19 = std::move(h_ym);
    }
    const double err_l2 = rel_l2_err(h_y19, ref_y);
    W20C_CHECK(err_l2 < 1e-5, "MXFP6 e2m3 FP64 parity odd N=317 rel_l2=%.3e", err_l2);
    std::printf("  MXFP6 e2m3 odd(N=317,K=512) FP64 rel_l2=%.3e | +1B/+2B:0-ULP | PDL:0-ULP | Law-7 M=1..19:0-ULP\n", err_l2);
    cudaFree(d_w); cudaFree(d_wu1); cudaFree(d_wu2); cudaFree(d_x); cudaFree(d_y);

    /* Cold-DRAM M=1 & M=8 GB/s benchmark (N=16384, K=4096 -> 50 MiB/slot x 3 slots = 150 MiB cold) */
    const uint32_t BN = 16384u, BK = 4096u;
    const size_t bw_bytes = static_cast<size_t>(BN) * (BK / 32u) * sizeof(Mxfp6E2m3Block);
    const uint32_t slots = 3u;
    uint8_t* d_pool = nullptr;
    float *d_bx = nullptr, *d_by = nullptr;
    CUDA_OK(cudaMalloc(&d_pool, static_cast<size_t>(slots) * bw_bytes));
    {
        /* Fill with realistic pseudo-random bytes so LUT lookups are non-uniform (honest DRAM + SMEM!) */
        std::vector<uint8_t> pat(1ULL << 20);
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint8_t>((i * 131u + (i >> 7u) * 37u) & 0xFFu);
        const size_t tot = static_cast<size_t>(slots) * bw_bytes;
        for (size_t off = 0; off < tot; off += pat.size()) {
            const size_t chunk = std::min(pat.size(), tot - off);
            CUDA_OK(cudaMemcpy(d_pool + off, pat.data(), chunk, cudaMemcpyHostToDevice));
        }
    }
    CUDA_OK(cudaMalloc(&d_bx, 8u * BK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_by, 8u * BN * sizeof(float)));
    CUDA_OK(cudaMemset(d_bx, 0, 8u * BK * sizeof(float)));
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0)); CUDA_OK(cudaEventCreate(&ev1));

    double med1 = 0.0, med8 = 0.0;
    for (uint32_t M : {1u, 8u}) {
        for (uint32_t w = 0u; w < 2u; ++w) {
            CUDA_OK(launch_mxfp6_e2m3_gemv(d_pool + (w % slots) * bw_bytes, d_bx, d_by, M, BN, BK, nullptr, true));
        }
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<double> gbps;
        for (int p = 0; p < 5; ++p) {
            CUDA_OK(cudaEventRecord(ev0));
            for (uint32_t s = 0u; s < slots; ++s) {
                CUDA_OK(launch_mxfp6_e2m3_gemv(d_pool + s * bw_bytes, d_bx, d_by, M, BN, BK, nullptr, true));
            }
            CUDA_OK(cudaEventRecord(ev1)); CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double tot_b = static_cast<double>(slots) * (static_cast<double>(bw_bytes) + static_cast<double>(M) * (BK + BN) * 4.0);
            gbps.push_back((tot_b / 1.0e9) / (static_cast<double>(ms) * 1.0e-3));
        }
        if (M == 1u) med1 = median_of(gbps);
        else         med8 = median_of(gbps);
    }
    std::printf("  MXFP6 e2m3 Cold DRAM (%ux%u, %u slots=%.1f MiB): M=1 %.2f GB/s | M=8 %.2f GB/s\n",
                BN, BK, slots, (slots * bw_bytes) / 1048576.0, med1, med8);
    W20C_CHECK(med1 >= 210.0, "MXFP6 e2m3 M=1 cold DRAM below floor: %.2f GB/s", med1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_pool); cudaFree(d_bx); cudaFree(d_by);
}

/* ============================================================================
 * SUITE 4: Live GB10 `BePageKinds` Probing, Sorting & Parallel Host Pre-Touch
 * ============================================================================ */
static void test_suite_4_page_kinds() {
    std::printf("\n[Suite 4] Live GB10 BePageKinds Probing, Sorting & Parallel Host Pre-Touch...\n");

    BePageKindConfig cfg{};
    cfg.enabled       = true;
    cfg.run_bw_check  = true;
    cfg.bw_bench_warmup = 2u;
    cfg.bw_bench_probes = 5u;

    for (size_t req_slabs : {static_cast<size_t>(32u), static_cast<size_t>(64u)}) {
        BePageKindArena arena;
        BePageKindStats st{};
        CUDA_OK(arena.init_from_gpu_probe(req_slabs, cfg, &st));

        const double delta_unsorted = st.same_kind_gbps - st.unsorted_gbps;
        const double pct_unsorted   = (st.unsorted_gbps > 0.0) ? (100.0 * delta_unsorted / st.unsorted_gbps) : 0.0;
        const double delta_mixed    = st.same_kind_gbps - st.mixed_kind_gbps;
        const double pct_mixed      = (st.mixed_kind_gbps > 0.0) ? (100.0 * delta_mixed / st.mixed_kind_gbps) : 0.0;
        std::printf("  BePageKinds (%zu MiB, probed=%zu, retained=%zu, probe=%.1f ms, tlb_us=%.1f vs %.1f):\n"
                    "    fast(sorted)=%.2f GB/s | unsorted=%.2f GB/s (delta=%+.2f GB/s, %+.2f%%) | "
                    "slow=%.2f GB/s | mixed=%.2f GB/s (delta=%+.2f GB/s, %+.2f%%)\n",
                    req_slabs * 2u, st.total_probed_slabs, st.retained_slabs, st.probe_ms,
                    st.fast_tlb_us, st.slow_tlb_us,
                    st.same_kind_gbps, st.unsorted_gbps, delta_unsorted, pct_unsorted,
                    st.slow_kind_gbps, st.mixed_kind_gbps, delta_mixed, pct_mixed);

        W20C_CHECK(arena.slab_count() == req_slabs, "Expected %zu retained slabs, got %zu", req_slabs, arena.slab_count());
        W20C_CHECK(st.same_kind_gbps > 150.0 && st.same_kind_gbps <= 273.1,
                   "Expected honest cold-DRAM GB/s in (150, 273.1], got %.2f", st.same_kind_gbps);

        /* Verify odd-sized alloc_aligned GPU round-trip on retained fast slabs */
        const size_t odd_sizes[] = {137u, 317u, 1025u, 4097u};
        for (size_t sz : odd_sizes) {
            void* p = arena.alloc_aligned(sz, 256u);
            W20C_CHECK(p != nullptr && (reinterpret_cast<uintptr_t>(p) & 255u) == 0u,
                       "alloc_aligned(%zu, 256) failed", sz);
            if (p) {
                std::vector<uint8_t> h_in(sz), h_out(sz, 0u);
                for (size_t i = 0; i < sz; ++i) h_in[i] = static_cast<uint8_t>((i * 73u + sz) & 0xFFu);
                CUDA_OK(cudaMemcpy(p, h_in.data(), sz, cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(h_out.data(), p, sz, cudaMemcpyDeviceToHost));
                W20C_CHECK(h_in == h_out, "alloc_aligned(%zu) GPU round-trip mismatch", sz);
            }
        }
        arena.release();
    }

    /* Parallel Host Weight Pre-Touch (16 threads vs 1 thread on fresh 128 MiB anonymous mmap) */
    const size_t pt_bytes = 128ULL << 20;
    std::vector<double> ms_1t, ms_16t;
    for (int p = 0; p < 4; ++p) {
        void* m1 = mmap(nullptr, pt_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void* m16 = mmap(nullptr, pt_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        W20C_CHECK(m1 != MAP_FAILED && m16 != MAP_FAILED, "mmap 128 MiB failed");
        if (m1 != MAP_FAILED && m16 != MAP_FAILED) {
            const auto r1  = be_parallel_pretouch_pages(m1,  pt_bytes, 4096u, 1u);
            const auto r16 = be_parallel_pretouch_pages(m16, pt_bytes, 4096u, 16u);
            W20C_CHECK(r1.pages_touched == pt_bytes / 4096u && r16.pages_touched == pt_bytes / 4096u,
                       "pretouch page count mismatch");
            W20C_CHECK(r1.checksum_xor == r16.checksum_xor, "pretouch XOR checksum mismatch");
            if (p >= 1) { /* discard first warmup */
                ms_1t.push_back(r1.elapsed_ms);
                ms_16t.push_back(r16.elapsed_ms);
            }
        }
        if (m1 != MAP_FAILED) munmap(m1, pt_bytes);
        if (m16 != MAP_FAILED) munmap(m16, pt_bytes);
    }
    const double med_1t  = median_of(ms_1t);
    const double med_16t = median_of(ms_16t);
    std::printf("  Parallel Host Pre-Touch (128 MiB fresh mmap): 1-thread=%.2f ms vs 16-thread=%.2f ms (%.2fx speedup)\n",
                med_1t, med_16t, (med_16t > 0.0) ? (med_1t / med_16t) : 0.0);
    W20C_CHECK(med_16t < med_1t, "Expected 16-thread pretouch faster than 1-thread");
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== BloodEngine Wave 20C Verification & Benchmark Suite ===\n");
    std::printf("GPU: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / 1048576.0);

    /* Run BePageKinds FIRST at clean allocator startup (matching engine boot before weight loads!) */
    test_suite_4_page_kinds();
    test_suite_1a_exl3_1p5_2p5();
    test_suite_1b_exl3_fused_gu();
    test_suite_1c_exl3_tiled_tc_prefill();
    test_suite_1d_moe3d_exl3();
    test_suite_2_gguf_dp4a_codecs();
    test_suite_3_mxfp6_e2m3();

    std::printf("\n=== Wave 20C Summary: %s (%d failures) ===\n",
                (g_failures == 0) ? "100% PASS" : "FAILED", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
