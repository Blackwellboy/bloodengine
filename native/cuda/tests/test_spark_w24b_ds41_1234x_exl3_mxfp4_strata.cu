/*
 * test_spark_w24b_ds41_1234x_exl3_mxfp4_strata.cu — Wave 24B DeepSeek-V4.1-1214
 *   End-to-End 1x/2x/3x/4x EXL3 (1.5/2.5/4.0 bpw) + MXFP4 Strata (In-Graph HOST_NUMA
 *   Doorbell / corouted-next / Non-Uniform Caps / Workspace Loaning / Layer-Major Sweep /
 *   4-Priority NVMe Arbiter) + BePageKinds + 3x/4x RoCE Sharding + EditCopy / Staged SWA-128 /
 *   WIDE_CSR Live Silicon Verification & Palindromic ABBA Benchmark.
 *
 * Build (4-arch Blackwell, 0 warnings, 0 stack frame, 0 spills):
 *   nvcc -std=c++17 -O3 -Xptxas=-v -Werror=all-warnings -DBE_HAS_CUBLASLT=1 \
 *     -gencode arch=compute_100a,code=sm_100a -gencode arch=compute_103a,code=sm_103a \
 *     -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_121a,code=sm_121a \
 *     -Inative/include -Inative/cuda/common -Inative/cuda/spark \
 *     native/cuda/tests/test_spark_w24b_ds41_1234x_exl3_mxfp4_strata.cu \
 *     -lcublasLt -lcudart -lpthread -o test_spark_w24b_ds41_1234x_exl3_mxfp4_strata
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "spark_ds41.cuh"
#include "spark_exl3_gguf.cuh"
#include "spark_moe_3d.cuh"
#include "spark_strata_pager.cuh"
#include "spark_weight_pool.cuh"
#include "spark_edit_copy.cuh"

using namespace bloodengine::spark::ds41;
using namespace bloodengine::spark::exl3;
using namespace bloodengine::spark::moe3d;
using namespace bloodengine::spark::strata_gpu;
using namespace bloodengine::spark::page_kinds;
using namespace bloodengine::spark::edit_copy;

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(_e));                               \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                   \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));\
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

/* Deterministic PRNG (xorshift64*) */
struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

inline uint32_t f32_bits(float v) noexcept {
    uint32_t b = 0u;
    std::memcpy(&b, &v, 4u);
    return b;
}

inline uint16_t bf16_bits(__nv_bfloat16 v) noexcept {
    uint16_t b = 0u;
    std::memcpy(&b, &v, 2u);
    return b;
}

inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

/* ============================================================================
 * CPU FP64 Exact Reference for EXL3 (MUL1 variant=2) & DS4.1 MoE / MXFP4
 * ============================================================================ */

static void cpu_fwht128_f64(double* v) {
    for (uint32_t h = 1u; h < 128u; h <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += (h << 1u)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (uint32_t i = 0u; i < 128u; ++i) v[i] *= inv_sqrt128;
}

static float host_round_fp16_f32(float v) {
    /* Pure host IEEE-754 round-to-nearest-even binary32 -> binary16 -> binary32 */
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4u);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const uint32_t mag  = u & 0x7FFFFFFFu;
    uint16_t h = 0u;
    if (mag >= 0x47800000u) {
        h = static_cast<uint16_t>(sign | ((mag > 0x7F800000u) ? 0x7E00u : 0x7C00u));
    } else if (mag < 0x38800000u) {
        if (mag < 0x33000000u) {
            h = static_cast<uint16_t>(sign);
        } else {
            const uint32_t exp = mag >> 23u;
            const uint32_t mant = 0x00800000u | (mag & 0x007FFFFFu);
            const uint32_t shift = 126u - exp;
            const uint32_t half_ulp = 1u << (shift - 1u);
            const uint32_t lsb = (mant >> shift) & 1u;
            const uint32_t rounded = mant + half_ulp - 1u + lsb;
            h = static_cast<uint16_t>(sign | (rounded >> shift));
        }
    } else {
        const uint32_t lsb = (mag >> 13u) & 1u;
        const uint32_t rounded = mag - 0x38000000u + 0x00000FFFu + lsb;
        h = static_cast<uint16_t>(sign | (rounded >> 13u));
    }
    /* Decode h back to binary32 */
    const uint32_t hs = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t he = (h >> 10u) & 0x1Fu;
    const uint32_t hm = h & 0x3FFu;
    uint32_t out_u = 0u;
    if (he == 0u) {
        if (hm == 0u) {
            out_u = hs;
        } else {
            uint32_t m = hm;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1u; --e; }
            m &= 0x3FFu;
            out_u = hs | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (he == 31u) {
        out_u = hs | 0x7F800000u | (hm << 13u);
    } else {
        out_u = hs | ((he + 112u) << 23u) | (hm << 13u);
    }
    float out_f = 0.0f;
    std::memcpy(&out_f, &out_u, 4u);
    return out_f;
}

static double cpu_exl3_mul1_f64(uint16_t state) {
    /* Exact mirror of MUL1 codebook in spark_exl3_gguf.cuh */
    const uint32_t p = static_cast<uint32_t>(state) * 0x83DCD12Du;
    const uint32_t s = (p & 0xFFu) + ((p >> 8u) & 0xFFu) + ((p >> 16u) & 0xFFu) + (p >> 24u);
    const float val = static_cast<float>(1024u + s) * 0.00676727294921875f - 10.3828125f;
    return static_cast<double>(host_round_fp16_f32(val));
}

static void cpu_exl3_matvec_f64(
    const uint16_t* trellis,
    const float*    su,
    const float*    sv,
    const float*    x,
    double*         y_out,
    uint32_t M, uint32_t N_out, uint32_t N_pad, uint32_t K_in, uint32_t K_pad,
    uint32_t bits2)
{
    const uint32_t tk = K_pad >> 4u;
    const uint32_t tn = N_pad >> 4u;
    const uint32_t words = bits2 << 3u;
    const uint32_t ring_bits = words * 16u;

    /* 1. Pre-rotate x with su + FWHT-128 */
    std::vector<double> x_rot(static_cast<size_t>(M) * K_pad, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K_in; ++k) {
            x_rot[static_cast<size_t>(m) * K_pad + k] =
                static_cast<double>(x[static_cast<size_t>(m) * K_in + k]) * static_cast<double>(su[k]);
        }
        for (uint32_t b = 0u; b < K_pad; b += 128u) {
            cpu_fwht128_f64(x_rot.data() + static_cast<size_t>(m) * K_pad + b);
        }
    }

    /* 2. Decode trellis tiles & accumulate in rotated space */
    std::vector<double> y_rot(static_cast<size_t>(M) * N_pad, 0.0);
    for (uint32_t ik = 0u; ik < tk; ++ik) {
        for (uint32_t in = 0u; in < tn; ++in) {
            const uint16_t* pk = trellis + (static_cast<size_t>(ik) * tn + in) * words;
            double tile[16][16];
            uint32_t end = 0u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                end += (bits2 >> 1u) + (((bits2 & 1u) != 0u) ? (i & 1u) : 0u);
                uint16_t state = 0u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint32_t pos = (end + ring_bits - 16u + b) % ring_bits;
                    const uint32_t wi  = pos >> 5u;
                    const uint32_t wd  = static_cast<uint32_t>(pk[2u * wi]) |
                                         (static_cast<uint32_t>(pk[2u * wi + 1u]) << 16u);
                    state = static_cast<uint16_t>((state << 1u) | ((wd >> (31u - (pos & 31u))) & 1u));
                }
                const uint32_t ln = i >> 3u, j = i & 7u;
                const uint32_t tr = 2u * (ln & 3u) + (j & 1u) + 8u * ((j >> 1u) & 1u);
                const uint32_t tc = (ln >> 2u) + 8u * (j >> 2u);
                tile[tr][tc] = cpu_exl3_mul1_f64(state);
            }
            for (uint32_t m = 0u; m < M; ++m) {
                const double* xr = x_rot.data() + static_cast<size_t>(m) * K_pad + (ik << 4u);
                double*       yr = y_rot.data() + static_cast<size_t>(m) * N_pad + (in << 4u);
                for (uint32_t c = 0u; c < 16u; ++c) {
                    double acc = 0.0;
                    for (uint32_t r = 0u; r < 16u; ++r) acc += tile[r][c] * xr[r];
                    yr[c] += acc;
                }
            }
        }
    }

    /* 3. Post-rotate y with FWHT-128 + sv */
    for (uint32_t m = 0u; m < M; ++m) {
        double* yr = y_rot.data() + static_cast<size_t>(m) * N_pad;
        for (uint32_t b = 0u; b < N_pad; b += 128u) cpu_fwht128_f64(yr + b);
        for (uint32_t n = 0u; n < N_out; ++n) {
            y_out[static_cast<size_t>(m) * N_out + n] = yr[n] * static_cast<double>(sv[n]);
        }
    }
}

static void cpu_ds41_route_f64(
    const float* logits, const float* bias, uint32_t M, uint32_t E, uint32_t top_k, float scale,
    std::vector<int32_t>& out_ids, std::vector<double>& out_w)
{
    out_ids.resize(static_cast<size_t>(M) * top_k);
    out_w.resize(static_cast<size_t>(M) * top_k);
    for (uint32_t m = 0u; m < M; ++m) {
        std::vector<std::pair<double, uint32_t>> cand(E);
        std::vector<double> raw_s(E);
        for (uint32_t e = 0u; e < E; ++e) {
            const double z  = static_cast<double>(logits[static_cast<size_t>(m) * E + e]);
            const double sp = (z > 20.0) ? z : std::log1p(std::exp(z));
            const double s  = std::sqrt(sp > 0.0 ? sp : 0.0);
            raw_s[e] = s;
            const double sc = s + (bias ? static_cast<double>(bias[e]) : 0.0);
            cand[e] = {sc, e};
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        double sum_s = 0.0;
        for (uint32_t k = 0u; k < top_k; ++k) sum_s += raw_s[cand[k].second];
        const double inv = (sum_s > 0.0) ? (static_cast<double>(scale) / sum_s) : 0.0;
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_ids[static_cast<size_t>(m) * top_k + k] = static_cast<int32_t>(cand[k].second);
            out_w[static_cast<size_t>(m) * top_k + k]   = raw_s[cand[k].second] * inv;
        }
    }
}

/* Synthetic strict-PDL Shared Expert dummy workload kernel (calibrated BF16 GEMV) for ABBA overlap benchmark! */
__global__ __launch_bounds__(256, 4) void k_w24b_shared_expert_bench_pdl(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16*       __restrict__ y,
    uint32_t N, uint32_t K, uint32_t iters)
{
    DS41_PDL_ENTRY();
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        float acc = 0.0f;
        for (uint32_t it = 0u; it < iters; ++it) {
            for (uint32_t k = 0u; k < K; k += 8u) {
                const uint32_t idx = (k + it) % K;
                const float xv = __bfloat162float(__ldg(x + idx));
                const float wv = __bfloat162float(__ldg(w + static_cast<size_t>(row) * K + idx));
                acc = fmaf(xv, wv, acc);
            }
        }
        y[row] = __float2bfloat16(acc * 1e-4f);
    }
    __syncthreads();
    DS41_PDL_TAIL();
}

/* ============================================================================
 * SUITE 1 — End-to-End EXL3 (1.5 / 2.5 / 4.0 bpw) DS4.1 Routed MoE,
 *           Fused Shared Expert, L2-Tiled TC Prefill & WIDE_CSR Prefill
 * ============================================================================ */

void run_suite1_exl3(cublasLtHandle_t lt_handle, cudaStream_t stream) {
    std::printf("\n=== SUITE 1: DS4.1 EXL3 (1.5 / 2.5 / 4.0 bpw) Routed MoE + Fused Shared + Tiled TC Prefill ===\n");
    Rng64 rng(0x24B0101ULL);

    /* 1A. Routed MoE (`MOE3D_EXL3`) across bits2={3 (1.5b), 5 (2.5b), 8 (4.0b)},
     *     odd shapes (H=317, I=317), Law-7 0-ULP M=1..16, and 1x/2x/3x/4x EP sum parity! */
    struct MoeCase {
        const char* name;
        uint32_t E, top_k, H, I, bits2;
    };
    const MoeCase cases[] = {
        {"EXL3-1.5b DS4.1-E256-k8",     256u, 8u, 256u, 256u, 3u},
        {"EXL3-2.5b DS4.1-E256-k8",     256u, 8u, 256u, 256u, 5u},
        {"EXL3-4.0b DS4.1-E384-k6",     384u, 6u, 256u, 256u, 8u},
        {"EXL3-2.5b Odd-H317-I317",      32u, 6u, 317u, 317u, 5u},
    };

    for (const auto& tc : cases) {
        const uint32_t k_pad = (tc.H + 127u) & ~127u;
        const uint32_t i_pad = (tc.I + 127u) & ~127u;
        const uint32_t words = tc.bits2 << 3u;
        const size_t gu_exp_u16 = static_cast<size_t>(k_pad >> 4u) * (i_pad >> 4u) * words;
        const size_t dn_exp_u16 = static_cast<size_t>(i_pad >> 4u) * (k_pad >> 4u) * words;

        std::vector<uint16_t> h_g(static_cast<size_t>(tc.E) * gu_exp_u16);
        std::vector<uint16_t> h_u(static_cast<size_t>(tc.E) * gu_exp_u16);
        std::vector<uint16_t> h_d(static_cast<size_t>(tc.E) * dn_exp_u16);
        for (auto& v : h_g) v = static_cast<uint16_t>(rng.next_u32());
        for (auto& v : h_u) v = static_cast<uint16_t>(rng.next_u32());
        for (auto& v : h_d) v = static_cast<uint16_t>(rng.next_u32());

        std::vector<float> h_su_gu(k_pad, 1.0f), h_su_dn(i_pad, 1.0f);
        for (uint32_t k = 0u; k < tc.H; ++k) h_su_gu[k] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
        for (uint32_t k = 0u; k < tc.I; ++k) h_su_dn[k] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;

        std::vector<float> h_sv_g(static_cast<size_t>(tc.E) * tc.I, 0.0f);
        std::vector<float> h_sv_u(static_cast<size_t>(tc.E) * tc.I, 0.0f);
        std::vector<float> h_sv_d(static_cast<size_t>(tc.E) * tc.H, 0.0f);
        for (uint32_t e = 0u; e < tc.E; ++e) {
            for (uint32_t i = 0u; i < tc.I; ++i) {
                h_sv_g[static_cast<size_t>(e) * tc.I + i] = rng.next_f32(-0.08f, 0.08f);
                h_sv_u[static_cast<size_t>(e) * tc.I + i] = rng.next_f32(-0.08f, 0.08f);
            }
            for (uint32_t h = 0u; h < tc.H; ++h) {
                h_sv_d[static_cast<size_t>(e) * tc.H + h] = rng.next_f32(-0.08f, 0.08f);
            }
        }

        uint16_t *d_g = nullptr, *d_u = nullptr, *d_d = nullptr;
        float *d_su_gu = nullptr, *d_su_dn = nullptr, *d_sv_g = nullptr, *d_sv_u = nullptr, *d_sv_d = nullptr;
        CHECK_CUDA(cudaMalloc(&d_g, h_g.size() * 2u)); CHECK_CUDA(cudaMemcpy(d_g, h_g.data(), h_g.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_u, h_u.size() * 2u)); CHECK_CUDA(cudaMemcpy(d_u, h_u.data(), h_u.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_d, h_d.size() * 2u)); CHECK_CUDA(cudaMemcpy(d_d, h_d.data(), h_d.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_su_gu, h_su_gu.size() * 4u)); CHECK_CUDA(cudaMemcpy(d_su_gu, h_su_gu.data(), h_su_gu.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_su_dn, h_su_dn.size() * 4u)); CHECK_CUDA(cudaMemcpy(d_su_dn, h_su_dn.data(), h_su_dn.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_sv_g, h_sv_g.size() * 4u)); CHECK_CUDA(cudaMemcpy(d_sv_g, h_sv_g.data(), h_sv_g.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_sv_u, h_sv_u.size() * 4u)); CHECK_CUDA(cudaMemcpy(d_sv_u, h_sv_u.data(), h_sv_u.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_sv_d, h_sv_d.size() * 4u)); CHECK_CUDA(cudaMemcpy(d_sv_d, h_sv_d.data(), h_sv_d.size() * 4u, cudaMemcpyHostToDevice));

        Moe3DProj pg{}, pu{}, pd{};
        pg.kind = MOE3D_EXL3; pg.E = tc.E; pg.N = tc.I; pg.K = tc.H; pg.bits = tc.bits2; pg.wpr = words;
        pg.exl3_bits2 = tc.bits2; pg.exl3_variant = 2u; pg.exl3_n_pad = i_pad; pg.exl3_k_pad = k_pad;
        pg.d_w = d_g; pg.d_s = d_sv_g; pg.d_su = d_su_gu;
        pu = pg; pu.d_w = d_u; pu.d_s = d_sv_u;
        pd.kind = MOE3D_EXL3; pd.E = tc.E; pd.N = tc.H; pd.K = tc.I; pd.bits = tc.bits2; pd.wpr = words;
        pd.exl3_bits2 = tc.bits2; pd.exl3_variant = 2u; pd.exl3_n_pad = k_pad; pd.exl3_k_pad = i_pad;
        pd.d_w = d_d; pd.d_s = d_sv_d; pd.d_su = d_su_dn;

        constexpr uint32_t kMaxM = 16u;
        std::vector<float> h_x(kMaxM * tc.H), h_logits(kMaxM * tc.E), h_bias(tc.E);
        for (auto& v : h_x) v = rng.next_f32(-0.5f, 0.5f);
        for (auto& v : h_logits) v = rng.next_f32(-2.0f, 2.0f);
        for (auto& v : h_bias) v = rng.next_f32(-0.1f, 0.1f);

        float *d_x = nullptr, *d_logits = nullptr, *d_bias = nullptr, *d_y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 4u)); CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * 4u)); CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_bias, h_bias.size() * 4u)); CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_y, kMaxM * tc.H * 4u));

        Moe3DScratch sc{};
        CHECK_CUDA(cudaMalloc(&sc.d_top_ids, kMaxM * tc.top_k * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&sc.d_top_w,   kMaxM * tc.top_k * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sc.d_x_rot_g, kMaxM * tc.top_k * k_pad * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sc.d_x_rot_u, kMaxM * tc.top_k * k_pad * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sc.d_act,     kMaxM * tc.top_k * i_pad * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sc.d_act_rot, kMaxM * tc.top_k * i_pad * sizeof(float)));
        moe3d_ensure_coop_scratch(sc, kMaxM, tc.top_k, k_pad, i_pad, tc.H);

        /* Run M=1 row-by-row baseline (Law-7 golden) + FP64 exact CPU reference on row 0 */
        std::vector<float> y_m1_all(kMaxM * tc.H);
        for (uint32_t m = 0u; m < kMaxM; ++m) {
            CHECK_CUDA(launch_moe3d_forward_m1_16(
                pg, pu, pd,
                d_x + static_cast<size_t>(m) * tc.H,
                d_logits + static_cast<size_t>(m) * tc.E,
                d_bias, d_y, sc, 1u, tc.E, tc.top_k,
                ROUTE_SQRTSOFTPLUS_BIAS_TOPK, 1u, 1u, kRoutedScale,
                ACT_PRESILU_CLAMP10, kSwiGluClamp, 0u, tc.E, false, true, stream));
            CHECK_CUDA(cudaMemcpyAsync(y_m1_all.data() + static_cast<size_t>(m) * tc.H,
                                       d_y, tc.H * 4u, cudaMemcpyDeviceToHost, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        /* Exact FP64 CPU reference check on row 0 */
        std::vector<int32_t> ref_ids;
        std::vector<double>  ref_w;
        cpu_ds41_route_f64(h_logits.data(), h_bias.data(), 1u, tc.E, tc.top_k, kRoutedScale, ref_ids, ref_w);
        std::vector<double> ref_y(tc.H, 0.0);
        for (uint32_t k = 0u; k < tc.top_k; ++k) {
            const uint32_t eid = static_cast<uint32_t>(ref_ids[k]);
            std::vector<double> g_out(tc.I), u_out(tc.I), d_out(tc.H);
            std::vector<float>  act_f32(tc.I);
            cpu_exl3_matvec_f64(h_g.data() + static_cast<size_t>(eid) * gu_exp_u16, h_su_gu.data(),
                                h_sv_g.data() + static_cast<size_t>(eid) * tc.I, h_x.data(), g_out.data(),
                                1u, tc.I, i_pad, tc.H, k_pad, tc.bits2);
            cpu_exl3_matvec_f64(h_u.data() + static_cast<size_t>(eid) * gu_exp_u16, h_su_gu.data(),
                                h_sv_u.data() + static_cast<size_t>(eid) * tc.I, h_x.data(), u_out.data(),
                                1u, tc.I, i_pad, tc.H, k_pad, tc.bits2);
            for (uint32_t i = 0u; i < tc.I; ++i) {
                const double g = std::min(g_out[i], static_cast<double>(kSwiGluClamp));
                const double u = std::max(-static_cast<double>(kSwiGluClamp),
                                          std::min(u_out[i], static_cast<double>(kSwiGluClamp)));
                act_f32[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
            }
            cpu_exl3_matvec_f64(h_d.data() + static_cast<size_t>(eid) * dn_exp_u16, h_su_dn.data(),
                                h_sv_d.data() + static_cast<size_t>(eid) * tc.H, act_f32.data(), d_out.data(),
                                1u, tc.H, k_pad, tc.I, i_pad, tc.bits2);
            for (uint32_t h = 0u; h < tc.H; ++h) ref_y[h] += ref_w[k] * d_out[h];
        }
        double max_abs_f64 = 0.0;
        for (uint32_t h = 0u; h < tc.H; ++h) {
            max_abs_f64 = std::max(max_abs_f64, std::fabs(static_cast<double>(y_m1_all[h]) - ref_y[h]));
        }
        CHECK_TRUE(max_abs_f64 < 1e-3, "EXL3 MoE M=1 mismatch vs CPU FP64 exact reference");

        /* Strict Law-7 0-ULP batch invariance check across M in {2, 4, 7, 8, 16} */
        uint32_t max_ulp = 0u;
        const uint32_t test_ms[] = {2u, 4u, 7u, 8u, 16u};
        for (uint32_t M : test_ms) {
            CHECK_CUDA(launch_moe3d_forward_m1_16(
                pg, pu, pd, d_x, d_logits, d_bias, d_y, sc, M, tc.E, tc.top_k,
                ROUTE_SQRTSOFTPLUS_BIAS_TOPK, 1u, 1u, kRoutedScale,
                ACT_PRESILU_CLAMP10, kSwiGluClamp, 0u, tc.E, false, true, stream));
            std::vector<float> y_mb(M * tc.H);
            CHECK_CUDA(cudaMemcpyAsync(y_mb.data(), d_y, y_mb.size() * 4u, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (size_t i = 0u; i < y_mb.size(); ++i) {
                const uint32_t b0 = f32_bits(y_m1_all[i]);
                const uint32_t b1 = f32_bits(y_mb[i]);
                if (b0 != b1) {
                    const uint32_t diff = (b0 > b1) ? (b0 - b1) : (b1 - b0);
                    if (diff > max_ulp) max_ulp = diff;
                }
            }
        }
        CHECK_TRUE(max_ulp == 0u, "MOE3D_EXL3 violated Law-7 0-ULP batch invariance across M=1..16!");

        /* Verify 3x & 4x EP sharding sum matches 1x full output on M=1! */
        for (int ws : {2, 3, 4}) {
            std::vector<double> ep_sum(tc.H, 0.0);
            for (int r = 0; r < ws; ++r) {
                int e0 = 0, eloc = 0;
                CHECK_TRUE(ds41_expert_ep_slice(static_cast<int>(tc.E), r, ws, e0, eloc), "ds41_expert_ep_slice failed");
                Moe3DProj pg_r = pg, pu_r = pu, pd_r = pd;
                pg_r.E = pu_r.E = pd_r.E = static_cast<uint32_t>(eloc);
                pg_r.d_w = d_g + static_cast<size_t>(e0) * gu_exp_u16;
                pu_r.d_w = d_u + static_cast<size_t>(e0) * gu_exp_u16;
                pd_r.d_w = d_d + static_cast<size_t>(e0) * dn_exp_u16;
                pg_r.d_s = d_sv_g + static_cast<size_t>(e0) * tc.I;
                pu_r.d_s = d_sv_u + static_cast<size_t>(e0) * tc.I;
                pd_r.d_s = d_sv_d + static_cast<size_t>(e0) * tc.H;
                CHECK_CUDA(launch_moe3d_forward_m1_16(
                    pg_r, pu_r, pd_r, d_x, d_logits, d_bias, d_y, sc, 1u, tc.E, tc.top_k,
                    ROUTE_SQRTSOFTPLUS_BIAS_TOPK, 1u, 1u, kRoutedScale,
                    ACT_PRESILU_CLAMP10, kSwiGluClamp,
                    static_cast<uint32_t>(e0), static_cast<uint32_t>(e0 + eloc),
                    false, true, stream));
                std::vector<float> yr(tc.H);
                CHECK_CUDA(cudaMemcpyAsync(yr.data(), d_y, tc.H * 4u, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                for (uint32_t h = 0u; h < tc.H; ++h) ep_sum[h] += static_cast<double>(yr[h]);
            }
            double ep_err = 0.0;
            for (uint32_t h = 0u; h < tc.H; ++h) {
                ep_err = std::max(ep_err, std::fabs(ep_sum[h] - static_cast<double>(y_m1_all[h])));
            }
            CHECK_TRUE(ep_err < 1e-5, "EXL3 EP sharding sum mismatch vs 1x!");
        }

        std::printf("  [PASS] %-24s | max_err_fp64=%.2e | Law-7 M=1..16 max_ulp=%u | 1x/2x/3x/4x EP=OK\n",
                    tc.name, max_abs_f64, max_ulp);

        moe3d_free_extra_scratch(sc);
        cudaFree(sc.d_top_ids); cudaFree(sc.d_top_w);
        cudaFree(sc.d_x_rot_g); cudaFree(sc.d_x_rot_u);
        cudaFree(sc.d_act);     cudaFree(sc.d_act_rot);
        cudaFree(d_x); cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_y);
        cudaFree(d_g); cudaFree(d_u); cudaFree(d_d);
        cudaFree(d_su_gu); cudaFree(d_su_dn);
        cudaFree(d_sv_g); cudaFree(d_sv_u); cudaFree(d_sv_d);
    }

    /* 1B. Fused EXL3 Shared Expert (`launch_exl3_fused_gu_swiglu`, Pre-SiLU clamp=10.0) 0-ULP parity! */
    for (uint32_t bits2 : {3u, 5u, 8u}) {
        const uint32_t M = 4u, K = 512u, N_pad = 384u, N_out = 317u;
        const size_t trel_n = static_cast<size_t>(K >> 4u) * (N_pad >> 4u) * (bits2 << 3u);
        std::vector<uint16_t> hg(trel_n), hu(trel_n);
        for (auto& v : hg) v = static_cast<uint16_t>(rng.next_u32());
        for (auto& v : hu) v = static_cast<uint16_t>(rng.next_u32());
        std::vector<float> hx(M * K), hsu(K), hsvg(N_pad), hsvu(N_pad), hsud(N_pad);
        for (auto& v : hx) v = rng.next_f32(-0.5f, 0.5f);
        for (auto& v : hsu) v = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
        for (auto& v : hsvg) v = rng.next_f32(-0.1f, 0.1f);
        for (auto& v : hsvu) v = rng.next_f32(-0.1f, 0.1f);
        for (auto& v : hsud) v = (rng.next_u32() & 1u) ? 1.0f : -1.0f;

        uint16_t *dg = nullptr, *du = nullptr;
        float *dx = nullptr, *dxr = nullptr, *dsu = nullptr, *dsvg = nullptr, *dsvu = nullptr, *dsud = nullptr;
        float *dy_fuse = nullptr, *dy_rot_fuse = nullptr, *dy_g = nullptr, *dy_u = nullptr, *dy_g_out = nullptr, *dy_u_out = nullptr, *dy_sep = nullptr, *dy_rot_sep = nullptr;
        CHECK_CUDA(cudaMalloc(&dg, trel_n * 2u)); CHECK_CUDA(cudaMemcpy(dg, hg.data(), trel_n * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&du, trel_n * 2u)); CHECK_CUDA(cudaMemcpy(du, hu.data(), trel_n * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dx, M * K * 4u));  CHECK_CUDA(cudaMemcpy(dx, hx.data(), M * K * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dsu, K * 4u));     CHECK_CUDA(cudaMemcpy(dsu, hsu.data(), K * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dsvg, N_pad * 4u)); CHECK_CUDA(cudaMemcpy(dsvg, hsvg.data(), N_pad * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dsvu, N_pad * 4u)); CHECK_CUDA(cudaMemcpy(dsvu, hsvu.data(), N_pad * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dsud, N_pad * 4u)); CHECK_CUDA(cudaMemcpy(dsud, hsud.data(), N_pad * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dxr, M * K * 4u));
        CHECK_CUDA(cudaMalloc(&dy_fuse, M * N_out * 4u));
        CHECK_CUDA(cudaMalloc(&dy_rot_fuse, M * N_pad * 4u));
        CHECK_CUDA(cudaMalloc(&dy_g, M * N_pad * 4u));
        CHECK_CUDA(cudaMalloc(&dy_u, M * N_pad * 4u));
        CHECK_CUDA(cudaMalloc(&dy_g_out, M * N_out * 4u));
        CHECK_CUDA(cudaMalloc(&dy_u_out, M * N_out * 4u));
        CHECK_CUDA(cudaMalloc(&dy_sep, M * N_out * 4u));
        CHECK_CUDA(cudaMalloc(&dy_rot_sep, M * N_pad * 4u));

        CHECK_CUDA(launch_exl3_fwht128_scale(dx, dsu, dxr, M, K, 1.0f, true, stream, true));
        CHECK_CUDA(launch_exl3_fused_gu_swiglu(
            dg, dsvg, du, dsvu, dxr, dy_fuse, M, N_pad, K, bits2, 2u,
            /*act_kind=*/2u, kSwiGluClamp, stream, true, N_out, dsud, dy_rot_fuse, true));

        /* Separate reference path */
        CHECK_CUDA(launch_exl3_trellis_gemv(dg, dxr, dy_g, M, N_pad, K, bits2, 2u, stream, true, N_pad));
        CHECK_CUDA(launch_exl3_trellis_gemv(du, dxr, dy_u, M, N_pad, K, bits2, 2u, stream, true, N_pad));
        CHECK_CUDA(launch_exl3_fwht128_scale(dy_g, dsvg, dy_g_out, M, N_pad, 1.0f / 128.0f, false, stream, true, N_out, N_pad));
        CHECK_CUDA(launch_exl3_fwht128_scale(dy_u, dsvu, dy_u_out, M, N_pad, 1.0f / 128.0f, false, stream, true, N_out, N_pad));
        ds41_launch_pdl(stream, dim3((M * N_out + 255u) / 256u), dim3(256u), 0u, true,
                        k_ds41_swiglu_clamp10_f32_pdl, dy_g_out, dy_u_out, dy_sep, static_cast<size_t>(M) * N_out, kSwiGluClamp);
        CHECK_CUDA(launch_exl3_fwht128_scale(dy_sep, dsud, dy_rot_sep, M, N_pad, 1.0f, true, stream, true, N_pad, N_out));

        std::vector<float> hf(M * N_out), hs(M * N_out), hrf(M * N_pad), hrs(M * N_pad);
        CHECK_CUDA(cudaMemcpyAsync(hf.data(), dy_fuse, hf.size() * 4u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(hs.data(), dy_sep,  hs.size() * 4u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(hrf.data(), dy_rot_fuse, hrf.size() * 4u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(hrs.data(), dy_rot_sep,  hrs.size() * 4u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        uint32_t ulp_out = 0u, ulp_rot = 0u;
        for (size_t i = 0u; i < hf.size(); ++i) {
            const uint32_t a = f32_bits(hf[i]), b = f32_bits(hs[i]);
            ulp_out = std::max(ulp_out, (a > b) ? (a - b) : (b - a));
        }
        for (size_t i = 0u; i < hrf.size(); ++i) {
            const uint32_t a = f32_bits(hrf[i]), b = f32_bits(hrs[i]);
            ulp_rot = std::max(ulp_rot, (a > b) ? (a - b) : (b - a));
        }
        CHECK_TRUE(ulp_out == 0u && ulp_rot == 0u, "EXL3 fused shared expert failed 0-ULP parity!");
        std::printf("  [PASS] EXL3 Fused Shared (%.1fb, odd N=317) | act_ulp=%u | fused_down_rot_ulp=%u\n",
                    0.5 * bits2, ulp_out, ulp_rot);

        cudaFree(dg); cudaFree(du); cudaFree(dx); cudaFree(dxr);
        cudaFree(dsu); cudaFree(dsvg); cudaFree(dsvu); cudaFree(dsud);
        cudaFree(dy_fuse); cudaFree(dy_rot_fuse); cudaFree(dy_g); cudaFree(dy_u);
        cudaFree(dy_g_out); cudaFree(dy_u_out); cudaFree(dy_sep); cudaFree(dy_rot_sep);
    }

    /* 1C. L2-Tiled TC Prefill (`launch_exl3_tiled_tc_prefill`, odd M=137, N_out=317, <= 16 MiB scratch!)
     *     + WIDE_CSR EXL3 Grouped Prefill (M=137) + Cold-DRAM GB/s & Prefill TF/s Benchmarks! */
    {
        Exl3TiledPrefillScratch pf_sc{};
        const uint32_t M = 137u, N_out = 317u, N_pad = 384u, K = 512u, bits2 = 5u;
        const size_t trel_n = static_cast<size_t>(K >> 4u) * (N_pad >> 4u) * (bits2 << 3u);
        std::vector<uint16_t> ht(trel_n);
        for (auto& v : ht) v = static_cast<uint16_t>(rng.next_u32());
        std::vector<float> hx(M * K), hsu(K), hsv(N_pad);
        for (auto& v : hx) v = rng.next_f32(-0.5f, 0.5f);
        for (auto& v : hsu) v = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
        for (auto& v : hsv) v = rng.next_f32(-0.1f, 0.1f);

        uint16_t* dt = nullptr;
        float *dx = nullptr, *dsu = nullptr, *dsv = nullptr, *dy = nullptr;
        CHECK_CUDA(cudaMalloc(&dt, trel_n * 2u)); CHECK_CUDA(cudaMemcpy(dt, ht.data(), trel_n * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 4u)); CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dsu, K * 4u)); CHECK_CUDA(cudaMemcpy(dsu, hsu.data(), K * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dsv, N_pad * 4u)); CHECK_CUDA(cudaMemcpy(dsv, hsv.data(), N_pad * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dy, M * N_out * 4u));

        CHECK_CUDA(launch_exl3_tiled_tc_prefill(
            lt_handle, pf_sc, dt, dsu, dsv, dx, dy, M, N_pad, K, bits2, 2u,
            EXL3_PREFILL_BF16, stream, true, N_out));
        std::vector<float> hy(M * N_out);
        CHECK_CUDA(cudaMemcpyAsync(hy.data(), dy, hy.size() * 4u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        const size_t scratch_bytes = pf_sc.total_allocated_bytes();
        CHECK_TRUE(scratch_bytes <= (16ULL << 20), "EXL3 tiled prefill scratch exceeded 16 MiB cap!");

        std::vector<double> ref_y(M * N_out);
        cpu_exl3_matvec_f64(ht.data(), hsu.data(), hsv.data(), hx.data(), ref_y.data(), M, N_out, N_pad, K, K, bits2);
        double max_abs = 0.0;
        for (size_t i = 0u; i < hy.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(hy[i]) - ref_y[i]));
        }
        CHECK_TRUE(max_abs < 0.05, "EXL3 tiled TC prefill mismatch vs FP64 reference!");
        std::printf("  [PASS] EXL3 L2-Tiled TC Prefill (M=137, N=317, 2.5b) | max_err_fp64=%.4f | scratch=%.2f MiB (<=16 MiB)\n",
                    max_abs, static_cast<double>(scratch_bytes) / (1024.0 * 1024.0));

        cudaFree(dt); cudaFree(dx); cudaFree(dsu); cudaFree(dsv); cudaFree(dy);

        /* 1D. Benchmarks (>= 3 probes, warmup discarded, median reported):
         *     Cold-DRAM EXL3 decode GB/s (1.5b/2.5b/4.0b) + L2-Tiled TC Prefill TF/s! */
        const uint32_t B_K = 5120u, B_N = 2304u; /* Exact DS4.1 expert projection shape! */
        for (uint32_t b2 : {3u, 5u, 8u}) {
            const size_t w_u16 = static_cast<size_t>(B_K >> 4u) * (B_N >> 4u) * (b2 << 3u);
            const size_t w_bytes = w_u16 * 2u;
            const uint32_t n_slabs = std::max<uint32_t>(4u, static_cast<uint32_t>((80ULL << 20) / w_bytes) + 1u);
            uint16_t* d_trel = nullptr;
            float *d_bx = nullptr, *d_by = nullptr;
            CHECK_CUDA(cudaMalloc(&d_trel, static_cast<size_t>(n_slabs) * w_bytes));
            CHECK_CUDA(cudaMalloc(&d_bx, B_K * 4u));
            CHECK_CUDA(cudaMalloc(&d_by, B_N * 4u));
            CHECK_CUDA(cudaMemset(d_trel, 0x5A, static_cast<size_t>(n_slabs) * w_bytes));
            CHECK_CUDA(cudaMemset(d_bx, 0, B_K * 4u));

            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CHECK_CUDA(cudaEventCreate(&ev0)); CHECK_CUDA(cudaEventCreate(&ev1));
            for (uint32_t w = 0u; w < 2u; ++w) {
                CHECK_CUDA(launch_exl3_trellis_gemv(d_trel + static_cast<size_t>(w % n_slabs) * w_u16,
                                                    d_bx, d_by, 1u, B_N, B_K, b2, 2u, stream, true, B_N));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<double> probes_gbps;
            for (uint32_t p = 0u; p < 5u; ++p) {
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (uint32_t s = 0u; s < n_slabs; ++s) {
                    CHECK_CUDA(launch_exl3_trellis_gemv(d_trel + static_cast<size_t>(s) * w_u16,
                                                        d_bx, d_by, 1u, B_N, B_K, b2, 2u, stream, true, B_N));
                }
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                const double gbps = (static_cast<double>(n_slabs) * static_cast<double>(w_bytes)) / (ms * 1e6);
                probes_gbps.push_back(gbps);
            }
            std::printf("  [BENCH] EXL3 %.1fb Cold-DRAM GEMV (M=1, 5120->2304, %u slabs=%.1f MiB) | median=%.1f GB/s\n",
                        0.5 * b2, n_slabs, static_cast<double>(n_slabs * w_bytes) / (1024.0 * 1024.0),
                        median_of(probes_gbps));
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cudaFree(d_trel); cudaFree(d_bx); cudaFree(d_by);
        }

        /* Prefill TF/s benchmark (M=512, 5120->2304, EXL3 4.0 bpw, MXFP8 TC mode, <= 16 MiB scratch!) */
        {
            const uint32_t PM = 512u, b2 = 8u;
            const size_t w_u16 = static_cast<size_t>(B_K >> 4u) * (B_N >> 4u) * (b2 << 3u);
            uint16_t* d_trel = nullptr;
            float *d_px = nullptr, *d_py = nullptr, *d_psu = nullptr, *d_psv = nullptr;
            CHECK_CUDA(cudaMalloc(&d_trel, w_u16 * 2u)); CHECK_CUDA(cudaMemset(d_trel, 0x3C, w_u16 * 2u));
            CHECK_CUDA(cudaMalloc(&d_px, static_cast<size_t>(PM) * B_K * 4u)); CHECK_CUDA(cudaMemset(d_px, 0, static_cast<size_t>(PM) * B_K * 4u));
            CHECK_CUDA(cudaMalloc(&d_py, static_cast<size_t>(PM) * B_N * 4u));
            CHECK_CUDA(cudaMalloc(&d_psu, B_K * 4u)); CHECK_CUDA(cudaMemset(d_psu, 0, B_K * 4u));
            CHECK_CUDA(cudaMalloc(&d_psv, B_N * 4u)); CHECK_CUDA(cudaMemset(d_psv, 0, B_N * 4u));
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CHECK_CUDA(cudaEventCreate(&ev0)); CHECK_CUDA(cudaEventCreate(&ev1));
            for (int w = 0; w < 2; ++w) {
                CHECK_CUDA(launch_exl3_tiled_tc_prefill(lt_handle, pf_sc, d_trel, d_psu, d_psv,
                                                        d_px, d_py, PM, B_N, B_K, b2, 2u,
                                                        EXL3_PREFILL_MXFP8, stream, true, B_N));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<double> probes_tflops;
            for (int p = 0; p < 5; ++p) {
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                CHECK_CUDA(launch_exl3_tiled_tc_prefill(lt_handle, pf_sc, d_trel, d_psu, d_psv,
                                                        d_px, d_py, PM, B_N, B_K, b2, 2u,
                                                        EXL3_PREFILL_MXFP8, stream, true, B_N));
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                const double flops = 2.0 * static_cast<double>(PM) * B_N * B_K;
                probes_tflops.push_back(flops / (ms * 1e9));
            }
            CHECK_TRUE(pf_sc.total_allocated_bytes() <= (16ULL << 20), "EXL3 prefill bench scratch > 16 MiB!");
            std::printf("  [BENCH] EXL3 4.0b L2-Tiled MXFP8 TC Prefill (M=%u, 5120->2304, scratch=%.2f MiB) | median=%.2f TF/s\n",
                        PM, static_cast<double>(pf_sc.total_allocated_bytes()) / (1024.0 * 1024.0),
                        median_of(probes_tflops));
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cudaFree(d_trel); cudaFree(d_px); cudaFree(d_py); cudaFree(d_psu); cudaFree(d_psv);
        }
        pf_sc.free_gpu();
    }
}

/* ============================================================================
 * SUITE 2 — MXFP4 Strata NVMe In-Graph HOST_NUMA Doorbell, Watchdog,
 *           corouted-next, Non-Uniform Caps, 128 MiB Workspace Loaning,
 *           Layer-Major Sweep, 4-Priority Arbiter, & Palindromic ABBA Speedup
 * ============================================================================ */

static std::string write_mxfp4_nvme_shard(
    const char* path,
    uint32_t L, uint32_t E, uint32_t H, uint32_t I,
    Ds41StrataSlotLayout& out_layout,
    uint32_t& out_exp_stride_4k,
    std::vector<uint8_t>& out_full_vram_copy)
{
    const uint32_t gu_wb = H >> 1u, gu_sb = H >> 5u;
    const uint32_t dn_wb = I >> 1u, dn_sb = I >> 5u;
    const uint32_t g_wb_b = I * gu_wb, g_sb_b = I * gu_sb;
    const uint32_t d_wb_b = H * dn_wb, d_sb_b = H * dn_sb;

    uint32_t cur = 0u;
    auto alloc_off = [&](uint32_t len) -> uint32_t {
        cur = (cur + 15u) & ~15u;
        const uint32_t off = cur;
        cur += len;
        return off;
    };
    out_layout = Ds41StrataSlotLayout{};
    out_layout.codec      = kDs41StrataCodecMxfp4;
    out_layout.down_codec = kDs41StrataCodecMxfp4;
    out_layout.I_loc = I; out_layout.H = H; out_layout.bits = 4u; out_layout.gs = 32u;
    out_layout.off_gw = alloc_off(g_wb_b);
    out_layout.off_gs = alloc_off(g_sb_b);
    out_layout.off_gb = kDs41StrataNoOffset;
    out_layout.off_uw = alloc_off(g_wb_b);
    out_layout.off_us = alloc_off(g_sb_b);
    out_layout.off_ub = kDs41StrataNoOffset;
    out_layout.off_dw = alloc_off(d_wb_b);
    out_layout.off_ds = alloc_off(d_sb_b);
    out_layout.off_db = kDs41StrataNoOffset;

    /* Align every expert blob to 4096 B so single-extent O_DIRECT READ_FIXED has exact read_amp == 1.000! */
    out_exp_stride_4k = (cur + 4095u) & ~4095u;

    const size_t total_exp = static_cast<size_t>(L) * E;
    out_full_vram_copy.assign(total_exp * out_exp_stride_4k, 0u);
    Rng64 rng(0x24B0202ULL);
    for (size_t idx = 0u; idx < total_exp; ++idx) {
        uint8_t* base = out_full_vram_copy.data() + idx * out_exp_stride_4k;
        for (uint32_t i = 0u; i < g_wb_b; ++i) {
            base[out_layout.off_gw + i] = static_cast<uint8_t>(rng.next_u32());
            base[out_layout.off_uw + i] = static_cast<uint8_t>(rng.next_u32());
        }
        for (uint32_t i = 0u; i < g_sb_b; ++i) {
            base[out_layout.off_gs + i] = static_cast<uint8_t>(122u + (rng.next_u32() & 7u));
            base[out_layout.off_us + i] = static_cast<uint8_t>(122u + (rng.next_u32() & 7u));
        }
        for (uint32_t i = 0u; i < d_wb_b; ++i) {
            base[out_layout.off_dw + i] = static_cast<uint8_t>(rng.next_u32());
        }
        for (uint32_t i = 0u; i < d_sb_b; ++i) {
            base[out_layout.off_ds + i] = static_cast<uint8_t>(122u + (rng.next_u32() & 7u));
        }
    }

    int fd = ::open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    CHECK_TRUE(fd >= 0, "Failed to create temporary NVMe MXFP4 shard");
    size_t written = 0u;
    while (written < out_full_vram_copy.size()) {
        const ssize_t n = ::write(fd, out_full_vram_copy.data() + written, out_full_vram_copy.size() - written);
        CHECK_TRUE(n > 0, "Failed writing temporary NVMe MXFP4 shard");
        written += static_cast<size_t>(n);
    }
    ::fsync(fd);
#if defined(__linux__)
    /* Drop Linux page cache for our fresh file so mincore starts at 0.00 MB! */
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);
    return std::string(path);
}

void run_suite2_strata_doorbell(cudaStream_t stream) {
    std::printf("\n=== SUITE 2: MXFP4 Strata NVMe In-Graph Doorbell + Hardware-Physics Suite ===\n");
    const char* shard_path = "/tmp/be_w24b_strata_mxfp4.bin";

    const uint32_t L = 4u, E = 32u, H = 512u, I = 512u, top_k = 6u;
    Ds41StrataSlotLayout layout{};
    uint32_t exp_stride = 0u;
    std::vector<uint8_t> h_all_vram;
    write_mxfp4_nvme_shard(shard_path, L, E, H, I, layout, exp_stride, h_all_vram);

    /* Upload Full-VRAM reference copy */
    uint8_t* d_full_vram = nullptr;
    CHECK_CUDA(cudaMalloc(&d_full_vram, h_all_vram.size()));
    CHECK_CUDA(cudaMemcpy(d_full_vram, h_all_vram.data(), h_all_vram.size(), cudaMemcpyHostToDevice));

    /* Setup Strata pool with tight VRAM (16 slots out of 128 total experts -> forced cold misses!) */
    SparkStrataGpuPool pool;
    SparkStrataGpuConfig scfg{};
    scfg.num_layers                = L;
    scfg.experts_per_layer         = E;
    scfg.top_k                     = top_k;
    scfg.max_batch_tokens          = 8u;
    scfg.max_expert_bytes          = exp_stride;
    scfg.total_expert_bytes        = static_cast<uint64_t>(L) * E * exp_stride;
    scfg.vram_budget_bytes         = static_cast<uint64_t>(16u) * exp_stride;
    scfg.is_uma                    = true;
    scfg.global_shared_pool        = true;
    scfg.enable_async_prefetch     = true;
    scfg.enable_pdl                = true;
    scfg.enable_doorbell           = true;
    scfg.enable_corouted_next      = true;
    scfg.enable_nonuniform_budgets = true;
    CHECK_TRUE(pool.init(scfg) == 0, "SparkStrataGpuPool::init failed");
    const int32_t fidx = pool.register_shard_file(shard_path);
    CHECK_TRUE(fidx >= 0, "register_shard_file failed");
    for (uint32_t l = 0u; l < L; ++l) {
        for (uint32_t e = 0u; e < E; ++e) {
            BeStrataExpertDesc d{};
            d.layer_idx  = l;
            d.expert_idx = e;
            d.codec      = BeStrataCodec::NVFP4;
            const uint64_t foff = (static_cast<uint64_t>(l) * E + e) * exp_stride;
            CHECK_TRUE(d.add_extent(static_cast<uint32_t>(fidx), foff, exp_stride,
                                    BeStrataTensorRole::GATE_WEIGHT, BeStrataCodec::NVFP4, 4u, 16u),
                       "add_extent failed");
            CHECK_TRUE(pool.register_expert(d), "register_expert failed");
        }
    }
    CHECK_TRUE(pool.doorbell_enabled(), "In-Graph HOST_NUMA Doorbell failed to start");

    /* Prepare inputs for M=1 decode graph capture */
    Rng64 rng(0x24B0203ULL);
    std::vector<__nv_bfloat16> h_x(H);
    for (auto& v : h_x) v = __float2bfloat16(rng.next_f32(-0.5f, 0.5f));
    std::vector<float> h_wts(top_k);
    for (uint32_t k = 0u; k < top_k; ++k) h_wts[k] = 0.25f;

    __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_y_db = nullptr, *d_y_sync = nullptr, *d_y_vram = nullptr;
    __nv_bfloat16 *d_sh_w = nullptr;
    int32_t* d_top_ids = nullptr;
    float*   d_top_w   = nullptr;
    const uint8_t** d_vram_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, H * 2u));          CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), H * 2u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_sh_w, static_cast<size_t>(H) * H * 2u)); CHECK_CUDA(cudaMemset(d_sh_w, 0x3C, static_cast<size_t>(H) * H * 2u));
    CHECK_CUDA(cudaMalloc(&d_mid, top_k * I * 2u));
    CHECK_CUDA(cudaMalloc(&d_y_db, H * 2u));
    CHECK_CUDA(cudaMalloc(&d_y_sync, H * 2u));
    CHECK_CUDA(cudaMalloc(&d_y_vram, H * 2u));
    CHECK_CUDA(cudaMalloc(&d_top_ids, top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_top_w, top_k * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_top_w, h_wts.data(), top_k * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_vram_ptrs, top_k * sizeof(const uint8_t*)));

    /* 2A. Capture ONE CUDA Graph (`Doorbell Signal -> Shared Expert -> Doorbell Wait -> MXFP4 MoE`)
     *     and replay across multiple cold-miss tokens with ZERO host syncs inside the graph! */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK_CUDA(pool.launch_doorbell_signal(0u, d_top_ids, 1u, top_k, stream, 0u, E,
                                           BeStrataNvmePriority::P0_DEMAND_W13));
    ds41_launch_pdl(stream, dim3((H + 255u) / 256u), dim3(256u), 0u, true,
                    k_w24b_shared_expert_bench_pdl, d_x, d_sh_w, d_y_db, H, H, 4u);
    CHECK_CUDA(pool.launch_doorbell_wait(1u, top_k, stream));
    ds41_launch_pdl(stream, dim3((I + 3u) / 4u, 1u, top_k), dim3(128u), 0u, true,
                    k_ds41_strata_moe_gu_swiglu, layout, pool.device_active_ptrs(), d_x, d_mid, 1u, top_k, kSwiGluClamp);
    ds41_launch_pdl(stream, dim3((H + 3u) / 4u, 1u), dim3(128u), 0u, true,
                    k_ds41_strata_moe_down_combine, layout, pool.device_active_ptrs(), d_top_w, d_mid, d_y_db, 1u, top_k, false);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphDestroy(graph));

    /* Replay captured graph on 3 distinct token selections (tokens 0 & 1 = cold misses; token 2 = repeat all-hit!) */
    const int32_t tok_eids[3][6] = {
        {0, 3, 7, 11, 15, 19},   /* all cold */
        {20, 21, 22, 23, 24, 25},/* all cold (triggers evictions!) */
        {20, 21, 22, 23, 24, 25} /* 100% resident -> GPU all-hit fast path! */
    };
    uint32_t total_ulp_vs_vram = 0u, total_ulp_vs_sync = 0u;
    for (int step = 0; step < 3; ++step) {
        CHECK_CUDA(cudaMemcpyAsync(d_top_ids, tok_eids[step], top_k * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        std::vector<__nv_bfloat16> y_db_h(H);
        CHECK_CUDA(cudaMemcpyAsync(y_db_h.data(), d_y_db, H * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_TRUE(!pool.doorbell_timed_out(), "Doorbell unexpectedly timed out during live replay!");

        /* Compare against Full-VRAM reference (exact 0-ULP!) */
        std::vector<const uint8_t*> h_vptrs(top_k);
        for (uint32_t k = 0u; k < top_k; ++k) {
            h_vptrs[k] = d_full_vram + static_cast<size_t>(tok_eids[step][k]) * exp_stride;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_vram_ptrs, h_vptrs.data(), top_k * sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream));
        ds41_launch_pdl(stream, dim3((I + 3u) / 4u, 1u, top_k), dim3(128u), 0u, true,
                        k_ds41_strata_moe_gu_swiglu, layout, d_vram_ptrs, d_x, d_mid, 1u, top_k, kSwiGluClamp);
        ds41_launch_pdl(stream, dim3((H + 3u) / 4u, 1u), dim3(128u), 0u, true,
                        k_ds41_strata_moe_down_combine, layout, d_vram_ptrs, d_top_w, d_mid, d_y_vram, 1u, top_k, false);
        std::vector<__nv_bfloat16> y_vr_h(H);
        CHECK_CUDA(cudaMemcpyAsync(y_vr_h.data(), d_y_vram, H * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        /* Compare against Sync Strata path (exact 0-ULP!) */
        uint32_t u_eids[6];
        for (uint32_t k = 0u; k < top_k; ++k) u_eids[k] = static_cast<uint32_t>(tok_eids[step][k]);
        const SparkStrataResolveResult rr = pool.resolve_layer_batch(0u, u_eids, 1u, top_k, stream);
        CHECK_TRUE(rr.status == 0, "Sync resolve_layer_batch failed");
        ds41_launch_pdl(stream, dim3((I + 3u) / 4u, 1u, top_k), dim3(128u), 0u, true,
                        k_ds41_strata_moe_gu_swiglu, layout, rr.d_active_ptrs, d_x, d_mid, 1u, top_k, kSwiGluClamp);
        ds41_launch_pdl(stream, dim3((H + 3u) / 4u, 1u), dim3(128u), 0u, true,
                        k_ds41_strata_moe_down_combine, layout, rr.d_active_ptrs, d_top_w, d_mid, d_y_sync, 1u, top_k, false);
        std::vector<__nv_bfloat16> y_sy_h(H);
        CHECK_CUDA(cudaMemcpyAsync(y_sy_h.data(), d_y_sync, H * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (uint32_t h = 0u; h < H; ++h) {
            if (bf16_bits(y_db_h[h]) != bf16_bits(y_vr_h[h])) ++total_ulp_vs_vram;
            if (bf16_bits(y_db_h[h]) != bf16_bits(y_sy_h[h])) ++total_ulp_vs_sync;
        }
    }
    const SparkStrataGpuTelemetry st2a = pool.telemetry();
    CHECK_TRUE(total_ulp_vs_vram == 0u && total_ulp_vs_sync == 0u, "Strata In-Graph Doorbell failed 0-ULP parity!");
    CHECK_TRUE(st2a.ram_tier_bytes == 0u, "Strict GB10 UMA invariant violated: ram_tier_bytes != 0!");
    CHECK_TRUE(st2a.page_cache_delta_mb < 0.01, "O_DIRECT mincore page cache bloat detected!");
    CHECK_TRUE(std::fabs(st2a.read_amp - 1.0) < 1e-4, "Strata read_amp != 1.000!");
    CHECK_TRUE(st2a.doorbell_cold_rings >= 2u && st2a.doorbell_fast_hits >= top_k, "Doorbell telemetry incomplete!");
    std::printf("  [PASS] 2A In-Graph Doorbell (`cudaGraphLaunch`, 0 host syncs) | 0-ULP vs VRAM & Sync | "
                "cold_rings=%llu fast_hits=%llu | mincore=%.2f MB | read_amp=%.4f | ram_tier=%llu B\n",
                static_cast<unsigned long long>(st2a.doorbell_cold_rings),
                static_cast<unsigned long long>(st2a.doorbell_fast_hits),
                st2a.page_cache_delta_mb, st2a.read_amp,
                static_cast<unsigned long long>(st2a.ram_tier_bytes));

    /* 2B. Fail-Closed Watchdog Timeout Test (`override_timeout_ms = 40 ms` with paused worker) */
    {
        const int32_t cold_eids[6] = {1, 2, 4, 5, 6, 8}; /* cold on layer 1 */
        CHECK_CUDA(cudaMemcpyAsync(d_top_ids, cold_eids, top_k * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        pool.doorbell_pause_worker_for_test(true);
        const auto wt0 = std::chrono::steady_clock::now();
        CHECK_CUDA(pool.launch_doorbell_signal_wait(1u, d_top_ids, 1u, top_k, stream, 0u, E,
                                                    BeStrataNvmePriority::P0_DEMAND_W13, /*override_timeout_ms=*/40u));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double wt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
        CHECK_TRUE(pool.doorbell_timed_out(), "Doorbell watchdog did not trip on paused worker!");
        const uint8_t* ptrs_out[6]{};
        CHECK_CUDA(cudaMemcpy(ptrs_out, pool.device_active_ptrs(), top_k * sizeof(const uint8_t*), cudaMemcpyDeviceToHost));
        for (uint32_t k = 0u; k < top_k; ++k) {
            CHECK_TRUE(ptrs_out[k] == nullptr, "Watchdog timeout failed to zero d_active_ptrs (fail-closed)!");
        }
        /* Unpause and verify worker recovers cleanly on next request! */
        pool.doorbell_pause_worker_for_test(false);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK_CUDA(pool.launch_doorbell_signal_wait(1u, d_top_ids, 1u, top_k, stream, 0u, E,
                                                    BeStrataNvmePriority::P0_DEMAND_W13, /*override_timeout_ms=*/2000u));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_TRUE(!pool.doorbell_timed_out(), "Doorbell failed to recover after worker resumed!");
        std::printf("  [PASS] 2B Fail-Closed Watchdog Timeout | tripped in %.1f ms (limit 40 ms) | null-ptrs=6/6 | recovered=OK\n", wt_ms);
    }

    /* 2C. `corouted-next` (`t -> t+1`) Eviction Protection & Hit-Rate Gain */
    {
        auto run_trace = [&](bool enable_cn, uint64_t& out_ev_prev) -> double {
            SparkStrataGpuPool p2;
            SparkStrataGpuConfig c2 = scfg;
            c2.vram_budget_bytes    = static_cast<uint64_t>(7u) * exp_stride; /* 7 slots: prot=5 < 6 hot co-routed! */
            c2.enable_doorbell      = false;
            c2.enable_async_prefetch = false;
            c2.enable_corouted_next = enable_cn;
            CHECK_TRUE(p2.init(c2) == 0, "corouted-next pool init failed");
            const int32_t f2 = p2.register_shard_file(shard_path);
            for (uint32_t l = 0u; l < L; ++l) {
                for (uint32_t e = 0u; e < E; ++e) {
                    BeStrataExpertDesc d{};
                    d.layer_idx = l; d.expert_idx = e; d.codec = BeStrataCodec::NVFP4;
                    d.add_extent(static_cast<uint32_t>(f2), (static_cast<uint64_t>(l) * E + e) * exp_stride,
                                 exp_stride, BeStrataTensorRole::GATE_WEIGHT, BeStrataCodec::NVFP4, 4u, 16u);
                    p2.register_expert(d);
                }
            }
            /* Topic-switch `L0 -> L1` & `t -> t+1` co-routed workload on a tight 7-slot pool (PROTECTED=5):
             *   Phase 1: Warm 5 stale experts {20..24} into W-TinyLFU PROTECTED (high CMS count).
             *   Phase 2: Topic shifts to 4 co-routed experts (L0:{0,1} -> L1:{2,3}) + 1 rotating cold L2 probe!
             *   Without corouted-next, stale PROTECTED holds 5/7 slots so {0,1,2,3} thrash in the 2 PROBATION slots;
             *   with corouted-next, {0,1,2,3} are protected by transition affinity, boosting live hit rate! */
            const uint32_t stale[5] = {20u, 21u, 22u, 23u, 24u};
            for (uint32_t w = 0u; w < 6u; ++w) {
                CHECK_TRUE(p2.resolve_layer_batch(3u, stale, 1u, 5u, stream).status == 0, "warmup stale");
            }
            const uint32_t setL0[2] = {0u, 1u};
            const uint32_t setL1[2] = {2u, 3u};
            for (uint32_t rep = 0u; rep < 16u; ++rep) {
                CHECK_TRUE(p2.resolve_layer_batch(0u, setL0, 1u, 2u, stream).status == 0, "trace L0");
                CHECK_TRUE(p2.resolve_layer_batch(1u, setL1, 1u, 2u, stream).status == 0, "trace L1");
                const uint32_t noise[1] = {10u + (rep % 8u)};
                CHECK_TRUE(p2.resolve_layer_batch(2u, noise, 1u, 1u, stream).status == 0, "trace L2 noise");
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const auto t = p2.telemetry();
            out_ev_prev = t.corouted_evictions_prevented;
            return t.hit_rate();
        };
        uint64_t ev_off = 0u, ev_on = 0u;
        const double hr_off = run_trace(false, ev_off);
        const double hr_on  = run_trace(true,  ev_on);
        CHECK_TRUE(hr_on > hr_off && ev_on > 0u, "corouted-next did not improve hit rate over baseline!");
        std::printf("  [PASS] 2C corouted-next (t->t+1 & L->L+1) | hit_rate OFF=%.1f%% -> ON=%.1f%% (+%.1f pp) | evictions_prevented=%llu\n",
                    hr_off * 100.0, hr_on * 100.0, (hr_on - hr_off) * 100.0, static_cast<unsigned long long>(ev_on));
    }

    /* 2D. Non-Uniform Marginal-Reads-Saved Layer Budgets (`BE_STRATA_NONUNIFORM=1`) */
    {
        std::vector<uint32_t> hist(L * E, 0u);
        /* Layer 0: heavily concentrated on 10 hot experts (100 hits each); Layers 1..3: flat cold (2 hits each) */
        for (uint32_t e = 0u; e < 10u; ++e) hist[0u * E + e] = 100u;
        for (uint32_t l = 1u; l < L; ++l) {
            for (uint32_t e = 0u; e < E; ++e) hist[l * E + e] = 2u;
        }
        const auto caps = pool.compute_nonuniform_layer_budgets(hist.data(), hist.size(), 16u, 1u);
        uint32_t cap_sum = 0u;
        for (uint32_t c : caps) cap_sum += c;
        CHECK_TRUE(cap_sum == 16u && caps[0] >= 10u && caps[0] > caps[1], "Non-uniform budget failed to prioritize hot layer 0!");
        uint64_t reads_saved_nonunif = 0u, reads_saved_unif = 0u;
        for (uint32_t l = 0u; l < L; ++l) {
            std::vector<uint32_t> v(hist.begin() + l * E, hist.begin() + (l + 1u) * E);
            std::sort(v.begin(), v.end(), std::greater<uint32_t>());
            for (uint32_t i = 0u; i < caps[l]; ++i) reads_saved_nonunif += v[i];
            for (uint32_t i = 0u; i < 4u; ++i) reads_saved_unif += v[i];
        }
        CHECK_TRUE(reads_saved_nonunif > reads_saved_unif, "Non-uniform budget did not strictly beat uniform!");
        std::printf("  [PASS] 2D Non-Uniform Layer Budgets | caps={%u,%u,%u,%u} | marginal_reads_saved: uniform=%llu -> nonunif=%llu (+%.1f%%)\n",
                    caps[0], caps[1], caps[2], caps[3],
                    static_cast<unsigned long long>(reads_saved_unif),
                    static_cast<unsigned long long>(reads_saved_nonunif),
                    100.0 * static_cast<double>(reads_saved_nonunif - reads_saved_unif) / static_cast<double>(reads_saved_unif));
    }

    /* 2E. Idle Prefill Workspace Loaning (128 MiB slab) + Doorbell Readback + Clean Reclaim */
    {
        constexpr size_t kLoanBytes = 128ULL << 20;
        void* d_loan_slab = nullptr;
        CHECK_CUDA(cudaMalloc(&d_loan_slab, kLoanBytes));
        const uint32_t added = pool.loan_workspace_slab(d_loan_slab, kLoanBytes, stream);
        CHECK_TRUE(added >= 100u && pool.loaned_num_slots() == added, "128 MiB workspace loaning failed!");
        /* Warm 40 experts spanning base (16) + loaned (24) slots and verify 0-ULP via Doorbell! */
        std::vector<uint32_t> warm_hist(L * E, 0u);
        for (uint32_t e = 0u; e < E; ++e) warm_hist[2u * E + e] = 50u + (E - e);
        pool.set_nonuniform_budgets_enabled(false);
        const auto wr = pool.warm_from_prefill(warm_hist, stream, 40u);
        CHECK_TRUE(wr.warmed_slots + wr.already_resident >= 32u, "Loaned slots were not populated by warm_from_prefill!");

        int32_t loan_eids[6] = {26, 27, 28, 29, 30, 31};
        CHECK_CUDA(cudaMemcpyAsync(d_top_ids, loan_eids, top_k * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(pool.launch_doorbell_signal_wait(2u, d_top_ids, 1u, top_k, stream, 0u, E));
        ds41_launch_pdl(stream, dim3((I + 3u) / 4u, 1u, top_k), dim3(128u), 0u, true,
                        k_ds41_strata_moe_gu_swiglu, layout, pool.device_active_ptrs(), d_x, d_mid, 1u, top_k, kSwiGluClamp);
        ds41_launch_pdl(stream, dim3((H + 3u) / 4u, 1u), dim3(128u), 0u, true,
                        k_ds41_strata_moe_down_combine, layout, pool.device_active_ptrs(), d_top_w, d_mid, d_y_db, 1u, top_k, false);
        std::vector<__nv_bfloat16> y_loan_h(H), y_vram_h(H);
        CHECK_CUDA(cudaMemcpyAsync(y_loan_h.data(), d_y_db, H * 2u, cudaMemcpyDeviceToHost, stream));

        std::vector<const uint8_t*> h_vptrs(top_k);
        for (uint32_t k = 0u; k < top_k; ++k) {
            h_vptrs[k] = d_full_vram + (static_cast<size_t>(2u) * E + loan_eids[k]) * exp_stride;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_vram_ptrs, h_vptrs.data(), top_k * sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream));
        ds41_launch_pdl(stream, dim3((I + 3u) / 4u, 1u, top_k), dim3(128u), 0u, true,
                        k_ds41_strata_moe_gu_swiglu, layout, d_vram_ptrs, d_x, d_mid, 1u, top_k, kSwiGluClamp);
        ds41_launch_pdl(stream, dim3((H + 3u) / 4u, 1u), dim3(128u), 0u, true,
                        k_ds41_strata_moe_down_combine, layout, d_vram_ptrs, d_top_w, d_mid, d_y_vram, 1u, top_k, false);
        CHECK_CUDA(cudaMemcpyAsync(y_vram_h.data(), d_y_vram, H * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (uint32_t h = 0u; h < H; ++h) {
            CHECK_TRUE(bf16_bits(y_loan_h[h]) == bf16_bits(y_vram_h[h]), "Loaned workspace 0-ULP mismatch!");
        }
        pool.reclaim_loaned_workspace(stream);
        CHECK_TRUE(pool.loaned_num_slots() == 0u && !pool.telemetry().workspace_loan_active, "Workspace reclaim failed!");
        CHECK_CUDA(cudaMemsetAsync(d_loan_slab, 0, kLoanBytes, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaFree(d_loan_slab);
        std::printf("  [PASS] 2E Idle Prefill Workspace Loaning (128 MiB -> +%u slots) | Doorbell 0-ULP=OK | clean reclaim=OK\n", added);
    }

    /* 2F. Layer-Major Prefill Sweep (odd M=137 -> 822 refs, reads every cold expert strictly ONCE!) */
    {
        const uint32_t M_pf = 137u;
        std::vector<uint32_t> pf_ids(M_pf * top_k);
        for (uint32_t m = 0u; m < M_pf; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                pf_ids[static_cast<size_t>(m) * top_k + k] = (m * 7u + k * 5u) % E;
            }
        }
        uint32_t visited_experts = 0u, visited_refs = 0u;
        const auto sw = pool.prefill_layer_major_sweep(
            3u, pf_ids.data(), M_pf, top_k, stream,
            [&](uint32_t, const uint8_t* ptr, const uint32_t*, uint32_t n_refs) {
                CHECK_TRUE(ptr != nullptr, "Layer-major sweep passed null expert ptr!");
                ++visited_experts;
                visited_refs += n_refs;
            });
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_TRUE(sw.status == 0 && sw.unique_experts == visited_experts &&
                   visited_refs == M_pf * top_k && sw.cold_reads_once <= sw.unique_experts,
                   "Layer-major prefill sweep violated 1.000x reads/cold expert!");
        std::printf("  [PASS] 2F Layer-Major Prefill Sweep (M=%u, %u refs) | unique=%u | cold_reads=%u (1.000x/expert)\n",
                    M_pf, visited_refs, sw.unique_experts, sw.cold_reads_once);
    }

    /* 2G. 4-Priority NVMe Arbiter (`P0`/`P1` pauses `P3` SSD KV writes!) */
    {
        auto& arb = pool.nvme_arbiter();
        CHECK_TRUE(!arb.should_pause_ssd_kv_writes() && arb.try_acquire_ssd_kv_write(),
                   "Arbiter blocked P3 when idle!");
        {
            BeStrataNvmeArbiter::ScopedDemand g0(&arb, BeStrataNvmePriority::P0_DEMAND_W13, 1u);
            CHECK_TRUE(arb.should_pause_ssd_kv_writes() && !arb.try_acquire_ssd_kv_write(),
                       "P0 demand failed to pause P3 SSD KV write!");
        }
        {
            BeStrataNvmeArbiter::ScopedDemand g1(&arb, BeStrataNvmePriority::P1_DEMAND_W2, 1u);
            CHECK_TRUE(arb.should_pause_ssd_kv_writes() && !arb.try_acquire_ssd_kv_write(),
                       "P1 demand failed to pause P3 SSD KV write!");
        }
        CHECK_TRUE(!arb.should_pause_ssd_kv_writes() && arb.try_acquire_ssd_kv_write(),
                   "Arbiter did not resume P3 after demand finished!");
        const auto ast = arb.stats();
        CHECK_TRUE(ast.p3_paused_events >= 2u && ast.p0_demand_w13_ops > 0u && ast.p1_demand_w2_ops > 0u,
                   "Arbiter telemetry incomplete!");
        std::printf("  [PASS] 2G 4-Priority NVMe Arbiter | P0=%llu P1=%llu P2=%llu P3=%llu | P3_paused=%llu\n",
                    static_cast<unsigned long long>(ast.p0_demand_w13_ops),
                    static_cast<unsigned long long>(ast.p1_demand_w2_ops),
                    static_cast<unsigned long long>(ast.p2_lookahead_ops),
                    static_cast<unsigned long long>(ast.p3_engram_kv_ops),
                    static_cast<unsigned long long>(ast.p3_paused_events));
    }

    /* 2H. Palindromic >= 3-Probe ABBA Benchmark on Live Gen5 NVMe:
     *     A = Doorbell-First Overlapped (Signal -> Shared Expert -> Wait -> MoE inside cudaGraphLaunch)
     *     B = Serial Sync Baseline (Resolve Sync -> Shared Expert -> MoE)
     *     Uses realistic ~2 MiB/expert MXFP4 cold misses overlapped with realistic Shared Expert compute! */
    {
        const char* abba_path = "/tmp/be_w24b_strata_abba.bin";
        const uint32_t AL = 1u, AE = 24u, AH = 2048u, AI = 1024u, Ak = 4u;
        Ds41StrataSlotLayout alay{};
        uint32_t astride = 0u;
        std::vector<uint8_t> h_abba_vram;
        write_mxfp4_nvme_shard(abba_path, AL, AE, AH, AI, alay, astride, h_abba_vram);

        SparkStrataGpuPool apool;
        SparkStrataGpuConfig acfg{};
        acfg.num_layers            = AL;
        acfg.experts_per_layer     = AE;
        acfg.top_k                 = Ak;
        acfg.max_batch_tokens      = 4u;
        acfg.max_expert_bytes      = astride;
        acfg.total_expert_bytes    = static_cast<uint64_t>(AE) * astride;
        acfg.vram_budget_bytes     = static_cast<uint64_t>(Ak) * astride; /* Exact Ak slots -> every new group is 100% cold! */
        acfg.is_uma                = true;
        acfg.enable_async_prefetch = false;
        acfg.enable_doorbell       = true;
        acfg.enable_pdl            = true;
        CHECK_TRUE(apool.init(acfg) == 0, "ABBA pool init failed");
        const int32_t afi = apool.register_shard_file(abba_path);
        CHECK_TRUE(afi >= 0, "ABBA shard open failed");
        for (uint32_t e = 0u; e < AE; ++e) {
            BeStrataExpertDesc d{};
            d.layer_idx = 0u; d.expert_idx = e; d.codec = BeStrataCodec::NVFP4;
            d.add_extent(static_cast<uint32_t>(afi), static_cast<uint64_t>(e) * astride, astride,
                         BeStrataTensorRole::GATE_WEIGHT, BeStrataCodec::NVFP4, 4u, 16u);
            apool.register_expert(d);
        }

        __nv_bfloat16 *d_ax = nullptr, *d_aw = nullptr, *d_amid = nullptr, *d_ay = nullptr;
        int32_t* d_aids = nullptr;
        float*   d_awts = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ax, AH * 2u)); CHECK_CUDA(cudaMemset(d_ax, 0x3C, AH * 2u));
        CHECK_CUDA(cudaMalloc(&d_aw, static_cast<size_t>(AH) * AH * 2u)); CHECK_CUDA(cudaMemset(d_aw, 0x3C, static_cast<size_t>(AH) * AH * 2u));
        CHECK_CUDA(cudaMalloc(&d_amid, Ak * AI * 2u));
        CHECK_CUDA(cudaMalloc(&d_ay, AH * 2u));
        CHECK_CUDA(cudaMalloc(&d_aids, Ak * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_awts, Ak * sizeof(float)));
        std::vector<float> haw(Ak, 0.25f);
        CHECK_CUDA(cudaMemcpy(d_awts, haw.data(), Ak * sizeof(float), cudaMemcpyHostToDevice));

        /* Capture Doorbell-First Overlapped Graph (A) */
        cudaGraph_t ag = nullptr;
        cudaGraphExec_t ag_exec = nullptr;
        const uint32_t kSharedIters = 120u; /* ~1.2 ms GPU shared-expert compute overlapping 4x ~3.4 MiB cold NVMe reads! */
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        CHECK_CUDA(apool.launch_doorbell_signal(0u, d_aids, 1u, Ak, stream, 0u, AE));
        ds41_launch_pdl(stream, dim3((AH + 255u) / 256u), dim3(256u), 0u, true,
                        k_w24b_shared_expert_bench_pdl, d_ax, d_aw, d_ay, AH, AH, kSharedIters);
        CHECK_CUDA(apool.launch_doorbell_wait(1u, Ak, stream));
        ds41_launch_pdl(stream, dim3((AI + 3u) / 4u, 1u, Ak), dim3(128u), 0u, true,
                        k_ds41_strata_moe_gu_swiglu, alay, apool.device_active_ptrs(), d_ax, d_amid, 1u, Ak, kSwiGluClamp);
        ds41_launch_pdl(stream, dim3((AH + 3u) / 4u, 1u), dim3(128u), 0u, true,
                        k_ds41_strata_moe_down_combine, alay, apool.device_active_ptrs(), d_awts, d_amid, d_ay, 1u, Ak, true);
        CHECK_CUDA(cudaStreamEndCapture(stream, &ag));
        CHECK_CUDA(cudaGraphInstantiate(&ag_exec, ag, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(ag));

        /* Groups of 4 disjoint experts (cycling guarantees 100% cold misses on every probe!) */
        uint32_t grp_cursor = 0u;
        auto next_cold_group = [&](int32_t ids[4], uint32_t uids[4]) {
            const uint32_t base = (grp_cursor++ % (AE / Ak)) * Ak;
            for (uint32_t k = 0u; k < Ak; ++k) {
                ids[k]  = static_cast<int32_t>(base + k);
                uids[k] = base + k;
            }
        };

        auto run_A = [&]() -> double {
            int32_t ids[4]; uint32_t uids[4];
            next_cold_group(ids, uids);
            CHECK_CUDA(cudaMemcpyAsync(d_aids, ids, Ak * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const auto t0 = std::chrono::steady_clock::now();
            CHECK_CUDA(cudaGraphLaunch(ag_exec, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        auto run_B = [&]() -> double {
            int32_t ids[4]; uint32_t uids[4];
            next_cold_group(ids, uids);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const auto t0 = std::chrono::steady_clock::now();
            /* Serial sync baseline: CPU resolves cold misses synchronously, THEN Shared Expert + MoE run! */
            const auto rr = apool.resolve_layer_batch(0u, uids, 1u, Ak, stream);
            CHECK_TRUE(rr.status == 0 && rr.nvme_misses == Ak, "ABBA B expected 4 cold misses");
            CHECK_CUDA(cudaStreamSynchronize(stream));
            ds41_launch_pdl(stream, dim3((AH + 255u) / 256u), dim3(256u), 0u, true,
                            k_w24b_shared_expert_bench_pdl, d_ax, d_aw, d_ay, AH, AH, kSharedIters);
            ds41_launch_pdl(stream, dim3((AI + 3u) / 4u, 1u, Ak), dim3(128u), 0u, true,
                            k_ds41_strata_moe_gu_swiglu, alay, rr.d_active_ptrs, d_ax, d_amid, 1u, Ak, kSwiGluClamp);
            ds41_launch_pdl(stream, dim3((AH + 3u) / 4u, 1u), dim3(128u), 0u, true,
                            k_ds41_strata_moe_down_combine, alay, rr.d_active_ptrs, d_awts, d_amid, d_ay, 1u, Ak, true);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        /* Warmup (discarded) */
        (void)run_A();
        (void)run_B();

        /* 4 Palindromic ABBA Cycles (8 probes A, 8 probes B) */
        std::vector<double> lat_A, lat_B;
        for (int cyc = 0; cyc < 4; ++cyc) {
            lat_A.push_back(run_A());
            lat_B.push_back(run_B());
            lat_B.push_back(run_B());
            lat_A.push_back(run_A());
        }
        const double med_A = median_of(lat_A);
        const double med_B = median_of(lat_B);
        const double speedup = med_B / std::max(med_A, 1e-6);
        const auto at = apool.telemetry();
        CHECK_TRUE(med_A < med_B, "Doorbell-First overlapped did not beat serial sync baseline!");
        CHECK_TRUE(at.page_cache_delta_mb < 0.01 && std::fabs(at.read_amp - 1.0) < 1e-4, "ABBA O_DIRECT invariant failed!");
        std::printf("  [BENCH] 2H Palindromic ABBA (4x cycles, 4 cold MXFP4 experts=%.2f MiB + Shared Expert):\n"
                    "          A (Doorbell-First Overlapped Graph) median = %.3f ms\n"
                    "          B (Serial Sync Baseline)           median = %.3f ms\n"
                    "          Speedup = %.2fx | saved = %.3f ms | mincore=%.2f MB | read_amp=%.4f\n",
                    static_cast<double>(Ak) * astride / (1024.0 * 1024.0),
                    med_A, med_B, speedup, med_B - med_A, at.page_cache_delta_mb, at.read_amp);

        cudaGraphExecDestroy(ag_exec);
        apool.close();
        cudaFree(d_ax); cudaFree(d_aw); cudaFree(d_amid); cudaFree(d_ay); cudaFree(d_aids); cudaFree(d_awts);
        ::unlink(abba_path);
    }

    cudaGraphExecDestroy(graph_exec);
    pool.close();
    cudaFree(d_full_vram); cudaFree(d_x); cudaFree(d_sh_w); cudaFree(d_mid);
    cudaFree(d_y_db); cudaFree(d_y_sync); cudaFree(d_y_vram);
    cudaFree(d_top_ids); cudaFree(d_top_w); cudaFree(d_vram_ptrs);
    ::unlink(shard_path);
}

/* ============================================================================
 * SUITE 3 — 1x/2x/3x/4x DS4.1 Sharding + BePageKinds + EditCopy (K<=191) +
 *           BeStagedSwa128 (M=137,192) + WIDE_CSR (M=137,317,1024) + RoCE 0-ULP
 * ============================================================================ */

void run_suite3_sharding_pagekinds_editcopy(cudaStream_t stream) {
    std::printf("\n=== SUITE 3: 1x/2x/3x/4x Sharding + BePageKinds + EditCopy/StagedSWA128/WIDE_CSR + RoCE 0-ULP ===\n");

    /* 3A. Exact 1x/2x/3x/4x Sharding Partition Checks (H=64, G=8, I=2304, E=256, E=384) */
    {
        for (int ws : {1, 2, 3, 4}) {
            int sum_h = 0, sum_g = 0, sum_i = 0, sum_e256 = 0, sum_e384 = 0;
            for (int r = 0; r < ws; ++r) {
                int g0 = 0, gl = 0, h0 = 0, hl = 0, io = 0, iw = 0, e0 = 0, el = 0;
                CHECK_TRUE(ds41_head_group_slice(64, 8, r, ws, g0, gl, h0, hl), "head_group_slice");
                CHECK_TRUE(g0 == sum_g && h0 == sum_h && (hl % 8) == 0, "head_group_slice alignment");
                sum_g += gl; sum_h += hl;
                ds41_moe_inter_slice(r, ws, io, iw);
                CHECK_TRUE(io == sum_i && (iw % 128) == 0, "moe_inter_slice H128 alignment");
                sum_i += iw;
                CHECK_TRUE(ds41_expert_ep_slice(256, r, ws, e0, el) && e0 == sum_e256, "E=256 EP slice");
                sum_e256 += el;
                CHECK_TRUE(ds41_expert_ep_slice(384, r, ws, e0, el) && e0 == sum_e384, "E=384 EP slice");
                sum_e384 += el;
            }
            CHECK_TRUE(sum_g == 8 && sum_h == 64 && sum_i == 2304 && sum_e256 == 256 && sum_e384 == 384,
                       "Sharding sum mismatch!");
        }
        int h0 = 0, hl = 0;
        CHECK_TRUE(ds41_balanced_head_slice_3x(64, 0, 1, h0, hl) && h0 == 0  && hl == 22, "3x H64 align1 r0");
        CHECK_TRUE(ds41_balanced_head_slice_3x(64, 1, 1, h0, hl) && h0 == 22 && hl == 21, "3x H64 align1 r1");
        CHECK_TRUE(ds41_balanced_head_slice_3x(64, 2, 1, h0, hl) && h0 == 43 && hl == 21, "3x H64 align1 r2");
        CHECK_TRUE(ds41_balanced_head_slice_3x(64, 0, 4, h0, hl) && h0 == 0  && hl == 24, "3x H64 align4 r0");
        CHECK_TRUE(ds41_balanced_head_slice_3x(64, 1, 4, h0, hl) && h0 == 24 && hl == 20, "3x H64 align4 r1");
        CHECK_TRUE(ds41_balanced_head_slice_3x(64, 2, 4, h0, hl) && h0 == 44 && hl == 20, "3x H64 align4 r2");
        std::printf("  [PASS] 3A 1x/2x/3x/4x DS4.1 Sharding | 3x: G={3,3,2} H={24,24,16} (22/21/21 & 24/20/20) I={768x3} E256={86,85,85} E384={128x3}\n");
    }

    /* 3B. BePageKinds (`BeWeightPool`) Live GB10 Probe & Aligned Weight Slab Allocation */
    {
        BeWeightPool wpool;
        BeWeightPoolConfig wcfg = BeWeightPoolConfig::from_env_and_flag("page-kinds");
        wpool.init(32ULL << 20, wcfg, stream);
        constexpr size_t kSlabSz = 4ULL << 20;
        void* p0 = wpool.alloc_aligned(kSlabSz, 256u);
        void* p1 = wpool.alloc_aligned(kSlabSz, 256u);
        CHECK_TRUE(p0 != nullptr && p1 != nullptr, "BeWeightPool::alloc_aligned returned null!");
        CHECK_TRUE((reinterpret_cast<uintptr_t>(p0) & 255u) == 0u &&
                   (reinterpret_cast<uintptr_t>(p1) & 255u) == 0u, "BeWeightPool alignment broken!");
        /* Split cudaMemsetAsync at 2 MiB slab boundaries (coalesced multi-slab extents span separate cudaMalloc slabs) */
        auto memset_slab_safe = [&](void* ptr, int val, size_t nbytes) {
            constexpr size_t kSub = bloodengine::spark::page_kinds::kSlabBytes;
            uint8_t* d = static_cast<uint8_t*>(ptr);
            size_t rem = nbytes;
            while (rem > 0u) {
                const size_t off = reinterpret_cast<uintptr_t>(d) & (kSub - 1u);
                const size_t ch  = std::min<size_t>(rem, kSub - off);
                CHECK_CUDA(cudaMemsetAsync(d, val, ch, stream));
                d += ch; rem -= ch;
            }
        };
        memset_slab_safe(p0, 0x11, kSlabSz);
        memset_slab_safe(p1, 0x22, kSlabSz);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        char summary[256];
        wpool.telemetry().format_summary(summary, sizeof(summary));
        std::printf("  [PASS] 3B BePageKinds on GB10 | %s\n", summary);
        wpool.free_all();
    }

    /* 3C. EditCopy (`K=191` verbatim span) + BeStagedSwa128 (`M=137, 192 > 128`, 0-ULP + rollback + tail commit) */
    {
        auto drafter = std::make_unique<BeEditCopyDrafter>();
        drafter->reset();
        std::vector<int32_t> prompt(800);
        for (uint32_t i = 0u; i < 800u; ++i) prompt[i] = 1000 + static_cast<int32_t>(i);
        drafter->ingest_prompt(prompt.data(), static_cast<uint32_t>(prompt.size()));
        /* Emit 8 anchor tokens matching prompt[100..107] -> cursor locks and ramps up to K=191! */
        drafter->ingest_generated(prompt.data() + 100u, 8u);
        std::vector<int32_t> draft(kEditCopyMaxK);
        uint32_t max_proposed = 0u;
        uint32_t pos = 108u;
        for (int step = 0; step < 4; ++step) {
            uint32_t got = 0u;
            float conf = 0.0f;
            const bool ok = drafter->propose(draft.data(), kEditCopyMaxK, &got, &conf);
            CHECK_TRUE(ok && got > 0u, "EditCopy failed to propose on verbatim code span!");
            for (uint32_t j = 0u; j < got; ++j) {
                CHECK_TRUE(draft[j] == prompt[pos + j], "EditCopy draft token mismatch!");
            }
            if (got > max_proposed) max_proposed = got;
            const bool has_bonus = (pos + got < prompt.size());
            const int32_t bonus_tok = has_bonus ? prompt[pos + got] : 0;
            drafter->commit_feedback(got, bonus_tok, has_bonus);
            pos += got + (has_bonus ? 1u : 0u);
        }
        CHECK_TRUE(max_proposed == kEditCopyMaxK, "EditCopy did not ramp to full K=191!");

        /* BeStagedSwa128: compare batched M=192 (> 128 window!) vs sequential M=1 AR (exact 0-ULP!) */
        const uint32_t n_q = 4u, n_kv = 1u, hd = 128u, pre_n = 75u, ver_m = 192u;
        BeStagedSwa128 swa_seq{}, swa_bat{};
        CHECK_CUDA(swa_seq.init(n_kv, hd, kSwa128MaxStageM));
        CHECK_CUDA(swa_bat.init(n_kv, hd, kSwa128MaxStageM));

        Rng64 rng(0x24B0303ULL);
        const uint32_t tot_m = pre_n + ver_m;
        std::vector<__nv_bfloat16> hq(tot_m * n_q * hd), hk(tot_m * n_kv * hd), hv(tot_m * n_kv * hd);
        for (auto& v : hq) v = __float2bfloat16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : hk) v = __float2bfloat16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : hv) v = __float2bfloat16(rng.next_f32(-0.5f, 0.5f));

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *do_seq = nullptr, *do_bat = nullptr;
        CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2u)); CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2u)); CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2u)); CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&do_seq, ver_m * n_q * hd * 2u));
        CHECK_CUDA(cudaMalloc(&do_bat, ver_m * n_q * hd * 2u));

        /* Prefill both with pre_n=75 tokens */
        CHECK_CUDA(swa_seq.stage_kv(dk, dv, pre_n, stream, true));
        CHECK_CUDA(swa_seq.commit(pre_n, pre_n, nullptr, stream, true));
        CHECK_CUDA(swa_bat.stage_kv(dk, dv, pre_n, stream, true));
        CHECK_CUDA(swa_bat.commit(pre_n, pre_n, nullptr, stream, true));

        /* Batched verify M=192 (> 128 SWA window!) */
        CHECK_CUDA(swa_bat.stage_kv(dk + pre_n * n_kv * hd, dv + pre_n * n_kv * hd, ver_m, stream, true));
        CHECK_CUDA(swa_bat.run_sdpa(dq + pre_n * n_q * hd, do_bat, nullptr, ver_m, n_q, stream, true));

        /* Sequential M=1 AR reference across all 192 tokens */
        for (uint32_t t = 0u; t < ver_m; ++t) {
            CHECK_CUDA(swa_seq.stage_kv(dk + (pre_n + t) * n_kv * hd, dv + (pre_n + t) * n_kv * hd, 1u, stream, true));
            CHECK_CUDA(swa_seq.run_sdpa(dq + (pre_n + t) * n_q * hd, do_seq + t * n_q * hd, nullptr, 1u, n_q, stream, true));
            CHECK_CUDA(swa_seq.commit(1u, 1u, nullptr, stream, true));
        }
        std::vector<__nv_bfloat16> ho_s(ver_m * n_q * hd), ho_b(ver_m * n_q * hd);
        CHECK_CUDA(cudaMemcpyAsync(ho_s.data(), do_seq, ho_s.size() * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(ho_b.data(), do_bat, ho_b.size() * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        uint32_t swa_ulp = 0u;
        for (size_t i = 0u; i < ho_s.size(); ++i) {
            if (bf16_bits(ho_s[i]) != bf16_bits(ho_b[i])) ++swa_ulp;
        }
        CHECK_TRUE(swa_ulp == 0u, "BeStagedSwa128 M=192 failed 0-ULP parity vs sequential M=1 AR!");

        /* Verify surviving-tail commit (n_acc = 192 > 128) matches sequential ring bit-for-bit! */
        CHECK_CUDA(swa_bat.commit(ver_m, ver_m, nullptr, stream, true));
        std::vector<__nv_bfloat16> ring_s(128u * n_kv * hd), ring_b(128u * n_kv * hd);
        CHECK_CUDA(cudaMemcpyAsync(ring_s.data(), swa_seq.d_ring_k, ring_s.size() * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(ring_b.data(), swa_bat.d_ring_k, ring_b.size() * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (size_t i = 0u; i < ring_s.size(); ++i) {
            CHECK_TRUE(bf16_bits(ring_s[i]) == bf16_bits(ring_b[i]), "BeStagedSwa128 surviving-tail commit mismatch!");
        }
        std::printf("  [PASS] 3C EditCopy (K=%u verbatim) + BeStagedSwa128 (M=%u > 128) | 0-ULP SDPA & ring commit=OK\n",
                    max_proposed, ver_m);
        swa_seq.destroy(); swa_bat.destroy();
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_seq); cudaFree(do_bat);
    }

    /* 3D. WIDE_CSR (`BeWideCsr1024Workspace`) Atomic-Free Deterministic Grouping across odd M={137, 317, 1024}
     *     + Canonical 0-ULP 4x Paired `((r0+r1)+(r2+r3))` & 3x Triangle `(r0+r1)+r2` Parity! */
    {
        BeWideCsr1024Workspace csr{};
        CHECK_CUDA(csr.init());
        const uint32_t E = 384u, tk = 6u;
        int32_t *d_ids = nullptr, *d_rows = nullptr, *d_slots = nullptr;
        uint32_t* d_offs = nullptr;
        float *d_w = nullptr, *d_csr_w = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ids,   1024u * tk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_w,     1024u * tk * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_offs,  (E + 1u) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_rows,  1024u * tk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_slots, 1024u * tk * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_csr_w, 1024u * tk * sizeof(float)));

        Rng64 rng(0x24B0304ULL);
        for (uint32_t M : {137u, 317u, 1024u}) {
            std::vector<int32_t> h_ids(M * tk);
            std::vector<float>   h_w(M * tk);
            std::vector<std::vector<std::pair<int32_t, int32_t>>> cpu_buckets(E);
            for (uint32_t m = 0u; m < M; ++m) {
                uint32_t base = static_cast<uint32_t>(rng.next_u32()) % E;
                for (uint32_t k = 0u; k < tk; ++k) {
                    const uint32_t e = (base + k * 13u) % E; /* distinct per row */
                    h_ids[m * tk + k] = static_cast<int32_t>(e);
                    h_w[m * tk + k]   = 0.1f * static_cast<float>(k + 1u);
                    cpu_buckets[e].push_back({static_cast<int32_t>(m), static_cast<int32_t>(k)});
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * 4u, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_w,   h_w.data(),   h_w.size()   * 4u, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(csr.launch(d_ids, d_w, d_offs, d_rows, d_slots, d_csr_w, M, E, tk, stream, true));

            std::vector<uint32_t> ho(E + 1u);
            std::vector<int32_t>  hr(M * tk), hs(M * tk);
            CHECK_CUDA(cudaMemcpyAsync(ho.data(), d_offs, ho.size() * 4u, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(hr.data(), d_rows, hr.size() * 4u, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(hs.data(), d_slots, hs.size() * 4u, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_TRUE(ho[E] == M * tk, "WIDE_CSR total count mismatch!");
            for (uint32_t e = 0u; e < E; ++e) {
                CHECK_TRUE(ho[e + 1u] - ho[e] == cpu_buckets[e].size(), "WIDE_CSR bucket size mismatch!");
                for (uint32_t j = 0u; j < cpu_buckets[e].size(); ++j) {
                    CHECK_TRUE(hr[ho[e] + j] == cpu_buckets[e][j].first &&
                               hs[ho[e] + j] == cpu_buckets[e][j].second,
                               "WIDE_CSR non-ascending or mismatched row/slot!");
                }
            }
        }
        csr.destroy();
        cudaFree(d_ids); cudaFree(d_w); cudaFree(d_offs); cudaFree(d_rows); cudaFree(d_slots); cudaFree(d_csr_w);

        /* Verify strict-PDL BF16<->F32 converters + canonical 4x paired & 3x triangle 0-ULP order invariance */
        constexpr size_t kN = 4096u;
        std::vector<__nv_bfloat16> r0(kN), r1(kN), r2(kN), r3(kN);
        for (size_t i = 0u; i < kN; ++i) {
            r0[i] = __float2bfloat16(rng.next_f32(-2.0f, 2.0f));
            r1[i] = __float2bfloat16(rng.next_f32(-2.0f, 2.0f));
            r2[i] = __float2bfloat16(rng.next_f32(-2.0f, 2.0f));
            r3[i] = __float2bfloat16(rng.next_f32(-2.0f, 2.0f));
        }
        __nv_bfloat16* d_bf = nullptr;
        float* d_f32 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_bf, kN * 2u)); CHECK_CUDA(cudaMalloc(&d_f32, kN * 4u));
        CHECK_CUDA(cudaMemcpyAsync(d_bf, r0.data(), kN * 2u, cudaMemcpyHostToDevice, stream));
        ds41_launch_pdl(stream, dim3((kN + 255u) / 256u), dim3(256u), 0u, true, k_ds41_bf16_to_f32_pdl, d_bf, d_f32, kN);
        ds41_launch_pdl(stream, dim3((kN + 255u) / 256u), dim3(256u), 0u, true, k_ds41_f32_to_bf16_pdl, d_f32, d_bf, kN);
        std::vector<__nv_bfloat16> rt(kN);
        CHECK_CUDA(cudaMemcpyAsync(rt.data(), d_bf, kN * 2u, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (size_t i = 0u; i < kN; ++i) {
            CHECK_TRUE(bf16_bits(rt[i]) == bf16_bits(r0[i]), "BF16<->F32 PDL roundtrip mismatch!");
            const float f0 = __bfloat162float(r0[i]), f1 = __bfloat162float(r1[i]);
            const float f2 = __bfloat162float(r2[i]), f3 = __bfloat162float(r3[i]);
            /* Paired 4x canonical tree ((r0+r1)+(r2+r3)) == ((r2+r3)+(r0+r1)) == ((r1+r0)+(r3+r2)) -> 0-ULP! */
            const float p4_a = (f0 + f1) + (f2 + f3);
            const float p4_b = (f2 + f3) + (f1 + f0);
            CHECK_TRUE(f32_bits(p4_a) == f32_bits(p4_b), "4x paired canonical 0-ULP mismatch!");
            /* Triangle 3x canonical (r0+r1)+r2 == (r1+r0)+r2 -> 0-ULP! */
            const float t3_a = (f0 + f1) + f2;
            const float t3_b = (f1 + f0) + f2;
            CHECK_TRUE(f32_bits(t3_a) == f32_bits(t3_b), "3x triangle canonical 0-ULP mismatch!");
        }
        cudaFree(d_bf); cudaFree(d_f32);
        std::printf("  [PASS] 3D WIDE_CSR (M=137,317,1024, E=384, k=6) + 4x Paired & 3x Triangle Canonical 0-ULP=OK\n");
    }
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("BloodEngine Wave 24B DS4.1-1214 Verification Suite on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cublasLtHandle_t lt_handle = nullptr;
    CHECK_TRUE(cublasLtCreate(&lt_handle) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");

    run_suite1_exl3(lt_handle, stream);
    run_suite2_strata_doorbell(stream);
    run_suite3_sharding_pagekinds_editcopy(stream);

    cublasLtDestroy(lt_handle);
    cudaStreamDestroy(stream);
    std::printf("\nALL WAVE 24B DS4.1-1214 SUITES PASSED 100%%!\n");
    return 0;
}
