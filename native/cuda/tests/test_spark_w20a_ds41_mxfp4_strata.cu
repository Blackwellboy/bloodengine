/*
 * test_spark_w20a_ds41_mxfp4_strata.cu — Wave 20A DeepSeek-V4.1-Flash-1214 Native MXFP4/NVFP4 MoE,
 *                                        OMMA.SF Grouped TC Prefill, Hardware-Physics Strata NVMe,
 *                                        Certified LM Head (V=129280, D=5120), & Live PDL Verification.
 *
 * Tests & Palindromic ABBA Benchmarks (>= 5 probes, warmup discarded, median reported):
 *   1. Native OCP MXFP4 (E2M1 + UE8M0 g32) Routed-MoE Decode (M=1..16):
 *        - Odd unaligned shape (D=137, I=317, E=19, top_k=5) vs CPU FP64 exact reference
 *        - Real DS4.1 shape (D=5120, I=2304, top_k=6) vs CPU FP64 exact reference
 *        - Law-7 strict 0-ULP parity: M=1 == M=2 == M=5 == M=8 == M=16 (0 bit diffs)
 *        - Cold-DRAM bandwidth (GB/s) rotating across E=48 experts (> L2 cache)
 *   2. Native NVIDIA NVFP4 (E2M1 + UE4M3 g16 + per-expert gmult) Routed-MoE Decode (M=1..16):
 *        - Odd unaligned shape (D=137, I=317, E=19, top_k=5) + real DS4.1 (D=5120, I=2304)
 *        - Law-7 strict 0-ULP parity + cold-DRAM GB/s
 *   3. Blackwell OMMA.SF Grouped TC Prefill (`k_ds41_mxfp4_pf_tc` & `k_ds41_nvfp4_pf_tc`):
 *        - Odd shape (M=45, D=137, I=317) + real DS4.1 shape (M=128, D=5120, I=2304)
 *        - Accuracy vs CPU FP64 reference + effective TFLOPS
 *   4. Upgraded SparkStrataGpuPool NVMe Hardware Physics:
 *        - <= 1 GiB chunked IORING_REGISTER_BUFFERS on 1.25 GiB slab (iopoll_disabled == true)
 *        - 7 ms rotating-LBA (64 offsets, 4 KiB O_DIRECT) BeNvmeKeepalive
 *        - 128 KiB MDTS striping (k=1) vs unstriped palindromic ABBA latency (us)
 *        - k=8 random whole-expert READ_FIXED throughput (GB/s) + mod-8 tail pad
 *        - mincore = 0.00 MB page-cache delta, ram_tier = 0 B, read_amp = 1.0000
 *        - 0-ULP Strata NVMe == All-VRAM parity for both MXFP4 and NVFP4
 *   5. Advisory 0-ULP SparkCertifiedLmHead at real DS4.1 shape (V=129280, D=5120):
 *        - 0-ULP exact argmax for M=1, 5, 16 vs exact FP32-accumulated BF16 GEMV
 *        - Palindromic ABBA latency & speedup
 *   6. Live PDL (`be_launch_pdl` ON vs OFF) 0-ULP parity & ABBA latency on DS4.1 MoE chain
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "spark_fast_verify.cuh"
#include "spark_strata_pager.cuh"
#include "spark_ds41.cuh"

using namespace bloodengine::spark::ds41;
using namespace bloodengine::spark::fast;
using namespace bloodengine::spark::strata_gpu;
using namespace bloodengine::spark::engram_fp8;
using namespace bloodengine::cuda_math;

/* ============================================================================
 * Helpers: Deterministic PRNG, FP64 Reference Math, Timing, & Assertions
 * ============================================================================ */

#define CUDA_CHECK(call) do {                                                     \
    cudaError_t _e = (call);                                                      \
    if (_e != cudaSuccess) {                                                      \
        fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,              \
                cudaGetErrorString(_e));                                          \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float next_f32(float lo, float hi) {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static inline uint16_t host_f32_to_bf16_bits(float v) {
    return bloodengine::cuda_math::f32_to_bf16_bits_rn(v);
}

static inline float host_bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline double host_e2m1_f64(uint32_t nib) {
    static constexpr double kLut[16] = {
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    return kLut[nib & 15u];
}

static inline double host_ue8m0_f64(uint8_t e) {
    if (e == 255u) return 0.0;
    if (e == 0u) return std::ldexp(1.0, -127);
    return std::ldexp(1.0, static_cast<int>(e) - 127);
}

static inline double host_ue4m3_f64(uint8_t b) {
    const uint32_t u = b & 0x7Fu;
    const uint32_t exp = (u >> 3u) & 0xFu;
    const uint32_t man = u & 0x7u;
    if (exp == 0xFu && man == 0x7u) return 0.0;
    if (exp == 0u) return std::ldexp(static_cast<double>(man) / 8.0, -6);
    return std::ldexp(1.0 + static_cast<double>(man) / 8.0, static_cast<int>(exp) - 7);
}

static inline double host_swiglu_clamp_f64(double g, double u, double limit) {
    if (limit > 0.0) {
        if (g >  limit) g =  limit;
        if (u >  limit) u =  limit;
        if (u < -limit) u = -limit;
    }
    return (g / (1.0 + std::exp(-g))) * u;
}

static int test_device_sm_count() {
    static int sms = []() {
        int v = 48;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0);
        return v > 0 ? v : 48;
    }();
    return sms;
}

static double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* Exact FP32-accumulated BF16 GEMV + Argmax baseline for Certified LM Head ABBA benchmark */
__global__ __launch_bounds__(128, 4) void k_test_exact_bf16_lmhead_gemv(
    const float*         __restrict__ x,      /* [M, K] */
    const __nv_bfloat16* __restrict__ w,      /* [V, K] */
    float*               __restrict__ logits, /* [M, V] */
    uint32_t M, uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (m < M && row < V) {
        const float* xr = x + static_cast<size_t>(m) * K;
        const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * K);
        const uint32_t n8 = K >> 3u;
        float acc = 0.0f;
        for (uint32_t b = lane; b < n8; b += 32u) {
            const uint4 w4 = ds41_ld_stream_u4(wr + b);
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + b * 8u + 0u));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + b * 8u + 4u));
            acc = fmaf(__uint_as_float(w4.x << 16u),        x0.x, acc);
            acc = fmaf(__uint_as_float(w4.x & 0xffff0000u), x0.y, acc);
            acc = fmaf(__uint_as_float(w4.y << 16u),        x0.z, acc);
            acc = fmaf(__uint_as_float(w4.y & 0xffff0000u), x0.w, acc);
            acc = fmaf(__uint_as_float(w4.z << 16u),        x1.x, acc);
            acc = fmaf(__uint_as_float(w4.z & 0xffff0000u), x1.y, acc);
            acc = fmaf(__uint_as_float(w4.w << 16u),        x1.z, acc);
            acc = fmaf(__uint_as_float(w4.w & 0xffff0000u), x1.w, acc);
        }
        acc = ds41_warp_sum_f32(acc);
        if (lane == 0u) logits[static_cast<size_t>(m) * V + row] = acc;
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_test_argmax_rows(
    const float* __restrict__ logits, uint32_t M, uint32_t V, int32_t* __restrict__ out)
{
    BE_PDL_ENTRY();
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (m < M) {
        const float* row = logits + static_cast<size_t>(m) * V;
        float best_v = -1e38f;
        int32_t best_i = 0;
        for (uint32_t j = tid; j < V; j += 256u) {
            const float v = row[j];
            if (v > best_v || (v == best_v && static_cast<int32_t>(j) < best_i)) {
                best_v = v;
                best_i = static_cast<int32_t>(j);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_v[warp] = best_v; s_i[warp] = best_i; }
        __syncthreads();
        if (warp == 0u) {
            float   bv = (lane < 8u) ? s_v[lane] : -1e38f;
            int32_t bi = (lane < 8u) ? s_i[lane] : 0x7fffffff;
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) out[m] = bi;
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * Host Data Builders & CPU FP64 Exact Reference for MXFP4 & NVFP4 MoE
 * ============================================================================ */

struct HostFp4MoeData {
    int E = 0, D = 0, I = 0;
    bool is_nvfp4 = false;
    int gu_wb = 0, gu_sb = 0, dn_wb = 0, dn_sb = 0;
    std::vector<uint8_t> g_pk, g_sc, u_pk, u_sc, d_pk, d_sc;
    std::vector<float>   g_gm, u_gm, d_gm;

    void generate(int e_, int d_, int i_, bool nvfp4_, uint64_t seed) {
        E = e_; D = d_; I = i_; is_nvfp4 = nvfp4_;
        gu_wb = (D + 1) >> 1;
        dn_wb = (I + 1) >> 1;
        gu_sb = is_nvfp4 ? ((D + 15) >> 4) : ((D + 31) >> 5);
        dn_sb = is_nvfp4 ? ((I + 15) >> 4) : ((I + 31) >> 5);

        g_pk.resize(static_cast<size_t>(E) * I * gu_wb);
        u_pk.resize(static_cast<size_t>(E) * I * gu_wb);
        d_pk.resize(static_cast<size_t>(E) * D * dn_wb);
        g_sc.resize(static_cast<size_t>(E) * I * gu_sb);
        u_sc.resize(static_cast<size_t>(E) * I * gu_sb);
        d_sc.resize(static_cast<size_t>(E) * D * dn_sb);
        g_gm.assign(E, 1.0f);
        u_gm.assign(E, 1.0f);
        d_gm.assign(E, 1.0f);

        SplitMix64 rng(seed);
        auto fill_pk = [&](std::vector<uint8_t>& v) {
            for (size_t idx = 0; idx < v.size(); ++idx) {
                v[idx] = static_cast<uint8_t>(rng.next() & 0xFFu);
            }
        };
        auto fill_sc = [&](std::vector<uint8_t>& v) {
            for (size_t idx = 0; idx < v.size(); ++idx) {
                if (!is_nvfp4) {
                    /* UE8M0 exponents in [118..126] -> 2^-9 .. 2^-1 (keeps sums well within BF16) */
                    v[idx] = static_cast<uint8_t>(118u + (rng.next() % 9u));
                } else {
                    /* UE4M3 positive normal codes in [0x18..0x38] -> ~0.0625 .. 1.0 */
                    v[idx] = static_cast<uint8_t>(0x18u + (rng.next() % 33u));
                }
            }
        };
        fill_pk(g_pk); fill_pk(u_pk); fill_pk(d_pk);
        fill_sc(g_sc); fill_sc(u_sc); fill_sc(d_sc);
        if (is_nvfp4) {
            for (int e = 0; e < E; ++e) {
                g_gm[e] = 0.05f + 0.02f * static_cast<float>((e * 7) % 11);
                u_gm[e] = 0.04f + 0.02f * static_cast<float>((e * 5 + 3) % 11);
                d_gm[e] = 0.06f + 0.02f * static_cast<float>((e * 3 + 1) % 11);
            }
        }
    }

    /* CPU FP64 exact reference matching BF16 intermediate & BF16 down-slot rounding */
    void ref_fp64(
        const std::vector<uint16_t>& x_bf16,
        const std::vector<int32_t>&  top_ids,
        const std::vector<float>&    top_wts,
        int M, int topk, double swiglu_limit,
        std::vector<double>& y_out_f64) const
    {
        y_out_f64.assign(static_cast<size_t>(M) * D, 0.0);
        auto dot_row = [&](const uint8_t* pk, const uint8_t* sc, double gmult,
                           const uint16_t* xr, int K) -> double {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const uint8_t byte = pk[k >> 1];
                const uint32_t nib = (k & 1) ? (byte >> 4u) : (byte & 0xFu);
                const double wv = host_e2m1_f64(nib);
                const double sv = is_nvfp4 ? host_ue4m3_f64(sc[k >> 4]) : host_ue8m0_f64(sc[k >> 5]);
                const double xv = static_cast<double>(host_bf16_bits_to_f32(xr[k]));
                acc += (wv * sv) * xv;
            }
            return acc * gmult;
        };

        std::vector<uint16_t> mid_bf16(I);
        for (int m = 0; m < M; ++m) {
            const uint16_t* xm = x_bf16.data() + static_cast<size_t>(m) * D;
            for (int k = 0; k < topk; ++k) {
                const int sl = m * topk + k;
                const int e  = top_ids[sl];
                const double wt = static_cast<double>(top_wts[sl]);
                for (int r = 0; r < I; ++r) {
                    const size_t er = static_cast<size_t>(e) * I + r;
                    const double vg = dot_row(g_pk.data() + er * gu_wb, g_sc.data() + er * gu_sb,
                                              static_cast<double>(g_gm[e]), xm, D);
                    const double vu = dot_row(u_pk.data() + er * gu_wb, u_sc.data() + er * gu_sb,
                                              static_cast<double>(u_gm[e]), xm, D);
                    const double act = host_swiglu_clamp_f64(vg, vu, swiglu_limit);
                    mid_bf16[r] = host_f32_to_bf16_bits(static_cast<float>(act));
                }
                for (int r = 0; r < D; ++r) {
                    const size_t er = static_cast<size_t>(e) * D + r;
                    const double vd = dot_row(d_pk.data() + er * dn_wb, d_sc.data() + er * dn_sb,
                                              static_cast<double>(d_gm[e]), mid_bf16.data(), I);
                    const double vd_bf = static_cast<double>(host_bf16_bits_to_f32(host_f32_to_bf16_bits(static_cast<float>(vd))));
                    y_out_f64[static_cast<size_t>(m) * D + r] += wt * vd_bf;
                }
            }
        }
    }
};

/* ============================================================================
 * Test 1 & 2: Native MXFP4 & NVFP4 Fast Routed-MoE Decode (M=1..16) + Cold BW
 * ============================================================================ */

static bool run_fp4_decode_suite(bool is_nvfp4, double& out_cold_gbps, double& out_m1_us) {
    const char* tag = is_nvfp4 ? "NVFP4" : "MXFP4";
    printf("\n=== [TEST %s] Fast Routed-MoE Decode (Odd Shape + DS4.1 Shape + Law-7 0-ULP + Cold DRAM BW) ===\n", tag);

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    const int sms = test_device_sm_count();
    const int fp4_grid = sms * 8;

    auto verify_shape = [&](const char* label, int E, int D, int I, int topk, bool check_all_m_ref) -> bool {
        HostFp4MoeData host;
        host.generate(E, D, I, is_nvfp4, is_nvfp4 ? 0x20A2001ULL : 0x20A1001ULL);

        const int maxM = 16;
        const int maxR = maxM * topk;
        SplitMix64 rng(is_nvfp4 ? 0xBEEF22ULL : 0xBEEF11ULL);
        std::vector<uint16_t> h_x_m1(D);
        for (int c = 0; c < D; ++c) h_x_m1[c] = host_f32_to_bf16_bits(rng.next_f32(-0.8f, 0.8f));
        std::vector<int32_t> h_ids_m1(topk);
        std::vector<float>   h_wts_m1(topk);
        for (int k = 0; k < topk; ++k) {
            h_ids_m1[k] = (k * 3 + 1) % E;
            h_wts_m1[k] = 1.5f / static_cast<float>(topk);
        }

        uint8_t *d_gpk = nullptr, *d_gsc = nullptr, *d_upk = nullptr, *d_usc = nullptr, *d_dpk = nullptr, *d_dsc = nullptr;
        float *d_ggm = nullptr, *d_ugm = nullptr, *d_dgm = nullptr;
        __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_dn = nullptr, *d_y = nullptr;
        int32_t *d_ids = nullptr, *d_gexp = nullptr, *d_gcnt = nullptr, *d_gslots = nullptr, *d_ngrp = nullptr, *d_tctr = nullptr;
        float *d_wts = nullptr;

        CUDA_CHECK(cudaMalloc(&d_gpk, host.g_pk.size())); CUDA_CHECK(cudaMemcpy(d_gpk, host.g_pk.data(), host.g_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_gsc, host.g_sc.size())); CUDA_CHECK(cudaMemcpy(d_gsc, host.g_sc.data(), host.g_sc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_upk, host.u_pk.size())); CUDA_CHECK(cudaMemcpy(d_upk, host.u_pk.data(), host.u_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_usc, host.u_sc.size())); CUDA_CHECK(cudaMemcpy(d_usc, host.u_sc.data(), host.u_sc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_dpk, host.d_pk.size())); CUDA_CHECK(cudaMemcpy(d_dpk, host.d_pk.data(), host.d_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_dsc, host.d_sc.size())); CUDA_CHECK(cudaMemcpy(d_dsc, host.d_sc.data(), host.d_sc.size(), cudaMemcpyHostToDevice));
        if (is_nvfp4) {
            CUDA_CHECK(cudaMalloc(&d_ggm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_ggm, host.g_gm.data(), E * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_ugm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_ugm, host.u_gm.data(), E * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_dgm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_dgm, host.d_gm.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(maxM) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mid,    static_cast<size_t>(maxR) * I * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dn,     static_cast<size_t>(maxR) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y,      static_cast<size_t>(maxM) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ids,    maxR * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts,    maxR * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gexp,   maxR * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_gcnt,   maxR * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_gslots, maxR * 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ngrp,   sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tctr,   4 * sizeof(int32_t)));

        std::vector<uint16_t> y_m1_bits(D);
        const int test_ms[5] = {1, 2, 5, 8, 16};
        bool ok = true;

        for (int mi = 0; mi < 5; ++mi) {
            const int M = test_ms[mi];
            std::vector<uint16_t> h_x(static_cast<size_t>(M) * D);
            std::vector<int32_t>  h_ids(static_cast<size_t>(M) * topk);
            std::vector<float>    h_wts(static_cast<size_t>(M) * topk);
            /* Row 0 always equals M=1 input/routes for Law-7 0-ULP check; other rows get distinct routes */
            memcpy(h_x.data(), h_x_m1.data(), static_cast<size_t>(D) * sizeof(uint16_t));
            memcpy(h_ids.data(), h_ids_m1.data(), static_cast<size_t>(topk) * sizeof(int32_t));
            memcpy(h_wts.data(), h_wts_m1.data(), static_cast<size_t>(topk) * sizeof(float));
            for (int m = 1; m < M; ++m) {
                for (int c = 0; c < D; ++c) h_x[static_cast<size_t>(m) * D + c] = h_x_m1[(c + m * 7) % D];
                for (int k = 0; k < topk; ++k) {
                    /* Force both shared experts (cnt>1) and unique experts (cnt==1) across M=2..16! */
                    h_ids[m * topk + k] = (m % 2 == 0) ? h_ids_m1[k] : ((h_ids_m1[k] + m) % E);
                    h_wts[m * topk + k] = h_wts_m1[k];
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_x,   h_x.data(),   h_x.size() * sizeof(uint16_t),   cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t),  cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float),    cudaMemcpyHostToDevice, st));

            const int routes = M * topk;
            CUDA_CHECK(ds41_launch_pdl(st, dim3(1u), dim3(256u), 0u, true, k_ds41_moe_group_m16,
                d_ids, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr, routes, 0, E));
            if (!is_nvfp4) {
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                    k_ds41_mxfp4_pair_swiglu_grouped,
                    d_x, d_gexp, d_gcnt, d_gslots, d_ngrp, (M == 1) ? static_cast<int32_t*>(nullptr) : (d_tctr + 0),
                    d_gpk, d_gsc, d_upk, d_usc, d_mid, I, D, topk, kSwiGluClamp));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                    k_ds41_mxfp4_down_grouped,
                    d_mid, d_gexp, d_gcnt, d_gslots, d_ngrp, (M == 1) ? static_cast<int32_t*>(nullptr) : (d_tctr + 1),
                    d_dpk, d_dsc, d_dn, D, I));
            } else {
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                    k_ds41_nvfp4_pair_swiglu_grouped,
                    d_x, d_gexp, d_gcnt, d_gslots, d_ngrp, (M == 1) ? static_cast<int32_t*>(nullptr) : (d_tctr + 0),
                    d_gpk, d_gsc, d_ggm, d_upk, d_usc, d_ugm, d_mid, I, D, topk, kSwiGluClamp));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                    k_ds41_nvfp4_down_grouped,
                    d_mid, d_gexp, d_gcnt, d_gslots, d_ngrp, (M == 1) ? static_cast<int32_t*>(nullptr) : (d_tctr + 1),
                    d_dpk, d_dsc, d_dgm, d_dn, D, I));
            }
            const dim3 cgrid(((D + 7) / 8 + 255) / 256, static_cast<unsigned>(M));
            if ((D & 7) == 0) {
                CUDA_CHECK(ds41_launch_pdl(st, cgrid, dim3(256u), 0u, true, k_ds41_moe_combine_bf16,
                    d_dn, static_cast<const int32_t*>(nullptr), d_ids, d_wts, d_y, M, D, topk, 0, E, false));
            } else {
                /* For odd D=137, combine down slots on host identically to verify pair+down exactness */
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<uint16_t> h_dn(static_cast<size_t>(routes) * D);
                CUDA_CHECK(cudaMemcpy(h_dn.data(), d_dn, h_dn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                std::vector<uint16_t> h_y(static_cast<size_t>(M) * D);
                for (int m = 0; m < M; ++m) {
                    for (int c = 0; c < D; ++c) {
                        float acc = 0.0f;
                        for (int k = 0; k < topk; ++k) {
                            acc = std::fma(h_wts[m * topk + k],
                                           host_bf16_bits_to_f32(h_dn[static_cast<size_t>(m * topk + k) * D + c]), acc);
                        }
                        h_y[static_cast<size_t>(m) * D + c] = host_f32_to_bf16_bits(acc);
                    }
                }
                CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<uint16_t> h_y(static_cast<size_t>(M) * D);
            CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            if (M == 1) {
                y_m1_bits.assign(h_y.begin(), h_y.begin() + D);
            } else {
                int bit_diffs = 0;
                for (int c = 0; c < D; ++c) {
                    if (h_y[c] != y_m1_bits[c]) ++bit_diffs;
                }
                if (bit_diffs != 0) {
                    fprintf(stderr, "  FAIL [%s %s M=%d]: Law-7 0-ULP mismatch (%d/%d bit diffs vs M=1)\n",
                            tag, label, M, bit_diffs, D);
                    ok = false;
                }
            }

            if (M == 1 || check_all_m_ref) {
                std::vector<double> ref;
                host.ref_fp64(h_x, h_ids, h_wts, M, topk, kSwiGluClamp, ref);
                double max_abs = 0.0, max_rel = 0.0;
                size_t worst_i = 0u;
                for (size_t idx = 0; idx < ref.size(); ++idx) {
                    const double gv = static_cast<double>(host_bf16_bits_to_f32(h_y[idx]));
                    const double err = std::fabs(gv - ref[idx]);
                    if (err > max_abs) { max_abs = err; worst_i = idx; }
                    const double denom = std::max(1.0, std::fabs(ref[idx]));
                    if (err / denom > max_rel) max_rel = err / denom;
                }
                if (max_rel > 0.02) {
                    fprintf(stderr, "  FAIL [%s %s M=%d]: FP64 ref max_rel=%.5f (max_abs=%.5f at idx=%zu: gpu=%.6f ref=%.6f)\n",
                            tag, label, M, max_rel, max_abs, worst_i,
                            static_cast<double>(host_bf16_bits_to_f32(h_y[worst_i])), ref[worst_i]);
                    ok = false;
                } else if (M == 1 || M == 16) {
                    printf("  PASS [%s %s M=%2d]: vs FP64 ref max_abs=%.6f max_rel=%.6f, Law-7 vs M=1: 0 bit diffs\n",
                           tag, label, M, max_abs, max_rel);
                }
            }
        }

        cudaFree(d_gpk); cudaFree(d_gsc); cudaFree(d_upk); cudaFree(d_usc); cudaFree(d_dpk); cudaFree(d_dsc);
        if (d_ggm) cudaFree(d_ggm); if (d_ugm) cudaFree(d_ugm); if (d_dgm) cudaFree(d_dgm);
        cudaFree(d_x); cudaFree(d_mid); cudaFree(d_dn); cudaFree(d_y);
        cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_gexp); cudaFree(d_gcnt);
        cudaFree(d_gslots); cudaFree(d_ngrp); cudaFree(d_tctr);
        return ok;
    };

    bool ok = verify_shape("odd_D137_I317", 19, 137, 317, 5, true);
    ok = ok && verify_shape("ds41_D5120_I2304", 12, 5120, 2304, 6, false);

    /* Cold-DRAM Bandwidth Benchmark on Real DS4.1 Shape (D=5120, I=2304, top_k=6, E=48 ~930 MB >> L2!) */
    {
        const int E = 48, D = 5120, I = 2304, topk = 6;
        const size_t gu_wb = static_cast<size_t>(D >> 1);
        const size_t dn_wb = static_cast<size_t>(I >> 1);
        const size_t gu_sb = static_cast<size_t>(is_nvfp4 ? (D >> 4) : (D >> 5));
        const size_t dn_sb = static_cast<size_t>(is_nvfp4 ? (I >> 4) : (I >> 5));
        const size_t g_pk_b = static_cast<size_t>(E) * I * gu_wb;
        const size_t g_sc_b = static_cast<size_t>(E) * I * gu_sb;
        const size_t d_pk_b = static_cast<size_t>(E) * D * dn_wb;
        const size_t d_sc_b = static_cast<size_t>(E) * D * dn_sb;

        uint8_t *d_gpk = nullptr, *d_gsc = nullptr, *d_upk = nullptr, *d_usc = nullptr, *d_dpk = nullptr, *d_dsc = nullptr;
        float *d_ggm = nullptr, *d_ugm = nullptr, *d_dgm = nullptr;
        __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_dn = nullptr, *d_y = nullptr;
        int32_t *d_ids = nullptr, *d_gexp = nullptr, *d_gcnt = nullptr, *d_gslots = nullptr, *d_ngrp = nullptr, *d_tctr = nullptr;
        float *d_wts = nullptr;

        CUDA_CHECK(cudaMalloc(&d_gpk, g_pk_b)); CUDA_CHECK(cudaMemset(d_gpk, 0x35, g_pk_b));
        CUDA_CHECK(cudaMalloc(&d_gsc, g_sc_b)); CUDA_CHECK(cudaMemset(d_gsc, is_nvfp4 ? 0x30 : 124, g_sc_b));
        CUDA_CHECK(cudaMalloc(&d_upk, g_pk_b)); CUDA_CHECK(cudaMemset(d_upk, 0x53, g_pk_b));
        CUDA_CHECK(cudaMalloc(&d_usc, g_sc_b)); CUDA_CHECK(cudaMemset(d_usc, is_nvfp4 ? 0x30 : 124, g_sc_b));
        CUDA_CHECK(cudaMalloc(&d_dpk, d_pk_b)); CUDA_CHECK(cudaMemset(d_dpk, 0x24, d_pk_b));
        CUDA_CHECK(cudaMalloc(&d_dsc, d_sc_b)); CUDA_CHECK(cudaMemset(d_dsc, is_nvfp4 ? 0x30 : 124, d_sc_b));
        if (is_nvfp4) {
            std::vector<float> ones(E, 0.25f);
            CUDA_CHECK(cudaMalloc(&d_ggm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_ggm, ones.data(), E * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_ugm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_ugm, ones.data(), E * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_dgm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_dgm, ones.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(D) * sizeof(__nv_bfloat16))); CUDA_CHECK(cudaMemset(d_x, 0x3F, D * 2));
        CUDA_CHECK(cudaMalloc(&d_mid,    static_cast<size_t>(topk) * I * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dn,     static_cast<size_t>(topk) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y,      static_cast<size_t>(D) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ids,    static_cast<size_t>(E) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts,    static_cast<size_t>(topk) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gexp,   static_cast<size_t>(topk) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_gcnt,   static_cast<size_t>(topk) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_gslots, static_cast<size_t>(topk) * 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ngrp,   sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tctr,   4 * sizeof(int32_t)));

        /* 8 disjoint 6-expert batches (8 * 6 = 48 cold experts = 930+ MB >> L2!) */
        std::vector<int32_t> h_ids(E);
        std::iota(h_ids.begin(), h_ids.end(), 0);
        std::vector<float> h_wts(topk, 0.25f);
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), topk * sizeof(float), cudaMemcpyHostToDevice));

        const double bytes_per_step = static_cast<double>(topk) *
            (2.0 * static_cast<double>(I) * (gu_wb + gu_sb) + static_cast<double>(D) * (dn_wb + dn_sb));
        const int n_steps = E / topk; /* 8 cold steps per probe */
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        auto run_cold_sweep = [&]() -> double {
            CUDA_CHECK(cudaEventRecord(ev0, st));
            for (int s = 0; s < n_steps; ++s) {
                const int32_t* ids_s = d_ids + s * topk;
                CUDA_CHECK(ds41_launch_pdl(st, dim3(1u), dim3(256u), 0u, true, k_ds41_moe_group_m16,
                    ids_s, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr, topk, 0, E));
                if (!is_nvfp4) {
                    CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                        k_ds41_mxfp4_pair_swiglu_grouped,
                        d_x, d_gexp, d_gcnt, d_gslots, d_ngrp, static_cast<int32_t*>(nullptr),
                        d_gpk, d_gsc, d_upk, d_usc, d_mid, I, D, topk, kSwiGluClamp));
                    CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                        k_ds41_mxfp4_down_grouped,
                        d_mid, d_gexp, d_gcnt, d_gslots, d_ngrp, static_cast<int32_t*>(nullptr),
                        d_dpk, d_dsc, d_dn, D, I));
                } else {
                    CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                        k_ds41_nvfp4_pair_swiglu_grouped,
                        d_x, d_gexp, d_gcnt, d_gslots, d_ngrp, static_cast<int32_t*>(nullptr),
                        d_gpk, d_gsc, d_ggm, d_upk, d_usc, d_ugm, d_mid, I, D, topk, kSwiGluClamp));
                    CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                        k_ds41_nvfp4_down_grouped,
                        d_mid, d_gexp, d_gcnt, d_gslots, d_ngrp, static_cast<int32_t*>(nullptr),
                        d_dpk, d_dsc, d_dgm, d_dn, D, I));
                }
                const dim3 cgrid(((D >> 3) + 255) / 256, 1u);
                CUDA_CHECK(ds41_launch_pdl(st, cgrid, dim3(256u), 0u, true, k_ds41_moe_combine_bf16,
                    d_dn, static_cast<const int32_t*>(nullptr), ids_s, d_wts, d_y, 1, D, topk, 0, E, false));
            }
            CUDA_CHECK(cudaEventRecord(ev1, st));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return static_cast<double>(ms) / static_cast<double>(n_steps);
        };

        /* Warmup discarded + 7 probes median */
        (void)run_cold_sweep();
        (void)run_cold_sweep();
        std::vector<double> probes_ms;
        for (int p = 0; p < 7; ++p) probes_ms.push_back(run_cold_sweep());
        const double med_ms = median_val(probes_ms);
        out_m1_us     = med_ms * 1000.0;
        out_cold_gbps = (bytes_per_step / (med_ms * 1e-3)) / 1e9;
        printf("  BENCH [%s DS4.1 M=1 Cold DRAM (E=48, %.1f MB/step)]: median=%.1f us  BW=%.2f GB/s\n",
               tag, bytes_per_step / 1e6, out_m1_us, out_cold_gbps);

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_gpk); cudaFree(d_gsc); cudaFree(d_upk); cudaFree(d_usc); cudaFree(d_dpk); cudaFree(d_dsc);
        if (d_ggm) cudaFree(d_ggm); if (d_ugm) cudaFree(d_ugm); if (d_dgm) cudaFree(d_dgm);
        cudaFree(d_x); cudaFree(d_mid); cudaFree(d_dn); cudaFree(d_y);
        cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_gexp); cudaFree(d_gcnt);
        cudaFree(d_gslots); cudaFree(d_ngrp); cudaFree(d_tctr);
    }

    CUDA_CHECK(cudaStreamDestroy(st));
    return ok;
}

/* ============================================================================
 * Test 3: Blackwell OMMA.SF Grouped TC Prefill (`k_ds41_{mxfp4,nvfp4}_pf_tc`)
 * ============================================================================ */

static bool run_fp4_prefill_tc_suite(bool is_nvfp4, double& out_tflops) {
    const char* tag = is_nvfp4 ? "NVFP4" : "MXFP4";
    printf("\n=== [TEST %s OMMA.SF] Grouped TC Prefill (Odd D=137/I=317 + Real DS4.1 M=128) ===\n", tag);

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    const int sms = test_device_sm_count();

    auto run_case = [&](const char* label, int M, int E, int D, int I, int topk, bool check_ref, double* tflops_out) -> bool {
        HostFp4MoeData host;
        host.generate(E, D, I, is_nvfp4, is_nvfp4 ? 0x30A2001ULL : 0x30A1001ULL);

        const int routes = M * topk;
        const int D_pad  = (D + 127) & ~127;
        const int I_pad  = (I + 127) & ~127;
        SplitMix64 rng(is_nvfp4 ? 0xCAFE22ULL : 0xCAFE11ULL);
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * D);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = host_f32_to_bf16_bits(rng.next_f32(-0.75f, 0.75f));
        std::vector<int32_t> h_ids(routes);
        std::vector<float>   h_wts(routes, 1.5f / static_cast<float>(topk));
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                /* Skew expert popularity so buckets 0 (<=32), 1 (<=64), and 2 (>64) are all exercised! */
                h_ids[m * topk + k] = (k == 0) ? 0 : ((k == 1) ? (1 + (m % 2)) : ((m * 3 + k) % E));
            }
        }

        uint8_t *d_gpk = nullptr, *d_gsc = nullptr, *d_upk = nullptr, *d_usc = nullptr, *d_dpk = nullptr, *d_dsc = nullptr;
        float *d_ggm = nullptr, *d_ugm = nullptr, *d_dgm = nullptr;
        __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_dn = nullptr, *d_y = nullptr;
        int32_t *d_ids = nullptr, *d_eoffs = nullptr, *d_sslots = nullptr, *d_inv = nullptr, *d_tmeta = nullptr, *d_ntiles = nullptr, *d_tctr = nullptr;
        uint8_t *d_xfp4 = nullptr, *d_xsc = nullptr, *d_mfp4 = nullptr, *d_msc = nullptr;
        float *d_wts = nullptr, *d_xgsc = nullptr, *d_mgsc = nullptr;

        const size_t max_nb    = static_cast<size_t>((std::max(D, I) + 63) / 64);
        const size_t max_tiles = (static_cast<size_t>(E) + static_cast<size_t>(routes + 31) / 32u + 4u) * max_nb;

        CUDA_CHECK(cudaMalloc(&d_gpk, host.g_pk.size())); CUDA_CHECK(cudaMemcpy(d_gpk, host.g_pk.data(), host.g_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_gsc, host.g_sc.size())); CUDA_CHECK(cudaMemcpy(d_gsc, host.g_sc.data(), host.g_sc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_upk, host.u_pk.size())); CUDA_CHECK(cudaMemcpy(d_upk, host.u_pk.data(), host.u_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_usc, host.u_sc.size())); CUDA_CHECK(cudaMemcpy(d_usc, host.u_sc.data(), host.u_sc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_dpk, host.d_pk.size())); CUDA_CHECK(cudaMemcpy(d_dpk, host.d_pk.data(), host.d_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_dsc, host.d_sc.size())); CUDA_CHECK(cudaMemcpy(d_dsc, host.d_sc.data(), host.d_sc.size(), cudaMemcpyHostToDevice));
        if (is_nvfp4) {
            CUDA_CHECK(cudaMalloc(&d_ggm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_ggm, host.g_gm.data(), E * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_ugm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_ugm, host.u_gm.data(), E * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_dgm, E * sizeof(float))); CUDA_CHECK(cudaMemcpy(d_dgm, host.d_gm.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_x,     h_x.size() * sizeof(__nv_bfloat16))); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_mid,   static_cast<size_t>(routes) * I * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dn,    static_cast<size_t>(routes) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y,     static_cast<size_t>(M) * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ids,   routes * sizeof(int32_t))); CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), routes * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_wts,   routes * sizeof(float)));   CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), routes * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_eoffs, (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sslots, routes * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_inv,   routes * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tmeta, max_tiles * 4 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ntiles, 8 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tctr,  4 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_xfp4,  static_cast<size_t>(M) * (D_pad >> 1)));
        CUDA_CHECK(cudaMalloc(&d_xsc,   static_cast<size_t>(M) * (D_pad >> 4)));
        CUDA_CHECK(cudaMalloc(&d_xgsc,  static_cast<size_t>(M) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mfp4,  static_cast<size_t>(routes) * (I_pad >> 1)));
        CUDA_CHECK(cudaMalloc(&d_msc,   static_cast<size_t>(routes) * (I_pad >> 4)));
        CUDA_CHECK(cudaMalloc(&d_mgsc,  static_cast<size_t>(routes) * sizeof(float)));

        auto run_once = [&]() {
            const int gu_nb0 = (I + 63) / 64, gu_nb1 = gu_nb0, gu_nb2 = gu_nb0;
            const int dn_nb0 = (D + 63) / 64, dn_nb1 = is_nvfp4 ? dn_nb0 : ((D + 127) / 128), dn_nb2 = dn_nb0;
            const int pf_b0 = sms * 3, pf_b1 = sms * 2, pf_b2 = sms * 2;
            CUDA_CHECK(ds41_launch_pdl(st, dim3(1u), dim3(256u), 0u, true, k_ds41_pf_sort_and_tile_b3,
                d_ids, d_eoffs, d_sslots, d_inv, d_tmeta, d_ntiles, d_tctr, routes, 0, E, gu_nb0, gu_nb1, gu_nb2));
            if (!is_nvfp4) {
                const size_t xb = static_cast<size_t>(M) * static_cast<size_t>(D_pad >> 5);
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>((xb + 7ULL) / 8ULL)), dim3(256u), 0u, true,
                    k_ds41_pf_prep_bf16_to_mxfp4, d_x, d_xfp4, d_xsc, M, D, D_pad));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u, true,
                    k_ds41_mxfp4_pf_tc<true, 32, 64>,
                    d_xfp4, d_xsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_gpk, d_gsc, d_upk, d_usc, d_mid, I, D, D_pad, topk, kSwiGluClamp, false, 0));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u, true,
                    k_ds41_mxfp4_pf_tc<true, 64, 64>,
                    d_xfp4, d_xsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_gpk, d_gsc, d_upk, d_usc, d_mid, I, D, D_pad, topk, kSwiGluClamp, false, 1));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u, true,
                    k_ds41_mxfp4_pf_tc<true, 128, 64>,
                    d_xfp4, d_xsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_gpk, d_gsc, d_upk, d_usc, d_mid, I, D, D_pad, topk, kSwiGluClamp, false, 2));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(1u), dim3(256u), 0u, true, k_ds41_pf_build_tiles_b3,
                    d_eoffs, d_tmeta, d_ntiles, d_tctr, E, dn_nb0, dn_nb1, dn_nb2));
                const size_t mb = static_cast<size_t>(routes) * static_cast<size_t>(I_pad >> 5);
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>((mb + 7ULL) / 8ULL)), dim3(256u), 0u, true,
                    k_ds41_pf_prep_bf16_to_mxfp4, d_mid, d_mfp4, d_msc, routes, I, I_pad));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u, true,
                    k_ds41_mxfp4_pf_tc<false, 32, 64>,
                    d_mfp4, d_msc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_dpk, d_dsc, nullptr, nullptr, d_dn, D, I, I_pad, topk, 0.0f, true, 0));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u, true,
                    k_ds41_mxfp4_pf_tc<false, 64, 128>,
                    d_mfp4, d_msc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_dpk, d_dsc, nullptr, nullptr, d_dn, D, I, I_pad, topk, 0.0f, true, 1));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u, true,
                    k_ds41_mxfp4_pf_tc<false, 128, 64>,
                    d_mfp4, d_msc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_dpk, d_dsc, nullptr, nullptr, d_dn, D, I, I_pad, topk, 0.0f, true, 2));
            } else {
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(M)), dim3(256u), 0u, true,
                    k_ds41_pf_prep_bf16_to_nvfp4, d_x, d_xfp4, d_xsc, d_xgsc, M, D, D_pad));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u, true,
                    k_ds41_nvfp4_pf_tc<true, 32, 64>,
                    d_xfp4, d_xsc, d_xgsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_gpk, d_gsc, d_ggm, d_upk, d_usc, d_ugm, d_mid, I, D, D_pad, topk, kSwiGluClamp, false, 0));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u, true,
                    k_ds41_nvfp4_pf_tc<true, 64, 64>,
                    d_xfp4, d_xsc, d_xgsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_gpk, d_gsc, d_ggm, d_upk, d_usc, d_ugm, d_mid, I, D, D_pad, topk, kSwiGluClamp, false, 1));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u, true,
                    k_ds41_nvfp4_pf_tc<true, 128, 64>,
                    d_xfp4, d_xsc, d_xgsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_gpk, d_gsc, d_ggm, d_upk, d_usc, d_ugm, d_mid, I, D, D_pad, topk, kSwiGluClamp, false, 2));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(1u), dim3(256u), 0u, true, k_ds41_pf_build_tiles_b3,
                    d_eoffs, d_tmeta, d_ntiles, d_tctr, E, dn_nb0, dn_nb1, dn_nb2));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(routes)), dim3(256u), 0u, true,
                    k_ds41_pf_prep_bf16_to_nvfp4, d_mid, d_mfp4, d_msc, d_mgsc, routes, I, I_pad));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b0)), dim3(256u), 0u, true,
                    k_ds41_nvfp4_pf_tc<false, 32, 64>,
                    d_mfp4, d_msc, d_mgsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_dpk, d_dsc, d_dgm, nullptr, nullptr, nullptr, d_dn, D, I, I_pad, topk, 0.0f, true, 0));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b1)), dim3(256u), 0u, true,
                    k_ds41_nvfp4_pf_tc<false, 64, 64>,
                    d_mfp4, d_msc, d_mgsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_dpk, d_dsc, d_dgm, nullptr, nullptr, nullptr, d_dn, D, I, I_pad, topk, 0.0f, true, 1));
                CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(pf_b2)), dim3(256u), 0u, true,
                    k_ds41_nvfp4_pf_tc<false, 128, 64>,
                    d_mfp4, d_msc, d_mgsc, d_sslots, d_tmeta, d_ntiles, d_tctr, d_dpk, d_dsc, d_dgm, nullptr, nullptr, nullptr, d_dn, D, I, I_pad, topk, 0.0f, true, 2));
            }
            if ((D & 7) == 0) {
                const dim3 cgrid(((D >> 3) + 255) / 256, static_cast<unsigned>(M));
                CUDA_CHECK(ds41_launch_pdl(st, cgrid, dim3(256u), 0u, true, k_ds41_moe_combine_bf16,
                    d_dn, d_inv, d_ids, d_wts, d_y, M, D, topk, 0, E, false));
            }
        };

        run_once();
        CUDA_CHECK(cudaStreamSynchronize(st));

        bool ok = true;
        if (check_ref) {
            std::vector<uint16_t> h_y(static_cast<size_t>(M) * D);
            if ((D & 7) == 0) {
                CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            } else {
                std::vector<uint16_t> h_dn(static_cast<size_t>(routes) * D);
                std::vector<int32_t>  h_inv(routes);
                CUDA_CHECK(cudaMemcpy(h_dn.data(),  d_dn,  h_dn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_inv.data(), d_inv, h_inv.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int m = 0; m < M; ++m) {
                    for (int c = 0; c < D; ++c) {
                        float acc = 0.0f;
                        for (int k = 0; k < topk; ++k) {
                            const int sp = h_inv[m * topk + k];
                            acc = std::fma(h_wts[m * topk + k],
                                           host_bf16_bits_to_f32(h_dn[static_cast<size_t>(sp) * D + c]), acc);
                        }
                        h_y[static_cast<size_t>(m) * D + c] = host_f32_to_bf16_bits(acc);
                    }
                }
            }
            /* Cosine similarity vs FP64 unquantized activation reference on first min(M, 8) rows
             * (keeps CPU FP64 check < 1 s while verifying all active buckets!) */
            const int ref_M = std::min(M, 8);
            std::vector<double> ref;
            host.ref_fp64(h_x, h_ids, h_wts, ref_M, topk, kSwiGluClamp, ref);
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (size_t idx = 0; idx < ref.size(); ++idx) {
                const double g = static_cast<double>(host_bf16_bits_to_f32(h_y[idx]));
                const double r = ref[idx];
                dot += g * r; ng += g * g; nr += r * r;
            }
            const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
            if (cos_sim < 0.96 || !std::isfinite(cos_sim)) {
                fprintf(stderr, "  FAIL [%s %s]: cos_sim=%.6f (< 0.96)\n", tag, label, cos_sim);
                ok = false;
            } else {
                printf("  PASS [%s %s M=%d]: FP4-activation OMMA.SF vs FP64 ref (rows=0..%d) cos_sim=%.6f\n",
                       tag, label, M, ref_M - 1, cos_sim);
            }
        }

        if (tflops_out != nullptr) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            run_once();
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<double> ms_v;
            for (int p = 0; p < 5; ++p) {
                CUDA_CHECK(cudaEventRecord(ev0, st));
                run_once();
                CUDA_CHECK(cudaEventRecord(ev1, st));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                ms_v.push_back(static_cast<double>(ms));
            }
            const double med_ms = median_val(ms_v);
            const double flops  = 6.0 * static_cast<double>(routes) * static_cast<double>(D) * static_cast<double>(I);
            *tflops_out = (flops / (med_ms * 1e-3)) / 1e12;
            printf("  BENCH [%s OMMA.SF Prefill %s]: median=%.3f ms  %.2f TFLOPS\n",
                   tag, label, med_ms, *tflops_out);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }

        cudaFree(d_gpk); cudaFree(d_gsc); cudaFree(d_upk); cudaFree(d_usc); cudaFree(d_dpk); cudaFree(d_dsc);
        if (d_ggm) cudaFree(d_ggm); if (d_ugm) cudaFree(d_ugm); if (d_dgm) cudaFree(d_dgm);
        cudaFree(d_x); cudaFree(d_mid); cudaFree(d_dn); cudaFree(d_y);
        cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_eoffs); cudaFree(d_sslots); cudaFree(d_inv);
        cudaFree(d_tmeta); cudaFree(d_ntiles); cudaFree(d_tctr);
        cudaFree(d_xfp4); cudaFree(d_xsc); cudaFree(d_xgsc); cudaFree(d_mfp4); cudaFree(d_msc); cudaFree(d_mgsc);
        return ok;
    };

    bool ok = run_case("odd_D137_I317", 45, 7, 137, 317, 3, true, nullptr);
    ok = ok && run_case("ds41_D5120_I2304_M128", 128, 16, 5120, 2304, 6, true, &out_tflops);

    CUDA_CHECK(cudaStreamDestroy(st));
    return ok;
}

/* ============================================================================
 * Test 4: Upgraded SparkStrataGpuPool Live NVMe Physics + 0-ULP Strata == VRAM
 * ============================================================================ */

static bool run_strata_nvme_physics_suite(
    double& out_k1_striped_us, double& out_k1_unstriped_us,
    double& out_k8_gbps, double& out_mincore_mb)
{
    printf("\n=== [TEST 4] Hardware-Physics SparkStrataGpuPool (MDTS 128K + <=1GiB Chunked + 7ms APST + Mod8 + 0-ULP) ===\n");
    bool ok = true;

    /* 4a. Verify <= 1 GiB Chunked IORING_REGISTER_BUFFERS on a real 1,280 MiB (1.25 GiB) slab! */
    {
        const size_t slab_bytes = 1280ULL << 20u; /* 1.25 GiB > Linux 1 GiB per-iovec cap! */
#if defined(__linux__)
        void* big_slab = ::mmap(nullptr, slab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (big_slab != MAP_FAILED) {
            std::vector<iovec> plan_iovs;
            std::vector<SparkStrataUringCtx::RegSeg> plan_segs;
            SparkStrataUringCtx::plan_chunked_iovecs(big_slab, slab_bytes, 4096u, 512ULL << 20u, plan_iovs, plan_segs);
            SparkStrataUringCtx uctx{};
            const bool init_ok = uctx.init(256u, big_slab, slab_bytes, 4096u, nullptr, 0u);
            if (plan_iovs.size() < 3u || !init_ok || !uctx.fixed_bufs || uctx.reg_segs.size() < 3u ||
                uctx.max_chunk_bytes > (1ULL << 30u) || !uctx.iopoll_disabled) {
                fprintf(stderr, "  FAIL [4a]: 1.25 GiB chunked IORING_REGISTER_BUFFERS failed "
                                "(plan=%zu init=%u fixed=%u iovecs=%zu chunk=%llu iopoll_off=%u)\n",
                        plan_iovs.size(), init_ok ? 1u : 0u, uctx.fixed_bufs ? 1u : 0u,
                        uctx.reg_segs.size(), static_cast<unsigned long long>(uctx.max_chunk_bytes),
                        uctx.iopoll_disabled ? 1u : 0u);
                ok = false;
            } else {
                printf("  PASS [4a]: 1.25 GiB slab registered via %zu iovecs (chunk=%llu MiB <= 1024 MiB, IOPOLL=OFF)\n",
                       uctx.reg_segs.size(), static_cast<unsigned long long>(uctx.max_chunk_bytes >> 20u));
            }
            uctx.destroy();
            ::munmap(big_slab, slab_bytes);
        }
#endif
    }

    /* 4b. Write real NVMe shard file (32 experts, ~2 MiB each -> 64 MiB for crisp k=1 MDTS ABBA & k=8 GB/s,
     *     PLUS exact MXFP4 & NVFP4 0-ULP parity experts!). */
    const std::string nvme_path = "/tmp/be_w20a_nvme_strata_test.bin";
    const uint32_t E_phys = 48u;
    const uint32_t D_phys = 2048u;
    const uint32_t I_phys = 688u; /* ~2.14 MiB/expert -> 17x 128 KiB MDTS stripes (mod 8 == 1 -> triggers non-contig mod-8 pad!) */
    HostFp4MoeData mx_host, nv_host;
    mx_host.generate(static_cast<int>(E_phys), static_cast<int>(D_phys), static_cast<int>(I_phys), false, 0x40A1001ULL);
    nv_host.generate(static_cast<int>(E_phys), static_cast<int>(D_phys), static_cast<int>(I_phys), true,  0x40A2001ULL);

    /* Pack MXFP4 experts contiguously at 4K-aligned offsets into nvme_path */
    auto build_layout_and_file = [&](const HostFp4MoeData& hd, const std::string& fpath,
                                     Ds41StrataSlotLayout& out_lay,
                                     std::vector<BeStrataExpertDesc>& out_descs) -> bool {
        out_lay = Ds41StrataSlotLayout{};
        out_descs.clear();
        const int fd = ::open(fpath.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        if (fd < 0) return false;
        uint64_t cur_off = 0ULL;
        const size_t gu_w_b = static_cast<size_t>(hd.I) * hd.gu_wb;
        const size_t gu_s_b = static_cast<size_t>(hd.I) * hd.gu_sb;
        const size_t dn_w_b = static_cast<size_t>(hd.D) * hd.dn_wb;
        const size_t dn_s_b = static_cast<size_t>(hd.D) * hd.dn_sb;
        out_descs.resize(static_cast<size_t>(hd.E));

        std::vector<uint8_t> pad4k(4096u, 0u);
        auto write_aligned_blob = [&](const void* src, size_t nbytes, uint64_t& off_out) -> bool {
            const uint64_t aligned = (cur_off + 4095ULL) & ~4095ULL;
            if (aligned > cur_off) {
                const size_t z = static_cast<size_t>(aligned - cur_off);
                if (::write(fd, pad4k.data(), z) != static_cast<ssize_t>(z)) return false;
                cur_off = aligned;
            }
            off_out = cur_off;
            const uint8_t* p = static_cast<const uint8_t*>(src);
            size_t rem = nbytes;
            while (rem > 0u) {
                const ssize_t w = ::write(fd, p, rem);
                if (w <= 0) return false;
                p += w; rem -= static_cast<size_t>(w); cur_off += static_cast<size_t>(w);
            }
            return true;
        };

        for (int e = 0; e < hd.E; ++e) {
            /* Pack each expert into one 4K-aligned contiguous payload (matching real contiguous shard reads) */
            BeStrataExpertDesc& d = out_descs[static_cast<size_t>(e)];
            d.layer_idx  = 0u;
            d.expert_idx = static_cast<uint32_t>(e);
            d.codec      = BeStrataCodec::NVFP4;
            d.flags      = 0u;
            uint32_t off_gw = 0u, off_gs = 0u, off_gb = kDs41StrataNoOffset;
            uint32_t off_uw = 0u, off_us = 0u, off_ub = kDs41StrataNoOffset;
            uint32_t off_dw = 0u, off_ds = 0u, off_db = kDs41StrataNoOffset;

            std::vector<uint8_t> blob;
            auto append_b = [&](const void* src, size_t n, uint32_t& rel_out) {
                const size_t a = (blob.size() + 15u) & ~15u;
                blob.resize(a, 0u);
                rel_out = static_cast<uint32_t>(a);
                const uint8_t* p = static_cast<const uint8_t*>(src);
                blob.insert(blob.end(), p, p + n);
            };
            append_b(hd.g_pk.data() + static_cast<size_t>(e) * gu_w_b, gu_w_b, off_gw);
            append_b(hd.g_sc.data() + static_cast<size_t>(e) * gu_s_b, gu_s_b, off_gs);
            if (hd.is_nvfp4) append_b(&hd.g_gm[e], sizeof(float), off_gb);
            append_b(hd.u_pk.data() + static_cast<size_t>(e) * gu_w_b, gu_w_b, off_uw);
            append_b(hd.u_sc.data() + static_cast<size_t>(e) * gu_s_b, gu_s_b, off_us);
            if (hd.is_nvfp4) append_b(&hd.u_gm[e], sizeof(float), off_ub);
            append_b(hd.d_pk.data() + static_cast<size_t>(e) * dn_w_b, dn_w_b, off_dw);
            append_b(hd.d_sc.data() + static_cast<size_t>(e) * dn_s_b, dn_s_b, off_ds);
            if (hd.is_nvfp4) append_b(&hd.d_gm[e], sizeof(float), off_db);
            /* Align blob size to 4096 B so O_DIRECT reads have exact read_amp == 1.0000! */
            blob.resize((blob.size() + 4095u) & ~4095u, 0u);

            uint64_t foff = 0ULL;
            if (!write_aligned_blob(blob.data(), blob.size(), foff)) { ::close(fd); return false; }
            if (!d.add_extent(0u, foff, blob.size(), BeStrataTensorRole::CONTIGUOUS_BLOB, BeStrataCodec::NVFP4, 4u, 4096u)) {
                ::close(fd); return false;
            }
            if (e == 0) {
                out_lay.codec      = hd.is_nvfp4 ? kDs41StrataCodecNvfp4 : kDs41StrataCodecMxfp4;
                out_lay.down_codec = out_lay.codec;
                out_lay.I_loc      = static_cast<uint32_t>(hd.I);
                out_lay.H          = static_cast<uint32_t>(hd.D);
                out_lay.bits       = 4u;
                out_lay.gs         = hd.is_nvfp4 ? 16u : 32u;
                out_lay.off_gw = off_gw; out_lay.off_gs = off_gs; out_lay.off_gb = off_gb;
                out_lay.off_uw = off_uw; out_lay.off_us = off_us; out_lay.off_ub = off_ub;
                out_lay.off_dw = off_dw; out_lay.off_ds = off_ds; out_lay.off_db = off_db;
            }
        }
        ::fsync(fd);
#if defined(__linux__)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
        return true;
    };

    Ds41StrataSlotLayout mx_lay{};
    std::vector<BeStrataExpertDesc> mx_descs;
    if (!build_layout_and_file(mx_host, nvme_path, mx_lay, mx_descs)) {
        fprintf(stderr, "  FAIL [4b]: failed to create NVMe test file %s\n", nvme_path.c_str());
        return false;
    }

    const uint32_t exp_bytes = mx_descs[0].total_bytes;
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));

    /* 4c. Palindromic ABBA Benchmark: k=1 Single-Expert Miss (128 KiB MDTS Striping ON vs OFF) + 7 ms APST Keepalive */
    auto make_pool = [&](SparkStrataGpuPool& pool, bool mdts_stripe, bool mod8_pad, bool keepalive, uint32_t vram_slots) -> bool {
        SparkStrataGpuConfig cfg{};
        cfg.num_layers            = 1u;
        cfg.experts_per_layer     = E_phys;
        cfg.top_k                 = 8u;
        cfg.max_batch_tokens      = 2u;
        cfg.max_expert_bytes      = exp_bytes;
        cfg.total_expert_bytes    = static_cast<uint64_t>(E_phys) * exp_bytes;
        cfg.vram_budget_bytes     = static_cast<uint64_t>(vram_slots) * be_strata_align_up_u32(exp_bytes, 4096u);
        cfg.opt_in_ram_bytes      = 0ULL;
        cfg.is_uma                = true;
        cfg.allow_ram_on_uma      = false;
        cfg.global_shared_pool    = true;
        cfg.enable_async_prefetch = false;
        cfg.enable_pdl            = true;
        cfg.enable_mdts_stripe    = mdts_stripe;
        cfg.enable_mod8_pad       = mod8_pad;
        cfg.enable_nvme_keepalive = keepalive;
        cfg.keepalive_interval_ms = 7u;
        if (pool.init(cfg) != 0) return false;
        if (pool.register_shard_file(nvme_path.c_str()) < 0) return false;
        for (const auto& d : mx_descs) {
            if (!pool.register_expert(d)) return false;
        }
        return true;
    };

    SparkStrataGpuPool pool_striped, pool_unstriped;
    if (!make_pool(pool_striped,   true,  true,  true,  12u) ||
        !make_pool(pool_unstriped, false, false, false, 12u)) {
        fprintf(stderr, "  FAIL [4c]: failed to initialize Strata pools\n");
        ::unlink(nvme_path.c_str());
        CUDA_CHECK(cudaStreamDestroy(st));
        return false;
    }

    /* Verify 7 ms rotating-LBA BeNvmeKeepalive is live & firing across distinct LBAs! */
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    const SparkStrataGpuTelemetry ka_tel = pool_striped.telemetry();
    const auto ka_st = pool_striped.keepalive().stats();
    if (!ka_tel.keepalive_running || ka_tel.keepalive_interval_ms != 7u || ka_tel.keepalive_pings < 3u ||
        ka_st.unique_lbas < 3u || ka_st.ping_errors != 0u ||
        !ka_tel.iopoll_disabled || ka_tel.ram_tier_bytes != 0ULL) {
        fprintf(stderr, "  FAIL [4c-KA]: keepalive/physics check failed (run=%u ms=%u pings=%llu lbas=%u errs=%llu iopoll_off=%u ram=%llu)\n",
                ka_tel.keepalive_running ? 1u : 0u, ka_tel.keepalive_interval_ms,
                static_cast<unsigned long long>(ka_tel.keepalive_pings),
                ka_st.unique_lbas, static_cast<unsigned long long>(ka_st.ping_errors),
                ka_tel.iopoll_disabled ? 1u : 0u, static_cast<unsigned long long>(ka_tel.ram_tier_bytes));
        ok = false;
    } else {
        printf("  PASS [4c-KA]: 7 ms rotating-LBA 4 KiB O_DIRECT keepalive active (%llu pings, %u unique LBAs, 0 errors in 40 ms, ram_tier=0 B, IOPOLL=OFF)\n",
               static_cast<unsigned long long>(ka_tel.keepalive_pings), ka_st.unique_lbas);
    }

    /* Measure k=1 single-expert cold miss latency in palindromic ABBA order (A=unstriped, B=striped) */
    uint32_t next_e_a = 0u, next_e_b = 0u;
    auto measure_k1_us = [&](SparkStrataGpuPool& p, uint32_t& cur_e) -> double {
        /* Pick an expert guaranteed not resident (ring stride > 12 slots!) */
        const uint32_t eid = cur_e % E_phys;
        cur_e += 1u;
        const auto t0 = std::chrono::steady_clock::now();
        const SparkStrataResolveResult rr = p.resolve_layer_batch(0u, &eid, 1u, 1u, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const auto t1 = std::chrono::steady_clock::now();
        if (rr.status != 0) return -1.0;
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    /* Warmup */
    for (int w = 0; w < 4; ++w) {
        (void)measure_k1_us(pool_unstriped, next_e_a);
        (void)measure_k1_us(pool_striped,   next_e_b);
    }
    std::vector<double> k1_a, k1_b;
    for (int r = 0; r < 6; ++r) {
        k1_a.push_back(measure_k1_us(pool_unstriped, next_e_a));
        k1_b.push_back(measure_k1_us(pool_striped,   next_e_b));
        k1_b.push_back(measure_k1_us(pool_striped,   next_e_b));
        k1_a.push_back(measure_k1_us(pool_unstriped, next_e_a));
    }
    out_k1_unstriped_us = median_val(k1_a);
    out_k1_striped_us   = median_val(k1_b);

    /* Measure k=8 random whole-expert READ_FIXED throughput (GB/s) */
    std::vector<double> k8_gbps_v;
    for (int r = 0; r < 6; ++r) {
        uint32_t batch8[8];
        for (int i = 0; i < 8; ++i) batch8[i] = static_cast<uint32_t>((r * 8 + i) % E_phys);
        const auto t0 = std::chrono::steady_clock::now();
        const SparkStrataResolveResult rr = pool_striped.resolve_layer_batch(0u, batch8, 1u, 8u, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const auto t1 = std::chrono::steady_clock::now();
        if (rr.status == 0 && rr.nvme_misses >= 4u) {
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            k8_gbps_v.push_back((static_cast<double>(rr.nvme_misses) * exp_bytes / sec) / 1e9);
        }
    }
    out_k8_gbps = median_val(k8_gbps_v);

    /* Verify telemetry: MDTS striping, mod-8 pad, read_amp == 1.0000, mincore == 0.00 MB! */
    const SparkStrataGpuTelemetry tel = pool_striped.telemetry();
    const double read_amp = (tel.nvme_logical_bytes > 0ULL)
        ? (static_cast<double>(tel.nvme_read_bytes) / static_cast<double>(tel.nvme_logical_bytes))
        : 0.0;

    out_mincore_mb = 0.0;
#if defined(__linux__)
    {
        const int fd_mc = ::open(nvme_path.c_str(), O_RDONLY);
        if (fd_mc >= 0) {
            const size_t fsz = static_cast<size_t>(::lseek(fd_mc, 0, SEEK_END));
            void* mp = ::mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd_mc, 0);
            if (mp != MAP_FAILED) {
                const size_t npages = (fsz + 4095u) / 4096u;
                std::vector<unsigned char> vec(npages, 0u);
                if (::mincore(mp, fsz, vec.data()) == 0) {
                    size_t res_pages = 0u;
                    for (unsigned char c : vec) res_pages += (c & 1u);
                    out_mincore_mb = static_cast<double>(res_pages * 4096ULL) / (1024.0 * 1024.0);
                }
                ::munmap(mp, fsz);
            }
            ::close(fd_mc);
        }
    }
#endif
    printf("  BENCH [4d-NVMe %.2f MiB/exp]: k=1 ABBA striped=%.1f us vs unstriped=%.1f us (%.2fx) | k=8=%.2f GB/s\n",
           static_cast<double>(exp_bytes) / (1024.0 * 1024.0),
           out_k1_striped_us, out_k1_unstriped_us,
           (out_k1_striped_us > 0.0) ? (out_k1_unstriped_us / out_k1_striped_us) : 0.0,
           out_k8_gbps);
    printf("  STATS [4d-NVMe]: uring=%u(iovecs=%u) dio=%u mdts_batches=%llu(stripes=%llu) mod8_batches=%llu(pads=%llu) "
           "read_amp=%.4f mincore=%.2f MB ram_tier=%llu B\n",
           tel.uring_enabled ? 1u : 0u, tel.uring_iovec_count, tel.direct_io_enabled ? 1u : 0u,
           static_cast<unsigned long long>(tel.mdts_striped_batches),
           static_cast<unsigned long long>(tel.mdts_stripes_issued),
           static_cast<unsigned long long>(tel.mod8_pad_batches),
           static_cast<unsigned long long>(tel.mod8_pad_cmds),
           read_amp, out_mincore_mb, static_cast<unsigned long long>(tel.ram_tier_bytes));

    if (tel.mdts_striped_batches == 0u || tel.mdts_stripes_issued == 0u ||
        tel.mod8_pad_cmds == 0u || std::fabs(read_amp - 1.0) > 1e-4 ||
        out_mincore_mb > 0.01 || tel.ram_tier_bytes != 0ULL) {
        fprintf(stderr, "  FAIL [4d]: NVMe hardware-physics contract violation!\n");
        ok = false;
    }

    /* 4e. Strict 0-ULP Parity: Strata NVMe Slot-Indirect == All-VRAM MXFP4 & NVFP4! */
    auto check_strata_0ulp = [&](const HostFp4MoeData& hd, const Ds41StrataSlotLayout& lay,
                                 SparkStrataGpuPool& pool, const char* fmt_tag) -> bool {
        const uint32_t M = 3u, topk = 6u;
        const int D = hd.D, I = hd.I, E = hd.E;
        const int routes = static_cast<int>(M * topk);
        SplitMix64 rng(hd.is_nvfp4 ? 0x5552ULL : 0x5551ULL);
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * D);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = host_f32_to_bf16_bits(rng.next_f32(-0.6f, 0.6f));
        std::vector<uint32_t> h_eids(routes);
        std::vector<int32_t>  h_ids(routes);
        std::vector<float>    h_wts(routes);
        for (int i = 0; i < routes; ++i) {
            const uint32_t e = static_cast<uint32_t>((i * 5 + 3) % E);
            h_eids[i] = e;
            h_ids[i]  = static_cast<int32_t>(e);
            h_wts[i]  = 1.5f / static_cast<float>(topk);
        }

        const SparkStrataResolveResult rr = pool.resolve_layer_batch(0u, h_eids.data(), M, topk, st);
        if (rr.status != 0 || rr.d_active_ptrs == nullptr) return false;

        __nv_bfloat16 *d_x = nullptr, *d_mid_s = nullptr, *d_y_s = nullptr;
        __nv_bfloat16 *d_mid_v = nullptr, *d_dn_v = nullptr, *d_y_v = nullptr;
        int32_t *d_ids = nullptr, *d_gexp = nullptr, *d_gcnt = nullptr, *d_gslots = nullptr, *d_ngrp = nullptr, *d_tctr = nullptr;
        float *d_wts = nullptr;
        uint8_t *d_gpk = nullptr, *d_gsc = nullptr, *d_upk = nullptr, *d_usc = nullptr, *d_dpk = nullptr, *d_dsc = nullptr;
        float *d_ggm = nullptr, *d_ugm = nullptr, *d_dgm = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x,     h_x.size() * 2)); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_mid_s, static_cast<size_t>(routes) * I * 2));
        CUDA_CHECK(cudaMalloc(&d_y_s,   static_cast<size_t>(M) * D * 2));
        CUDA_CHECK(cudaMalloc(&d_mid_v, static_cast<size_t>(routes) * I * 2));
        CUDA_CHECK(cudaMalloc(&d_dn_v,  static_cast<size_t>(routes) * D * 2));
        CUDA_CHECK(cudaMalloc(&d_y_v,   static_cast<size_t>(M) * D * 2));
        CUDA_CHECK(cudaMalloc(&d_ids,   routes * 4)); CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), routes * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_wts,   routes * 4)); CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), routes * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_gexp,  routes * 4));
        CUDA_CHECK(cudaMalloc(&d_gcnt,  routes * 4));
        CUDA_CHECK(cudaMalloc(&d_gslots, routes * 64));
        CUDA_CHECK(cudaMalloc(&d_ngrp,  4));
        CUDA_CHECK(cudaMalloc(&d_tctr,  16));
        CUDA_CHECK(cudaMalloc(&d_gpk, hd.g_pk.size())); CUDA_CHECK(cudaMemcpy(d_gpk, hd.g_pk.data(), hd.g_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_gsc, hd.g_sc.size())); CUDA_CHECK(cudaMemcpy(d_gsc, hd.g_sc.data(), hd.g_sc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_upk, hd.u_pk.size())); CUDA_CHECK(cudaMemcpy(d_upk, hd.u_pk.data(), hd.u_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_usc, hd.u_sc.size())); CUDA_CHECK(cudaMemcpy(d_usc, hd.u_sc.data(), hd.u_sc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_dpk, hd.d_pk.size())); CUDA_CHECK(cudaMemcpy(d_dpk, hd.d_pk.data(), hd.d_pk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_dsc, hd.d_sc.size())); CUDA_CHECK(cudaMemcpy(d_dsc, hd.d_sc.data(), hd.d_sc.size(), cudaMemcpyHostToDevice));
        if (hd.is_nvfp4) {
            CUDA_CHECK(cudaMalloc(&d_ggm, E * 4)); CUDA_CHECK(cudaMemcpy(d_ggm, hd.g_gm.data(), E * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_ugm, E * 4)); CUDA_CHECK(cudaMemcpy(d_ugm, hd.u_gm.data(), E * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_dgm, E * 4)); CUDA_CHECK(cudaMemcpy(d_dgm, hd.d_gm.data(), E * 4, cudaMemcpyHostToDevice));
        }

        /* Strata NVMe path */
        CUDA_CHECK(ds41_launch_pdl(st, dim3((I + 3u) / 4u, M, topk), dim3(128u), 0u, true,
            k_ds41_strata_moe_gu_swiglu, lay, rr.d_active_ptrs, d_x, d_mid_s, M, topk, kSwiGluClamp));
        CUDA_CHECK(ds41_launch_pdl(st, dim3((D + 3u) / 4u, M), dim3(128u), 0u, true,
            k_ds41_strata_moe_down_combine, lay, rr.d_active_ptrs, d_wts, d_mid_s, d_y_s, M, topk, false));

        /* All-VRAM reference path */
        const int fp4_grid = test_device_sm_count() * 6;
        CUDA_CHECK(ds41_launch_pdl(st, dim3(1u), dim3(256u), 0u, true, k_ds41_moe_group_m16,
            d_ids, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr, routes, 0, E));
        if (!hd.is_nvfp4) {
            CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                k_ds41_mxfp4_pair_swiglu_grouped,
                d_x, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr + 0, d_gpk, d_gsc, d_upk, d_usc, d_mid_v, I, D, static_cast<int>(topk), kSwiGluClamp));
            CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                k_ds41_mxfp4_down_grouped,
                d_mid_v, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr + 1, d_dpk, d_dsc, d_dn_v, D, I));
        } else {
            CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                k_ds41_nvfp4_pair_swiglu_grouped,
                d_x, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr + 0, d_gpk, d_gsc, d_ggm, d_upk, d_usc, d_ugm, d_mid_v, I, D, static_cast<int>(topk), kSwiGluClamp));
            CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, true,
                k_ds41_nvfp4_down_grouped,
                d_mid_v, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr + 1, d_dpk, d_dsc, d_dgm, d_dn_v, D, I));
        }
        const dim3 cgrid(((D >> 3) + 255) / 256, M);
        CUDA_CHECK(ds41_launch_pdl(st, cgrid, dim3(256u), 0u, true, k_ds41_moe_combine_bf16,
            d_dn_v, static_cast<const int32_t*>(nullptr), d_ids, d_wts, d_y_v, static_cast<int>(M), D, static_cast<int>(topk), 0, E, false));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<uint16_t> hs(static_cast<size_t>(M) * D), hv(static_cast<size_t>(M) * D);
        CUDA_CHECK(cudaMemcpy(hs.data(), d_y_s, hs.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv.data(), d_y_v, hv.size() * 2, cudaMemcpyDeviceToHost));
        int diffs = 0;
        for (size_t i = 0; i < hs.size(); ++i) if (hs[i] != hv[i]) ++diffs;
        if (diffs != 0) {
            fprintf(stderr, "  FAIL [4e-%s]: Strata NVMe != All-VRAM (%d/%zu BF16 bit diffs)\n", fmt_tag, diffs, hs.size());
        } else {
            printf("  PASS [4e-%s]: Strata NVMe == All-VRAM exact 0-ULP (0/%zu BF16 bit diffs)\n", fmt_tag, hs.size());
        }

        cudaFree(d_x); cudaFree(d_mid_s); cudaFree(d_y_s); cudaFree(d_mid_v); cudaFree(d_dn_v); cudaFree(d_y_v);
        cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_gexp); cudaFree(d_gcnt); cudaFree(d_gslots); cudaFree(d_ngrp); cudaFree(d_tctr);
        cudaFree(d_gpk); cudaFree(d_gsc); cudaFree(d_upk); cudaFree(d_usc); cudaFree(d_dpk); cudaFree(d_dsc);
        if (d_ggm) cudaFree(d_ggm); if (d_ugm) cudaFree(d_ugm); if (d_dgm) cudaFree(d_dgm);
        return diffs == 0;
    };

    /* Re-init pool with 20 slots so M=3 * topk=6 <= 18 active experts fit in one batch for 0-ULP test */
    pool_striped.close();
    pool_unstriped.close();
    {
        SparkStrataGpuPool p_mx;
        if (!make_pool(p_mx, true, true, false, 24u) || !check_strata_0ulp(mx_host, mx_lay, p_mx, "MXFP4")) ok = false;
        p_mx.close();
    }
    const std::string nv_path = "/tmp/be_w20a_nvme_strata_nvfp4.bin";
    Ds41StrataSlotLayout nv_lay{};
    std::vector<BeStrataExpertDesc> nv_descs;
    if (build_layout_and_file(nv_host, nv_path, nv_lay, nv_descs)) {
        SparkStrataGpuPool p_nv;
        SparkStrataGpuConfig cfg{};
        cfg.num_layers = 1u; cfg.experts_per_layer = E_phys; cfg.top_k = 6u; cfg.max_batch_tokens = 3u;
        cfg.max_expert_bytes = nv_descs[0].total_bytes;
        cfg.total_expert_bytes = static_cast<uint64_t>(E_phys) * nv_descs[0].total_bytes;
        cfg.vram_budget_bytes = 24ULL * be_strata_align_up_u32(nv_descs[0].total_bytes, 4096u);
        cfg.opt_in_ram_bytes = 0ULL; cfg.is_uma = true; cfg.allow_ram_on_uma = false;
        cfg.global_shared_pool = true; cfg.enable_async_prefetch = false; cfg.enable_pdl = true;
        cfg.enable_mdts_stripe = true; cfg.enable_mod8_pad = true; cfg.enable_nvme_keepalive = false;
        if (p_nv.init(cfg) == 0 && p_nv.register_shard_file(nv_path.c_str()) >= 0) {
            bool reg_ok = true;
            for (const auto& d : nv_descs) reg_ok = reg_ok && p_nv.register_expert(d);
            if (!reg_ok || !check_strata_0ulp(nv_host, nv_lay, p_nv, "NVFP4")) ok = false;
        } else {
            ok = false;
        }
        p_nv.close();
        ::unlink(nv_path.c_str());
    } else {
        ok = false;
    }

    ::unlink(nvme_path.c_str());
    CUDA_CHECK(cudaStreamDestroy(st));
    return ok;
}

/* ============================================================================
 * Test 5: Advisory 0-ULP SparkCertifiedLmHead at DS4.1 Shape (V=129280, D=5120)
 * ============================================================================ */

static bool run_ds41_cert_head_suite(double& out_exact_ms, double& out_cert_ms, double& out_speedup) {
    printf("\n=== [TEST 5] Advisory 0-ULP SparkCertifiedLmHead (DS4.1 V=129280, D=5120) ===\n");
    const uint32_t V = 129280u, D = 5120u, maxM = 16u;
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));

    /* Populate realistic BF16 lm_head weights (Gaussian-like, distinct winning token per row!) */
    std::vector<uint16_t> h_w(static_cast<size_t>(V) * D);
    SplitMix64 rng(0x50A129280ULL);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = host_f32_to_bf16_bits(rng.next_f32(-0.08f, 0.08f));
    }
    std::vector<float> h_x(static_cast<size_t>(maxM) * D);
    for (uint32_t m = 0; m < maxM; ++m) {
        for (uint32_t k = 0; k < D; ++k) h_x[static_cast<size_t>(m) * D + k] = rng.next_f32(-0.6f, 0.6f);
        /* Plant a strong realistic logit winner + near runner-up to stress Cauchy-Schwarz pruning */
        const uint32_t win = (m * 7919u + 1234u) % V;
        const uint32_t rup = (win + 17u) % V;
        for (uint32_t k = 0; k < D; ++k) {
            const float xv = h_x[static_cast<size_t>(m) * D + k];
            h_w[static_cast<size_t>(win) * D + k] = host_f32_to_bf16_bits(0.14f * xv);
            h_w[static_cast<size_t>(rup) * D + k] = host_f32_to_bf16_bits(0.135f * xv);
        }
    }

    __nv_bfloat16* d_w = nullptr;
    float *d_x = nullptr, *d_logits = nullptr;
    int32_t *d_arg_exact = nullptr, *d_arg_cert = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w,      h_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_x,      h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(maxM) * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_arg_exact, maxM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_arg_cert,  maxM * sizeof(int32_t)));

    SparkCertifiedLmHead cert{};
    CUDA_CHECK(cert.build_bf16(d_w, V, D, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    bool ok = true;
    const uint32_t ms[3] = {1u, 5u, 16u};
    for (uint32_t M : ms) {
        CUDA_CHECK(be_launch_pdl(st, dim3((V + 3u) / 4u, M), dim3(128u), 0u, true,
            k_test_exact_bf16_lmhead_gemv, d_x, d_w, d_logits, M, V, D));
        CUDA_CHECK(be_launch_pdl(st, dim3(M), dim3(256u), 0u, true,
            k_test_argmax_rows, d_logits, M, V, d_arg_exact));
        CUDA_CHECK(cert.run_argmax(d_x, M, d_arg_cert, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> he(M), hc(M);
        CUDA_CHECK(cudaMemcpy(he.data(), d_arg_exact, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hc.data(), d_arg_cert,  M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int mis = 0;
        for (uint32_t m = 0; m < M; ++m) if (he[m] != hc[m]) ++mis;
        if (mis != 0) {
            fprintf(stderr, "  FAIL [CertHead M=%u]: %d/%u argmax mismatches!\n", M, mis, M);
            ok = false;
        } else {
            printf("  PASS [CertHead M=%2u]: 0-ULP exact argmax (0/%u mismatches, tok0=%d)\n", M, M, hc[0]);
        }
    }

    /* Palindromic ABBA benchmark at M=1 (A = exact BF16 GEMV + argmax, B = SparkCertifiedLmHead) */
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto time_exact = [&]() -> double {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(be_launch_pdl(st, dim3((V + 3u) / 4u, 1u), dim3(128u), 0u, true,
            k_test_exact_bf16_lmhead_gemv, d_x, d_w, d_logits, 1u, V, D));
        CUDA_CHECK(be_launch_pdl(st, dim3(1u), dim3(256u), 0u, true,
            k_test_argmax_rows, d_logits, 1u, V, d_arg_exact));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_e = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_e, ev0, ev1));
        return static_cast<double>(ms_e);
    };
    auto time_cert = [&]() -> double {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cert.run_argmax(d_x, 1u, d_arg_cert, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_c = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_c, ev0, ev1));
        return static_cast<double>(ms_c);
    };
    /* Warmup discarded + 5 ABBA rounds */
    (void)time_exact(); (void)time_cert();
    std::vector<double> ta, tb;
    for (int r = 0; r < 5; ++r) {
        ta.push_back(time_exact());
        tb.push_back(time_cert());
        tb.push_back(time_cert());
        ta.push_back(time_exact());
    }
    out_exact_ms = median_val(ta);
    out_cert_ms  = median_val(tb);
    out_speedup  = (out_cert_ms > 0.0) ? (out_exact_ms / out_cert_ms) : 0.0;
    printf("  BENCH [CertHead V=129280 D=5120 M=1 ABBA]: exact=%.3f ms vs cert=%.3f ms (%.2fx speedup)\n",
           out_exact_ms, out_cert_ms, out_speedup);

    cert.destroy();
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_arg_exact); cudaFree(d_arg_cert);
    CUDA_CHECK(cudaStreamDestroy(st));
    return ok;
}

/* ============================================================================
 * Test 6: Live PDL (`be_launch_pdl` ON vs OFF) 0-ULP Parity & ABBA Latency
 * ============================================================================ */

static bool run_pdl_abba_suite(double& out_pdl_off_us, double& out_pdl_on_us) {
    printf("\n=== [TEST 6] Live PDL (`be_launch_pdl` ON vs OFF) 0-ULP Parity & ABBA Latency ===\n");
    const int E = 16, D = 5120, I = 2304, topk = 6, M = 1;
    HostFp4MoeData host;
    host.generate(E, D, I, false, 0x60A001ULL);

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    const int fp4_grid = test_device_sm_count() * 6;

    uint8_t *d_gpk = nullptr, *d_gsc = nullptr, *d_upk = nullptr, *d_usc = nullptr, *d_dpk = nullptr, *d_dsc = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_dn = nullptr, *d_y_off = nullptr, *d_y_on = nullptr;
    int32_t *d_ids = nullptr, *d_gexp = nullptr, *d_gcnt = nullptr, *d_gslots = nullptr, *d_ngrp = nullptr, *d_tctr = nullptr;
    float *d_wts = nullptr;

    CUDA_CHECK(cudaMalloc(&d_gpk, host.g_pk.size())); CUDA_CHECK(cudaMemcpy(d_gpk, host.g_pk.data(), host.g_pk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_gsc, host.g_sc.size())); CUDA_CHECK(cudaMemcpy(d_gsc, host.g_sc.data(), host.g_sc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_upk, host.u_pk.size())); CUDA_CHECK(cudaMemcpy(d_upk, host.u_pk.data(), host.u_pk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_usc, host.u_sc.size())); CUDA_CHECK(cudaMemcpy(d_usc, host.u_sc.data(), host.u_sc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_dpk, host.d_pk.size())); CUDA_CHECK(cudaMemcpy(d_dpk, host.d_pk.data(), host.d_pk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_dsc, host.d_sc.size())); CUDA_CHECK(cudaMemcpy(d_dsc, host.d_sc.data(), host.d_sc.size(), cudaMemcpyHostToDevice));

    SplitMix64 rng(0x60A999ULL);
    std::vector<uint16_t> h_x(D);
    for (int i = 0; i < D; ++i) h_x[i] = host_f32_to_bf16_bits(rng.next_f32(-0.5f, 0.5f));
    std::vector<int32_t> h_ids = {0, 3, 6, 9, 12, 15};
    std::vector<float>   h_wts(topk, 0.25f);

    CUDA_CHECK(cudaMalloc(&d_x,     D * 2)); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_mid,   static_cast<size_t>(topk) * I * 2));
    CUDA_CHECK(cudaMalloc(&d_dn,    static_cast<size_t>(topk) * D * 2));
    CUDA_CHECK(cudaMalloc(&d_y_off, D * 2));
    CUDA_CHECK(cudaMalloc(&d_y_on,  D * 2));
    CUDA_CHECK(cudaMalloc(&d_ids,   topk * 4)); CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), topk * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_wts,   topk * 4)); CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), topk * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_gexp,  topk * 4));
    CUDA_CHECK(cudaMalloc(&d_gcnt,  topk * 4));
    CUDA_CHECK(cudaMalloc(&d_gslots, topk * 64));
    CUDA_CHECK(cudaMalloc(&d_ngrp,  4));
    CUDA_CHECK(cudaMalloc(&d_tctr,  16));

    auto run_chain = [&](bool pdl, __nv_bfloat16* d_y) {
        CUDA_CHECK(ds41_launch_pdl(st, dim3(1u), dim3(256u), 0u, pdl, k_ds41_moe_group_m16,
            d_ids, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr, topk, 0, E));
        CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, pdl,
            k_ds41_mxfp4_pair_swiglu_grouped,
            d_x, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr + 0, d_gpk, d_gsc, d_upk, d_usc, d_mid, I, D, topk, kSwiGluClamp));
        CUDA_CHECK(ds41_launch_pdl(st, dim3(static_cast<unsigned>(fp4_grid)), dim3(128u), 0u, pdl,
            k_ds41_mxfp4_down_grouped,
            d_mid, d_gexp, d_gcnt, d_gslots, d_ngrp, d_tctr + 1, d_dpk, d_dsc, d_dn, D, I));
        const dim3 cgrid(((D >> 3) + 255) / 256, 1u);
        CUDA_CHECK(ds41_launch_pdl(st, cgrid, dim3(256u), 0u, pdl, k_ds41_moe_combine_bf16,
            d_dn, static_cast<const int32_t*>(nullptr), d_ids, d_wts, d_y, M, D, topk, 0, E, false));
    };

    run_chain(false, d_y_off);
    run_chain(true,  d_y_on);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<uint16_t> hoff(D), hon(D);
    CUDA_CHECK(cudaMemcpy(hoff.data(), d_y_off, D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hon.data(),  d_y_on,  D * 2, cudaMemcpyDeviceToHost));
    int diffs = 0;
    for (int i = 0; i < D; ++i) if (hoff[i] != hon[i]) ++diffs;

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto time_chain = [&](bool pdl) -> double {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        for (int it = 0; it < 10; ++it) run_chain(pdl, pdl ? d_y_on : d_y_off);
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms) * 100.0; /* us per chain */
    };
    (void)time_chain(false); (void)time_chain(true);
    std::vector<double> ta, tb;
    for (int r = 0; r < 5; ++r) {
        ta.push_back(time_chain(false));
        tb.push_back(time_chain(true));
        tb.push_back(time_chain(true));
        ta.push_back(time_chain(false));
    }
    out_pdl_off_us = median_val(ta);
    out_pdl_on_us  = median_val(tb);
    printf("  %s [PDL ABBA]: bit_diffs=%d/%d | PDL=OFF %.1f us vs PDL=ON %.1f us\n",
           (diffs == 0) ? "PASS" : "FAIL", diffs, D, out_pdl_off_us, out_pdl_on_us);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_gpk); cudaFree(d_gsc); cudaFree(d_upk); cudaFree(d_usc); cudaFree(d_dpk); cudaFree(d_dsc);
    cudaFree(d_x); cudaFree(d_mid); cudaFree(d_dn); cudaFree(d_y_off); cudaFree(d_y_on);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_gexp); cudaFree(d_gcnt); cudaFree(d_gslots); cudaFree(d_ngrp); cudaFree(d_tctr);
    CUDA_CHECK(cudaStreamDestroy(st));
    return diffs == 0;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("BloodEngine Wave 20A DS4.1-1214 MXFP4/NVFP4/PDL/CertHead/Strata-NVMe Verification\n");
    printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    double mx_gbps = 0.0, mx_us = 0.0;
    double nv_gbps = 0.0, nv_us = 0.0;
    double mx_pf_tflops = 0.0, nv_pf_tflops = 0.0;
    double k1_str_us = 0.0, k1_unstr_us = 0.0, k8_gbps = 0.0, mincore_mb = 0.0;
    double exact_ms = 0.0, cert_ms = 0.0, cert_sp = 0.0;
    double pdl_off_us = 0.0, pdl_on_us = 0.0;

    bool all_ok = true;
    all_ok = run_fp4_decode_suite(false, mx_gbps, mx_us) && all_ok;
    all_ok = run_fp4_decode_suite(true,  nv_gbps, nv_us) && all_ok;
    all_ok = run_fp4_prefill_tc_suite(false, mx_pf_tflops) && all_ok;
    all_ok = run_fp4_prefill_tc_suite(true,  nv_pf_tflops) && all_ok;
    all_ok = run_strata_nvme_physics_suite(k1_str_us, k1_unstr_us, k8_gbps, mincore_mb) && all_ok;
    all_ok = run_ds41_cert_head_suite(exact_ms, cert_ms, cert_sp) && all_ok;
    all_ok = run_pdl_abba_suite(pdl_off_us, pdl_on_us) && all_ok;

    printf("\n==================== WAVE 20A SUMMARY ====================\n");
    printf("  MXFP4 Decode (DS4.1 M=1 Cold): %.2f GB/s (%.1f us)\n", mx_gbps, mx_us);
    printf("  NVFP4 Decode (DS4.1 M=1 Cold): %.2f GB/s (%.1f us)\n", nv_gbps, nv_us);
    printf("  MXFP4 OMMA.SF Prefill (M=128): %.2f TFLOPS\n", mx_pf_tflops);
    printf("  NVFP4 OMMA.SF Prefill (M=128): %.2f TFLOPS\n", nv_pf_tflops);
    printf("  Strata NVMe k=1 MDTS ABBA:     %.1f us striped vs %.1f us unstriped\n", k1_str_us, k1_unstr_us);
    printf("  Strata NVMe k=8 READ_FIXED:    %.2f GB/s (mincore=%.2f MB)\n", k8_gbps, mincore_mb);
    printf("  CertHead V=129280 D=5120 M=1:  %.3f ms vs %.3f ms exact (%.2fx)\n", cert_ms, exact_ms, cert_sp);
    printf("  Live PDL Chain (M=1 ABBA):     %.1f us PDL=ON vs %.1f us PDL=OFF\n", pdl_on_us, pdl_off_us);
    printf("  OVERALL: %s\n", all_ok ? "100% PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
