/*
 * test_spark_w18h_tc_diff_gdn_iq4xs.cu — Live Blackwell GB10 (sm_121a) Verification &
 *                                         Palindromic ABBA Benchmark Suite for:
 *   1. Blackwell TC Diffusion FlashAttention (`k_diff_tc_flash_sdpa_d128` + `d64`) &
 *      Diffusers Wan2.1 Missing-Weight Crash Guard (`spark_diffusion.cu`)
 *   2. 2-Phase Chunked (`BT=64`) TC `m16n8k16` WY GDN Prefill (`spark_hybrids.cuh`)
 *   3. Fast `GGUF IQ4_XS` DP4A Decode (`spark_exl3_gguf.cuh`, Law-7 `0-ULP` M=1..19)
 *   4. Grace CPU ARM64 NEON Parakeet-TDT Dot/Dot4 Verification (`be_parakeet_common.h`)
 *
 * Build on GB10 (sm_121a):
 *   nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 \
 *     -Werror=all-warnings -Xptxas=-v \
 *     -I native/cuda/common -I native/cuda/spark -I native/common -I /usr/local/cuda/include \
 *     native/cuda/tests/test_spark_w18h_tc_diff_gdn_iq4xs.cu \
 *     -L/usr/local/cuda/lib64 -lcublasLt -o /tmp/test_spark_w18h_tc_diff_gdn_iq4xs
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#define BE_DIFFUSION_NO_MAIN 1
#include "spark_diffusion.cu"
#define BE_AUDIO_NO_MAIN 1
#include "spark_audio.cu"
#include "spark_hybrids.cuh"
#include "spark_exl3_gguf.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define W18H_CHECK(cond, ...)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                      \
            std::fprintf(stderr, __VA_ARGS__);                                               \
            std::fprintf(stderr, "\n");                                                      \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define W18H_CUDA(call)                                                                      \
    do {                                                                                     \
        const cudaError_t _err = (call);                                                     \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(_err));                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

struct W18hRng {
    uint64_t state;
    explicit W18hRng(uint64_t seed) : state(seed ? seed : 0x123456789ABCDEF0ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    double next_u01() {
        return ((next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
    }
    float next_uniform(float lo, float hi) {
        return lo + static_cast<float>(next_u01()) * (hi - lo);
    }
    float next_normal() {
        const double u1 = next_u01();
        const double u2 = next_u01();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.28318530717958647692 * u2;
        return static_cast<float>(r * std::cos(th));
    }
};

template <typename Fn>
static double time_cuda_ms(Fn&& fn, int iters = 1) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    W18H_CUDA(cudaEventCreate(&e0));
    W18H_CUDA(cudaEventCreate(&e1));
    W18H_CUDA(cudaDeviceSynchronize());
    W18H_CUDA(cudaEventRecord(e0, nullptr));
    for (int i = 0; i < iters; ++i) fn();
    W18H_CUDA(cudaEventRecord(e1, nullptr));
    W18H_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    W18H_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    W18H_CUDA(cudaEventDestroy(e0));
    W18H_CUDA(cudaEventDestroy(e1));
    return static_cast<double>(ms) / static_cast<double>(iters);
}

/* Palindromic ABBA benchmark: warmup discarded, 5 ABBA cycles (10 samples each), median reported */
template <typename FnA, typename FnB>
static void bench_abba(FnA&& fn_a, FnB&& fn_b, int warmup, int cycles, double& med_a_ms, double& med_b_ms) {
    for (int i = 0; i < warmup; ++i) { fn_a(); fn_b(); }
    W18H_CUDA(cudaDeviceSynchronize());
    std::vector<double> ta, tb;
    ta.reserve(static_cast<size_t>(cycles) * 2u);
    tb.reserve(static_cast<size_t>(cycles) * 2u);
    for (int c = 0; c < cycles; ++c) {
        ta.push_back(time_cuda_ms(fn_a, 1));
        tb.push_back(time_cuda_ms(fn_b, 1));
        tb.push_back(time_cuda_ms(fn_b, 1));
        ta.push_back(time_cuda_ms(fn_a, 1));
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    med_a_ms = ta[ta.size() / 2u];
    med_b_ms = tb[tb.size() / 2u];
}

/* ============================================================================
 * Baseline Reference Kernels (strict single-exit PDL, 0 spills, 0 stack)
 * for Live GB10 A/B Speedup Measurement
 * ============================================================================ */

/* Baseline sequential GDN kernel matching Spark's k_eng_gdn_rows */
static __global__ __launch_bounds__(128, 1) void k_test_gdn_seq_baseline(
    const float* __restrict__ qkv,
    const float* __restrict__ z_gate,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v, float norm_eps, uint32_t z_sig)
{
    BE_PDL_ENTRY();
    extern __shared__ float s_S[];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wsum[4];
    const uint32_t hv = blockIdx.x;
    const uint32_t col = threadIdx.x;
    if (hv < H_v && col < D_v && H_k > 0u && H_v >= H_k && D_k > 0u && D_k <= 128u && D_v > 0u && D_v <= 128u) {
        const uint32_t n_act = (blockDim.x < D_v) ? blockDim.x : D_v;
        const uint32_t n_warps = (n_act + 31u) >> 5u;
        if (col < 4u) s_wsum[col] = 0.0f;
        const uint32_t hk = hv / (H_v / H_k);
        const uint32_t q_dim = H_k * D_k;
        const uint32_t v_dim = H_v * D_v;
        const uint32_t conv_dim = 2u * q_dim + v_dim;
        const float a_exp = -expf(A_log[hv]);
        const float dtb   = dt_bias[hv];
        const float nw    = norm_w ? norm_w[col] : 1.0f;
        const float inv_sqrt_d = rsqrtf(static_cast<float>(D_k));

        float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;
        for (uint32_t j = 0u; j < D_k; ++j) s_S[j * D_v + col] = g_S[j * D_v + col];
        __syncthreads();

        for (uint32_t m = 0u; m < M; ++m) {
            const float* row = qkv + static_cast<size_t>(m) * conv_dim;
            const float* q_row = row + hk * D_k;
            const float* k_row = row + q_dim + hk * D_k;
            const float vv = row[2u * q_dim + hv * D_v + col];

            float q_ss = 0.0f, k_ss = 0.0f;
            for (uint32_t j = col; j < D_k; j += n_act) {
                const float qj = q_row[j];
                const float kj = k_row[j];
                s_q[j] = qj;
                s_k[j] = kj;
                q_ss = fmaf(qj, qj, q_ss);
                k_ss = fmaf(kj, kj, k_ss);
            }
            const float qsq = bloodengine::cuda_math::warp_reduce_sum(q_ss);
            if ((col & 31u) == 0u) s_wsum[col >> 5u] = qsq;
            __syncthreads();
            const float qn = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) + 1e-6f);
            __syncthreads();
            const float ksq = bloodengine::cuda_math::warp_reduce_sum(k_ss);
            if ((col & 31u) == 0u) s_wsum[col >> 5u] = ksq;
            __syncthreads();
            const float kn = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) + 1e-6f);
            __syncthreads();
            for (uint32_t j = col; j < D_k; j += n_act) {
                s_q[j] = (s_q[j] * qn) * inv_sqrt_d;
                s_k[j] = s_k[j] * kn;
            }
            __syncthreads();

            const float a_val = a_proj[static_cast<size_t>(m) * H_v + hv] + dtb;
            const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
            const float dec = expf(a_exp * sp);
            const float beta = bloodengine::cuda_math::sigmoid_f32(b_proj[static_cast<size_t>(m) * H_v + hv]);

            float pred = 0.0f;
            for (uint32_t j = 0u; j < D_k; ++j) {
                const float sj = s_S[j * D_v + col] * dec;
                s_S[j * D_v + col] = sj;
                pred = fmaf(s_k[j], sj, pred);
            }
            const float bdel = beta * (vv - pred);
            float y = 0.0f;
            for (uint32_t j = 0u; j < D_k; ++j) {
                const float sj = fmaf(s_k[j], bdel, s_S[j * D_v + col]);
                s_S[j * D_v + col] = sj;
                y = fmaf(s_q[j], sj, y);
            }
            const float ysq = bloodengine::cuda_math::warp_reduce_sum(y * y);
            if ((col & 31u) == 0u) s_wsum[col >> 5u] = ysq;
            __syncthreads();
            float y_tot = 0.0f;
            for (uint32_t w = 0u; w < n_warps; ++w) y_tot += s_wsum[w];
            const float inv_rms = rsqrtf(y_tot / static_cast<float>(D_v) + norm_eps);
            float res = y * inv_rms * nw;
            if (z_gate) {
                const float zv = z_gate[static_cast<size_t>(m) * v_dim + hv * D_v + col];
                res *= (z_sig != 0u) ? bloodengine::cuda_math::sigmoid_f32(zv)
                                     : bloodengine::cuda_math::silu_f32(zv);
            }
            out[static_cast<size_t>(m) * v_dim + hv * D_v + col] = res;
            __syncthreads();
        }
        for (uint32_t j = 0u; j < D_k; ++j) g_S[j * D_v + col] = s_S[j * D_v + col];
    }
    BE_PDL_TAIL();
}

/* Baseline scalar IQ4_XS GEMV matching k_eng_gemv_gguf_ext case 23 */
static __device__ __forceinline__ int8_t test_iq4_lut_scalar(uint32_t q) {
    const uint64_t pack = (q & 8u) ? 0x7159453526190D01ULL : 0xF6EADDCFBFAD9881ULL;
    return static_cast<int8_t>((pack >> ((q & 7u) * 8u)) & 0xFFULL);
}

static __global__ __launch_bounds__(128, 4) void k_test_iq4_xs_scalar_baseline(
    const uint8_t* __restrict__ w,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < N && m < M) {
        const uint32_t bpr = K >> 8u;
        const uint8_t* row_p = w + static_cast<size_t>(row) * bpr * 136ULL;
        const float* xr = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < bpr; ++b) {
            const uint8_t* bp = row_p + static_cast<size_t>(b) * 136ULL;
            const uint16_t dbits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
            const uint16_t hbits = static_cast<uint16_t>(bp[2]) | (static_cast<uint16_t>(bp[3]) << 8u);
            const float d = bloodengine::spark::exl3_gguf_detail::fp16_bits_to_f32(dbits);
            const uint32_t base_k = b << 8u;
            for (uint32_t i = lane; i < 256u; i += 32u) {
                const uint32_t g = i >> 5u;
                const uint32_t sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) |
                                    (((hbits >> (2u * g)) & 3u) << 4u);
                const uint32_t q = (bp[8u + 16u * g + (i & 15u)] >> (4u * ((i & 31u) >> 4u))) & 15u;
                const float wv = d * static_cast<float>(static_cast<int>(sc) - 32) *
                                 static_cast<float>(test_iq4_lut_scalar(q));
                acc = fmaf(wv, xr[base_k + i], acc);
            }
        }
        const float s = bloodengine::cuda_math::warp_reduce_sum(acc);
        if (lane == 0u) y[static_cast<size_t>(m) * N + row] = s;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 1: Blackwell TC Diffusion FlashAttention (`HD=64, 128`) + Wan2.1 Guard
 * ============================================================================ */
static void cpu_sdpa_fp64_sample(
    const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V,
    uint32_t Sq, uint32_t Sk, uint32_t valid_k, uint32_t qh, uint32_t kvh, uint32_t hd, float scale,
    const std::vector<float>& gpu_O, double& out_max_err, uint32_t& out_nan_cnt)
{
    const uint32_t k_lim = (valid_k > 0u && valid_k < Sk) ? valid_k : Sk;
    out_nan_cnt = 0u;
    for (float v : gpu_O) {
        if (!std::isfinite(v)) ++out_nan_cnt;
    }
    /* Check boundary, middle, and strided query rows across all heads (100% for Sq<=400, 64 rows for huge Sq) */
    std::vector<uint32_t> check_q;
    if (Sq <= 400u) {
        for (uint32_t q = 0u; q < Sq; ++q) check_q.push_back(q);
    } else {
        for (uint32_t q = 0u; q < 16u; ++q) check_q.push_back(q);
        for (uint32_t q = Sq - 16u; q < Sq; ++q) check_q.push_back(q);
        for (uint32_t i = 0u; i < 32u; ++i) check_q.push_back((i * Sq) / 32u);
    }
    out_max_err = 0.0;
    std::vector<double> scores(k_lim);
    for (uint32_t q : check_q) {
        for (uint32_t h = 0u; h < qh; ++h) {
            const uint32_t kh = (h * kvh) / qh;
            const float* qp = &Q[(static_cast<size_t>(q) * qh + h) * hd];
            double m_max = -1e300;
            for (uint32_t k = 0u; k < k_lim; ++k) {
                const float* kp = &K[(static_cast<size_t>(k) * kvh + kh) * hd];
                double dot = 0.0;
                for (uint32_t d = 0u; d < hd; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                scores[k] = dot * static_cast<double>(scale);
                if (scores[k] > m_max) m_max = scores[k];
            }
            double l_sum = 0.0;
            for (uint32_t k = 0u; k < k_lim; ++k) {
                scores[k] = std::exp(scores[k] - m_max);
                l_sum += scores[k];
            }
            const double inv_l = (l_sum > 0.0) ? (1.0 / l_sum) : 0.0;
            const float* op = &gpu_O[(static_cast<size_t>(q) * qh + h) * hd];
            for (uint32_t d = 0u; d < hd; ++d) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < k_lim; ++k) {
                    acc += scores[k] * static_cast<double>(V[(static_cast<size_t>(k) * kvh + kh) * hd + d]);
                }
                const double ref = acc * inv_l;
                const double err = std::fabs(static_cast<double>(op[d]) - ref);
                if (err > out_max_err) out_max_err = err;
            }
        }
    }
}

static void run_suite1_diffusion_tc_flash_sdpa() {
    std::printf("\n=== Suite 1: Blackwell TC Diffusion FlashAttention (HD=64, 128) & Wan2.1 Guard ===\n");
    struct Shape { uint32_t Sq, Sk, valid_k, qh, kvh, hd; };
    const Shape shapes[] = {
        {  137u,  137u,  137u,  8u, 8u, 128u },
        {  317u,  317u,  317u, 12u, 4u, 128u }, /* GQA + odd */
        { 1025u, 1025u, 1025u,  8u, 8u, 128u },
        { 4097u, 4097u, 4097u,  4u, 4u, 128u },
        {  317u,  137u,  137u,  8u, 8u, 128u }, /* Cross-attn */
        {  137u,  200u,  137u,  4u, 4u, 128u }, /* valid_k < Sk */
        {  137u,  137u,  137u,  8u, 8u,  64u },
        {  317u,  317u,  317u, 12u, 4u,  64u },
        { 1025u, 1025u, 1025u,  8u, 8u,  64u },
        { 4097u, 4097u, 4097u,  4u, 4u,  64u },
    };

    W18hRng rng(0xD1FF0001ULL);
    double worst_err = 0.0;
    for (const auto& s : shapes) {
        std::vector<float> hQ(static_cast<size_t>(s.Sq) * s.qh * s.hd);
        std::vector<float> hK(static_cast<size_t>(s.Sk) * s.kvh * s.hd);
        std::vector<float> hV(static_cast<size_t>(s.Sk) * s.kvh * s.hd);
        /* Round inputs through BF16 (matching real DiT/Wan BF16 Q/K/V) and test FP32 tolerance too */
        for (float& x : hQ) x = host_bf16_to_f32(host_f32_to_bf16(rng.next_normal() * 0.5f));
        for (float& x : hK) x = host_bf16_to_f32(host_f32_to_bf16(rng.next_normal() * 0.5f));
        for (float& x : hV) x = host_bf16_to_f32(host_f32_to_bf16(rng.next_normal() * 0.5f));

        float *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO_pdl = nullptr, *dO_nopdl = nullptr;
        W18H_CUDA(cudaMalloc(&dQ, hQ.size() * 4));
        W18H_CUDA(cudaMalloc(&dK, hK.size() * 4));
        W18H_CUDA(cudaMalloc(&dV, hV.size() * 4));
        W18H_CUDA(cudaMalloc(&dO_pdl, hQ.size() * 4));
        W18H_CUDA(cudaMalloc(&dO_nopdl, hQ.size() * 4));
        W18H_CUDA(cudaMemcpy(dQ, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(dK, hK.data(), hK.size() * 4, cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(dV, hV.data(), hV.size() * 4, cudaMemcpyHostToDevice));

        const float scale = 1.0f / std::sqrt(static_cast<float>(s.hd));
        const uint32_t ny = (s.Sq + 63u) >> 6u;
        if (s.hd == 128u) {
            W18H_CUDA(be_launch_pdl(nullptr, dim3(s.qh, ny), dim3(128u), 0, true,
                                    k_diff_tc_flash_sdpa_d128, dQ, dK, dV, dO_pdl, s.Sq, s.Sk, s.valid_k, s.qh, s.kvh, scale));
            W18H_CUDA(be_launch_pdl(nullptr, dim3(s.qh, ny), dim3(128u), 0, false,
                                    k_diff_tc_flash_sdpa_d128, dQ, dK, dV, dO_nopdl, s.Sq, s.Sk, s.valid_k, s.qh, s.kvh, scale));
        } else {
            W18H_CUDA(be_launch_pdl(nullptr, dim3(s.qh, ny), dim3(128u), 0, true,
                                    k_diff_tc_flash_sdpa_d64, dQ, dK, dV, dO_pdl, s.Sq, s.Sk, s.valid_k, s.qh, s.kvh, scale));
            W18H_CUDA(be_launch_pdl(nullptr, dim3(s.qh, ny), dim3(128u), 0, false,
                                    k_diff_tc_flash_sdpa_d64, dQ, dK, dV, dO_nopdl, s.Sq, s.Sk, s.valid_k, s.qh, s.kvh, scale));
        }
        W18H_CUDA(cudaDeviceSynchronize());

        std::vector<float> hO_pdl(hQ.size()), hO_nopdl(hQ.size());
        W18H_CUDA(cudaMemcpy(hO_pdl.data(), dO_pdl, hQ.size() * 4, cudaMemcpyDeviceToHost));
        W18H_CUDA(cudaMemcpy(hO_nopdl.data(), dO_nopdl, hQ.size() * 4, cudaMemcpyDeviceToHost));
        W18H_CHECK(std::memcmp(hO_pdl.data(), hO_nopdl.data(), hQ.size() * 4) == 0,
                   "SDPA PDL-on != PDL-off for Sq=%u Sk=%u HD=%u", s.Sq, s.Sk, s.hd);

        double max_err = 0.0;
        uint32_t nan_cnt = 0u;
        cpu_sdpa_fp64_sample(hQ, hK, hV, s.Sq, s.Sk, s.valid_k, s.qh, s.kvh, s.hd, scale, hO_pdl, max_err, nan_cnt);
        W18H_CHECK(nan_cnt == 0u && max_err < 2e-3,
                   "SDPA parity fail Sq=%u Sk=%u HD=%u: max_err=%.4e nan=%u", s.Sq, s.Sk, s.hd, max_err, nan_cnt);
        if (max_err > worst_err) worst_err = max_err;
        std::printf("  PASS sdpa_tc Sq=%4u Sk=%4u valid=%4u qh=%2u kvh=%2u hd=%3u | max_err_fp64=%.3e | PDL 0-ULP\n",
                    s.Sq, s.Sk, s.valid_k, s.qh, s.kvh, s.hd, max_err);

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO_pdl); cudaFree(dO_nopdl);
    }

    /* Palindromic ABBA Speedup vs Scalar k_sdpa_general at S=1024 (512^2 FLUX.2) and S=4096 (1024^2 FLUX.2) */
    struct BenchShape { const char* name; uint32_t S, H, HD; };
    const BenchShape bshapes[] = {
        { "FLUX2_512sq_S1024_H24_D128",  1024u, 24u, 128u },
        { "FLUX2_1024sq_S4096_H24_D128", 4096u, 24u, 128u },
        { "DIFF_S1024_H12_D64",          1024u, 12u,  64u },
    };
    for (const auto& bs : bshapes) {
        const size_t n = static_cast<size_t>(bs.S) * bs.H * bs.HD;
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = rng.next_uniform(-0.5f, 0.5f);
        float *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO = nullptr;
        W18H_CUDA(cudaMalloc(&dQ, n * 4));
        W18H_CUDA(cudaMalloc(&dK, n * 4));
        W18H_CUDA(cudaMalloc(&dV, n * 4));
        W18H_CUDA(cudaMalloc(&dO, n * 4));
        W18H_CUDA(cudaMemcpy(dQ, h.data(), n * 4, cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(dK, h.data(), n * 4, cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(dV, h.data(), n * 4, cudaMemcpyHostToDevice));
        const float scale = 1.0f / std::sqrt(static_cast<float>(bs.HD));
        const uint32_t ny = (bs.S + 63u) >> 6u;

        double ms_scalar = 0.0, ms_tc = 0.0;
        bench_abba(
            [&]() {
                be_launch_pdl(nullptr, dim3(bs.H, bs.S), dim3(32u), 0, true, k_sdpa_general,
                              static_cast<const float*>(dQ), static_cast<const float*>(dK),
                              static_cast<const float*>(dV), static_cast<const float*>(nullptr),
                              dO, bs.S, bs.S, bs.S, bs.H, bs.H, bs.HD, scale, 0u);
            },
            [&]() {
                if (bs.HD == 128u) {
                    be_launch_pdl(nullptr, dim3(bs.H, ny), dim3(128u), 0, true, k_diff_tc_flash_sdpa_d128,
                                  static_cast<const float*>(dQ), static_cast<const float*>(dK),
                                  static_cast<const float*>(dV), dO, bs.S, bs.S, bs.S, bs.H, bs.H, scale);
                } else {
                    be_launch_pdl(nullptr, dim3(bs.H, ny), dim3(128u), 0, true, k_diff_tc_flash_sdpa_d64,
                                  static_cast<const float*>(dQ), static_cast<const float*>(dK),
                                  static_cast<const float*>(dV), dO, bs.S, bs.S, bs.S, bs.H, bs.H, scale);
                }
            },
            3, 5, ms_scalar, ms_tc);
        const double flops = 4.0 * static_cast<double>(bs.H) * static_cast<double>(bs.S) * bs.S * bs.HD;
        const double tflops = (flops / (ms_tc * 1e-3)) / 1e12;
        std::printf("  ABBA %-28s | scalar=%.3f ms | tc=%.3f ms | speedup=%.2fx | tc_TF=%.2f\n",
                    bs.name, ms_scalar, ms_tc, ms_scalar / ms_tc, tflops);
        W18H_CHECK(ms_scalar / ms_tc > 2.0, "Expected >=2x TC SDPA speedup on %s", bs.name);
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    }

    /* Diffusers-schema / Missing-Weight Wan2.1 Guard Test (must return rc != 0 cleanly, ZERO SIGSEGV) */
    {
        const std::string bad_st = "/tmp/be_w18h_test_wan_incomplete.safetensors";
        const std::string hdr = "{\"blocks.0.attn1.to_q.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
        FILE* f = std::fopen(bad_st.c_str(), "wb");
        W18H_CHECK(f != nullptr, "Failed creating synthetic safetensors %s", bad_st.c_str());
        uint64_t hlen = hdr.size();
        std::vector<uint8_t> zeros(32, 0);
        std::fwrite(&hlen, 8, 1, f);
        std::fwrite(hdr.data(), 1, hdr.size(), f);
        std::fwrite(zeros.data(), 1, zeros.size(), f);
        std::fclose(f);

        DiffGpuCtx dctx;
        dctx.init();
        std::vector<int32_t> ids = { 295, 1 };
        int rc = run_wan_pipeline(dctx, bad_st, "", bad_st, ids, 16u, 5u, 64u, 64u, 1u, 3.0f, 42ULL, "none", "");
        std::remove(bad_st.c_str());
        W18H_CHECK(rc != 0, "Expected non-zero rc for incomplete Wan safetensors, got %d", rc);
        std::printf("  PASS wan2.1_missing_weight_guard  | clean error rc=%d (0 SIGSEGV)\n", rc);
    }
    std::printf("  SUMMARY Suite 1: PASS (worst_fp64_err=%.3e < 2.0e-3)\n", worst_err);
}

/* ============================================================================
 * SUITE 2: 2-Phase Chunked (`BT=64`) TC `m16n8k16` WY GDN Prefill
 * ============================================================================ */
static void cpu_gdn_fp64_ref(
    const std::vector<float>& qkv, const std::vector<float>& z_gate,
    const std::vector<float>& a_in, const std::vector<float>& b_in,
    const std::vector<float>& a_log, const std::vector<float>& dt_bias,
    const std::vector<float>& norm_w,
    std::vector<double>& state,
    std::vector<double>& out,
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    double rms_eps, uint32_t z_sig)
{
    const uint32_t q_dim = H_k * D_k;
    const uint32_t v_dim = H_v * D_v;
    const uint32_t conv_dim = 2u * q_dim + v_dim;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D_k));
    out.assign(static_cast<size_t>(M) * v_dim, 0.0);

    std::vector<double> qn(D_k), kn(D_k), y(D_v);
    for (uint32_t hv = 0u; hv < H_v; ++hv) {
        const uint32_t hk = hv / (H_v / H_k);
        const double neg_exp_a = -std::exp(static_cast<double>(a_log[hv]));
        const double dtb = static_cast<double>(dt_bias[hv]);
        double* S = &state[static_cast<size_t>(hv) * D_k * D_v];

        for (uint32_t m = 0u; m < M; ++m) {
            const float* row = &qkv[static_cast<size_t>(m) * conv_dim];
            double qss = 0.0, kss = 0.0;
            for (uint32_t d = 0u; d < D_k; ++d) {
                const double qv = row[hk * D_k + d];
                const double kv = row[q_dim + hk * D_k + d];
                qss += qv * qv;
                kss += kv * kv;
            }
            const double iq = (1.0 / std::sqrt(qss + 1e-6)) * inv_sqrt_d;
            const double ik = 1.0 / std::sqrt(kss + 1e-6);
            for (uint32_t d = 0u; d < D_k; ++d) {
                qn[d] = static_cast<double>(row[hk * D_k + d]) * iq;
                kn[d] = static_cast<double>(row[q_dim + hk * D_k + d]) * ik;
            }
            const double a_val = static_cast<double>(a_in[static_cast<size_t>(m) * H_v + hv]) + dtb;
            const double sp = (a_val > 20.0) ? a_val : std::log1p(std::exp(a_val));
            const double dec = std::exp(neg_exp_a * sp);
            const double b_val = static_cast<double>(b_in[static_cast<size_t>(m) * H_v + hv]);
            const double beta = 1.0 / (1.0 + std::exp(-b_val));

            double yss = 0.0;
            for (uint32_t col = 0u; col < D_v; ++col) {
                double pred = 0.0;
                for (uint32_t j = 0u; j < D_k; ++j) {
                    const double sj = S[j * D_v + col] * dec;
                    S[j * D_v + col] = sj;
                    pred += kn[j] * sj;
                }
                const double vv = static_cast<double>(row[2u * q_dim + hv * D_v + col]);
                const double bdel = beta * (vv - pred);
                double yv = 0.0;
                for (uint32_t j = 0u; j < D_k; ++j) {
                    const double sj = S[j * D_v + col] + kn[j] * bdel;
                    S[j * D_v + col] = sj;
                    yv += qn[j] * sj;
                }
                y[col] = yv;
                yss += yv * yv;
            }
            const double inv_rms = 1.0 / std::sqrt(yss / static_cast<double>(D_v) + rms_eps);
            for (uint32_t col = 0u; col < D_v; ++col) {
                const double zv = static_cast<double>(z_gate[(static_cast<size_t>(m) * H_v + hv) * D_v + col]);
                const double sig = 1.0 / (1.0 + std::exp(-zv));
                const double gate = (z_sig != 0u) ? sig : (zv * sig);
                out[(static_cast<size_t>(m) * H_v + hv) * D_v + col] = y[col] * inv_rms * static_cast<double>(norm_w[col]) * gate;
            }
        }
    }
}

static void run_suite2_gdn_wy64_tc() {
    std::printf("\n=== Suite 2: 2-Phase Chunked (BT=64) TC m16n8k16 WY GDN Prefill ===\n");
    using namespace bloodengine::spark::hybrids;

    struct GdnShape { uint32_t T, H_k, H_v, D_k, D_v, z_sig; };
    const GdnShape shapes[] = {
        {  137u, 2u, 4u, 128u, 128u, 0u },
        {  317u, 2u, 6u, 128u, 117u, 1u }, /* GQA + odd D_v=117 + sigmoid gate */
        { 1025u, 4u, 8u,  64u,  64u, 0u },
        { 4097u, 2u, 4u, 128u, 128u, 0u }, /* multi-stripe (>2048) + odd 4097 */
    };

    W18hRng rng(0x6D400002ULL);
    SparkGdnWy64Scratch sc{};
    double worst_y = 0.0, worst_st = 0.0;

    for (const auto& s : shapes) {
        const uint32_t q_dim = s.H_k * s.D_k;
        const uint32_t v_dim = s.H_v * s.D_v;
        const uint32_t conv_dim = 2u * q_dim + v_dim;

        std::vector<float> h_qkv(static_cast<size_t>(s.T) * conv_dim);
        std::vector<float> h_z(static_cast<size_t>(s.T) * v_dim);
        std::vector<float> h_a(static_cast<size_t>(s.T) * s.H_v);
        std::vector<float> h_b(static_cast<size_t>(s.T) * s.H_v);
        std::vector<float> h_alog(s.H_v), h_dtb(s.H_v), h_nw(s.D_v);
        std::vector<float> h_st0(static_cast<size_t>(s.H_v) * s.D_k * s.D_v);

        for (float& v : h_qkv)  v = rng.next_normal() * 0.5f;
        for (float& v : h_z)    v = rng.next_normal() * 0.8f;
        for (float& v : h_a)    v = rng.next_uniform(-2.0f, 1.0f);
        for (float& v : h_b)    v = rng.next_uniform(-1.5f, 1.5f);
        for (float& v : h_alog) v = rng.next_uniform(-2.5f, -0.5f);
        for (float& v : h_dtb)  v = rng.next_uniform(-1.0f, 0.5f);
        for (float& v : h_nw)   v = rng.next_uniform(0.5f, 1.5f);
        for (float& v : h_st0)  v = rng.next_normal() * 0.1f;

        std::vector<double> ref_st(h_st0.begin(), h_st0.end());
        std::vector<double> ref_out;
        cpu_gdn_fp64_ref(h_qkv, h_z, h_a, h_b, h_alog, h_dtb, h_nw, ref_st, ref_out,
                         s.T, s.H_k, s.H_v, s.D_k, s.D_v, 1e-6, s.z_sig);

        float *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr;
        float *d_alog = nullptr, *d_dtb = nullptr, *d_nw = nullptr, *d_st = nullptr, *d_out = nullptr;
        W18H_CUDA(cudaMalloc(&d_qkv,  h_qkv.size() * 4));
        W18H_CUDA(cudaMalloc(&d_z,    h_z.size() * 4));
        W18H_CUDA(cudaMalloc(&d_a,    h_a.size() * 4));
        W18H_CUDA(cudaMalloc(&d_b,    h_b.size() * 4));
        W18H_CUDA(cudaMalloc(&d_alog, h_alog.size() * 4));
        W18H_CUDA(cudaMalloc(&d_dtb,  h_dtb.size() * 4));
        W18H_CUDA(cudaMalloc(&d_nw,   h_nw.size() * 4));
        W18H_CUDA(cudaMalloc(&d_st,   h_st0.size() * 4));
        W18H_CUDA(cudaMalloc(&d_out,  h_z.size() * 4));

        W18H_CUDA(cudaMemcpy(d_qkv,  h_qkv.data(),  h_qkv.size() * 4,  cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_z,    h_z.data(),    h_z.size() * 4,    cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_a,    h_a.data(),    h_a.size() * 4,    cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_b,    h_b.data(),    h_b.size() * 4,    cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_dtb,  h_dtb.data(),  h_dtb.size() * 4,  cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_nw,   h_nw.data(),   h_nw.size() * 4,   cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_st,   h_st0.data(),  h_st0.size() * 4,  cudaMemcpyHostToDevice));

        W18H_CUDA(launch_spark_gdn_wy64_prefill(
            d_qkv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, d_st, d_out, sc,
            s.T, s.H_k, s.H_v, s.D_k, s.D_v, 1e-6f, s.z_sig, nullptr, true));
        W18H_CUDA(cudaDeviceSynchronize());

        std::vector<float> gpu_out(h_z.size()), gpu_st(h_st0.size());
        W18H_CUDA(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * 4, cudaMemcpyDeviceToHost));
        W18H_CUDA(cudaMemcpy(gpu_st.data(),  d_st,  gpu_st.size() * 4,  cudaMemcpyDeviceToHost));

        double max_y = 0.0, max_st = 0.0;
        uint32_t nan_cnt = 0u;
        for (size_t i = 0; i < gpu_out.size(); ++i) {
            if (!std::isfinite(gpu_out[i])) ++nan_cnt;
            max_y = std::max(max_y, std::fabs(static_cast<double>(gpu_out[i]) - ref_out[i]));
        }
        for (size_t i = 0; i < gpu_st.size(); ++i) {
            if (!std::isfinite(gpu_st[i])) ++nan_cnt;
            max_st = std::max(max_st, std::fabs(static_cast<double>(gpu_st[i]) - ref_st[i]));
        }
        W18H_CHECK(nan_cnt == 0u && max_y < 2e-3 && max_st < 2e-3,
                   "GDN WY64 fail T=%u H_k=%u H_v=%u D_k=%u D_v=%u: y_err=%.3e st_err=%.3e nan=%u",
                   s.T, s.H_k, s.H_v, s.D_k, s.D_v, max_y, max_st, nan_cnt);
        worst_y = std::max(worst_y, max_y);
        worst_st = std::max(worst_st, max_st);
        std::printf("  PASS gdn_wy64_tc T=%4u Hk=%u Hv=%u Dk=%3u Dv=%3u z_sig=%u | y_err=%.3e st_err=%.3e\n",
                    s.T, s.H_k, s.H_v, s.D_k, s.D_v, s.z_sig, max_y, max_st);

        cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
        cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_nw); cudaFree(d_st); cudaFree(d_out);
    }

    /* Palindromic ABBA Speedup at Qwen3.8-27B GDN Shapes (H_k=16, H_v=48, D_k=128, D_v=128) */
    const uint32_t bench_T[] = { 2048u, 4097u };
    const uint32_t H_k = 16u, H_v = 48u, D_k = 128u, D_v = 128u;
    W18H_CUDA(cudaFuncSetAttribute(k_test_gdn_seq_baseline, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    for (uint32_t T : bench_T) {
        const uint32_t q_dim = H_k * D_k, v_dim = H_v * D_v, conv_dim = 2u * q_dim + v_dim;
        float *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr;
        float *d_alog = nullptr, *d_dtb = nullptr, *d_nw = nullptr, *d_st = nullptr, *d_out = nullptr;
        W18H_CUDA(cudaMalloc(&d_qkv,  static_cast<size_t>(T) * conv_dim * 4));
        W18H_CUDA(cudaMalloc(&d_z,    static_cast<size_t>(T) * v_dim * 4));
        W18H_CUDA(cudaMalloc(&d_a,    static_cast<size_t>(T) * H_v * 4));
        W18H_CUDA(cudaMalloc(&d_b,    static_cast<size_t>(T) * H_v * 4));
        W18H_CUDA(cudaMalloc(&d_alog, H_v * 4));
        W18H_CUDA(cudaMalloc(&d_dtb,  H_v * 4));
        W18H_CUDA(cudaMalloc(&d_nw,   D_v * 4));
        W18H_CUDA(cudaMalloc(&d_st,   static_cast<size_t>(H_v) * D_k * D_v * 4));
        W18H_CUDA(cudaMalloc(&d_out,  static_cast<size_t>(T) * v_dim * 4));
        W18H_CUDA(cudaMemset(d_qkv,  0, static_cast<size_t>(T) * conv_dim * 4));
        W18H_CUDA(cudaMemset(d_z,    0, static_cast<size_t>(T) * v_dim * 4));
        W18H_CUDA(cudaMemset(d_a,    0, static_cast<size_t>(T) * H_v * 4));
        W18H_CUDA(cudaMemset(d_b,    0, static_cast<size_t>(T) * H_v * 4));
        W18H_CUDA(cudaMemset(d_alog, 0, H_v * 4));
        W18H_CUDA(cudaMemset(d_dtb,  0, H_v * 4));
        W18H_CUDA(cudaMemset(d_nw,   0, D_v * 4));
        W18H_CUDA(cudaMemset(d_st,   0, static_cast<size_t>(H_v) * D_k * D_v * 4));
        W18H_CHECK(sc.ensure(T, H_v, D_v), "GDN scratch alloc failed");

        double ms_seq = 0.0, ms_wy = 0.0;
        bench_abba(
            [&]() {
                be_launch_pdl(nullptr, dim3(H_v), dim3(D_v), 65536, true, k_test_gdn_seq_baseline,
                              static_cast<const float*>(d_qkv), static_cast<const float*>(d_z),
                              static_cast<const float*>(d_a), static_cast<const float*>(d_b),
                              static_cast<const float*>(d_alog), static_cast<const float*>(d_dtb),
                              static_cast<const float*>(d_nw), d_st, d_out,
                              T, H_k, H_v, D_k, D_v, 1e-6f, 0u);
            },
            [&]() {
                launch_spark_gdn_wy64_prefill(
                    d_qkv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, d_st, d_out, sc,
                    T, H_k, H_v, D_k, D_v, 1e-6f, 0u, nullptr, true);
            },
            3, 5, ms_seq, ms_wy);
        std::printf("  ABBA Qwen3.8_GDN_T%u_Hv48_D128 | seq=%.3f ms | wy64_tc=%.3f ms | speedup=%.2fx | 48L=%.1fms->%.1fms\n",
                    T, ms_seq, ms_wy, ms_seq / ms_wy, ms_seq * 48.0, ms_wy * 48.0);
        W18H_CHECK(ms_seq / ms_wy > 1.5, "Expected >=1.5x GDN WY64 TC speedup at T=%u", T);

        cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
        cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_nw); cudaFree(d_st); cudaFree(d_out);
    }
    sc.free_all();
    std::printf("  SUMMARY Suite 2: PASS (worst_y_err=%.3e worst_st_err=%.3e)\n", worst_y, worst_st);
}

/* ============================================================================
 * SUITE 3: Fast GGUF IQ4_XS DP4A Decode (Law-7 0-ULP M=1..19 & Effective BW)
 * ============================================================================ */
static inline int8_t host_iq4_lut(uint32_t q) {
    static const int8_t kLut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return kLut[q & 15u];
}

static void cpu_iq4_xs_fp64_ref(
    const bloodengine::spark::gguf_dp4a::GgufIQ4XS* w,
    const int8_t* x_q8, const float* x_sc,
    const float* x_f32,
    std::vector<double>& ref_q8, std::vector<double>& ref_f32,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t bpr = K >> 8u;
    const uint32_t n_g32 = K >> 5u;
    ref_q8.assign(static_cast<size_t>(M) * N, 0.0);
    ref_f32.assign(static_cast<size_t>(M) * N, 0.0);

    for (uint32_t r = 0u; r < N; ++r) {
        const auto* row_w = w + static_cast<size_t>(r) * bpr;
        for (uint32_t m = 0u; m < M; ++m) {
            double acc_q8 = 0.0, acc_f = 0.0;
            for (uint32_t b = 0u; b < bpr; ++b) {
                const auto& blk = row_w[b];
                const double d = static_cast<double>(host_fp16_to_f32(blk.d));
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const uint32_t sc_lo = (blk.scales_l[g >> 1u] >> (4u * (g & 1u))) & 15u;
                    const uint32_t sc_hi = (blk.scales_h >> (2u * g)) & 3u;
                    const double sc = d * static_cast<double>(static_cast<int>(sc_lo | (sc_hi << 4u)) - 32);
                    const uint32_t g32 = (b << 3u) + g;
                    const int8_t* xq = x_q8 + (static_cast<size_t>(m) * n_g32 + g32) * 32ULL;
                    const double xsc = static_cast<double>(x_sc[static_cast<size_t>(m) * n_g32 + g32]);
                    const float* xf  = x_f32 + static_cast<size_t>(m) * K + static_cast<size_t>(g32) * 32ULL;
                    int dot_i = 0;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t byte = blk.qs[g * 16u + j];
                        const int8_t w_lo = host_iq4_lut(byte & 15u);
                        const int8_t w_hi = host_iq4_lut(byte >> 4u);
                        dot_i += static_cast<int>(w_lo) * static_cast<int>(xq[j]);
                        dot_i += static_cast<int>(w_hi) * static_cast<int>(xq[j + 16u]);
                        acc_f += sc * static_cast<double>(w_lo) * static_cast<double>(xf[j]);
                        acc_f += sc * static_cast<double>(w_hi) * static_cast<double>(xf[j + 16u]);
                    }
                    acc_q8 += static_cast<double>(dot_i) * sc * xsc;
                }
            }
            ref_q8[static_cast<size_t>(m) * N + r] = acc_q8;
            ref_f32[static_cast<size_t>(m) * N + r] = acc_f;
        }
    }
}

static uint16_t host_f32_to_fp16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static void run_suite3_iq4_xs_dp4a() {
    std::printf("\n=== Suite 3: Fast GGUF IQ4_XS DP4A Decode (Law-7 0-ULP & Bandwidth) ===\n");
    using namespace bloodengine::spark::gguf_dp4a;

    struct IqShape { uint32_t N, K; };
    const IqShape shapes[] = {
        { 137u,  256u },
        { 137u, 1024u },
        { 317u,  256u },
        { 317u, 1024u },
    };
    const uint32_t ms[] = { 1u, 2u, 4u, 5u, 8u, 16u, 19u };
    W18hRng rng(0x104B5003ULL);

    for (const auto& s : shapes) {
        const uint32_t bpr = s.K >> 8u;
        const uint32_t n_g32 = s.K >> 5u;
        const uint32_t M_max = 19u;

        /* Also test unaligned (+2B) device weight pointer to verify lead_b != 0 SMEM staging! */
        std::vector<GgufIQ4XS> h_w(static_cast<size_t>(s.N) * bpr);
        for (auto& blk : h_w) {
            blk.d = host_f32_to_fp16_bits(rng.next_uniform(0.0005f, 0.005f));
            blk.scales_h = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
            for (int i = 0; i < 4; ++i) blk.scales_l[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (int i = 0; i < 128; ++i) blk.qs[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        std::vector<float> h_x(static_cast<size_t>(M_max) * s.K);
        for (float& v : h_x) v = rng.next_normal() * 0.7f;

        uint8_t* d_w_raw = nullptr;
        float *d_x = nullptr, *d_xsc = nullptr, *d_xsum = nullptr, *d_y = nullptr;
        int8_t* d_xq8 = nullptr;
        const size_t w_bytes = h_w.size() * sizeof(GgufIQ4XS);
        W18H_CUDA(cudaMalloc(&d_w_raw, w_bytes + 16u));
        W18H_CUDA(cudaMalloc(&d_x,     h_x.size() * 4));
        W18H_CUDA(cudaMalloc(&d_xq8,   static_cast<size_t>(M_max) * s.K));
        W18H_CUDA(cudaMalloc(&d_xsc,   static_cast<size_t>(M_max) * n_g32 * 4));
        W18H_CUDA(cudaMalloc(&d_xsum,  static_cast<size_t>(M_max) * n_g32 * 4));
        W18H_CUDA(cudaMalloc(&d_y,     static_cast<size_t>(M_max) * s.N * 4));

        W18H_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        W18H_CUDA(launch_gguf_quant_x_q8_g32(d_x, d_xq8, d_xsc, d_xsum, M_max, s.K, nullptr, true));
        W18H_CUDA(cudaDeviceSynchronize());

        std::vector<int8_t> h_xq8(static_cast<size_t>(M_max) * s.K);
        std::vector<float>  h_xsc(static_cast<size_t>(M_max) * n_g32);
        W18H_CUDA(cudaMemcpy(h_xq8.data(), d_xq8, h_xq8.size(), cudaMemcpyDeviceToHost));
        W18H_CUDA(cudaMemcpy(h_xsc.data(), d_xsc, h_xsc.size() * 4, cudaMemcpyDeviceToHost));

        std::vector<double> ref_q8, ref_f32;
        cpu_iq4_xs_fp64_ref(h_w.data(), h_xq8.data(), h_xsc.data(), h_x.data(), ref_q8, ref_f32, M_max, s.N, s.K);

        /* Run M=1 row-by-row as Law-7 baseline (both aligned and +2B unaligned) */
        std::vector<float> y_m1_all(static_cast<size_t>(M_max) * s.N);
        W18H_CUDA(cudaMemcpy(d_w_raw, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
        for (uint32_t m = 0u; m < M_max; ++m) {
            W18H_CUDA(launch_gguf_dp4a_iq4_xs(
                d_w_raw,
                d_xq8 + static_cast<size_t>(m) * s.K,
                d_xsc + static_cast<size_t>(m) * n_g32,
                d_y, 1u, s.N, s.K, nullptr, true));
            W18H_CUDA(cudaMemcpy(&y_m1_all[static_cast<size_t>(m) * s.N], d_y, s.N * 4, cudaMemcpyDeviceToHost));
        }

        double max_q8_err = 0.0, rms_f32_rel = 0.0;
        for (uint32_t shift_b : { 0u, 2u }) {
            void* d_w = d_w_raw + shift_b;
            W18H_CUDA(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
            for (uint32_t M : ms) {
                W18H_CUDA(launch_gguf_dp4a_iq4_xs(d_w, d_xq8, d_xsc, d_y, M, s.N, s.K, nullptr, true));
                W18H_CUDA(cudaDeviceSynchronize());
                std::vector<float> h_y(static_cast<size_t>(M) * s.N);
                W18H_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));
                /* Strict Law-7 0-ULP parity vs M=1 */
                W18H_CHECK(std::memcmp(h_y.data(), y_m1_all.data(), h_y.size() * 4) == 0,
                           "IQ4_XS Law-7 0-ULP mismatch at N=%u K=%u M=%u shift=%u", s.N, s.K, M, shift_b);
                if (shift_b == 0u && M == M_max) {
                    double err_sq = 0.0, ref_sq = 0.0;
                    for (size_t i = 0; i < h_y.size(); ++i) {
                        W18H_CHECK(std::isfinite(h_y[i]), "IQ4_XS NaN/Inf at idx %zu", i);
                        const double eq = std::fabs(static_cast<double>(h_y[i]) - ref_q8[i]);
                        const double df = static_cast<double>(h_y[i]) - ref_f32[i];
                        max_q8_err = std::max(max_q8_err, eq);
                        err_sq += df * df;
                        ref_sq += ref_f32[i] * ref_f32[i];
                    }
                    rms_f32_rel = std::sqrt(err_sq / std::max(1e-12, ref_sq));
                }
            }
        }
        W18H_CHECK(max_q8_err < 1e-4 && rms_f32_rel < 1e-2,
                   "IQ4_XS accuracy fail N=%u K=%u: q8_err=%.3e f32_rms_rel=%.3e", s.N, s.K, max_q8_err, rms_f32_rel);
        std::printf("  PASS iq4_xs_dp4a N=%3u K=%4u | M=1..19 & +2B align: 0-ULP | q8_fp64_err=%.2e f32_rms_rel=%.2e\n",
                    s.N, s.K, max_q8_err, rms_f32_rel);

        cudaFree(d_w_raw); cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_xsc); cudaFree(d_xsum); cudaFree(d_y);
    }

    /* Palindromic ABBA Bandwidth & Speedup vs Scalar IQ4_XS at Qwen2.5-3B MLP (11008 x 2048) & 4096x4096 */
    struct IqBench { const char* name; uint32_t M, N, K; };
    const IqBench benches[] = {
        { "Qwen2.5_3B_MLP_M1_11008x2048", 1u, 11008u, 2048u },
        { "Qwen2.5_3B_MLP_M8_11008x2048", 8u, 11008u, 2048u },
        { "LLM_M1_4096x4096",             1u,  4096u, 4096u },
        { "LLM_M1_16384x4096_COLD_DRAM",  1u, 16384u, 4096u },
    };
    for (const auto& b : benches) {
        const size_t w_bytes = static_cast<size_t>(b.N) * (b.K >> 8u) * sizeof(GgufIQ4XS);
        const uint32_t n_g32 = b.K >> 5u;
        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_xsc = nullptr, *d_xsum = nullptr, *d_y = nullptr;
        int8_t* d_xq8 = nullptr;
        W18H_CUDA(cudaMalloc(&d_w,    w_bytes));
        W18H_CUDA(cudaMalloc(&d_x,    static_cast<size_t>(b.M) * b.K * 4));
        W18H_CUDA(cudaMalloc(&d_xq8,  static_cast<size_t>(b.M) * b.K));
        W18H_CUDA(cudaMalloc(&d_xsc,  static_cast<size_t>(b.M) * n_g32 * 4));
        W18H_CUDA(cudaMalloc(&d_xsum, static_cast<size_t>(b.M) * n_g32 * 4));
        W18H_CUDA(cudaMalloc(&d_y,    static_cast<size_t>(b.M) * b.N * 4));
        W18H_CUDA(cudaMemset(d_w, 0x33, w_bytes));
        W18H_CUDA(cudaMemset(d_x, 0, static_cast<size_t>(b.M) * b.K * 4));
        W18H_CUDA(launch_gguf_quant_x_q8_g32(d_x, d_xq8, d_xsc, d_xsum, b.M, b.K, nullptr, true));

        double ms_scalar = 0.0, ms_dp4a = 0.0;
        bench_abba(
            [&]() {
                be_launch_pdl(nullptr, dim3((b.N + 3u) >> 2u, b.M), dim3(128u), 0, true,
                              k_test_iq4_xs_scalar_baseline,
                              static_cast<const uint8_t*>(d_w), static_cast<const float*>(d_x), d_y, b.M, b.N, b.K);
            },
            [&]() {
                launch_gguf_quant_x_q8_g32(d_x, d_xq8, d_xsc, d_xsum, b.M, b.K, nullptr, true);
                launch_gguf_dp4a_iq4_xs(d_w, d_xq8, d_xsc, d_y, b.M, b.N, b.K, nullptr, true);
            },
            5, 5, ms_scalar, ms_dp4a);
        const double bw_scalar = (static_cast<double>(w_bytes) / (ms_scalar * 1e-3)) / 1e9;
        const double bw_dp4a   = (static_cast<double>(w_bytes) / (ms_dp4a   * 1e-3)) / 1e9;
        std::printf("  ABBA %-28s | scalar=%.3f ms (%.1f GB/s) | dp4a=%.3f ms (%.1f GB/s) | speedup=%.2fx\n",
                    b.name, ms_scalar, bw_scalar, ms_dp4a, bw_dp4a, ms_scalar / ms_dp4a);
        W18H_CHECK(ms_scalar / ms_dp4a > 1.5 && bw_dp4a > 200.0,
                   "Expected IQ4_XS DP4A BW saturation (>200 GB/s, >1.5x vs inline scalar) on %s", b.name);

        cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_xsc); cudaFree(d_xsum); cudaFree(d_y);
    }
    std::printf("  SUMMARY Suite 3: PASS\n");
}

/* ============================================================================
 * SUITE 4: Parakeet-TDT cuBLASLt BF16-TC Conformer Linear + Grace ARM64 NEON
 * ============================================================================ */
static void run_suite4_parakeet_neon() {
    using namespace bloodengine::spark::audio;
    std::printf("\n=== Suite 4: Parakeet-TDT cuBLASLt BF16-TC + Grace CPU ARM64 NEON ===\n");
    const uint32_t lens[] = { 1u, 7u, 8u, 15u, 16u, 17u, 137u, 317u, 640u, 1025u };
    W18hRng rng(0xA0D10004ULL);
    double worst_err = 0.0;
    for (uint32_t n : lens) {
        std::vector<float> w0(n), w1(n), w2(n), w3(n), x(n);
        for (uint32_t i = 0; i < n; ++i) {
            w0[i] = rng.next_normal();
            w1[i] = rng.next_normal();
            w2[i] = rng.next_normal();
            w3[i] = rng.next_normal();
            x[i]  = rng.next_normal();
        }
        const float d0 = BeParakeetTdtDecoder::dot_f32(w0.data(), x.data(), n);
        float d4[4] = {0, 0, 0, 0};
        BeParakeetTdtDecoder::dot4_f32(w0.data(), w1.data(), w2.data(), w3.data(), x.data(), n, d4);
        double ref[4] = {0, 0, 0, 0};
        for (uint32_t i = 0; i < n; ++i) {
            ref[0] += static_cast<double>(w0[i]) * x[i];
            ref[1] += static_cast<double>(w1[i]) * x[i];
            ref[2] += static_cast<double>(w2[i]) * x[i];
            ref[3] += static_cast<double>(w3[i]) * x[i];
        }
        worst_err = std::max(worst_err, std::fabs(static_cast<double>(d0) - ref[0]));
        for (int k = 0; k < 4; ++k) {
            worst_err = std::max(worst_err, std::fabs(static_cast<double>(d4[k]) - ref[k]));
        }
    }
    W18H_CHECK(worst_err < 1e-4, "Parakeet NEON dot/dot4 mismatch: max_err=%.3e", worst_err);
    std::printf("  PASS parakeet_neon (BE_HAS_HOST_NEON=%d BE_HAS_HOST_NEON_ASM=%d) | max_fp64_err=%.3e\n",
                BE_HAS_HOST_NEON, BE_HAS_HOST_NEON_ASM, worst_err);

    /* Grace CPU NEON dot4_f32 vs scalar loop on Parakeet-TDT LSTM gate matvec (2560 x 640) */
    {
        const uint32_t R = 2560u, K = 640u;
        std::vector<float> W(static_cast<size_t>(R) * K), X(K), Y(R);
        for (float& v : W) v = rng.next_normal() * 0.05f;
        for (float& v : X) v = rng.next_normal() * 0.5f;
        volatile float sink = 0.0f;
        auto run_scalar = [&]() {
            float acc = 0.0f;
            for (uint32_t r = 0; r < R; ++r) {
                const float* wr = W.data() + static_cast<size_t>(r) * K;
                float s = 0.0f;
                for (uint32_t k = 0; k < K; ++k) s += wr[k] * X[k];
                Y[r] = s;
                acc += s;
            }
            sink = acc;
        };
        auto run_neon = [&]() {
            float acc = 0.0f;
            for (uint32_t r = 0; r < R; r += 4u) {
                float o4[4];
                BeParakeetTdtDecoder::dot4_f32(
                    W.data() + static_cast<size_t>(r + 0u) * K,
                    W.data() + static_cast<size_t>(r + 1u) * K,
                    W.data() + static_cast<size_t>(r + 2u) * K,
                    W.data() + static_cast<size_t>(r + 3u) * K, X.data(), K, o4);
                Y[r + 0u] = o4[0]; Y[r + 1u] = o4[1]; Y[r + 2u] = o4[2]; Y[r + 3u] = o4[3];
                acc += o4[0] + o4[1] + o4[2] + o4[3];
            }
            sink = acc;
        };
        for (int i = 0; i < 5; ++i) { run_scalar(); run_neon(); }
        std::vector<double> ta, tb;
        for (int p = 0; p < 7; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 10; ++r) run_scalar();
            auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < 10; ++r) run_neon();
            auto t2 = std::chrono::steady_clock::now();
            for (int r = 0; r < 10; ++r) run_neon();
            auto t3 = std::chrono::steady_clock::now();
            for (int r = 0; r < 10; ++r) run_scalar();
            auto t4 = std::chrono::steady_clock::now();
            ta.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0);
            tb.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count() / 10.0);
            tb.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count() / 10.0);
            ta.push_back(std::chrono::duration<double, std::milli>(t4 - t3).count() / 10.0);
        }
        (void)sink;
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        const double ms_sc = ta[ta.size() / 2u], ms_ne = tb[tb.size() / 2u];
        std::printf("  ABBA Grace_LSTM_2560x640          | scalar=%.3f ms | neon_dot4=%.3f ms | speedup=%.2fx\n",
                    ms_sc, ms_ne, ms_sc / ms_ne);
    }

    /* Live GB10 AudioCublasLt (dlopen libcublasLt.so) BF16-TC vs k_a_linear_f32 parity & ABBA */
    AudioCublasLt lt;
    lt.init();
    W18H_CHECK(lt.ok, "AudioCublasLt failed to dlopen libcublasLt.so on GB10!");

    struct AudioShape { uint32_t M, N, K, act; float rsc; bool has_bias; };
    const AudioShape ashapes[] = {
        { 137u,  320u,  256u, 1u, 0.0f, true  },
        { 137u,  320u,  256u, 0u, 0.5f, false },
        { 125u, 1024u, 1024u, 0u, 1.0f, false },
    };
    double worst_lt_rel = 0.0;
    for (const auto& s : ashapes) {
        std::vector<float> h_w(static_cast<size_t>(s.N) * s.K);
        std::vector<float> h_x(static_cast<size_t>(s.M) * s.K);
        std::vector<float> h_b(s.N, 0.0f);
        std::vector<float> h_y0(static_cast<size_t>(s.M) * s.N, 0.0f);
        for (float& v : h_w)  v = rng.next_normal() * (1.0f / std::sqrt(static_cast<float>(s.K)));
        for (float& v : h_x)  v = rng.next_normal() * 0.5f;
        for (float& v : h_b)  v = s.has_bias ? (rng.next_normal() * 0.1f) : 0.0f;
        for (float& v : h_y0) v = (s.rsc > 0.0f) ? (rng.next_normal() * 0.3f) : 0.0f;

        float *d_w = nullptr, *d_x = nullptr, *d_b = nullptr, *d_y_sc = nullptr, *d_y_lt = nullptr;
        __nv_bfloat16 *d_w_bf16 = nullptr, *d_x_bf16 = nullptr;
        W18H_CUDA(cudaMalloc(&d_w,      h_w.size() * 4));
        W18H_CUDA(cudaMalloc(&d_x,      h_x.size() * 4));
        W18H_CUDA(cudaMalloc(&d_b,      h_b.size() * 4));
        W18H_CUDA(cudaMalloc(&d_y_sc,   h_y0.size() * 4));
        W18H_CUDA(cudaMalloc(&d_y_lt,   h_y0.size() * 4));
        W18H_CUDA(cudaMalloc(&d_w_bf16, h_w.size() * 2));
        W18H_CUDA(cudaMalloc(&d_x_bf16, h_x.size() * 2));
        W18H_CUDA(cudaMemcpy(d_w,    h_w.data(),  h_w.size() * 4,  cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_x,    h_x.data(),  h_x.size() * 4,  cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_b,    h_b.data(),  h_b.size() * 4,  cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_y_sc, h_y0.data(), h_y0.size() * 4, cudaMemcpyHostToDevice));
        W18H_CUDA(cudaMemcpy(d_y_lt, h_y0.data(), h_y0.size() * 4, cudaMemcpyHostToDevice));

        /* Scalar k_a_linear_f32 reference */
        W18H_CUDA(be_launch_pdl(nullptr, dim3((s.N + 3u) / 4u, (s.M + 7u) / 8u, 1u), dim3(128u), 0, true,
                                k_a_linear_f32, static_cast<const float*>(d_w),
                                s.has_bias ? static_cast<const float*>(d_b) : static_cast<const float*>(nullptr),
                                static_cast<const float*>(d_x), d_y_sc, s.M, s.N, s.K, s.act, s.rsc));

        /* cuBLASLt BF16-TC path */
        const size_t wn4 = (h_w.size() + 3ULL) >> 2u;
        const size_t xn4 = (h_x.size() + 3ULL) >> 2u;
        W18H_CUDA(be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((wn4 + 255ULL) / 256ULL)), dim3(256u), 0, true,
                                k_a_f32_to_bf16, static_cast<const float*>(d_w), d_w_bf16, h_w.size()));
        W18H_CUDA(be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((xn4 + 255ULL) / 256ULL)), dim3(256u), 0, true,
                                k_a_f32_to_bf16, static_cast<const float*>(d_x), d_x_bf16, h_x.size()));
        const float alpha = (s.rsc > 0.0f) ? s.rsc : 1.0f;
        const float beta  = (s.rsc > 0.0f) ? 1.0f : 0.0f;
        W18H_CHECK(lt.matmul_bf16_f32(d_w_bf16, d_x_bf16, d_y_lt, s.M, s.N, s.K, alpha, beta, nullptr),
                   "AudioCublasLt matmul_bf16_f32 failed on M=%u N=%u K=%u", s.M, s.N, s.K);
        if (s.has_bias || s.act != 0u) {
            const size_t work = (h_y0.size()) >> 2u;
            W18H_CUDA(be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0, true,
                                    k_a_bias_silu_f32, d_y_lt,
                                    s.has_bias ? static_cast<const float*>(d_b) : static_cast<const float*>(nullptr),
                                    s.M, s.N, s.act));
        }
        W18H_CUDA(cudaDeviceSynchronize());

        std::vector<float> y_sc(h_y0.size()), y_lt(h_y0.size());
        W18H_CUDA(cudaMemcpy(y_sc.data(), d_y_sc, y_sc.size() * 4, cudaMemcpyDeviceToHost));
        W18H_CUDA(cudaMemcpy(y_lt.data(), d_y_lt, y_lt.size() * 4, cudaMemcpyDeviceToHost));

        double err_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < y_sc.size(); ++i) {
            W18H_CHECK(std::isfinite(y_lt[i]), "AudioCublasLt NaN/Inf at %zu", i);
            const double df = static_cast<double>(y_lt[i]) - static_cast<double>(y_sc[i]);
            err_sq += df * df;
            ref_sq += static_cast<double>(y_sc[i]) * static_cast<double>(y_sc[i]);
        }
        const double rms_rel = std::sqrt(err_sq / std::max(1e-12, ref_sq));
        worst_lt_rel = std::max(worst_lt_rel, rms_rel);
        W18H_CHECK(rms_rel < 5e-3, "AudioCublasLt BF16-TC mismatch M=%u N=%u K=%u: rms_rel=%.3e",
                   s.M, s.N, s.K, rms_rel);
        std::printf("  PASS parakeet_cublaslt M=%3u N=%4u K=%4u act=%u rsc=%.1f | bf16_rms_rel=%.3e\n",
                    s.M, s.N, s.K, s.act, s.rsc, rms_rel);

        cudaFree(d_w); cudaFree(d_x); cudaFree(d_b); cudaFree(d_y_sc); cudaFree(d_y_lt);
        cudaFree(d_w_bf16); cudaFree(d_x_bf16);
    }

    /* Palindromic ABBA: Parakeet-TDT 0.6B Conformer FFN1 (M x 4096 x 1024) at 10s (M=125) & 30s (M=375) */
    struct AudioBench { const char* name; uint32_t M, N, K; };
    const AudioBench abenches[] = {
        { "Parakeet_10s_FFN1_125x4096x1024", 125u, 4096u, 1024u },
        { "Parakeet_30s_FFN1_375x4096x1024", 375u, 4096u, 1024u },
    };
    for (const auto& b : abenches) {
        float *d_w = nullptr, *d_x = nullptr, *d_y = nullptr;
        __nv_bfloat16 *d_w_bf16 = nullptr, *d_x_bf16 = nullptr;
        W18H_CUDA(cudaMalloc(&d_w,      static_cast<size_t>(b.N) * b.K * 4));
        W18H_CUDA(cudaMalloc(&d_x,      static_cast<size_t>(b.M) * b.K * 4));
        W18H_CUDA(cudaMalloc(&d_y,      static_cast<size_t>(b.M) * b.N * 4));
        W18H_CUDA(cudaMalloc(&d_w_bf16, static_cast<size_t>(b.N) * b.K * 2));
        W18H_CUDA(cudaMalloc(&d_x_bf16, static_cast<size_t>(b.M) * b.K * 2));
        W18H_CUDA(cudaMemset(d_w, 0, static_cast<size_t>(b.N) * b.K * 4));
        W18H_CUDA(cudaMemset(d_x, 0, static_cast<size_t>(b.M) * b.K * 4));
        W18H_CUDA(cudaMemset(d_w_bf16, 0, static_cast<size_t>(b.N) * b.K * 2));
        const size_t xn4 = (static_cast<size_t>(b.M) * b.K) >> 2u;
        const size_t yn4 = (static_cast<size_t>(b.M) * b.N) >> 2u;
        double ms_sc = 0.0, ms_lt = 0.0;
        bench_abba(
            [&]() {
                be_launch_pdl(nullptr, dim3((b.N + 3u) / 4u, (b.M + 7u) / 8u, 1u), dim3(128u), 0, true,
                              k_a_linear_f32, static_cast<const float*>(d_w),
                              static_cast<const float*>(nullptr), static_cast<const float*>(d_x),
                              d_y, b.M, b.N, b.K, 1u, 0.0f);
            },
            [&]() {
                be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((xn4 + 255ULL) / 256ULL)), dim3(256u), 0, true,
                              k_a_f32_to_bf16, static_cast<const float*>(d_x), d_x_bf16,
                              static_cast<size_t>(b.M) * b.K);
                lt.matmul_bf16_f32(d_w_bf16, d_x_bf16, d_y, b.M, b.N, b.K, 1.0f, 0.0f, nullptr);
                be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((yn4 + 255ULL) / 256ULL)), dim3(256u), 0, true,
                              k_a_bias_silu_f32, d_y, static_cast<const float*>(nullptr), b.M, b.N, 1u);
            },
            5, 5, ms_sc, ms_lt);
        const double tf = (2.0 * b.M * b.N * b.K) / (ms_lt * 1e9);
        std::printf("  ABBA %-30s | scalar=%.3f ms | cublasLt_bf16=%.3f ms | speedup=%.2fx | tc_TF=%.2f\n",
                    b.name, ms_sc, ms_lt, ms_sc / ms_lt, tf);
        W18H_CHECK(ms_sc / ms_lt > 3.0, "Expected >3x Parakeet cuBLASLt speedup on %s", b.name);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_w_bf16); cudaFree(d_x_bf16);
    }
    std::printf("  SUMMARY Suite 4: PASS (worst_neon_err=%.3e worst_lt_rel=%.3e)\n", worst_err, worst_lt_rel);
}

} /* namespace */

int main() {
    cudaDeviceProp prop{};
    W18H_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave 18H Live GB10 Verification Suite | GPU=%s (sm_%d%d, SMs=%d)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    run_suite1_diffusion_tc_flash_sdpa();
    run_suite2_gdn_wy64_tc();
    run_suite3_iq4_xs_dp4a();
    run_suite4_parakeet_neon();
    std::printf("\nALL WAVE 18H LIVE VERIFICATION SUITES PASSED!\n");
    return 0;
}
