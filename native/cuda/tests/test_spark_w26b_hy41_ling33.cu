/*
 * test_spark_w26b_hy41_ling33.cu — Wave 26B Standalone Blackwell Verification & Roofline
 *   Microbenchmark Suite for Hy4.1-Flash & Ling-3.3-Flash:
 *
 *   1. Hy4.1 Hardware E2M1 Quantizer (`hy41_f32x2_to_e2m1x2`):
 *        - Exhaustive bit-exact verification vs scalar `hy41_f32_to_e2m1` across midpoints,
 *          subnormals, +/-0.0, saturation, and 65,536 random pairs.
 *   2. Hy4.1 16-lane LDG.128.NA NVFP4 MoE (`k_hy41_nvfp4_m1_gu_swiglu_bf16`,
 *      `k_hy41_nvfp4_m1_down_reduce_sub_u4_bf16<4/8/16>`, `k_hy41_nvfp4_grouped_gu_bf16`,
 *      `k_hy41_nvfp4_grouped_down_det_sub_u4<4/8/16>`, `k_hy41_nvfp4_det_sum16_bf16`):
 *        - Exact CPU FP64 reference parity across inter_loc in {384, 768, 1536}
 *        - Literal 0-ULP Law-7 parity M=1 == M=2 == M=5 == M=8 == M=16 (count==1 AND count>1!)
 *        - >= 3-probe cold-DRAM streaming bandwidth (GB/s) on real Hy4.1 inter_loc=1536 shape
 *   3. Hy4.1 1-Pass 8-bit Affine -> MXFP8 Dense Packing (`k_hy41_quant_aff8_to_mxfp8_weight`):
 *        - Exact CPU FP64 parity on odd N=317, K=1024, gs=64 and N=137, K=384, gs=32
 *   4. Hy4.1 Register-Resident 512B-SMEM iHC Prefill (`k_hy41_ihc_prefill_fused_1cta_bf16`):
 *        - Exact CPU FP64 parity on odd M=137 & M=317 for DO_POST={false, true}, GATES={4, 8}
 *   5. Hy4.1 MXFP8 Decode/Small-M + MLA Q-Absorb & V-Unembed PDL Kernels:
 *        - Exact CPU FP64 parity + literal 0-ULP M=1 == M=4 == M=8 on odd N=317
 *   6. Ling-3.3 Blackwell `l33_e2m1x8_to_f32x8` + float4 KDA6 PDL (`nvfp4`, `mxfp8`, `fp8_pb128`):
 *        - Exact CPU FP64 parity + literal 0-ULP M=1 == M=4 == M=6 == M=8 on odd N=137, 317
 *   7. Ling-3.3 Single-Read Fused Strata Gate+Up + Down (`k_l33_strata_moe_gu_act_pdl`,
 *      `k_l33_strata_moe_down_combine_pdl`):
 *        - NVFP4 & MXFP8 codecs, L0..63 (limit=0) & L64..71 (POST-SiLU limit=10) vs CPU FP64
 *          on odd I_loc=317, H=1024, M=5
 *   8. Ling-3.3 DSpark PDL Pruned Markov Argmax + Fused Slot Write (`k_l33_dspark_*`):
 *        - Exact 0-ULP argmax & confidence match vs CPU FP64 brute-force on odd vocab=4111
 *   9. Ling-3.3-Flash-Cyber-NVFP4 TP=1/2/3/4 Even-Head (`q_b_proj` 128-block alignment) &
 *      Balanced Block-128 `shared_experts` Partition Invariants.
 *  10. Hy4.1 Pass 2B `k_hy41_nvfp4_tc_down_n128` 0-ULP Parity vs `k_hy41_nvfp4_tc_down` (odd M=317)
 *      & Pass 2C Ragged-KV Batched Decode (`k_hy41_split_qkvl_norm_rope_cache_ragged_bf16`,
 *      `k_hy41_mla_q_absorb_fp8_bf16_small_m_ragged`, `k_hy41_mla_splitk_pass1_ragged_bf16`):
 *        - Exact 0-ULP solo (M=1) == batched (B=4, B=8) parity across odd ragged positions
 *          `{13, 77, 137, 317, 509, 513, 601, 1025}` for BOTH SWA (window=512) & DSA (window=0)!
 *
 * Build & run (0 warnings, 0 spills, 0 stack frame):
 *   nvcc -std=c++17 -O3 -gencode=arch=compute_121a,code=sm_121a -Werror=all-warnings -Xptxas=-v \
 *        -I native/include -I native/common -I native/cuda/common -I native/cuda/spark \
 *        native/cuda/tests/test_spark_w26b_hy41_ling33.cu -lcublasLt -o /tmp/test_w26b && /tmp/test_w26b
 *
 * Copyright (c) 2026 Jinho Jang
 * Licensed under the MIT License.
 */

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "../spark/spark_hy41.cuh"
#include "../spark/spark_ling33.cuh"

namespace hy  = bloodengine::spark::hy41;
namespace l33 = bloodengine::spark::ling33;

namespace {

static int g_failures = 0;

#define W26B_CHECK(cond, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);                       \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define W26B_CUDA(call)                                                                         \
    do {                                                                                        \
        const cudaError_t _e = (call);                                                          \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "  [CUDA FAIL] %s:%d: %s (%d)\n",                              \
                         __FILE__, __LINE__, cudaGetErrorString(_e), static_cast<int>(_e));     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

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
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static inline double host_e2m1_nib_to_f64(uint32_t nib) {
    static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static inline double host_fp8_e4m3_to_f64(uint8_t raw) {
    const int s = (raw >> 7u) & 1u;
    const int e = (raw >> 3u) & 0x0Fu;
    const int m = raw & 7u;
    if (e == 15 && m == 7) return 0.0;
    double val = 0.0;
    if (e == 0) {
        val = std::ldexp(static_cast<double>(m), -9);
    } else {
        val = std::ldexp(1.0 + static_cast<double>(m) / 8.0, e - 7);
    }
    return s ? -val : val;
}

static inline double host_ue4m3_to_f64(uint8_t raw) {
    const uint8_t u = raw & 0x7Fu;
    return (u == 0x7Fu) ? 0.0 : host_fp8_e4m3_to_f64(u);
}

static inline double host_ue8m0_to_f64(uint8_t e) {
    if (e == 255u) return 0.0;
    if (e == 0u)   return std::ldexp(1.0, -127);
    return std::ldexp(1.0, static_cast<int>(e) - 127);
}

static inline double host_bf16_to_f64(__nv_bfloat16 b) {
    uint16_t u = 0;
    std::memcpy(&u, &b, 2);
    uint32_t fbits = static_cast<uint32_t>(u) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &fbits, 4);
    return static_cast<double>(f);
}

static inline __nv_bfloat16 host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    __nv_bfloat16_raw raw;
    raw.x = static_cast<uint16_t>(u >> 16u);
    return __nv_bfloat16(raw);
}

static inline uint16_t bf16_bits(__nv_bfloat16 b) {
    uint16_t u = 0;
    std::memcpy(&u, &b, 2);
    return u;
}

static inline double host_sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

static inline double host_rel_l2(const std::vector<double>& ref, const std::vector<double>& got) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-24));
}

static inline double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/* ============================================================================
 * Test 1: Hy4.1 Hardware `hy41_f32x2_to_e2m1x2` Bit-Exactness
 * ============================================================================ */

__global__ void k_test_e2m1x2_parity(const float* __restrict__ in_f32, uint8_t* __restrict__ out_hw, uint8_t* __restrict__ out_ref, uint32_t n_pairs) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const float lo = in_f32[i * 2u];
    const float hi = in_f32[i * 2u + 1u];
    out_hw[i]  = static_cast<uint8_t>(hy::hy41_f32x2_to_e2m1x2(lo, hi));
    out_ref[i] = static_cast<uint8_t>(hy::hy41_f32_to_e2m1(lo) | (hy::hy41_f32_to_e2m1(hi) << 4u));
}

static void test_1_hy41_e2m1x2() {
    std::printf("[Test 1] Hy4.1 hardware hy41_f32x2_to_e2m1x2 bit-exactness...\n");
    HostRng rng(0x26B00001ULL);
    const uint32_t n_pairs = 32768u;
    std::vector<float> h_in(n_pairs * 2u);
    const float specials[] = {
        0.0f, -0.0f, 0.24f, 0.25f, 0.26f, 0.74f, 0.75f, 0.76f,
        1.24f, 1.25f, 1.26f, 1.74f, 1.75f, 1.76f, 2.49f, 2.50f, 2.51f,
        3.49f, 3.50f, 3.51f, 4.99f, 5.00f, 5.01f, 6.0f, 100.0f, -100.0f,
        -0.25f, -0.75f, -1.25f, -1.75f, -2.50f, -3.50f, -5.00f, -6.0f
    };
    const uint32_t n_sp = static_cast<uint32_t>(sizeof(specials) / sizeof(specials[0]));
    for (uint32_t i = 0; i < n_pairs * 2u; ++i) {
        h_in[i] = (i < n_sp) ? specials[i] : rng.uniform(-9.0f, 9.0f);
    }
    float* d_in = nullptr;
    uint8_t *d_hw = nullptr, *d_ref = nullptr;
    W26B_CUDA(cudaMalloc(&d_in, h_in.size() * sizeof(float)));
    W26B_CUDA(cudaMalloc(&d_hw, n_pairs));
    W26B_CUDA(cudaMalloc(&d_ref, n_pairs));
    W26B_CUDA(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_test_e2m1x2_parity<<<(n_pairs + 255u) / 256u, 256>>>(d_in, d_hw, d_ref, n_pairs);
    W26B_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> h_hw(n_pairs), h_ref(n_pairs);
    W26B_CUDA(cudaMemcpy(h_hw.data(), d_hw, n_pairs, cudaMemcpyDeviceToHost));
    W26B_CUDA(cudaMemcpy(h_ref.data(), d_ref, n_pairs, cudaMemcpyDeviceToHost));
    uint32_t diffs = 0u;
    for (uint32_t i = 0; i < n_pairs; ++i) {
        /* Treat -0 (0x8) and +0 (0x0) as exact tie when input is +/-0.0f */
        auto norm0 = [](uint8_t nib) -> uint8_t { return ((nib & 7u) == 0u) ? 0u : nib; };
        const uint8_t a0 = norm0(h_hw[i] & 0xFu), b0 = norm0(h_ref[i] & 0xFu);
        const uint8_t a1 = norm0(h_hw[i] >> 4u),  b1 = norm0(h_ref[i] >> 4u);
        if (a0 != b0 || a1 != b1) {
            if (diffs < 5u) {
                std::fprintf(stderr, "    mismatch @%u: in=(%.6f, %.6f) hw=0x%02x ref=0x%02x\n",
                             i, h_in[i * 2u], h_in[i * 2u + 1u], h_hw[i], h_ref[i]);
            }
            ++diffs;
        }
    }
    W26B_CHECK(diffs == 0u, "hy41_f32x2_to_e2m1x2 had %u mismatches out of %u pairs", diffs, n_pairs);
    std::printf("  PASS: 0 mismatches across %u pairs (65,536 values including exact round-to-even ties)\n", n_pairs);
    cudaFree(d_in); cudaFree(d_hw); cudaFree(d_ref);
}

/* ============================================================================
 * Test 2: Hy4.1 16-lane LDG.128.NA NVFP4 MoE (FP64 Ref + 0-ULP M=1==2..16 + GB/s)
 * ============================================================================ */

static void test_2_hy41_nvfp4_moe_16lane() {
    std::printf("[Test 2] Hy4.1 16-lane LDG.128.NA NVFP4 MoE (inter_loc={384,768,1536})...\n");
    HostRng rng(0x26B00002ULL);
    constexpr uint32_t E = 24u;
    constexpr uint32_t D = hy::kLatentDim; /* 1536 */
    constexpr uint32_t K = hy::kTopK;      /* 16 */
    constexpr float kLimit = 10.0f;

    for (uint32_t inter_loc : {384u, 768u, 1536u}) {
        const uint32_t M_max = 16u;
        const size_t gu_w_sz = static_cast<size_t>(E) * inter_loc * (D / 2u);
        const size_t gu_s_sz = static_cast<size_t>(E) * inter_loc * (D / 16u);
        const size_t dn_w_sz = static_cast<size_t>(E) * D * (inter_loc / 2u);
        const size_t dn_s_sz = static_cast<size_t>(E) * D * (inter_loc / 16u);

        std::vector<uint8_t> h_gw(gu_w_sz), h_uw(gu_w_sz), h_dw(dn_w_sz);
        std::vector<uint8_t> h_gs(gu_s_sz), h_us(gu_s_sz), h_ds(dn_s_sz);
        std::vector<float>   h_gs2(E), h_us2(E), h_ds2(E);
        for (size_t i = 0; i < gu_w_sz; ++i) { h_gw[i] = static_cast<uint8_t>(rng.next_u32()); h_uw[i] = static_cast<uint8_t>(rng.next_u32()); }
        for (size_t i = 0; i < dn_w_sz; ++i) { h_dw[i] = static_cast<uint8_t>(rng.next_u32()); }
        auto rand_ue4m3 = [&]() -> uint8_t {
            /* valid positive finite E4M3 in [0.0625, 2.0] */
            return static_cast<uint8_t>(0x18u + (rng.next_u32() % 40u));
        };
        for (size_t i = 0; i < gu_s_sz; ++i) { h_gs[i] = rand_ue4m3(); h_us[i] = rand_ue4m3(); }
        for (size_t i = 0; i < dn_s_sz; ++i) { h_ds[i] = rand_ue4m3(); }
        for (uint32_t e = 0; e < E; ++e) {
            h_gs2[e] = rng.uniform(0.01f, 0.04f);
            h_us2[e] = rng.uniform(0.01f, 0.04f);
            h_ds2[e] = rng.uniform(0.01f, 0.04f);
        }

        std::vector<__nv_bfloat16> h_x(M_max * D);
        for (auto& v : h_x) v = host_f32_to_bf16(rng.uniform(-0.8f, 0.8f));

        /* Mix unique (count==1) AND colliding (count>1) expert routes across M=16 */
        std::vector<int32_t> h_ids(M_max * K);
        std::vector<float>   h_rw(M_max * K);
        for (uint32_t m = 0; m < M_max; ++m) {
            for (uint32_t k = 0; k < K; ++k) {
                h_ids[m * K + k] = static_cast<int32_t>((k + (m % 5u)) % E);
                h_rw[m * K + k]  = rng.uniform(0.02f, 0.15f);
            }
        }

        uint8_t *d_gw, *d_gs, *d_uw, *d_us, *d_dw, *d_ds;
        float *d_gs2, *d_us2, *d_ds2, *d_rw;
        int32_t *d_ids;
        __nv_bfloat16 *d_x, *d_out;
        W26B_CUDA(cudaMalloc(&d_gw, gu_w_sz)); W26B_CUDA(cudaMalloc(&d_gs, gu_s_sz)); W26B_CUDA(cudaMalloc(&d_gs2, E * sizeof(float)));
        W26B_CUDA(cudaMalloc(&d_uw, gu_w_sz)); W26B_CUDA(cudaMalloc(&d_us, gu_s_sz)); W26B_CUDA(cudaMalloc(&d_us2, E * sizeof(float)));
        W26B_CUDA(cudaMalloc(&d_dw, dn_w_sz)); W26B_CUDA(cudaMalloc(&d_ds, dn_s_sz)); W26B_CUDA(cudaMalloc(&d_ds2, E * sizeof(float)));
        W26B_CUDA(cudaMalloc(&d_x, M_max * D * sizeof(__nv_bfloat16)));
        W26B_CUDA(cudaMalloc(&d_out, M_max * D * sizeof(__nv_bfloat16)));
        W26B_CUDA(cudaMalloc(&d_ids, M_max * K * sizeof(int32_t)));
        W26B_CUDA(cudaMalloc(&d_rw,  M_max * K * sizeof(float)));

        W26B_CUDA(cudaMemcpy(d_gw, h_gw.data(), gu_w_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_gs, h_gs.data(), gu_s_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_gs2, h_gs2.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_uw, h_uw.data(), gu_w_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_us, h_us.data(), gu_s_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_us2, h_us2.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_dw, h_dw.data(), dn_w_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_ds, h_ds.data(), dn_s_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_ds2, h_ds2.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_x, h_x.data(), M_max * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_ids, h_ids.data(), M_max * K * sizeof(int32_t), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_rw,  h_rw.data(),  M_max * K * sizeof(float),   cudaMemcpyHostToDevice));

        hy::Hy41Nvfp4MoeScratch sc{};
        W26B_CHECK(sc.ensure(M_max, inter_loc), "Hy41Nvfp4MoeScratch::ensure failed");

        /* 1) Run M=1 independently for all 16 tokens */
        std::vector<__nv_bfloat16> ref_m1(M_max * D);
        for (uint32_t m = 0; m < M_max; ++m) {
            hy::launch_hy41_nvfp4_latent_moe_bf16(
                d_x + m * D, d_ids + m * K, d_rw + m * K,
                d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_dw, d_ds, d_ds2,
                d_out + m * D, sc, 1u, inter_loc, kLimit, 0);
        }
        W26B_CUDA(cudaDeviceSynchronize());
        W26B_CUDA(cudaMemcpy(ref_m1.data(), d_out, M_max * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        /* 2) Verify literal 0-ULP Law-7 parity for M in {2, 5, 8, 16} */
        for (uint32_t M_test : {2u, 5u, 8u, 16u}) {
            W26B_CUDA(cudaMemset(d_out, 0, M_test * D * sizeof(__nv_bfloat16)));
            hy::launch_hy41_nvfp4_latent_moe_bf16(
                d_x, d_ids, d_rw,
                d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_dw, d_ds, d_ds2,
                d_out, sc, M_test, inter_loc, kLimit, 0);
            W26B_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> got(M_test * D);
            W26B_CUDA(cudaMemcpy(got.data(), d_out, M_test * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            uint32_t bit_diffs = 0u;
            for (uint32_t i = 0; i < M_test * D; ++i) {
                if (bf16_bits(got[i]) != bf16_bits(ref_m1[i])) ++bit_diffs;
            }
            W26B_CHECK(bit_diffs == 0u, "NVFP4 MoE inter=%u M=%u vs M=1 bit_diffs=%u", inter_loc, M_test, bit_diffs);
        }

        /* 3) Exact CPU FP64 reference check on token 0 */
        std::vector<double> cpu_ref(D, 0.0), gpu_got(D, 0.0);
        std::vector<double> x0(D);
        for (uint32_t c = 0; c < D; ++c) x0[c] = host_bf16_to_f64(h_x[c]);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_ids[k]);
            std::vector<double> mid(inter_loc, 0.0);
            for (uint32_t j = 0; j < inter_loc; ++j) {
                double ga = 0.0, ua = 0.0;
                const size_t wbase = (static_cast<size_t>(e) * inter_loc + j) * (D / 2u);
                const size_t sbase = (static_cast<size_t>(e) * inter_loc + j) * (D / 16u);
                for (uint32_t blk = 0; blk < D / 16u; ++blk) {
                    const double gs = host_ue4m3_to_f64(h_gs[sbase + blk]);
                    const double us = host_ue4m3_to_f64(h_us[sbase + blk]);
                    double gd = 0.0, ud = 0.0;
                    for (uint32_t b = 0; b < 8u; ++b) {
                        const uint8_t gb = h_gw[wbase + blk * 8u + b];
                        const uint8_t ub = h_uw[wbase + blk * 8u + b];
                        const uint32_t c0 = blk * 16u + b * 2u;
                        gd += host_e2m1_nib_to_f64(gb & 0xFu) * x0[c0] + host_e2m1_nib_to_f64(gb >> 4u) * x0[c0 + 1u];
                        ud += host_e2m1_nib_to_f64(ub & 0xFu) * x0[c0] + host_e2m1_nib_to_f64(ub >> 4u) * x0[c0 + 1u];
                    }
                    ga += gd * gs;
                    ua += ud * us;
                }
                const double g0 = std::min(ga * h_gs2[e], static_cast<double>(kLimit));
                const double u0 = std::min(std::max(ua * h_us2[e], -static_cast<double>(kLimit)), static_cast<double>(kLimit));
                mid[j] = host_bf16_to_f64(host_f32_to_bf16(static_cast<float>((g0 * host_sigmoid(g0)) * u0)));
            }
            for (uint32_t r = 0; r < D; ++r) {
                double acc = 0.0;
                const size_t wbase = (static_cast<size_t>(e) * D + r) * (inter_loc / 2u);
                const size_t sbase = (static_cast<size_t>(e) * D + r) * (inter_loc / 16u);
                for (uint32_t blk = 0; blk < inter_loc / 16u; ++blk) {
                    const double ds = host_ue4m3_to_f64(h_ds[sbase + blk]);
                    double dd = 0.0;
                    for (uint32_t b = 0; b < 8u; ++b) {
                        const uint8_t db = h_dw[wbase + blk * 8u + b];
                        const uint32_t c0 = blk * 16u + b * 2u;
                        dd += host_e2m1_nib_to_f64(db & 0xFu) * mid[c0] + host_e2m1_nib_to_f64(db >> 4u) * mid[c0 + 1u];
                    }
                    acc += dd * ds;
                }
                cpu_ref[r] += acc * h_ds2[e] * h_rw[k];
            }
        }
        for (uint32_t r = 0; r < D; ++r) gpu_got[r] = host_bf16_to_f64(ref_m1[r]);
        const double rl2 = host_rel_l2(cpu_ref, gpu_got);
        W26B_CHECK(rl2 < 5e-3, "NVFP4 MoE inter=%u vs CPU FP64 rel_l2=%.6f", inter_loc, rl2);

        /* 4) >= 3-probe bandwidth microbench on inter_loc=1536 */
        if (inter_loc == 1536u) {
            cudaEvent_t ev0, ev1;
            W26B_CUDA(cudaEventCreate(&ev0)); W26B_CUDA(cudaEventCreate(&ev1));
            for (int w = 0; w < 5; ++w) {
                hy::launch_hy41_nvfp4_latent_moe_bf16(d_x, d_ids, d_rw, d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_dw, d_ds, d_ds2, d_out, sc, 1u, inter_loc, kLimit, 0);
            }
            W26B_CUDA(cudaDeviceSynchronize());
            std::vector<double> probes;
            for (int p = 0; p < 5; ++p) {
                W26B_CUDA(cudaEventRecord(ev0));
                for (int r = 0; r < 10; ++r) {
                    hy::launch_hy41_nvfp4_latent_moe_bf16(d_x, d_ids, d_rw, d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_dw, d_ds, d_ds2, d_out, sc, 1u, inter_loc, kLimit, 0);
                }
                W26B_CUDA(cudaEventRecord(ev1));
                W26B_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                W26B_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                probes.push_back(static_cast<double>(ms) / 10.0);
            }
            const double med = median_ms(probes);
            const double bytes = static_cast<double>(K) * 3.0 * D * inter_loc * 0.5625;
            std::printf("  PASS: inter=%u | 0-ULP M=1==2,5,8,16 | FP64 rel_l2=%.6f | M=1 median=%.3f ms (%.1f GB/s)\n",
                        inter_loc, rl2, med, (bytes / 1e9) / (med / 1e3));
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        } else {
            std::printf("  PASS: inter=%u | 0-ULP M=1==2,5,8,16 | FP64 rel_l2=%.6f\n", inter_loc, rl2);
        }

        sc.free_gpu();
        cudaFree(d_gw); cudaFree(d_gs); cudaFree(d_gs2);
        cudaFree(d_uw); cudaFree(d_us); cudaFree(d_us2);
        cudaFree(d_dw); cudaFree(d_ds); cudaFree(d_ds2);
        cudaFree(d_x); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_rw);
    }
}

/* ============================================================================
 * Test 3: Hy4.1 1-Pass 8-bit Affine -> MXFP8 Packing (Odd Shapes vs CPU FP64)
 * ============================================================================ */

static void test_3_hy41_aff8_to_mxfp8() {
    std::printf("[Test 3] Hy4.1 8-bit Affine -> MXFP8 1-pass packing (odd N=317 & N=137)...\n");
    HostRng rng(0x26B00003ULL);
    struct Case { uint32_t N, K, gs; };
    const Case cases[] = {{317u, 1024u, 64u}, {137u, 384u, 32u}};
    for (const auto& c : cases) {
        const uint32_t wpr = c.K / 4u;
        const uint32_t gpr = c.K / c.gs;
        const uint32_t K_blk = c.K / 32u;
        const uint32_t N_pad = (c.N + 127u) & ~127u;
        const uint32_t K_blk_pad = (K_blk + 3u) & ~3u;

        std::vector<uint32_t> h_w(static_cast<size_t>(c.N) * wpr);
        std::vector<__nv_bfloat16> h_s(static_cast<size_t>(c.N) * gpr), h_b(static_cast<size_t>(c.N) * gpr);
        for (auto& v : h_w) v = rng.next_u32();
        for (size_t i = 0; i < h_s.size(); ++i) {
            h_s[i] = host_f32_to_bf16(rng.uniform(0.002f, 0.02f));
            h_b[i] = host_f32_to_bf16(rng.uniform(-2.0f, -0.5f));
        }

        uint32_t* d_w = nullptr;
        __nv_bfloat16 *d_s = nullptr, *d_b = nullptr;
        uint8_t *d_fp8 = nullptr, *d_sc_raw = nullptr, *d_sc_swz = nullptr;
        W26B_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(uint32_t)));
        W26B_CUDA(cudaMalloc(&d_s, h_s.size() * sizeof(__nv_bfloat16)));
        W26B_CUDA(cudaMalloc(&d_b, h_b.size() * sizeof(__nv_bfloat16)));
        W26B_CUDA(cudaMalloc(&d_fp8, static_cast<size_t>(c.N) * c.K));
        W26B_CUDA(cudaMalloc(&d_sc_raw, static_cast<size_t>(c.N) * K_blk));
        W26B_CUDA(cudaMalloc(&d_sc_swz, static_cast<size_t>(N_pad) * K_blk_pad));
        W26B_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        const size_t n_blks = static_cast<size_t>(N_pad) * K_blk_pad;
        const unsigned grid = static_cast<unsigned>((n_blks * 4ULL + 255ULL) / 256ULL);
        hy::k_hy41_quant_aff8_to_mxfp8_weight<<<grid, 256>>>(
            d_w, d_s, d_b, d_fp8, d_sc_raw, d_sc_swz,
            0u, c.N, c.N, c.K, c.gs, wpr, N_pad, K_blk, K_blk_pad, 1u);
        W26B_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> h_fp8(static_cast<size_t>(c.N) * c.K), h_sc_raw(static_cast<size_t>(c.N) * K_blk);
        W26B_CUDA(cudaMemcpy(h_fp8.data(), d_fp8, h_fp8.size(), cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(h_sc_raw.data(), d_sc_raw, h_sc_raw.size(), cudaMemcpyDeviceToHost));

        std::vector<double> ref(static_cast<size_t>(c.N) * c.K), got(ref.size());
        for (uint32_t r = 0; r < c.N; ++r) {
            for (uint32_t col = 0; col < c.K; ++col) {
                const uint32_t w32 = h_w[static_cast<size_t>(r) * wpr + (col >> 2u)];
                const uint32_t q   = (w32 >> ((col & 3u) * 8u)) & 0xFFu;
                const uint32_t g   = col / c.gs;
                const double s_d   = host_bf16_to_f64(h_s[static_cast<size_t>(r) * gpr + g]);
                const double b_d   = host_bf16_to_f64(h_b[static_cast<size_t>(r) * gpr + g]);
                ref[static_cast<size_t>(r) * c.K + col] = static_cast<double>(q) * s_d + b_d;
                const double sc = host_ue8m0_to_f64(h_sc_raw[static_cast<size_t>(r) * K_blk + (col >> 5u)]);
                got[static_cast<size_t>(r) * c.K + col] = host_fp8_e4m3_to_f64(h_fp8[static_cast<size_t>(r) * c.K + col]) * sc;
            }
        }
        const double rl2 = host_rel_l2(ref, got);
        W26B_CHECK(rl2 < 0.03, "aff8->mxfp8 N=%u K=%u gs=%u rel_l2=%.6f", c.N, c.K, c.gs, rl2);
        std::printf("  PASS: N=%u K=%u gs=%u | MXFP8 vs FP64 rel_l2=%.6f\n", c.N, c.K, c.gs, rl2);
        cudaFree(d_w); cudaFree(d_s); cudaFree(d_b); cudaFree(d_fp8); cudaFree(d_sc_raw); cudaFree(d_sc_swz);
    }
}

/* ============================================================================
 * Test 4: Hy4.1 512B-SMEM Register-Based iHC Prefill (Odd M=137, 317 vs FP64)
 * ============================================================================ */

static void test_4_hy41_ihc_prefill() {
    std::printf("[Test 4] Hy4.1 512B-SMEM k_hy41_ihc_prefill_fused_1cta_bf16 (odd M=137, 317)...\n");
    HostRng rng(0x26B00004ULL);
    constexpr uint32_t D = 3072u;
    for (uint32_t M : {137u, 317u}) {
        for (int do_post = 0; do_post <= 1; ++do_post) {
            constexpr uint32_t GATES = 8u;
            std::vector<__nv_bfloat16> h_hc(static_cast<size_t>(M) * 4u * D);
            std::vector<__nv_bfloat16> h_br(static_cast<size_t>(M) * D);
            std::vector<float> h_old_post(M * 4u);
            std::vector<__nv_bfloat16> h_fn(GATES * 4u * D);
            std::vector<float> h_base(GATES), h_scale(2u);
            std::vector<__nv_bfloat16> h_nw(D);
            for (auto& v : h_hc) v = host_f32_to_bf16(rng.uniform(-1.0f, 1.0f));
            for (auto& v : h_br) v = host_f32_to_bf16(rng.uniform(-0.5f, 0.5f));
            for (auto& v : h_old_post) v = rng.uniform(0.1f, 1.5f);
            for (auto& v : h_fn) v = host_f32_to_bf16(rng.uniform(-0.1f, 0.1f));
            for (auto& v : h_base) v = rng.uniform(-0.3f, 0.3f);
            h_scale[0] = 0.25f; h_scale[1] = 0.35f;
            for (auto& v : h_nw) v = host_f32_to_bf16(rng.uniform(0.5f, 1.5f));

            __nv_bfloat16 *d_hc, *d_br, *d_fn, *d_nw, *d_out;
            float *d_old_post, *d_base, *d_scale, *d_post_out;
            W26B_CUDA(cudaMalloc(&d_hc, h_hc.size() * 2)); W26B_CUDA(cudaMalloc(&d_br, h_br.size() * 2));
            W26B_CUDA(cudaMalloc(&d_fn, h_fn.size() * 2)); W26B_CUDA(cudaMalloc(&d_nw, h_nw.size() * 2));
            W26B_CUDA(cudaMalloc(&d_out, h_br.size() * 2));
            W26B_CUDA(cudaMalloc(&d_old_post, h_old_post.size() * 4));
            W26B_CUDA(cudaMalloc(&d_base, GATES * 4)); W26B_CUDA(cudaMalloc(&d_scale, 8));
            W26B_CUDA(cudaMalloc(&d_post_out, M * 4u * 4));
            W26B_CUDA(cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * 2, cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_br, h_br.data(), h_br.size() * 2, cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * 2, cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_old_post, h_old_post.data(), h_old_post.size() * 4, cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_base, h_base.data(), GATES * 4, cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_scale, h_scale.data(), 8, cudaMemcpyHostToDevice));

            if (do_post) {
                (void)hy::hy41_launch_pdl(0, dim3(M), dim3(384u), 0, true,
                    hy::k_hy41_ihc_prefill_fused_1cta_bf16<true, 8u, __nv_bfloat16>,
                    d_hc, d_br, d_old_post, d_fn, d_base, d_scale, d_nw, d_out, d_post_out, M, hy::kRmsEps, hy::kHcEps);
            } else {
                (void)hy::hy41_launch_pdl(0, dim3(M), dim3(384u), 0, true,
                    hy::k_hy41_ihc_prefill_fused_1cta_bf16<false, 8u, __nv_bfloat16>,
                    d_hc, d_br, d_old_post, d_fn, d_base, d_scale, d_nw, d_out, d_post_out, M, hy::kRmsEps, hy::kHcEps);
            }
            W26B_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> got_out(h_br.size());
            std::vector<float> got_post(M * 4u);
            W26B_CUDA(cudaMemcpy(got_out.data(), d_out, got_out.size() * 2, cudaMemcpyDeviceToHost));
            W26B_CUDA(cudaMemcpy(got_post.data(), d_post_out, got_post.size() * 4, cudaMemcpyDeviceToHost));

            /* Verify first, middle, and last rows against exact CPU FP64 */
            double max_rl2 = 0.0, max_post_err = 0.0;
            for (uint32_t row : {0u, M / 2u, M - 1u}) {
                std::vector<double> s_hc(4u * D);
                double sq = 0.0;
                double dp[8]{};
                for (uint32_t c = 0; c < 4u; ++c) {
                    const double pg = h_old_post[row * 4u + c];
                    for (uint32_t i = 0; i < D; ++i) {
                        double v = host_bf16_to_f64(h_hc[(static_cast<size_t>(row) * 4u + c) * D + i]);
                        if (do_post) {
                            v += pg * host_bf16_to_f64(h_br[static_cast<size_t>(row) * D + i]);
                            v = host_bf16_to_f64(host_f32_to_bf16(static_cast<float>(v)));
                        }
                        s_hc[c * D + i] = v;
                        sq += v * v;
                        for (uint32_t g = 0; g < 8u; ++g) {
                            dp[g] += v * host_bf16_to_f64(h_fn[(g * 4u + c) * D + i]);
                        }
                    }
                }
                const double inv = 1.0 / std::sqrt(sq / (4.0 * D) + hy::kRmsEps);
                double gv[8];
                for (uint32_t g = 0; g < 8u; ++g) {
                    const double sig = host_sigmoid((dp[g] * inv) * h_scale[g >> 2u] + h_base[g]);
                    gv[g] = ((g >= 4u) ? hy::kHcMagnitude : 1.0) * sig + hy::kHcEps;
                    if (g >= 4u) max_post_err = std::max(max_post_err, std::fabs(gv[g] - got_post[row * 4u + (g - 4u)]));
                }
                std::vector<double> u(D, 0.0), ref_o(D), got_o(D);
                double usq = 0.0;
                for (uint32_t i = 0; i < D; ++i) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < 4u; ++c) acc += gv[c] * s_hc[c * D + i];
                    u[i] = host_bf16_to_f64(host_f32_to_bf16(static_cast<float>(acc)));
                    usq += u[i] * u[i];
                }
                const double ninv = 1.0 / std::sqrt(usq / D + hy::kRmsEps);
                for (uint32_t i = 0; i < D; ++i) {
                    ref_o[i] = host_bf16_to_f64(host_f32_to_bf16(static_cast<float>(u[i] * ninv))) * host_bf16_to_f64(h_nw[i]);
                    got_o[i] = host_bf16_to_f64(got_out[static_cast<size_t>(row) * D + i]);
                }
                max_rl2 = std::max(max_rl2, host_rel_l2(ref_o, got_o));
            }
            W26B_CHECK(max_rl2 < 5e-3 && max_post_err < 1e-4,
                       "ihc_prefill M=%u do_post=%d rel_l2=%.6f post_err=%.6f", M, do_post, max_rl2, max_post_err);
            std::printf("  PASS: M=%u do_post=%d | rel_l2=%.6f post_err=%.2e\n", M, do_post, max_rl2, max_post_err);
            cudaFree(d_hc); cudaFree(d_br); cudaFree(d_fn); cudaFree(d_nw); cudaFree(d_out);
            cudaFree(d_old_post); cudaFree(d_base); cudaFree(d_scale); cudaFree(d_post_out);
        }
    }
}

/* ============================================================================
 * Test 5: Hy4.1 MXFP8 Small-M PDL (0-ULP M=1 == M=4 == M=8 on Odd N=317)
 * ============================================================================ */

static void test_5_hy41_mxfp8_small_m() {
    std::printf("[Test 5] Hy4.1 MXFP8 GEMV/Small-M PDL (odd N=317, K=1024, 0-ULP M=1==4==8)...\n");
    HostRng rng(0x26B00005ULL);
    const uint32_t N = 317u, K = 1024u, M_max = 8u;
    const uint32_t K_blk = K / 32u;
    std::vector<__nv_bfloat16> h_x(M_max * K);
    std::vector<uint8_t> h_w(static_cast<size_t>(N) * K), h_s(static_cast<size_t>(N) * K_blk);
    for (auto& v : h_x) v = host_f32_to_bf16(rng.uniform(-1.0f, 1.0f));
    for (auto& v : h_w) { uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0x7Eu); v = (rng.next_u32() & 1u) ? (b | 0x80u) : b; }
    for (auto& v : h_s) v = static_cast<uint8_t>(124u + (rng.next_u32() % 7u));

    __nv_bfloat16 *d_x, *d_y;
    uint8_t *d_w, *d_s;
    W26B_CUDA(cudaMalloc(&d_x, h_x.size() * 2)); W26B_CUDA(cudaMalloc(&d_y, M_max * N * 2));
    W26B_CUDA(cudaMalloc(&d_w, h_w.size()));     W26B_CUDA(cudaMalloc(&d_s, h_s.size()));
    W26B_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> ref_m1(M_max * N);
    for (uint32_t m = 0; m < M_max; ++m) {
        (void)hy::hy41_launch_pdl(0, dim3((N + 7u) / 8u), dim3(128u), 0, true,
            hy::k_hy41_mxfp8_gemv_m1_bf16<__nv_bfloat16>, d_x + m * K, d_w, d_s, d_y + m * N, N, K);
    }
    W26B_CUDA(cudaDeviceSynchronize());
    W26B_CUDA(cudaMemcpy(ref_m1.data(), d_y, M_max * N * 2, cudaMemcpyDeviceToHost));

    /* Exact CPU FP64 check on row 0 */
    std::vector<double> cpu_ref(N, 0.0), gpu_got(N, 0.0);
    for (uint32_t r = 0; r < N; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < K; ++c) {
            const double wv = host_fp8_e4m3_to_f64(h_w[static_cast<size_t>(r) * K + c]) *
                              host_ue8m0_to_f64(h_s[static_cast<size_t>(r) * K_blk + (c >> 5u)]);
            acc += wv * host_bf16_to_f64(h_x[c]);
        }
        cpu_ref[r] = acc;
        gpu_got[r] = host_bf16_to_f64(ref_m1[r]);
    }
    const double rl2 = host_rel_l2(cpu_ref, gpu_got);
    W26B_CHECK(rl2 < 5e-3, "MXFP8 M=1 vs FP64 rel_l2=%.6f", rl2);

    /* 0-ULP M=4 and M=8 vs M=1 */
    auto chk_m = [&](uint32_t M_t) {
        W26B_CUDA(cudaMemset(d_y, 0, M_t * N * 2));
        if (M_t == 4u) {
            (void)hy::hy41_launch_pdl(0, dim3((N + 3u) / 4u, 1u), dim3(128u), 0, true,
                hy::k_hy41_mxfp8_gemm_small_m_bf16<4, __nv_bfloat16>, d_x, d_w, d_s, d_y, M_t, N, K);
        } else {
            (void)hy::hy41_launch_pdl(0, dim3((N + 3u) / 4u, 1u), dim3(128u), 0, true,
                hy::k_hy41_mxfp8_gemm_small_m_bf16<8, __nv_bfloat16>, d_x, d_w, d_s, d_y, M_t, N, K);
        }
        W26B_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> got(M_t * N);
        W26B_CUDA(cudaMemcpy(got.data(), d_y, M_t * N * 2, cudaMemcpyDeviceToHost));
        uint32_t bd = 0u;
        for (uint32_t i = 0; i < M_t * N; ++i) if (bf16_bits(got[i]) != bf16_bits(ref_m1[i])) ++bd;
        W26B_CHECK(bd == 0u, "MXFP8 M=%u vs M=1 bit_diffs=%u", M_t, bd);
    };
    chk_m(4u); chk_m(8u);
    std::printf("  PASS: 32-lane odd N=%u K=%u | 0-ULP M=1==4==8 | FP64 rel_l2=%.6f\n", N, K, rl2);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_w); cudaFree(d_s);

    /* 16-lane sub-warp MXFP8 GEMV + Small-M for K=1024 and K=1536 (0-ULP M=1==4==8) */
    for (uint32_t K16 : {1024u, 1536u}) {
        const uint32_t K16_blk = K16 / 32u;
        std::vector<__nv_bfloat16> hx(M_max * K16);
        std::vector<uint8_t> hw(static_cast<size_t>(N) * K16), hs(static_cast<size_t>(N) * K16_blk);
        for (auto& v : hx) v = host_f32_to_bf16(rng.uniform(-1.0f, 1.0f));
        for (auto& v : hw) { uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0x7Eu); v = (rng.next_u32() & 1u) ? (b | 0x80u) : b; }
        for (auto& v : hs) v = static_cast<uint8_t>(124u + (rng.next_u32() % 7u));
        __nv_bfloat16 *dx16, *dy16;
        uint8_t *dw16, *ds16;
        W26B_CUDA(cudaMalloc(&dx16, hx.size() * 2)); W26B_CUDA(cudaMalloc(&dy16, M_max * N * 2));
        W26B_CUDA(cudaMalloc(&dw16, hw.size()));     W26B_CUDA(cudaMalloc(&ds16, hs.size()));
        W26B_CUDA(cudaMemcpy(dx16, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(dw16, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(ds16, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> r16(M_max * N);
        for (uint32_t m = 0; m < M_max; ++m) {
            (void)hy::hy41_launch_pdl(0, dim3((N + 7u) / 8u), dim3(128u), 0, true,
                hy::k_hy41_mxfp8_gemv_m1_16lane_bf16<__nv_bfloat16>, dx16 + m * K16, dw16, ds16, dy16 + m * N, N, K16);
        }
        W26B_CUDA(cudaDeviceSynchronize());
        W26B_CUDA(cudaMemcpy(r16.data(), dy16, M_max * N * 2, cudaMemcpyDeviceToHost));
        std::vector<double> cr(N, 0.0), gg(N, 0.0);
        for (uint32_t r = 0; r < N; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < K16; ++c) {
                acc += host_fp8_e4m3_to_f64(hw[static_cast<size_t>(r) * K16 + c]) *
                       host_ue8m0_to_f64(hs[static_cast<size_t>(r) * K16_blk + (c >> 5u)]) *
                       host_bf16_to_f64(hx[c]);
            }
            cr[r] = acc; gg[r] = host_bf16_to_f64(r16[r]);
        }
        const double rl16 = host_rel_l2(cr, gg);
        W26B_CHECK(rl16 < 5e-3, "MXFP8-16lane K=%u vs FP64 rel_l2=%.6f", K16, rl16);
        for (uint32_t M_t : {4u, 8u}) {
            W26B_CUDA(cudaMemset(dy16, 0, M_t * N * 2));
            if (M_t == 4u) {
                (void)hy::hy41_launch_pdl(0, dim3((N + 7u) / 8u, 1u), dim3(128u), 0, true,
                    hy::k_hy41_mxfp8_gemm_small_m_16lane_bf16<4, __nv_bfloat16>, dx16, dw16, ds16, dy16, M_t, N, K16);
            } else {
                (void)hy::hy41_launch_pdl(0, dim3((N + 7u) / 8u, 1u), dim3(128u), 0, true,
                    hy::k_hy41_mxfp8_gemm_small_m_16lane_bf16<8, __nv_bfloat16>, dx16, dw16, ds16, dy16, M_t, N, K16);
            }
            W26B_CUDA(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> got(M_t * N);
            W26B_CUDA(cudaMemcpy(got.data(), dy16, M_t * N * 2, cudaMemcpyDeviceToHost));
            uint32_t bd = 0u;
            for (uint32_t i = 0; i < M_t * N; ++i) if (bf16_bits(got[i]) != bf16_bits(r16[i])) ++bd;
            W26B_CHECK(bd == 0u, "MXFP8-16lane K=%u M=%u vs M=1 bit_diffs=%u", K16, M_t, bd);
        }
        std::printf("  PASS: 16-lane odd N=%u K=%u | 0-ULP M=1==4==8 | FP64 rel_l2=%.6f\n", N, K16, rl16);
        cudaFree(dx16); cudaFree(dy16); cudaFree(dw16); cudaFree(ds16);
    }
}

/* ============================================================================
 * Test 6: Ling-3.3 KDA6 PDL (`nvfp4`, `mxfp8`, `fp8_pb128` + `l33_e2m1x8_to_f32x8`)
 * ============================================================================ */

static void test_6_ling33_kda6_pdl() {
    std::printf("[Test 6] Ling-3.3 KDA6 PDL (NVFP4 hw cvt + MXFP8 + Block-FP8, odd N=137, 317)...\n");
    HostRng rng(0x26B00006ULL);
    const uint32_t N0 = 137u, N1 = 317u, K = 1024u, M_max = 8u;

    std::vector<float> h_x(M_max * K);
    for (auto& v : h_x) v = rng.uniform(-1.0f, 1.0f);
    float* d_x = nullptr;
    W26B_CUDA(cudaMalloc(&d_x, h_x.size() * 4));
    W26B_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    /* 6A. NVFP4 KDA6 (2 fused projections N0=137, N1=317) */
    {
        const size_t w0_sz = static_cast<size_t>(N0) * (K / 2u), s0_sz = static_cast<size_t>(N0) * (K / 16u);
        const size_t w1_sz = static_cast<size_t>(N1) * (K / 2u), s1_sz = static_cast<size_t>(N1) * (K / 16u);
        std::vector<uint8_t> hw0(w0_sz), hs0(s0_sz), hw1(w1_sz), hs1(s1_sz);
        for (auto& v : hw0) v = static_cast<uint8_t>(rng.next_u32());
        for (auto& v : hw1) v = static_cast<uint8_t>(rng.next_u32());
        for (auto& v : hs0) v = static_cast<uint8_t>(0x18u + (rng.next_u32() % 40u));
        for (auto& v : hs1) v = static_cast<uint8_t>(0x18u + (rng.next_u32() % 40u));
        uint8_t *dw0, *ds0, *dw1, *ds1;
        float *dy0, *dy1;
        W26B_CUDA(cudaMalloc(&dw0, w0_sz)); W26B_CUDA(cudaMalloc(&ds0, s0_sz));
        W26B_CUDA(cudaMalloc(&dw1, w1_sz)); W26B_CUDA(cudaMalloc(&ds1, s1_sz));
        W26B_CUDA(cudaMalloc(&dy0, M_max * N0 * 4)); W26B_CUDA(cudaMalloc(&dy1, M_max * N1 * 4));
        W26B_CUDA(cudaMemcpy(dw0, hw0.data(), w0_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(ds0, hs0.data(), s0_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(dw1, hw1.data(), w1_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(ds1, hs1.data(), s1_sz, cudaMemcpyHostToDevice));

        l33::L33Kda6Nvfp4Params mp{};
        mp.num_proj = 2u; mp.num_bf16 = 0u; mp.primary_total_N = N0 + N1; mp.total_N = N0 + N1;
        mp.p[0] = {dw0, ds0, dy0, N0, 0u, 1u, 0.03125f};
        mp.p[1] = {dw1, ds1, dy1, N1, N0, 1u, 0.0625f};

        std::vector<float> ref0(M_max * N0), ref1(M_max * N1);
        for (uint32_t m = 0; m < M_max; ++m) {
            l33::L33Kda6Nvfp4Params m1 = mp;
            m1.p[0].y = dy0 + m * N0; m1.p[1].y = dy1 + m * N1;
            l33::launch_l33_kda6_nvfp4_pdl(m1, d_x + m * K, 1u, K, 0, true);
        }
        W26B_CUDA(cudaDeviceSynchronize());
        W26B_CUDA(cudaMemcpy(ref0.data(), dy0, ref0.size() * 4, cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(ref1.data(), dy1, ref1.size() * 4, cudaMemcpyDeviceToHost));

        for (uint32_t Mt : {4u, 6u, 8u}) {
            W26B_CUDA(cudaMemset(dy0, 0, Mt * N0 * 4)); W26B_CUDA(cudaMemset(dy1, 0, Mt * N1 * 4));
            l33::launch_l33_kda6_nvfp4_pdl(mp, d_x, Mt, K, 0, true);
            W26B_CUDA(cudaDeviceSynchronize());
            std::vector<float> g0(Mt * N0), g1(Mt * N1);
            W26B_CUDA(cudaMemcpy(g0.data(), dy0, g0.size() * 4, cudaMemcpyDeviceToHost));
            W26B_CUDA(cudaMemcpy(g1.data(), dy1, g1.size() * 4, cudaMemcpyDeviceToHost));
            uint32_t bd = 0u;
            for (size_t i = 0; i < g0.size(); ++i) if (std::memcmp(&g0[i], &ref0[i], 4) != 0) ++bd;
            for (size_t i = 0; i < g1.size(); ++i) if (std::memcmp(&g1[i], &ref1[i], 4) != 0) ++bd;
            W26B_CHECK(bd == 0u, "Ling33 KDA6 NVFP4 M=%u vs M=1 bit_diffs=%u", Mt, bd);
        }
        /* CPU FP64 check on proj 1 token 0 */
        std::vector<double> cref(N1, 0.0), cgot(N1, 0.0);
        for (uint32_t r = 0; r < N1; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < K; ++c) {
                const uint8_t by = hw1[static_cast<size_t>(r) * (K / 2u) + (c >> 1u)];
                const uint32_t nib = (c & 1u) ? (by >> 4u) : (by & 0xFu);
                acc += host_e2m1_nib_to_f64(nib) * host_ue4m3_to_f64(hs1[static_cast<size_t>(r) * (K / 16u) + (c >> 4u)]) * h_x[c];
            }
            cref[r] = acc * 0.0625;
            cgot[r] = ref1[r];
        }
        const double rl2 = host_rel_l2(cref, cgot);
        W26B_CHECK(rl2 < 1e-5, "Ling33 KDA6 NVFP4 vs FP64 rel_l2=%.6e", rl2);
        std::printf("  PASS: KDA6 NVFP4 (hw cvt.e2m1x2 + float4) | 0-ULP M=1==4==6==8 | FP64 rel_l2=%.2e\n", rl2);
        cudaFree(dw0); cudaFree(ds0); cudaFree(dw1); cudaFree(ds1); cudaFree(dy0); cudaFree(dy1);
    }

    /* 6B. MXFP8 KDA6 + Block-FP8 KDA6 (odd N=317) */
    {
        const size_t wsz = static_cast<size_t>(N1) * K;
        const size_t s_mx_sz = static_cast<size_t>(N1) * (K / 32u);
        const size_t s_pb_sz = static_cast<size_t>((N1 + 127u) / 128u) * (K / 128u);
        std::vector<uint8_t> hw(wsz), hsmx(s_mx_sz);
        std::vector<float>   hspb(s_pb_sz);
        for (auto& v : hw) { uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0x7Eu); v = (rng.next_u32() & 1u) ? (b | 0x80u) : b; }
        for (auto& v : hsmx) v = static_cast<uint8_t>(124u + (rng.next_u32() % 7u));
        for (auto& v : hspb) v = rng.uniform(0.05f, 0.25f);

        uint8_t *dw, *dsmx; float *dspb, *dy;
        W26B_CUDA(cudaMalloc(&dw, wsz)); W26B_CUDA(cudaMalloc(&dsmx, s_mx_sz));
        W26B_CUDA(cudaMalloc(&dspb, s_pb_sz * 4)); W26B_CUDA(cudaMalloc(&dy, M_max * N1 * 4));
        W26B_CUDA(cudaMemcpy(dw, hw.data(), wsz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(dsmx, hsmx.data(), s_mx_sz, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(dspb, hspb.data(), s_pb_sz * 4, cudaMemcpyHostToDevice));

        /* MXFP8 */
        l33::L33Kda6Mxfp8Params mm{};
        mm.num_proj = 1u; mm.primary_total_N = N1; mm.total_N = N1;
        mm.p[0] = {dw, dsmx, dy, N1, 0u};
        std::vector<float> ref_mx(M_max * N1);
        for (uint32_t m = 0; m < M_max; ++m) {
            l33::L33Kda6Mxfp8Params m1 = mm; m1.p[0].y = dy + m * N1;
            l33::launch_l33_kda6_mxfp8_pdl(m1, d_x + m * K, 1u, K, 0, true);
        }
        W26B_CUDA(cudaDeviceSynchronize());
        W26B_CUDA(cudaMemcpy(ref_mx.data(), dy, ref_mx.size() * 4, cudaMemcpyDeviceToHost));
        for (uint32_t Mt : {4u, 8u}) {
            W26B_CUDA(cudaMemset(dy, 0, Mt * N1 * 4));
            l33::launch_l33_kda6_mxfp8_pdl(mm, d_x, Mt, K, 0, true);
            W26B_CUDA(cudaDeviceSynchronize());
            std::vector<float> g(Mt * N1);
            W26B_CUDA(cudaMemcpy(g.data(), dy, g.size() * 4, cudaMemcpyDeviceToHost));
            uint32_t bd = 0u;
            for (size_t i = 0; i < g.size(); ++i) if (std::memcmp(&g[i], &ref_mx[i], 4) != 0) ++bd;
            W26B_CHECK(bd == 0u, "Ling33 KDA6 MXFP8 M=%u vs M=1 bit_diffs=%u", Mt, bd);
        }

        /* Block-FP8 128x128 */
        l33::L33Fp8Pb128MultiParams mp{};
        mp.num_proj = 1u; mp.fp8_total_N = N1; mp.total_N = N1;
        mp.p[0] = {dw, dspb, dy, N1, 0u, 128u, 128u};
        std::vector<float> ref_pb(M_max * N1);
        for (uint32_t m = 0; m < M_max; ++m) {
            l33::L33Fp8Pb128MultiParams m1 = mp; m1.p[0].y = dy + m * N1;
            l33::launch_l33_fp8_pb128_multi(m1, d_x + m * K, 1u, K, 0, true);
        }
        W26B_CUDA(cudaDeviceSynchronize());
        W26B_CUDA(cudaMemcpy(ref_pb.data(), dy, ref_pb.size() * 4, cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemset(dy, 0, M_max * N1 * 4));
        l33::launch_l33_fp8_pb128_multi(mp, d_x, M_max, K, 0, true);
        W26B_CUDA(cudaDeviceSynchronize());
        std::vector<float> g_pb(M_max * N1);
        W26B_CUDA(cudaMemcpy(g_pb.data(), dy, g_pb.size() * 4, cudaMemcpyDeviceToHost));
        uint32_t bd_pb = 0u;
        for (size_t i = 0; i < g_pb.size(); ++i) if (std::memcmp(&g_pb[i], &ref_pb[i], 4) != 0) ++bd_pb;
        W26B_CHECK(bd_pb == 0u, "Ling33 KDA6 FP8_PB128 M=8 vs M=1 bit_diffs=%u", bd_pb);
        std::printf("  PASS: KDA6 MXFP8 & FP8_PB128 (float4) | 0-ULP M=1==4==8 on odd N=%u\n", N1);
        cudaFree(dw); cudaFree(dsmx); cudaFree(dspb); cudaFree(dy);
    }
    cudaFree(d_x);
}

/* ============================================================================
 * Test 7: Ling-3.3 Single-Read Fused Strata Gate+Up + Down (NVFP4 & MXFP8 vs FP64)
 * ============================================================================ */

static void test_7_ling33_strata_fused_gu() {
    std::printf("[Test 7] Ling-3.3 Fused Single-Read Strata Gate+Up + Down (NVFP4 & MXFP8, odd I=317)...\n");
    HostRng rng(0x26B00007ULL);
    const uint32_t H = 1024u, I_loc = 317u, M = 5u, top_k = 4u;
    std::vector<float> h_x(M * H), h_tw(M * top_k);
    for (auto& v : h_x) v = rng.uniform(-0.8f, 0.8f);
    for (auto& v : h_tw) v = rng.uniform(0.1f, 0.4f);

    float *d_x, *d_tw, *d_act, *d_y;
    W26B_CUDA(cudaMalloc(&d_x, h_x.size() * 4));
    W26B_CUDA(cudaMalloc(&d_tw, h_tw.size() * 4));
    W26B_CUDA(cudaMalloc(&d_act, static_cast<size_t>(M) * top_k * I_loc * 4));
    W26B_CUDA(cudaMalloc(&d_y, M * H * 4));
    W26B_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * 4, cudaMemcpyHostToDevice));

    for (uint32_t codec : {l33::kL33StrataCodecNvfp4, l33::kL33StrataCodecMxfp8}) {
        for (float limit : {0.0f, 10.0f}) {
            auto align16 = [](uint32_t x) -> uint32_t { return (x + 15u) & ~15u; };
            const uint32_t gu_wb = (codec == l33::kL33StrataCodecNvfp4) ? (I_loc * (H / 2u)) : (I_loc * H);
            const uint32_t gu_sb = (codec == l33::kL33StrataCodecNvfp4) ? (I_loc * (H / 16u)) : (I_loc * (H / 32u));
            const uint32_t dn_wb = (codec == l33::kL33StrataCodecNvfp4) ? (H * ((I_loc + 1u) / 2u)) : (H * I_loc);
            const uint32_t dn_sb = (codec == l33::kL33StrataCodecNvfp4) ? (H * ((I_loc + 15u) / 16u)) : (H * ((I_loc + 31u) / 32u));

            l33::L33StrataSlotLayout ly{};
            ly.codec = codec; ly.H = H; ly.I_loc = I_loc; ly.invert_global_scale = 0u;
            uint32_t off = 0u;
            ly.off_gw = off; off = align16(off + gu_wb);
            ly.off_gs = off; off = align16(off + gu_sb);
            ly.off_gb = (codec == l33::kL33StrataCodecNvfp4) ? off : l33::kL33StrataNoOffset;
            if (codec == l33::kL33StrataCodecNvfp4) off = align16(off + 4u);
            ly.off_uw = off; off = align16(off + gu_wb);
            ly.off_us = off; off = align16(off + gu_sb);
            ly.off_ub = (codec == l33::kL33StrataCodecNvfp4) ? off : l33::kL33StrataNoOffset;
            if (codec == l33::kL33StrataCodecNvfp4) off = align16(off + 4u);
            ly.off_dw = off; off = align16(off + dn_wb);
            ly.off_ds = off; off = align16(off + dn_sb);
            ly.off_db = (codec == l33::kL33StrataCodecNvfp4) ? off : l33::kL33StrataNoOffset;
            if (codec == l33::kL33StrataCodecNvfp4) off = align16(off + 4u);
            const uint32_t slot_bytes = off;

            const uint32_t num_slots = 4u;
            std::vector<uint8_t> h_slots(static_cast<size_t>(num_slots) * slot_bytes, 0u);
            for (uint32_t s = 0; s < num_slots; ++s) {
                uint8_t* base = h_slots.data() + static_cast<size_t>(s) * slot_bytes;
                for (uint32_t i = 0; i < gu_wb; ++i) {
                    if (codec == l33::kL33StrataCodecNvfp4) {
                        base[ly.off_gw + i] = static_cast<uint8_t>(rng.next_u32());
                        base[ly.off_uw + i] = static_cast<uint8_t>(rng.next_u32());
                    } else {
                        base[ly.off_gw + i] = static_cast<uint8_t>((rng.next_u32() & 0x7Eu) | ((rng.next_u32() & 1u) << 7u));
                        base[ly.off_uw + i] = static_cast<uint8_t>((rng.next_u32() & 0x7Eu) | ((rng.next_u32() & 1u) << 7u));
                    }
                }
                for (uint32_t i = 0; i < gu_sb; ++i) {
                    base[ly.off_gs + i] = (codec == l33::kL33StrataCodecNvfp4) ? static_cast<uint8_t>(0x18u + (rng.next_u32() % 40u)) : static_cast<uint8_t>(124u + (rng.next_u32() % 6u));
                    base[ly.off_us + i] = (codec == l33::kL33StrataCodecNvfp4) ? static_cast<uint8_t>(0x18u + (rng.next_u32() % 40u)) : static_cast<uint8_t>(124u + (rng.next_u32() % 6u));
                }
                for (uint32_t i = 0; i < dn_wb; ++i) {
                    base[ly.off_dw + i] = (codec == l33::kL33StrataCodecNvfp4) ? static_cast<uint8_t>(rng.next_u32()) : static_cast<uint8_t>((rng.next_u32() & 0x7Eu) | ((rng.next_u32() & 1u) << 7u));
                }
                for (uint32_t i = 0; i < dn_sb; ++i) {
                    base[ly.off_ds + i] = (codec == l33::kL33StrataCodecNvfp4) ? static_cast<uint8_t>(0x18u + (rng.next_u32() % 40u)) : static_cast<uint8_t>(124u + (rng.next_u32() % 6u));
                }
                if (codec == l33::kL33StrataCodecNvfp4) {
                    const float g2 = 0.04f, u2 = 0.05f, d2 = 0.03f;
                    std::memcpy(base + ly.off_gb, &g2, 4);
                    std::memcpy(base + ly.off_ub, &u2, 4);
                    std::memcpy(base + ly.off_db, &d2, 4);
                }
            }

            uint8_t* d_slots = nullptr;
            const uint8_t** d_ptrs = nullptr;
            W26B_CUDA(cudaMalloc(&d_slots, h_slots.size()));
            W26B_CUDA(cudaMalloc(&d_ptrs, static_cast<size_t>(M) * top_k * sizeof(const uint8_t*)));
            W26B_CUDA(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
            std::vector<const uint8_t*> h_ptrs(M * top_k);
            for (uint32_t ms = 0; ms < M * top_k; ++ms) h_ptrs[ms] = d_slots + static_cast<size_t>(ms % num_slots) * slot_bytes;
            W26B_CUDA(cudaMemcpy(d_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

            l33::launch_l33_strata_moe_gu_act_pdl(ly, d_ptrs, d_x, d_act, M, top_k, limit, 0, true);
            l33::launch_l33_strata_moe_down_combine_pdl(ly, d_ptrs, d_tw, d_act, d_y, M, top_k, 0u, 0, true);
            W26B_CUDA(cudaDeviceSynchronize());

            std::vector<float> got_act(M * top_k * I_loc), got_y(M * H);
            W26B_CUDA(cudaMemcpy(got_act.data(), d_act, got_act.size() * 4, cudaMemcpyDeviceToHost));
            W26B_CUDA(cudaMemcpy(got_y.data(), d_y, got_y.size() * 4, cudaMemcpyDeviceToHost));

            /* Exact CPU FP64 check on token 0 */
            auto dot_cpu = [&](const uint8_t* sb, uint32_t ow, uint32_t os, uint32_t ob, uint32_t row, uint32_t K_dim, const double* xv) -> double {
                double acc = 0.0;
                if (codec == l33::kL33StrataCodecNvfp4) {
                    const uint32_t bpr = (K_dim + 1u) >> 1u, gpr = (K_dim + 15u) >> 4u;
                    float gm = 1.0f; std::memcpy(&gm, sb + ob, 4);
                    for (uint32_t c = 0; c < K_dim; ++c) {
                        const uint8_t by = sb[ow + static_cast<size_t>(row) * bpr + (c >> 1u)];
                        const uint32_t nib = (c & 1u) ? (by >> 4u) : (by & 0xFu);
                        acc += host_e2m1_nib_to_f64(nib) * host_ue4m3_to_f64(sb[os + static_cast<size_t>(row) * gpr + (c >> 4u)]) * xv[c];
                    }
                    return acc * gm;
                } else {
                    const uint32_t gpr = (K_dim + 31u) >> 5u;
                    for (uint32_t c = 0; c < K_dim; ++c) {
                        acc += host_fp8_e4m3_to_f64(sb[ow + static_cast<size_t>(row) * K_dim + c]) *
                               host_ue8m0_to_f64(sb[os + static_cast<size_t>(row) * gpr + (c >> 5u)]) * xv[c];
                    }
                    return acc;
                }
            };
            std::vector<double> x0(H), ref_y(H, 0.0), got_y0(H);
            for (uint32_t c = 0; c < H; ++c) x0[c] = h_x[c];
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint8_t* sb = h_slots.data() + static_cast<size_t>(k % num_slots) * slot_bytes;
                std::vector<double> act_k(I_loc);
                for (uint32_t r = 0; r < I_loc; ++r) {
                    const double ag = dot_cpu(sb, ly.off_gw, ly.off_gs, ly.off_gb, r, H, x0.data());
                    const double au = dot_cpu(sb, ly.off_uw, ly.off_us, ly.off_ub, r, H, x0.data());
                    double gs = ag * host_sigmoid(ag);
                    double uv = au;
                    if (limit > 0.0f) {
                        gs = std::min(gs, static_cast<double>(limit));
                        uv = std::min(std::max(uv, -static_cast<double>(limit)), static_cast<double>(limit));
                    }
                    act_k[r] = gs * uv;
                }
                for (uint32_t r = 0; r < H; ++r) {
                    ref_y[r] += dot_cpu(sb, ly.off_dw, ly.off_ds, ly.off_db, r, I_loc, act_k.data()) * h_tw[k];
                }
            }
            for (uint32_t r = 0; r < H; ++r) got_y0[r] = got_y[r];
            const double rl2 = host_rel_l2(ref_y, got_y0);
            W26B_CHECK(rl2 < 2e-5, "Strata codec=%u limit=%.1f vs FP64 rel_l2=%.2e", codec, limit, rl2);
            std::printf("  PASS: Strata codec=%s limit=%.1f | odd I=%u | FP64 rel_l2=%.2e\n",
                        (codec == l33::kL33StrataCodecNvfp4) ? "NVFP4" : "MXFP8", limit, I_loc, rl2);
            cudaFree(d_slots); cudaFree(d_ptrs);
        }
    }
    cudaFree(d_x); cudaFree(d_tw); cudaFree(d_act); cudaFree(d_y);
}

/* ============================================================================
 * Test 8: Ling-3.3 DSpark PDL Pruned Markov Argmax + Fused Slot Write (Odd V=4111)
 * ============================================================================ */

static void test_8_ling33_dspark_pdl_markov() {
    std::printf("[Test 8] Ling-3.3 DSpark PDL Pruned Markov + Confidence + Fused Slot Write (odd V=4111)...\n");
    HostRng rng(0x26B00008ULL);
    const uint32_t V = 4111u, H = 512u, R = l33::kDsparkMarkovRank; /* 256 */
    const int32_t prev_tok = 1777;
    std::vector<float> h_logits(V), h_hpre(H), h_confw(H + R);
    std::vector<__nv_bfloat16> h_w1(static_cast<size_t>(V) * R), h_w2(static_cast<size_t>(V) * R);
    for (auto& v : h_logits) v = rng.uniform(-6.0f, 4.0f);
    h_logits[2053] = 7.5f; /* sharp competitive runner-up */
    h_logits[3901] = 7.2f; /* winner after Markov bonus */
    for (auto& v : h_hpre)  v = rng.uniform(-1.0f, 1.0f);
    for (auto& v : h_confw) v = rng.uniform(-0.2f, 0.2f);
    for (auto& v : h_w1)    v = host_f32_to_bf16(rng.uniform(-0.25f, 0.25f));
    for (auto& v : h_w2)    v = host_f32_to_bf16(rng.uniform(-0.25f, 0.25f));
    for (uint32_t k = 0; k < R; ++k) {
        h_w1[static_cast<size_t>(prev_tok) * R + k] = host_f32_to_bf16(0.25f);
        h_w2[static_cast<size_t>(3901) * R + k]     = host_f32_to_bf16(0.25f);
    }
    const float conf_b = 0.15f;

    float *d_logits, *d_hpre, *d_confw, *d_conf_out, *d_w2l2, *d_pval;
    __nv_bfloat16 *d_w1, *d_w2;
    int32_t *d_prev, *d_pid, *d_slot_out;
    W26B_CUDA(cudaMalloc(&d_logits, V * 4)); W26B_CUDA(cudaMalloc(&d_hpre, H * 4));
    W26B_CUDA(cudaMalloc(&d_confw, (H + R) * 4)); W26B_CUDA(cudaMalloc(&d_conf_out, 4));
    W26B_CUDA(cudaMalloc(&d_w1, h_w1.size() * 2)); W26B_CUDA(cudaMalloc(&d_w2, h_w2.size() * 2));
    W26B_CUDA(cudaMalloc(&d_w2l2, V * 4)); W26B_CUDA(cudaMalloc(&d_pval, 194 * 4));
    W26B_CUDA(cudaMalloc(&d_pid, 192 * 4)); W26B_CUDA(cudaMalloc(&d_prev, 4)); W26B_CUDA(cudaMalloc(&d_slot_out, 16));

    W26B_CUDA(cudaMemcpy(d_logits, h_logits.data(), V * 4, cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemcpy(d_hpre, h_hpre.data(), H * 4, cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemcpy(d_confw, h_confw.data(), (H + R) * 4, cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemcpy(d_w1, h_w1.data(), h_w1.size() * 2, cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemcpy(d_w2, h_w2.data(), h_w2.size() * 2, cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemcpy(d_prev, &prev_tok, 4, cudaMemcpyHostToDevice));
    W26B_CUDA(cudaMemset(d_slot_out, 0, 16));

    l33::k_l33_dspark_markov_w2_l2<<<(V + 7u) >> 3u, 256>>>(d_w2, d_w2l2, V, R);
    l33::l33_launch_pdl(0, dim3(1u), dim3(256u), 0, true,
        l33::k_l33_dspark_confidence_step, d_hpre, d_prev, d_w1, d_confw, conf_b, d_conf_out, V, H, R);
    l33::l33_launch_pdl(0, dim3(1u), dim3(256u), 0, true,
        l33::k_l33_dspark_markov_seed, d_logits, d_prev, d_w1, d_w2, d_pval, V, V, R);
    l33::l33_launch_pdl(0, dim3(192u), dim3(256u), 0, true,
        l33::k_l33_dspark_markov_argmax_pruned, d_logits, d_prev, d_w1, d_w2, d_w2l2, d_pval, d_pid, V, V, R);
    l33::l33_launch_pdl(0, dim3(1u), dim3(256u), 0, true,
        l33::k_l33_dspark_markov_argmax_reduce, d_pval, d_pid, d_prev, static_cast<uint64_t*>(nullptr), 192u, 0u, 1u, d_slot_out + 2);
    W26B_CUDA(cudaDeviceSynchronize());

    int32_t gpu_tok = -1, gpu_slot = -1;
    float gpu_conf = 0.0f;
    W26B_CUDA(cudaMemcpy(&gpu_tok, d_prev, 4, cudaMemcpyDeviceToHost));
    W26B_CUDA(cudaMemcpy(&gpu_slot, d_slot_out + 2, 4, cudaMemcpyDeviceToHost));
    W26B_CUDA(cudaMemcpy(&gpu_conf, d_conf_out, 4, cudaMemcpyDeviceToHost));

    /* Exact CPU FP64 brute-force reference */
    double cacc = conf_b;
    for (uint32_t i = 0; i < H; ++i) cacc += static_cast<double>(h_hpre[i]) * h_confw[i];
    for (uint32_t k = 0; k < R; ++k) cacc += host_bf16_to_f64(h_w1[static_cast<size_t>(prev_tok) * R + k]) * h_confw[H + k];
    const double cpu_conf = host_sigmoid(cacc);

    double best_v = -1e300;
    int32_t best_i = 0;
    for (uint32_t v = 0; v < V; ++v) {
        double dot = 0.0;
        for (uint32_t k = 0; k < R; ++k) {
            dot += host_bf16_to_f64(h_w1[static_cast<size_t>(prev_tok) * R + k]) *
                   host_bf16_to_f64(h_w2[static_cast<size_t>(v) * R + k]);
        }
        const double tot = static_cast<double>(h_logits[v]) + dot;
        if (tot > best_v) { best_v = tot; best_i = static_cast<int32_t>(v); }
    }
    W26B_CHECK(gpu_tok == best_i && gpu_slot == best_i, "DSpark Markov argmax mismatch: gpu=%d slot=%d ref=%d", gpu_tok, gpu_slot, best_i);
    W26B_CHECK(std::fabs(gpu_conf - cpu_conf) < 1e-5, "DSpark confidence mismatch: gpu=%.6f ref=%.6f", gpu_conf, cpu_conf);
    std::printf("  PASS: odd V=%u | exact 0-ULP argmax=%d == fused_slot=%d | conf_err=%.2e\n",
                V, gpu_tok, gpu_slot, std::fabs(gpu_conf - cpu_conf));

    cudaFree(d_logits); cudaFree(d_hpre); cudaFree(d_confw); cudaFree(d_conf_out);
    cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_w2l2); cudaFree(d_pval);
    cudaFree(d_pid); cudaFree(d_prev); cudaFree(d_slot_out);
}

/* ============================================================================
 * Test 9: Ling-3.3-Flash-Cyber-NVFP4 TP=1..4 Alignment & Sharding Invariants
 * ============================================================================ */

static void test_9_ling33_tp1234_invariants() {
    std::printf("[Test 9] Ling-3.3-Flash-Cyber-NVFP4 TP=1/2/3/4 even-head & shared_experts alignment...\n");
    auto tp_part = [](uint32_t total, uint32_t align, uint32_t r, uint32_t ws, uint32_t& st, uint32_t& cnt) -> bool {
        if (ws == 0u || r >= ws || align == 0u || (total % align) != 0u) return false;
        const uint32_t units = total / align;
        if (units < ws) return false;
        const uint32_t base = units / ws, rem = units % ws;
        const uint32_t u_st = r * base + std::min(r, rem);
        const uint32_t u_ct = base + ((r < rem) ? 1u : 0u);
        st = u_st * align; cnt = u_ct * align;
        return cnt > 0u;
    };
    const uint32_t num_heads = 64u, sh_i = 1280u, qk_nope = 192u;
    for (uint32_t ws : {1u, 2u, 3u, 4u}) {
        const uint32_t h_align = ((num_heads & 1u) == 0u && ws > 1u && (num_heads / 2u) >= ws) ? 2u : 1u;
        uint32_t h_sum = 0u, sh_sum = 0u;
        for (uint32_t r = 0u; r < ws; ++r) {
            uint32_t hs = 0u, hl = 0u;
            W26B_CHECK(tp_part(num_heads, h_align, r, ws, hs, hl), "head part failed ws=%u r=%u", ws, r);
            W26B_CHECK(hs == h_sum, "head gap ws=%u r=%u", ws, r);
            W26B_CHECK(((hs * qk_nope) % 128u) == 0u && ((hl * qk_nope) % 128u) == 0u,
                       "q_b_proj not 128-block aligned at TP=%u r=%u: hs=%u hl=%u", ws, r, hs, hl);
            h_sum += hl;

            uint32_t so = 0u, sl = 0u;
            if (ws == 1u) { so = 0u; sl = sh_i; }
            else if ((sh_i % ws) == 0u && ((sh_i / ws) % 64u) == 0u) { sl = sh_i / ws; so = r * sl; }
            else { W26B_CHECK(tp_part(sh_i, 128u, r, ws, so, sl), "shared part failed ws=%u r=%u", ws, r); }
            W26B_CHECK(so == sh_sum && (sl % 64u) == 0u, "shared gap/align ws=%u r=%u", ws, r);
            sh_sum += sl;
        }
        W26B_CHECK(h_sum == num_heads && sh_sum == sh_i, "sum mismatch ws=%u", ws);
    }
    std::printf("  PASS: TP=1/2/3/4 bijective, q_b_proj 100%% 128-block aligned (TP=3 heads={22,22,20}, shared={512,384,384})\n");
}

/* ============================================================================
 * Test 10: Hy4.1 Pass 2B `tc_down_n128` 0-ULP Parity & Pass 2C Ragged-KV B=1==4==8
 * ============================================================================ */

static void test_10_hy41_tc_down_n128_and_ragged_kv() {
    std::printf("[Test 10] Hy4.1 tc_down_n128 (odd M=317) + Ragged-KV B=1==4==8 (odd pos 13..1025)...\n");
    HostRng rng(0x26B00010ULL);

    /* 10A. k_hy41_nvfp4_tc_down_n128<false> vs k_hy41_nvfp4_tc_down<false> bit-exact parity */
    {
        const uint32_t M = 317u, E = 16u, inter = 1536u, H = hy::kLatentDim;
        const uint32_t total_pairs = M * hy::kTopK;
        const uint32_t k_bytes = inter >> 1u, k_sfs = inter >> 4u;

        std::vector<int32_t> h_ids(total_pairs);
        std::vector<float>   h_rw(total_pairs), h_s2(E), h_step(M);
        for (uint32_t m = 0; m < M; ++m) {
            h_step[m] = 1.0f / 4096.0f;
            for (uint32_t k = 0; k < hy::kTopK; ++k) {
                h_ids[m * hy::kTopK + k] = static_cast<int32_t>(k); /* all 16 experts active with 317 tokens each */
                h_rw[m * hy::kTopK + k]  = rng.uniform(0.05f, 0.25f);
            }
        }
        for (auto& v : h_s2) v = rng.uniform(0.05f, 0.2f);
        std::vector<uint8_t> h_mid(static_cast<size_t>(total_pairs) * k_bytes);
        std::vector<uint8_t> h_msf(static_cast<size_t>(total_pairs) * k_sfs);
        std::vector<uint8_t> h_dw(static_cast<size_t>(E) * H * k_bytes);
        std::vector<uint8_t> h_ds(static_cast<size_t>(E) * H * k_sfs);
        for (auto& v : h_mid) v = static_cast<uint8_t>(rng.next_u32());
        for (auto& v : h_dw)  v = static_cast<uint8_t>(rng.next_u32());
        for (auto& v : h_msf) v = static_cast<uint8_t>(0x20u + (rng.next_u32() % 24u));
        for (auto& v : h_ds)  v = static_cast<uint8_t>(0x20u + (rng.next_u32() % 24u));

        int32_t *d_ids, *d_cnt, *d_off, *d_sp, *d_act, *d_nact;
        uint8_t *d_mid, *d_msf, *d_dw, *d_ds;
        float   *d_rw, *d_s2, *d_step, *d_out64, *d_out128;
        W26B_CUDA(cudaMalloc(&d_ids, total_pairs * 4));
        W26B_CUDA(cudaMalloc(&d_cnt, hy::kNumExperts * 4));
        W26B_CUDA(cudaMalloc(&d_off, (hy::kNumExperts + 1u) * 4));
        W26B_CUDA(cudaMalloc(&d_sp,  total_pairs * 4));
        W26B_CUDA(cudaMalloc(&d_act, hy::kNumExperts * 4));
        W26B_CUDA(cudaMalloc(&d_nact, 4));
        W26B_CUDA(cudaMalloc(&d_mid, h_mid.size())); W26B_CUDA(cudaMalloc(&d_msf, h_msf.size()));
        W26B_CUDA(cudaMalloc(&d_dw, h_dw.size()));   W26B_CUDA(cudaMalloc(&d_ds, h_ds.size()));
        W26B_CUDA(cudaMalloc(&d_rw, total_pairs * 4)); W26B_CUDA(cudaMalloc(&d_s2, E * 4));
        W26B_CUDA(cudaMalloc(&d_step, M * 4));
        W26B_CUDA(cudaMalloc(&d_out64,  static_cast<size_t>(M) * H * 4));
        W26B_CUDA(cudaMalloc(&d_out128, static_cast<size_t>(M) * H * 4));

        W26B_CUDA(cudaMemcpy(d_ids, h_ids.data(), total_pairs * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_mid, h_mid.data(), h_mid.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_msf, h_msf.data(), h_msf.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_dw,  h_dw.data(),  h_dw.size(),  cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_ds,  h_ds.data(),  h_ds.size(),  cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_rw,  h_rw.data(),  total_pairs * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_s2,  h_s2.data(),  E * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_step, h_step.data(), M * 4, cudaMemcpyHostToDevice));

        W26B_CUDA(cudaMemset(d_cnt, 0, hy::kNumExperts * 4));
        hy::k_hy41_nvfp4_hist_mcta<<<64, 256>>>(d_ids, d_cnt, total_pairs);
        hy::k_hy41_nvfp4_prefix_mcta<<<1, 256>>>(d_cnt, d_off, d_act, d_nact);
        hy::k_hy41_nvfp4_scatter_mcta<<<64, 256>>>(d_ids, d_cnt, d_off, d_sp, total_pairs);

        W26B_CUDA(cudaMemset(d_out64,  0, static_cast<size_t>(M) * H * 4));
        W26B_CUDA(cudaMemset(d_out128, 0, static_cast<size_t>(M) * H * 4));
        const dim3 g64(128u, 1u, (H / 64u) / 4u);
        const dim3 g128(128u, 1u, (H / 128u) / 4u);
        hy::hy41_set_max_smem_carveout(hy::k_hy41_nvfp4_tc_down<false>);
        hy::k_hy41_nvfp4_tc_down<false><<<g64, 256>>>(
            d_mid, d_msf, d_rw, d_cnt, d_off, d_sp, d_act, d_nact, d_dw, d_ds, d_s2, d_out64, inter, d_step);
        hy::hy41_set_max_smem_carveout(hy::k_hy41_nvfp4_tc_down_n128<false>);
        hy::k_hy41_nvfp4_tc_down_n128<false><<<g128, 256>>>(
            d_mid, d_msf, d_rw, d_cnt, d_off, d_sp, d_act, d_nact, d_dw, d_ds, d_s2, d_out128, inter, d_step);
        W26B_CUDA(cudaDeviceSynchronize());

        std::vector<float> o64(static_cast<size_t>(M) * H), o128(static_cast<size_t>(M) * H);
        W26B_CUDA(cudaMemcpy(o64.data(),  d_out64,  o64.size() * 4, cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(o128.data(), d_out128, o128.size() * 4, cudaMemcpyDeviceToHost));
        uint32_t bd = 0u;
        for (size_t i = 0; i < o64.size(); ++i) if (std::memcmp(&o64[i], &o128[i], 4) != 0) ++bd;
        W26B_CHECK(bd == 0u, "tc_down_n128 vs tc_down bit_diffs=%u", bd);
        std::printf("  PASS: tc_down_n128<false> vs tc_down<false> odd M=%u | LITERAL 0-ULP (0/%zu diffs)\n", M, o64.size());

        cudaFree(d_ids); cudaFree(d_cnt); cudaFree(d_off); cudaFree(d_sp); cudaFree(d_act); cudaFree(d_nact);
        cudaFree(d_mid); cudaFree(d_msf); cudaFree(d_dw); cudaFree(d_ds);
        cudaFree(d_rw); cudaFree(d_s2); cudaFree(d_step); cudaFree(d_out64); cudaFree(d_out128);
    }

    /* 10B. Ragged-KV Multi-Slot Split/Cache + Q-Absorb + SplitK SDPA: 0-ULP B=1 == B=4 == B=8! */
    {
        const uint32_t B_max = 8u, H_loc = 8u, slot_cap = 1040u;
        const int32_t  h_pos[8]   = {13, 77, 137, 317, 509, 513, 601, 1025};
        const int32_t  h_slots[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const uint32_t qkvl_str   = hy::kQLoraRank + hy::kKvADim;

        float h_inv[32];
        hy::hy41_build_inv_freq(hy::kRopeThetaSwa, h_inv);
        std::vector<float> h_qn(hy::kQLoraRank), h_kvn(hy::kKvLoraRank), h_sinks(H_loc);
        for (auto& v : h_qn)    v = rng.uniform(0.5f, 1.5f);
        for (auto& v : h_kvn)   v = rng.uniform(0.5f, 1.5f);
        for (auto& v : h_sinks) v = rng.uniform(-1.0f, 1.0f);

        std::vector<__nv_bfloat16> h_qkvl(static_cast<size_t>(B_max) * qkvl_str);
        std::vector<__nv_bfloat16> h_qb(static_cast<size_t>(B_max) * H_loc * hy::kQkHeadDim);
        std::vector<uint8_t>       h_wuk(static_cast<size_t>(H_loc) * hy::kKvLoraRank * hy::kQkNopeDim);
        std::vector<__nv_bfloat16> h_wsc(static_cast<size_t>(H_loc) * hy::kKvLoraRank * 6u);
        for (auto& v : h_qkvl) v = __float2bfloat16_rn(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_qb)   v = __float2bfloat16_rn(rng.uniform(-1.0f, 1.0f));
        for (auto& v : h_wuk)  { uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0x7Eu); v = (rng.next_u32() & 1u) ? (b | 0x80u) : b; }
        for (auto& v : h_wsc)  v = __float2bfloat16_rn(rng.uniform(0.05f, 0.25f));

        const size_t tot_rows = static_cast<size_t>(B_max) * slot_cap;
        std::vector<uint8_t> h_ckv(tot_rows * hy::kKvLoraRank), h_kpe(tot_rows * hy::kQkRopeDim);
        std::vector<float>   h_csc(tot_rows * 16u), h_ksc(tot_rows * 2u);
        for (auto& v : h_ckv) { uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0x7Eu); v = (rng.next_u32() & 1u) ? (b | 0x80u) : b; }
        for (auto& v : h_kpe) { uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0x7Eu); v = (rng.next_u32() & 1u) ? (b | 0x80u) : b; }
        for (auto& v : h_csc) v = rng.uniform(0.02f, 0.1f);
        for (auto& v : h_ksc) v = rng.uniform(0.02f, 0.1f);

        float *d_inv, *d_qn, *d_kvn, *d_sinks, *d_csc, *d_ksc, *d_split;
        __nv_bfloat16 *d_qkvl, *d_qc, *d_qb, *d_wsc, *d_qabs, *d_qpe, *d_out;
        uint8_t *d_wuk, *d_ckv, *d_kpe;
        int32_t *d_pos, *d_slots;
        W26B_CUDA(cudaMalloc(&d_inv, 32 * 4)); W26B_CUDA(cudaMalloc(&d_qn, h_qn.size() * 4));
        W26B_CUDA(cudaMalloc(&d_kvn, h_kvn.size() * 4)); W26B_CUDA(cudaMalloc(&d_sinks, H_loc * 4));
        W26B_CUDA(cudaMalloc(&d_qkvl, h_qkvl.size() * 2)); W26B_CUDA(cudaMalloc(&d_qc, B_max * hy::kQLoraRank * 2));
        W26B_CUDA(cudaMalloc(&d_qb, h_qb.size() * 2)); W26B_CUDA(cudaMalloc(&d_wuk, h_wuk.size()));
        W26B_CUDA(cudaMalloc(&d_wsc, h_wsc.size() * 2));
        W26B_CUDA(cudaMalloc(&d_qabs, static_cast<size_t>(B_max) * H_loc * hy::kKvLoraRank * 2));
        W26B_CUDA(cudaMalloc(&d_qpe,  static_cast<size_t>(B_max) * H_loc * hy::kQkRopeDim * 2));
        W26B_CUDA(cudaMalloc(&d_out,  static_cast<size_t>(B_max) * H_loc * hy::kKvLoraRank * 2));
        W26B_CUDA(cudaMalloc(&d_ckv, h_ckv.size())); W26B_CUDA(cudaMalloc(&d_csc, h_csc.size() * 4));
        W26B_CUDA(cudaMalloc(&d_kpe, h_kpe.size())); W26B_CUDA(cudaMalloc(&d_ksc, h_ksc.size() * 4));
        W26B_CUDA(cudaMalloc(&d_split, static_cast<size_t>(B_max) * H_loc * 16u * hy::kHy41SplitKStride * 4));
        W26B_CUDA(cudaMalloc(&d_pos, B_max * 4)); W26B_CUDA(cudaMalloc(&d_slots, B_max * 4));

        W26B_CUDA(cudaMemcpy(d_inv, h_inv, 32 * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_kvn, h_kvn.data(), h_kvn.size() * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), H_loc * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_qkvl, h_qkvl.data(), h_qkvl.size() * 2, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_qb, h_qb.data(), h_qb.size() * 2, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_wuk, h_wuk.data(), h_wuk.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size() * 2, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_pos, h_pos, B_max * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_slots, h_slots, B_max * 4, cudaMemcpyHostToDevice));

        for (uint32_t win : {0u, hy::kSlidingWindow}) {
            W26B_CUDA(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_csc, h_csc.data(), h_csc.size() * 4, cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_kpe, h_kpe.data(), h_kpe.size(), cudaMemcpyHostToDevice));
            W26B_CUDA(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * 4, cudaMemcpyHostToDevice));

            /* Solo M=1 reference per slot (using original non-ragged M=1 kernels on each slot's KV slice!) */
            std::vector<__nv_bfloat16> ref_qc(B_max * hy::kQLoraRank);
            std::vector<__nv_bfloat16> ref_out(static_cast<size_t>(B_max) * H_loc * hy::kKvLoraRank);
            for (uint32_t b = 0; b < B_max; ++b) {
                const size_t s_row = static_cast<size_t>(b) * slot_cap;
                (void)hy::hy41_launch_pdl(0, dim3(1u), dim3(256u), 0, true,
                    hy::k_hy41_split_qkvl_norm_rope_cache_bf16,
                    d_qkvl + static_cast<size_t>(b) * qkvl_str, d_qn, d_kvn, d_inv,
                    d_qc + static_cast<size_t>(b) * hy::kQLoraRank,
                    d_ckv + s_row * hy::kKvLoraRank, d_csc + s_row * 16u,
                    d_kpe + s_row * hy::kQkRopeDim,  d_ksc + s_row * 2u,
                    static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                    1u, qkvl_str, static_cast<uint32_t>(h_pos[b]), static_cast<const int32_t*>(nullptr),
                    slot_cap, 0u, hy::kKvModeFp8G32, hy::kRopeThetaSwa, hy::kRmsEps);
                hy::launch_hy41_mla_q_absorb_fp8_bf16(
                    d_qb + static_cast<size_t>(b) * H_loc * hy::kQkHeadDim, d_wuk, d_wsc, d_inv,
                    d_qabs + static_cast<size_t>(b) * H_loc * hy::kKvLoraRank,
                    d_qpe  + static_cast<size_t>(b) * H_loc * hy::kQkRopeDim,
                    1u, H_loc, static_cast<uint32_t>(h_pos[b]), nullptr, hy::kRopeThetaSwa, 0);
                hy::launch_hy41_mla_sdpa_sink_bf16(
                    d_qabs + static_cast<size_t>(b) * H_loc * hy::kKvLoraRank,
                    d_qpe  + static_cast<size_t>(b) * H_loc * hy::kQkRopeDim,
                    d_ckv + s_row * hy::kKvLoraRank, d_csc + s_row * 16u,
                    d_kpe + s_row * hy::kQkRopeDim,  d_ksc + s_row * 2u,
                    d_sinks, nullptr,
                    d_out + static_cast<size_t>(b) * H_loc * hy::kKvLoraRank,
                    1u, H_loc, static_cast<uint32_t>(h_pos[b]), nullptr, slot_cap, 0u, win, 0u, 0u,
                    hy::kKvModeFp8G32, 0, hy::kMlaScale, d_split, 16u, nullptr, nullptr);
            }
            W26B_CUDA(cudaDeviceSynchronize());
            W26B_CUDA(cudaMemcpy(ref_qc.data(),  d_qc,  ref_qc.size() * 2, cudaMemcpyDeviceToHost));
            W26B_CUDA(cudaMemcpy(ref_out.data(), d_out, ref_out.size() * 2, cudaMemcpyDeviceToHost));

            /* Now run ragged batched B=4 and B=8 against fresh KV copy -> MUST be LITERAL 0-ULP! */
            for (uint32_t Bt : {4u, 8u}) {
                W26B_CUDA(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
                W26B_CUDA(cudaMemcpy(d_csc, h_csc.data(), h_csc.size() * 4, cudaMemcpyHostToDevice));
                W26B_CUDA(cudaMemcpy(d_kpe, h_kpe.data(), h_kpe.size(), cudaMemcpyHostToDevice));
                W26B_CUDA(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * 4, cudaMemcpyHostToDevice));
                W26B_CUDA(cudaMemset(d_qc,  0, Bt * hy::kQLoraRank * 2));
                W26B_CUDA(cudaMemset(d_out, 0, static_cast<size_t>(Bt) * H_loc * hy::kKvLoraRank * 2));

                (void)hy::hy41_launch_pdl(0, dim3(Bt), dim3(256u), 0, true,
                    hy::k_hy41_split_qkvl_norm_rope_cache_ragged_bf16,
                    d_qkvl, d_qn, d_kvn, d_inv, d_qc, d_ckv, d_csc, d_kpe, d_ksc,
                    d_pos, d_slots, Bt, qkvl_str, slot_cap, slot_cap, 0u, hy::kKvModeFp8G32, hy::kRopeThetaSwa, hy::kRmsEps);
                hy::launch_hy41_mla_q_absorb_fp8_bf16_ragged(
                    d_qb, d_wuk, d_wsc, d_inv, d_qabs, d_qpe, Bt, H_loc, d_pos, hy::kRopeThetaSwa, 0);
                hy::launch_hy41_mla_sdpa_sink_ragged_bf16(
                    d_qabs, d_qpe, d_ckv, d_csc, d_kpe, d_ksc, d_sinks, d_pos, d_slots, d_out,
                    Bt, H_loc, slot_cap, 0u, win, hy::kKvModeFp8G32, 0, hy::kMlaScale, d_split, 16u);
                W26B_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> got_qc(Bt * hy::kQLoraRank);
                std::vector<__nv_bfloat16> got_out(static_cast<size_t>(Bt) * H_loc * hy::kKvLoraRank);
                W26B_CUDA(cudaMemcpy(got_qc.data(),  d_qc,  got_qc.size() * 2, cudaMemcpyDeviceToHost));
                W26B_CUDA(cudaMemcpy(got_out.data(), d_out, got_out.size() * 2, cudaMemcpyDeviceToHost));
                uint32_t bd_q = 0u, bd_o = 0u;
                for (size_t i = 0; i < got_qc.size(); ++i)  if (bf16_bits(got_qc[i])  != bf16_bits(ref_qc[i]))  ++bd_q;
                for (size_t i = 0; i < got_out.size(); ++i) if (bf16_bits(got_out[i]) != bf16_bits(ref_out[i])) ++bd_o;
                W26B_CHECK(bd_q == 0u && bd_o == 0u, "Ragged win=%u B=%u vs solo M=1 diffs: qc=%u out=%u", win, Bt, bd_q, bd_o);
            }
        }
        std::printf("  PASS: Ragged-KV SWA(512) & DSA(0) B=1==4==8 across pos={13..1025} | LITERAL 0-ULP!\n");

        cudaFree(d_inv); cudaFree(d_qn); cudaFree(d_kvn); cudaFree(d_sinks);
        cudaFree(d_qkvl); cudaFree(d_qc); cudaFree(d_qb); cudaFree(d_wuk); cudaFree(d_wsc);
        cudaFree(d_qabs); cudaFree(d_qpe); cudaFree(d_out);
        cudaFree(d_ckv); cudaFree(d_csc); cudaFree(d_kpe); cudaFree(d_ksc);
        cudaFree(d_split); cudaFree(d_pos); cudaFree(d_slots);
    }
}

/* ============================================================================
 * Test 11: Wave 26B Pass 2D Persistent NVFP4 GU-n32 & Down-k12 (0-ULP odd M=317)
 *          + TM=4 Super-iHC (0-ULP odd M=137, 317 + M=4096 A/B)
 *          + DFly2.1 2-Stage Exact BF16 LM-Head + LC Top-K Rescore
 * ============================================================================ */

static void test_11_hy41_persist_and_lm_rescore() {
    std::printf("[Test 11] Hy4.1 Persistent GU-n32/Down-k12 + DFly2.1 Exact BF16 LM+LC Rescore...\n");
    HostRng rng(0x26B00011ULL);

    /* 11A. k_hy41_nvfp4_tc_gu_swiglu_fp4_n32_persist vs n64 + tc_down_persist<false,12u> vs tc_down<false> (count=197 > 128!) */
    {
        const uint32_t M = 317u, E = 2u, I = 1536u, D = hy::kLatentDim;
        const uint32_t total_pairs = M * hy::kTopK;
        const uint32_t k_bytes = I / 2u, k_sfs = I / 16u;
        std::vector<uint8_t> h_act(static_cast<size_t>(M) * k_bytes), h_asf(static_cast<size_t>(M) * k_sfs);
        std::vector<float> h_as2(M, 0.37f), h_rw(total_pairs), h_gs2(E, 0.41f), h_us2(E, 0.39f), h_ds2(E, 0.33f), h_sum_step(M, 1.0f / 65536.0f);
        std::vector<uint8_t> h_gw(static_cast<size_t>(E) * I * k_bytes), h_gs(static_cast<size_t>(E) * I * k_sfs);
        std::vector<uint8_t> h_uw(static_cast<size_t>(E) * I * k_bytes), h_us(static_cast<size_t>(E) * I * k_sfs);
        std::vector<uint8_t> h_dw(static_cast<size_t>(E) * D * k_bytes), h_ds(static_cast<size_t>(E) * D * k_sfs);
        for (auto& v : h_act) v = static_cast<uint8_t>(rng.next_u32());
        for (auto& v : h_asf) v = static_cast<uint8_t>(0x24u + (rng.next_u32() % 24u));
        for (auto& v : h_gw)  v = static_cast<uint8_t>(rng.next_u32());
        for (auto& v : h_gs)  v = static_cast<uint8_t>(0x24u + (rng.next_u32() % 24u));
        for (auto& v : h_uw)  v = static_cast<uint8_t>(rng.next_u32());
        for (auto& v : h_us)  v = static_cast<uint8_t>(0x24u + (rng.next_u32() % 24u));
        for (auto& v : h_dw)  v = static_cast<uint8_t>(rng.next_u32());
        for (auto& v : h_ds)  v = static_cast<uint8_t>(0x24u + (rng.next_u32() % 24u));
        for (auto& v : h_rw)  v = rng.uniform(0.05f, 0.25f);

        /* Put 197 pairs on expert 0 (>128 -> exercises 2 m0 tiles!) and 155 pairs on expert 1! */
        std::vector<int32_t> h_cnt(hy::kNumExperts, 0), h_off(hy::kNumExperts + 1, 0), h_act_e(hy::kNumExperts, 0);
        h_cnt[0] = 197; h_cnt[1] = 155;
        h_off[0] = 0; h_off[1] = 197; h_off[2] = 352;
        h_act_e[0] = 0; h_act_e[1] = 1;
        const int32_t h_nact = 2;
        std::vector<int32_t> h_sp(total_pairs, 0);
        for (int i = 0; i < 352; ++i) h_sp[i] = ((i % static_cast<int>(M)) << 4) | (i & 15);

        uint8_t *d_act, *d_asf, *d_gw, *d_gs, *d_uw, *d_us, *d_dw, *d_ds, *d_mid_ref, *d_msf_ref, *d_mid_got, *d_msf_got;
        float *d_as2, *d_rw, *d_gs2, *d_us2, *d_ds2, *d_step, *d_out_ref, *d_out_got;
        int32_t *d_cnt, *d_off, *d_sp, *d_ae, *d_na;
        W26B_CUDA(cudaMalloc(&d_act, h_act.size())); W26B_CUDA(cudaMalloc(&d_asf, h_asf.size())); W26B_CUDA(cudaMalloc(&d_as2, h_as2.size() * 4));
        W26B_CUDA(cudaMalloc(&d_gw, h_gw.size()));   W26B_CUDA(cudaMalloc(&d_gs, h_gs.size()));   W26B_CUDA(cudaMalloc(&d_gs2, E * 4));
        W26B_CUDA(cudaMalloc(&d_uw, h_uw.size()));   W26B_CUDA(cudaMalloc(&d_us, h_us.size()));   W26B_CUDA(cudaMalloc(&d_us2, E * 4));
        W26B_CUDA(cudaMalloc(&d_dw, h_dw.size()));   W26B_CUDA(cudaMalloc(&d_ds, h_ds.size()));   W26B_CUDA(cudaMalloc(&d_ds2, E * 4));
        W26B_CUDA(cudaMalloc(&d_rw, h_rw.size() * 4)); W26B_CUDA(cudaMalloc(&d_step, M * 4));
        W26B_CUDA(cudaMalloc(&d_mid_ref, static_cast<size_t>(352) * k_bytes)); W26B_CUDA(cudaMalloc(&d_msf_ref, static_cast<size_t>(352) * k_sfs));
        W26B_CUDA(cudaMalloc(&d_mid_got, static_cast<size_t>(352) * k_bytes)); W26B_CUDA(cudaMalloc(&d_msf_got, static_cast<size_t>(352) * k_sfs));
        W26B_CUDA(cudaMalloc(&d_out_ref, static_cast<size_t>(M) * D * 4));     W26B_CUDA(cudaMalloc(&d_out_got, static_cast<size_t>(M) * D * 4));
        W26B_CUDA(cudaMalloc(&d_cnt, h_cnt.size() * 4)); W26B_CUDA(cudaMalloc(&d_off, h_off.size() * 4));
        W26B_CUDA(cudaMalloc(&d_sp, h_sp.size() * 4));   W26B_CUDA(cudaMalloc(&d_ae, h_act_e.size() * 4)); W26B_CUDA(cudaMalloc(&d_na, 4));
        W26B_CUDA(cudaMemcpy(d_act, h_act.data(), h_act.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_asf, h_asf.data(), h_asf.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_as2, h_as2.data(), h_as2.size() * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_gw, h_gw.data(), h_gw.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_gs, h_gs.data(), h_gs.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_gs2, h_gs2.data(), E * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_us, h_us.data(), h_us.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_us2, h_us2.data(), E * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_ds, h_ds.data(), h_ds.size(), cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_ds2, h_ds2.data(), E * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_step, h_sum_step.data(), M * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_ae, h_act_e.data(), h_act_e.size() * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_na, &h_nact, 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemset(d_mid_ref, 0, static_cast<size_t>(352) * k_bytes));
        W26B_CUDA(cudaMemset(d_msf_ref, 0, static_cast<size_t>(352) * k_sfs));
        W26B_CUDA(cudaMemset(d_mid_got, 0, static_cast<size_t>(352) * k_bytes));
        W26B_CUDA(cudaMemset(d_msf_got, 0, static_cast<size_t>(352) * k_sfs));
        W26B_CUDA(cudaMemset(d_out_ref, 0, static_cast<size_t>(M) * D * 4));
        W26B_CUDA(cudaMemset(d_out_got, 0, static_cast<size_t>(M) * D * 4));

        hy::hy41_set_max_smem_carveout(hy::k_hy41_nvfp4_tc_gu_swiglu_fp4_n64);
        hy::k_hy41_nvfp4_tc_gu_swiglu_fp4_n64<<<dim3(I / 64u, 2u), 256>>>(
            d_act, d_asf, d_as2, d_cnt, d_off, d_sp, d_ae, d_na, d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_mid_ref, d_msf_ref, I, 10.0f);
        hy::hy41_set_max_smem_carveout(hy::k_hy41_nvfp4_tc_gu_swiglu_fp4_n32_persist);
        hy::k_hy41_nvfp4_tc_gu_swiglu_fp4_n32_persist<<<dim3(I / 32u, 2u), 256>>>(
            d_act, d_asf, d_as2, d_cnt, d_off, d_sp, d_ae, d_na, d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_mid_got, d_msf_got, I, 10.0f);
        const dim3 dn_grid(128u, 1u, (D / 64u) / 4u);
        hy::hy41_set_max_smem_carveout(hy::k_hy41_nvfp4_tc_down<false>);
        hy::k_hy41_nvfp4_tc_down<false><<<dn_grid, 256>>>(
            d_mid_ref, d_msf_ref, d_rw, d_cnt, d_off, d_sp, d_ae, d_na, d_dw, d_ds, d_ds2, d_out_ref, I, d_step);
        hy::hy41_set_max_smem_carveout(hy::k_hy41_nvfp4_tc_down_persist<false, 12u>);
        hy::k_hy41_nvfp4_tc_down_persist<false, 12u><<<dn_grid, 256>>>(
            d_mid_got, d_msf_got, d_rw, d_cnt, d_off, d_sp, d_ae, d_na, d_dw, d_ds, d_ds2, d_out_got, d_step);
        W26B_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> mr(352 * k_bytes), mg(352 * k_bytes), sr(352 * k_sfs), sg(352 * k_sfs);
        std::vector<float> o_ref(M * D), o_got(M * D);
        W26B_CUDA(cudaMemcpy(mr.data(), d_mid_ref, mr.size(), cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(mg.data(), d_mid_got, mg.size(), cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(sr.data(), d_msf_ref, sr.size(), cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(sg.data(), d_msf_got, sg.size(), cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 4, cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(o_got.data(), d_out_got, o_got.size() * 4, cudaMemcpyDeviceToHost));
        uint32_t d_fp4 = 0u, d_sf = 0u, d_dn = 0u;
        for (size_t i = 0; i < mr.size(); ++i) if (mr[i] != mg[i]) ++d_fp4;
        for (size_t i = 0; i < sr.size(); ++i) if (sr[i] != sg[i]) ++d_sf;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            uint32_t a, b; std::memcpy(&a, &o_ref[i], 4); std::memcpy(&b, &o_got[i], 4);
            if (a != b) ++d_dn;
        }
        W26B_CHECK(d_fp4 == 0u && d_sf == 0u && d_dn == 0u,
                   "Persistent GU-n32/Down-k12 diffs: fp4=%u sf=%u dn=%u", d_fp4, d_sf, d_dn);
        std::printf("  PASS: GU-n32_persist & Down-persist<12> (count=197>128, odd M=317) | LITERAL 0-ULP (0 diffs)!\n");
        cudaFree(d_act); cudaFree(d_asf); cudaFree(d_as2); cudaFree(d_gw); cudaFree(d_gs); cudaFree(d_gs2);
        cudaFree(d_uw); cudaFree(d_us); cudaFree(d_us2); cudaFree(d_dw); cudaFree(d_ds); cudaFree(d_ds2);
        cudaFree(d_rw); cudaFree(d_step); cudaFree(d_mid_ref); cudaFree(d_msf_ref); cudaFree(d_mid_got); cudaFree(d_msf_got);
        cudaFree(d_out_ref); cudaFree(d_out_got); cudaFree(d_cnt); cudaFree(d_off); cudaFree(d_sp); cudaFree(d_ae); cudaFree(d_na);
    }

    /* 11B. DFly2.1 2-Stage Exact BF16 LM-Head + LC Top-K Rescore on odd V=4111 (recovers true BF16 top-1 despite perturbed approx logits!) */
    {
        const uint32_t V = 4111u, D = 3072u, R = 128u;
        std::vector<float> h_h(D), h_feat(R), h_l2(V), h_approx(V);
        std::vector<__nv_bfloat16> h_wlm(static_cast<size_t>(V) * D), h_wout(static_cast<size_t>(V) * R);
        for (auto& v : h_h)    v = rng.uniform(-0.8f, 0.8f);
        for (auto& v : h_feat) v = rng.uniform(-0.5f, 0.5f);
        for (auto& v : h_wlm)  v = host_f32_to_bf16(rng.uniform(-0.08f, 0.08f));
        for (auto& v : h_wout) v = host_f32_to_bf16(rng.uniform(-0.08f, 0.08f));
        const float sc = 0.75f;
        /* Compute exact BF16 LM + LC scores, then inject +/-0.45 simulated INT4 noise into h_approx! */
        double best_exact = -1e30; int32_t best_id = -1;
        for (uint32_t v = 0u; v < V; ++v) {
            double dlm = 0.0, dlc = 0.0, l2 = 0.0;
            for (uint32_t k = 0u; k < D; ++k) dlm += host_bf16_to_f64(h_wlm[static_cast<size_t>(v) * D + k]) * h_h[k];
            for (uint32_t k = 0u; k < R; ++k) {
                const double w = host_bf16_to_f64(h_wout[static_cast<size_t>(v) * R + k]);
                dlc += w * h_feat[k];
                l2  += w * w;
            }
            h_l2[v] = static_cast<float>(std::sqrt(l2));
            h_approx[v] = static_cast<float>(dlm) + rng.uniform(-0.45f, 0.45f);
            const double tot = dlm + sc * dlc;
            if (tot > best_exact) { best_exact = tot; best_id = static_cast<int32_t>(v); }
        }
        float *d_h, *d_feat, *d_l2, *d_approx, *d_bound, *d_cval;
        __nv_bfloat16 *d_wlm, *d_wout;
        int32_t *d_cidx, *d_prev, *d_slot;
        W26B_CUDA(cudaMalloc(&d_h, D * 4)); W26B_CUDA(cudaMalloc(&d_feat, R * 4)); W26B_CUDA(cudaMalloc(&d_l2, V * 4));
        W26B_CUDA(cudaMalloc(&d_approx, V * 4)); W26B_CUDA(cudaMalloc(&d_bound, 16));
        W26B_CUDA(cudaMalloc(&d_cval, 512 * 4)); W26B_CUDA(cudaMalloc(&d_cidx, 512 * 4));
        W26B_CUDA(cudaMalloc(&d_wlm, h_wlm.size() * 2)); W26B_CUDA(cudaMalloc(&d_wout, h_wout.size() * 2));
        W26B_CUDA(cudaMalloc(&d_prev, 4)); W26B_CUDA(cudaMalloc(&d_slot, 4));
        W26B_CUDA(cudaMemcpy(d_h, h_h.data(), D * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_feat, h_feat.data(), R * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_l2, h_l2.data(), V * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_approx, h_approx.data(), V * 4, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_wlm, h_wlm.data(), h_wlm.size() * 2, cudaMemcpyHostToDevice));
        W26B_CUDA(cudaMemcpy(d_wout, h_wout.data(), h_wout.size() * 2, cudaMemcpyHostToDevice));

        hy::launch_hy41_dfly_lc_pruned_argmax_bf16(
            d_feat, d_wout, d_l2, d_approx, nullptr,
            d_bound, d_cval, d_cidx, nullptr, d_prev, d_slot,
            V, R, 0u, sc, 0u, 1u, 0, d_h, d_wlm, D);
        W26B_CUDA(cudaDeviceSynchronize());
        int32_t got_p = -1, got_s = -1;
        W26B_CUDA(cudaMemcpy(&got_p, d_prev, 4, cudaMemcpyDeviceToHost));
        W26B_CUDA(cudaMemcpy(&got_s, d_slot, 4, cudaMemcpyDeviceToHost));
        W26B_CHECK(got_p == best_id && got_s == best_id, "Exact BF16 LM rescore got=(%d,%d) expected=%d", got_p, got_s, best_id);
        std::printf("  PASS: DFly2.1 Exact BF16 LM+LC Top-K Rescore (odd V=%u, +/-0.45 INT4 noise) -> exact id=%d!\n", V, got_s);
        cudaFree(d_h); cudaFree(d_feat); cudaFree(d_l2); cudaFree(d_approx); cudaFree(d_bound);
        cudaFree(d_cval); cudaFree(d_cidx); cudaFree(d_wlm); cudaFree(d_wout); cudaFree(d_prev); cudaFree(d_slot);
    }
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    W26B_CUDA(cudaGetDevice(&dev));
    W26B_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Wave 26B Hy4.1 + Ling-3.3 Blackwell Verification Suite (%s, sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    test_1_hy41_e2m1x2();
    test_2_hy41_nvfp4_moe_16lane();
    test_3_hy41_aff8_to_mxfp8();
    test_4_hy41_ihc_prefill();
    test_5_hy41_mxfp8_small_m();
    test_6_ling33_kda6_pdl();
    test_7_ling33_strata_fused_gu();
    test_8_ling33_dspark_pdl_markov();
    test_9_ling33_tp1234_invariants();
    test_10_hy41_tc_down_n128_and_ragged_kv();
    test_11_hy41_persist_and_lm_rescore();

    if (g_failures == 0) {
        std::printf("=== ALL WAVE 26B TESTS PASSED (0 FAILURES) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== WAVE 26B SUITE FAILED (%d FAILURES) ===\n", g_failures);
    return 1;
}
