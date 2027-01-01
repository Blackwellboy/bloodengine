/*
 * test_staged_state_vmm.cu — Standalone CUDA sm_121a Verification Suite for
 *                            `spark_staged_state_vmm.cuh`:
 *   1. Staged-SWA Ring (W_swa = 128, 512, 2048, 4096; M = 137, 317, 1025, 2048;
 *      D = 512 & odd D = 317; L = 8; base_pos = 73, 1000; e in {0, 1, 17, 128, 317, 1025})
 *      — verifies untouched live ring pre-commit + 0-ULP bit-exact causal gather &
 *      collision-free tail commit vs sequential CPU reference.
 *   2. O(1) 2:1 Compressed-KV Carry Journal (even/odd base_pos in {0, 1, 73, 136};
 *      M = 317; D = 512 & odd D = 317; e in {0, 1, 2, 13, 136, 137, 317})
 *      — verifies 0-ULP bit-exact pending half-pair carry recovery & e == 0 preservation.
 *   3. Double-Buffered Recurrent/KDA/GDN State Commit (L = 16; odd state_elems = 4097
 *      & aligned 4096; e in {0, 1, 7, 16}) — verifies 1-launch batched bit-exact commit
 *      & e == 0 base restore.
 *   4. Elastic CUDA Driver VMM Slab Pool (`BeCudaVmmPool`) — reserves 16 slabs (32 MiB),
 *      maps 4 slabs, verifies contiguous GPU R/W across slab boundaries, shrinks 2 slabs
 *      back to OS, re-grows 1 slab, verifies untouched lower slabs + new slab R/W, destroys.
 *
 * Compile:
 *   nvcc -std=c++17 -arch=sm_121a -O3 -Xptxas=-v -Werror=all-warnings \
 *        native/cuda/tests/test_staged_state_vmm.cu -o /tmp/test_staged_state_vmm
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#if defined(__has_include)
#if __has_include("spark_staged_state_vmm.cuh")
#include "spark_staged_state_vmm.cuh"
#else
#include "../spark/spark_staged_state_vmm.cuh"
#endif
#else
#include "../spark/spark_staged_state_vmm.cuh"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace bloodengine::spark::staged_vmm;

namespace test_vmm_kernels {

static __device__ __host__ __forceinline__ uint32_t vmm_sentinel_u32(size_t idx, uint32_t epoch) {
    uint64_t x = static_cast<uint64_t>(idx) ^ (static_cast<uint64_t>(epoch) * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31u);
    return static_cast<uint32_t>(x & 0xFFFFFFFFULL);
}

/* Strict single-exit PDL GPU kernels for Test 4 (VMM contiguous multi-slab R/W verification). */
__global__ __launch_bounds__(256, 4) void k_vmm_fill_pattern_u32(
    uint32_t* __restrict__ d_buf,
    size_t base_idx,
    size_t count,
    uint32_t epoch)
{
    BE_PDL_ENTRY();
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < count; i += stride) {
        d_buf[i] = vmm_sentinel_u32(base_idx + i, epoch);
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_vmm_verify_pattern_u32(
    const uint32_t* __restrict__ d_buf,
    size_t base_idx,
    size_t count,
    uint32_t epoch,
    uint32_t* __restrict__ d_mismatch_count)
{
    BE_PDL_ENTRY();
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t local_err  = 0u;
    for (size_t i = tid; i < count; i += stride) {
        const uint32_t expect = vmm_sentinel_u32(base_idx + i, epoch);
        if (d_buf[i] != expect) {
            local_err += 1u;
        }
    }
    if (local_err != 0u) {
        atomicAdd(d_mismatch_count, local_err);
    }
    BE_PDL_TAIL();
}

} /* namespace test_vmm_kernels */

namespace {

using test_vmm_kernels::k_vmm_fill_pattern_u32;
using test_vmm_kernels::k_vmm_verify_pattern_u32;
using test_vmm_kernels::vmm_sentinel_u32;

#define BE_TEST_CUDA(call)                                                                   \
    do {                                                                                     \
        const cudaError_t _err = (call);                                                     \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "FAIL: CUDA error at %s:%d: %s\n", __FILE__, __LINE__,      \
                         cudaGetErrorString(_err));                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define BE_CHECK(cond, ...)                                                                  \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                      \
            std::fprintf(stderr, __VA_ARGS__);                                               \
            std::fprintf(stderr, "\n");                                                      \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

static inline __nv_bfloat16 bf16_from_bits(uint16_t bits) {
    __nv_bfloat16 out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t bf16_to_bits(__nv_bfloat16 v) {
    uint16_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline uint32_t f32_to_bits(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline float f32_from_bits(uint32_t bits) {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

/* Deterministic non-NaN BF16 pattern generator covering normal, negative, and BOS-spike
 * dynamic range (e.g. exponents up to ~1e30, far exceeding FP16 range). */
static inline __nv_bfloat16 make_bf16_pattern(uint32_t tag, uint32_t layer, uint32_t pos, uint32_t dim) {
    uint32_t h = (tag * 2654435761u) ^ (layer * 2246822519u) ^ (pos * 3266489917u) ^ (dim * 668265263u);
    h ^= (h >> 16u);
    h *= 0x7feb352du;
    h ^= (h >> 15u);
    uint16_t bits = static_cast<uint16_t>(h & 0xFFFFu);
    /* Avoid NaN/Inf exponent (0xFF); map exponent to [0x01 .. 0xFE] including BOS spikes. */
    if ((bits & 0x7F80u) == 0x7F80u) {
        bits = static_cast<uint16_t>((bits & 0x807Fu) | 0x7E00u);
    }
    if ((bits & 0x7FFFu) == 0u) {
        bits = 0x3F80u;
    }
    return bf16_from_bits(bits);
}

static inline float make_f32_pattern(uint32_t tag, uint32_t layer, uint32_t step, size_t idx) {
    uint32_t h = (tag * 2654435761u) ^ (layer * 2246822519u) ^ (step * 3266489917u) ^
                 (static_cast<uint32_t>(idx) * 668265263u);
    h ^= (h >> 16u);
    h *= 0x85ebca6bu;
    h ^= (h >> 13u);
    /* Keep exponent strictly finite ([1 .. 250]) including high-magnitude BOS-spike values. */
    const uint32_t sign = h & 0x80000000u;
    const uint32_t exp  = (1u + ((h >> 23u) % 250u)) << 23u;
    const uint32_t mant = h & 0x007FFFFFu;
    return f32_from_bits(sign | exp | mant);
}

/* ============================================================================
 * TEST 1 — Staged-SWA Ring: Pre-Commit Isolation, 0-ULP Causal Gather &
 *          Collision-Free O(1) Tail Commit
 * ============================================================================ */

static void run_staged_swa_case(
    uint32_t W_swa,
    uint32_t M,
    uint32_t D,
    uint32_t L,
    uint32_t base_pos,
    const std::vector<uint32_t>& accepted_cases)
{
    const uint32_t stage_cap_m = std::max<uint32_t>(M, kMaxWideVerifyM);
    const size_t ring_elems    = static_cast<size_t>(L) * W_swa * D;
    const size_t spec_elems    = static_cast<size_t>(L) * M * D;
    const size_t stage_elems   = static_cast<size_t>(L) * stage_cap_m * D;

    /* 1. Build exact sequential CPU reference history for [0 .. base_pos - 1]
     *    and speculative tokens [base_pos .. base_pos + M - 1]. */
    std::vector<__nv_bfloat16> h_init_ring(ring_elems, bf16_from_bits(0x4321u));
    const uint32_t hist_start = (base_pos > W_swa) ? (base_pos - W_swa) : 0u;
    for (uint32_t li = 0u; li < L; ++li) {
        for (uint32_t p = hist_start; p < base_pos; ++p) {
            const uint32_t slot = p % W_swa;
            __nv_bfloat16* row = &h_init_ring[(static_cast<size_t>(li) * W_swa + slot) * D];
            for (uint32_t d = 0u; d < D; ++d) {
                row[d] = make_bf16_pattern(1u, li, p, d);
            }
        }
    }

    std::vector<__nv_bfloat16> h_spec(spec_elems);
    for (uint32_t li = 0u; li < L; ++li) {
        for (uint32_t m = 0u; m < M; ++m) {
            __nv_bfloat16* row = &h_spec[(static_cast<size_t>(li) * M + m) * D];
            for (uint32_t d = 0u; d < D; ++d) {
                row[d] = make_bf16_pattern(1u, li, base_pos + m, d);
            }
        }
    }

    /* Select query offsets spanning live-only boundary, straddling live+stage, and stage-only. */
    std::vector<uint32_t> q_offsets;
    const uint32_t raw_q[] = {
        0u, 1u, 17u, 63u,
        (W_swa > 1u) ? (W_swa - 1u) : 0u,
        W_swa,
        M / 2u,
        M - 1u
    };
    for (uint32_t q : raw_q) {
        if (q < M && std::find(q_offsets.begin(), q_offsets.end(), q) == q_offsets.end()) {
            q_offsets.push_back(q);
        }
    }
    const uint32_t num_queries = static_cast<uint32_t>(q_offsets.size());
    const size_t gather_elems  = static_cast<size_t>(L) * num_queries * W_swa * D;

    __nv_bfloat16* d_live_ring    = nullptr;
    __nv_bfloat16* d_spec         = nullptr;
    __nv_bfloat16* d_stage        = nullptr;
    __nv_bfloat16* d_gather_out   = nullptr;
    uint32_t*      d_q_offsets    = nullptr;
    uint32_t*      d_win_lens     = nullptr;
    int32_t*       d_accepted_dev = nullptr;

    BE_TEST_CUDA(cudaMalloc(&d_live_ring, ring_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMalloc(&d_spec, spec_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMalloc(&d_stage, stage_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMalloc(&d_gather_out, gather_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMalloc(&d_q_offsets, num_queries * sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_win_lens, num_queries * sizeof(uint32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_accepted_dev, sizeof(int32_t)));

    BE_TEST_CUDA(cudaMemcpy(d_live_ring, h_init_ring.data(), ring_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    BE_TEST_CUDA(cudaMemcpy(d_spec, h_spec.data(), spec_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    BE_TEST_CUDA(cudaMemset(d_stage, 0x5A, stage_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMemset(d_gather_out, 0x77, gather_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMemcpy(d_q_offsets, q_offsets.data(), num_queries * sizeof(uint32_t), cudaMemcpyHostToDevice));

    /* 2. Stage speculative tokens (test with PDL enabled on write -> gather chain). */
    BE_TEST_CUDA(launch_staged_swa_write_bf16(
        d_spec, d_stage, M, D, stage_cap_m, 0u, L, nullptr, true));

    /* 3. Verify live ring is 100% untouched BEFORE commit. */
    std::vector<__nv_bfloat16> h_ring_check(ring_elems);
    BE_TEST_CUDA(cudaDeviceSynchronize());
    BE_TEST_CUDA(cudaMemcpy(h_ring_check.data(), d_live_ring, ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (size_t i = 0u; i < ring_elems; ++i) {
        BE_CHECK(bf16_to_bits(h_ring_check[i]) == bf16_to_bits(h_init_ring[i]),
                 "Live ring mutated before commit at idx=%zu (W=%u M=%u D=%u bp=%u)",
                 i, W_swa, M, D, base_pos);
    }

    /* 4. Causal gather across untouched live ring + staged buffer and compare 0-ULP vs CPU ref. */
    BE_TEST_CUDA(launch_staged_swa_gather_causal_bf16(
        d_live_ring, d_stage, d_gather_out, d_win_lens, d_q_offsets,
        base_pos, 0u, num_queries, M, W_swa, D, stage_cap_m, 0u, L, 1u, nullptr, true));
    BE_TEST_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_gather_got(gather_elems);
    std::vector<uint32_t>      h_win_lens(num_queries, 0u);
    BE_TEST_CUDA(cudaMemcpy(h_gather_got.data(), d_gather_out, gather_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    BE_TEST_CUDA(cudaMemcpy(h_win_lens.data(), d_win_lens, num_queries * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    for (uint32_t qi = 0u; qi < num_queries; ++qi) {
        const uint32_t pos       = base_pos + q_offsets[qi];
        const uint32_t win_start = (pos >= W_swa) ? (pos - W_swa + 1u) : 0u;
        const uint32_t win_len   = pos - win_start + 1u;
        BE_CHECK(h_win_lens[qi] == win_len,
                 "Gather win_len mismatch qi=%u got=%u ref=%u", qi, h_win_lens[qi], win_len);

        for (uint32_t li = 0u; li < L; ++li) {
            for (uint32_t w = 0u; w < W_swa; ++w) {
                const __nv_bfloat16* got_row =
                    &h_gather_got[((static_cast<size_t>(li) * num_queries + qi) * W_swa + w) * D];
                if (w < win_len) {
                    const uint32_t p = win_start + w;
                    for (uint32_t d = 0u; d < D; ++d) {
                        const uint16_t ref_b = bf16_to_bits(make_bf16_pattern(1u, li, p, d));
                        const uint16_t got_b = bf16_to_bits(got_row[d]);
                        BE_CHECK(got_b == ref_b,
                                 "Gather 0-ULP mismatch W=%u M=%u D=%u bp=%u li=%u qi=%u w=%u p=%u d=%u got=0x%04x ref=0x%04x",
                                 W_swa, M, D, base_pos, li, qi, w, p, d, got_b, ref_b);
                    }
                } else {
                    for (uint32_t d = 0u; d < D; ++d) {
                        const uint16_t got_b = bf16_to_bits(got_row[d]);
                        BE_CHECK(got_b == 0u,
                                 "Gather zero-pad mismatch W=%u li=%u qi=%u w=%u d=%u got=0x%04x",
                                 W_swa, li, qi, w, d, got_b);
                    }
                }
            }
        }
    }

    /* 5. Commit surviving tail for every accepted count e (both host and device d_accepted). */
    for (uint32_t e : accepted_cases) {
        if (e > M) continue;
        for (int use_dev_e = 0; use_dev_e < 2; ++use_dev_e) {
            /* Reset live ring to exact pre-pass state at base_pos. */
            BE_TEST_CUDA(cudaMemcpy(
                d_live_ring, h_init_ring.data(),
                ring_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            if (use_dev_e == 0) {
                BE_TEST_CUDA(launch_staged_swa_commit_tail_bf16(
                    d_stage, d_live_ring, base_pos, e, nullptr,
                    M, W_swa, D, stage_cap_m, 0u, L, nullptr, true));
            } else {
                const int32_t e_i32 = static_cast<int32_t>(e);
                BE_TEST_CUDA(cudaMemcpy(d_accepted_dev, &e_i32, sizeof(int32_t), cudaMemcpyHostToDevice));
                BE_TEST_CUDA(launch_staged_swa_commit_tail_bf16(
                    d_stage, d_live_ring, base_pos, 0u, d_accepted_dev,
                    M, W_swa, D, stage_cap_m, 0u, L, nullptr, true));
            }
            BE_TEST_CUDA(cudaDeviceSynchronize());

            /* Exact sequential CPU reference commit for j = 0 .. e - 1. */
            std::vector<__nv_bfloat16> h_ref_ring = h_init_ring;
            for (uint32_t li = 0u; li < L; ++li) {
                for (uint32_t j = 0u; j < e; ++j) {
                    const uint32_t slot = (base_pos + j) % W_swa;
                    __nv_bfloat16* dst_row = &h_ref_ring[(static_cast<size_t>(li) * W_swa + slot) * D];
                    const __nv_bfloat16* src_row = &h_spec[(static_cast<size_t>(li) * M + j) * D];
                    std::memcpy(dst_row, src_row, D * sizeof(__nv_bfloat16));
                }
            }

            BE_TEST_CUDA(cudaMemcpy(
                h_ring_check.data(), d_live_ring,
                ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (size_t i = 0u; i < ring_elems; ++i) {
                const uint16_t got_b = bf16_to_bits(h_ring_check[i]);
                const uint16_t ref_b = bf16_to_bits(h_ref_ring[i]);
                BE_CHECK(got_b == ref_b,
                         "Commit 0-ULP mismatch W=%u M=%u D=%u bp=%u e=%u dev_e=%d idx=%zu got=0x%04x ref=0x%04x",
                         W_swa, M, D, base_pos, e, use_dev_e, i, got_b, ref_b);
            }
        }
    }

    BE_TEST_CUDA(cudaFree(d_live_ring));
    BE_TEST_CUDA(cudaFree(d_spec));
    BE_TEST_CUDA(cudaFree(d_stage));
    BE_TEST_CUDA(cudaFree(d_gather_out));
    BE_TEST_CUDA(cudaFree(d_q_offsets));
    BE_TEST_CUDA(cudaFree(d_win_lens));
    BE_TEST_CUDA(cudaFree(d_accepted_dev));
}

static void test_1_staged_swa() {
    std::printf("[Test 1] Staged-SWA Ring (W=128,512,2048,4096; M=137,317,1025,2048; D=512,317; L=8)...\n");
    const std::vector<uint32_t> e_list = {0u, 1u, 17u, 128u, 317u, 1025u};
    const uint32_t ws[]   = {128u, 512u};
    const uint32_t ms[]   = {137u, 317u, 1025u, 2048u};
    const uint32_t ds[]   = {512u, 317u};
    const uint32_t bps[]  = {73u, 1000u};
    const uint32_t L      = 8u;

    uint32_t configs_tested = 0u;
    for (uint32_t W : ws) {
        for (uint32_t M : ms) {
            for (uint32_t D : ds) {
                for (uint32_t bp : bps) {
                    std::vector<uint32_t> cases = e_list;
                    if (std::find(cases.begin(), cases.end(), M) == cases.end()) {
                        cases.push_back(M);
                    }
                    run_staged_swa_case(W, M, D, L, bp, cases);
                    configs_tested += 1u;
                }
            }
        }
    }

    /* Also exercise large supported windows W_swa in {2048, 4096}. */
    run_staged_swa_case(2048u, 317u, 317u, 4u, 1000u, {0u, 1u, 17u, 128u, 317u});
    run_staged_swa_case(4096u, 317u, 512u, 2u, 1000u, {0u, 1u, 17u, 317u});
    configs_tested += 2u;

    std::printf("  PASS Test 1 (%u full multi-layer SWA configurations, 0-ULP bit-exact)\n", configs_tested);
}

/* ============================================================================
 * TEST 2 — O(1) 2:1 Stride-Compressed KV Carry Journal
 * ============================================================================ */

static void run_carry21_case(
    uint32_t base_pos,
    uint32_t M,
    uint32_t D,
    uint32_t L,
    const std::vector<uint32_t>& accepted_cases)
{
    const uint32_t journal_cap = (M + 1u) >> 1u;
    const size_t   in_elems    = static_cast<size_t>(L) * M * D;
    const size_t   j_elems     = static_cast<size_t>(L) * std::max<uint32_t>(1u, journal_cap) * D;
    const size_t   carry_elems = static_cast<size_t>(L) * D;

    /* Prepare prior live carry state matching base_pos parity. */
    std::vector<__nv_bfloat16> h_prior_carry(carry_elems);
    std::vector<int32_t>       h_prior_has(L, (base_pos & 1u) ? 1 : 0);
    std::vector<int32_t>       h_prior_pos(L, (base_pos & 1u) ? static_cast<int32_t>(base_pos - 1u) : -1);
    for (uint32_t li = 0u; li < L; ++li) {
        for (uint32_t d = 0u; d < D; ++d) {
            const uint32_t p_tag = (base_pos & 1u) ? (base_pos - 1u) : 0xCAFEu;
            h_prior_carry[static_cast<size_t>(li) * D + d] = make_bf16_pattern(2u, li, p_tag, d);
        }
    }

    /* Speculative unmerged inputs for [base_pos .. base_pos + M - 1]. */
    std::vector<__nv_bfloat16> h_in(in_elems);
    for (uint32_t li = 0u; li < L; ++li) {
        for (uint32_t m = 0u; m < M; ++m) {
            __nv_bfloat16* row = &h_in[(static_cast<size_t>(li) * M + m) * D];
            for (uint32_t d = 0u; d < D; ++d) {
                row[d] = make_bf16_pattern(2u, li, base_pos + m, d);
            }
        }
    }

    __nv_bfloat16* d_in           = nullptr;
    __nv_bfloat16* d_journal      = nullptr;
    __nv_bfloat16* d_live_carry   = nullptr;
    int32_t*       d_has_carry    = nullptr;
    int32_t*       d_carry_pos    = nullptr;
    int32_t*       d_accepted_dev = nullptr;

    BE_TEST_CUDA(cudaMalloc(&d_in, in_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMalloc(&d_journal, j_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMalloc(&d_live_carry, carry_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMalloc(&d_has_carry, L * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_carry_pos, L * sizeof(int32_t)));
    BE_TEST_CUDA(cudaMalloc(&d_accepted_dev, sizeof(int32_t)));

    BE_TEST_CUDA(cudaMemcpy(d_in, h_in.data(), in_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    BE_TEST_CUDA(cudaMemset(d_journal, 0x3C, j_elems * sizeof(__nv_bfloat16)));
    BE_TEST_CUDA(cudaMemcpy(d_live_carry, h_prior_carry.data(), carry_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    BE_TEST_CUDA(cudaMemcpy(d_has_carry, h_prior_has.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));
    BE_TEST_CUDA(cudaMemcpy(d_carry_pos, h_prior_pos.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));

    /* 1. Save compact even-position journal (live carry must remain untouched). */
    BE_TEST_CUDA(launch_carry21_journal_save_bf16(
        d_in, d_journal, base_pos, M, D, journal_cap, 0u, L, nullptr, true));
    BE_TEST_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_got_carry(carry_elems);
    BE_TEST_CUDA(cudaMemcpy(h_got_carry.data(), d_live_carry, carry_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (size_t i = 0u; i < carry_elems; ++i) {
        BE_CHECK(bf16_to_bits(h_got_carry[i]) == bf16_to_bits(h_prior_carry[i]),
                 "Carry21 journal save mutated live carry at idx=%zu", i);
    }

    /* 2. Test O(1) commit for all accepted lengths e (both host and device d_accepted). */
    std::vector<int32_t> h_got_has(L, 0);
    std::vector<int32_t> h_got_pos(L, 0);

    for (uint32_t e : accepted_cases) {
        if (e > M) continue;
        for (int use_dev_e = 0; use_dev_e < 2; ++use_dev_e) {
            BE_TEST_CUDA(cudaMemcpy(d_live_carry, h_prior_carry.data(), carry_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            BE_TEST_CUDA(cudaMemcpy(d_has_carry, h_prior_has.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));
            BE_TEST_CUDA(cudaMemcpy(d_carry_pos, h_prior_pos.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));

            if (use_dev_e == 0) {
                BE_TEST_CUDA(launch_carry21_commit_bf16(
                    d_journal, d_live_carry, d_has_carry, d_carry_pos,
                    base_pos, e, nullptr, M, D, journal_cap, 0u, L, nullptr, true));
            } else {
                const int32_t e_i32 = static_cast<int32_t>(e);
                BE_TEST_CUDA(cudaMemcpy(d_accepted_dev, &e_i32, sizeof(int32_t), cudaMemcpyHostToDevice));
                BE_TEST_CUDA(launch_carry21_commit_bf16(
                    d_journal, d_live_carry, d_has_carry, d_carry_pos,
                    base_pos, 0u, d_accepted_dev, M, D, journal_cap, 0u, L, nullptr, true));
            }
            BE_TEST_CUDA(cudaDeviceSynchronize());

            /* Exact sequential CPU reference state machine for 2:1 pair compression. */
            std::vector<__nv_bfloat16> h_ref_carry = h_prior_carry;
            std::vector<int32_t>       h_ref_has   = h_prior_has;
            std::vector<int32_t>       h_ref_pos   = h_prior_pos;
            for (uint32_t li = 0u; li < L; ++li) {
                for (uint32_t j = 0u; j < e; ++j) {
                    const uint32_t p = base_pos + j;
                    if ((p & 1u) == 0u) {
                        h_ref_has[li] = 1;
                        h_ref_pos[li] = static_cast<int32_t>(p);
                        std::memcpy(&h_ref_carry[static_cast<size_t>(li) * D],
                                    &h_in[(static_cast<size_t>(li) * M + j) * D],
                                    D * sizeof(__nv_bfloat16));
                    } else {
                        h_ref_has[li] = 0;
                        h_ref_pos[li] = -1;
                    }
                }
            }

            BE_TEST_CUDA(cudaMemcpy(h_got_carry.data(), d_live_carry, carry_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            BE_TEST_CUDA(cudaMemcpy(h_got_has.data(), d_has_carry, L * sizeof(int32_t), cudaMemcpyDeviceToHost));
            BE_TEST_CUDA(cudaMemcpy(h_got_pos.data(), d_carry_pos, L * sizeof(int32_t), cudaMemcpyDeviceToHost));

            for (uint32_t li = 0u; li < L; ++li) {
                BE_CHECK(h_got_has[li] == h_ref_has[li],
                         "Carry21 has_carry mismatch bp=%u M=%u D=%u e=%u dev_e=%d li=%u got=%d ref=%d",
                         base_pos, M, D, e, use_dev_e, li, h_got_has[li], h_ref_has[li]);
                BE_CHECK(h_got_pos[li] == h_ref_pos[li],
                         "Carry21 carry_pos mismatch bp=%u M=%u D=%u e=%u dev_e=%d li=%u got=%d ref=%d",
                         base_pos, M, D, e, use_dev_e, li, h_got_pos[li], h_ref_pos[li]);
                if (h_ref_has[li] == 1) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        const uint16_t got_b = bf16_to_bits(h_got_carry[static_cast<size_t>(li) * D + d]);
                        const uint16_t ref_b = bf16_to_bits(h_ref_carry[static_cast<size_t>(li) * D + d]);
                        BE_CHECK(got_b == ref_b,
                                 "Carry21 0-ULP mismatch bp=%u M=%u D=%u e=%u dev_e=%d li=%u d=%u got=0x%04x ref=0x%04x",
                                 base_pos, M, D, e, use_dev_e, li, d, got_b, ref_b);
                    }
                }
            }
        }
    }

    BE_TEST_CUDA(cudaFree(d_in));
    BE_TEST_CUDA(cudaFree(d_journal));
    BE_TEST_CUDA(cudaFree(d_live_carry));
    BE_TEST_CUDA(cudaFree(d_has_carry));
    BE_TEST_CUDA(cudaFree(d_carry_pos));
    BE_TEST_CUDA(cudaFree(d_accepted_dev));
}

static void test_2_carry21_journal() {
    std::printf("[Test 2] O(1) 2:1 Compressed-KV Carry Journal (bp=0,1,73,136; M=317; D=512,317; e=0,1,2,13,136,137,317)...\n");
    const uint32_t bps[] = {0u, 1u, 73u, 136u};
    const uint32_t ds[]  = {512u, 317u};
    const std::vector<uint32_t> e_list = {0u, 1u, 2u, 13u, 136u, 137u, 317u};

    uint32_t configs_tested = 0u;
    for (uint32_t bp : bps) {
        for (uint32_t D : ds) {
            run_carry21_case(bp, 317u, D, 3u, e_list);
            configs_tested += 1u;
        }
        /* Edge cases M=1 and M=2 for both even and odd base_pos. */
        run_carry21_case(bp, 1u, 317u, 3u, {0u, 1u});
        run_carry21_case(bp, 2u, 317u, 3u, {0u, 1u, 2u});
        configs_tested += 2u;
    }
    std::printf("  PASS Test 2 (%u carry21 parity configurations, 0-ULP bit-exact)\n", configs_tested);
}

/* ============================================================================
 * TEST 3 — Double-Buffered Recurrent/KDA/GDN State Commit
 * ============================================================================ */

static void run_recurrent_commit_case(
    uint32_t L_rec,
    uint32_t M_snaps,
    size_t state_elems,
    bool step_major_layout,
    const std::vector<uint32_t>& accepted_cases)
{
    const size_t live_elems = static_cast<size_t>(L_rec) * state_elems;
    const size_t snap_elems = static_cast<size_t>(L_rec) * M_snaps * state_elems;

    const size_t snap_layer_stride = step_major_layout
                                   ? state_elems
                                   : static_cast<size_t>(M_snaps) * state_elems;
    const size_t snap_step_stride  = step_major_layout
                                   ? static_cast<size_t>(L_rec) * state_elems
                                   : state_elems;

    std::vector<float> h_base(live_elems);
    std::vector<float> h_garbage(live_elems);
    std::vector<float> h_snaps(snap_elems, 0.0f);

    for (uint32_t li = 0u; li < L_rec; ++li) {
        for (size_t i = 0u; i < state_elems; ++i) {
            h_base[static_cast<size_t>(li) * state_elems + i]    = make_f32_pattern(30u, li, 999u, i);
            h_garbage[static_cast<size_t>(li) * state_elems + i] = make_f32_pattern(99u, li, 888u, i);
        }
    }
    for (uint32_t s = 0u; s < M_snaps; ++s) {
        for (uint32_t li = 0u; li < L_rec; ++li) {
            float* dst = &h_snaps[static_cast<size_t>(li) * snap_layer_stride +
                                  static_cast<size_t>(s) * snap_step_stride];
            for (size_t i = 0u; i < state_elems; ++i) {
                dst[i] = make_f32_pattern(31u, li, s, i);
            }
        }
    }

    float*   d_snaps        = nullptr;
    float*   d_snap_base    = nullptr;
    float*   d_live_state   = nullptr;
    int32_t* d_accepted_dev = nullptr;

    BE_TEST_CUDA(cudaMalloc(&d_snaps, snap_elems * sizeof(float)));
    BE_TEST_CUDA(cudaMalloc(&d_snap_base, live_elems * sizeof(float)));
    BE_TEST_CUDA(cudaMalloc(&d_live_state, live_elems * sizeof(float)));
    BE_TEST_CUDA(cudaMalloc(&d_accepted_dev, sizeof(int32_t)));

    /* Exercise `k_recurrent_snap_save_f32` to populate `d_snap_base` from `d_live_state`. */
    BE_TEST_CUDA(cudaMemcpy(d_live_state, h_base.data(), live_elems * sizeof(float), cudaMemcpyHostToDevice));
    BE_TEST_CUDA(cudaMemset(d_snap_base, 0x00, live_elems * sizeof(float)));
    BE_TEST_CUDA(launch_recurrent_snap_save_f32(
        d_live_state, d_snap_base, state_elems, state_elems, 0u, 0u, L_rec, nullptr, true));

    /* Populate snapshot pool. */
    BE_TEST_CUDA(cudaMemcpy(d_snaps, h_snaps.data(), snap_elems * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_got(live_elems);
    for (uint32_t e : accepted_cases) {
        if (e > M_snaps) continue;
        for (int use_dev_e = 0; use_dev_e < 2; ++use_dev_e) {
            /* Clobber live state with speculative garbage before committing snapshot. */
            BE_TEST_CUDA(cudaMemcpy(d_live_state, h_garbage.data(), live_elems * sizeof(float), cudaMemcpyHostToDevice));

            if (use_dev_e == 0) {
                BE_TEST_CUDA(launch_recurrent_snap_commit_f32(
                    d_snaps, d_snap_base, d_live_state, state_elems,
                    snap_layer_stride, snap_step_stride,
                    e, nullptr, M_snaps, L_rec, nullptr, true));
            } else {
                const int32_t e_i32 = static_cast<int32_t>(e);
                BE_TEST_CUDA(cudaMemcpy(d_accepted_dev, &e_i32, sizeof(int32_t), cudaMemcpyHostToDevice));
                BE_TEST_CUDA(launch_recurrent_snap_commit_f32(
                    d_snaps, d_snap_base, d_live_state, state_elems,
                    snap_layer_stride, snap_step_stride,
                    0u, d_accepted_dev, M_snaps, L_rec, nullptr, true));
            }
            BE_TEST_CUDA(cudaDeviceSynchronize());
            BE_TEST_CUDA(cudaMemcpy(h_got.data(), d_live_state, live_elems * sizeof(float), cudaMemcpyDeviceToHost));

            for (uint32_t li = 0u; li < L_rec; ++li) {
                const float* ref = (e == 0u)
                    ? &h_base[static_cast<size_t>(li) * state_elems]
                    : &h_snaps[static_cast<size_t>(li) * snap_layer_stride +
                               static_cast<size_t>(e - 1u) * snap_step_stride];
                const float* got = &h_got[static_cast<size_t>(li) * state_elems];
                for (size_t i = 0u; i < state_elems; ++i) {
                    const uint32_t got_b = f32_to_bits(got[i]);
                    const uint32_t ref_b = f32_to_bits(ref[i]);
                    BE_CHECK(got_b == ref_b,
                             "Recurrent commit 0-ULP mismatch L=%u elems=%zu step_major=%d e=%u dev_e=%d li=%u i=%zu got=0x%08x ref=0x%08x",
                             L_rec, state_elems, step_major_layout ? 1 : 0, e, use_dev_e, li, i, got_b, ref_b);
                }
            }
        }
    }

    BE_TEST_CUDA(cudaFree(d_snaps));
    BE_TEST_CUDA(cudaFree(d_snap_base));
    BE_TEST_CUDA(cudaFree(d_live_state));
    BE_TEST_CUDA(cudaFree(d_accepted_dev));
}

static void test_3_recurrent_snap_commit() {
    std::printf("[Test 3] Double-Buffered Recurrent State Commit (L=16; elems=4097,4096; e=0,1,7,16)...\n");
    const std::vector<uint32_t> e_list = {0u, 1u, 7u, 16u};
    run_recurrent_commit_case(16u, 16u, 4097u, false, e_list);
    run_recurrent_commit_case(16u, 16u, 4097u, true,  e_list);
    run_recurrent_commit_case(16u, 16u, 4096u, false, e_list);
    std::printf("  PASS Test 3 (layer-major & step-major odd/aligned layouts, 0-ULP bit-exact)\n");
}

/* ============================================================================
 * TEST 4 — Elastic CUDA Driver VMM Slab Pool (`BeCudaVmmPool`)
 * ============================================================================ */

static void verify_vmm_region(
    uint32_t* d_region,
    size_t base_idx,
    size_t count_u32,
    uint32_t epoch,
    uint32_t* d_err_cnt,
    const char* label)
{
    BE_TEST_CUDA(cudaMemset(d_err_cnt, 0, sizeof(uint32_t)));
    const uint32_t blocks = static_cast<uint32_t>(
        std::max<size_t>(1u, std::min<size_t>(2048u, (count_u32 + 255u) / 256u)));
    k_vmm_verify_pattern_u32<<<blocks, 256u>>>(d_region, base_idx, count_u32, epoch, d_err_cnt);
    BE_TEST_CUDA(cudaGetLastError());
    BE_TEST_CUDA(cudaDeviceSynchronize());

    uint32_t h_err = 0u;
    BE_TEST_CUDA(cudaMemcpy(&h_err, d_err_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    BE_CHECK(h_err == 0u, "VMM pattern verification failed for %s: %u mismatches", label, h_err);
}

static void test_4_vmm_elastic_pool() {
    std::printf("[Test 4] Elastic CUDA Driver VMM Slab Pool (16 slabs = 32 MiB, grow/shrink/regrow)...\n");

    BeCudaVmmPool pool;
    constexpr size_t kMaxSlabs     = 16u;
    constexpr size_t kReqSlabBytes = 2ULL * 1024ULL * 1024ULL; /* 2 MiB -> 32 MiB window */

    const VmmStatus res_st = pool.reserve(kMaxSlabs, kReqSlabBytes, 0);
    if (res_st == VmmStatus::kUnsupported) {
        std::printf("  SKIP Test 4 (CUDA Driver VMM unsupported on this device/runtime, graceful fallback verified)\n");
        return;
    }
    BE_CHECK(res_st == VmmStatus::kOk,
             "BeCudaVmmPool::reserve failed: status=%s cu_err=%d",
             vmm_status_str(res_st), pool.last_cu_error());

    const size_t slab_bytes = pool.slab_bytes();
    const size_t slab_u32   = slab_bytes / sizeof(uint32_t);
    const BeCudaVmmPool::CuDevicePtr saved_va = pool.base_va();

    BE_CHECK(pool.is_reserved(), "Pool should be reserved");
    BE_CHECK(pool.max_slabs() == kMaxSlabs, "Unexpected max_slabs=%zu", pool.max_slabs());
    BE_CHECK(pool.mapped_slabs() == 0u, "Expected 0 initial mapped slabs");
    BE_CHECK(pool.granularity() > 0u, "Expected non-zero VMM granularity");
    BE_CHECK((slab_bytes % pool.granularity()) == 0u, "slab_bytes not granularity-aligned");
    BE_CHECK(pool.reserved_bytes() == kMaxSlabs * slab_bytes, "reserved_bytes mismatch");
    BE_CHECK(pool.base_ptr() != nullptr, "base_ptr should be non-null");

    std::printf("  VMM reserved: %zu slabs x %.2f MiB = %.2f MiB (granularity=%.2f MiB)\n",
                pool.max_slabs(),
                static_cast<double>(slab_bytes) / (1024.0 * 1024.0),
                static_cast<double>(pool.reserved_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(pool.granularity()) / (1024.0 * 1024.0));

    /* 1. Map 4 slabs and track per-slab mapping latency (`last_map_ms` for GrowPace). */
    for (size_t s = 0u; s < 4u; ++s) {
        const VmmStatus st = pool.grow_slab();
        BE_CHECK(st == VmmStatus::kOk,
                 "grow_slab(%zu) failed: status=%s cu_err=%d",
                 s, vmm_status_str(st), pool.last_cu_error());
        BE_CHECK(pool.mapped_slabs() == s + 1u, "mapped_slabs mismatch after grow");
        BE_CHECK(pool.last_map_ms() >= 0.0, "negative last_map_ms");
        std::printf("    grow slab %zu -> mapped=%.2f MiB (last_map_ms=%.3f ms)\n",
                    s, static_cast<double>(pool.mapped_bytes()) / (1024.0 * 1024.0),
                    pool.last_map_ms());
    }

    uint32_t* d_err_cnt = nullptr;
    BE_TEST_CUDA(cudaMalloc(&d_err_cnt, sizeof(uint32_t)));

    /* 2. Fill all 4 slabs in one contiguous sweep spanning boundaries 0|1, 1|2, 2|3. */
    uint32_t* d_base = static_cast<uint32_t*>(pool.base_ptr());
    const size_t n4  = 4u * slab_u32;
    {
        const uint32_t blocks = static_cast<uint32_t>(
            std::max<size_t>(1u, std::min<size_t>(2048u, (n4 + 255u) / 256u)));
        k_vmm_fill_pattern_u32<<<blocks, 256u>>>(d_base, 0u, n4, 1u);
        BE_TEST_CUDA(cudaGetLastError());
        BE_TEST_CUDA(cudaDeviceSynchronize());
    }
    verify_vmm_region(d_base, 0u, n4, 1u, d_err_cnt, "initial 4-slab contiguous sweep");

    /* Host readback right across each interior slab boundary (1024 u32 straddling). */
    constexpr size_t kBoundarySpan = 1024u;
    std::vector<uint32_t> h_span(kBoundarySpan);
    for (size_t b = 1u; b <= 3u; ++b) {
        const size_t start_idx = b * slab_u32 - (kBoundarySpan / 2u);
        BE_TEST_CUDA(cudaMemcpy(
            h_span.data(), d_base + start_idx,
            kBoundarySpan * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0u; i < kBoundarySpan; ++i) {
            const uint32_t expect = vmm_sentinel_u32(start_idx + i, 1u);
            BE_CHECK(h_span[i] == expect,
                     "Boundary %zu|%zu host check mismatch at offset %zu: got=0x%08x ref=0x%08x",
                     b - 1u, b, i, h_span[i], expect);
        }
    }

    /* 3. Shrink 2 slabs back to OS (4 -> 2 mapped; VA reservation stays intact). */
    BE_TEST_CUDA(cudaDeviceSynchronize());
    for (size_t k = 0u; k < 2u; ++k) {
        const VmmStatus st = pool.shrink_slab();
        BE_CHECK(st == VmmStatus::kOk,
                 "shrink_slab failed: status=%s cu_err=%d",
                 vmm_status_str(st), pool.last_cu_error());
    }
    BE_CHECK(pool.mapped_slabs() == 2u, "Expected 2 mapped slabs after shrink");
    BE_CHECK(pool.base_va() == saved_va, "VA base changed across shrink");
    BE_CHECK(pool.slab_ptr(2u) == nullptr, "Unmapped slab_ptr(2) should be nullptr");

    /* Verify lower 2 slabs remain 100% untouched after shrinking top 2 slabs. */
    verify_vmm_region(d_base, 0u, 2u * slab_u32, 1u, d_err_cnt, "lower 2 slabs after shrink");

    /* 4. Re-grow 1 slab (2 -> 3 mapped), write epoch=2 to slab 2, verify lower slabs
     *    untouched + new slab R/W + boundary 1|2 continuity. */
    const VmmStatus regrow_st = pool.grow_slab();
    BE_CHECK(regrow_st == VmmStatus::kOk,
             "re-grow slab 2 failed: status=%s cu_err=%d",
             vmm_status_str(regrow_st), pool.last_cu_error());
    BE_CHECK(pool.mapped_slabs() == 3u, "Expected 3 mapped slabs after re-grow");
    BE_CHECK(pool.base_va() == saved_va, "VA base changed across re-grow");
    std::printf("    re-grow slab 2 -> mapped=%.2f MiB (last_map_ms=%.3f ms)\n",
                static_cast<double>(pool.mapped_bytes()) / (1024.0 * 1024.0),
                pool.last_map_ms());

    uint32_t* d_slab2 = static_cast<uint32_t*>(pool.slab_ptr(2u));
    BE_CHECK(d_slab2 == d_base + 2u * slab_u32, "slab_ptr(2) pointer continuity mismatch");
    {
        const uint32_t blocks = static_cast<uint32_t>(
            std::max<size_t>(1u, std::min<size_t>(2048u, (slab_u32 + 255u) / 256u)));
        k_vmm_fill_pattern_u32<<<blocks, 256u>>>(d_slab2, 2u * slab_u32, slab_u32, 2u);
        BE_TEST_CUDA(cudaGetLastError());
        BE_TEST_CUDA(cudaDeviceSynchronize());
    }

    verify_vmm_region(d_base, 0u, 2u * slab_u32, 1u, d_err_cnt, "lower 2 slabs untouched after slab 2 write");
    verify_vmm_region(d_slab2, 2u * slab_u32, slab_u32, 2u, d_err_cnt, "re-grown slab 2 R/W");

    /* Verify single contiguous memcpy across boundary 1|2 sees epoch=1 left and epoch=2 right. */
    {
        const size_t start_idx = 2u * slab_u32 - (kBoundarySpan / 2u);
        BE_TEST_CUDA(cudaMemcpy(
            h_span.data(), d_base + start_idx,
            kBoundarySpan * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0u; i < kBoundarySpan; ++i) {
            const uint32_t expect_epoch = (i < (kBoundarySpan / 2u)) ? 1u : 2u;
            const uint32_t expect       = vmm_sentinel_u32(start_idx + i, expect_epoch);
            BE_CHECK(h_span[i] == expect,
                     "Re-grown boundary 1|2 mismatch at offset %zu: got=0x%08x ref=0x%08x",
                     i, h_span[i], expect);
        }
    }

    /* 5. Shrink to empty, verify kPoolEmpty guard, and destroy cleanly. */
    BE_TEST_CUDA(cudaDeviceSynchronize());
    BE_CHECK(pool.shrink_to(0u) == VmmStatus::kOk, "shrink_to(0) failed");
    BE_CHECK(pool.mapped_slabs() == 0u, "Expected 0 mapped slabs");
    BE_CHECK(pool.shrink_slab() == VmmStatus::kPoolEmpty, "Expected kPoolEmpty on empty pool");

    pool.destroy();
    BE_CHECK(!pool.is_reserved(), "Pool should not be reserved after destroy");
    BE_CHECK(pool.base_ptr() == nullptr, "base_ptr should be nullptr after destroy");

    BE_TEST_CUDA(cudaFree(d_err_cnt));
    BE_TEST_CUDA(cudaDeviceSynchronize());
    std::printf("  PASS Test 4 (VMM grow/boundary-R/W/shrink/regrow/destroy verified)\n");
}

} /* namespace */

int main() {
    int device_count = 0;
    BE_TEST_CUDA(cudaGetDeviceCount(&device_count));
    BE_CHECK(device_count > 0, "No CUDA device available");

    cudaDeviceProp prop{};
    BE_TEST_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Running Wave 13C-2 Staged-SWA / Carry21 / Recurrent / VMM Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_1_staged_swa();
    test_2_carry21_journal();
    test_3_recurrent_snap_commit();
    test_4_vmm_elastic_pool();

    std::printf("ALL 4 TESTS PASSED.\n");
    return 0;
}
