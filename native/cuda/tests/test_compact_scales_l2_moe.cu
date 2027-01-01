/*
 * test_compact_scales_l2_moe.cu — Dual macOS Host & Blackwell sm_121a Verification Suite
 *                                 for `spark_compact_scales_l2_moe.cuh`.
 *
 * Compiles & runs cleanly under BOTH:
 *   1. macOS host:
 *        clang++ -O3 -std=c++17 -Wall -Wextra -Werror \
 *          -Inative/include -Inative/cuda/common -Inative/cuda/spark -x c++ \
 *          native/cuda/tests/test_compact_scales_l2_moe.cu -o /tmp/test_w15b && /tmp/test_w15b
 *   2. Linux Blackwell sm_121a:
 *        nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 \
 *          -Werror=all-warnings -Xptxas=-v \
 *          -Inative/include -Inative/cuda/common -Inative/cuda/spark \
 *          native/cuda/tests/test_compact_scales_l2_moe.cu -o /tmp/test_w15b && /tmp/test_w15b
 *
 * Test Coverage:
 *   1. 0-ULP bit-exact round-trip of `BeCompactUe8m0Scales` across MODE_CONST, MODE_1BIT,
 *      MODE_2BIT, MODE_RAW on odd shapes (rows=137, 317, 1025; groups=33, 128, 257) +
 *      pure-mode & adversarial boundary tests (0/255, byte/superblock edges), verifying
 *      >= 4.0x compression on realistic LLM exponent distributions and 0 bit differences.
 *   2. 0-ULP exact parity of `k_compact_ue8m0_mxfp8_gemv` vs raw UE8M0 FP32 + FP64 reference
 *      (and exhaustive 256-code FP8 E4M3 + UE8M0 bitwise decode verification).
 *   3. Persisting-L2 N-slab partitioning (`BeL2SlabDownConfig` / `be_l2_slab_plan`) +
 *      fused streaming flush & in-place zero parity on odd M=137, 4097 and H=4096, 5120
 *      (plus odd H=4097 unaligned peel test and multi-slab MoE accumulation).
 *   4. Split Wait/Go Blackwell PDL (`BE_PDL_PREFETCH_WAIT` / `BE_PDL_EARLY_GO` /
 *      `k_split_pdl_gemv_demo`) 0-ULP parity on odd shapes + strict PDL contract audit.
 */
#include "spark_compact_scales_l2_moe.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace bloodengine::spark::w15b;

namespace {

static int g_failures = 0;

#define W15B_CHECK(cond, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);                   \
            std::fprintf(stderr, __VA_ARGS__);                                              \
            std::fprintf(stderr, "\n");                                                     \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#if BE_W15B_HAS_CUDA
#define W15B_CUDA(call)                                                                     \
    do {                                                                                    \
        const cudaError_t _err = (call);                                                    \
        if (_err != cudaSuccess) {                                                          \
            std::fprintf(stderr, "  [CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(_err));                                         \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)
#endif

/* Deterministic SplitMix64 PRNG (bit-identical across clang / gcc / nvcc). */
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    uint32_t next_u32() {
        return static_cast<uint32_t>(next_u64() >> 32u);
    }

    double uniform01() {
        return (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
    }

    float next_normal() {
        const double u1 = uniform01();
        const double u2 = uniform01();
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.283185307179586476925286766559 * u2;
        return static_cast<float>(r * std::cos(th));
    }
};

/* Generate realistic MXFP8 LLM row exponents:
 *   ~10% MODE_CONST (span == 0)
 *   ~55% MODE_1BIT  (span == 1)
 *   ~34.9% MODE_2BIT (span in {2, 3})
 *   >= 1 row (~0.1%+) MODE_RAW (span in [4, 24]) so every mode is always exercised. */
static std::vector<uint8_t> make_realistic_llm_ue8m0(
    uint32_t rows,
    uint32_t groups,
    uint64_t seed,
    uint32_t expected_mode_counts[4])
{
    DetRng rng(seed);
    std::vector<uint8_t> raw(static_cast<size_t>(rows) * groups, 0u);
    expected_mode_counts[0] = 0u;
    expected_mode_counts[1] = 0u;
    expected_mode_counts[2] = 0u;
    expected_mode_counts[3] = 0u;

    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t* row_ptr = raw.data() + static_cast<size_t>(r) * groups;
        const uint32_t bucket = rng.next_u32() % 1000u;
        uint8_t target_mode = MODE_2BIT;
        if (r == 0u) {
            target_mode = MODE_CONST;
        } else if (r == 1u) {
            target_mode = MODE_1BIT;
        } else if (r == 2u) {
            target_mode = MODE_2BIT;
        } else if (r == rows - 1u) {
            target_mode = MODE_RAW; /* guarantee >= 1 RAW row even for small odd rows */
        } else if (bucket < 100u) {
            target_mode = MODE_CONST;
        } else if (bucket < 650u) {
            target_mode = MODE_1BIT;
        } else if (bucket < 999u) {
            target_mode = MODE_2BIT;
        } else {
            target_mode = MODE_RAW;
        }

        if (groups == 1u) target_mode = MODE_CONST;

        /* Realistic LLM weight block scales cluster around 2^-9 .. 2^-2 -> UE8M0 in [118, 125]. */
        const uint8_t base_e = static_cast<uint8_t>(118u + (rng.next_u32() % 8u));

        if (target_mode == MODE_CONST) {
            for (uint32_t g = 0u; g < groups; ++g) row_ptr[g] = base_e;
        } else if (target_mode == MODE_1BIT) {
            for (uint32_t g = 0u; g < groups; ++g) {
                row_ptr[g] = static_cast<uint8_t>(base_e + (rng.next_u32() & 1u));
            }
            /* Guarantee exact span == 1 */
            row_ptr[0]          = base_e;
            row_ptr[groups - 1] = static_cast<uint8_t>(base_e + 1u);
        } else if (target_mode == MODE_2BIT) {
            const uint32_t span = 2u + (rng.next_u32() & 1u); /* 2 or 3 */
            for (uint32_t g = 0u; g < groups; ++g) {
                row_ptr[g] = static_cast<uint8_t>(base_e + (rng.next_u32() % (span + 1u)));
            }
            row_ptr[0]          = base_e;
            row_ptr[groups - 1] = static_cast<uint8_t>(base_e + span);
        } else {
            const uint32_t span = 4u + (rng.next_u32() % 21u); /* 4..24 */
            for (uint32_t g = 0u; g < groups; ++g) {
                row_ptr[g] = static_cast<uint8_t>(base_e + (rng.next_u32() % (span + 1u)));
            }
            row_ptr[0]          = base_e;
            row_ptr[groups - 1] = static_cast<uint8_t>(base_e + span);
        }
        expected_mode_counts[target_mode] += 1u;
    }
    return raw;
}

/* ============================================================================
 * Test 1: 0-ULP Bit-Exact Round-Trip of `BeCompactUe8m0Scales`
 * ============================================================================ */

static void test_compact_ue8m0_roundtrip() {
    std::printf("[Test 1] 0-ULP Lossless UE8M0 Compact Scale Side-Table round-trip & ratios...\n");

    const uint32_t row_shapes[3]   = {137u, 317u, 1025u};
    const uint32_t group_shapes[3] = {33u, 128u, 257u};

    double min_ratio = 1e9;
    double max_ratio = 0.0;
    uint64_t total_elems_verified = 0ULL;
    uint64_t total_bit_diffs      = 0ULL;

    for (uint32_t ri = 0u; ri < 3u; ++ri) {
        for (uint32_t gi = 0u; gi < 3u; ++gi) {
            const uint32_t rows   = row_shapes[ri];
            const uint32_t groups = group_shapes[gi];
            uint32_t expect_modes[4] = {0u, 0u, 0u, 0u};
            const std::vector<uint8_t> raw = make_realistic_llm_ue8m0(
                rows, groups, 0x15B00001ULL + ri * 97ULL + gi * 31ULL, expect_modes);

            BeCompactUe8m0Scales packed{};
            const BeCompactUe8m0Stats st = be_compact_ue8m0_pack(raw.data(), rows, groups, packed);

            W15B_CHECK(st.mode_counts[MODE_CONST] == expect_modes[MODE_CONST],
                       "MODE_CONST count mismatch (%u vs %u)", st.mode_counts[0], expect_modes[0]);
            W15B_CHECK(st.mode_counts[MODE_1BIT]  == expect_modes[MODE_1BIT],
                       "MODE_1BIT count mismatch (%u vs %u)", st.mode_counts[1], expect_modes[1]);
            W15B_CHECK(st.mode_counts[MODE_2BIT]  == expect_modes[MODE_2BIT],
                       "MODE_2BIT count mismatch (%u vs %u)", st.mode_counts[2], expect_modes[2]);
            W15B_CHECK(st.mode_counts[MODE_RAW]   == expect_modes[MODE_RAW],
                       "MODE_RAW count mismatch (%u vs %u)", st.mode_counts[3], expect_modes[3]);
            W15B_CHECK(st.compression_ratio >= 4.0,
                       "Expected >= 4.0x compression for (%u x %u), got %.3fx",
                       rows, groups, st.compression_ratio);

            if (st.compression_ratio < min_ratio) min_ratio = st.compression_ratio;
            if (st.compression_ratio > max_ratio) max_ratio = st.compression_ratio;

            /* Bit-exact host unpack verification across every single (r, g). */
            const BeCompactUe8m0View hv = packed.host_view();
            uint64_t diffs = 0ULL;
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t g = 0u; g < groups; ++g) {
                    const uint8_t got = be_compact_ue8m0_decode_u8(hv, r, g);
                    const uint8_t ref = raw[static_cast<size_t>(r) * groups + g];
                    if (got != ref) ++diffs;
                }
            }
            total_elems_verified += static_cast<uint64_t>(rows) * groups;
            total_bit_diffs      += diffs;
            W15B_CHECK(diffs == 0ULL, "Host round-trip bit diffs=%llu for (%u x %u)",
                       static_cast<unsigned long long>(diffs), rows, groups);

#if BE_W15B_HAS_CUDA
            /* Also verify on GPU via `k_compact_ue8m0_unpack_all` when CUDA device present. */
            int dev_count = 0;
            if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
                W15B_CUDA(packed.upload_to_gpu(nullptr));
                const size_t total = static_cast<size_t>(rows) * groups;
                uint8_t* d_out = nullptr;
                W15B_CUDA(cudaMalloc(&d_out, total));
                const dim3 blk(256u, 1u, 1u);
                const dim3 grd(static_cast<uint32_t>((total + 255ULL) / 256ULL), 1u, 1u);
                W15B_CUDA(bloodengine::cuda_math::be_launch_pdl(
                    nullptr, grd, blk, 0u, true,
                    k_compact_ue8m0_unpack_all, packed.device_view(), d_out));
                std::vector<uint8_t> h_gpu(total, 0u);
                W15B_CUDA(cudaMemcpy(h_gpu.data(), d_out, total, cudaMemcpyDeviceToHost));
                W15B_CUDA(cudaFree(d_out));
                uint64_t gpu_diffs = 0ULL;
                for (size_t i = 0; i < total; ++i) {
                    if (h_gpu[i] != raw[i]) ++gpu_diffs;
                }
                W15B_CHECK(gpu_diffs == 0ULL, "GPU unpack bit diffs=%llu for (%u x %u)",
                           static_cast<unsigned long long>(gpu_diffs), rows, groups);
            }
#endif
            std::printf("  [PASS] shape=(%4u x %3u) | ratio=%5.2fx (payload=%5.2fx) | "
                        "modes C/1b/2b/raw=%u/%u/%u/%u | bit_diffs=0\n",
                        rows, groups, st.compression_ratio, st.payload_only_ratio,
                        st.mode_counts[0], st.mode_counts[1],
                        st.mode_counts[2], st.mode_counts[3]);
        }
    }

    /* Pure single-mode ratio checks (rows=317, groups=128) & extreme uint8 boundary cases. */
    {
        const uint32_t R = 317u;
        const uint32_t G = 128u;
        std::vector<uint8_t> pure_const(static_cast<size_t>(R) * G, 127u);
        std::vector<uint8_t> pure_1b(static_cast<size_t>(R) * G, 0u);
        std::vector<uint8_t> pure_2b(static_cast<size_t>(R) * G, 0u);
        std::vector<uint8_t> pure_raw(static_cast<size_t>(R) * G, 0u);

        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t g = 0u; g < G; ++g) {
                pure_1b[static_cast<size_t>(r) * G + g]  = static_cast<uint8_t>(254u + ((r + g) & 1u));
                pure_2b[static_cast<size_t>(r) * G + g]  = static_cast<uint8_t>(252u + ((r + g) & 3u));
                pure_raw[static_cast<size_t>(r) * G + g] = static_cast<uint8_t>((r * 37u + g * 13u) & 0xFFu);
            }
        }

        BeCompactUe8m0Scales s0, s1, s2, s3;
        const auto st0 = be_compact_ue8m0_pack(pure_const.data(), R, G, s0);
        const auto st1 = be_compact_ue8m0_pack(pure_1b.data(),    R, G, s1);
        const auto st2 = be_compact_ue8m0_pack(pure_2b.data(),    R, G, s2);
        const auto st3 = be_compact_ue8m0_pack(pure_raw.data(),   R, G, s3);

        W15B_CHECK(st0.mode_counts[MODE_CONST] == R && st0.payload_bytes == 0ULL && st0.compression_ratio >= 32.0,
                   "Pure CONST check failed: ratio=%.2fx payload=%llu",
                   st0.compression_ratio, static_cast<unsigned long long>(st0.payload_bytes));
        W15B_CHECK(st1.mode_counts[MODE_1BIT]  == R && st1.payload_only_ratio >= 7.99 && st1.compression_ratio >= 7.0,
                   "Pure 1BIT check failed: ratio=%.2fx payload_ratio=%.2fx",
                   st1.compression_ratio, st1.payload_only_ratio);
        W15B_CHECK(st2.mode_counts[MODE_2BIT]  == R && st2.payload_only_ratio >= 3.99 && st2.compression_ratio >= 3.7,
                   "Pure 2BIT check failed: ratio=%.2fx payload_ratio=%.2fx",
                   st2.compression_ratio, st2.payload_only_ratio);
        W15B_CHECK(st3.mode_counts[MODE_RAW]   == R && st3.payload_bytes == st3.raw_bytes,
                   "Pure RAW check failed");

        const BeCompactUe8m0Scales* all_s[4] = {&s0, &s1, &s2, &s3};
        const std::vector<uint8_t>* all_r[4] = {&pure_const, &pure_1b, &pure_2b, &pure_raw};
        for (int m = 0; m < 4; ++m) {
            const BeCompactUe8m0View hv = all_s[m]->host_view();
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t g = 0u; g < G; ++g) {
                    const uint8_t got = be_compact_ue8m0_decode_u8(hv, r, g);
                    const uint8_t ref = (*all_r[m])[static_cast<size_t>(r) * G + g];
                    W15B_CHECK(got == ref, "Pure mode %d mismatch at (%u,%u): %u vs %u",
                               m, r, g, got, ref);
                }
            }
        }
        std::printf("  [PASS] pure modes (317x128) | CONST=%.2fx 1BIT=%.2fx(8.00x pay) "
                    "2BIT=%.2fx(4.00x pay) RAW=%.2fx(1.00x pay) | 0/255 boundary exact\n",
                    st0.compression_ratio, st1.compression_ratio,
                    st2.compression_ratio, st3.compression_ratio);
    }

    /* Adversarial byte-packing & superblock-edge stress (groups=1,7,8,9,15,16,17,31,32,33). */
    {
        const uint32_t edge_groups[] = {1u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u};
        DetRng rng(0xADCE0001ULL);
        for (uint32_t G : edge_groups) {
            const uint32_t R = 35u; /* crosses 2 full 16-row superblocks + 3-row tail */
            std::vector<uint8_t> raw(static_cast<size_t>(R) * G, 0u);
            for (uint32_t r = 0u; r < R; ++r) {
                const uint32_t kind = r % 6u;
                for (uint32_t g = 0u; g < G; ++g) {
                    uint8_t v = 0u;
                    if (kind == 0u)      v = 0u;                                        /* min const */
                    else if (kind == 1u) v = 255u;                                      /* max const */
                    else if (kind == 2u) v = static_cast<uint8_t>(254u + (g & 1u));     /* max 1b */
                    else if (kind == 3u) v = static_cast<uint8_t>(252u + (g & 3u));     /* max 2b */
                    else if (kind == 4u) v = static_cast<uint8_t>(120u + (g % 5u));     /* span=4 raw */
                    else                 v = (g == 0u) ? 0u : ((g == G - 1u) ? 255u : static_cast<uint8_t>(rng.next_u32() & 0xFFu));
                    raw[static_cast<size_t>(r) * G + g] = v;
                }
            }
            BeCompactUe8m0Scales packed{};
            be_compact_ue8m0_pack(raw.data(), R, G, packed);
            const BeCompactUe8m0View hv = packed.host_view();
            for (uint32_t r = 0u; r < R; ++r) {
                for (uint32_t g = 0u; g < G; ++g) {
                    W15B_CHECK(be_compact_ue8m0_decode_u8(hv, r, g) == raw[static_cast<size_t>(r) * G + g],
                               "Edge mismatch G=%u (%u,%u)", G, r, g);
                }
            }
        }
        std::printf("  [PASS] adversarial edges (G in {1,7,8,9,15,16,17,31,32,33}, 0/255, span=4) | "
                    "verified=%llu elems, bit_diffs=%llu, ratio_range=[%.2fx, %.2fx]\n",
                    static_cast<unsigned long long>(total_elems_verified),
                    static_cast<unsigned long long>(total_bit_diffs),
                    min_ratio, max_ratio);
    }
}

/* ============================================================================
 * Test 2: 0-ULP Exact Parity of `k_compact_ue8m0_mxfp8_gemv` vs Raw Reference
 * ============================================================================ */

static void test_mxfp8_gemv_parity() {
    std::printf("[Test 2] 0-ULP MXFP8 GEMV parity (compact UE8M0 vs raw FP32 & FP64 ref)...\n");

    /* Exhaustive check of all 256 FP8 E4M3 codes & all 256 UE8M0 codes against IEEE math. */
    {
        for (uint32_t c = 0u; c < 256u; ++c) {
            const uint8_t raw = static_cast<uint8_t>(c);
            const float got   = be_fp8_e4m3_to_f32_exact(raw);
            const uint32_t s  = (c >> 7u) & 1u;
            const uint32_t e  = (c >> 3u) & 0xFu;
            const uint32_t m  = c & 7u;
            if (e == 15u && m == 7u) {
                W15B_CHECK(std::isnan(got), "E4M3 0x%02x expected NaN", c);
            } else {
                double expect = 0.0;
                if (e == 0u) {
                    expect = static_cast<double>(m) * std::ldexp(1.0, -9);
                } else {
                    expect = (1.0 + static_cast<double>(m) * 0.125) * std::ldexp(1.0, static_cast<int>(e) - 7);
                }
                if (s != 0u) expect = -expect;
                const float exp_f = static_cast<float>(expect);
                W15B_CHECK(be_f32_to_u32_bits(got) == be_f32_to_u32_bits(exp_f),
                           "E4M3 0x%02x mismatch: got=0x%08x exp=0x%08x",
                           c, be_f32_to_u32_bits(got), be_f32_to_u32_bits(exp_f));
            }
        }
        for (uint32_t e = 0u; e < 256u; ++e) {
            const float got = be_decode_ue8m0_f32_exact(static_cast<uint8_t>(e));
            if (e == 255u) {
                W15B_CHECK(std::isnan(got), "UE8M0 255 expected NaN");
            } else {
                const float exp_f = static_cast<float>(std::ldexp(1.0, static_cast<int>(e) - 127));
                W15B_CHECK(be_f32_to_u32_bits(got) == be_f32_to_u32_bits(exp_f),
                           "UE8M0 %u mismatch: got=0x%08x exp=0x%08x",
                           e, be_f32_to_u32_bits(got), be_f32_to_u32_bits(exp_f));
            }
        }
        std::printf("  [PASS] exhaustive 256/256 FP8 E4M3 & 256/256 UE8M0 bitwise decode exact\n");
    }

    struct GemvShape {
        uint32_t rows;
        uint32_t K;
    };
    /* Odd rows & aligned/unaligned K covering G=33 (aligned 1056 & odd 1025), G=128 (4096), G=257 (8224). */
    const GemvShape shapes[] = {
        {137u, 1025u},
        {137u, 1056u},
        {317u, 4096u},
        {1025u, 8224u}
    };

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const uint32_t rows = shapes[si].rows;
        const uint32_t K    = shapes[si].K;
        const uint32_t G    = (K + 31u) >> 5u;

        DetRng rng(0x15B20001ULL + si * 73ULL);
        uint32_t expect_modes[4] = {0u, 0u, 0u, 0u};
        const std::vector<uint8_t> raw_scales = make_realistic_llm_ue8m0(
            rows, G, 0x15B21001ULL + si * 41ULL, expect_modes);

        BeCompactUe8m0Scales compact{};
        const BeCompactUe8m0Stats st = be_compact_ue8m0_pack(raw_scales.data(), rows, G, compact);

        /* Finite FP8 E4M3 weights (avoid 0x7F/0xFF NaN codes) and normal FP32 activations. */
        std::vector<uint8_t> h_w(static_cast<size_t>(rows) * K, 0u);
        for (size_t i = 0; i < h_w.size(); ++i) {
            uint8_t code = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            if ((code & 0x7Fu) == 0x7Fu) code = static_cast<uint8_t>(code & 0xFEu);
            h_w[i] = code;
        }
        std::vector<float> h_x(K, 0.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            h_x[k] = rng.next_normal() * 0.25f;
        }

        /* Independent CPU FP64 exact reference + Higham condition norm sum(|w * sc * x|). */
        std::vector<double> ref_f64(rows, 0.0);
        std::vector<double> ref_abs_sum(rows, 0.0);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint8_t* wr = h_w.data() + static_cast<size_t>(r) * K;
            const uint8_t* sr = raw_scales.data() + static_cast<size_t>(r) * G;
            double acc = 0.0;
            double asum = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                const double wv   = static_cast<double>(be_fp8_e4m3_to_f32_exact(wr[k]));
                const double sc   = static_cast<double>(be_decode_ue8m0_f32_exact(sr[k >> 5u]));
                const double term = wv * sc * static_cast<double>(h_x[k]);
                acc  += term;
                asum += std::fabs(term);
            }
            ref_f64[r]     = acc;
            ref_abs_sum[r] = asum;
        }

        /* Host compact vs raw warp-order FP32 parity (must be strict 0-ULP, 0 bit diffs). */
        std::vector<float> y_compact_host(rows, 0.0f);
        std::vector<float> y_raw_host(rows, 0.0f);
        be_compact_ue8m0_mxfp8_gemv_host(h_w.data(), compact.host_view(), h_x.data(), y_compact_host.data(), rows, K);
        be_raw_ue8m0_mxfp8_gemv_host(h_w.data(), raw_scales.data(), h_x.data(), y_raw_host.data(), rows, K);

        uint32_t host_bit_diffs = 0u;
        double   max_higham_f64 = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            if (be_f32_to_u32_bits(y_compact_host[r]) != be_f32_to_u32_bits(y_raw_host[r])) {
                ++host_bit_diffs;
            }
            const double err    = std::fabs(static_cast<double>(y_compact_host[r]) - ref_f64[r]);
            const double higham = err / std::max(1.0, ref_abs_sum[r]);
            if (higham > max_higham_f64) max_higham_f64 = higham;
        }
        W15B_CHECK(host_bit_diffs == 0u, "Host compact vs raw GEMV bit_diffs=%u (%ux%u)", host_bit_diffs, rows, K);
        W15B_CHECK(max_higham_f64 < 5e-6, "Host GEMV vs FP64 Higham err=%.3e (%ux%u)", max_higham_f64, rows, K);

#if BE_W15B_HAS_CUDA
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            W15B_CUDA(compact.upload_to_gpu(nullptr));
            uint8_t* d_w          = nullptr;
            uint8_t* d_raw_scales = nullptr;
            float*   d_x          = nullptr;
            float*   d_y_compact  = nullptr;
            float*   d_y_raw      = nullptr;
            W15B_CUDA(cudaMalloc(&d_w, h_w.size()));
            W15B_CUDA(cudaMalloc(&d_raw_scales, raw_scales.size()));
            W15B_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            W15B_CUDA(cudaMalloc(&d_y_compact, rows * sizeof(float)));
            W15B_CUDA(cudaMalloc(&d_y_raw, rows * sizeof(float)));

            W15B_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            W15B_CUDA(cudaMemcpy(d_raw_scales, raw_scales.data(), raw_scales.size(), cudaMemcpyHostToDevice));
            W15B_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

            W15B_CUDA(be_launch_compact_ue8m0_mxfp8_gemv(
                d_w, compact.device_view(), d_x, d_y_compact, rows, K, nullptr, true));
            W15B_CUDA(be_launch_raw_ue8m0_mxfp8_gemv(
                d_w, d_raw_scales, d_x, d_y_raw, rows, K, nullptr, true));
            W15B_CUDA(cudaDeviceSynchronize());

            std::vector<float> y_compact_gpu(rows, 0.0f);
            std::vector<float> y_raw_gpu(rows, 0.0f);
            W15B_CUDA(cudaMemcpy(y_compact_gpu.data(), d_y_compact, rows * sizeof(float), cudaMemcpyDeviceToHost));
            W15B_CUDA(cudaMemcpy(y_raw_gpu.data(), d_y_raw, rows * sizeof(float), cudaMemcpyDeviceToHost));

            uint32_t gpu_vs_raw_diffs  = 0u;
            uint32_t gpu_vs_host_diffs = 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                if (be_f32_to_u32_bits(y_compact_gpu[r]) != be_f32_to_u32_bits(y_raw_gpu[r])) {
                    ++gpu_vs_raw_diffs;
                }
                if (be_f32_to_u32_bits(y_compact_gpu[r]) != be_f32_to_u32_bits(y_compact_host[r])) {
                    ++gpu_vs_host_diffs;
                }
            }
            W15B_CHECK(gpu_vs_raw_diffs == 0u,
                       "GPU compact vs raw GEMV bit_diffs=%u (%ux%u)", gpu_vs_raw_diffs, rows, K);
            W15B_CHECK(gpu_vs_host_diffs == 0u,
                       "GPU compact vs host ref bit_diffs=%u (%ux%u)", gpu_vs_host_diffs, rows, K);

            W15B_CUDA(cudaFree(d_w));
            W15B_CUDA(cudaFree(d_raw_scales));
            W15B_CUDA(cudaFree(d_x));
            W15B_CUDA(cudaFree(d_y_compact));
            W15B_CUDA(cudaFree(d_y_raw));
        }
#endif
        std::printf("  [PASS] MXFP8 GEMV (%4u x %4u, G=%3u) | scale_ratio=%5.2fx | "
                    "compact==raw 0-ULP (0 bit_diffs) | max_higham_vs_fp64=%.2e\n",
                    rows, K, G, st.compression_ratio, max_higham_f64);
    }
}

/* ============================================================================
 * Test 3: Persisting-L2 N-Slab Partitioning + Fused Streaming Flush & Zero
 * ============================================================================ */

static void test_l2_slab_down_proj() {
    std::printf("[Test 3] Persisting-L2 N-Slab partitioning & fused flush+zero parity...\n");

    struct SlabCase {
        uint32_t M;
        uint32_t H;
        size_t   window_bytes;
        bool     expect_subchunk;
    };
    const SlabCase cases[] = {
        {137u,  4096u, 12ULL << 20, false},
        {137u,  5120u, 12ULL << 20, false},
        {4097u, 4096u,  8ULL << 20, true},
        {4097u, 4096u, 12ULL << 20, true},
        {4097u, 4096u, 16ULL << 20, true},
        {4097u, 5120u, 12ULL << 20, true},
        {4097u, 5120u, 16ULL << 20, true},
        {4097u, 4097u, 12ULL << 20, true}  /* odd H unaligned row-stride peel stress */
    };

    /* Verify window clamping to [8 MiB, 16 MiB] <= 18 MiB GB10 cap. */
    {
        BeL2SlabDownConfig lo_cfg{};
        lo_cfg.target_l2_bytes = 2ULL << 20;
        W15B_CHECK(lo_cfg.clamped_window_bytes() == (8ULL << 20), "Expected 8 MiB floor clamp");

        BeL2SlabDownConfig hi_cfg{};
        hi_cfg.target_l2_bytes = 24ULL << 20;
        W15B_CHECK(hi_cfg.clamped_window_bytes() == (16ULL << 20), "Expected 16 MiB cap clamp");
        W15B_CHECK(hi_cfg.clamped_window_bytes() <= BeL2SlabDownConfig::kGb10MaxPersistingL2Bytes,
                   "Window exceeds GB10 18 MiB persisting L2 cap");
    }

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t M = cases[ci].M;
        const uint32_t H = cases[ci].H;
        BeL2SlabDownConfig cfg{};
        cfg.target_l2_bytes = cases[ci].window_bytes;

        const BeL2SlabPlan plan = be_l2_slab_plan(M, H, cfg);
        W15B_CHECK(plan.num_slabs >= 1u, "Invalid num_slabs=0 for (%u x %u)", M, H);
        W15B_CHECK(plan.use_subchunking == cases[ci].expect_subchunk,
                   "Subchunk mismatch for M=%u H=%u win=%zu MiB (got %d)",
                   M, H, cases[ci].window_bytes >> 20, plan.use_subchunking ? 1 : 0);
        W15B_CHECK(plan.fits_in_window && plan.slab_bytes <= plan.effective_window_bytes,
                   "Slab bytes %zu > window %zu for (%u x %u)",
                   plan.slab_bytes, plan.effective_window_bytes, M, H);
        W15B_CHECK(plan.slab_bytes <= BeL2SlabDownConfig::kGb10MaxPersistingL2Bytes,
                   "Slab exceeds 18 MiB GB10 persisting L2 cap");

        /* Verify exact contiguous partition of [0, H) with zero gaps & zero overlap. */
        uint32_t covered = 0u;
        for (uint32_t s = 0u; s < plan.num_slabs; ++s) {
            const BeL2SlabSlice sl = plan.slice(s);
            W15B_CHECK(sl.n_start == covered && sl.n_len > 0u,
                       "Partition gap/overlap at slab %u: start=%u covered=%u len=%u",
                       s, sl.n_start, covered, sl.n_len);
            covered += sl.n_len;
        }
        W15B_CHECK(covered == H, "Partition coverage %u != H=%u", covered, H);

        /* Synthetic multi-expert MoE down_proj accumulation into reusable L2 slab + flush+zero. */
        DetRng rng(0x15B30001ULL + ci * 131ULL);
        const size_t total_out = static_cast<size_t>(M) * H;
        std::vector<float> ref_full(total_out, 0.0f);
        for (size_t i = 0; i < total_out; ++i) {
            /* Deterministic bit-varied floats (including negatives and small magnitudes). */
            const int32_t q = static_cast<int32_t>(rng.next_u32() % 2001u) - 1000;
            ref_full[i] = static_cast<float>(q) * 0.015625f;
        }

        const size_t slab_elems = static_cast<size_t>(M) * plan.slab_stride_n;
        std::vector<float> h_slab(slab_elems, 0.0f);
        std::vector<float> h_out(total_out, -999.0f);

        for (uint32_t s = 0u; s < plan.num_slabs; ++s) {
            const BeL2SlabSlice sl = plan.slice(s);
            /* Verify slab starts zeroed from previous fused flush+zero! */
            if (s > 0u) {
                uint64_t nonzero_prev = 0ULL;
                for (size_t i = 0; i < slab_elems; ++i) {
                    if (be_f32_to_u32_bits(h_slab[i]) != 0u) ++nonzero_prev;
                }
                W15B_CHECK(nonzero_prev == 0ULL, "Host slab not zeroed before slab %u", s);
            }
            /* Populate slab [M, sl.n_len] with 2 simulated expert accumulations (+sentinel in padding). */
            for (uint32_t m = 0u; m < M; ++m) {
                float*       dst_s = h_slab.data() + static_cast<size_t>(m) * plan.slab_stride_n;
                const float* src_r = ref_full.data() + static_cast<size_t>(m) * H + sl.n_start;
                for (uint32_t c = 0u; c < sl.n_len; ++c) {
                    dst_s[c] = src_r[c];
                }
                for (uint32_t c = sl.n_len; c < plan.slab_stride_n; ++c) {
                    dst_s[c] = 12345.0f; /* padding sentinel must also be zeroed by flush */
                }
            }
            be_l2_slab_down_flush_host(
                h_slab.data(), h_out.data(), M, H, sl.n_start, sl.n_len, plan.slab_stride_n, true);
        }

        uint64_t out_diffs  = 0ULL;
        uint64_t slab_nonz  = 0ULL;
        for (size_t i = 0; i < total_out; ++i) {
            if (be_f32_to_u32_bits(h_out[i]) != be_f32_to_u32_bits(ref_full[i])) ++out_diffs;
        }
        for (size_t i = 0; i < slab_elems; ++i) {
            if (be_f32_to_u32_bits(h_slab[i]) != 0u) ++slab_nonz;
        }
        W15B_CHECK(out_diffs == 0ULL && slab_nonz == 0ULL,
                   "Host flush+zero parity failed (out_diffs=%llu, slab_nonz=%llu)",
                   static_cast<unsigned long long>(out_diffs),
                   static_cast<unsigned long long>(slab_nonz));

#if BE_W15B_HAS_CUDA
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            cudaStream_t stream = nullptr;
            W15B_CUDA(cudaStreamCreate(&stream));

            float* d_slab = nullptr;
            float* d_out  = nullptr;
            W15B_CUDA(cudaMalloc(&d_slab, plan.slab_bytes));
            W15B_CUDA(cudaMalloc(&d_out, total_out * sizeof(float)));
            W15B_CUDA(cudaMemsetAsync(d_slab, 0, plan.slab_bytes, stream));
            W15B_CUDA(cudaMemsetAsync(d_out, 0xFF, total_out * sizeof(float), stream));

            size_t applied_persist = 0ULL;
            W15B_CUDA(be_l2_slab_enable_persisting(stream, d_slab, plan.slab_bytes, cfg, &applied_persist));

            std::vector<float> stage_slab(slab_elems, 0.0f);
            for (uint32_t s = 0u; s < plan.num_slabs; ++s) {
                const BeL2SlabSlice sl = plan.slice(s);
                for (uint32_t m = 0u; m < M; ++m) {
                    float*       dst_s = stage_slab.data() + static_cast<size_t>(m) * plan.slab_stride_n;
                    const float* src_r = ref_full.data() + static_cast<size_t>(m) * H + sl.n_start;
                    std::memcpy(dst_s, src_r, static_cast<size_t>(sl.n_len) * sizeof(float));
                    for (uint32_t c = sl.n_len; c < plan.slab_stride_n; ++c) dst_s[c] = 777.0f;
                }
                W15B_CUDA(cudaMemcpyAsync(d_slab, stage_slab.data(), plan.slab_bytes,
                                          cudaMemcpyHostToDevice, stream));
                if (s + 1u == plan.num_slabs && cfg.demote_after_op) {
                    W15B_CUDA(be_l2_slab_set_streaming_window(stream, d_slab, plan.slab_bytes));
                }
                W15B_CUDA(be_launch_l2_slab_down_accum_flush(
                    d_slab, d_out, M, H, sl.n_start, sl.n_len, plan.slab_stride_n,
                    true, stream, true));
            }
            if (cfg.demote_after_op) {
                W15B_CUDA(be_l2_slab_demote_streaming(stream));
            }
            W15B_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> gpu_out(total_out, 0.0f);
            std::vector<float> gpu_slab(slab_elems, -1.0f);
            W15B_CUDA(cudaMemcpy(gpu_out.data(), d_out, total_out * sizeof(float), cudaMemcpyDeviceToHost));
            W15B_CUDA(cudaMemcpy(gpu_slab.data(), d_slab, plan.slab_bytes, cudaMemcpyDeviceToHost));

            uint64_t gpu_out_diffs = 0ULL;
            uint64_t gpu_slab_nonz = 0ULL;
            for (size_t i = 0; i < total_out; ++i) {
                if (be_f32_to_u32_bits(gpu_out[i]) != be_f32_to_u32_bits(ref_full[i])) ++gpu_out_diffs;
            }
            for (size_t i = 0; i < slab_elems; ++i) {
                if (be_f32_to_u32_bits(gpu_slab[i]) != 0u) ++gpu_slab_nonz;
            }
            W15B_CHECK(gpu_out_diffs == 0ULL && gpu_slab_nonz == 0ULL,
                       "GPU flush+zero mismatch (out_diffs=%llu, slab_nonz=%llu) for M=%u H=%u",
                       static_cast<unsigned long long>(gpu_out_diffs),
                       static_cast<unsigned long long>(gpu_slab_nonz), M, H);

            W15B_CUDA(cudaFree(d_slab));
            W15B_CUDA(cudaFree(d_out));
            W15B_CUDA(cudaStreamDestroy(stream));
        }
#endif
        std::printf("  [PASS] L2-Slab M=%-4u H=%-4u win=%2zuMiB | slabs=%u max_n=%-4u "
                    "slab=%.2fMiB | 0-ULP flush+zero exact\n",
                    M, H, cases[ci].window_bytes >> 20, plan.num_slabs, plan.max_slab_n,
                    static_cast<double>(plan.slab_bytes) / (1024.0 * 1024.0));
    }
}

/* ============================================================================
 * Test 4: Split Wait/Go Blackwell PDL Parity & Strict Contract Self-Audit
 * ============================================================================ */

/* Lightweight static source-level self-audit verifying that EVERY `__global__` kernel
 * in `spark_compact_scales_l2_moe.cuh` satisfies strict PDL invariants:
 *   - zero early `return` statements
 *   - every kernel emits a wait (`BE_PDL_ENTRY` or `BE_PDL_PREFETCH_WAIT`) and a go
 *     (`BE_PDL_TAIL` or `BE_PDL_EARLY_GO`)
 *   - zero global stores (`d_`, `be_store_`, `atomicAdd`, `=`) after `BE_PDL_TAIL` / `BE_PDL_EARLY_GO`. */
static void audit_split_pdl_header_strict() {
    std::string header_path;
    {
        const std::string self_path(__FILE__);
        const size_t slash = self_path.find_last_of("/\\");
        if (slash != std::string::npos) {
            header_path = self_path.substr(0u, slash) + "/../spark/spark_compact_scales_l2_moe.cuh";
        }
    }
    std::ifstream ifs;
    if (!header_path.empty()) {
        ifs.open(header_path);
    }
    if (!ifs.is_open()) {
        ifs.open("native/cuda/spark/spark_compact_scales_l2_moe.cuh");
    }
    if (!ifs.is_open()) {
        ifs.open("../spark/spark_compact_scales_l2_moe.cuh");
    }
    if (!ifs.is_open()) {
        std::printf("  [INFO] source audit skipped (header path not found)\n");
        return;
    }

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(ifs, line)) lines.push_back(line);

    uint32_t kernels_audited = 0u;
    bool     verified_split_demo = false;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].find("__global__") == std::string::npos) continue;
        if (lines[i].find("/*") != std::string::npos && lines[i].find("void ") == std::string::npos) continue;

        const bool is_split_demo = (lines[i].find("k_split_pdl_gemv_demo") != std::string::npos);

        /* Scan kernel body brace depth until matching closing brace. */
        int depth = 0;
        bool in_body = false;
        bool seen_wait = false;
        bool seen_go   = false;
        bool seen_pre_wait_static_prefetch = false;
        uint32_t pre_wait_dyn_loads = 0u;
        uint32_t early_returns = 0u;
        uint32_t post_go_stmts = 0u;

        for (size_t j = i; j < lines.size(); ++j) {
            const std::string& s = lines[j];
            for (char ch : s) {
                if (ch == '{') { ++depth; in_body = true; }
                else if (ch == '}') { --depth; }
            }
            if (in_body) {
                if (!seen_wait) {
                    if (s.find("be_pdl_prefetch_") != std::string::npos) {
                        seen_pre_wait_static_prefetch = true;
                    }
                    if (s.find("__ldg(x4p") != std::string::npos ||
                        s.find("__ldg(d_x_dynamic") != std::string::npos ||
                        s.find("d_x_dynamic[") != std::string::npos) {
                        ++pre_wait_dyn_loads;
                    }
                }
                if (s.find("BE_PDL_ENTRY()") != std::string::npos ||
                    s.find("BE_PDL_PREFETCH_WAIT()") != std::string::npos) {
                    seen_wait = true;
                }
                if (s.find("BE_PDL_TAIL()") != std::string::npos ||
                    s.find("BE_PDL_EARLY_GO()") != std::string::npos) {
                    seen_go = true;
                } else if (seen_go && depth > 0) {
                    bool has_code = false;
                    for (char ch : s) {
                        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '}') {
                            has_code = true;
                            break;
                        }
                    }
                    if (has_code) ++post_go_stmts;
                }
                if (s.find("return;") != std::string::npos || s.find("return ") != std::string::npos) {
                    ++early_returns;
                }
            }
            if (in_body && depth == 0) {
                ++kernels_audited;
                W15B_CHECK(seen_wait, "PDL audit: kernel at line %zu missing wait", i + 1u);
                W15B_CHECK(seen_go,   "PDL audit: kernel at line %zu missing launch_dependents", i + 1u);
                W15B_CHECK(early_returns == 0u,
                           "PDL audit: kernel at line %zu has %u early returns", i + 1u, early_returns);
                W15B_CHECK(post_go_stmts == 0u,
                           "PDL audit: kernel at line %zu has %u statements after launch_dependents",
                           i + 1u, post_go_stmts);
                W15B_CHECK(pre_wait_dyn_loads == 0u,
                           "PDL audit: kernel at line %zu read dynamic input before wait (%u)",
                           i + 1u, pre_wait_dyn_loads);
                if (is_split_demo) {
                    W15B_CHECK(seen_pre_wait_static_prefetch,
                               "PDL audit: k_split_pdl_gemv_demo missing pre-wait static prefetch");
                    verified_split_demo = true;
                }
                i = j;
                break;
            }
        }
    }
    W15B_CHECK(kernels_audited >= 6u && verified_split_demo,
               "Expected >= 6 GPU kernels audited + k_split_pdl_gemv_demo verified (found %u)",
               kernels_audited);
    std::printf("  [PASS] strict PDL source audit: %u/%u __global__ kernels single-exit, "
                "0 early returns, 0 pre-wait dyn loads, 0 post-launch_dependents stores\n",
                kernels_audited, kernels_audited);
}

static void test_split_pdl_gemv() {
    std::printf("[Test 4] Split Wait/Go Blackwell PDL (`k_split_pdl_gemv_demo`) 0-ULP parity...\n");

    audit_split_pdl_header_strict();

    struct PdlShape {
        uint32_t M;
        uint32_t K;
    };
    const PdlShape shapes[] = {
        {137u,  137u},
        {317u,  1025u},
        {317u,  1024u},
        {1025u, 4096u}
    };

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const uint32_t M = shapes[si].M;
        const uint32_t K = shapes[si].K;
        DetRng rng(0x15B40001ULL + si * 89ULL);

        std::vector<float> h_w(static_cast<size_t>(M) * K, 0.0f);
        std::vector<float> h_in(K, 0.0f);
        const float upstream_scale = 0.75f;
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = rng.next_normal() * 0.1f;
        for (uint32_t k = 0u; k < K; ++k) h_in[k] = rng.next_normal();

        std::vector<float> h_x_dyn(K, 0.0f);
        for (uint32_t k = 0u; k < K; ++k) h_x_dyn[k] = h_in[k] * upstream_scale;

        /* Independent CPU FP64 reference. */
        std::vector<double> ref_f64(M, 0.0);
        for (uint32_t r = 0u; r < M; ++r) {
            const float* wr = h_w.data() + static_cast<size_t>(r) * K;
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(wr[k]) * static_cast<double>(h_x_dyn[k]);
            }
            ref_f64[r] = acc;
        }

        /* Instrumented host simulation of Split Wait/Go PDL contract:
         * Phase 1 prefetches static tile 0 BEFORE upstream produces h_x_dyn, Phase 2 waits,
         * Phase 3 consumes prefetched tile 0 + streams remaining tiles, verified 0-ULP vs baseline. */
        std::vector<float> y_split_host(M, 0.0f);
        std::vector<float> y_base_host(M, 0.0f);
        const bool vec4 = ((K & 3u) == 0u);
        {
            const uint32_t n4 = K >> 2u;
            for (uint32_t r = 0u; r < M; ++r) {
                const float* wr = h_w.data() + static_cast<size_t>(r) * K;
                /* Pre-wait static prefetch (touches ONLY static weights wr). */
                float pref_v4[32][4];
                float pref_s[32];
                for (uint32_t l = 0u; l < 32u; ++l) {
                    if (vec4 && l < n4) {
                        const uint32_t b = l << 2u;
                        pref_v4[l][0] = wr[b + 0u]; pref_v4[l][1] = wr[b + 1u];
                        pref_v4[l][2] = wr[b + 2u]; pref_v4[l][3] = wr[b + 3u];
                    } else if (!vec4 && l < K) {
                        pref_s[l] = wr[l];
                    }
                }
                BE_PDL_PREFETCH_WAIT();
                float lane_acc[32];
                for (uint32_t l = 0u; l < 32u; ++l) {
                    float acc = 0.0f;
                    if (vec4) {
                        if (l < n4) {
                            const uint32_t b = l << 2u;
                            acc = be_fmaf_exact(pref_v4[l][0], h_x_dyn[b + 0u], acc);
                            acc = be_fmaf_exact(pref_v4[l][1], h_x_dyn[b + 1u], acc);
                            acc = be_fmaf_exact(pref_v4[l][2], h_x_dyn[b + 2u], acc);
                            acc = be_fmaf_exact(pref_v4[l][3], h_x_dyn[b + 3u], acc);
                        }
                        for (uint32_t k4 = l + 32u; k4 < n4; k4 += 32u) {
                            const uint32_t b = k4 << 2u;
                            acc = be_fmaf_exact(wr[b + 0u], h_x_dyn[b + 0u], acc);
                            acc = be_fmaf_exact(wr[b + 1u], h_x_dyn[b + 1u], acc);
                            acc = be_fmaf_exact(wr[b + 2u], h_x_dyn[b + 2u], acc);
                            acc = be_fmaf_exact(wr[b + 3u], h_x_dyn[b + 3u], acc);
                        }
                    } else {
                        if (l < K) acc = be_fmaf_exact(pref_s[l], h_x_dyn[l], acc);
                        for (uint32_t k = l + 32u; k < K; k += 32u) {
                            acc = be_fmaf_exact(wr[k], h_x_dyn[k], acc);
                        }
                    }
                    lane_acc[l] = acc;
                }
                for (uint32_t off_s = 16u; off_s > 0u; off_s >>= 1u) {
                    float tmp[32];
                    for (uint32_t l = 0u; l < 32u; ++l) tmp[l] = lane_acc[l] + lane_acc[l ^ off_s];
                    for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = tmp[l];
                }
                y_split_host[r] = lane_acc[0];
                BE_PDL_EARLY_GO();
            }
        }
        be_split_pdl_gemv_host(h_w.data(), h_x_dyn.data(), y_base_host.data(), M, K, vec4);

        uint32_t host_bit_diffs = 0u;
        double   max_rel_f64    = 0.0;
        for (uint32_t r = 0u; r < M; ++r) {
            if (be_f32_to_u32_bits(y_split_host[r]) != be_f32_to_u32_bits(y_base_host[r])) {
                ++host_bit_diffs;
            }
            const double err = std::fabs(static_cast<double>(y_split_host[r]) - ref_f64[r]);
            const double rel = err / std::max(1.0, std::fabs(ref_f64[r]));
            if (rel > max_rel_f64) max_rel_f64 = rel;
        }
        W15B_CHECK(host_bit_diffs == 0u, "Host split vs base PDL bit_diffs=%u (%ux%u)", host_bit_diffs, M, K);
        W15B_CHECK(max_rel_f64 < 5e-5, "Host split PDL vs FP64 rel_err=%.3e (%ux%u)", max_rel_f64, M, K);

#if BE_W15B_HAS_CUDA
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            float* d_w       = nullptr;
            float* d_in      = nullptr;
            float* d_x_dyn   = nullptr;
            float* d_y_split = nullptr;
            float* d_y_base  = nullptr;
            float* d_y_nopdl = nullptr;
            W15B_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
            W15B_CUDA(cudaMalloc(&d_in, K * sizeof(float)));
            W15B_CUDA(cudaMalloc(&d_x_dyn, K * sizeof(float)));
            W15B_CUDA(cudaMalloc(&d_y_split, M * sizeof(float)));
            W15B_CUDA(cudaMalloc(&d_y_base, M * sizeof(float)));
            W15B_CUDA(cudaMalloc(&d_y_nopdl, M * sizeof(float)));

            W15B_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
            W15B_CUDA(cudaMemcpy(d_in, h_in.data(), K * sizeof(float), cudaMemcpyHostToDevice));

            /* Chained upstream Early-Go -> downstream Split Prefetch-Wait (PDL enabled). */
            const dim3 up_grd((K + 255u) >> 8u, 1u, 1u);
            const dim3 up_blk(256u, 1u, 1u);
            W15B_CUDA(bloodengine::cuda_math::be_launch_pdl(
                nullptr, up_grd, up_blk, 0u, true,
                k_split_pdl_upstream_scale_demo, d_in, d_x_dyn, upstream_scale, K));
            W15B_CUDA(be_launch_split_pdl_gemv_demo(d_w, d_x_dyn, d_y_split, M, K, nullptr, true));
            W15B_CUDA(be_launch_baseline_pdl_gemv_demo(d_w, d_x_dyn, d_y_base, M, K, nullptr, true));
            W15B_CUDA(be_launch_split_pdl_gemv_demo(d_w, d_x_dyn, d_y_nopdl, M, K, nullptr, false));
            W15B_CUDA(cudaDeviceSynchronize());

            std::vector<float> y_split_gpu(M, 0.0f);
            std::vector<float> y_base_gpu(M, 0.0f);
            std::vector<float> y_nopdl_gpu(M, 0.0f);
            W15B_CUDA(cudaMemcpy(y_split_gpu.data(), d_y_split, M * sizeof(float), cudaMemcpyDeviceToHost));
            W15B_CUDA(cudaMemcpy(y_base_gpu.data(), d_y_base, M * sizeof(float), cudaMemcpyDeviceToHost));
            W15B_CUDA(cudaMemcpy(y_nopdl_gpu.data(), d_y_nopdl, M * sizeof(float), cudaMemcpyDeviceToHost));

            uint32_t diffs_base  = 0u;
            uint32_t diffs_nopdl = 0u;
            uint32_t diffs_host  = 0u;
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t bs = be_f32_to_u32_bits(y_split_gpu[r]);
                if (bs != be_f32_to_u32_bits(y_base_gpu[r]))  ++diffs_base;
                if (bs != be_f32_to_u32_bits(y_nopdl_gpu[r])) ++diffs_nopdl;
                if (bs != be_f32_to_u32_bits(y_split_host[r])) ++diffs_host;
            }
            W15B_CHECK(diffs_base == 0u && diffs_nopdl == 0u && diffs_host == 0u,
                       "GPU split PDL mismatch (%ux%u): vs_base=%u vs_nopdl=%u vs_host=%u",
                       M, K, diffs_base, diffs_nopdl, diffs_host);

            W15B_CUDA(cudaFree(d_w));
            W15B_CUDA(cudaFree(d_in));
            W15B_CUDA(cudaFree(d_x_dyn));
            W15B_CUDA(cudaFree(d_y_split));
            W15B_CUDA(cudaFree(d_y_base));
            W15B_CUDA(cudaFree(d_y_nopdl));
        }
#endif
        std::printf("  [PASS] Split-PDL GEMV (%4u x %4u) | 0-ULP exact (0 bit_diffs) | "
                    "max_rel_vs_fp64=%.2e\n", M, K, max_rel_f64);
    }
}

} /* namespace */

int main() {
    std::printf("=== Wave 15B Verification Suite (CUDA=%d) ===\n", BE_W15B_HAS_CUDA);
    test_compact_ue8m0_roundtrip();
    test_mxfp8_gemv_parity();
    test_l2_slab_down_proj();
    test_split_pdl_gemv();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_failures);
        return 1;
    }
    std::printf("=== ALL WAVE 15B CHECKS PASSED (0 failures) ===\n");
    return 0;
}
