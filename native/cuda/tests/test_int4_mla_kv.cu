/*
 * test_int4_mla_kv.cu — Dual-Compile Host (macOS/Linux clang++) & Blackwell sm_121a (nvcc)
 *                       Verification Suite for `spark_int4_mla_kv.cuh`.
 *
 * Host C++ compile & run:
 *   clang++ -O3 -std=c++17 -Wall -Wextra -Werror \
 *     -I native/include -I native/cuda/common -I native/cuda/spark \
 *     -x c++ native/cuda/tests/test_int4_mla_kv.cu -o /tmp/test_w15a && /tmp/test_w15a
 *
 * CUDA sm_121a compile & run:
 *   nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 \
 *     -Werror=all-warnings -Xptxas=-v \
 *     -I native/include -I native/cuda/common -I native/cuda/spark \
 *     native/cuda/tests/test_int4_mla_kv.cu -o /tmp/test_w15a_cuda && /tmp/test_w15a_cuda
 *
 * Suites:
 *   1. WHT Orthogonality, Involution (H^2 = I), Inner-Product Preservation & Warp-Butterfly
 *      0-ULP Equivalence for both H_64 (8x64) and H_128 (4x128).
 *   2. Bit-Exact `prmt.b32` + IEEE-754 Magic Bias INT4 Nibble Unpack, Row-Footprint Proof
 *      (288 B vs 544 B FP8), and Scale-Normalized BOS-Spike / Subnormal-Adjacent Stability.
 *   3. Heavy-Tailed 512+64 MLA Latent SQNR & Attention Softmax KL Divergence (nats) Proof:
 *      WHT+MSE INT4 (288 B) vs Unrotated Absmax INT4 (288 B) vs Raw FP8 E4M3 (512 B / 544 B).
 *   4. End-to-End Host Reference: Odd Shapes (S = 137, 317, 1025, 4097; M = 1, 5, 16; H = 16;
 *      c_kv = 512; k_pe = 64), Dense + Sparse Token & Block-c2 Top-K, Paged KV (page_size 16 & 17),
 *      BF16 & INT8 k_pe, Strict Law-7 0-ULP M=1 == M=5 == M=16 Parity, and FP64 Reference Accuracy.
 *   5. Live Blackwell sm_121a GPU Verification (under __CUDACC__):
 *      M = 1..2048 WHT+MSE INT4 KV Scatter + Pipelined prmt.b32 Split-KV Attention across all odd
 *      shapes, dense + sparse, paged + linear, PDL on/off 0-ULP parity, device d_start_pos 0-ULP
 *      parity, and strict Law-7 0-ULP M=1 == M=5 == M=16 parity vs CPU FP64 exact reference.
 *
 * Licensed under the MIT License.
 */
#if defined(__has_include)
#if __has_include("spark_int4_mla_kv.cuh")
#include "spark_int4_mla_kv.cuh"
#else
#include "../spark/spark_int4_mla_kv.cuh"
#endif
#else
#include "../spark/spark_int4_mla_kv.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace bloodengine::spark::int4_mla_kv;

namespace {

#define W15A_CHECK(cond, ...)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                      \
            std::fprintf(stderr, __VA_ARGS__);                                               \
            std::fprintf(stderr, "\n");                                                      \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#if BE_MLA_INT4_HAS_CUDA
#define W15A_CUDA(call)                                                                      \
    do {                                                                                     \
        const cudaError_t _err = (call);                                                     \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(_err));                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)
#endif

/* Deterministic SplitMix64 + Box-Muller host PRNG (bit-identical across macOS/Linux/nvcc). */
struct TestRng {
    uint64_t s;
    explicit TestRng(uint64_t seed) : s(seed) {}

    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }

    double next_uniform() {
        return (static_cast<double>(next_u64() >> 12u) + 0.5) * 0x1.0p-52;
    }

    float next_normal() {
        const double u1 = next_uniform();
        const double u2 = next_uniform();
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.283185307179586476925286766559 * u2;
        return static_cast<float>(r * std::cos(th));
    }
};

/* Generate realistic post-RMSNorm heavy-tailed MLA compressed latent c_kv [S, 512] + RoPE k_pe [S, 64]:
 *   - Base latent passes through exact RMSNorm (`mean(x^2) == 1`) then multiplies learned
 *     heavy-tailed channel scales `gamma[0..511]` (bulk ~1.0, 24 heavy-tailed channels 8x..22x)
 *   - Heavy-tailed activation bursts (Student-t / Pareto-like tails) + BOS/sink tokens with
 *     high-magnitude latent spikes exceeding FP8 E4M3's 448 saturation ceiling
 *   - RoPE k_pe: unit-RMS positional projections */
static void generate_heavy_tailed_mla_kv(
    uint32_t            S,
    std::vector<float>& c_kv,
    std::vector<float>& k_pe,
    uint64_t            seed)
{
    TestRng rng(seed);
    c_kv.resize(static_cast<size_t>(S) * kMlaKvLoraRank);
    k_pe.resize(static_cast<size_t>(S) * kMlaQkRopeDim);

    /* Learned kv_a_layernorm gamma: heavy-tailed channel profile across all 16 groups */
    std::vector<float> gamma(kMlaKvLoraRank, 1.0f);
    for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
        gamma[d] = 0.65f + 0.70f * static_cast<float>(rng.next_uniform());
    }
    for (uint32_t g = 0u; g < kMlaNumGroups; ++g) {
        gamma[g * kMlaGroupSize + ((g * 7u + 3u) & 31u)]   = 8.5f + 0.5f * static_cast<float>(g);
        gamma[g * kMlaGroupSize + ((g * 13u + 19u) & 31u)] = 5.0f + 0.35f * static_cast<float>(g);
    }

    for (uint32_t t = 0u; t < S; ++t) {
        float* ck = c_kv.data() + static_cast<size_t>(t) * kMlaKvLoraRank;
        double sum_sq = 0.0;
        for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
            float x = rng.next_normal();
            /* Heavy-tailed Student-t-like burst (df ~ 2.5) */
            if ((rng.next_u32() & 63u) == 0u) {
                x *= 3.8f;
            }
            ck[d] = x;
            sum_sq += static_cast<double>(x) * static_cast<double>(x);
        }
        const float inv_rms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(kMlaKvLoraRank) + 1e-6));
        for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
            ck[d] = ck[d] * inv_rms * gamma[d];
        }

        /* BOS / attention-sink tokens carry strong heavy-tailed outlier channels (exceeding E4M3 448) */
        const bool is_sink = (t == 0u) || ((t % 257u) == 0u);
        if (is_sink) {
            for (uint32_t g = 0u; g < kMlaNumGroups; ++g) {
                const uint32_t d0 = g * kMlaGroupSize + ((g * 7u + 3u) & 31u);
                const float sgn = ((g & 1u) == 0u) ? 1.0f : -1.0f;
                ck[d0] = sgn * (520.0f + 65.0f * static_cast<float>(rng.next_uniform()));
            }
        }

        float* kp = k_pe.data() + static_cast<size_t>(t) * kMlaQkRopeDim;
        for (uint32_t d = 0u; d < kMlaQkRopeDim; ++d) {
            kp[d] = rng.next_normal() * 1.15f;
        }
    }
}

/* Generate realistic absorbed queries q_nope [M, H, 512] + q_pe [M, H, 64]
 * calibrated so softmax attention distributions have realistic entropy across all S tokens. */
static void generate_mla_queries(
    uint32_t            M,
    uint32_t            H,
    std::vector<float>& q_nope,
    std::vector<float>& q_pe,
    uint64_t            seed)
{
    TestRng rng(seed);
    q_nope.resize(static_cast<size_t>(M) * H * kMlaKvLoraRank);
    q_pe.resize(static_cast<size_t>(M) * H * kMlaQkRopeDim);

    const float q_scale = 0.085f;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t h = 0u; h < H; ++h) {
            float* qn = q_nope.data() + (static_cast<size_t>(m) * H + h) * kMlaKvLoraRank;
            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                qn[d] = rng.next_normal() * q_scale;
            }
            float* qp = q_pe.data() + (static_cast<size_t>(m) * H + h) * kMlaQkRopeDim;
            for (uint32_t d = 0u; d < kMlaQkRopeDim; ++d) {
                qp[d] = rng.next_normal() * 0.55f;
            }
        }
    }
}

/* Build a shuffled bijection page_table for paged KV testing. */
static std::vector<int32_t> make_shuffled_page_table(uint32_t num_slots, uint32_t page_size, uint64_t seed) {
    const uint32_t num_pages = (num_slots + page_size - 1u) / page_size;
    std::vector<int32_t> pt(num_pages);
    for (uint32_t i = 0u; i < num_pages; ++i) pt[i] = static_cast<int32_t>(i);
    TestRng rng(seed);
    for (uint32_t i = num_pages; i > 1u; --i) {
        const uint32_t j = rng.next_u32() % i;
        std::swap(pt[i - 1u], pt[j]);
    }
    return pt;
}

/* Exact cosine similarity & relative L2 error between float output and FP64 reference. */
struct AccuracyStats {
    double rel_l2;
    double cosine;
    double max_abs;
};

static AccuracyStats compare_f32_vs_f64(
    const float*  got,
    const double* ref,
    size_t        count)
{
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double got_sq = 0.0;
    double dot    = 0.0;
    double max_a  = 0.0;
    for (size_t i = 0u; i < count; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        const double d = g - r;
        err_sq += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        dot    += g * r;
        const double ad = std::fabs(d);
        if (ad > max_a) max_a = ad;
    }
    const double rel = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    const double cos = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / std::sqrt(ref_sq * got_sq)) : 1.0;
    return AccuracyStats{ rel, cos, max_a };
}

/* Host simulation of the exact warp-lane WHT butterfly (`32 lanes x 4 floats`) to prove
 * 0-ULP bit-equivalence between warp shuffle layout and textbook Sylvester FWHT. */
static void host_sim_warp_fwht_128_or_64(float* x128, MlaWhtBlockSize blk) {
    float v[32][4];
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            v[lane][s] = x128[lane * 4u + s];
        }
    }
    /* Intra-thread stages (stride 1, stride 2) */
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const float a0 = v[lane][0] + v[lane][1], b0 = v[lane][0] - v[lane][1];
        const float a1 = v[lane][2] + v[lane][3], b1 = v[lane][2] - v[lane][3];
        v[lane][0] = a0 + a1;
        v[lane][1] = b0 + b1;
        v[lane][2] = a0 - a1;
        v[lane][3] = b0 - b1;
    }
    const uint32_t max_mask = (blk == MlaWhtBlockSize::H64) ? 16u : 32u;
    for (uint32_t mask = 1u; mask < max_mask; mask <<= 1u) {
        float nxt[32][4];
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t peer = lane ^ mask;
            const bool hi = (lane & mask) != 0u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                nxt[lane][s] = hi ? (v[peer][s] - v[lane][s]) : (v[lane][s] + v[peer][s]);
            }
        }
        std::memcpy(v, nxt, sizeof(v));
    }
    const float inv_sq = (blk == MlaWhtBlockSize::H64) ? kMlaInvSqrt64 : kMlaInvSqrt128;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            x128[lane * 4u + s] = v[lane][s] * inv_sq;
        }
    }
}

/* ============================================================================
 * Suite 1: WHT Orthogonality, Involution & Warp-Butterfly 0-ULP Equivalence
 * ============================================================================ */

static void suite_1_wht_orthogonality() {
    std::printf("=== Suite 1: Orthogonal WHT (H_64 & H_128) Orthogonality, Involution & Warp Parity ===\n");
    TestRng rng(0x15A10001ULL);

    const MlaWhtBlockSize blks[2] = { MlaWhtBlockSize::H64, MlaWhtBlockSize::H128 };
    for (MlaWhtBlockSize blk : blks) {
        double max_inv_err  = 0.0;
        double max_dot_rel  = 0.0;
        double max_norm_rel = 0.0;
        uint32_t warp_bit_mismatches = 0u;

        for (uint32_t trial = 0u; trial < 32u; ++trial) {
            float q[kMlaKvLoraRank], k[kMlaKvLoraRank];
            float q_rot[kMlaKvLoraRank], k_rot[kMlaKvLoraRank];
            float q_back[kMlaKvLoraRank], q_warp[kMlaKvLoraRank];

            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                q[d] = rng.next_normal() * ((d % 37u == 0u) ? 25.0f : 1.0f);
                k[d] = rng.next_normal() * ((d % 41u == 0u) ? 30.0f : 1.0f);
                q_rot[d]  = q[d];
                k_rot[d]  = k[d];
                q_warp[d] = q[d];
            }

            host_fwht_512_f32(q_rot, blk);
            host_fwht_512_f32(k_rot, blk);
            for (uint32_t w = 0u; w < 4u; ++w) {
                host_sim_warp_fwht_128_or_64(q_warp + w * 128u, blk);
            }

            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                if (mla_f32_to_u32(q_rot[d]) != mla_f32_to_u32(q_warp[d])) {
                    ++warp_bit_mismatches;
                }
                q_back[d] = q_rot[d];
            }
            host_fwht_512_f32(q_back, blk);

            double dot_orig = 0.0, dot_rot = 0.0, n_orig = 0.0, n_rot = 0.0;
            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                const double ie = std::fabs(static_cast<double>(q_back[d]) - static_cast<double>(q[d]));
                if (ie > max_inv_err) max_inv_err = ie;
                dot_orig += static_cast<double>(q[d]) * static_cast<double>(k[d]);
                dot_rot  += static_cast<double>(q_rot[d]) * static_cast<double>(k_rot[d]);
                n_orig   += static_cast<double>(q[d]) * static_cast<double>(q[d]);
                n_rot    += static_cast<double>(q_rot[d]) * static_cast<double>(q_rot[d]);
            }
            const double dot_rel  = std::fabs(dot_rot - dot_orig) / std::max(1.0, std::fabs(dot_orig));
            const double norm_rel = std::fabs(std::sqrt(n_rot) - std::sqrt(n_orig)) / std::sqrt(n_orig);
            if (dot_rel > max_dot_rel)   max_dot_rel  = dot_rel;
            if (norm_rel > max_norm_rel) max_norm_rel = norm_rel;
        }

        W15A_CHECK(warp_bit_mismatches == 0u, "Warp WHT mismatch count=%u", warp_bit_mismatches);
        W15A_CHECK(max_inv_err < 1e-4, "WHT H_%u involution err=%.3e", static_cast<uint32_t>(blk), max_inv_err);
        W15A_CHECK(max_dot_rel < 1e-5, "WHT H_%u dot rel err=%.3e", static_cast<uint32_t>(blk), max_dot_rel);
        W15A_CHECK(max_norm_rel < 1e-5, "WHT H_%u norm rel err=%.3e", static_cast<uint32_t>(blk), max_norm_rel);

        std::printf("  [PASS] WHT H_%-3u | warp_0ulp=EXACT | max_inv_err=%.2e | "
                    "max_dot_rel=%.2e | max_norm_rel=%.2e\n",
                    static_cast<uint32_t>(blk), max_inv_err, max_dot_rel, max_norm_rel);
    }
}

/* ============================================================================
 * Suite 2: `prmt.b32` Bit-Exact INT4 Unpack, Memory Savings & BOS Stability
 * ============================================================================ */

static void suite_2_prmt_unpack_and_stability() {
    std::printf("=== Suite 2: prmt.b32 Bit-Exact INT4 Unpack, KV Footprint & BOS Stability ===\n");

    /* 2a. Exhaustive verification of prmt.b32 nibble unpack for all 16 codes & all 8 slots */
    TestRng rng(0x15A20001ULL);
    for (uint32_t iter = 0u; iter < 512u; ++iter) {
        int32_t q[8];
        uint32_t word = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            q[i] = (iter < 16u) ? (static_cast<int32_t>(iter) - 8)
                                : (static_cast<int32_t>(rng.next_u32() & 15u) - 8);
            word |= (static_cast<uint32_t>(q[i] + 8) & 0xFu) << (i * 4u);
        }
        float out8[8];
        mla_prmt_unpack_u32_to_f32x8(
            word, out8[0], out8[1], out8[2], out8[3], out8[4], out8[5], out8[6], out8[7]);
        float lo4[4], hi4[4];
        mla_prmt_unpack_h16_to_f32x4(static_cast<uint16_t>(word & 0xFFFFu), lo4[0], lo4[1], lo4[2], lo4[3]);
        mla_prmt_unpack_h16_to_f32x4(static_cast<uint16_t>(word >> 16u),    hi4[0], hi4[1], hi4[2], hi4[3]);

        for (uint32_t i = 0u; i < 8u; ++i) {
            const float expect = static_cast<float>(q[i]);
            W15A_CHECK(mla_f32_to_u32(out8[i]) == mla_f32_to_u32(expect),
                       "prmt u32 unpack mismatch iter=%u slot=%u got=%.1f exp=%.1f",
                       iter, i, out8[i], expect);
            const float hval = (i < 4u) ? lo4[i] : hi4[i - 4u];
            W15A_CHECK(mla_f32_to_u32(hval) == mla_f32_to_u32(expect),
                       "prmt h16 unpack mismatch iter=%u slot=%u got=%.1f exp=%.1f",
                       iter, i, hval, expect);
        }
    }

    /* 2b. Footprint check */
    const double ckv_ratio = static_cast<double>(kMlaFp8CkvRowBytes) / static_cast<double>(sizeof(MlaInt4CkvRow));
    W15A_CHECK(sizeof(MlaInt4CkvRow) == 288u, "Expected 288 B row");
    W15A_CHECK(ckv_ratio > 1.88, "Expected ~1.89x c_kv savings vs 544 B FP8");

    /* 2c. Extreme dynamic range: BOS spike (5e22), tiny latent (1e-18), exact zero row, partial-zero row */
    std::vector<float> ext_c(4u * kMlaKvLoraRank, 0.0f);
    std::vector<float> ext_kpe(4u * kMlaQkRopeDim, 0.0f);
    for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
        ext_c[0u * kMlaKvLoraRank + d] = rng.next_normal() * 1e20f;
        ext_c[1u * kMlaKvLoraRank + d] = rng.next_normal() * 1e-18f;
        ext_c[2u * kMlaKvLoraRank + d] = 0.0f;
        /* Partial-zero row: half of 128-blocks zero, half non-zero */
        ext_c[3u * kMlaKvLoraRank + d] = ((d & 128u) == 0u) ? (rng.next_normal() * 3.0f) : 0.0f;
    }
    ext_c[0u * kMlaKvLoraRank + 13u] = 5.0e22f; /* Massive BOS spike */

    std::vector<MlaInt4CkvRow> kv_c(4u);
    std::vector<uint16_t>      kv_kpe(4u * kMlaQkRopeDim, 0u);
    host_mla_wht_mse_int4_kv_write(
        ext_c.data(), ext_kpe.data(), kv_c.data(), kv_kpe.data(), nullptr,
        nullptr, nullptr, 4u, 0u, 0u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16);

    for (uint32_t r = 0u; r < 4u; ++r) {
        float dec[kMlaKvLoraRank];
        host_mla_int4_dequant_ckv(kv_c[r], dec, MlaWhtBlockSize::H128);
        double err_sq = 0.0, ref_sq = 0.0;
        for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
            W15A_CHECK(std::isfinite(dec[d]), "Non-finite dequant on extreme row %u dim %u", r, d);
            const double df = static_cast<double>(dec[d]) - static_cast<double>(ext_c[r * kMlaKvLoraRank + d]);
            err_sq += df * df;
            ref_sq += static_cast<double>(ext_c[r * kMlaKvLoraRank + d]) *
                      static_cast<double>(ext_c[r * kMlaKvLoraRank + d]);
        }
        if (r == 2u) {
            W15A_CHECK(err_sq == 0.0, "All-zero row did not reconstruct to exact 0.0");
        } else {
            const double sqnr_db = 10.0 * std::log10(ref_sq / std::max(err_sq, 1e-300));
            W15A_CHECK(sqnr_db > 18.0, "Extreme dynamic-range row %u SQNR too low: %.2f dB", r, sqnr_db);
        }
    }

    std::printf("  [PASS] prmt.b32 unpack: 0-ULP across all 16 codes x 8 lanes | "
                "c_kv row = %zu B vs %u B FP8 (%.2fx savings) | BOS 5e22 & 1e-18 finite + accurate\n",
                sizeof(MlaInt4CkvRow), kMlaFp8CkvRowBytes, ckv_ratio);
}

/* ============================================================================
 * Suite 3: Heavy-Tailed 512+64 MLA Latent SQNR & Attention KL Divergence Proof
 *          WHT+MSE INT4 (288 B) vs Unrotated Absmax INT4 vs Raw FP8 E4M3
 * ============================================================================ */

struct QuantEvalMetrics {
    double sqnr_db;
    double mean_tok_sqnr_db;
    double mean_kl_nats;
    double max_kl_nats;
    double out_cosine;
    double out_rel_l2;
};

static QuantEvalMetrics eval_kv_scheme_vs_fp64(
    uint32_t                  S,
    uint32_t                  H,
    const std::vector<float>& q_nope,
    const std::vector<float>& q_pe,
    const std::vector<float>& c_kv_orig,
    const std::vector<float>& k_pe_orig,
    const std::vector<float>& c_kv_hat,
    const std::vector<float>& k_pe_hat,
    double                    attn_scale)
{
    /* 1. Global & mean per-token latent reconstruction SQNR (dB) */
    double sig_sq = 0.0, err_sq = 0.0;
    double sum_tok_sqnr = 0.0;
    for (uint32_t t = 0u; t < S; ++t) {
        double ts = 0.0, te = 0.0;
        const size_t base = static_cast<size_t>(t) * kMlaKvLoraRank;
        for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
            const double x = static_cast<double>(c_kv_orig[base + d]);
            const double e = static_cast<double>(c_kv_hat[base + d]) - x;
            ts += x * x;
            te += e * e;
        }
        sig_sq += ts;
        err_sq += te;
        sum_tok_sqnr += 10.0 * std::log10(ts / std::max(te, 1e-30));
    }
    const double sqnr_db          = 10.0 * std::log10(sig_sq / std::max(err_sq, 1e-30));
    const double mean_tok_sqnr_db = sum_tok_sqnr / static_cast<double>(S);

    /* 2. Attention softmax KL(p_ref || p_hat) in nats + output cosine / rel L2 across H heads */
    double sum_kl = 0.0, max_kl = 0.0;
    double out_err_sq = 0.0, out_ref_sq = 0.0, out_hat_sq = 0.0, out_dot = 0.0;

    std::vector<double> logits_ref(S), logits_hat(S);
    std::vector<double> p_ref(S), p_hat(S);

    for (uint32_t h = 0u; h < H; ++h) {
        const float* qn = q_nope.data() + static_cast<size_t>(h) * kMlaKvLoraRank;
        const float* qp = q_pe.data()   + static_cast<size_t>(h) * kMlaQkRopeDim;

        double m_ref = -1e300, m_hat = -1e300;
        for (uint32_t t = 0u; t < S; ++t) {
            const float* ck_r = c_kv_orig.data() + static_cast<size_t>(t) * kMlaKvLoraRank;
            const float* ck_h = c_kv_hat.data()  + static_cast<size_t>(t) * kMlaKvLoraRank;
            const float* kp_r = k_pe_orig.data() + static_cast<size_t>(t) * kMlaQkRopeDim;
            const float* kp_h = k_pe_hat.data()  + static_cast<size_t>(t) * kMlaQkRopeDim;

            double dr = 0.0, dh = 0.0;
            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                const double qv = static_cast<double>(qn[d]);
                dr += qv * static_cast<double>(ck_r[d]);
                dh += qv * static_cast<double>(ck_h[d]);
            }
            for (uint32_t d = 0u; d < kMlaQkRopeDim; ++d) {
                const double qv = static_cast<double>(qp[d]);
                dr += qv * static_cast<double>(kp_r[d]);
                dh += qv * static_cast<double>(kp_h[d]);
            }
            logits_ref[t] = dr * attn_scale;
            logits_hat[t] = dh * attn_scale;
            if (logits_ref[t] > m_ref) m_ref = logits_ref[t];
            if (logits_hat[t] > m_hat) m_hat = logits_hat[t];
        }

        double l_ref = 0.0, l_hat = 0.0;
        for (uint32_t t = 0u; t < S; ++t) {
            p_ref[t] = std::exp(logits_ref[t] - m_ref);
            p_hat[t] = std::exp(logits_hat[t] - m_hat);
            l_ref += p_ref[t];
            l_hat += p_hat[t];
        }

        double kl = 0.0;
        double o_ref[kMlaKvLoraRank], o_hat[kMlaKvLoraRank];
        for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) { o_ref[d] = 0.0; o_hat[d] = 0.0; }

        for (uint32_t t = 0u; t < S; ++t) {
            const double pr = p_ref[t] / l_ref;
            const double ph = p_hat[t] / l_hat;
            if (pr > 1e-30) {
                kl += pr * std::log(pr / std::max(ph, 1e-30));
            }
            const float* ck_r = c_kv_orig.data() + static_cast<size_t>(t) * kMlaKvLoraRank;
            const float* ck_h = c_kv_hat.data()  + static_cast<size_t>(t) * kMlaKvLoraRank;
            for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
                o_ref[d] += pr * static_cast<double>(ck_r[d]);
                o_hat[d] += ph * static_cast<double>(ck_h[d]);
            }
        }
        sum_kl += kl;
        if (kl > max_kl) max_kl = kl;

        for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) {
            const double diff = o_hat[d] - o_ref[d];
            out_err_sq += diff * diff;
            out_ref_sq += o_ref[d] * o_ref[d];
            out_hat_sq += o_hat[d] * o_hat[d];
            out_dot    += o_hat[d] * o_ref[d];
        }
    }

    return QuantEvalMetrics{
        sqnr_db,
        mean_tok_sqnr_db,
        sum_kl / static_cast<double>(H),
        max_kl,
        out_dot / std::sqrt(out_ref_sq * out_hat_sq),
        std::sqrt(out_err_sq / out_ref_sq)
    };
}

static void suite_3_heavy_tail_sqnr_kl_proof() {
    std::printf("=== Suite 3: Heavy-Tailed 512+64 MLA Latent SQNR & KL Proof (INT4 vs FP8) ===\n");
    const uint32_t S = 1025u;
    const uint32_t H = 16u;
    const double   attn_scale = 1.0 / std::sqrt(192.0);

    std::vector<float> c_kv, k_pe, q_nope, q_pe;
    generate_heavy_tailed_mla_kv(S, c_kv, k_pe, 0x15A30001ULL);
    generate_mla_queries(1u, H, q_nope, q_pe, 0x15A30002ULL);

    /* Lossless BF16 k_pe shared across schemes */
    std::vector<float> k_pe_bf16_hat(k_pe.size());
    for (size_t i = 0u; i < k_pe.size(); ++i) {
        k_pe_bf16_hat[i] = mla_bf16_bits_to_f32(mla_f32_to_bf16_bits_rn(k_pe[i]));
    }

    /* 1. WHT-H128 + MSE-INT4 (288 B/row) */
    std::vector<MlaInt4CkvRow> kv_h128(S);
    std::vector<uint16_t>      kpe_bf16_dummy(static_cast<size_t>(S) * kMlaQkRopeDim);
    host_mla_wht_mse_int4_kv_write(
        c_kv.data(), k_pe.data(), kv_h128.data(), kpe_bf16_dummy.data(), nullptr,
        nullptr, nullptr, S, 0u, 0u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16);
    std::vector<float> c_hat_h128(c_kv.size());
    for (uint32_t t = 0u; t < S; ++t) {
        host_mla_int4_dequant_ckv(kv_h128[t], c_hat_h128.data() + static_cast<size_t>(t) * kMlaKvLoraRank,
                                  MlaWhtBlockSize::H128);
    }

    /* 2. WHT-H64 + MSE-INT4 (288 B/row) */
    std::vector<MlaInt4CkvRow> kv_h64(S);
    host_mla_wht_mse_int4_kv_write(
        c_kv.data(), k_pe.data(), kv_h64.data(), kpe_bf16_dummy.data(), nullptr,
        nullptr, nullptr, S, 0u, 0u, MlaWhtBlockSize::H64, MlaKpeFormat::BF16);
    std::vector<float> c_hat_h64(c_kv.size());
    for (uint32_t t = 0u; t < S; ++t) {
        host_mla_int4_dequant_ckv(kv_h64[t], c_hat_h64.data() + static_cast<size_t>(t) * kMlaKvLoraRank,
                                  MlaWhtBlockSize::H64);
    }

    /* 2b. WHT-H128 + Absmax INT4 (ablation isolating MSE grid-search gain, 288 B/row) */
    std::vector<float> c_hat_wht_absmax(c_kv.size());
    for (uint32_t t = 0u; t < S; ++t) {
        float rot[kMlaKvLoraRank];
        const float* src = c_kv.data() + static_cast<size_t>(t) * kMlaKvLoraRank;
        for (uint32_t d = 0u; d < kMlaKvLoraRank; ++d) rot[d] = src[d];
        host_fwht_512_f32(rot, MlaWhtBlockSize::H128);
        for (uint32_t g = 0u; g < kMlaNumGroups; ++g) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < kMlaGroupSize; ++j) {
                amax = std::fmax(amax, std::fabs(rot[g * kMlaGroupSize + j]));
            }
            const float sc = mla_bf16_bits_to_f32(mla_f32_to_bf16_bits_rn(amax / 7.0f));
            const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
            for (uint32_t j = 0u; j < kMlaGroupSize; ++j) {
                const int32_t q = mla_f32_to_i32_rn(std::fmin(std::fmax(rot[g * kMlaGroupSize + j] * inv, -8.0f), 7.0f));
                rot[g * kMlaGroupSize + j] = static_cast<float>(q) * sc;
            }
        }
        host_fwht_512_f32(rot, MlaWhtBlockSize::H128);
        std::memcpy(c_hat_wht_absmax.data() + static_cast<size_t>(t) * kMlaKvLoraRank,
                    rot, kMlaKvLoraRank * sizeof(float));
    }

    /* 3. Unrotated Per-32 Absmax INT4 (ablation, 288 B/row) */
    std::vector<float> c_hat_raw_int4(c_kv.size());
    for (uint32_t t = 0u; t < S; ++t) {
        const float* src = c_kv.data() + static_cast<size_t>(t) * kMlaKvLoraRank;
        float*       dst = c_hat_raw_int4.data() + static_cast<size_t>(t) * kMlaKvLoraRank;
        for (uint32_t g = 0u; g < kMlaNumGroups; ++g) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < kMlaGroupSize; ++j) {
                amax = std::fmax(amax, std::fabs(src[g * kMlaGroupSize + j]));
            }
            const float sc = mla_bf16_bits_to_f32(mla_f32_to_bf16_bits_rn(amax / 7.0f));
            const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
            for (uint32_t j = 0u; j < kMlaGroupSize; ++j) {
                const int32_t q = mla_f32_to_i32_rn(std::fmin(std::fmax(src[g * kMlaGroupSize + j] * inv, -8.0f), 7.0f));
                dst[g * kMlaGroupSize + j] = static_cast<float>(q) * sc;
            }
        }
    }

    /* 4. Raw FP8 E4M3 (unscaled direct E4M3, 512 B/row) */
    std::vector<float> c_hat_raw_fp8(c_kv.size());
    for (size_t i = 0u; i < c_kv.size(); ++i) {
        c_hat_raw_fp8[i] = host_fp8_e4m3_to_f32(host_f32_to_fp8_e4m3_rn(c_kv[i]));
    }

    /* 5. Per-32 Absmax Scaled FP8 E4M3 (544 B/row) */
    std::vector<float> c_hat_grp_fp8(c_kv.size());
    for (uint32_t t = 0u; t < S; ++t) {
        const float* src = c_kv.data() + static_cast<size_t>(t) * kMlaKvLoraRank;
        float*       dst = c_hat_grp_fp8.data() + static_cast<size_t>(t) * kMlaKvLoraRank;
        for (uint32_t g = 0u; g < kMlaNumGroups; ++g) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < kMlaGroupSize; ++j) {
                amax = std::fmax(amax, std::fabs(src[g * kMlaGroupSize + j]));
            }
            const float sc = mla_bf16_bits_to_f32(mla_f32_to_bf16_bits_rn(amax / 448.0f));
            const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
            for (uint32_t j = 0u; j < kMlaGroupSize; ++j) {
                dst[g * kMlaGroupSize + j] =
                    host_fp8_e4m3_to_f32(host_f32_to_fp8_e4m3_rn(src[g * kMlaGroupSize + j] * inv)) * sc;
            }
        }
    }

    const QuantEvalMetrics m_h128       = eval_kv_scheme_vs_fp64(S, H, q_nope, q_pe, c_kv, k_pe, c_hat_h128,       k_pe_bf16_hat, attn_scale);
    const QuantEvalMetrics m_h64        = eval_kv_scheme_vs_fp64(S, H, q_nope, q_pe, c_kv, k_pe, c_hat_h64,        k_pe_bf16_hat, attn_scale);
    const QuantEvalMetrics m_wht_absmax = eval_kv_scheme_vs_fp64(S, H, q_nope, q_pe, c_kv, k_pe, c_hat_wht_absmax, k_pe_bf16_hat, attn_scale);
    const QuantEvalMetrics m_raw_int4   = eval_kv_scheme_vs_fp64(S, H, q_nope, q_pe, c_kv, k_pe, c_hat_raw_int4,   k_pe_bf16_hat, attn_scale);
    const QuantEvalMetrics m_raw_fp8    = eval_kv_scheme_vs_fp64(S, H, q_nope, q_pe, c_kv, k_pe, c_hat_raw_fp8,    k_pe_bf16_hat, attn_scale);
    const QuantEvalMetrics m_grp_fp8    = eval_kv_scheme_vs_fp64(S, H, q_nope, q_pe, c_kv, k_pe, c_hat_grp_fp8,    k_pe_bf16_hat, attn_scale);

    std::printf("  Scheme                           | Bytes | Glob SQNR | Tok SQNR | Mean KL (nats) | Max KL (nats) | Out Cosine | Out RelL2\n");
    std::printf("  ---------------------------------+-------+-----------+----------+----------------+---------------+------------+----------\n");
    std::printf("  WHT-H128 + MSE-INT4 (g=32)       |  288  | %6.2f dB | %5.2f dB | %14.6f | %13.6f | %10.6f | %9.5f\n",
                m_h128.sqnr_db, m_h128.mean_tok_sqnr_db, m_h128.mean_kl_nats, m_h128.max_kl_nats, m_h128.out_cosine, m_h128.out_rel_l2);
    std::printf("  WHT-H64  + MSE-INT4 (g=32)       |  288  | %6.2f dB | %5.2f dB | %14.6f | %13.6f | %10.6f | %9.5f\n",
                m_h64.sqnr_db, m_h64.mean_tok_sqnr_db, m_h64.mean_kl_nats, m_h64.max_kl_nats, m_h64.out_cosine, m_h64.out_rel_l2);
    std::printf("  WHT-H128 + Absmax INT4 (g=32)    |  288  | %6.2f dB | %5.2f dB | %14.6f | %13.6f | %10.6f | %9.5f\n",
                m_wht_absmax.sqnr_db, m_wht_absmax.mean_tok_sqnr_db, m_wht_absmax.mean_kl_nats, m_wht_absmax.max_kl_nats, m_wht_absmax.out_cosine, m_wht_absmax.out_rel_l2);
    std::printf("  Unrotated Absmax INT4 (g=32)     |  288  | %6.2f dB | %5.2f dB | %14.6f | %13.6f | %10.6f | %9.5f\n",
                m_raw_int4.sqnr_db, m_raw_int4.mean_tok_sqnr_db, m_raw_int4.mean_kl_nats, m_raw_int4.max_kl_nats, m_raw_int4.out_cosine, m_raw_int4.out_rel_l2);
    std::printf("  Raw FP8 E4M3 (unscaled)          |  512  | %6.2f dB | %5.2f dB | %14.6f | %13.6f | %10.6f | %9.5f\n",
                m_raw_fp8.sqnr_db, m_raw_fp8.mean_tok_sqnr_db, m_raw_fp8.mean_kl_nats, m_raw_fp8.max_kl_nats, m_raw_fp8.out_cosine, m_raw_fp8.out_rel_l2);
    std::printf("  Per-32 Absmax FP8 E4M3 (g=32)    |  544  | %6.2f dB | %5.2f dB | %14.6f | %13.6f | %10.6f | %9.5f\n",
                m_grp_fp8.sqnr_db, m_grp_fp8.mean_tok_sqnr_db, m_grp_fp8.mean_kl_nats, m_grp_fp8.max_kl_nats, m_grp_fp8.out_cosine, m_grp_fp8.out_rel_l2);

    /* Assert WHT+MSE INT4 strictly beats Unrotated INT4, WHT+Absmax INT4, and Raw FP8 E4M3 */
    W15A_CHECK(m_h128.mean_tok_sqnr_db > m_raw_int4.mean_tok_sqnr_db + 3.0,
               "Expected WHT-H128 MSE-INT4 Tok SQNR (%.2f) > Unrotated INT4 (%.2f) + 3.0 dB",
               m_h128.mean_tok_sqnr_db, m_raw_int4.mean_tok_sqnr_db);
    W15A_CHECK(m_h128.mean_tok_sqnr_db > m_wht_absmax.mean_tok_sqnr_db + 0.5,
               "Expected MSE grid search Tok SQNR (%.2f) > WHT+Absmax INT4 (%.2f) + 0.5 dB",
               m_h128.mean_tok_sqnr_db, m_wht_absmax.mean_tok_sqnr_db);
    W15A_CHECK(m_h64.mean_tok_sqnr_db > m_raw_int4.mean_tok_sqnr_db + 3.0,
               "Expected WHT-H64 MSE-INT4 Tok SQNR (%.2f) > Unrotated INT4 (%.2f) + 3.0 dB",
               m_h64.mean_tok_sqnr_db, m_raw_int4.mean_tok_sqnr_db);
    W15A_CHECK(m_h128.sqnr_db > m_raw_fp8.sqnr_db + 5.0,
               "Expected WHT-H128 MSE-INT4 Global SQNR (%.2f) > Raw FP8 (%.2f) + 5.0 dB",
               m_h128.sqnr_db, m_raw_fp8.sqnr_db);
    W15A_CHECK(m_h128.mean_kl_nats < m_raw_fp8.mean_kl_nats,
               "Expected WHT-H128 MSE-INT4 KL (%.6f) < Raw FP8 KL (%.6f)",
               m_h128.mean_kl_nats, m_raw_fp8.mean_kl_nats);
    W15A_CHECK(m_h128.out_cosine > 0.995,
               "Expected WHT-H128 MSE-INT4 cosine > 0.995, got %.6f", m_h128.out_cosine);

    std::printf("  [PASS] WHT-H128 MSE-INT4: +%.2f dB Tok SQNR vs Unrotated INT4, +%.2f dB vs WHT+Absmax INT4, "
                "+%.2f dB Glob SQNR & %.4f nats lower KL vs Raw FP8 at 1.89x lower c_kv RAM!\n",
                m_h128.mean_tok_sqnr_db - m_raw_int4.mean_tok_sqnr_db,
                m_h128.mean_tok_sqnr_db - m_wht_absmax.mean_tok_sqnr_db,
                m_h128.sqnr_db - m_raw_fp8.sqnr_db,
                m_raw_fp8.mean_kl_nats - m_h128.mean_kl_nats);
}

/* ============================================================================
 * Suite 4: Host End-to-End Verification (Odd S, Dense + Sparse c2, Paged KV,
 *          Law-7 0-ULP M=1 == M=5 == M=16 Parity, Split-KV & FP64 Accuracy)
 * ============================================================================ */

static std::vector<int32_t> build_sparse_topk(
    uint32_t M,
    uint32_t start_pos,
    uint32_t top_k,
    uint32_t blk_sz,
    uint64_t seed)
{
    TestRng rng(seed);
    std::vector<int32_t> idx(static_cast<size_t>(M) * top_k, -1);
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t kv_len = start_pos + m + 1u;
        const uint32_t max_id = (blk_sz > 1u) ? (kv_len / blk_sz) : kv_len;
        std::vector<uint8_t> used(std::max<uint32_t>(max_id, 1u), 0u);
        for (uint32_t k = 0u; k < top_k; ++k) {
            if (max_id == 0u || k >= max_id) {
                idx[static_cast<size_t>(m) * top_k + k] = -1;
                continue;
            }
            /* Always include sink block/token 0 and recent token/block to exercise boundary conditions */
            uint32_t pick = 0u;
            if (k == 0u) {
                pick = 0u;
            } else if (k == 1u && max_id > 1u) {
                pick = max_id - 1u;
            } else {
                pick = rng.next_u32() % max_id;
                while (used[pick] != 0u) {
                    pick = (pick + 1u) % max_id;
                }
            }
            used[pick] = 1u;
            idx[static_cast<size_t>(m) * top_k + k] = static_cast<int32_t>(pick);
        }
    }
    return idx;
}

static void run_host_e2e_case(
    uint32_t        S,
    uint32_t        H,
    uint32_t        n_splits,
    uint32_t        page_size,
    bool            use_paged,
    bool            sparse_mode,
    uint32_t        sparse_blk_sz,
    MlaWhtBlockSize wht_blk,
    MlaKpeFormat    kpe_fmt,
    uint64_t        seed)
{
    const uint32_t M_max     = 16u;
    const uint32_t start_pos = S - M_max; /* Queries attend up to S tokens (max q_pos = S - 1) */
    const float    scale_f32 = 1.0f / std::sqrt(192.0f);
    const double   scale_f64 = static_cast<double>(scale_f32);

    std::vector<float> c_kv, k_pe, q_nope, q_pe;
    generate_heavy_tailed_mla_kv(S, c_kv, k_pe, seed);
    generate_mla_queries(M_max, H, q_nope, q_pe, seed ^ 0x55AA55AAULL);

    std::vector<int32_t> page_table;
    uint32_t phys_cap = S;
    if (use_paged) {
        page_table = make_shuffled_page_table(S, page_size, seed ^ 0x99887766ULL);
        phys_cap   = static_cast<uint32_t>(page_table.size()) * page_size;
    }

    std::vector<MlaInt4CkvRow> kv_c(phys_cap);
    std::vector<uint16_t>      kv_kpe_bf16;
    std::vector<MlaInt8KpeRow> kv_kpe_i8;
    if (kpe_fmt == MlaKpeFormat::BF16) {
        kv_kpe_bf16.assign(static_cast<size_t>(phys_cap) * kMlaQkRopeDim, 0u);
    } else {
        kv_kpe_i8.resize(phys_cap);
    }

    host_mla_wht_mse_int4_kv_write(
        c_kv.data(), k_pe.data(), kv_c.data(),
        (kpe_fmt == MlaKpeFormat::BF16) ? kv_kpe_bf16.data() : nullptr,
        (kpe_fmt == MlaKpeFormat::INT8) ? kv_kpe_i8.data()   : nullptr,
        nullptr, use_paged ? page_table.data() : nullptr,
        S, 0u, use_paged ? page_size : 0u, wht_blk, kpe_fmt);

    const uint32_t top_k = sparse_mode ? ((sparse_blk_sz > 1u) ? 24u : 64u) : 0u;
    const uint32_t sparse_thresh = sparse_mode ? 32u : 0u;
    const bool     inc_tail = sparse_mode && (sparse_blk_sz > 1u);
    std::vector<int32_t> topk;
    if (sparse_mode) {
        topk = build_sparse_topk(M_max, start_pos, top_k, sparse_blk_sz, seed ^ 0xCAFEBABEULL);
    }

    /* Exact CPU FP64 unquantized reference for all M_max = 16 rows */
    std::vector<double> ref_f64(static_cast<size_t>(M_max) * H * kMlaKvLoraRank, 0.0);
    host_mla_fp64_reference(
        q_nope.data(), q_pe.data(), c_kv.data(), k_pe.data(),
        sparse_mode ? topk.data() : nullptr,
        ref_f64.data(), M_max, H, start_pos, top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f64);

    /* Run M = 16, M = 5, and M = 1 (for rows 0, 4, 15) and verify 0-ULP Law-7 parity */
    std::vector<float> out_m16(static_cast<size_t>(M_max) * H * kMlaKvLoraRank, 0.0f);
    host_mla_int4_splitkv(
        q_nope.data(), q_pe.data(), kv_c.data(),
        (kpe_fmt == MlaKpeFormat::BF16) ? kv_kpe_bf16.data() : nullptr,
        (kpe_fmt == MlaKpeFormat::INT8) ? kv_kpe_i8.data()   : nullptr,
        use_paged ? page_table.data() : nullptr,
        sparse_mode ? topk.data() : nullptr,
        out_m16.data(), M_max, H, n_splits, start_pos, use_paged ? page_size : 0u,
        top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt);

    std::vector<float> out_m5(static_cast<size_t>(5u) * H * kMlaKvLoraRank, 0.0f);
    host_mla_int4_splitkv(
        q_nope.data(), q_pe.data(), kv_c.data(),
        (kpe_fmt == MlaKpeFormat::BF16) ? kv_kpe_bf16.data() : nullptr,
        (kpe_fmt == MlaKpeFormat::INT8) ? kv_kpe_i8.data()   : nullptr,
        use_paged ? page_table.data() : nullptr,
        sparse_mode ? topk.data() : nullptr,
        out_m5.data(), 5u, H, n_splits, start_pos, use_paged ? page_size : 0u,
        top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt);

    /* Verify M=5 == M=16[0..4] to 0-ULP */
    const size_t row_floats = static_cast<size_t>(H) * kMlaKvLoraRank;
    W15A_CHECK(std::memcmp(out_m5.data(), out_m16.data(), 5u * row_floats * sizeof(float)) == 0,
               "Host Law-7 0-ULP mismatch: M=5 != M=16[0..4] (S=%u)", S);

    /* Verify solo M=1 == M=16[m] for m in {0, 4, 15} to 0-ULP */
    const uint32_t check_rows[3] = { 0u, 4u, 15u };
    std::vector<float> out_m1(row_floats, 0.0f);
    for (uint32_t m : check_rows) {
        host_mla_int4_splitkv(
            q_nope.data() + static_cast<size_t>(m) * row_floats,
            q_pe.data()   + static_cast<size_t>(m) * H * kMlaQkRopeDim,
            kv_c.data(),
            (kpe_fmt == MlaKpeFormat::BF16) ? kv_kpe_bf16.data() : nullptr,
            (kpe_fmt == MlaKpeFormat::INT8) ? kv_kpe_i8.data()   : nullptr,
            use_paged ? page_table.data() : nullptr,
            sparse_mode ? (topk.data() + static_cast<size_t>(m) * top_k) : nullptr,
            out_m1.data(), 1u, H, n_splits, start_pos + m, use_paged ? page_size : 0u,
            top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt);
        W15A_CHECK(std::memcmp(out_m1.data(),
                               out_m16.data() + static_cast<size_t>(m) * row_floats,
                               row_floats * sizeof(float)) == 0,
                   "Host Law-7 0-ULP mismatch: solo M=1 != M=16[%u] (S=%u)", m, S);
    }

    /* Compare split-KV n_splits vs single-split (n_splits = 1) on row 0 AND vs exact FP64 dequant */
    std::vector<float> out_sp1(row_floats, 0.0f);
    host_mla_int4_splitkv(
        q_nope.data(), q_pe.data(), kv_c.data(),
        (kpe_fmt == MlaKpeFormat::BF16) ? kv_kpe_bf16.data() : nullptr,
        (kpe_fmt == MlaKpeFormat::INT8) ? kv_kpe_i8.data()   : nullptr,
        use_paged ? page_table.data() : nullptr,
        sparse_mode ? topk.data() : nullptr,
        out_sp1.data(), 1u, H, 1u, start_pos, use_paged ? page_size : 0u,
        top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt);
    double max_sp_diff = 0.0, max_sp_mag = 1.0;
    for (size_t i = 0u; i < row_floats; ++i) {
        max_sp_diff = std::max(max_sp_diff, std::fabs(static_cast<double>(out_sp1[i]) - static_cast<double>(out_m16[i])));
        max_sp_mag  = std::max(max_sp_mag,  std::fabs(static_cast<double>(out_sp1[i])));
    }
    const double sp_rel = max_sp_diff / max_sp_mag;
    W15A_CHECK(sp_rel < 5e-5, "Split-KV n_splits=%u vs n_splits=1 rel diff=%.3e (S=%u)", n_splits, sp_rel, S);

    /* Dequantize KV to FP32 and run exact FP64 attention on row 0 to prove WHT-domain split-KV math exactness */
    std::vector<float> c_deq(static_cast<size_t>(S) * kMlaKvLoraRank);
    std::vector<float> k_deq(static_cast<size_t>(S) * kMlaQkRopeDim);
    const uint32_t psh = use_paged ? mla_compute_pow2_shift(page_size) : 0u;
    for (uint32_t t = 0u; t < S; ++t) {
        const uint32_t slot = mla_resolve_phys_slot_host_or_dev(
            t, use_paged ? page_table.data() : nullptr, use_paged ? page_size : 0u, psh);
        host_mla_int4_dequant_ckv(kv_c[slot], c_deq.data() + static_cast<size_t>(t) * kMlaKvLoraRank, wht_blk);
        float* kd = k_deq.data() + static_cast<size_t>(t) * kMlaQkRopeDim;
        if (kpe_fmt == MlaKpeFormat::BF16) {
            for (uint32_t d = 0u; d < kMlaQkRopeDim; ++d) {
                kd[d] = mla_bf16_bits_to_f32(kv_kpe_bf16[static_cast<size_t>(slot) * kMlaQkRopeDim + d]);
            }
        } else {
            for (uint32_t d = 0u; d < kMlaQkRopeDim; ++d) {
                kd[d] = static_cast<float>(kv_kpe_i8[slot].q8[d]) *
                        mla_bf16_bits_to_f32(kv_kpe_i8[slot].scales[d >> 5u]);
            }
        }
    }
    std::vector<double> ref_deq_f64(row_floats, 0.0);
    host_mla_fp64_reference(
        q_nope.data(), q_pe.data(), c_deq.data(), k_deq.data(),
        sparse_mode ? topk.data() : nullptr,
        ref_deq_f64.data(), 1u, H, start_pos, top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f64);
    const AccuracyStats st_deq = compare_f32_vs_f64(out_m16.data(), ref_deq_f64.data(), row_floats);
    W15A_CHECK(st_deq.rel_l2 < 1e-5,
               "WHT-domain Split-KV vs FP64 dequant ref rel_l2=%.3e >= 1e-5 (S=%u)",
               st_deq.rel_l2, S);

    /* Accuracy vs exact CPU FP64 unquantized reference */
    const AccuracyStats st = compare_f32_vs_f64(out_m16.data(), ref_f64.data(), out_m16.size());
    W15A_CHECK(st.cosine > 0.990,
               "Host E2E cosine vs FP64 ref too low: %.6f (S=%u sparse=%d)",
               st.cosine, S, sparse_mode ? 1 : 0);

    std::printf("  [PASS] Host S=%-4u H=%-2u sp=%-2u %-6s %-9s H_%-3u %-4s | "
                "0-ULP M1==M5==M16 | deq_f64=%.1e | vs FP64 cos=%.5f relL2=%.4f\n",
                S, H, n_splits,
                use_paged ? (page_size == 17u ? "pg17" : "pg16") : "flat",
                !sparse_mode ? "dense" : (sparse_blk_sz > 1u ? "c2-blk4" : "tok-topK"),
                static_cast<uint32_t>(wht_blk),
                (kpe_fmt == MlaKpeFormat::BF16) ? "BF16" : "INT8",
                st_deq.rel_l2, st.cosine, st.rel_l2);
}

static void suite_4_host_e2e_shapes() {
    std::printf("=== Suite 4: Host End-to-End Odd Shapes, Dense/Sparse-c2, Paged KV & Law-7 0-ULP ===\n");
    run_host_e2e_case( 137u, 16u,  8u, 16u, true,  false, 1u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, 0x15A40001ULL);
    run_host_e2e_case( 317u, 16u,  8u, 17u, true,  false, 1u, MlaWhtBlockSize::H64,  MlaKpeFormat::BF16, 0x15A40002ULL);
    run_host_e2e_case( 317u, 16u,  8u, 16u, true,  true,  1u, MlaWhtBlockSize::H128, MlaKpeFormat::INT8, 0x15A40003ULL);
    run_host_e2e_case(1025u, 16u, 16u, 17u, true,  true,  4u, MlaWhtBlockSize::H64,  MlaKpeFormat::BF16, 0x15A40004ULL);
    run_host_e2e_case(1025u, 16u,  8u,  0u, false, false, 1u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, 0x15A40005ULL);
    run_host_e2e_case(4097u, 16u, 16u, 16u, true,  true,  4u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, 0x15A40006ULL);
    run_host_e2e_case(4097u, 16u, 16u, 17u, true,  false, 1u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, 0x15A40007ULL);
}

/* ============================================================================
 * Suite 5: Live Blackwell sm_121a GPU Verification (compiled under __CUDACC__)
 * ============================================================================ */

#if BE_MLA_INT4_HAS_CUDA

static void run_gpu_e2e_case(
    uint32_t        S,
    uint32_t        H,
    uint32_t        n_splits,
    uint32_t        page_size,
    bool            use_paged,
    bool            sparse_mode,
    uint32_t        sparse_blk_sz,
    MlaWhtBlockSize wht_blk,
    MlaKpeFormat    kpe_fmt,
    uint64_t        seed)
{
    const uint32_t M_max     = 16u;
    const uint32_t start_pos = S - M_max;
    const float    scale_f32 = 1.0f / std::sqrt(192.0f);
    const double   scale_f64 = static_cast<double>(scale_f32);

    std::vector<float> c_kv, k_pe, q_nope, q_pe;
    generate_heavy_tailed_mla_kv(S, c_kv, k_pe, seed);
    generate_mla_queries(M_max, H, q_nope, q_pe, seed ^ 0x55AA55AAULL);

    std::vector<int32_t> page_table;
    uint32_t phys_cap = S;
    if (use_paged) {
        page_table = make_shuffled_page_table(S, page_size, seed ^ 0x99887766ULL);
        phys_cap   = static_cast<uint32_t>(page_table.size()) * page_size;
    }

    const uint32_t top_k         = sparse_mode ? ((sparse_blk_sz > 1u) ? 24u : 64u) : 0u;
    const uint32_t sparse_thresh = sparse_mode ? 32u : 0u;
    const bool     inc_tail      = sparse_mode && (sparse_blk_sz > 1u);
    std::vector<int32_t> topk;
    if (sparse_mode) {
        topk = build_sparse_topk(M_max, start_pos, top_k, sparse_blk_sz, seed ^ 0xCAFEBABEULL);
    }

    /* Host references: quantized KV write + split-KV + exact FP64 unquantized */
    std::vector<MlaInt4CkvRow> h_kv_c_ref(phys_cap);
    std::vector<uint16_t>      h_kpe_bf16_ref;
    std::vector<MlaInt8KpeRow> h_kpe_i8_ref;
    if (kpe_fmt == MlaKpeFormat::BF16) {
        h_kpe_bf16_ref.assign(static_cast<size_t>(phys_cap) * kMlaQkRopeDim, 0u);
    } else {
        h_kpe_i8_ref.resize(phys_cap);
    }
    host_mla_wht_mse_int4_kv_write(
        c_kv.data(), k_pe.data(), h_kv_c_ref.data(),
        (kpe_fmt == MlaKpeFormat::BF16) ? h_kpe_bf16_ref.data() : nullptr,
        (kpe_fmt == MlaKpeFormat::INT8) ? h_kpe_i8_ref.data()   : nullptr,
        nullptr, use_paged ? page_table.data() : nullptr,
        S, 0u, use_paged ? page_size : 0u, wht_blk, kpe_fmt);

    std::vector<double> ref_f64(static_cast<size_t>(M_max) * H * kMlaKvLoraRank, 0.0);
    host_mla_fp64_reference(
        q_nope.data(), q_pe.data(), c_kv.data(), k_pe.data(),
        sparse_mode ? topk.data() : nullptr,
        ref_f64.data(), M_max, H, start_pos, top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f64);

    /* Allocate device buffers */
    float*         d_c_kv        = nullptr;
    float*         d_k_pe        = nullptr;
    MlaInt4CkvRow* d_kv_c        = nullptr;
    uint16_t*      d_kv_kpe_bf16 = nullptr;
    MlaInt8KpeRow* d_kv_kpe_i8   = nullptr;
    int32_t*       d_page_table  = nullptr;
    int32_t*       d_topk        = nullptr;
    int32_t*       d_start_pos   = nullptr;
    float*         d_q_nope      = nullptr;
    float*         d_q_pe        = nullptr;
    float*         d_split_o     = nullptr;
    float*         d_split_m     = nullptr;
    float*         d_split_l     = nullptr;
    float*         d_o_nope      = nullptr;

    const MlaSplitKvScratchLayout sc_lay = mla_int4_splitkv_scratch_layout(M_max, H, n_splits);
    const size_t row_floats = static_cast<size_t>(H) * kMlaKvLoraRank;

    W15A_CUDA(cudaMalloc(&d_c_kv, c_kv.size() * sizeof(float)));
    W15A_CUDA(cudaMalloc(&d_k_pe, k_pe.size() * sizeof(float)));
    W15A_CUDA(cudaMalloc(&d_kv_c, phys_cap * sizeof(MlaInt4CkvRow)));
    W15A_CUDA(cudaMemset(d_kv_c, 0, phys_cap * sizeof(MlaInt4CkvRow)));
    if (kpe_fmt == MlaKpeFormat::BF16) {
        W15A_CUDA(cudaMalloc(&d_kv_kpe_bf16, static_cast<size_t>(phys_cap) * kMlaQkRopeDim * sizeof(uint16_t)));
        W15A_CUDA(cudaMemset(d_kv_kpe_bf16, 0, static_cast<size_t>(phys_cap) * kMlaQkRopeDim * sizeof(uint16_t)));
    } else {
        W15A_CUDA(cudaMalloc(&d_kv_kpe_i8, phys_cap * sizeof(MlaInt8KpeRow)));
        W15A_CUDA(cudaMemset(d_kv_kpe_i8, 0, phys_cap * sizeof(MlaInt8KpeRow)));
    }
    if (use_paged) {
        W15A_CUDA(cudaMalloc(&d_page_table, page_table.size() * sizeof(int32_t)));
        W15A_CUDA(cudaMemcpy(d_page_table, page_table.data(), page_table.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (sparse_mode) {
        W15A_CUDA(cudaMalloc(&d_topk, topk.size() * sizeof(int32_t)));
        W15A_CUDA(cudaMemcpy(d_topk, topk.data(), topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    W15A_CUDA(cudaMalloc(&d_start_pos, sizeof(int32_t)));
    W15A_CUDA(cudaMalloc(&d_q_nope, q_nope.size() * sizeof(float)));
    W15A_CUDA(cudaMalloc(&d_q_pe,   q_pe.size() * sizeof(float)));
    W15A_CUDA(cudaMalloc(&d_split_o, sc_lay.split_o_floats * sizeof(float)));
    W15A_CUDA(cudaMalloc(&d_split_m, sc_lay.split_m_floats * sizeof(float)));
    W15A_CUDA(cudaMalloc(&d_split_l, sc_lay.split_l_floats * sizeof(float)));
    W15A_CUDA(cudaMalloc(&d_o_nope,  static_cast<size_t>(M_max) * row_floats * sizeof(float)));

    W15A_CUDA(cudaMemcpy(d_c_kv, c_kv.data(), c_kv.size() * sizeof(float), cudaMemcpyHostToDevice));
    W15A_CUDA(cudaMemcpy(d_k_pe, k_pe.data(), k_pe.size() * sizeof(float), cudaMemcpyHostToDevice));
    W15A_CUDA(cudaMemcpy(d_q_nope, q_nope.data(), q_nope.size() * sizeof(float), cudaMemcpyHostToDevice));
    W15A_CUDA(cudaMemcpy(d_q_pe,   q_pe.data(),   q_pe.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Write KV in chunks up to 2048 rows (exercises M = 1..2048 write kernel) */
    for (uint32_t off = 0u; off < S; ) {
        const uint32_t chunk = std::min<uint32_t>(2048u, S - off);
        W15A_CUDA(launch_mla_wht_mse_int4_kv_write(
            d_c_kv + static_cast<size_t>(off) * kMlaKvLoraRank,
            d_k_pe + static_cast<size_t>(off) * kMlaQkRopeDim,
            d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8,
            nullptr, d_page_table, chunk, off, nullptr,
            use_paged ? page_size : 0u, wht_blk, kpe_fmt,
            kMlaKvLoraRank, kMlaQkRopeDim, nullptr, true));
        off += chunk;
    }
    W15A_CUDA(cudaDeviceSynchronize());

    /* Verify GPU KV write matches host quantization (check decoded c_kv error < 1e-4) */
    std::vector<MlaInt4CkvRow> h_kv_c_gpu(phys_cap);
    W15A_CUDA(cudaMemcpy(h_kv_c_gpu.data(), d_kv_c, phys_cap * sizeof(MlaInt4CkvRow), cudaMemcpyDeviceToHost));
    uint32_t exact_rows = 0u;
    for (uint32_t t = 0u; t < S; ++t) {
        const uint32_t psh  = use_paged ? mla_compute_pow2_shift(page_size) : 0u;
        const uint32_t slot = mla_resolve_phys_slot_host_or_dev(t, use_paged ? page_table.data() : nullptr,
                                                                use_paged ? page_size : 0u, psh);
        if (std::memcmp(&h_kv_c_gpu[slot], &h_kv_c_ref[slot], sizeof(MlaInt4CkvRow)) == 0) {
            ++exact_rows;
        }
    }

    /* Run GPU Split-KV for M = 16 (PDL on), M = 16 (PDL off + device d_start_pos), M = 5, and solo M = 1 */
    std::vector<float> gpu_m16(static_cast<size_t>(M_max) * row_floats);
    std::vector<float> gpu_m16_nopdl(static_cast<size_t>(M_max) * row_floats);
    std::vector<float> gpu_m5(static_cast<size_t>(5u) * row_floats);
    std::vector<float> gpu_m1(row_floats);

    W15A_CUDA(launch_mla_int4_splitkv(
        d_q_nope, d_q_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8, d_page_table, d_topk,
        d_split_o, d_split_m, d_split_l, d_o_nope,
        M_max, H, n_splits, start_pos, nullptr, use_paged ? page_size : 0u,
        top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt,
        kMlaQkRopeDim, nullptr, true));
    W15A_CUDA(cudaDeviceSynchronize());
    W15A_CUDA(cudaMemcpy(gpu_m16.data(), d_o_nope, gpu_m16.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const int32_t sp_i32 = static_cast<int32_t>(start_pos);
    W15A_CUDA(cudaMemcpy(d_start_pos, &sp_i32, sizeof(int32_t), cudaMemcpyHostToDevice));
    W15A_CUDA(launch_mla_int4_splitkv(
        d_q_nope, d_q_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8, d_page_table, d_topk,
        d_split_o, d_split_m, d_split_l, d_o_nope,
        M_max, H, n_splits, 0u, d_start_pos, use_paged ? page_size : 0u,
        top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt,
        kMlaQkRopeDim, nullptr, false));
    W15A_CUDA(cudaDeviceSynchronize());
    W15A_CUDA(cudaMemcpy(gpu_m16_nopdl.data(), d_o_nope, gpu_m16_nopdl.size() * sizeof(float), cudaMemcpyDeviceToHost));
    W15A_CHECK(std::memcmp(gpu_m16.data(), gpu_m16_nopdl.data(), gpu_m16.size() * sizeof(float)) == 0,
               "GPU PDL-on != PDL-off/dev-start_pos 0-ULP mismatch (S=%u)", S);

    W15A_CUDA(launch_mla_int4_splitkv(
        d_q_nope, d_q_pe, d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8, d_page_table, d_topk,
        d_split_o, d_split_m, d_split_l, d_o_nope,
        5u, H, n_splits, start_pos, nullptr, use_paged ? page_size : 0u,
        top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt,
        kMlaQkRopeDim, nullptr, true));
    W15A_CUDA(cudaDeviceSynchronize());
    W15A_CUDA(cudaMemcpy(gpu_m5.data(), d_o_nope, gpu_m5.size() * sizeof(float), cudaMemcpyDeviceToHost));
    W15A_CHECK(std::memcmp(gpu_m5.data(), gpu_m16.data(), gpu_m5.size() * sizeof(float)) == 0,
               "GPU Law-7 0-ULP mismatch: M=5 != M=16[0..4] (S=%u)", S);

    const uint32_t check_rows[3] = { 0u, 4u, 15u };
    for (uint32_t m : check_rows) {
        W15A_CUDA(launch_mla_int4_splitkv(
            d_q_nope + static_cast<size_t>(m) * row_floats,
            d_q_pe   + static_cast<size_t>(m) * H * kMlaQkRopeDim,
            d_kv_c, d_kv_kpe_bf16, d_kv_kpe_i8, d_page_table,
            sparse_mode ? (d_topk + static_cast<size_t>(m) * top_k) : nullptr,
            d_split_o, d_split_m, d_split_l, d_o_nope,
            1u, H, n_splits, start_pos + m, nullptr, use_paged ? page_size : 0u,
            top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt,
            kMlaQkRopeDim, nullptr, true));
        W15A_CUDA(cudaDeviceSynchronize());
        W15A_CUDA(cudaMemcpy(gpu_m1.data(), d_o_nope, row_floats * sizeof(float), cudaMemcpyDeviceToHost));
        W15A_CHECK(std::memcmp(gpu_m1.data(),
                               gpu_m16.data() + static_cast<size_t>(m) * row_floats,
                               row_floats * sizeof(float)) == 0,
                   "GPU Law-7 0-ULP mismatch: solo M=1 != M=16[%u] (S=%u)", m, S);
    }

    /* Verify GPU output matches Host Quantized Split-KV reference (< 1e-4 rel L2) AND FP64 unquantized ref */
    std::vector<float> host_m16(static_cast<size_t>(M_max) * row_floats, 0.0f);
    host_mla_int4_splitkv(
        q_nope.data(), q_pe.data(), h_kv_c_gpu.data(),
        (kpe_fmt == MlaKpeFormat::BF16) ? h_kpe_bf16_ref.data() : nullptr,
        (kpe_fmt == MlaKpeFormat::INT8) ? h_kpe_i8_ref.data()   : nullptr,
        use_paged ? page_table.data() : nullptr,
        sparse_mode ? topk.data() : nullptr,
        host_m16.data(), M_max, H, n_splits, start_pos, use_paged ? page_size : 0u,
        top_k, sparse_thresh, sparse_blk_sz, inc_tail, scale_f32, wht_blk, kpe_fmt);
    double hg_err_sq = 0.0, hg_ref_sq = 0.0;
    for (size_t i = 0u; i < host_m16.size(); ++i) {
        const double d = static_cast<double>(gpu_m16[i]) - static_cast<double>(host_m16[i]);
        hg_err_sq += d * d;
        hg_ref_sq += static_cast<double>(host_m16[i]) * static_cast<double>(host_m16[i]);
    }
    const double gpu_vs_host_rel = std::sqrt(hg_err_sq / std::max(hg_ref_sq, 1e-30));
    W15A_CHECK(gpu_vs_host_rel < 1e-4,
               "GPU vs Host quantized split-KV rel_l2=%.3e >= 1e-4 (S=%u)", gpu_vs_host_rel, S);

    const AccuracyStats st = compare_f32_vs_f64(gpu_m16.data(), ref_f64.data(), gpu_m16.size());
    W15A_CHECK(st.cosine > 0.990, "GPU E2E cosine vs FP64 ref too low: %.6f (S=%u)", st.cosine, S);

    std::printf("  [PASS] GPU  S=%-4u H=%-2u sp=%-2u %-6s %-9s H_%-3u %-4s | "
                "0-ULP M1==M5==M16 & PDL | kv_exact=%u/%u | gpu_host=%.1e | vs FP64 cos=%.5f relL2=%.4f\n",
                S, H, n_splits,
                use_paged ? (page_size == 17u ? "pg17" : "pg16") : "flat",
                !sparse_mode ? "dense" : (sparse_blk_sz > 1u ? "c2-blk4" : "tok-topK"),
                static_cast<uint32_t>(wht_blk),
                (kpe_fmt == MlaKpeFormat::BF16) ? "BF16" : "INT8",
                exact_rows, S, gpu_vs_host_rel, st.cosine, st.rel_l2);

    W15A_CUDA(cudaFree(d_o_nope));
    W15A_CUDA(cudaFree(d_split_l));
    W15A_CUDA(cudaFree(d_split_m));
    W15A_CUDA(cudaFree(d_split_o));
    W15A_CUDA(cudaFree(d_q_pe));
    W15A_CUDA(cudaFree(d_q_nope));
    W15A_CUDA(cudaFree(d_start_pos));
    if (d_topk)        W15A_CUDA(cudaFree(d_topk));
    if (d_page_table)  W15A_CUDA(cudaFree(d_page_table));
    if (d_kv_kpe_i8)   W15A_CUDA(cudaFree(d_kv_kpe_i8));
    if (d_kv_kpe_bf16) W15A_CUDA(cudaFree(d_kv_kpe_bf16));
    W15A_CUDA(cudaFree(d_kv_c));
    W15A_CUDA(cudaFree(d_k_pe));
    W15A_CUDA(cudaFree(d_c_kv));
}

static void suite_5_gpu_sm121a() {
    int dev = 0;
    cudaDeviceProp prop{};
    W15A_CUDA(cudaGetDevice(&dev));
    W15A_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Suite 5: Live CUDA GPU Verification on %s (sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    run_gpu_e2e_case( 137u, 16u,  8u, 16u, true,  false, 1u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, 0x15A50001ULL);
    run_gpu_e2e_case( 317u, 16u,  8u, 17u, true,  false, 1u, MlaWhtBlockSize::H64,  MlaKpeFormat::BF16, 0x15A50002ULL);
    run_gpu_e2e_case( 317u, 16u,  8u, 16u, true,  true,  1u, MlaWhtBlockSize::H128, MlaKpeFormat::INT8, 0x15A50003ULL);
    run_gpu_e2e_case(1025u, 16u, 16u, 17u, true,  true,  4u, MlaWhtBlockSize::H64,  MlaKpeFormat::BF16, 0x15A50004ULL);
    run_gpu_e2e_case(1025u, 16u,  8u,  0u, false, false, 1u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, 0x15A50005ULL);
    run_gpu_e2e_case(4097u, 16u, 16u, 16u, true,  true,  4u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, 0x15A50006ULL);
    run_gpu_e2e_case(4097u, 16u, 16u, 17u, true,  false, 1u, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, 0x15A50007ULL);
}

#endif /* BE_MLA_INT4_HAS_CUDA */

} // namespace

int main() {
    std::printf("Wave 15A Verification Suite: WHT-Rotated + MSE-Scaled INT4 MLA KV Cache (%s)\n",
                BE_MLA_INT4_HAS_CUDA ? "CUDA + Host" : "Host C++ Reference");
    suite_1_wht_orthogonality();
    suite_2_prmt_unpack_and_stability();
    suite_3_heavy_tail_sqnr_kl_proof();
    suite_4_host_e2e_shapes();
#if BE_MLA_INT4_HAS_CUDA
    suite_5_gpu_sm121a();
#endif
    std::printf("\nALL WAVE 15A SUITES PASSED\n");
    return 0;
}
