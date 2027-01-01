/*
 * test_kimi31_moe_grp4.cu — Dual-Compile Host C++17 & Blackwell sm_121a Verification Suite
 *                           for Kimi-K3.1 Tiled-SMEM Expert-Deduplicated Ragged JANGT MoE (`grp4`).
 *
 * Verifies:
 *   1. 1-CTA Local-Expert Grouper (`k_k31_group_local_slots_m16`) invariants:
 *        - Exact EP filtering (`ep_start <= gid < ep_end`), bijective slot partition, `1 <= cnt <= 4`,
 *          multi-group splitting when an expert is selected > 4 times, empty local rank (`n_groups == 0`).
 *   2. 0-ULP Bit-Exact Equivalence between baseline (`k_k31_ragged_jangt_w13_situ` +
 *      `k_k31_ragged_jangt_w2_slots`) and Tiled-SMEM `grp4` (`k_k31_ragged_jangt_w13_situ_grp4` +
 *      `k_k31_ragged_jangt_w2_grp4`) across:
 *        - M in {1, 5, 16}, E = 896, top_k = 16
 *        - All 6 ragged JANGT bitrates (p0, p1) in {(1,1),(2,1),(2,2),(3,2),(3,3),(4,4)}
 *        - TP=4 EP slicing (all 4 ranks [0,224)..[672,896)) and TP=1 ([0,896))
 *        - Odd/unaligned shapes (N in {137, 317}, K in {128, 384}) + production Kimi-K3.1 dims
 *        - `w2_inv_su != nullptr` and `w2_inv_su == nullptr`, `lin_beta = 25.0f` and `lin_beta = 0.0f`
 *        - NaN-poisoned remote slots proving `w2_grp4` never needs to zero remote rows
 *   3. Law-7 0-ULP Batch Invariance (`M=1 == M=5 == M=16`) + CPU FP64 Exact Reference Check.
 *   4. DRAM / SMEM / Active-CTA savings report for Kimi-K3.1-Pro-CYBER-JANGT (TP=4 EP=4).
 *
 * Build & Run:
 *   Host C++ (macOS/Linux):
 *     clang++ -x c++ -O3 -std=c++17 -Wall -Wextra -Werror test_kimi31_moe_grp4.cu -o /tmp/test_k31_grp4 && /tmp/test_k31_grp4
 *   Blackwell GB10 CUDA:
 *     nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Werror=all-warnings test_kimi31_moe_grp4.cu -o /tmp/test_k31_grp4 && /tmp/test_k31_grp4
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDACC__)
#include "../spark/spark_kimi31.cuh"
using namespace bloodengine::spark::kimi31;
#endif

namespace {

#define K31_CHECK(cond, ...)                                                               \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL at %s:%d: ", __FILE__, __LINE__);                   \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#if defined(__CUDACC__)
#define K31_CUDA(call)                                                                     \
    do {                                                                                   \
        cudaError_t _err = (call);                                                         \
        if (_err != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,          \
                         cudaGetErrorString(_err));                                        \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)
#endif

/* Exact Kimi-K3.1 Ragged JANGT L=12 V=2 constants (mirrored for host-only compilation) */
constexpr uint32_t kTestJangtMult   = 636231159u;
constexpr uint32_t kTestJangtMask   = 0x8FFF8FFFu;
constexpr uint32_t kTestJangtOrb    = 0x30003000u;
constexpr float    kTestJangtMu0    = -0.0020126104354858398f;
constexpr float    kTestJangtMu1    = -0.011469542980194092f;
constexpr float    kTestJangtInvSd0 =  1.136474286851227f;
constexpr float    kTestJangtInvSd1 =  1.1374728929026561f;
#if !defined(__CUDACC__)
constexpr float    kTestInvSqrt128  =  0.08838834764831845f;
#endif
constexpr float    kTestSituBeta    =  4.0f;
constexpr float    kTestSituLinBeta = 25.0f;

struct RateSpec {
    float   kbits;
    int32_t p0;
    int32_t p1;
};

constexpr RateSpec kAllRates[6] = {
    { 0.50f, 1, 1 },
    { 0.75f, 2, 1 },
    { 1.00f, 2, 2 },
    { 1.25f, 3, 2 },
    { 1.50f, 3, 3 },
    { 2.00f, 4, 4 },
};

/* Deterministic SplitMix64 PRNG */
struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed) {}

    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }

    float next_f32(float lo, float hi) {
        const double u = (static_cast<double>(next_u64() >> 11u) + 0.5) * 0x1.0p-53;
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

/* Exact IEEE-754 binary16 <-> binary32 host conversions */
static inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13u);
    } else {
        f = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return u32_to_f32(f);
}

static inline uint16_t f32_to_fp16_bits(float v) {
    const uint32_t x    = f32_bits(v);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        const uint32_t shift = static_cast<uint32_t>(-14 - exp);
        const uint32_t full  = (0x00800000u | mant) >> (13u + shift);
        return static_cast<uint16_t>(sign | full);
    }
    const uint32_t h_exp  = static_cast<uint32_t>(exp + 15) << 10u;
    const uint32_t h_mant = mant >> 13u;
    const uint32_t rem    = mant & 0x1FFFu;
    uint32_t h = sign | h_exp | h_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) {
        ++h;
    }
    return static_cast<uint16_t>(h);
}

static inline std::pair<float, float> host_jangt_decode_norm_f2(uint32_t st12) {
    const uint32_t pk = (((st12 & 0xFFFu) * kTestJangtMult) & kTestJangtMask) | kTestJangtOrb;
    const float r0 = fp16_bits_to_f32(static_cast<uint16_t>(pk & 0xFFFFu));
    const float r1 = fp16_bits_to_f32(static_cast<uint16_t>(pk >> 16u));
    return { (r0 - kTestJangtMu0) * kTestJangtInvSd0,
             (r1 - kTestJangtMu1) * kTestJangtInvSd1 };
}

static inline float host_sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    const float e = std::exp(x);
    return e / (1.0f + e);
}

[[maybe_unused]] static inline float host_situ_f32(
    float g, float u, float beta, float inv_beta, float lin_beta, float inv_lin_beta)
{
    const float sg = beta * std::tanh(g * inv_beta) * host_sigmoid_f32(g);
    const float su = (lin_beta > 0.0f) ? (lin_beta * std::tanh(u * inv_lin_beta)) : u;
    return sg * su;
}

static inline uint32_t ragged_words_per_row(uint32_t K, int32_t p0, int32_t p1, bool padded_sentinel) {
    const uint32_t q = K >> 3u;
    const uint32_t step_bits = 2u * static_cast<uint32_t>(p0 + p1);
    const uint32_t unpadded = (q * step_bits + 12u + 31u) >> 5u;
    return padded_sentinel ? (unpadded + 1u) : unpadded;
}

/* ============================================================================
 * Host Synthetic Ragged JANGT Fixture Builder (covers all 6 bitrates, E <= 896)
 * ============================================================================ */

struct RaggedFixture {
    uint32_t M = 0u, E = 0u, top_k = 0u;
    uint32_t ep_start = 0u, ep_end = 0u, E_loc = 0u;
    uint32_t K_lat = 0u, I_ff = 0u;
    bool     use_w2_inv_su = true;
    float    beta = kTestSituBeta;
    float    lin_beta = kTestSituLinBeta;

    std::vector<float>    x_in;        /* [M, K_lat] */
    std::vector<int32_t>  topk_ids;    /* [M * top_k] */
    std::vector<float>    topk_w;      /* [M * top_k] */

    std::vector<uint32_t> w1_arena;
    std::vector<uint32_t> w3_arena;
    std::vector<uint32_t> w2_arena;
    std::vector<size_t>   w1_off;      /* [E_loc] */
    std::vector<size_t>   w2_off;      /* [E_loc] */
    std::vector<int32_t>  w1_W;        /* [E_loc] */
    std::vector<int32_t>  w2_W;        /* [E_loc] */
    std::vector<int32_t>  p0;          /* [E_loc] */
    std::vector<int32_t>  p1;          /* [E_loc] */

    std::vector<uint16_t> w1_scale;    /* [E_loc, I_ff] F16 */
    std::vector<uint16_t> w3_scale;    /* [E_loc, I_ff] F16 */
    std::vector<uint16_t> w2_scale;    /* [E_loc, K_lat] F16 */
    std::vector<uint16_t> w13_inv_su;  /* [E_loc, K_lat] F16 */
    std::vector<uint16_t> w2_inv_su;   /* [E_loc, I_ff] F16 */
};

static RaggedFixture build_fixture(
    uint32_t M, uint32_t E, uint32_t top_k,
    uint32_t ep_start, uint32_t ep_end,
    uint32_t K_lat, uint32_t I_ff,
    int route_mode, /* 0=correlated verify, 1=all-remote, 2=hot-expert-16x */
    bool use_w2_inv_su, float lin_beta, uint64_t seed)
{
    Rng64 rng(seed);
    RaggedFixture f{};
    f.M = M;
    f.E = E;
    f.top_k = top_k;
    f.ep_start = ep_start;
    f.ep_end = ep_end;
    f.E_loc = (ep_end > ep_start) ? (ep_end - ep_start) : 0u;
    f.K_lat = K_lat;
    f.I_ff = I_ff;
    f.use_w2_inv_su = use_w2_inv_su;
    f.lin_beta = lin_beta;

    /* Inputs */
    f.x_in.resize(static_cast<size_t>(M) * K_lat);
    for (float& v : f.x_in) v = rng.next_f32(-0.5f, 0.5f);

    /* Routing table */
    const uint32_t slots = M * top_k;
    f.topk_ids.resize(slots);
    f.topk_w.resize(slots);

    /* Pick 6 "hot" experts across ranks (including local experts) to guarantee cnt=2,3,4 and >4 splits */
    std::vector<int32_t> hot_local;
    if (f.E_loc > 0u) {
        const uint32_t n_hot = std::min<uint32_t>(f.E_loc, 12u);
        for (uint32_t i = 0u; i < n_hot; ++i) {
            /* Spread across all 6 bitrates (le % 6) */
            const uint32_t le = (i * 7u) % f.E_loc;
            hot_local.push_back(static_cast<int32_t>(ep_start + le));
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        std::vector<uint8_t> used(E, 0u);
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            int32_t gid = 0;
            if (route_mode == 1) {
                /* Force strictly remote experts */
                for (;;) {
                    const uint32_t cand = rng.next_u32() % E;
                    if (!used[cand] && (cand < ep_start || cand >= ep_end)) {
                        gid = static_cast<int32_t>(cand);
                        break;
                    }
                }
            } else if (route_mode == 2 && f.E_loc >= top_k) {
                /* All M tokens hit the exact same top_k local experts (max G=4 + >4 split stress!) */
                gid = static_cast<int32_t>(ep_start + (k * 3u) % f.E_loc);
                while (used[static_cast<size_t>(gid)]) {
                    gid = static_cast<int32_t>(ep_start + ((static_cast<uint32_t>(gid) - ep_start + 1u) % f.E_loc));
                }
            } else {
                /* Realistic correlated verify routing: first few slots often hit hot local experts */
                bool picked = false;
                if (k < 6u && !hot_local.empty() && (rng.next_u32() % 100u) < 65u) {
                    const int32_t cand = hot_local[(k + (rng.next_u32() % 3u)) % hot_local.size()];
                    if (!used[static_cast<size_t>(cand)]) {
                        gid = cand;
                        picked = true;
                    }
                }
                if (!picked) {
                    for (;;) {
                        const uint32_t cand = rng.next_u32() % E;
                        if (!used[cand]) {
                            gid = static_cast<int32_t>(cand);
                            break;
                        }
                    }
                }
            }
            used[static_cast<size_t>(gid)] = 1u;
            f.topk_ids[m * top_k + k] = gid;
            const float w = rng.next_f32(0.05f, 1.0f);
            f.topk_w[m * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            f.topk_w[m * top_k + k] /= wsum;
        }
    }

    /* Only allocate full random weight payloads for local experts actually referenced (or all if small) */
    std::vector<uint8_t> active_le(f.E_loc, 0u);
    for (int32_t gid : f.topk_ids) {
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            active_le[static_cast<uint32_t>(gid) - ep_start] = 1u;
        }
    }

    f.w1_off.resize(f.E_loc, 0u);
    f.w2_off.resize(f.E_loc, 0u);
    f.w1_W.resize(f.E_loc, 0);
    f.w2_W.resize(f.E_loc, 0);
    f.p0.resize(f.E_loc, 0);
    f.p1.resize(f.E_loc, 0);

    size_t tot_w1 = 0u, tot_w2 = 0u;
    auto align16 = [](size_t n) { return (n + 15ULL) & ~15ULL; };
    for (uint32_t le = 0u; le < f.E_loc; ++le) {
        const RateSpec& rs = kAllRates[le % 6u];
        const bool pad = ((le & 1u) != 0u); /* test both unpadded and +1-sentinel padded W! */
        const uint32_t w1w = ragged_words_per_row(K_lat, rs.p0, rs.p1, pad);
        const uint32_t w2w = ragged_words_per_row(I_ff,  rs.p0, rs.p1, pad);
        f.p0[le]   = rs.p0;
        f.p1[le]   = rs.p1;
        f.w1_W[le] = static_cast<int32_t>(w1w);
        f.w2_W[le] = static_cast<int32_t>(w2w);
        if (active_le[le]) {
            f.w1_off[le] = tot_w1;
            f.w2_off[le] = tot_w2;
            tot_w1 += align16(static_cast<size_t>(I_ff)  * w1w);
            tot_w2 += align16(static_cast<size_t>(K_lat) * w2w);
        } else {
            f.w1_off[le] = 0u;
            f.w2_off[le] = 0u;
        }
    }
    if (tot_w1 == 0u) tot_w1 = 16u;
    if (tot_w2 == 0u) tot_w2 = 16u;

    f.w1_arena.resize(tot_w1);
    f.w3_arena.resize(tot_w1);
    f.w2_arena.resize(tot_w2);
    for (uint32_t& w : f.w1_arena) w = rng.next_u32();
    for (uint32_t& w : f.w3_arena) w = rng.next_u32();
    for (uint32_t& w : f.w2_arena) w = rng.next_u32();

    f.w1_scale.resize(static_cast<size_t>(f.E_loc) * I_ff);
    f.w3_scale.resize(static_cast<size_t>(f.E_loc) * I_ff);
    f.w2_scale.resize(static_cast<size_t>(f.E_loc) * K_lat);
    f.w13_inv_su.resize(static_cast<size_t>(f.E_loc) * K_lat);
    f.w2_inv_su.resize(static_cast<size_t>(f.E_loc) * I_ff);

    for (uint32_t le = 0u; le < f.E_loc; ++le) {
        if (!active_le[le]) continue;
        const float sc_in = 1.0f / std::sqrt(static_cast<float>(K_lat));
        const float sc_ff = 1.0f / std::sqrt(static_cast<float>(I_ff));
        for (uint32_t r = 0u; r < I_ff; ++r) {
            f.w1_scale[static_cast<size_t>(le) * I_ff + r]  = f32_to_fp16_bits(rng.next_f32(0.5f, 1.5f) * sc_in);
            f.w3_scale[static_cast<size_t>(le) * I_ff + r]  = f32_to_fp16_bits(rng.next_f32(0.5f, 1.5f) * sc_in);
            const float sign = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
            f.w2_inv_su[static_cast<size_t>(le) * I_ff + r] = f32_to_fp16_bits(sign * rng.next_f32(0.75f, 1.25f));
        }
        for (uint32_t c = 0u; c < K_lat; ++c) {
            f.w2_scale[static_cast<size_t>(le) * K_lat + c]   = f32_to_fp16_bits(rng.next_f32(0.5f, 1.5f) * sc_ff);
            const float sign = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
            f.w13_inv_su[static_cast<size_t>(le) * K_lat + c] = f32_to_fp16_bits(sign * rng.next_f32(0.75f, 1.25f));
        }
    }
    return f;
}

/* ============================================================================
 * Exact CPU FP64 Reference (Independent of Warp/SMEM Layout)
 * ============================================================================ */

static void cpu_fwht128_f64(double* x) {
    for (uint32_t step = 1u; step < 128u; step <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += (step << 1u)) {
            for (uint32_t j = 0u; j < step; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + step];
                x[i + j]        = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (uint32_t i = 0u; i < 128u; ++i) x[i] *= inv;
}

static void run_cpu_fp64_reference(const RaggedFixture& f, std::vector<double>& y_out_f64) {
    y_out_f64.assign(static_cast<size_t>(f.M) * f.K_lat, 0.0);
    const uint32_t Q_in = f.K_lat >> 3u;
    const uint32_t Q_ff = f.I_ff  >> 3u;

    for (uint32_t m = 0u; m < f.M; ++m) {
        for (uint32_t k = 0u; k < f.top_k; ++k) {
            const uint32_t slot = m * f.top_k + k;
            const int32_t gid = f.topk_ids[slot];
            if (gid < static_cast<int32_t>(f.ep_start) || gid >= static_cast<int32_t>(f.ep_end)) {
                continue;
            }
            const uint32_t le = static_cast<uint32_t>(gid) - f.ep_start;
            const uint32_t p0 = static_cast<uint32_t>(f.p0[le]);
            const uint32_t p1 = static_cast<uint32_t>(f.p1[le]);
            const uint32_t step_bits = 2u * (p0 + p1);
            const uint32_t sh1 = p1, sh2 = p0 + p1, sh3 = p0 + 2u * p1;
            const uint32_t w1W = static_cast<uint32_t>(f.w1_W[le]);
            const uint32_t w2W = static_cast<uint32_t>(f.w2_W[le]);

            /* 1. x_rot = FWHT128(x * inv_su) */
            std::vector<double> xrot(f.K_lat, 0.0);
            for (uint32_t c = 0u; c < f.K_lat; ++c) {
                const double xv  = static_cast<double>(f.x_in[static_cast<size_t>(m) * f.K_lat + c]);
                const double isu = static_cast<double>(fp16_bits_to_f32(f.w13_inv_su[static_cast<size_t>(le) * f.K_lat + c]));
                xrot[c] = xv * isu;
            }
            for (uint32_t b = 0u; b < f.K_lat; b += 128u) cpu_fwht128_f64(&xrot[b]);

            /* 2. W1, W3 + SiTU * optional w2_inv_su */
            std::vector<double> mid(f.I_ff, 0.0);
            const uint32_t* w1_e = f.w1_arena.data() + f.w1_off[le];
            const uint32_t* w3_e = f.w3_arena.data() + f.w1_off[le];
            for (uint32_t r = 0u; r < f.I_ff; ++r) {
                const uint32_t* w1r = w1_e + static_cast<size_t>(r) * w1W;
                const uint32_t* w3r = w3_e + static_cast<size_t>(r) * w1W;
                double ag = 0.0, au = 0.0;
                for (uint32_t q = 0u; q < Q_in; ++q) {
                    const uint32_t bit0 = q * step_bits;
                    const uint32_t wi   = bit0 >> 5u;
                    const uint32_t sh   = bit0 & 31u;
                    const uint32_t lo1  = (wi < w1W) ? w1r[wi] : 0u;
                    const uint32_t hi1  = (wi + 1u < w1W) ? w1r[wi + 1u] : 0u;
                    const uint32_t lo3  = (wi < w1W) ? w3r[wi] : 0u;
                    const uint32_t hi3  = (wi + 1u < w1W) ? w3r[wi + 1u] : 0u;
                    const uint32_t k1   = static_cast<uint32_t>(((static_cast<uint64_t>(hi1) << 32) | lo1) >> sh);
                    const uint32_t k3   = static_cast<uint32_t>(((static_cast<uint64_t>(hi3) << 32) | lo3) >> sh);
                    const uint32_t ks[4] = { 0u, sh1, sh2, sh3 };
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const auto g = host_jangt_decode_norm_f2(k1 >> ks[t]);
                        const auto u = host_jangt_decode_norm_f2(k3 >> ks[t]);
                        const double x0 = xrot[(q << 3u) + t * 2u + 0u];
                        const double x1 = xrot[(q << 3u) + t * 2u + 1u];
                        ag += static_cast<double>(g.first) * x0 + static_cast<double>(g.second) * x1;
                        au += static_cast<double>(u.first) * x0 + static_cast<double>(u.second) * x1;
                    }
                }
                const double sc1 = static_cast<double>(fp16_bits_to_f32(f.w1_scale[static_cast<size_t>(le) * f.I_ff + r]));
                const double sc3 = static_cast<double>(fp16_bits_to_f32(f.w3_scale[static_cast<size_t>(le) * f.I_ff + r]));
                const double gv  = ag * sc1;
                const double uv  = au * sc3;
                const double sg  = static_cast<double>(f.beta) * std::tanh(gv / f.beta) * (1.0 / (1.0 + std::exp(-gv)));
                const double su  = (f.lin_beta > 0.0f) ? (static_cast<double>(f.lin_beta) * std::tanh(uv / f.lin_beta)) : uv;
                double act = sg * su;
                if (f.use_w2_inv_su) {
                    act *= static_cast<double>(fp16_bits_to_f32(f.w2_inv_su[static_cast<size_t>(le) * f.I_ff + r]));
                }
                mid[r] = act;
            }

            /* 3. mid_rot = FWHT128(mid) */
            for (uint32_t b = 0u; b < f.I_ff; b += 128u) cpu_fwht128_f64(&mid[b]);

            /* 4. W2 + weighted accumulate */
            const uint32_t* w2_e = f.w2_arena.data() + f.w2_off[le];
            const double rw = static_cast<double>(f.topk_w[slot]);
            for (uint32_t r = 0u; r < f.K_lat; ++r) {
                const uint32_t* w2r = w2_e + static_cast<size_t>(r) * w2W;
                double acc = 0.0;
                for (uint32_t q = 0u; q < Q_ff; ++q) {
                    const uint32_t bit0 = q * step_bits;
                    const uint32_t wi   = bit0 >> 5u;
                    const uint32_t sh   = bit0 & 31u;
                    const uint32_t lo2  = (wi < w2W) ? w2r[wi] : 0u;
                    const uint32_t hi2  = (wi + 1u < w2W) ? w2r[wi + 1u] : 0u;
                    const uint32_t k2   = static_cast<uint32_t>(((static_cast<uint64_t>(hi2) << 32) | lo2) >> sh);
                    const uint32_t ks[4] = { 0u, sh1, sh2, sh3 };
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const auto d = host_jangt_decode_norm_f2(k2 >> ks[t]);
                        const double x0 = mid[(q << 3u) + t * 2u + 0u];
                        const double x1 = mid[(q << 3u) + t * 2u + 1u];
                        acc += static_cast<double>(d.first) * x0 + static_cast<double>(d.second) * x1;
                    }
                }
                const double sc2 = static_cast<double>(fp16_bits_to_f32(f.w2_scale[static_cast<size_t>(le) * f.K_lat + r]));
                y_out_f64[static_cast<size_t>(m) * f.K_lat + r] += (acc * sc2) * rw;
            }
        }
    }
}

/* ============================================================================
 * Execution Outputs Container
 * ============================================================================ */

struct PipelineOutputs {
    std::vector<float>    mid;        /* [M*top_k, I_ff] */
    std::vector<float>    down_slots; /* [M*top_k, K_lat] */
    std::vector<float>    y_out;      /* [M, K_lat] */
    std::vector<int32_t>  grp_le;
    std::vector<uint32_t> grp_cnt;
    std::vector<uint32_t> grp_slots;
    uint32_t              num_groups = 0u;
};

#if defined(__CUDACC__)

/* ============================================================================
 * Native Blackwell CUDA Execution Path (tests actual kernels from spark_kimi31.cuh)
 * ============================================================================ */

static void run_both_pipelines(
    const RaggedFixture& f, PipelineOutputs& base_out, PipelineOutputs& grp4_out)
{
    const uint32_t slots = f.M * f.top_k;
    const uint32_t nan_u = 0x7FC01234u;
    const float    nan_f = u32_to_f32(nan_u);

    float    *d_x_in = nullptr, *d_x_rot = nullptr, *d_mid = nullptr, *d_mid_rot = nullptr;
    float    *d_down = nullptr, *d_y = nullptr, *d_top_w = nullptr;
    int32_t  *d_top_ids = nullptr, *d_w1_W = nullptr, *d_w2_W = nullptr, *d_p0 = nullptr, *d_p1 = nullptr;
    uint32_t *d_w1_ar = nullptr, *d_w3_ar = nullptr, *d_w2_ar = nullptr;
    uint64_t *d_w1_ptrs = nullptr, *d_w3_ptrs = nullptr, *d_w2_ptrs = nullptr;
    __half   *d_w1_sc = nullptr, *d_w3_sc = nullptr, *d_w2_sc = nullptr;
    __half   *d_w13_isu = nullptr, *d_w2_isu = nullptr;
    int32_t  *d_grp_le = nullptr;
    uint32_t *d_grp_cnt = nullptr, *d_grp_slots = nullptr, *d_num_grp = nullptr;

    K31_CUDA(cudaMalloc(&d_x_in,      f.x_in.size() * sizeof(float)));
    K31_CUDA(cudaMalloc(&d_x_rot,     static_cast<size_t>(slots) * f.K_lat * sizeof(float)));
    K31_CUDA(cudaMalloc(&d_mid,       static_cast<size_t>(slots) * f.I_ff  * sizeof(float)));
    K31_CUDA(cudaMalloc(&d_mid_rot,   static_cast<size_t>(slots) * f.I_ff  * sizeof(float)));
    K31_CUDA(cudaMalloc(&d_down,      static_cast<size_t>(slots) * f.K_lat * sizeof(float)));
    K31_CUDA(cudaMalloc(&d_y,         static_cast<size_t>(f.M)   * f.K_lat * sizeof(float)));
    K31_CUDA(cudaMalloc(&d_top_ids,   slots * sizeof(int32_t)));
    K31_CUDA(cudaMalloc(&d_top_w,     slots * sizeof(float)));
    K31_CUDA(cudaMalloc(&d_w1_ar,     f.w1_arena.size() * sizeof(uint32_t)));
    K31_CUDA(cudaMalloc(&d_w3_ar,     f.w3_arena.size() * sizeof(uint32_t)));
    K31_CUDA(cudaMalloc(&d_w2_ar,     f.w2_arena.size() * sizeof(uint32_t)));
    K31_CUDA(cudaMalloc(&d_w1_ptrs,   std::max<size_t>(1u, f.E_loc) * sizeof(uint64_t)));
    K31_CUDA(cudaMalloc(&d_w3_ptrs,   std::max<size_t>(1u, f.E_loc) * sizeof(uint64_t)));
    K31_CUDA(cudaMalloc(&d_w2_ptrs,   std::max<size_t>(1u, f.E_loc) * sizeof(uint64_t)));
    K31_CUDA(cudaMalloc(&d_w1_W,      std::max<size_t>(1u, f.E_loc) * sizeof(int32_t)));
    K31_CUDA(cudaMalloc(&d_w2_W,      std::max<size_t>(1u, f.E_loc) * sizeof(int32_t)));
    K31_CUDA(cudaMalloc(&d_p0,        std::max<size_t>(1u, f.E_loc) * sizeof(int32_t)));
    K31_CUDA(cudaMalloc(&d_p1,        std::max<size_t>(1u, f.E_loc) * sizeof(int32_t)));
    K31_CUDA(cudaMalloc(&d_w1_sc,     std::max<size_t>(1u, f.w1_scale.size())   * sizeof(uint16_t)));
    K31_CUDA(cudaMalloc(&d_w3_sc,     std::max<size_t>(1u, f.w3_scale.size())   * sizeof(uint16_t)));
    K31_CUDA(cudaMalloc(&d_w2_sc,     std::max<size_t>(1u, f.w2_scale.size())   * sizeof(uint16_t)));
    K31_CUDA(cudaMalloc(&d_w13_isu,   std::max<size_t>(1u, f.w13_inv_su.size()) * sizeof(uint16_t)));
    K31_CUDA(cudaMalloc(&d_w2_isu,    std::max<size_t>(1u, f.w2_inv_su.size())  * sizeof(uint16_t)));
    K31_CUDA(cudaMalloc(&d_grp_le,    256u * sizeof(int32_t)));
    K31_CUDA(cudaMalloc(&d_grp_cnt,   256u * sizeof(uint32_t)));
    K31_CUDA(cudaMalloc(&d_grp_slots, 1024u * sizeof(uint32_t)));
    K31_CUDA(cudaMalloc(&d_num_grp,   sizeof(uint32_t)));

    std::vector<uint64_t> h_w1p(f.E_loc), h_w3p(f.E_loc), h_w2p(f.E_loc);
    for (uint32_t le = 0u; le < f.E_loc; ++le) {
        h_w1p[le] = reinterpret_cast<uint64_t>(d_w1_ar + f.w1_off[le]);
        h_w3p[le] = reinterpret_cast<uint64_t>(d_w3_ar + f.w1_off[le]);
        h_w2p[le] = reinterpret_cast<uint64_t>(d_w2_ar + f.w2_off[le]);
    }

    K31_CUDA(cudaMemcpy(d_x_in,    f.x_in.data(),     f.x_in.size() * sizeof(float),        cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_top_ids, f.topk_ids.data(), slots * sizeof(int32_t),              cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_top_w,   f.topk_w.data(),   slots * sizeof(float),                cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w1_ar,   f.w1_arena.data(), f.w1_arena.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w3_ar,   f.w3_arena.data(), f.w3_arena.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w2_ar,   f.w2_arena.data(), f.w2_arena.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (f.E_loc > 0u) {
        K31_CUDA(cudaMemcpy(d_w1_ptrs, h_w1p.data(),       f.E_loc * sizeof(uint64_t),       cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w3_ptrs, h_w3p.data(),       f.E_loc * sizeof(uint64_t),       cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w2_ptrs, h_w2p.data(),       f.E_loc * sizeof(uint64_t),       cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w1_W,    f.w1_W.data(),      f.E_loc * sizeof(int32_t),        cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w2_W,    f.w2_W.data(),      f.E_loc * sizeof(int32_t),        cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_p0,      f.p0.data(),        f.E_loc * sizeof(int32_t),        cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_p1,      f.p1.data(),        f.E_loc * sizeof(int32_t),        cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w1_sc,   f.w1_scale.data(),  f.w1_scale.size() * 2u,           cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w3_sc,   f.w3_scale.data(),  f.w3_scale.size() * 2u,           cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w2_sc,   f.w2_scale.data(),  f.w2_scale.size() * 2u,           cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w13_isu, f.w13_inv_su.data(),f.w13_inv_su.size() * 2u,         cudaMemcpyHostToDevice));
        K31_CUDA(cudaMemcpy(d_w2_isu,  f.w2_inv_su.data(), f.w2_inv_su.size() * 2u,          cudaMemcpyHostToDevice));
    }

    const __half* w2_isu_ptr = f.use_w2_inv_su ? d_w2_isu : nullptr;

    /* ---- Baseline per-slot pipeline ---- */
    k_k31_ragged_jangt_prep_fwht128<<<slots, 256>>>(
        d_x_in, d_top_ids, d_w13_isu, d_x_rot, slots, f.top_k, f.K_lat, f.ep_start, f.ep_end, 0u);
    k_k31_ragged_jangt_w13_situ<<<dim3((f.I_ff + 7u) / 8u, slots), 256>>>(
        d_x_rot, d_top_ids, d_w1_ptrs, d_w3_ptrs, d_w1_W, d_p0, d_p1,
        d_w1_sc, d_w3_sc, w2_isu_ptr, d_mid, slots, f.I_ff, f.K_lat, f.ep_start, f.ep_end, f.beta, f.lin_beta);
    k_k31_ragged_jangt_prep_fwht128<<<slots, 256>>>(
        d_mid, d_top_ids, nullptr, d_mid_rot, slots, f.top_k, f.I_ff, f.ep_start, f.ep_end, 1u);
    k_k31_ragged_jangt_w2_slots<<<dim3((f.K_lat + 7u) / 8u, slots), 256>>>(
        d_mid_rot, d_top_ids, d_w2_ptrs, d_w2_W, d_p0, d_p1, d_w2_sc, d_down,
        slots, f.K_lat, f.I_ff, f.ep_start, f.ep_end);
    k_k31_moe_weighted_reduce<<<dim3((f.K_lat + 255u) / 256u, f.M), 256>>>(
        d_down, d_top_ids, d_top_w, d_y, f.M, f.top_k, f.K_lat, f.ep_start, f.ep_end);
    K31_CUDA(cudaDeviceSynchronize());

    base_out.mid.resize(static_cast<size_t>(slots) * f.I_ff);
    base_out.down_slots.resize(static_cast<size_t>(slots) * f.K_lat);
    base_out.y_out.resize(static_cast<size_t>(f.M) * f.K_lat);
    K31_CUDA(cudaMemcpy(base_out.mid.data(),        d_mid,  base_out.mid.size() * sizeof(float),        cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(base_out.down_slots.data(), d_down, base_out.down_slots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(base_out.y_out.data(),      d_y,    base_out.y_out.size() * sizeof(float),      cudaMemcpyDeviceToHost));

    /* ---- Poison mid & down_slots with NaN before grp4 to verify remote slots are never read ---- */
    std::vector<float> nan_mid(static_cast<size_t>(slots) * f.I_ff, nan_f);
    std::vector<float> nan_dn (static_cast<size_t>(slots) * f.K_lat, nan_f);
    K31_CUDA(cudaMemcpy(d_mid,  nan_mid.data(), nan_mid.size() * sizeof(float), cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_down, nan_dn.data(),  nan_dn.size()  * sizeof(float), cudaMemcpyHostToDevice));

    /* ---- Tiled-SMEM G<=4 grp4 pipeline ---- */
    k_k31_group_local_slots_m16<<<1, 256>>>(
        d_top_ids, d_grp_le, d_grp_cnt, d_grp_slots, d_num_grp, slots, f.ep_start, f.ep_end);
    k_k31_ragged_jangt_prep_fwht128<<<slots, 256>>>(
        d_x_in, d_top_ids, d_w13_isu, d_x_rot, slots, f.top_k, f.K_lat, f.ep_start, f.ep_end, 0u);
    k_k31_ragged_jangt_w13_situ_grp4<<<dim3((f.I_ff + 7u) / 8u, slots), 256>>>(
        d_x_rot, d_grp_le, d_grp_cnt, d_grp_slots, d_num_grp,
        d_w1_ptrs, d_w3_ptrs, d_w1_W, d_p0, d_p1, d_w1_sc, d_w3_sc, w2_isu_ptr,
        d_mid, f.I_ff, f.K_lat, f.beta, f.lin_beta);
    k_k31_ragged_jangt_prep_fwht128<<<slots, 256>>>(
        d_mid, d_top_ids, nullptr, d_mid_rot, slots, f.top_k, f.I_ff, f.ep_start, f.ep_end, 1u);
    k_k31_ragged_jangt_w2_grp4<<<dim3((f.K_lat + 7u) / 8u, slots), 256>>>(
        d_mid_rot, d_grp_le, d_grp_cnt, d_grp_slots, d_num_grp,
        d_w2_ptrs, d_w2_W, d_p0, d_p1, d_w2_sc, d_down, f.K_lat, f.I_ff);
    k_k31_moe_weighted_reduce<<<dim3((f.K_lat + 255u) / 256u, f.M), 256>>>(
        d_down, d_top_ids, d_top_w, d_y, f.M, f.top_k, f.K_lat, f.ep_start, f.ep_end);
    K31_CUDA(cudaDeviceSynchronize());

    grp4_out.mid.resize(static_cast<size_t>(slots) * f.I_ff);
    grp4_out.down_slots.resize(static_cast<size_t>(slots) * f.K_lat);
    grp4_out.y_out.resize(static_cast<size_t>(f.M) * f.K_lat);
    grp4_out.grp_le.resize(256u);
    grp4_out.grp_cnt.resize(256u);
    grp4_out.grp_slots.resize(1024u);
    K31_CUDA(cudaMemcpy(grp4_out.mid.data(),        d_mid,       grp4_out.mid.size() * sizeof(float),        cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(grp4_out.down_slots.data(), d_down,      grp4_out.down_slots.size() * sizeof(float), cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(grp4_out.y_out.data(),      d_y,         grp4_out.y_out.size() * sizeof(float),      cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(&grp4_out.num_groups,       d_num_grp,   sizeof(uint32_t),                           cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(grp4_out.grp_le.data(),     d_grp_le,    256u * sizeof(int32_t),                     cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(grp4_out.grp_cnt.data(),    d_grp_cnt,   256u * sizeof(uint32_t),                    cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(grp4_out.grp_slots.data(),  d_grp_slots, 1024u * sizeof(uint32_t),                   cudaMemcpyDeviceToHost));

    cudaFree(d_x_in); cudaFree(d_x_rot); cudaFree(d_mid); cudaFree(d_mid_rot);
    cudaFree(d_down); cudaFree(d_y); cudaFree(d_top_ids); cudaFree(d_top_w);
    cudaFree(d_w1_ar); cudaFree(d_w3_ar); cudaFree(d_w2_ar);
    cudaFree(d_w1_ptrs); cudaFree(d_w3_ptrs); cudaFree(d_w2_ptrs);
    cudaFree(d_w1_W); cudaFree(d_w2_W); cudaFree(d_p0); cudaFree(d_p1);
    cudaFree(d_w1_sc); cudaFree(d_w3_sc); cudaFree(d_w2_sc);
    cudaFree(d_w13_isu); cudaFree(d_w2_isu);
    cudaFree(d_grp_le); cudaFree(d_grp_cnt); cudaFree(d_grp_slots); cudaFree(d_num_grp);
}

#else

/* ============================================================================
 * Host C++17 Bit-Exact Warp/CTA Simulator (mirrors exact CUDA kernel logic!)
 * ============================================================================ */

struct SimFloat4 {
    float x, y, z, w;
};

static inline float sim_warp_sum(std::array<float, 32> v) {
    for (int m = 16; m > 0; m >>= 1) {
        std::array<float, 32> next{};
        for (int l = 0; l < 32; ++l) {
            next[static_cast<size_t>(l)] = v[static_cast<size_t>(l)] + v[static_cast<size_t>(l ^ m)];
        }
        v = next;
    }
    return v[0];
}

static void sim_prep_fwht128(
    const float* x_in, const int32_t* topk_ids, const uint16_t* inv_su,
    float* x_rot_out, uint32_t M_slots, uint32_t top_k, uint32_t K,
    uint32_t ep_start, uint32_t ep_end, uint32_t per_slot_in)
{
    const uint32_t n_b128 = K >> 7u;
    for (uint32_t slot = 0u; slot < M_slots; ++slot) {
        const int32_t gid = topk_ids[slot];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
        const uint32_t le    = static_cast<uint32_t>(gid) - ep_start;
        const uint32_t src_r = per_slot_in ? slot : (slot / top_k);
        const float* xr      = x_in + static_cast<size_t>(src_r) * K;
        const uint16_t* isr  = inv_su ? (inv_su + static_cast<size_t>(le) * K) : nullptr;
        float* dst           = x_rot_out + static_cast<size_t>(slot) * K;

        for (uint32_t b = 0u; b < n_b128; ++b) {
            std::array<float, 32> a0{}, a1{}, a2{}, a3{};
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t base = (b << 7u) + (lane << 2u);
                float v0 = xr[base + 0u], v1 = xr[base + 1u], v2 = xr[base + 2u], v3 = xr[base + 3u];
                if (isr != nullptr) {
                    v0 *= fp16_bits_to_f32(isr[base + 0u]);
                    v1 *= fp16_bits_to_f32(isr[base + 1u]);
                    v2 *= fp16_bits_to_f32(isr[base + 2u]);
                    v3 *= fp16_bits_to_f32(isr[base + 3u]);
                }
                const float t0 = v0 + v1, t1 = v0 - v1;
                const float t2 = v2 + v3, t3 = v2 - v3;
                a0[lane] = t0 + t2; a2[lane] = t0 - t2;
                a1[lane] = t1 + t3; a3[lane] = t1 - t3;
            }
            for (uint32_t mask = 1u; mask < 32u; mask <<= 1u) {
                std::array<float, 32> n0{}, n1{}, n2{}, n3{};
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t peer = lane ^ mask;
                    const bool hi = (lane & mask) != 0u;
                    n0[lane] = hi ? (a0[peer] - a0[lane]) : (a0[lane] + a0[peer]);
                    n1[lane] = hi ? (a1[peer] - a1[lane]) : (a1[lane] + a1[peer]);
                    n2[lane] = hi ? (a2[peer] - a2[lane]) : (a2[lane] + a2[peer]);
                    n3[lane] = hi ? (a3[peer] - a3[lane]) : (a3[lane] + a3[peer]);
                }
                a0 = n0; a1 = n1; a2 = n2; a3 = n3;
            }
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t base = (b << 7u) + (lane << 2u);
                dst[base + 0u] = a0[lane] * kTestInvSqrt128;
                dst[base + 1u] = a1[lane] * kTestInvSqrt128;
                dst[base + 2u] = a2[lane] * kTestInvSqrt128;
                dst[base + 3u] = a3[lane] * kTestInvSqrt128;
            }
        }
    }
}

static void sim_group_local_slots_m16(
    const int32_t* topk_ids, int32_t* grp_le, uint32_t* grp_cnt, uint32_t* grp_slots,
    uint32_t* d_num_groups, uint32_t M_slots, uint32_t ep_start, uint32_t ep_end)
{
    std::array<uint16_t, 1024> s_map{};
    s_map.fill(0xFFFFu);
    std::array<int32_t, 256> s_le{};
    std::array<uint32_t, 256> s_cnt{};
    std::array<std::array<uint32_t, 4>, 256> s_slots{};

    const uint32_t p_lim = (M_slots <= 256u) ? M_slots : 256u;
    uint32_t n_g = 0u;
    for (uint32_t p = 0u; p < p_lim; ++p) {
        const int32_t gid = topk_ids[p];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
        const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
        uint32_t g = 0xFFFFu;
        if (le < 1024u) {
            const uint16_t cur = s_map[le];
            if (cur != 0xFFFFu && s_cnt[cur] < 4u) g = cur;
        } else {
            for (uint32_t q = 0u; q < n_g; ++q) {
                if (static_cast<uint32_t>(s_le[q]) == le && s_cnt[q] < 4u) { g = q; break; }
            }
        }
        if (g == 0xFFFFu) {
            g = n_g++;
            if (le < 1024u) s_map[le] = static_cast<uint16_t>(g);
            s_le[g]  = static_cast<int32_t>(le);
            s_cnt[g] = 0u;
        }
        const uint32_t idx = s_cnt[g]++;
        s_slots[g][idx] = p;
    }
    d_num_groups[0] = n_g;
    for (uint32_t g = 0u; g < n_g; ++g) {
        const uint32_t c  = s_cnt[g];
        const uint32_t s0 = s_slots[g][0];
        grp_le[g]  = s_le[g];
        grp_cnt[g] = c;
        grp_slots[g * 4u + 0u] = s0;
        grp_slots[g * 4u + 1u] = (c > 1u) ? s_slots[g][1] : s0;
        grp_slots[g * 4u + 2u] = (c > 2u) ? s_slots[g][2] : s0;
        grp_slots[g * 4u + 3u] = (c > 3u) ? s_slots[g][3] : s0;
    }
}

static void sim_w13_situ_baseline(
    const RaggedFixture& f, const float* x_rot, float* mid_out)
{
    const uint32_t slots = f.M * f.top_k;
    const uint32_t Q_in  = f.K_lat >> 3u;
    const float inv_b    = 1.0f / f.beta;
    const float inv_lb   = (f.lin_beta > 0.0f) ? (1.0f / f.lin_beta) : 0.0f;

    for (uint32_t slot = 0u; slot < slots; ++slot) {
        const int32_t gid = f.topk_ids[slot];
        if (gid < static_cast<int32_t>(f.ep_start) || gid >= static_cast<int32_t>(f.ep_end)) continue;
        const uint32_t le = static_cast<uint32_t>(gid) - f.ep_start;
        const uint32_t W  = static_cast<uint32_t>(f.w1_W[le]);
        const uint32_t p0 = static_cast<uint32_t>(f.p0[le]);
        const uint32_t p1 = static_cast<uint32_t>(f.p1[le]);
        const uint32_t step_bits = 2u * (p0 + p1);
        const uint32_t sh1 = p1, sh2 = p0 + p1, sh3 = p0 + 2u * p1;
        const uint32_t max_span = ((31u * step_bits + 43u) >> 5u) + 1u;

        const float* s_x = x_rot + static_cast<size_t>(slot) * f.K_lat;
        const uint32_t* w1_e = f.w1_arena.data() + f.w1_off[le];
        const uint32_t* w3_e = f.w3_arena.data() + f.w1_off[le];

        for (uint32_t row = 0u; row < f.I_ff; ++row) {
            const uint32_t* w1r = w1_e + static_cast<size_t>(row) * W;
            const uint32_t* w3r = w3_e + static_cast<size_t>(row) * W;
            std::array<float, 32> ag{}, au{};
            for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                const uint32_t w_base = (q0 * step_bits) >> 5u;
                std::array<uint32_t, 32> rw1{}, rw3{};
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t wi = w_base + lane;
                    if (lane <= max_span && wi < W) {
                        rw1[lane] = w1r[wi];
                        rw3[lane] = w3r[wi];
                    }
                }
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t q = q0 + lane;
                    if (q >= Q_in) continue;
                    const uint32_t bit0  = q * step_bits;
                    const uint32_t w_rel = (bit0 >> 5u) - w_base;
                    const uint32_t sh    = bit0 & 31u;
                    K31_CHECK(w_rel + 1u < 32u, "baseline w_rel out of warp bounds");
                    const uint32_t k1 = static_cast<uint32_t>(((static_cast<uint64_t>(rw1[w_rel + 1u]) << 32) | rw1[w_rel]) >> sh);
                    const uint32_t k3 = static_cast<uint32_t>(((static_cast<uint64_t>(rw3[w_rel + 1u]) << 32) | rw3[w_rel]) >> sh);
                    const float* xq = s_x + (q << 3u);
                    const auto g0 = host_jangt_decode_norm_f2(k1);
                    const auto g1 = host_jangt_decode_norm_f2(k1 >> sh1);
                    const auto g2 = host_jangt_decode_norm_f2(k1 >> sh2);
                    const auto g3 = host_jangt_decode_norm_f2(k1 >> sh3);
                    ag[lane] = std::fma(g0.first, xq[0], std::fma(g0.second, xq[1], std::fma(g1.first, xq[2], std::fma(g1.second, xq[3], ag[lane]))));
                    ag[lane] = std::fma(g2.first, xq[4], std::fma(g2.second, xq[5], std::fma(g3.first, xq[6], std::fma(g3.second, xq[7], ag[lane]))));

                    const auto u0 = host_jangt_decode_norm_f2(k3);
                    const auto u1 = host_jangt_decode_norm_f2(k3 >> sh1);
                    const auto u2 = host_jangt_decode_norm_f2(k3 >> sh2);
                    const auto u3 = host_jangt_decode_norm_f2(k3 >> sh3);
                    au[lane] = std::fma(u0.first, xq[0], std::fma(u0.second, xq[1], std::fma(u1.first, xq[2], std::fma(u1.second, xq[3], au[lane]))));
                    au[lane] = std::fma(u2.first, xq[4], std::fma(u2.second, xq[5], std::fma(u3.first, xq[6], std::fma(u3.second, xq[7], au[lane]))));
                }
            }
            const float gs = sim_warp_sum(ag);
            const float us = sim_warp_sum(au);
            const size_t si = static_cast<size_t>(le) * f.I_ff + row;
            const float gv = gs * fp16_bits_to_f32(f.w1_scale[si]);
            const float uv = us * fp16_bits_to_f32(f.w3_scale[si]);
            float act = host_situ_f32(gv, uv, f.beta, inv_b, f.lin_beta, inv_lb);
            if (f.use_w2_inv_su) act *= fp16_bits_to_f32(f.w2_inv_su[si]);
            mid_out[static_cast<size_t>(slot) * f.I_ff + row] = act;
        }
    }
}

static void sim_w13_situ_grp4(
    const RaggedFixture& f, const float* x_rot,
    const int32_t* grp_le, const uint32_t* grp_cnt, const uint32_t* grp_slots, uint32_t num_groups,
    float* mid_out)
{
    const uint32_t Q_in   = f.K_lat >> 3u;
    const float inv_b     = 1.0f / f.beta;
    const float inv_lb    = (f.lin_beta > 0.0f) ? (1.0f / f.lin_beta) : 0.0f;
    const uint32_t grid_x = (f.I_ff + 7u) / 8u;

    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t le  = static_cast<uint32_t>(grp_le[g]);
        const uint32_t cnt = grp_cnt[g];
        K31_CHECK(cnt >= 1u && cnt <= 4u, "invalid grp_cnt %u", cnt);
        const uint32_t W  = static_cast<uint32_t>(f.w1_W[le]);
        const uint32_t p0 = static_cast<uint32_t>(f.p0[le]);
        const uint32_t p1 = static_cast<uint32_t>(f.p1[le]);
        const uint32_t step_bits = 2u * (p0 + p1);
        const uint32_t sh1 = p1, sh2 = p0 + p1, sh3 = p0 + 2u * p1;
        const uint32_t max_span = ((31u * step_bits + 43u) >> 5u) + 1u;
        const uint32_t* w1_e = f.w1_arena.data() + f.w1_off[le];
        const uint32_t* w3_e = f.w3_arena.data() + f.w1_off[le];

        for (uint32_t bx = 0u; bx < grid_x; ++bx) {
            std::array<std::array<SimFloat4, 64>, 4> s_xt{};
            std::array<std::array<std::array<float, 32>, 4>, 8> ag{}, au{};

            for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                /* Exact 256-thread cooperative swizzled load into 4 KiB s_xt[4][64] */
                for (uint32_t tid = 0u; tid < 256u; ++tid) {
                    const uint32_t load_s   = tid >> 6u;
                    const uint32_t load_f4  = tid & 63u;
                    const uint32_t load_swz = load_f4 ^ ((load_f4 >> 3u) & 1u);
                    if (load_s < cnt) {
                        const uint32_t col = (q0 << 3u) + (load_f4 << 2u);
                        if (col < f.K_lat) {
                            const float* my_x = x_rot + static_cast<size_t>(grp_slots[g * 4u + load_s]) * f.K_lat;
                            s_xt[load_s][load_swz] = { my_x[col], my_x[col + 1u], my_x[col + 2u], my_x[col + 3u] };
                        }
                    }
                }
                const uint32_t w_base = (q0 * step_bits) >> 5u;

                for (uint32_t warp = 0u; warp < 8u; ++warp) {
                    const uint32_t row = bx * 8u + warp;
                    if (row >= f.I_ff) continue;
                    const uint32_t* w1r = w1_e + static_cast<size_t>(row) * W;
                    const uint32_t* w3r = w3_e + static_cast<size_t>(row) * W;
                    std::array<uint32_t, 32> rw1{}, rw3{};
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t wi = w_base + lane;
                        if (lane <= max_span && wi < W) {
                            rw1[lane] = w1r[wi];
                            rw3[lane] = w3r[wi];
                        }
                    }
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t q = q0 + lane;
                        if (q >= Q_in) continue;
                        const uint32_t bit0  = q * step_bits;
                        const uint32_t w_rel = (bit0 >> 5u) - w_base;
                        const uint32_t sh    = bit0 & 31u;
                        const uint32_t f4_a  = (lane << 1u) ^ ((lane >> 2u) & 1u);
                        const uint32_t f4_b  = f4_a ^ 1u;
                        const uint32_t k1 = static_cast<uint32_t>(((static_cast<uint64_t>(rw1[w_rel + 1u]) << 32) | rw1[w_rel]) >> sh);
                        const uint32_t k3 = static_cast<uint32_t>(((static_cast<uint64_t>(rw3[w_rel + 1u]) << 32) | rw3[w_rel]) >> sh);

                        const auto g0 = host_jangt_decode_norm_f2(k1);
                        const auto g1 = host_jangt_decode_norm_f2(k1 >> sh1);
                        for (uint32_t s = 0u; s < cnt; ++s) {
                            const SimFloat4 xa = s_xt[s][f4_a];
                            ag[warp][s][lane] = std::fma(g0.first, xa.x, std::fma(g0.second, xa.y, std::fma(g1.first, xa.z, std::fma(g1.second, xa.w, ag[warp][s][lane]))));
                        }
                        const auto g2 = host_jangt_decode_norm_f2(k1 >> sh2);
                        const auto g3 = host_jangt_decode_norm_f2(k1 >> sh3);
                        for (uint32_t s = 0u; s < cnt; ++s) {
                            const SimFloat4 xb = s_xt[s][f4_b];
                            ag[warp][s][lane] = std::fma(g2.first, xb.x, std::fma(g2.second, xb.y, std::fma(g3.first, xb.z, std::fma(g3.second, xb.w, ag[warp][s][lane]))));
                        }

                        const auto u0 = host_jangt_decode_norm_f2(k3);
                        const auto u1 = host_jangt_decode_norm_f2(k3 >> sh1);
                        for (uint32_t s = 0u; s < cnt; ++s) {
                            const SimFloat4 xa = s_xt[s][f4_a];
                            au[warp][s][lane] = std::fma(u0.first, xa.x, std::fma(u0.second, xa.y, std::fma(u1.first, xa.z, std::fma(u1.second, xa.w, au[warp][s][lane]))));
                        }
                        const auto u2 = host_jangt_decode_norm_f2(k3 >> sh2);
                        const auto u3 = host_jangt_decode_norm_f2(k3 >> sh3);
                        for (uint32_t s = 0u; s < cnt; ++s) {
                            const SimFloat4 xb = s_xt[s][f4_b];
                            au[warp][s][lane] = std::fma(u2.first, xb.x, std::fma(u2.second, xb.y, std::fma(u3.first, xb.z, std::fma(u3.second, xb.w, au[warp][s][lane]))));
                        }
                    }
                }
            }

            for (uint32_t warp = 0u; warp < 8u; ++warp) {
                const uint32_t row = bx * 8u + warp;
                if (row >= f.I_ff) continue;
                const size_t si = static_cast<size_t>(le) * f.I_ff + row;
                const float sc1 = fp16_bits_to_f32(f.w1_scale[si]);
                const float sc3 = fp16_bits_to_f32(f.w3_scale[si]);
                const float isu = f.use_w2_inv_su ? fp16_bits_to_f32(f.w2_inv_su[si]) : 1.0f;
                for (uint32_t s = 0u; s < cnt; ++s) {
                    const float gs = sim_warp_sum(ag[warp][s]);
                    const float us = sim_warp_sum(au[warp][s]);
                    const uint32_t slot = grp_slots[g * 4u + s];
                    float act = host_situ_f32(gs * sc1, us * sc3, f.beta, inv_b, f.lin_beta, inv_lb);
                    if (f.use_w2_inv_su) act *= isu;
                    mid_out[static_cast<size_t>(slot) * f.I_ff + row] = act;
                }
            }
        }
    }
}

static void sim_w2_slots_baseline(
    const RaggedFixture& f, const float* mid_rot, float* down_slots)
{
    const uint32_t slots = f.M * f.top_k;
    const uint32_t Q_ff  = f.I_ff >> 3u;
    for (uint32_t slot = 0u; slot < slots; ++slot) {
        const int32_t gid = f.topk_ids[slot];
        if (gid < static_cast<int32_t>(f.ep_start) || gid >= static_cast<int32_t>(f.ep_end)) {
            for (uint32_t r = 0u; r < f.K_lat; ++r) down_slots[static_cast<size_t>(slot) * f.K_lat + r] = 0.0f;
            continue;
        }
        const uint32_t le = static_cast<uint32_t>(gid) - f.ep_start;
        const uint32_t W  = static_cast<uint32_t>(f.w2_W[le]);
        const uint32_t p0 = static_cast<uint32_t>(f.p0[le]);
        const uint32_t p1 = static_cast<uint32_t>(f.p1[le]);
        const uint32_t step_bits = 2u * (p0 + p1);
        const uint32_t sh1 = p1, sh2 = p0 + p1, sh3 = p0 + 2u * p1;
        const uint32_t max_span = ((31u * step_bits + 43u) >> 5u) + 1u;

        const float* s_m = mid_rot + static_cast<size_t>(slot) * f.I_ff;
        const uint32_t* w2_e = f.w2_arena.data() + f.w2_off[le];
        for (uint32_t row = 0u; row < f.K_lat; ++row) {
            const uint32_t* w2r = w2_e + static_cast<size_t>(row) * W;
            std::array<float, 32> acc{};
            for (uint32_t q0 = 0u; q0 < Q_ff; q0 += 32u) {
                const uint32_t w_base = (q0 * step_bits) >> 5u;
                std::array<uint32_t, 32> rw2{};
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t wi = w_base + lane;
                    if (lane <= max_span && wi < W) rw2[lane] = w2r[wi];
                }
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t q = q0 + lane;
                    if (q >= Q_ff) continue;
                    const uint32_t bit0  = q * step_bits;
                    const uint32_t w_rel = (bit0 >> 5u) - w_base;
                    const uint32_t sh    = bit0 & 31u;
                    const uint32_t k2 = static_cast<uint32_t>(((static_cast<uint64_t>(rw2[w_rel + 1u]) << 32) | rw2[w_rel]) >> sh);
                    const float* xq = s_m + (q << 3u);
                    const auto d0 = host_jangt_decode_norm_f2(k2);
                    const auto d1 = host_jangt_decode_norm_f2(k2 >> sh1);
                    const auto d2 = host_jangt_decode_norm_f2(k2 >> sh2);
                    const auto d3 = host_jangt_decode_norm_f2(k2 >> sh3);
                    acc[lane] = std::fma(d0.first, xq[0], std::fma(d0.second, xq[1], std::fma(d1.first, xq[2], std::fma(d1.second, xq[3], acc[lane]))));
                    acc[lane] = std::fma(d2.first, xq[4], std::fma(d2.second, xq[5], std::fma(d3.first, xq[6], std::fma(d3.second, xq[7], acc[lane]))));
                }
            }
            const float dot = sim_warp_sum(acc);
            const float sc  = fp16_bits_to_f32(f.w2_scale[static_cast<size_t>(le) * f.K_lat + row]);
            down_slots[static_cast<size_t>(slot) * f.K_lat + row] = dot * sc;
        }
    }
}

static void sim_w2_grp4(
    const RaggedFixture& f, const float* mid_rot,
    const int32_t* grp_le, const uint32_t* grp_cnt, const uint32_t* grp_slots, uint32_t num_groups,
    float* down_slots)
{
    const uint32_t Q_ff   = f.I_ff >> 3u;
    const uint32_t grid_x = (f.K_lat + 7u) / 8u;

    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t le  = static_cast<uint32_t>(grp_le[g]);
        const uint32_t cnt = grp_cnt[g];
        const uint32_t W   = static_cast<uint32_t>(f.w2_W[le]);
        const uint32_t p0  = static_cast<uint32_t>(f.p0[le]);
        const uint32_t p1  = static_cast<uint32_t>(f.p1[le]);
        const uint32_t step_bits = 2u * (p0 + p1);
        const uint32_t sh1 = p1, sh2 = p0 + p1, sh3 = p0 + 2u * p1;
        const uint32_t max_span = ((31u * step_bits + 43u) >> 5u) + 1u;
        const uint32_t* w2_e = f.w2_arena.data() + f.w2_off[le];

        for (uint32_t bx = 0u; bx < grid_x; ++bx) {
            std::array<std::array<SimFloat4, 64>, 4> s_mt{};
            std::array<std::array<std::array<float, 32>, 4>, 8> acc{};

            for (uint32_t q0 = 0u; q0 < Q_ff; q0 += 32u) {
                for (uint32_t tid = 0u; tid < 256u; ++tid) {
                    const uint32_t load_s   = tid >> 6u;
                    const uint32_t load_f4  = tid & 63u;
                    const uint32_t load_swz = load_f4 ^ ((load_f4 >> 3u) & 1u);
                    if (load_s < cnt) {
                        const uint32_t col = (q0 << 3u) + (load_f4 << 2u);
                        if (col < f.I_ff) {
                            const float* my_m = mid_rot + static_cast<size_t>(grp_slots[g * 4u + load_s]) * f.I_ff;
                            s_mt[load_s][load_swz] = { my_m[col], my_m[col + 1u], my_m[col + 2u], my_m[col + 3u] };
                        }
                    }
                }
                const uint32_t w_base = (q0 * step_bits) >> 5u;

                for (uint32_t warp = 0u; warp < 8u; ++warp) {
                    const uint32_t row = bx * 8u + warp;
                    if (row >= f.K_lat) continue;
                    const uint32_t* w2r = w2_e + static_cast<size_t>(row) * W;
                    std::array<uint32_t, 32> rw2{};
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t wi = w_base + lane;
                        if (lane <= max_span && wi < W) rw2[lane] = w2r[wi];
                    }
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t q = q0 + lane;
                        if (q >= Q_ff) continue;
                        const uint32_t bit0  = q * step_bits;
                        const uint32_t w_rel = (bit0 >> 5u) - w_base;
                        const uint32_t sh    = bit0 & 31u;
                        const uint32_t f4_a  = (lane << 1u) ^ ((lane >> 2u) & 1u);
                        const uint32_t f4_b  = f4_a ^ 1u;
                        const uint32_t k2 = static_cast<uint32_t>(((static_cast<uint64_t>(rw2[w_rel + 1u]) << 32) | rw2[w_rel]) >> sh);

                        const auto d0 = host_jangt_decode_norm_f2(k2);
                        const auto d1 = host_jangt_decode_norm_f2(k2 >> sh1);
                        for (uint32_t s = 0u; s < cnt; ++s) {
                            const SimFloat4 xa = s_mt[s][f4_a];
                            acc[warp][s][lane] = std::fma(d0.first, xa.x, std::fma(d0.second, xa.y, std::fma(d1.first, xa.z, std::fma(d1.second, xa.w, acc[warp][s][lane]))));
                        }
                        const auto d2 = host_jangt_decode_norm_f2(k2 >> sh2);
                        const auto d3 = host_jangt_decode_norm_f2(k2 >> sh3);
                        for (uint32_t s = 0u; s < cnt; ++s) {
                            const SimFloat4 xb = s_mt[s][f4_b];
                            acc[warp][s][lane] = std::fma(d2.first, xb.x, std::fma(d2.second, xb.y, std::fma(d3.first, xb.z, std::fma(d3.second, xb.w, acc[warp][s][lane]))));
                        }
                    }
                }
            }

            for (uint32_t warp = 0u; warp < 8u; ++warp) {
                const uint32_t row = bx * 8u + warp;
                if (row >= f.K_lat) continue;
                const float sc = fp16_bits_to_f32(f.w2_scale[static_cast<size_t>(le) * f.K_lat + row]);
                for (uint32_t s = 0u; s < cnt; ++s) {
                    const float dot = sim_warp_sum(acc[warp][s]);
                    const uint32_t slot = grp_slots[g * 4u + s];
                    down_slots[static_cast<size_t>(slot) * f.K_lat + row] = dot * sc;
                }
            }
        }
    }
}

static void sim_moe_weighted_reduce(
    const RaggedFixture& f, const float* down_slots, float* y_out)
{
    for (uint32_t m = 0u; m < f.M; ++m) {
        const size_t base = static_cast<size_t>(m) * f.top_k;
        for (uint32_t c = 0u; c < f.K_lat; ++c) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < f.top_k; ++k) {
                const int32_t gid = f.topk_ids[base + k];
                if (gid >= static_cast<int32_t>(f.ep_start) && gid < static_cast<int32_t>(f.ep_end)) {
                    acc = std::fma(down_slots[(base + k) * f.K_lat + c], f.topk_w[base + k], acc);
                }
            }
            y_out[static_cast<size_t>(m) * f.K_lat + c] = acc;
        }
    }
}

static void run_both_pipelines(
    const RaggedFixture& f, PipelineOutputs& base_out, PipelineOutputs& grp4_out)
{
    const uint32_t slots = f.M * f.top_k;
    const float nan_f = u32_to_f32(0x7FC01234u);

    std::vector<float> x_rot(static_cast<size_t>(slots) * f.K_lat, nan_f);
    std::vector<float> mid_rot(static_cast<size_t>(slots) * f.I_ff, nan_f);

    /* Baseline */
    base_out.mid.assign(static_cast<size_t>(slots) * f.I_ff, nan_f);
    base_out.down_slots.assign(static_cast<size_t>(slots) * f.K_lat, nan_f);
    base_out.y_out.assign(static_cast<size_t>(f.M) * f.K_lat, nan_f);
    sim_prep_fwht128(f.x_in.data(), f.topk_ids.data(), f.w13_inv_su.data(),
                     x_rot.data(), slots, f.top_k, f.K_lat, f.ep_start, f.ep_end, 0u);
    sim_w13_situ_baseline(f, x_rot.data(), base_out.mid.data());
    sim_prep_fwht128(base_out.mid.data(), f.topk_ids.data(), nullptr,
                     mid_rot.data(), slots, f.top_k, f.I_ff, f.ep_start, f.ep_end, 1u);
    sim_w2_slots_baseline(f, mid_rot.data(), base_out.down_slots.data());
    sim_moe_weighted_reduce(f, base_out.down_slots.data(), base_out.y_out.data());

    /* Tiled-SMEM G<=4 grp4 (with NaN-poisoned mid & down_slots!) */
    x_rot.assign(static_cast<size_t>(slots) * f.K_lat, nan_f);
    mid_rot.assign(static_cast<size_t>(slots) * f.I_ff, nan_f);
    grp4_out.mid.assign(static_cast<size_t>(slots) * f.I_ff, nan_f);
    grp4_out.down_slots.assign(static_cast<size_t>(slots) * f.K_lat, nan_f);
    grp4_out.y_out.assign(static_cast<size_t>(f.M) * f.K_lat, nan_f);
    grp4_out.grp_le.assign(256u, -1);
    grp4_out.grp_cnt.assign(256u, 0u);
    grp4_out.grp_slots.assign(1024u, 0u);

    sim_group_local_slots_m16(f.topk_ids.data(), grp4_out.grp_le.data(), grp4_out.grp_cnt.data(),
                              grp4_out.grp_slots.data(), &grp4_out.num_groups, slots, f.ep_start, f.ep_end);
    sim_prep_fwht128(f.x_in.data(), f.topk_ids.data(), f.w13_inv_su.data(),
                     x_rot.data(), slots, f.top_k, f.K_lat, f.ep_start, f.ep_end, 0u);
    sim_w13_situ_grp4(f, x_rot.data(), grp4_out.grp_le.data(), grp4_out.grp_cnt.data(),
                      grp4_out.grp_slots.data(), grp4_out.num_groups, grp4_out.mid.data());
    sim_prep_fwht128(grp4_out.mid.data(), f.topk_ids.data(), nullptr,
                     mid_rot.data(), slots, f.top_k, f.I_ff, f.ep_start, f.ep_end, 1u);
    sim_w2_grp4(f, mid_rot.data(), grp4_out.grp_le.data(), grp4_out.grp_cnt.data(),
                grp4_out.grp_slots.data(), grp4_out.num_groups, grp4_out.down_slots.data());
    sim_moe_weighted_reduce(f, grp4_out.down_slots.data(), grp4_out.y_out.data());
}

#endif

/* ============================================================================
 * Verification Harness & Invariant Checker
 * ============================================================================ */

static void verify_case(
    const char* label,
    uint32_t M, uint32_t E, uint32_t top_k,
    uint32_t ep_start, uint32_t ep_end,
    uint32_t K_lat, uint32_t I_ff,
    int route_mode, bool use_w2_inv_su, float lin_beta,
    bool check_fp64_ref, bool check_law7_m1, uint64_t seed)
{
    const RaggedFixture f = build_fixture(
        M, E, top_k, ep_start, ep_end, K_lat, I_ff, route_mode, use_w2_inv_su, lin_beta, seed);

    PipelineOutputs base_out{}, grp4_out{};
    run_both_pipelines(f, base_out, grp4_out);

    /* 1. Verify Grouper Invariants */
    const uint32_t slots = M * top_k;
    uint32_t expected_local = 0u;
    std::vector<uint8_t> seen(slots, 0u);
    for (uint32_t s = 0u; s < slots; ++s) {
        const int32_t gid = f.topk_ids[s];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            ++expected_local;
        }
    }
    K31_CHECK(grp4_out.num_groups <= expected_local,
              "%s: num_groups=%u > local_slots=%u", label, grp4_out.num_groups, expected_local);

    uint32_t grouped_slots = 0u;
    uint32_t max_cnt = 0u;
    for (uint32_t g = 0u; g < grp4_out.num_groups; ++g) {
        const uint32_t cnt = grp4_out.grp_cnt[g];
        const int32_t  le  = grp4_out.grp_le[g];
        K31_CHECK(cnt >= 1u && cnt <= 4u, "%s: group %u bad cnt=%u", label, g, cnt);
        K31_CHECK(le >= 0 && static_cast<uint32_t>(le) < f.E_loc, "%s: group %u bad le=%d", label, g, le);
        if (cnt > max_cnt) max_cnt = cnt;
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint32_t sl = grp4_out.grp_slots[g * 4u + j];
            K31_CHECK(sl < slots, "%s: group %u slot %u OOB", label, g, sl);
            K31_CHECK(seen[sl] == 0u, "%s: duplicate slot %u in grouping", label, sl);
            K31_CHECK(f.topk_ids[sl] == static_cast<int32_t>(ep_start) + le,
                      "%s: group %u slot %u gid=%d != %u", label, g, sl, f.topk_ids[sl], ep_start + static_cast<uint32_t>(le));
            seen[sl] = 1u;
            ++grouped_slots;
        }
    }
    K31_CHECK(grouped_slots == expected_local,
              "%s: grouped_slots=%u != expected_local=%u", label, grouped_slots, expected_local);

    /* 2. Verify 0-ULP Bit-Exact mid_out & down_slots on EVERY local slot */
    for (uint32_t s = 0u; s < slots; ++s) {
        const int32_t gid = f.topk_ids[s];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
        for (uint32_t r = 0u; r < I_ff; ++r) {
            const size_t idx = static_cast<size_t>(s) * I_ff + r;
            const uint32_t ub = f32_bits(base_out.mid[idx]);
            const uint32_t ug = f32_bits(grp4_out.mid[idx]);
            K31_CHECK(ub == ug, "%s: mid mismatch slot=%u row=%u base=0x%08x (%g) grp4=0x%08x (%g)",
                      label, s, r, ub, static_cast<double>(base_out.mid[idx]),
                      ug, static_cast<double>(grp4_out.mid[idx]));
        }
        for (uint32_t r = 0u; r < K_lat; ++r) {
            const size_t idx = static_cast<size_t>(s) * K_lat + r;
            const uint32_t ub = f32_bits(base_out.down_slots[idx]);
            const uint32_t ug = f32_bits(grp4_out.down_slots[idx]);
            K31_CHECK(ub == ug, "%s: down mismatch slot=%u row=%u base=0x%08x (%g) grp4=0x%08x (%g)",
                      label, s, r, ub, static_cast<double>(base_out.down_slots[idx]),
                      ug, static_cast<double>(grp4_out.down_slots[idx]));
        }
    }

    /* 3. Verify 0-ULP Bit-Exact Final y_out [M, K_lat] */
    for (size_t i = 0u; i < base_out.y_out.size(); ++i) {
        const uint32_t ub = f32_bits(base_out.y_out[i]);
        const uint32_t ug = f32_bits(grp4_out.y_out[i]);
        K31_CHECK(ub == ug, "%s: y_out mismatch idx=%zu base=0x%08x (%g) grp4=0x%08x (%g)",
                  label, i, ub, static_cast<double>(base_out.y_out[i]),
                  ug, static_cast<double>(grp4_out.y_out[i]));
        K31_CHECK(!std::isnan(grp4_out.y_out[i]) && !std::isinf(grp4_out.y_out[i]),
                  "%s: non-finite y_out[%zu]=%g", label, i, static_cast<double>(grp4_out.y_out[i]));
    }

    /* 4. Optional CPU FP64 Reference Sanity Check */
    double max_abs_f64 = 0.0;
    double max_mag_f64 = 0.0;
    if (check_fp64_ref) {
        std::vector<double> y_ref;
        run_cpu_fp64_reference(f, y_ref);
        for (size_t i = 0u; i < y_ref.size(); ++i) {
            max_abs_f64 = std::max(max_abs_f64, std::fabs(static_cast<double>(grp4_out.y_out[i]) - y_ref[i]));
            max_mag_f64 = std::max(max_mag_f64, std::fabs(y_ref[i]));
        }
        const double rel = (max_mag_f64 > 1e-12) ? (max_abs_f64 / max_mag_f64) : max_abs_f64;
        K31_CHECK(rel < 1e-4, "%s: FP64 ref rel_err=%.3e >= 1e-4 (abs=%.3e mag=%.3e)",
                  label, rel, max_abs_f64, max_mag_f64);
    }

    /* 5. Optional Law-7 Batch Invariance Check: M=1 solo row == M=5/16 batch row at 0-ULP! */
    if (check_law7_m1 && M > 1u) {
        const uint32_t check_rows[2] = { 0u, M - 1u };
        for (uint32_t m_idx : check_rows) {
            RaggedFixture solo = f;
            solo.M = 1u;
            solo.x_in.assign(f.x_in.begin() + static_cast<ptrdiff_t>(m_idx * K_lat),
                             f.x_in.begin() + static_cast<ptrdiff_t>((m_idx + 1u) * K_lat));
            solo.topk_ids.assign(f.topk_ids.begin() + static_cast<ptrdiff_t>(m_idx * top_k),
                                 f.topk_ids.begin() + static_cast<ptrdiff_t>((m_idx + 1u) * top_k));
            solo.topk_w.assign(f.topk_w.begin() + static_cast<ptrdiff_t>(m_idx * top_k),
                               f.topk_w.begin() + static_cast<ptrdiff_t>((m_idx + 1u) * top_k));
            PipelineOutputs sb{}, sg{};
            run_both_pipelines(solo, sb, sg);
            for (uint32_t c = 0u; c < K_lat; ++c) {
                const uint32_t u_solo  = f32_bits(sg.y_out[c]);
                const uint32_t u_batch = f32_bits(grp4_out.y_out[static_cast<size_t>(m_idx) * K_lat + c]);
                K31_CHECK(u_solo == u_batch,
                          "%s: Law-7 M=1 vs M=%u mismatch at row=%u col=%u solo=0x%08x batch=0x%08x",
                          label, M, m_idx, c, u_solo, u_batch);
            }
        }
    }

    const double dedup_ratio = (grp4_out.num_groups > 0u)
        ? (static_cast<double>(expected_local) / static_cast<double>(grp4_out.num_groups))
        : 1.0;
    std::printf("[PASS] %-44s M=%2u EP=[%3u,%3u) K=%4u I=%4u | local=%3u -> grps=%3u (maxG=%u, %.2fx dedup) | 0-ULP%s%s\n",
                label, M, ep_start, ep_end, K_lat, I_ff,
                expected_local, grp4_out.num_groups, max_cnt, dedup_ratio,
                check_law7_m1 ? " + Law-7" : "",
                check_fp64_ref ? " + FP64-ref" : "");
}

/* Direct kernel-level odd output dimension test (N_ff % 8 != 0 for w13, N_lat % 8 != 0 for w2) */
static void verify_odd_n_kernels(
    const char* label,
    uint32_t M, uint32_t E, uint32_t top_k,
    uint32_t ep_start, uint32_t ep_end,
    uint32_t K_in, uint32_t N_ff, uint32_t K_ff, uint32_t N_lat, uint64_t seed)
{
    /* Reuse RaggedFixture for w13 (K_lat=K_in, I_ff=N_ff) and separately for w2 (K_lat=N_lat, I_ff=K_ff) */
    const RaggedFixture f13 = build_fixture(M, E, top_k, ep_start, ep_end, K_in, N_ff, 0, true, kTestSituLinBeta, seed);
    const RaggedFixture f2  = build_fixture(M, E, top_k, ep_start, ep_end, N_lat, K_ff, 0, true, kTestSituLinBeta, seed + 99u);
    const uint32_t slots = M * top_k;
    const float nan_f = u32_to_f32(0x7FC01234u);

    Rng64 rng(seed + 777u);
    std::vector<float> x_rot(static_cast<size_t>(slots) * K_in);
    std::vector<float> mid_rot(static_cast<size_t>(slots) * K_ff);
    for (float& v : x_rot)   v = rng.next_f32(-0.5f, 0.5f);
    for (float& v : mid_rot) v = rng.next_f32(-0.5f, 0.5f);

    std::vector<float> base_mid(static_cast<size_t>(slots) * N_ff, nan_f);
    std::vector<float> grp4_mid(static_cast<size_t>(slots) * N_ff, nan_f);
    std::vector<float> base_dn (static_cast<size_t>(slots) * N_lat, nan_f);
    std::vector<float> grp4_dn (static_cast<size_t>(slots) * N_lat, nan_f);

#if defined(__CUDACC__)
    float *d_xrot = nullptr, *d_mid = nullptr, *d_mrot = nullptr, *d_dn = nullptr;
    int32_t *d_ids = nullptr, *d_w1W = nullptr, *d_w2W = nullptr, *d_p0_13 = nullptr, *d_p1_13 = nullptr, *d_p0_2 = nullptr, *d_p1_2 = nullptr;
    uint32_t *d_w1 = nullptr, *d_w3 = nullptr, *d_w2 = nullptr;
    uint64_t *d_w1p = nullptr, *d_w3p = nullptr, *d_w2p = nullptr;
    __half *d_s1 = nullptr, *d_s3 = nullptr, *d_isu = nullptr, *d_s2 = nullptr;
    int32_t *d_gl = nullptr;
    uint32_t *d_gc = nullptr, *d_gs = nullptr, *d_ng = nullptr;

    K31_CUDA(cudaMalloc(&d_xrot, x_rot.size() * 4u));
    K31_CUDA(cudaMalloc(&d_mid,  base_mid.size() * 4u));
    K31_CUDA(cudaMalloc(&d_mrot, mid_rot.size() * 4u));
    K31_CUDA(cudaMalloc(&d_dn,   base_dn.size() * 4u));
    K31_CUDA(cudaMalloc(&d_ids,  slots * 4u));
    K31_CUDA(cudaMalloc(&d_w1,   f13.w1_arena.size() * 4u));
    K31_CUDA(cudaMalloc(&d_w3,   f13.w3_arena.size() * 4u));
    K31_CUDA(cudaMalloc(&d_w2,   f2.w2_arena.size() * 4u));
    K31_CUDA(cudaMalloc(&d_w1p,  f13.E_loc * 8u));
    K31_CUDA(cudaMalloc(&d_w3p,  f13.E_loc * 8u));
    K31_CUDA(cudaMalloc(&d_w2p,  f2.E_loc * 8u));
    K31_CUDA(cudaMalloc(&d_w1W,  f13.E_loc * 4u));
    K31_CUDA(cudaMalloc(&d_w2W,  f2.E_loc * 4u));
    K31_CUDA(cudaMalloc(&d_p0_13,f13.E_loc * 4u));
    K31_CUDA(cudaMalloc(&d_p1_13,f13.E_loc * 4u));
    K31_CUDA(cudaMalloc(&d_p0_2, f2.E_loc * 4u));
    K31_CUDA(cudaMalloc(&d_p1_2, f2.E_loc * 4u));
    K31_CUDA(cudaMalloc(&d_s1,   f13.w1_scale.size() * 2u));
    K31_CUDA(cudaMalloc(&d_s3,   f13.w3_scale.size() * 2u));
    K31_CUDA(cudaMalloc(&d_isu,  f13.w2_inv_su.size() * 2u));
    K31_CUDA(cudaMalloc(&d_s2,   f2.w2_scale.size() * 2u));
    K31_CUDA(cudaMalloc(&d_gl,   256u * 4u));
    K31_CUDA(cudaMalloc(&d_gc,   256u * 4u));
    K31_CUDA(cudaMalloc(&d_gs,   1024u * 4u));
    K31_CUDA(cudaMalloc(&d_ng,   4u));

    std::vector<uint64_t> h1p(f13.E_loc), h3p(f13.E_loc), h2p(f2.E_loc);
    for (uint32_t le = 0u; le < f13.E_loc; ++le) {
        h1p[le] = reinterpret_cast<uint64_t>(d_w1 + f13.w1_off[le]);
        h3p[le] = reinterpret_cast<uint64_t>(d_w3 + f13.w1_off[le]);
        h2p[le] = reinterpret_cast<uint64_t>(d_w2 + f2.w2_off[le]);
    }
    K31_CUDA(cudaMemcpy(d_xrot,  x_rot.data(),        x_rot.size() * 4u,        cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_mrot,  mid_rot.data(),      mid_rot.size() * 4u,      cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w1,    f13.w1_arena.data(), f13.w1_arena.size() * 4u, cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w3,    f13.w3_arena.data(), f13.w3_arena.size() * 4u, cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w2,    f2.w2_arena.data(),  f2.w2_arena.size() * 4u,  cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w1p,   h1p.data(),          f13.E_loc * 8u,           cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w3p,   h3p.data(),          f13.E_loc * 8u,           cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w2p,   h2p.data(),          f2.E_loc * 8u,            cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w1W,   f13.w1_W.data(),     f13.E_loc * 4u,           cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_w2W,   f2.w2_W.data(),      f2.E_loc * 4u,            cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_p0_13, f13.p0.data(),       f13.E_loc * 4u,           cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_p1_13, f13.p1.data(),       f13.E_loc * 4u,           cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_p0_2,  f2.p0.data(),        f2.E_loc * 4u,            cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_p1_2,  f2.p1.data(),        f2.E_loc * 4u,            cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_s1,    f13.w1_scale.data(), f13.w1_scale.size() * 2u, cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_s3,    f13.w3_scale.data(), f13.w3_scale.size() * 2u, cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_isu,   f13.w2_inv_su.data(),f13.w2_inv_su.size() * 2u,cudaMemcpyHostToDevice));
    K31_CUDA(cudaMemcpy(d_s2,    f2.w2_scale.data(),  f2.w2_scale.size() * 2u,  cudaMemcpyHostToDevice));

    /* W13 odd N_ff */
    K31_CUDA(cudaMemcpy(d_ids, f13.topk_ids.data(), slots * 4u, cudaMemcpyHostToDevice));
    k_k31_ragged_jangt_w13_situ<<<dim3((N_ff + 7u) / 8u, slots), 256>>>(
        d_xrot, d_ids, d_w1p, d_w3p, d_w1W, d_p0_13, d_p1_13, d_s1, d_s3, d_isu, d_mid,
        slots, N_ff, K_in, ep_start, ep_end, f13.beta, f13.lin_beta);
    K31_CUDA(cudaDeviceSynchronize());
    K31_CUDA(cudaMemcpy(base_mid.data(), d_mid, base_mid.size() * 4u, cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(d_mid, grp4_mid.data(), grp4_mid.size() * 4u, cudaMemcpyHostToDevice));
    k_k31_group_local_slots_m16<<<1, 256>>>(d_ids, d_gl, d_gc, d_gs, d_ng, slots, ep_start, ep_end);
    k_k31_ragged_jangt_w13_situ_grp4<<<dim3((N_ff + 7u) / 8u, slots), 256>>>(
        d_xrot, d_gl, d_gc, d_gs, d_ng, d_w1p, d_w3p, d_w1W, d_p0_13, d_p1_13, d_s1, d_s3, d_isu, d_mid,
        N_ff, K_in, f13.beta, f13.lin_beta);
    K31_CUDA(cudaDeviceSynchronize());
    K31_CUDA(cudaMemcpy(grp4_mid.data(), d_mid, grp4_mid.size() * 4u, cudaMemcpyDeviceToHost));

    /* W2 odd N_lat */
    K31_CUDA(cudaMemcpy(d_ids, f2.topk_ids.data(), slots * 4u, cudaMemcpyHostToDevice));
    k_k31_ragged_jangt_w2_slots<<<dim3((N_lat + 7u) / 8u, slots), 256>>>(
        d_mrot, d_ids, d_w2p, d_w2W, d_p0_2, d_p1_2, d_s2, d_dn, slots, N_lat, K_ff, ep_start, ep_end);
    K31_CUDA(cudaDeviceSynchronize());
    K31_CUDA(cudaMemcpy(base_dn.data(), d_dn, base_dn.size() * 4u, cudaMemcpyDeviceToHost));
    K31_CUDA(cudaMemcpy(d_dn, grp4_dn.data(), grp4_dn.size() * 4u, cudaMemcpyHostToDevice));
    k_k31_group_local_slots_m16<<<1, 256>>>(d_ids, d_gl, d_gc, d_gs, d_ng, slots, ep_start, ep_end);
    k_k31_ragged_jangt_w2_grp4<<<dim3((N_lat + 7u) / 8u, slots), 256>>>(
        d_mrot, d_gl, d_gc, d_gs, d_ng, d_w2p, d_w2W, d_p0_2, d_p1_2, d_s2, d_dn, N_lat, K_ff);
    K31_CUDA(cudaDeviceSynchronize());
    K31_CUDA(cudaMemcpy(grp4_dn.data(), d_dn, grp4_dn.size() * 4u, cudaMemcpyDeviceToHost));

    cudaFree(d_xrot); cudaFree(d_mid); cudaFree(d_mrot); cudaFree(d_dn); cudaFree(d_ids);
    cudaFree(d_w1); cudaFree(d_w3); cudaFree(d_w2); cudaFree(d_w1p); cudaFree(d_w3p); cudaFree(d_w2p);
    cudaFree(d_w1W); cudaFree(d_w2W); cudaFree(d_p0_13); cudaFree(d_p1_13); cudaFree(d_p0_2); cudaFree(d_p1_2);
    cudaFree(d_s1); cudaFree(d_s3); cudaFree(d_isu); cudaFree(d_s2);
    cudaFree(d_gl); cudaFree(d_gc); cudaFree(d_gs); cudaFree(d_ng);
#else
    std::vector<int32_t>  gl(256u, -1);
    std::vector<uint32_t> gc(256u, 0u), gs(1024u, 0u);
    uint32_t ng = 0u;
    sim_w13_situ_baseline(f13, x_rot.data(), base_mid.data());
    sim_group_local_slots_m16(f13.topk_ids.data(), gl.data(), gc.data(), gs.data(), &ng, slots, ep_start, ep_end);
    sim_w13_situ_grp4(f13, x_rot.data(), gl.data(), gc.data(), gs.data(), ng, grp4_mid.data());

    sim_w2_slots_baseline(f2, mid_rot.data(), base_dn.data());
    sim_group_local_slots_m16(f2.topk_ids.data(), gl.data(), gc.data(), gs.data(), &ng, slots, ep_start, ep_end);
    sim_w2_grp4(f2, mid_rot.data(), gl.data(), gc.data(), gs.data(), ng, grp4_dn.data());
#endif

    for (uint32_t s = 0u; s < slots; ++s) {
        if (f13.topk_ids[s] >= static_cast<int32_t>(ep_start) && f13.topk_ids[s] < static_cast<int32_t>(ep_end)) {
            for (uint32_t r = 0u; r < N_ff; ++r) {
                const size_t idx = static_cast<size_t>(s) * N_ff + r;
                K31_CHECK(f32_bits(base_mid[idx]) == f32_bits(grp4_mid[idx]),
                          "%s: odd-N w13 mismatch slot=%u row=%u", label, s, r);
            }
        }
        if (f2.topk_ids[s] >= static_cast<int32_t>(ep_start) && f2.topk_ids[s] < static_cast<int32_t>(ep_end)) {
            for (uint32_t r = 0u; r < N_lat; ++r) {
                const size_t idx = static_cast<size_t>(s) * N_lat + r;
                K31_CHECK(f32_bits(base_dn[idx]) == f32_bits(grp4_dn[idx]),
                          "%s: odd-N w2 mismatch slot=%u row=%u", label, s, r);
            }
        }
    }
    std::printf("[PASS] %-44s M=%2u EP=[%3u,%3u) K_in=%3u N_ff=%3u K_ff=%3u N_lat=%3u | 0-ULP odd-N\n",
                label, M, ep_start, ep_end, K_in, N_ff, K_ff, N_lat);
}

/* Verify Prefill M=512 Sorted-Run Chunk Grouper (1 <= cnt < 24, kSmChunk=256 with boundary backoff) */
static void verify_prefill_sorted_run_chunker() {
    constexpr uint32_t M = 512u, E = 896u, top_k = 16u;
    constexpr uint32_t ep_start = 0u, ep_end = 224u, E_loc = 224u;
    constexpr uint32_t tc_min_rows = 24u, kSmChunk = 256u;

    Rng64 rng(0x15E9F2048ULL);
    std::vector<uint32_t> exp_cnt(E_loc, 0u);
    std::vector<int32_t>  all_ids(static_cast<size_t>(M) * top_k);
    for (uint32_t m = 0u; m < M; ++m) {
        std::array<uint8_t, E> used{};
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t cand = 0u;
            do { cand = rng.next_u32() % E; } while (used[cand]);
            used[cand] = 1u;
            all_ids[static_cast<size_t>(m) * top_k + k] = static_cast<int32_t>(cand);
            if (static_cast<int32_t>(cand) >= static_cast<int32_t>(ep_start) && cand < ep_end) ++exp_cnt[cand - ep_start];
        }
    }

    std::vector<int32_t> sm_gids, sm_toks;
    std::vector<uint32_t> exp_offs(E_loc + 1u, 0u);
    for (uint32_t le = 0u; le < E_loc; ++le) exp_offs[le + 1u] = exp_offs[le] + exp_cnt[le];
    std::vector<uint32_t> cur = exp_offs;
    std::vector<int32_t>  exp_toks(exp_offs[E_loc]);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t gid = all_ids[static_cast<size_t>(m) * top_k + k];
            if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                exp_toks[cur[static_cast<uint32_t>(gid) - ep_start]++] = static_cast<int32_t>(m);
            }
        }
    }
    uint32_t tc_exps = 0u, sm_exps = 0u;
    for (uint32_t le = 0u; le < E_loc; ++le) {
        const uint32_t beg = exp_offs[le], cnt = exp_offs[le + 1u] - beg;
        if (cnt == 0u) continue;
        if (cnt < tc_min_rows) {
            ++sm_exps;
            for (uint32_t i = 0u; i < cnt; ++i) {
                sm_gids.push_back(static_cast<int32_t>(ep_start + le));
                sm_toks.push_back(exp_toks[beg + i]);
            }
        } else {
            ++tc_exps;
        }
    }

    const uint32_t n_sm = static_cast<uint32_t>(sm_gids.size());
    uint32_t tot_grps = 0u, tot_grouped_slots = 0u, chunks = 0u;
    for (uint32_t s0 = 0u; s0 < n_sm; ) {
        uint32_t sc = std::min(kSmChunk, n_sm - s0);
        if (s0 + sc < n_sm && sc > 16u) {
            const int32_t boundary_gid = sm_gids[s0 + sc];
            uint32_t back = sc;
            while (back > 16u && sm_gids[s0 + back - 1u] == boundary_gid) --back;
            if (back >= kSmChunk - 32u) sc = back;
        }
        K31_CHECK(sc >= 1u && sc <= kSmChunk, "prefill chunk sc=%u out of range", sc);
        std::vector<uint8_t> seen(sc, 0u);
        uint32_t n_g = 0u;
        for (uint32_t i = 0u; i < sc; ) {
            const int32_t gid = sm_gids[s0 + i];
            uint32_t c = 1u;
            while (c < 4u && (i + c) < sc && sm_gids[s0 + i + c] == gid) ++c;
            K31_CHECK(c >= 1u && c <= 4u, "prefill bad grp_cnt=%u", c);
            for (uint32_t j = 0u; j < c; ++j) {
                K31_CHECK(seen[i + j] == 0u, "prefill duplicate slot");
                seen[i + j] = 1u;
                ++tot_grouped_slots;
            }
            ++n_g;
            i += c;
        }
        K31_CHECK(n_g <= kSmChunk, "prefill n_g=%u > kSmChunk", n_g);
        tot_grps += n_g;
        ++chunks;
        s0 += sc;
    }
    K31_CHECK(tot_grouped_slots == n_sm, "prefill grouped=%u != n_sm=%u", tot_grouped_slots, n_sm);
    std::printf("[PASS] %-44s M=512 EP=[  0,224) tc_min=%2u | sm_exp=%3u tc_exp=%2u | slots=%4u -> grps=%3u (%u chunks, %.2fx dedup)\n",
                "PF512_SortedRunChunker_G4", tc_min_rows, sm_exps, tc_exps, n_sm, tot_grps, chunks,
                static_cast<double>(n_sm) / static_cast<double>(tot_grps));
}

/* ============================================================================
 * Analytic + Monte-Carlo DRAM / SMEM / Active-CTA Savings Summary (K3.1 TP=4 EP=4)
 * ============================================================================ */

static void print_savings_summary() {
    /* Kimi-K3.1-Pro-CYBER-JANGT per-expert weight footprint (at ~1.25 avg bpw ragged JANGT):
     *   W1+W3: 2 * 3072 * (3584/8 * 10 + 12 + 31)/32 * 4B + scales ~= 3.45 MiB/expert
     *   W2:    3584 * (3072/8 * 10 + 12 + 31)/32 * 4B + scales     ~= 1.73 MiB/expert
     *   Total W1+W3+W2 per local expert launch ~= 5.18 MiB (at avg 1.25 bpw) */
    const uint32_t w1w_125 = ragged_words_per_row(3584u, 3, 2, true);
    const uint32_t w2w_125 = ragged_words_per_row(3072u, 3, 2, true);
    const double bytes_per_exp_125 =
        2.0 * (3072.0 * w1w_125 * 4.0 + 3072.0 * 2.0) +
        (3584.0 * w2w_125 * 4.0 + 3584.0 * 2.0);

    std::printf("\n=== Kimi-K3.1-Pro-CYBER-JANGT (E=896, top_k=16, K_lat=3584, I_ff=3072, TP=4 EP=4) Savings ===\n");
    std::printf("SMEM/CTA: 16 KiB (s_x[4096]) -> 4 KiB (s_xt[4][64] float4, 0-bank-conflict) = 4.00x lower SMEM\n");
    std::printf("Avg expert weight bytes (1.25 bpw, W1+W3+W2): %.2f MiB / local expert read\n",
                bytes_per_exp_125 / (1024.0 * 1024.0));

    struct Scenario { const char* name; uint32_t M; double repeat_prob; };
    const Scenario scenarios[] = {
        { "M=1  AR decode (TP=4 EP=4)",                1u, 0.00 },
        { "M=5  DFlash2 verify (uniform random)",      5u, 0.00 },
        { "M=5  DFlash2 verify (40% adj-tok reuse)",   5u, 0.40 },
        { "M=9  DFlash2 2-blk verify (40% reuse)",     9u, 0.40 },
        { "M=16 Max verify batch (40% reuse)",        16u, 0.40 },
    };

    Rng64 rng(0x15E51A75ULL);
    for (const auto& sc : scenarios) {
        const uint32_t trials = 200u;
        double sum_slots = 0.0, sum_local = 0.0, sum_grps = 0.0;
        for (uint32_t tr = 0u; tr < trials; ++tr) {
            std::vector<int32_t> ids(sc.M * 16u);
            for (uint32_t m = 0u; m < sc.M; ++m) {
                std::array<uint8_t, 896> used{};
                for (uint32_t k = 0u; k < 16u; ++k) {
                    int32_t gid = -1;
                    if (m > 0u && rng.next_f32(0.0f, 1.0f) < static_cast<float>(sc.repeat_prob)) {
                        const int32_t prev = ids[(m - 1u) * 16u + k];
                        if (!used[static_cast<size_t>(prev)]) gid = prev;
                    }
                    while (gid < 0) {
                        const uint32_t c = rng.next_u32() % 896u;
                        if (!used[c]) gid = static_cast<int32_t>(c);
                    }
                    used[static_cast<size_t>(gid)] = 1u;
                    ids[m * 16u + k] = gid;
                }
            }
            /* Rank 0 owns [0, 224) */
            std::array<uint32_t, 224> cnt{};
            uint32_t loc = 0u, grps = 0u;
            for (int32_t gid : ids) {
                if (gid >= 0 && gid < 224) {
                    ++loc;
                    ++cnt[static_cast<size_t>(gid)];
                }
            }
            for (uint32_t c : cnt) {
                if (c > 0u) grps += (c + 3u) / 4u;
            }
            sum_slots += static_cast<double>(sc.M * 16u);
            sum_local += static_cast<double>(loc);
            sum_grps  += static_cast<double>(grps);
        }
        const double avg_slots = sum_slots / trials;
        const double avg_local = sum_local / trials;
        const double avg_grps  = sum_grps  / trials;
        const double dram_base_mb = avg_local * bytes_per_exp_125 / (1024.0 * 1024.0);
        const double dram_grp4_mb = avg_grps  * bytes_per_exp_125 / (1024.0 * 1024.0);
        const double dram_save_pct = (avg_local > 0.0) ? (100.0 * (1.0 - avg_grps / avg_local)) : 0.0;
        const double cta_skip_pct  = 100.0 * (1.0 - avg_grps / avg_slots);
        std::printf("  %-40s | grid_y=%3.0f | local=%5.1f -> grps=%5.1f | active-CTA skip=%4.1f%% | DRAM/layer: %5.1f -> %5.1f MiB (-%4.1f%%)\n",
                    sc.name, avg_slots, avg_local, avg_grps, cta_skip_pct, dram_base_mb, dram_grp4_mb, dram_save_pct);
    }

    /* PF2048 (4 x 512-tok chunks, 92 MoE layers, TP=4 EP=4): old tc_min=3 BF16 bounce vs new tc_min=24 grp4 */
    const double bf16_bounce_per_exp = 2.0 * (3.0 * 3072.0 * 3584.0 * 2.0); /* write+read W1,W3,W2 BF16 = 126.0 MiB */
    double old_dram_gb = 0.0, new_dram_gb = 0.0;
    const uint32_t pf_trials = 50u;
    for (uint32_t tr = 0u; tr < pf_trials; ++tr) {
        std::array<uint32_t, 224> cnt{};
        for (uint32_t m = 0u; m < 512u; ++m) {
            std::array<uint8_t, 896> used{};
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint32_t c = 0u;
                do { c = rng.next_u32() % 896u; } while (used[c]);
                used[c] = 1u;
                if (c < 224u) ++cnt[c];
            }
        }
        double old_layer_b = 0.0, new_layer_b = 0.0;
        for (uint32_t c : cnt) {
            if (c == 0u) continue;
            old_layer_b += (c >= 3u)  ? (bytes_per_exp_125 + bf16_bounce_per_exp) : (c * bytes_per_exp_125);
            new_layer_b += (c >= 24u) ? (bytes_per_exp_125 + bf16_bounce_per_exp) : (((c + 3u) / 4u) * bytes_per_exp_125);
        }
        old_dram_gb += (old_layer_b * 92.0) / 1e9;
        new_dram_gb += (new_layer_b * 92.0) / 1e9;
    }
    old_dram_gb /= pf_trials;
    new_dram_gb /= pf_trials;
    std::printf("  %-40s | 92 MoE layers / 512-tok chunk: %6.1f GB -> %5.1f GB DRAM (-%4.1f%%, %.2fx less!)\n",
                "PF2048 M=512 chunk (tc_min 3->24 + grp4)",
                old_dram_gb, new_dram_gb, 100.0 * (1.0 - new_dram_gb / old_dram_gb), old_dram_gb / new_dram_gb);
}

} // namespace

int main() {
#if defined(__CUDACC__)
    std::printf("=== Wave 15E Kimi-K3.1 Ragged JANGT grp4 Verification (CUDA GPU Mode) ===\n");
#else
    std::printf("=== Wave 15E Kimi-K3.1 Ragged JANGT grp4 Verification (Host C++17 Bit-Exact Mode) ===\n");
#endif

    /* 1. TP=4 EP slicing across all 4 ranks (E=896, top_k=16, all 6 bitrates) for M=1, 5, 16 */
    const uint32_t m_list[3] = { 1u, 5u, 16u };
    for (uint32_t m_i = 0u; m_i < 3u; ++m_i) {
        const uint32_t M = m_list[m_i];
        for (uint32_t rank = 0u; rank < 4u; ++rank) {
            char label[64];
            std::snprintf(label, sizeof(label), "TP4_EP_rank%u_M%u_all6rates", rank, M);
            verify_case(label, M, 896u, 16u, rank * 224u, (rank + 1u) * 224u,
                        256u, 256u, /*route_mode=*/0, /*use_w2_inv_su=*/true, kTestSituLinBeta,
                        /*check_fp64_ref=*/(rank == 0u), /*check_law7_m1=*/(rank == 0u && M > 1u),
                        0x15E00001ULL + M * 17u + rank);
        }
    }

    /* 2. TP=1 full expert table (E=896, ep=[0,896)) for M=1, 5, 16 */
    verify_case("TP1_full896_M1_all6rates",  1u, 896u, 16u, 0u, 896u, 256u, 256u, 0, true,  kTestSituLinBeta, true,  false, 0x15E10001ULL);
    verify_case("TP1_full896_M5_all6rates",  5u, 896u, 16u, 0u, 896u, 256u, 256u, 0, true,  kTestSituLinBeta, true,  true,  0x15E10005ULL);
    verify_case("TP1_full896_M16_all6rates", 16u, 896u, 16u, 0u, 896u, 256u, 256u, 0, true,  kTestSituLinBeta, false, true,  0x15E10016ULL);

    /* 3. Unaligned K % 256 == 128 chained pipeline + optional args (w2_inv_su=nullptr, lin_beta=0) */
    verify_case("HalfTile_K128_I384_M5_no_isu",   5u, 896u, 16u, 224u, 448u, 128u, 384u, 0, false, kTestSituLinBeta, true,  true,  0x15E20001ULL);
    verify_case("HalfTile_K384_I128_M5_linbeta0", 5u, 896u, 16u, 448u, 672u, 384u, 128u, 0, true,  0.0f,             true,  true,  0x15E20002ULL);
    verify_case("HalfTile_K384_I384_M16_TP4",    16u, 896u, 16u, 672u, 896u, 384u, 384u, 0, true,  kTestSituLinBeta, false, true,  0x15E20003ULL);

    /* 4. Edge cases: Empty local rank (d_num_groups == 0) + Max hot-expert split (16x same expert -> 4x G=4) */
    verify_case("EmptyLocalRank_M5_nGroups0",     5u, 896u, 16u, 0u,   224u, 256u, 256u, 1, true,  kTestSituLinBeta, true,  false, 0x15E30001ULL);
    verify_case("HotExpert16xSplit_M16_4xG4",    16u, 896u, 16u, 0u,   224u, 256u, 256u, 2, true,  kTestSituLinBeta, true,  true,  0x15E30002ULL);

    /* 5. Odd/unaligned output dims (N % 8 != 0: N_ff=137, 317; N_lat=137, 317) exercising tail-warp __syncthreads()! */
    verify_odd_n_kernels("OddN_K128_Nff137_Nlat137_M5",  5u, 896u, 16u, 0u,   224u, 128u, 137u, 128u, 137u, 0x15E35001ULL);
    verify_odd_n_kernels("OddN_K384_Nff317_Nlat317_M16",16u, 896u, 16u, 224u, 448u, 384u, 317u, 384u, 317u, 0x15E35002ULL);

    /* 6. Exact Kimi-K3.1 Production K_lat=3584, I_ff=3072 shape (TP=4 EP=4) */
#if defined(__CUDACC__)
    verify_case("ProdShape_K3584_I3072_M1_TP4",   1u, 896u, 16u, 0u,   224u, 3584u, 3072u, 0, true, kTestSituLinBeta, false, false, 0x15E40001ULL);
    verify_case("ProdShape_K3584_I3072_M5_TP4",   5u, 896u, 16u, 0u,   224u, 3584u, 3072u, 0, true, kTestSituLinBeta, false, true,  0x15E40005ULL);
    verify_case("ProdShape_K3584_I3072_M16_TP4", 16u, 896u, 16u, 0u,   224u, 3584u, 3072u, 0, true, kTestSituLinBeta, false, true,  0x15E40016ULL);
#else
    /* Host CPU simulator checks exact K_lat=3584 (14 tiles) & I_ff=3072 (12 tiles) fast */
    verify_case("ProdK3584_14tiles_M5_TP4",       5u, 896u, 16u, 0u,   224u, 3584u, 128u,  0, true, kTestSituLinBeta, true,  true,  0x15E40005ULL);
    verify_case("ProdI3072_12tiles_M5_TP4",       5u, 896u, 16u, 224u, 448u, 128u,  3072u, 0, true, kTestSituLinBeta, true,  true,  0x15E40006ULL);
#endif

    /* 7. Prefill M=512 sorted-run chunk grouper (tc_min_rows=24, kSmChunk=256 boundary backoff) */
    verify_prefill_sorted_run_chunker();

    print_savings_summary();
    std::printf("\nALL WAVE 15E KIMI-K3.1 GRP4 TESTS PASSED (0-ULP BIT-EXACT + LAW-7)!\n");
    return 0;
}
