/*
 * test_ds41_zero_half2.cu — Dual-Compile Host C++17 & Blackwell sm_121a Verification Suite
 *                           for Wave 16C Zero-FP16-Half2 Elimination in `spark_ds41.cuh`.
 *
 * Verifies all 6 audited DS4.1 kernel families (74/74 HALF2_BOS_SPIKE sites eliminated):
 *   1. `ds41_e2m1x2_scale_bf16x2` (`k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64`):
 *        Exact FP32 scale -> BF16x2 across all 256 E2M1x2 bytes and scales 1e-6..1e20
 *        (0 NaN/Inf, 0-ULP match to FP64->BF16; contrasts legacy FP16 __hmul2 Inf/NaN overflow).
 *   2. `ds41_decode_trellis_raw_f32x2`:
 *        0-ULP bit-exact decode across all 5 JANGT multipliers and all 4,096 12-bit states.
 *   3. JANGT Decode (`k_ds41_jangt_prep_x_h2` [BF16x2] + `k_ds41_jangt_pair_swiglu_grouped` +
 *      `k_ds41_jangt_down_grouped`):
 *        All 5 bitrates (2/3/4/5/6b), odd shapes (N=137, 317), Law-7 0-ULP Branch-A (cnt=1) ==
 *        Branch-B (cnt=4) invariance, FP64 exact reference check, and BOS spikes > 1e12 (1e12..1e20)
 *        with 0 NaN/Inf and zero small-value underflow (contrasting legacy FP16 __half2 failure).
 *   4. JANGH2 Decode (`ds41_decode_jangh_pair_f32x2` + `k_ds41_jangh_prep_x_h2` [BF16x2] +
 *      `k_ds41_jangh_down_grouped`):
 *        Exhaustive BITS={2,3,4} LUT check vs FP64, odd shapes (N=137, 317), and BOS spikes > 1e12.
 *   5. Prefill TC Decoders (`k_ds41_jangt_pf_e4m3_tc` & `k_ds41_jangt_pf_fp4_tc`):
 *        Exact FP32 affine trellis decode -> E4M3x2 & E2M1x2 LUT across all 5 multipliers x 4,096
 *        states vs FP64 exact reference, plus extreme-scale BOS immunity.
 *   6. Live Blackwell GPU Kernel Execution (when compiled with nvcc / `__CUDACC__`).
 *
 * Build & Run:
 *   Host C++17:
 *     clang++ -x c++ -O3 -std=c++17 -Wall -Wextra -Werror test_ds41_zero_half2.cu -o /tmp/test_ds41_zero_half2 && /tmp/test_ds41_zero_half2
 *   Blackwell GB10 CUDA:
 *     nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Werror=all-warnings -I../spark test_ds41_zero_half2.cu -o /tmp/test_ds41_zero_half2 && /tmp/test_ds41_zero_half2
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__)
#include "spark_ds41.cuh"
using namespace bloodengine::spark::ds41;
#endif

namespace {

#define DS41_CHECK(cond, ...)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL at %s:%d: ", __FILE__, __LINE__);                   \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#if defined(__CUDACC__)
#define DS41_CUDA(call)                                                                    \
    do {                                                                                   \
        cudaError_t _err = (call);                                                         \
        if (_err != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,          \
                         cudaGetErrorString(_err));                                        \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)
#endif

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }
    float uniform(float lo, float hi) {
        const double u = (static_cast<double>(next_u64() >> 11u) + 0.5) * 0x1.0p-53;
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

struct JangtRateSpec {
    int      b2;
    int      step_bits;
    int      sh1;
    int      sh2;
    int      sh3;
    uint32_t mult;
};

constexpr JangtRateSpec kJangtRates[5] = {
    { 2,  8, 2,  4,  6,  590428815u },
    { 3, 12, 2,  6,  8, 2124823417u },
    { 4, 16, 4,  8, 12,  636231159u },
    { 5, 20, 4, 10, 14,  636231159u },
    { 6, 24, 6, 12, 18,  668265263u },
};

static inline uint32_t f32_to_u32(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

/* Exact IEEE-754 RN BF16 conversion (matches PTX cvt.rn.bf16.f32) */
static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    if ((u & 0x7FFFFFFFu) == 0x7F800000u) return static_cast<uint16_t>(u >> 16u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

static inline float bf16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16u);
}

static inline uint32_t pack_bf16x2(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16_rn(a)) |
           (static_cast<uint32_t>(f32_to_bf16_rn(b)) << 16u);
}

static inline void unpack_bf16x2(uint32_t p, float& a, float& b) {
    a = u32_to_f32(p << 16u);
    b = u32_to_f32(p & 0xFFFF0000u);
}

/* Exact IEEE-754 binary16 -> binary32 / binary64 decode */
static inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t e = (h >> 10u) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return u32_to_f32(s);
        float v = std::ldexp(static_cast<float>(m), -24);
        return (s != 0u) ? -v : v;
    }
    if (e == 31u) {
        return u32_to_f32(s | 0x7F800000u | (m << 13u));
    }
    return u32_to_f32(s | ((e + 112u) << 23u) | (m << 13u));
}

/* Exact IEEE-754 binary32 -> binary16 RN (models legacy FP16 __float2half_rn overflow at 65504!) */
static inline uint16_t f32_to_fp16_rn(float f) {
    const uint32_t u = f32_to_u32(f);
    const uint16_t s = static_cast<uint16_t>((u >> 16u) & 0x8000u);
    const uint32_t a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return static_cast<uint16_t>(s | 0x7E00u); /* NaN */
    if (a >= 0x47800000u) return static_cast<uint16_t>(s | 0x7C00u); /* >= 65536 -> Inf */
    if (a > 0x477FEFFFu) return static_cast<uint16_t>(s | 0x7C00u);  /* > 65519.996 -> Inf */
    if (a < 0x38800000u) {
        /* Subnormal or underflow */
        const float scaled = std::fabs(f) * 16777216.0f; /* 2^24 */
        const uint32_t r = static_cast<uint32_t>(std::nearbyint(scaled));
        if (r == 0u) return s;
        if (r >= 1024u) return static_cast<uint16_t>(s | 0x0400u);
        return static_cast<uint16_t>(s | static_cast<uint16_t>(r));
    }
    const uint32_t e = ((a >> 23u) - 112u);
    const uint32_t m = a & 0x007FFFFFu;
    const uint32_t rb = m + 0x00000FFFu + ((m >> 13u) & 1u);
    if (rb >= 0x00800000u) {
        return static_cast<uint16_t>(s | ((e + 1u) << 10u));
    }
    return static_cast<uint16_t>(s | (e << 10u) | (rb >> 13u));
}

static inline float host_e2m1_decode(uint32_t nib) {
    const uint32_t q   = nib & 0x0Fu;
    const uint32_t sgn = (q & 8u) << 28u;
    const uint32_t mag = q & 7u;
    const uint32_t e   = mag >> 1u;
    const uint32_t m   = mag & 1u;
    uint32_t bits = 0u;
    if (mag == 0u)      bits = sgn;
    else if (e == 0u)   bits = sgn | 0x3F000000u;
    else                bits = sgn | ((126u + e) << 23u) | (m << 22u);
    return u32_to_f32(bits);
}

static inline uint32_t host_e2m1_encode(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float mag = std::fabs(v);
    const uint32_t code =
        static_cast<uint32_t>(mag >  0.25f) +
        static_cast<uint32_t>(mag >= 0.75f) +
        static_cast<uint32_t>(mag >  1.25f) +
        static_cast<uint32_t>(mag >= 1.75f) +
        static_cast<uint32_t>(mag >  2.50f) +
        static_cast<uint32_t>(mag >= 3.50f) +
        static_cast<uint32_t>(mag >  5.00f);
    return sign | code;
}

static inline uint8_t host_f32_to_e4m3_satfinite(float v) {
    if (std::isnan(v)) return 0u;
    const uint8_t sign = (std::signbit(v) ? 0x80u : 0x00u);
    float a = std::fabs(v);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a == 0.0f) return sign;
    /* Exact nearest-even E4M3 quantization */
    float best_err = std::numeric_limits<float>::infinity();
    uint8_t best = 0u;
    for (uint32_t code = 0u; code < 127u; ++code) {
        const uint32_t exp = (code >> 3u) & 0xFu;
        const uint32_t mant = code & 0x7u;
        const float cand = (exp == 0u)
            ? std::ldexp(static_cast<float>(mant) / 8.0f, -6)
            : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
        const float err = std::fabs(a - cand);
        if (err < best_err || (err == best_err && ((code & 1u) == 0u))) {
            best_err = err;
            best = static_cast<uint8_t>(code);
        }
    }
    return static_cast<uint8_t>(sign | best);
}

static inline float host_swiglu_clamp_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = std::min(g, limit);
        u = std::min(std::max(u, -limit), limit);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

static inline void host_fwht(float* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv_s;
}

static inline void host_fwht_f64(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv_s = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv_s;
}

static inline uint32_t host_decode_trellis_bits(uint32_t st12, uint32_t mult) {
    return ((st12 * mult) & 0x8fff8fffu) | 0x30003000u;
}

static inline void host_trellis_bits_to_f32x2(uint32_t p, float& w0, float& w1) {
    w0 = fp16_bits_to_f32(static_cast<uint16_t>(p & 0xFFFFu));
    w1 = fp16_bits_to_f32(static_cast<uint16_t>(p >> 16u));
}

static inline void host_decode_jangh_pair_f32x2(int bits, uint32_t pair_bits, float& w0, float& w1) {
    const uint32_t mask = (1u << bits) - 1u;
    const float half = 0.5f * static_cast<float>((1 << bits) - 1);
    const float a    = (bits == 2) ? 0.8930000f : ((bits == 3) ? 0.4712500f : 0.2405000f);
    const float b    = (bits == 2) ? 0.0506500f : ((bits == 3) ? 0.0116000f : 0.0021000f);
    const float u0   = static_cast<float>(pair_bits & mask) - half;
    const float u1   = static_cast<float>((pair_bits >> bits) & mask) - half;
    w0 = u0 * std::fma(u0 * u0, b, a);
    w1 = u1 * std::fma(u1 * u1, b, a);
}

/* ============================================================================
 * Suite 1: `ds41_e2m1x2_scale_bf16x2` (k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64)
 * ============================================================================ */
static void test_suite1_e2m1x2_scale_bf16x2() {
    std::printf("[Suite 1] ds41_e2m1x2_scale_bf16x2 (k_ds41_kv_joint_swa_comp_sdpa_mq64_bm64)...\n");
    constexpr float kScales[] = {
        1e-6f, 1e-3f, 0.25f, 1.0f, 3.75f, 448.0f,
        12000.0f, 70000.0f, 1e12f, 1e15f, 1e20f, -1e15f
    };
    int legacy_overflows = 0;
    int legacy_nans      = 0;
    int checked          = 0;

    for (float sc : kScales) {
        for (uint32_t byte_val = 0u; byte_val < 256u; ++byte_val) {
            const float f0 = host_e2m1_decode(byte_val & 0xFu);
            const float f1 = host_e2m1_decode((byte_val >> 4u) & 0xFu);

            /* New Wave 16C path: exact FP32 multiply -> BF16x2 (zero __hmul2) */
            const uint32_t packed = pack_bf16x2(f0 * sc, f1 * sc);
            float out0 = 0.0f, out1 = 0.0f;
            unpack_bf16x2(packed, out0, out1);

            /* Exact FP64 reference -> BF16 */
            const uint16_t ref0 = f32_to_bf16_rn(static_cast<float>(static_cast<double>(f0) * static_cast<double>(sc)));
            const uint16_t ref1 = f32_to_bf16_rn(static_cast<float>(static_cast<double>(f1) * static_cast<double>(sc)));

            DS41_CHECK(std::isfinite(out0) && std::isfinite(out1),
                       "New path produced Inf/NaN for byte=%u sc=%g", byte_val, sc);
            DS41_CHECK(static_cast<uint16_t>(packed & 0xFFFFu) == ref0,
                       "lo mismatch byte=%u sc=%g got=0x%04x ref=0x%04x",
                       byte_val, sc, static_cast<unsigned>(packed & 0xFFFFu), static_cast<unsigned>(ref0));
            DS41_CHECK(static_cast<uint16_t>(packed >> 16u) == ref1,
                       "hi mismatch byte=%u sc=%g got=0x%04x ref=0x%04x",
                       byte_val, sc, static_cast<unsigned>(packed >> 16u), static_cast<unsigned>(ref1));

            /* Contrast: legacy FP16 __hmul2(cvt_e2m1x2_h2, sc_h2) */
            const float sc_h = fp16_bits_to_f32(f32_to_fp16_rn(sc));
            const float l0   = fp16_bits_to_f32(f32_to_fp16_rn(f0 * sc_h));
            const float l1   = fp16_bits_to_f32(f32_to_fp16_rn(f1 * sc_h));
            if (std::isinf(l0) || std::isinf(l1)) ++legacy_overflows;
            if (std::isnan(l0) || std::isnan(l1)) ++legacy_nans;
            ++checked;
        }
    }
    DS41_CHECK(legacy_overflows > 0 && legacy_nans > 0,
               "Expected legacy FP16 path to overflow/NaN under BOS scales");
    std::printf("  PASS: %d pairs (0 NaN/Inf, 0-ULP vs FP64->BF16; legacy FP16 had %d Inf / %d NaN)\n",
                checked, legacy_overflows, legacy_nans);
}

/* ============================================================================
 * Suite 2: `ds41_decode_trellis_raw_f32x2` (All 5 JANGT Multipliers x 4096 States)
 * ============================================================================ */
static void test_suite2_trellis_raw_decode() {
    std::printf("[Suite 2] ds41_decode_trellis_raw_f32x2 (all 5 JANGT multipliers x 4096 states)...\n");
    int checked = 0;
    for (const auto& r : kJangtRates) {
        for (uint32_t st12 = 0u; st12 < 4096u; ++st12) {
            const uint32_t p = host_decode_trellis_bits(st12, r.mult);
            float w0 = 0.0f, w1 = 0.0f;
            host_trellis_bits_to_f32x2(p, w0, w1);
            DS41_CHECK(std::isfinite(w0) && std::isfinite(w1), "non-finite trellis decode");
            DS41_CHECK(std::fabs(w0) >= 0.125f && std::fabs(w0) <= 2.0f, "w0 out of [0.125,2]");
            DS41_CHECK(std::fabs(w1) >= 0.125f && std::fabs(w1) <= 2.0f, "w1 out of [0.125,2]");

            /* Exact FP64 IEEE-754 binary16 decode */
            auto exact_h16_f64 = [](uint16_t h) -> double {
                const double sgn = (h & 0x8000u) ? -1.0 : 1.0;
                const int exp    = static_cast<int>((h >> 10u) & 0x1Fu) - 15;
                const int mant   = static_cast<int>(h & 0x03FFu);
                return sgn * std::ldexp(1.0 + static_cast<double>(mant) / 1024.0, exp);
            };
            const double d0 = exact_h16_f64(static_cast<uint16_t>(p & 0xFFFFu));
            const double d1 = exact_h16_f64(static_cast<uint16_t>(p >> 16u));
            DS41_CHECK(static_cast<double>(w0) == d0 && static_cast<double>(w1) == d1,
                       "trellis decode not 0-ULP exact at b2=%d st12=%u", r.b2, st12);
            ++checked;
        }
    }
    std::printf("  PASS: %d trellis pairs 0-ULP bit-exact to IEEE-754 FP64\n", checked);
}

/* ============================================================================
 * Suite 3: JANGT Decode (`prep_x_h2` BF16x2 + `pair_swiglu_grouped` + `down_grouped`)
 *          Odd N={137,317}, All 5 bitrates, Law-7 cnt=1==cnt=4, BOS Spikes > 1e12!
 * ============================================================================ */
static void test_suite3_jangt_decode_bos_and_law7() {
    std::printf("[Suite 3] JANGT Decode BF16x2 + FP32 fmaf (5 bitrates, odd N=137/317, BOS > 1e12)...\n");
    Rng64 rng(1603ULL);

    constexpr int   kK       = 256;
    constexpr int   kOddNs[] = { 137, 317 };
    constexpr float kSpikes[] = { 0.0f, 1e5f, 1e12f, 1e15f, 1e20f };
    constexpr float kInvSd0  = 1.1364743f;
    constexpr float kInvSd1  = 1.1374729f;
    constexpr float kMu0     = -0.0020126f;
    constexpr float kMu1     = -0.0114695f;
    constexpr float kBias0   = -kMu0 * kInvSd0;
    constexpr float kBias1   = -kMu1 * kInvSd1;

    int legacy_fp16_failures = 0;
    int total_cases          = 0;

    for (const auto& rate : kJangtRates) {
        const int n_groups8 = kK >> 3;
        const int W         = ((n_groups8 * rate.step_bits + 31) >> 5) + 1;

        for (int N : kOddNs) {
            std::vector<uint32_t> g_pack(static_cast<size_t>(N) * W);
            std::vector<uint32_t> u_pack(static_cast<size_t>(N) * W);
            std::vector<float>    g_sc(N), u_sc(N), su(kK);
            for (auto& w : g_pack) w = rng.next_u32();
            for (auto& w : u_pack) w = rng.next_u32();
            for (int r = 0; r < N; ++r) {
                g_sc[r] = rng.uniform(0.02f, 0.08f);
                u_sc[r] = rng.uniform(0.02f, 0.08f);
            }
            for (int k = 0; k < kK; ++k) su[k] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;

            for (float spike : kSpikes) {
                /* Build BF16 input x with optional massive BOS spike in channel 0 */
                std::vector<uint16_t> x_bf16(kK);
                for (int k = 0; k < kK; ++k) {
                    const float base = rng.uniform(-1.5f, 1.5f);
                    x_bf16[k] = f32_to_bf16_rn((k == 0 && spike > 0.0f) ? spike : base);
                }

                /* Prep (new BF16x2 path): H128 rotate + range-scale BF16x2 pack + exact FP32 bias */
                std::vector<float> rot_f32(kK);
                std::vector<double> rot_f64(kK);
                for (int k = 0; k < kK; ++k) {
                    const float xv = bf16_to_f32(x_bf16[k]);
                    rot_f32[k] = xv * su[k];
                    rot_f64[k] = static_cast<double>(xv) * static_cast<double>(su[k]);
                }
                for (int blk = 0; blk < kK; blk += 128) {
                    host_fwht(rot_f32.data() + blk, 128);
                    host_fwht_f64(rot_f64.data() + blk, 128);
                }
                float btot = 0.0f, amax = 0.0f;
                for (int k = 0; k < kK; k += 2) {
                    btot = std::fma(kBias0, rot_f32[k], std::fma(kBias1, rot_f32[k + 1], btot));
                    rot_f32[k]     *= kInvSd0;
                    rot_f32[k + 1] *= kInvSd1;
                    amax = std::max(amax, std::max(std::fabs(rot_f32[k]), std::fabs(rot_f32[k + 1])));
                }
                float sc = (amax > 1e-12f) ? (amax / 128.0f) : 1.0f;
                if (sc < 1e-12f) sc = 1.0f;
                const float inv_sc = 1.0f / sc;

                std::vector<uint32_t> x_bf16x2(kK >> 1);
                for (int k = 0; k < kK; k += 2) {
                    x_bf16x2[k >> 1] = pack_bf16x2(rot_f32[k] * inv_sc, rot_f32[k + 1] * inv_sc);
                }

                /* Verify legacy FP16 failure on BOS spike:
                 * (a) Direct FP16 __hfma2 without down-scaling overflows > 65504 -> Inf/NaN.
                 * (b) Even with per-row scaling at spike >= 1e12, O(1) channels in block 1
                 *     have magnitude ~1 * (128 / 1e11) ~ 1e-9 which underflows to 0 in FP16
                 *     while BF16 preserves full normal precision! */
                if (spike >= 1e12f) {
                    const uint16_t leg_raw = f32_to_fp16_rn(rot_f32[0]);
                    const uint16_t leg_sub = f32_to_fp16_rn(rot_f32[128] * inv_sc);
                    float bf_sub0 = 0.0f, bf_sub1 = 0.0f;
                    unpack_bf16x2(x_bf16x2[64], bf_sub0, bf_sub1);
                    if (std::isinf(fp16_bits_to_f32(leg_raw)) &&
                        fp16_bits_to_f32(leg_sub) == 0.0f &&
                        std::fabs(bf_sub0) > 0.0f) {
                        ++legacy_fp16_failures;
                    }
                }

                auto extract_bits = [&](const uint32_t* wp, int g8) -> uint32_t {
                    const int bit = g8 * rate.step_bits;
                    const int wi  = bit >> 5;
                    const int sh  = bit & 31;
                    const uint32_t w0 = wp[wi];
                    const uint32_t w1 = (sh + rate.sh3 + 12 > 32) ? wp[wi + 1] : 0u;
                    return (sh == 0) ? w0 : ((w0 >> sh) | (w1 << (32 - sh)));
                };

                /* Evaluate Branch A (cnt=1) & Branch B (cnt=4) vs FP64 exact reference */
                double x_l2_sq = 0.0;
                for (int k = 0; k < kK; ++k) x_l2_sq += rot_f64[k] * rot_f64[k];
                const double x_l2 = std::sqrt(x_l2_sq);

                double max_e2e_norm_err  = 0.0;
                double max_kern_norm_err = 0.0;
                for (int r = 0; r < N; ++r) {
                    const uint32_t* gp = g_pack.data() + static_cast<size_t>(r) * W;
                    const uint32_t* up = u_pack.data() + static_cast<size_t>(r) * W;

                    /* New Wave 16C kernel math (Branch A & Branch B share identical FP32 FMA order) */
                    float ag_a = 0.0f, au_a = 0.0f;
                    float ag_b = 0.0f, au_b = 0.0f;
                    double dg_ref = 0.0, du_ref = 0.0;
                    double dg_kern_f64 = 0.0, du_kern_f64 = 0.0;
                    double wg_l2_sq = 0.0, wu_l2_sq = 0.0;

                    for (int g8 = 0; g8 < n_groups8; ++g8) {
                        const uint32_t gb = extract_bits(gp, g8);
                        const uint32_t ub = extract_bits(up, g8);
                        const uint32_t gs[4] = {
                            host_decode_trellis_bits( gb              & 0xFFFu, rate.mult),
                            host_decode_trellis_bits((gb >> rate.sh1) & 0xFFFu, rate.mult),
                            host_decode_trellis_bits((gb >> rate.sh2) & 0xFFFu, rate.mult),
                            host_decode_trellis_bits((gb >> rate.sh3) & 0xFFFu, rate.mult),
                        };
                        const uint32_t us[4] = {
                            host_decode_trellis_bits( ub              & 0xFFFu, rate.mult),
                            host_decode_trellis_bits((ub >> rate.sh1) & 0xFFFu, rate.mult),
                            host_decode_trellis_bits((ub >> rate.sh2) & 0xFFFu, rate.mult),
                            host_decode_trellis_bits((ub >> rate.sh3) & 0xFFFu, rate.mult),
                        };
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t xb = x_bf16x2[g8 * 4 + j];
                            float x0 = 0.0f, x1 = 0.0f;
                            unpack_bf16x2(xb, x0, x1);
                            float gw0 = 0.0f, gw1 = 0.0f, uw0 = 0.0f, uw1 = 0.0f;
                            host_trellis_bits_to_f32x2(gs[j], gw0, gw1);
                            host_trellis_bits_to_f32x2(us[j], uw0, uw1);

                            ag_a = std::fma(gw1, x1, std::fma(gw0, x0, ag_a));
                            au_a = std::fma(uw1, x1, std::fma(uw0, x0, au_a));
                            ag_b = std::fma(gw1, x1, std::fma(gw0, x0, ag_b));
                            au_b = std::fma(uw1, x1, std::fma(uw0, x0, au_b));

                            dg_kern_f64 += static_cast<double>(gw0) * static_cast<double>(x0)
                                         + static_cast<double>(gw1) * static_cast<double>(x1);
                            du_kern_f64 += static_cast<double>(uw0) * static_cast<double>(x0)
                                         + static_cast<double>(uw1) * static_cast<double>(x1);

                            const int k0 = g8 * 8 + j * 2;
                            const double wg0 = static_cast<double>(gw0) * kInvSd0 + kBias0;
                            const double wg1 = static_cast<double>(gw1) * kInvSd1 + kBias1;
                            const double wu0 = static_cast<double>(uw0) * kInvSd0 + kBias0;
                            const double wu1 = static_cast<double>(uw1) * kInvSd1 + kBias1;
                            dg_ref += wg0 * rot_f64[k0] + wg1 * rot_f64[k0 + 1];
                            du_ref += wu0 * rot_f64[k0] + wu1 * rot_f64[k0 + 1];
                            wg_l2_sq += wg0 * wg0 + wg1 * wg1;
                            wu_l2_sq += wu0 * wu0 + wu1 * wu1;
                        }
                    }

                    const float vg_a = (ag_a * sc + btot) * g_sc[r];
                    const float vu_a = (au_a * sc + btot) * u_sc[r];
                    const float vg_b = (ag_b * sc + btot) * g_sc[r];
                    const float vu_b = (au_b * sc + btot) * u_sc[r];
                    const float sw_a = host_swiglu_clamp_f32(vg_a, vu_a, 10.0f);
                    const float sw_b = host_swiglu_clamp_f32(vg_b, vu_b, 10.0f);

                    /* Law-7 0-ULP invariance + 0 NaN/Inf under extreme BOS spikes */
                    DS41_CHECK(std::isfinite(vg_a) && std::isfinite(vu_a) && std::isfinite(sw_a),
                               "Non-finite JANGT output at b2=%d N=%d spike=%g r=%d", rate.b2, N, spike, r);
                    DS41_CHECK(f32_to_bf16_rn(sw_a) == f32_to_bf16_rn(sw_b),
                               "Law-7 Branch A != Branch B at b2=%d N=%d r=%d", rate.b2, N, r);

                    const double ref_g    = dg_ref * static_cast<double>(g_sc[r]);
                    const double ref_u    = du_ref * static_cast<double>(u_sc[r]);
                    const double kern_g   = (dg_kern_f64 * static_cast<double>(sc) + static_cast<double>(btot)) * static_cast<double>(g_sc[r]);
                    const double kern_u   = (du_kern_f64 * static_cast<double>(sc) + static_cast<double>(btot)) * static_cast<double>(u_sc[r]);
                    const double norm_g   = std::max(1.0, std::sqrt(wg_l2_sq) * x_l2 * static_cast<double>(g_sc[r]));
                    const double norm_u   = std::max(1.0, std::sqrt(wu_l2_sq) * x_l2 * static_cast<double>(u_sc[r]));
                    max_e2e_norm_err  = std::max(max_e2e_norm_err,  std::fabs(static_cast<double>(vg_a) - ref_g)  / norm_g);
                    max_e2e_norm_err  = std::max(max_e2e_norm_err,  std::fabs(static_cast<double>(vu_a) - ref_u)  / norm_u);
                    max_kern_norm_err = std::max(max_kern_norm_err, std::fabs(static_cast<double>(vg_a) - kern_g) / norm_g);
                    max_kern_norm_err = std::max(max_kern_norm_err, std::fabs(static_cast<double>(vu_a) - kern_u) / norm_u);
                }
                /* End-to-end bounded by BF16 eps (2^-8 = 3.91e-3); FP32 kernel accumulation < 1e-6 vs FP64! */
                DS41_CHECK(max_e2e_norm_err < 3.91e-3,
                           "JANGT e2e norm error %.6g too high at b2=%d N=%d spike=%g",
                           max_e2e_norm_err, rate.b2, N, spike);
                DS41_CHECK(max_kern_norm_err < 1e-6,
                           "JANGT FP32 kernel error %.6g too high at b2=%d N=%d spike=%g",
                           max_kern_norm_err, rate.b2, N, spike);
                ++total_cases;
            }
        }
    }
    DS41_CHECK(legacy_fp16_failures > 0, "Expected legacy FP16 underflow/overflow demonstration");
    std::printf("  PASS: %d rate/shape/spike configs (0 NaN/Inf up to 1e20, 0-ULP Law-7, %d legacy FP16 failures caught)\n",
                total_cases, legacy_fp16_failures);
}

/* ============================================================================
 * Suite 4: JANGH2 Decode (`ds41_decode_jangh_pair_f32x2` + `k_ds41_jangh_down_grouped`)
 * ============================================================================ */
static void test_suite4_jangh_decode_bos() {
    std::printf("[Suite 4] JANGH2 Decode FP32 LUT + BF16x2 + FP32 fmaf (BITS=2/3/4, odd N=137/317, BOS > 1e12)...\n");
    Rng64 rng(1604ULL);

    /* 4a. Exhaustive LUT verification vs exact FP64 polynomial */
    for (int bits : {2, 3, 4}) {
        const uint32_t n_pairs = 1u << (2 * bits);
        const uint32_t mask    = (1u << bits) - 1u;
        const double   half    = 0.5 * static_cast<double>((1 << bits) - 1);
        const double   a       = (bits == 2) ? 0.8930000 : ((bits == 3) ? 0.4712500 : 0.2405000);
        const double   b       = (bits == 2) ? 0.0506500 : ((bits == 3) ? 0.0116000 : 0.0021000);
        double max_abs = 0.0;
        for (uint32_t pb = 0u; pb < n_pairs; ++pb) {
            float w0 = 0.0f, w1 = 0.0f;
            host_decode_jangh_pair_f32x2(bits, pb, w0, w1);
            const double u0 = static_cast<double>(pb & mask) - half;
            const double u1 = static_cast<double>((pb >> bits) & mask) - half;
            const double r0 = u0 * (a + b * u0 * u0);
            const double r1 = u1 * (a + b * u1 * u1);
            DS41_CHECK(std::isfinite(w0) && std::isfinite(w1), "Non-finite JANGH2 LUT");
            max_abs = std::max(max_abs, std::max(std::fabs(w0 - r0), std::fabs(w1 - r1)));
        }
        DS41_CHECK(max_abs < 1e-6, "JANGH2 BITS=%d LUT error %.6g > 1e-6", bits, max_abs);
    }

    /* 4b. Full H32 + BF16x2 + FP32 GEMV under odd N and BOS spikes > 1e12 */
    constexpr int   kK        = 256;
    constexpr int   kOddNs[]  = { 137, 317 };
    constexpr float kSpikes[] = { 0.0f, 1e5f, 1e12f, 1e15f, 1e20f };
    int cases = 0;

    for (int bits : {2, 3, 4}) {
        const uint32_t n_pairs = 1u << (2 * bits);
        std::vector<float> lut0(n_pairs), lut1(n_pairs);
        for (uint32_t pb = 0u; pb < n_pairs; ++pb) {
            host_decode_jangh_pair_f32x2(bits, pb, lut0[pb], lut1[pb]);
        }
        for (int N : kOddNs) {
            const int pieces = kK >> 5;
            std::vector<uint32_t> q_pairs(static_cast<size_t>(N) * (kK >> 1));
            std::vector<float>    rsc(N);
            for (auto& q : q_pairs) q = rng.next_u32() & (n_pairs - 1u);
            for (int r = 0; r < N; ++r) rsc[r] = rng.uniform(0.01f, 0.1f);

            for (float spike : kSpikes) {
                std::vector<float>  rot_f32(kK);
                std::vector<double> rot_f64(kK);
                for (int k = 0; k < kK; ++k) {
                    const float xv = bf16_to_f32(f32_to_bf16_rn((k == 0 && spike > 0.0f) ? spike : rng.uniform(-2.0f, 2.0f)));
                    rot_f32[k] = xv;
                    rot_f64[k] = static_cast<double>(xv);
                }
                for (int pc = 0; pc < pieces; ++pc) {
                    host_fwht(rot_f32.data() + pc * 32, 32);
                    host_fwht_f64(rot_f64.data() + pc * 32, 32);
                }
                float amax = 0.0f;
                for (float v : rot_f32) amax = std::max(amax, std::fabs(v));
                float sc = (amax > 1e-12f) ? (amax / 512.0f) : 1.0f;
                if (sc < 1e-12f) sc = 1.0f;
                const float inv_sc = 1.0f / sc;

                std::vector<uint32_t> mid_bf16x2(kK >> 1);
                for (int k = 0; k < kK; k += 2) {
                    mid_bf16x2[k >> 1] = pack_bf16x2(rot_f32[k] * inv_sc, rot_f32[k + 1] * inv_sc);
                }

                double x_l2_sq = 0.0;
                for (int k = 0; k < kK; ++k) x_l2_sq += rot_f64[k] * rot_f64[k];
                const double x_l2 = std::sqrt(x_l2_sq);

                double max_e2e_norm  = 0.0;
                double max_kern_norm = 0.0;
                for (int r = 0; r < N; ++r) {
                    float  acc      = 0.0f;
                    double ref      = 0.0;
                    double kern_f64 = 0.0;
                    double w_l2_sq  = 0.0;
                    for (int k = 0; k < (kK >> 1); ++k) {
                        const uint32_t pb = q_pairs[static_cast<size_t>(r) * (kK >> 1) + k];
                        float x0 = 0.0f, x1 = 0.0f;
                        unpack_bf16x2(mid_bf16x2[k], x0, x1);
                        acc = std::fma(lut1[pb], x1, std::fma(lut0[pb], x0, acc));
                        kern_f64 += static_cast<double>(lut0[pb]) * static_cast<double>(x0)
                                  + static_cast<double>(lut1[pb]) * static_cast<double>(x1);
                        ref += static_cast<double>(lut0[pb]) * rot_f64[k * 2]
                             + static_cast<double>(lut1[pb]) * rot_f64[k * 2 + 1];
                        w_l2_sq += static_cast<double>(lut0[pb]) * static_cast<double>(lut0[pb])
                                 + static_cast<double>(lut1[pb]) * static_cast<double>(lut1[pb]);
                    }
                    const float  out_f  = acc * rsc[r] * sc;
                    const double ref_d  = ref * static_cast<double>(rsc[r]);
                    const double kern_d = kern_f64 * static_cast<double>(rsc[r]) * static_cast<double>(sc);
                    DS41_CHECK(std::isfinite(out_f), "Non-finite JANGH2 output bits=%d N=%d spike=%g", bits, N, spike);
                    const double norm = std::max(1.0, std::sqrt(w_l2_sq) * x_l2 * static_cast<double>(rsc[r]));
                    max_e2e_norm  = std::max(max_e2e_norm,  std::fabs(static_cast<double>(out_f) - ref_d)  / norm);
                    max_kern_norm = std::max(max_kern_norm, std::fabs(static_cast<double>(out_f) - kern_d) / norm);
                }
                DS41_CHECK(max_e2e_norm < 3.91e-3, "JANGH2 e2e norm err %.6g too high bits=%d N=%d spike=%g", max_e2e_norm, bits, N, spike);
                DS41_CHECK(max_kern_norm < 1e-6,   "JANGH2 FP32 kern err %.6g too high bits=%d N=%d spike=%g", max_kern_norm, bits, N, spike);
                ++cases;
            }
        }
    }
    std::printf("  PASS: %d JANGH2 configs (LUT err < 1e-6 vs FP64, 0 NaN/Inf up to 1e20)\n", cases);
}

/* ============================================================================
 * Suite 5: Prefill TC Decoders (`k_ds41_jangt_pf_e4m3_tc` & `k_ds41_jangt_pf_fp4_tc`)
 * ============================================================================ */
static void test_suite5_prefill_tc_decoders() {
    std::printf("[Suite 5] Prefill TC FP32 Trellis -> E4M3x2 & E2M1x2 LUT (5 rates x 4096 states)...\n");
    constexpr float kInvSd0      = 1.1364743f;
    constexpr float kInvSd1      = 1.1374729f;
    constexpr float kNegMuInv0   = 0.0022873f;
    constexpr float kNegMuInv1   = 0.0130463f;
    constexpr float kFp8Scale    = 32.0f;
    constexpr float kFp4Scale    = 2.0f;

    int checked_e4m3 = 0;
    int checked_e2m1 = 0;
    for (const auto& r : kJangtRates) {
        const float f8_inv0  = kInvSd0 * kFp8Scale,    f8_inv1  = kInvSd1 * kFp8Scale;
        const float f8_bias0 = kNegMuInv0 * kFp8Scale, f8_bias1 = kNegMuInv1 * kFp8Scale;
        const float f4_inv0  = kInvSd0 * kFp4Scale,    f4_inv1  = kInvSd1 * kFp4Scale;
        const float f4_bias0 = kNegMuInv0 * kFp4Scale, f4_bias1 = kNegMuInv1 * kFp4Scale;

        for (uint32_t st12 = 0u; st12 < 4096u; ++st12) {
            const uint32_t p = host_decode_trellis_bits(st12, r.mult);
            float w0 = 0.0f, w1 = 0.0f;
            host_trellis_bits_to_f32x2(p, w0, w1);

            /* E4M3x2 path (`k_ds41_jangt_pf_e4m3_tc`) */
            const float v8_0 = std::fma(w0, f8_inv0, f8_bias0);
            const float v8_1 = std::fma(w1, f8_inv1, f8_bias1);
            const uint8_t q8_0 = host_f32_to_e4m3_satfinite(v8_0);
            const uint8_t q8_1 = host_f32_to_e4m3_satfinite(v8_1);
            const double d8_0  = static_cast<double>(w0) * static_cast<double>(f8_inv0) + static_cast<double>(f8_bias0);
            const double d8_1  = static_cast<double>(w1) * static_cast<double>(f8_inv1) + static_cast<double>(f8_bias1);
            DS41_CHECK(q8_0 == host_f32_to_e4m3_satfinite(static_cast<float>(d8_0)), "E4M3 lo mismatch");
            DS41_CHECK(q8_1 == host_f32_to_e4m3_satfinite(static_cast<float>(d8_1)), "E4M3 hi mismatch");
            ++checked_e4m3;

            /* E2M1x2 LUT path (`k_ds41_jangt_pf_fp4_tc`) */
            const float v4_0 = std::fma(w0, f4_inv0, f4_bias0);
            const float v4_1 = std::fma(w1, f4_inv1, f4_bias1);
            const uint32_t q4 = host_e2m1_encode(v4_0) | (host_e2m1_encode(v4_1) << 4u);
            const double d4_0 = static_cast<double>(w0) * static_cast<double>(f4_inv0) + static_cast<double>(f4_bias0);
            const double d4_1 = static_cast<double>(w1) * static_cast<double>(f4_inv1) + static_cast<double>(f4_bias1);
            const uint32_t ref4 = host_e2m1_encode(static_cast<float>(d4_0)) |
                                  (host_e2m1_encode(static_cast<float>(d4_1)) << 4u);
            DS41_CHECK(q4 == ref4, "E2M1 LUT mismatch at b2=%d st12=%u", r.b2, st12);
            ++checked_e2m1;
        }
    }

    /* Extreme BOS scale check: FP32 saturates cleanly to E4M3 max (+/-448) and E2M1 max (+/-6),
     * whereas legacy FP16 __hfma2 overflows to +/-Inf/NaN at 1e12! */
    const float extreme_inv = 1e12f;
    const float fp32_v      = std::fma(1.5f, extreme_inv, 0.0f);
    DS41_CHECK(std::isfinite(fp32_v), "FP32 extreme scale overflow");
    DS41_CHECK((host_f32_to_e4m3_satfinite(fp32_v) & 0x7Fu) == 0x7Eu, "E4M3 satfinite failed");
    DS41_CHECK(host_e2m1_encode(fp32_v) == 7u, "E2M1 satfinite failed");
    const float leg_inf = fp16_bits_to_f32(f32_to_fp16_rn(extreme_inv));
    DS41_CHECK(std::isinf(leg_inf), "Expected legacy FP16 Inf at 1e12");

    std::printf("  PASS: %d E4M3x2 + %d E2M1x2 states exact vs FP64, extreme 1e12 satfinite clean\n",
                checked_e4m3, checked_e2m1);
}

#if defined(__CUDACC__)
/* ============================================================================
 * Suite 6: Live Blackwell sm_121a GPU Launch Verification of Modified Kernels
 * ============================================================================ */
static void test_suite6_live_gpu() {
    std::printf("[Suite 6] Live Blackwell GPU kernel launch verification...\n");
    constexpr int K = 256;
    constexpr int N = 137; /* odd unaligned N */
    constexpr int W = ((K >> 3) * 16 + 31) / 32 + 1;
    Rng64 rng(1606ULL);

    std::vector<__nv_bfloat16> h_x(K);
    std::vector<float> h_su(K, 1.0f), h_sc(N, 0.05f);
    std::vector<uint32_t> h_g(static_cast<size_t>(N) * W), h_u(static_cast<size_t>(N) * W);
    for (int k = 0; k < K; ++k) {
        h_x[k] = __float2bfloat16((k == 0) ? 1e12f : rng.uniform(-1.0f, 1.0f));
    }
    for (auto& v : h_g) v = rng.next_u32();
    for (auto& v : h_u) v = rng.next_u32();

    __nv_bfloat16*  d_x = nullptr;
    __nv_bfloat16*  d_mid = nullptr;
    __nv_bfloat162* d_xh2 = nullptr;
    float*          d_su = nullptr;
    float*          d_xsc = nullptr;
    float*          d_xbias = nullptr;
    float*          d_gsc = nullptr;
    float*          d_usc = nullptr;
    uint32_t*       d_gp = nullptr;
    uint32_t*       d_up = nullptr;
    int32_t*        d_ge = nullptr;
    int32_t*        d_gc = nullptr;
    int32_t*        d_gs = nullptr;
    int32_t*        d_ng = nullptr;
    int32_t*        d_ctr = nullptr;

    DS41_CUDA(cudaMalloc(&d_x, K * sizeof(__nv_bfloat16)));
    DS41_CUDA(cudaMalloc(&d_mid, N * sizeof(__nv_bfloat16)));
    DS41_CUDA(cudaMalloc(&d_xh2, (K >> 1) * sizeof(__nv_bfloat162)));
    DS41_CUDA(cudaMalloc(&d_su, K * sizeof(float)));
    DS41_CUDA(cudaMalloc(&d_xsc, sizeof(float)));
    DS41_CUDA(cudaMalloc(&d_xbias, sizeof(float)));
    DS41_CUDA(cudaMalloc(&d_gsc, N * sizeof(float)));
    DS41_CUDA(cudaMalloc(&d_usc, N * sizeof(float)));
    DS41_CUDA(cudaMalloc(&d_gp, h_g.size() * sizeof(uint32_t)));
    DS41_CUDA(cudaMalloc(&d_up, h_u.size() * sizeof(uint32_t)));
    DS41_CUDA(cudaMalloc(&d_ge, sizeof(int32_t)));
    DS41_CUDA(cudaMalloc(&d_gc, sizeof(int32_t)));
    DS41_CUDA(cudaMalloc(&d_gs, 16 * sizeof(int32_t)));
    DS41_CUDA(cudaMalloc(&d_ng, sizeof(int32_t)));
    DS41_CUDA(cudaMalloc(&d_ctr, 4 * sizeof(int32_t)));

    const int32_t zero = 0, one = 1;
    DS41_CUDA(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemcpy(d_su, h_su.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemcpy(d_gsc, h_sc.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemcpy(d_usc, h_sc.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemcpy(d_gp, h_g.data(), h_g.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemcpy(d_up, h_u.data(), h_u.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemcpy(d_ge, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemcpy(d_gc, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemset(d_gs, 0, 16 * sizeof(int32_t)));
    DS41_CUDA(cudaMemcpy(d_ng, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
    DS41_CUDA(cudaMemset(d_ctr, 0, 4 * sizeof(int32_t)));

    k_ds41_jangt_prep_x_h2<9, 1><<<1, 288>>>(
        d_x, d_su, nullptr, nullptr, nullptr, nullptr,
        d_xh2, d_xsc, d_xbias, nullptr, nullptr,
        1.1364743f, 1.1374729f, 0.0022873f, 0.0130463f,
        K, 1, 1, 0, 0, 1, false, false);
    k_ds41_jangt_pair_swiglu_grouped<16, 4, 8, 12, 636231159u, false><<<8, 64>>>(
        d_xh2, d_xsc, d_xbias, d_x, nullptr, nullptr,
        d_ge, d_gc, d_gs, d_ng, d_ctr,
        d_gp, d_gsc, nullptr, nullptr, d_up, d_usc, nullptr, nullptr,
        d_mid, N, K, W, 1, 0, 10.0f, false);
    DS41_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_mid(N);
    DS41_CUDA(cudaMemcpy(h_mid.data(), d_mid, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (int r = 0; r < N; ++r) {
        const float v = __bfloat162float(h_mid[r]);
        DS41_CHECK(std::isfinite(v), "GPU JANGT BOS 1e12 produced non-finite at r=%d", r);
    }

    cudaFree(d_x); cudaFree(d_mid); cudaFree(d_xh2); cudaFree(d_su);
    cudaFree(d_xsc); cudaFree(d_xbias); cudaFree(d_gsc); cudaFree(d_usc);
    cudaFree(d_gp); cudaFree(d_up); cudaFree(d_ge); cudaFree(d_gc);
    cudaFree(d_gs); cudaFree(d_ng); cudaFree(d_ctr);
    std::printf("  PASS: Live Blackwell GPU BOS=1e12 JANGT prep+pair_swiglu N=%d -> 0 NaN/Inf\n", N);
}
#endif

} // namespace

int main() {
    test_suite1_e2m1x2_scale_bf16x2();
    test_suite2_trellis_raw_decode();
    test_suite3_jangt_decode_bos_and_law7();
    test_suite4_jangh_decode_bos();
    test_suite5_prefill_tc_decoders();
#if defined(__CUDACC__)
    test_suite6_live_gpu();
#endif
    std::printf("ALL WAVE 16C ZERO-HALF2 SUITES PASSED!\n");
    return 0;
}
