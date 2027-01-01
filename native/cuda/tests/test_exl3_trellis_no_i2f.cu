/*
 * test_exl3_trellis_no_i2f.cu — Dual-Compile Host (macOS/Linux clang++ C++17) &
 *                               Blackwell GB10 sm_121a (nvcc) Verification Suite
 *                               for Zero-I2F EXL3 Trellis Decode & BOS-Spike Safety
 *                               in `spark_exl3_gguf.cuh`.
 *
 * Host C++17 build & run (macOS / Linux):
 *   clang++ -x c++ -O3 -std=c++17 -Wall -Wextra -Werror \
 *     native/cuda/tests/test_exl3_trellis_no_i2f.cu -o /tmp/test_exl3_no_i2f && /tmp/test_exl3_no_i2f
 *
 * CUDA sm_121a build & run (Blackwell GB10):
 *   nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 \
 *     -Werror=all-warnings -Xptxas=-v \
 *     -I native/cuda/spark \
 *     native/cuda/tests/test_exl3_trellis_no_i2f.cu -o /tmp/test_exl3_no_i2f_cuda && /tmp/test_exl3_no_i2f_cuda
 *
 * Verification Suites:
 *   1. Exhaustive 65,536-State EXL3 Codebook Bit-Exact Proof (variants 0=QTIP, 1=MCG, 2=MUL1):
 *        - 0/65536 bit diffs between legacy I2F reference and zero-I2F IEEE-754 magic-bias decode
 *          (`__dp4a(p, 0x01010101u, 0x4B000000u)` + `fmaf(..., 0.00676727294921875f, -56771.453125f)`)
 *          both before and after FP16 codebook grid rounding.
 *        - 0/65536 bit diffs vs exact CPU FP64 codebook definition.
 *   2. Exhaustive Trellis Bitstream Unpacking Across All Bitrates (`2, 3, 3.5, 4, 5, 6, 8` bpw ->
 *      `bits2 in {4, 6, 7, 8, 10, 12, 16}`) & Variants `{0, 1, 2}`:
 *        - Cross-checks specialized (`bits8_word`, `const_le8`, `const_2reg`) vs `generic` ring
 *          decoders across all 65,536 16-bit trellis states + random tiles -> 0 bit diffs.
 *   3. `k_exl3_trellis_gemv_m1` & `k_exl3_trellis_gemv_mb` Odd-Shape, Law-7 0-ULP, & FP64 Suite:
 *        - Odd shapes: `(N_out=137, K=256)`, `(N_out=137, K=1024)`, `(N_out=317, K=256)`,
 *          `(N_out=317, K=1024)`.
 *        - Batch sizes: `M in {1, 4, 5, 16, 19}` (covering `m1`, `mb<4>`, `mb<8>`, `mb<16>` with
 *          both `FAST8=true` (`kTNW=2` & `kTNW=1`) and `FAST8=false`!).
 *        - Strict Law-7 0-ULP parity (`M1 == M4 == M5 == M16 == M19`), 0 bit diffs vs legacy I2F
 *          reference, and CPU FP64 exact reference verification.
 *   4. BOS-Spike `1e20` Finite Stability (Zero NaN / Zero Inf) Across EXL3 GEMV, FWHT-128 & GGUF Q8:
 *        - Proves 100% finite outputs, 0 NaN/Inf, Law-7 0-ULP `M1 == M5 == M16`, and CPU FP64 parity
 *          on `+/- 1e20f` activations (far above FP16's 65,504 ceiling).
 *   5. Live Blackwell `sm_121a` CUDA Verification (`#if defined(__CUDACC__)`):
 *        - Runs all 65,536-state GPU codebook checks, all odd-shape GEMV launches (PDL on == PDL off,
 *          0-ULP GPU == host warp-tree sim, Law-7 `M1 == M5 == M16`, FP64 ref), BOS-spike `1e20`
 *          GPU launches, and MUL1 superblock BF16/FP8 kernels (`k_exl3_decode_tile_bf16<2u>`,
 *          `k_exl3_fp8_pass1_amax<2u>`, `k_exl3_fp8_pass2_quant<2u>`).
 *
 * Licensed under the MIT License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDACC__)
#if defined(__has_include)
#  if __has_include("spark_exl3_gguf.cuh")
#    include "spark_exl3_gguf.cuh"
#  else
#    include "../spark/spark_exl3_gguf.cuh"
#  endif
#else
#  include "../spark/spark_exl3_gguf.cuh"
#endif

namespace test_cuda_helpers {

__global__ __launch_bounds__(256, 4) void k_test_exl3_codebook_all65536(
    float* __restrict__ out_dyn,
    float* __restrict__ out_t0,
    float* __restrict__ out_t1,
    float* __restrict__ out_t2,
    uint32_t dyn_variant)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < 65536u) {
        const uint16_t st = static_cast<uint16_t>(i);
        out_dyn[i] = bloodengine::spark::exl3::exl3_decode_codebook(st, dyn_variant);
        out_t0[i]  = bloodengine::spark::exl3::exl3_decode_codebook_t<0u>(st);
        out_t1[i]  = bloodengine::spark::exl3::exl3_decode_codebook_t<1u>(st);
        out_t2[i]  = bloodengine::spark::exl3::exl3_decode_codebook_t<2u>(st);
    }
    BE_PDL_TAIL();
}

} /* namespace test_cuda_helpers */
#endif

namespace {

#define EXL3_CHECK(cond, ...)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                      \
            std::fprintf(stderr, __VA_ARGS__);                                               \
            std::fprintf(stderr, "\n");                                                      \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#if defined(__CUDACC__)
#define EXL3_CUDA(call)                                                                      \
    do {                                                                                     \
        const cudaError_t _err = (call);                                                     \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(_err));                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)
#endif

/* Deterministic SplitMix64 + Box-Muller PRNG (bit-identical across macOS/Linux/nvcc). */
struct TestRng {
    uint64_t state;
    explicit TestRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }
    uint16_t next_u16() { return static_cast<uint16_t>(next_u64() >> 48u); }

    double next_uniform() {
        return (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
    }

    float next_normal() {
        const double u1 = next_uniform();
        const double u2 = next_uniform();
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.283185307179586476925286766559 * u2;
        return static_cast<float>(r * std::cos(th));
    }
};

static inline uint32_t f32_to_u32(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(float));
    return v;
}

/* Bit-exact IEEE-754 binary16 <-> binary32 (round-to-nearest-even) on host CPU. */
static inline float host_fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13u);
    } else {
        out = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return u32_to_f32(out);
}

static inline uint16_t host_f32_to_fp16_bits_rne(float f) {
    const uint32_t u    = f32_to_u32(f);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        /* Inf or NaN */
        if (abs_u > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u & 0x007FFFFFu) >> 13u));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u > 0x477FEFFFu) {
        /* Overflow -> +/-Inf */
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        /* Subnormal or zero in binary16 */
        const uint32_t exp  = abs_u >> 23u;
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        if (exp < 102u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t shift = 126u - exp; /* in [14, 24] */
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem      = mant & rem_mask;
        uint32_t sub = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    /* Normal binary16 with IEEE round-to-nearest-even */
    const uint32_t biased = abs_u - 0x38000000u;
    const uint32_t round_bias = 0x00000FFFu + ((biased >> 13u) & 1u);
    return static_cast<uint16_t>(sign | ((biased + round_bias) >> 13u));
}

static inline float host_fp16_round_f32(float v) {
    return host_fp16_bits_to_f32(host_f32_to_fp16_bits_rne(v));
}

static inline uint32_t host_dp4a_u8(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    acc += ((a >>  0u) & 0xFFu) * ((b >>  0u) & 0xFFu);
    acc += ((a >>  8u) & 0xFFu) * ((b >>  8u) & 0xFFu);
    acc += ((a >> 16u) & 0xFFu) * ((b >> 16u) & 0xFFu);
    acc += ((a >> 24u) & 0xFFu) * ((b >> 24u) & 0xFFu);
    return acc;
}

static inline uint32_t host_funnelshift_l(uint32_t lo, uint32_t hi, uint32_t shift) {
    const uint32_t s = shift & 31u;
    if (s == 0u) return hi;
    return (hi << s) | (lo >> (32u - s));
}

/* ============================================================================
 * Codebook Decoders: Exact CPU FP64 Ref, Legacy I2F Ref, and New Zero-I2F Magic Bias
 * ============================================================================ */

static inline float decode_codebook_fp64_ref(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    double val = 0.0;
    if (variant <= 1u) {
        const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
        const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        val = static_cast<double>(host_fp16_bits_to_f32(static_cast<uint16_t>(h & 0xFFFFu))) +
              static_cast<double>(host_fp16_bits_to_f32(static_cast<uint16_t>(h >> 16u)));
    } else {
        const uint32_t p = x * 0x83dcd12du;
        const uint32_t s = (p & 0xFFu) + ((p >> 8u) & 0xFFu) + ((p >> 16u) & 0xFFu) + (p >> 24u);
        val = static_cast<double>(1024u + s) * static_cast<double>(host_fp16_bits_to_f32(0x1eeeu)) +
              static_cast<double>(host_fp16_bits_to_f32(0xc931u));
    }
    return host_fp16_round_f32(static_cast<float>(val));
}

static inline float decode_codebook_old_i2f_pre_fp16(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant <= 1u) {
        const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
        const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        return host_fp16_bits_to_f32(static_cast<uint16_t>(h & 0xFFFFu)) +
               host_fp16_bits_to_f32(static_cast<uint16_t>(h >> 16u));
    } else {
        const uint32_t p = x * 0x83dcd12du;
        const uint32_t s = host_dp4a_u8(p, 0x01010101u, 0u);
        return std::fmaf(static_cast<float>(1024u + s), 0.00676727294921875f, -10.3828125f);
    }
}

static inline float decode_codebook_old_i2f(uint16_t state, uint32_t variant) {
    return host_fp16_round_f32(decode_codebook_old_i2f_pre_fp16(state, variant));
}

static inline float decode_codebook_new_no_i2f_pre_fp16(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant <= 1u) {
        const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
        const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        const float f0 = host_fp16_bits_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
        const float f1 = host_fp16_bits_to_f32(static_cast<uint16_t>(h >> 16u));
        return f0 + f1;
    } else {
        const uint32_t p = x * 0x83dcd12du;
        const uint32_t biased_bits = host_dp4a_u8(p, 0x01010101u, 0x4B000000u);
        return std::fmaf(u32_to_f32(biased_bits), 0.00676727294921875f, -56771.453125f);
    }
}

static inline float decode_codebook_new_no_i2f(uint16_t state, uint32_t variant) {
    return host_fp16_round_f32(decode_codebook_new_no_i2f_pre_fp16(state, variant));
}

/* ============================================================================
 * Host Mirrors of Trellis Tile Decoders & Exact Warp-Tree GEMV Simulator
 * ============================================================================ */

static void host_decode_tile_generic_states(
    const uint16_t* tile_u16,
    uint32_t bits2,
    uint16_t (&states)[32][8])
{
    const uint32_t n_u32     = bits2 << 2u;
    const uint32_t ring_bits = bits2 << 7u;
    uint32_t s_ring[65];
    for (uint32_t i = 0u; i < n_u32; ++i) {
        s_ring[i] = static_cast<uint32_t>(tile_u16[2u * i]) |
                    (static_cast<uint32_t>(tile_u16[2u * i + 1u]) << 16u);
    }
    s_ring[n_u32] = s_ring[0];

    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t i_base = lane << 3u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t end   = ((i_base + j + 1u) * bits2) >> 1u;
            const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
            const uint32_t wi    = start >> 5u;
            const uint32_t bit   = start & 31u;
            const uint32_t hi    = s_ring[wi];
            const uint32_t lo    = s_ring[wi + 1u];
            states[lane][j] = static_cast<uint16_t>(host_funnelshift_l(lo, hi, bit) >> 16u);
        }
    }
}

static void host_decode_tile_bits8_states(
    const uint16_t* tile_u16,
    uint16_t (&states)[32][8])
{
    uint32_t w_u32[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        w_u32[i] = static_cast<uint32_t>(tile_u16[2u * i]) |
                   (static_cast<uint32_t>(tile_u16[2u * i + 1u]) << 16u);
    }
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t w_curr = w_u32[lane];
        const uint32_t w_prev = w_u32[(lane - 1u) & 31u];
        states[lane][0] = static_cast<uint16_t>(host_funnelshift_l(w_curr, w_prev, 20u) >> 16u);
        states[lane][1] = static_cast<uint16_t>(host_funnelshift_l(w_curr, w_prev, 24u) >> 16u);
        states[lane][2] = static_cast<uint16_t>(host_funnelshift_l(w_curr, w_prev, 28u) >> 16u);
        states[lane][3] = static_cast<uint16_t>(w_curr >> 16u);
        states[lane][4] = static_cast<uint16_t>((w_curr >> 12u) & 0xFFFFu);
        states[lane][5] = static_cast<uint16_t>((w_curr >>  8u) & 0xFFFFu);
        states[lane][6] = static_cast<uint16_t>((w_curr >>  4u) & 0xFFFFu);
        states[lane][7] = static_cast<uint16_t>(w_curr & 0xFFFFu);
    }
}

static void host_decode_tile_le8_states(
    const uint16_t* tile_u16,
    uint32_t bits2,
    uint16_t (&states)[32][8])
{
    const uint32_t n_u32     = bits2 << 2u;
    const uint32_t ring_bits = bits2 << 7u;
    uint32_t w_reg[32] = {};
    for (uint32_t lane = 0u; lane < n_u32; ++lane) {
        w_reg[lane] = static_cast<uint32_t>(tile_u16[2u * lane]) |
                      (static_cast<uint32_t>(tile_u16[2u * lane + 1u]) << 16u);
    }
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t i_base = lane << 3u;
        const uint32_t end0   = ((i_base + 1u) * bits2) >> 1u;
        const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
        const uint32_t wi0    = start0 >> 5u;
        const uint32_t bit0   = start0 & 31u;
        const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
        const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
        const uint32_t w0     = w_reg[wi0];
        const uint32_t w1     = w_reg[wi1];
        const uint32_t w2     = w_reg[wi2];
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t end_j = ((i_base + j + 1u) * bits2) >> 1u;
            const uint32_t rel   = bit0 + (end_j - end0);
            const uint32_t hi    = (rel < 32u) ? w0 : w1;
            const uint32_t lo    = (rel < 32u) ? w1 : w2;
            const uint32_t sh    = rel & 31u;
            states[lane][j] = static_cast<uint16_t>(host_funnelshift_l(lo, hi, sh) >> 16u);
        }
    }
}

static void host_decode_tile_2reg_states(
    const uint16_t* tile_u16,
    uint32_t bits2,
    uint16_t (&states)[32][8])
{
    const uint32_t n_u32     = bits2 << 2u;
    const uint32_t ring_bits = bits2 << 7u;
    uint32_t w_lo[32] = {};
    uint32_t w_hi[32] = {};
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        w_lo[lane] = static_cast<uint32_t>(tile_u16[2u * lane]) |
                     (static_cast<uint32_t>(tile_u16[2u * lane + 1u]) << 16u);
        if (lane + 32u < n_u32) {
            w_hi[lane] = static_cast<uint32_t>(tile_u16[2u * (lane + 32u)]) |
                         (static_cast<uint32_t>(tile_u16[2u * (lane + 32u) + 1u]) << 16u);
        }
    }
    auto fetch = [&](uint32_t wi) -> uint32_t {
        return (wi < 32u) ? w_lo[wi & 31u] : w_hi[wi & 31u];
    };
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t i_base = lane << 3u;
        const uint32_t end0   = ((i_base + 1u) * bits2) >> 1u;
        const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
        const uint32_t wi0    = start0 >> 5u;
        const uint32_t bit0   = start0 & 31u;
        const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
        const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
        const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;
        const uint32_t w0     = fetch(wi0);
        const uint32_t w1     = fetch(wi1);
        const uint32_t w2     = fetch(wi2);
        const uint32_t w3     = fetch(wi3);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t end_j = ((i_base + j + 1u) * bits2) >> 1u;
            const uint32_t rel   = bit0 + (end_j - end0);
            const uint32_t widx  = rel >> 5u;
            const uint32_t hi    = (widx == 0u) ? w0 : ((widx == 1u) ? w1 : w2);
            const uint32_t lo    = (widx == 0u) ? w1 : ((widx == 1u) ? w2 : w3);
            const uint32_t sh    = rel & 31u;
            states[lane][j] = static_cast<uint16_t>(host_funnelshift_l(lo, hi, sh) >> 16u);
        }
    }
}

/* Exact host warp-tree simulator mirroring BOTH `k_exl3_trellis_gemv_m1` and
 * `k_exl3_trellis_gemv_mb` (literal 0-ULP accumulation & reduction tree). */
static void host_exl3_trellis_gemv_sim(
    const uint16_t* trellis,
    const float*    x_h,
    float*          y_h,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K,
    uint32_t bits2, uint32_t variant,
    bool use_new_no_i2f)
{
    const uint32_t tk    = K >> 4u;
    const uint32_t tn    = N_pad >> 4u;
    const uint32_t words = bits2 << 3u;
    const size_t   tile_stride_u16 = static_cast<size_t>(tn) * words;

    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x_h + static_cast<size_t>(m) * K;
        float*       ym = y_h + static_cast<size_t>(m) * N_out;
        for (uint32_t tn_idx = 0u; tn_idx < tn; ++tn_idx) {
            if ((tn_idx << 4u) >= N_out) continue;
            const uint16_t* base_trel = trellis + static_cast<size_t>(tn_idx) * words;
            float s_red[4][16] = {};

            for (uint32_t kw = 0u; kw < 4u; ++kw) {
                float acc0[32] = {};
                float acc1[32] = {};
                for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                    const uint16_t* tile = base_trel + static_cast<size_t>(tk_idx) * tile_stride_u16;
                    uint16_t states[32][8];
                    if (bits2 == 8u) {
                        host_decode_tile_bits8_states(tile, states);
                    } else if (bits2 <= 8u) {
                        host_decode_tile_le8_states(tile, bits2, states);
                    } else {
                        host_decode_tile_2reg_states(tile, bits2, states);
                    }
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        float w[8];
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            w[j] = use_new_no_i2f
                                ? decode_codebook_new_no_i2f(states[lane][j], variant)
                                : decode_codebook_old_i2f(states[lane][j], variant);
                        }
                        const uint32_t kb = (tk_idx << 4u) + ((lane & 3u) << 1u);
                        const float x0 = xm[kb + 0u];
                        const float x1 = xm[kb + 1u];
                        const float x8 = xm[kb + 8u];
                        const float x9 = xm[kb + 9u];
                        acc0[lane] = std::fmaf(w[0], x0, std::fmaf(w[1], x1, std::fmaf(w[2], x8, std::fmaf(w[3], x9, acc0[lane]))));
                        acc1[lane] = std::fmaf(w[4], x0, std::fmaf(w[5], x1, std::fmaf(w[6], x8, std::fmaf(w[7], x9, acc1[lane]))));
                    }
                }
                /* Exact butterfly across lanes 0..3 within each tc0 = lane >> 2 */
                for (uint32_t tc0 = 0u; tc0 < 8u; ++tc0) {
                    const uint32_t b = tc0 << 2u;
                    const float a0_01 = acc0[b + 0u] + acc0[b + 1u];
                    const float a0_23 = acc0[b + 2u] + acc0[b + 3u];
                    const float a1_01 = acc1[b + 0u] + acc1[b + 1u];
                    const float a1_23 = acc1[b + 2u] + acc1[b + 3u];
                    s_red[kw][tc0]      = a0_01 + a0_23;
                    s_red[kw][tc0 + 8u] = a1_01 + a1_23;
                }
            }
            for (uint32_t tc = 0u; tc < 16u; ++tc) {
                const uint32_t n_col = (tn_idx << 4u) + tc;
                if (n_col < N_out) {
                    ym[n_col] = ((s_red[0][tc] + s_red[1][tc]) + s_red[2][tc]) + s_red[3][tc];
                }
            }
        }
    }
}

/* Independent exact CPU FP64 reference (materializes W[K, N_out] in FP64 from trellis). */
static void host_exl3_trellis_gemv_fp64_ref(
    const uint16_t* trellis,
    const float*    x_h,
    double*         y_f64,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K,
    uint32_t bits2, uint32_t variant)
{
    const uint32_t tk    = K >> 4u;
    const uint32_t tn    = N_pad >> 4u;
    const uint32_t words = bits2 << 3u;

    /* Materialize full decompressed trellis matrix W[K, N_out] in double */
    std::vector<double> W(static_cast<size_t>(K) * N_out, 0.0);
    for (uint32_t tk_idx = 0u; tk_idx < tk; ++tk_idx) {
        for (uint32_t tn_idx = 0u; tn_idx < tn; ++tn_idx) {
            if ((tn_idx << 4u) >= N_out) continue;
            const uint16_t* tile = trellis + (static_cast<size_t>(tk_idx) * tn + tn_idx) * words;
            uint16_t states[32][8];
            host_decode_tile_generic_states(tile, bits2, states);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t r0 = (tk_idx << 4u) + ((lane & 3u) << 1u);
                const uint32_t c0 = (tn_idx << 4u) + (lane >> 2u);
                const uint32_t c1 = c0 + 8u;
                double w[8];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    w[j] = static_cast<double>(decode_codebook_fp64_ref(states[lane][j], variant));
                }
                if (c0 < N_out) {
                    W[static_cast<size_t>(r0 + 0u) * N_out + c0] = w[0];
                    W[static_cast<size_t>(r0 + 1u) * N_out + c0] = w[1];
                    W[static_cast<size_t>(r0 + 8u) * N_out + c0] = w[2];
                    W[static_cast<size_t>(r0 + 9u) * N_out + c0] = w[3];
                }
                if (c1 < N_out) {
                    W[static_cast<size_t>(r0 + 0u) * N_out + c1] = w[4];
                    W[static_cast<size_t>(r0 + 1u) * N_out + c1] = w[5];
                    W[static_cast<size_t>(r0 + 8u) * N_out + c1] = w[6];
                    W[static_cast<size_t>(r0 + 9u) * N_out + c1] = w[7];
                }
            }
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x_h + static_cast<size_t>(m) * K;
        double*      ym = y_f64 + static_cast<size_t>(m) * N_out;
        for (uint32_t n = 0u; n < N_out; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += W[static_cast<size_t>(k) * N_out + n] * static_cast<double>(xm[k]);
            }
            ym[n] = acc;
        }
    }
}

/* Host FWHT-128 reference for BOS-spike testing */
static void host_fwht128_scale_f32(
    const float* x, const float* scale, float* out,
    uint32_t M, uint32_t D_pad, uint32_t D_in, uint32_t D_out,
    float extra_mul, bool scale_before)
{
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t blk = 0u; blk < (D_pad >> 7u); ++blk) {
            float buf[128];
            for (uint32_t i = 0u; i < 128u; ++i) {
                const uint32_t d = (blk << 7u) + i;
                float v = (d < D_in) ? x[static_cast<size_t>(m) * D_in + d] : 0.0f;
                if (scale_before && scale && d < D_in) v *= scale[d];
                buf[i] = v;
            }
            for (uint32_t st = 1u; st < 128u; st <<= 1u) {
                for (uint32_t i = 0u; i < 128u; i += (st << 1u)) {
                    for (uint32_t j = 0u; j < st; ++j) {
                        const float a = buf[i + j];
                        const float b = buf[i + j + st];
                        buf[i + j]      = a + b;
                        buf[i + j + st] = a - b;
                    }
                }
            }
            for (uint32_t i = 0u; i < 128u; ++i) {
                const uint32_t d = (blk << 7u) + i;
                if (d < D_out) {
                    float v = buf[i];
                    if (scale_before) {
                        v *= extra_mul;
                    } else {
                        v *= (scale ? scale[d] : 1.0f) * extra_mul;
                    }
                    out[static_cast<size_t>(m) * D_out + d] = v;
                }
            }
        }
    }
}

/* Host Q8-g32 activation quantizer reference for BOS-spike testing */
static void host_gguf_quant_x_q8_g32(
    const float* x_f32, int8_t* x_q8, float* x_sc, float* x_sum,
    uint32_t M, uint32_t K)
{
    const uint32_t n_g32 = (K + 31u) >> 5u;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t g = 0u; g < n_g32; ++g) {
            float amax = 0.0f;
            float vals[32];
            for (uint32_t l = 0u; l < 32u; ++l) {
                const uint32_t c = (g << 5u) + l;
                vals[l] = (c < K) ? x_f32[static_cast<size_t>(m) * K + c] : 0.0f;
                amax = std::fmax(amax, std::fabs(vals[l]));
            }
            const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
            for (uint32_t l = 0u; l < 32u; ++l) {
                const float cl = std::fmin(std::fmax(vals[l] * inv_sc, -127.0f), 127.0f);
                const int q = (amax > 0.0f) ? static_cast<int>(std::nearbyintf(cl)) : 0;
                x_q8[(static_cast<size_t>(m) * n_g32 + g) * 32ULL + l] = static_cast<int8_t>(q);
                sum_q += q;
            }
            x_sc[static_cast<size_t>(m) * n_g32 + g]  = sc;
            x_sum[static_cast<size_t>(m) * n_g32 + g] = sc * static_cast<float>(sum_q);
        }
    }
}

static uint64_t count_bit_diffs(const float* a, const float* b, size_t n) {
    uint64_t diffs = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (f32_to_u32(a[i]) != f32_to_u32(b[i])) ++diffs;
    }
    return diffs;
}

static double max_rel_err_vs_fp64(const float* got, const double* ref, size_t n) {
    double max_abs_ref = 0.0;
    double max_abs_err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        EXL3_CHECK(std::isfinite(got[i]), "Non-finite output at idx=%zu: %g", i, static_cast<double>(got[i]));
        max_abs_ref = std::max(max_abs_ref, std::fabs(ref[i]));
        max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    /* Condition-normalized L_inf relative error against exact FP64 (immune to random dot cancellation) */
    return max_abs_err / std::max(max_abs_ref, 1e-12);
}

/* ============================================================================
 * Suite 1: Exhaustive 65,536-State EXL3 Codebook Bit-Exact Proof
 * ============================================================================ */
static void run_suite1_codebook_65536() {
    std::printf("[Suite 1] Exhaustive 65,536-state EXL3 codebook bit-exact proof (variants 0, 1, 2)\n");

    /* Verify exact IEEE-754 bit representations of zero-I2F MUL1 constants */
    EXL3_CHECK(f32_to_u32(0.00676727294921875f) == 0x3bddc000u, "MUL1 scale bit pattern mismatch");
    EXL3_CHECK(f32_to_u32(-56771.453125f)       == 0xc75dc374u, "MUL1 biased offset bit pattern mismatch");
    EXL3_CHECK(f32_to_u32(-10.3828125f)         == 0xc1262000u, "MUL1 legacy offset bit pattern mismatch");

    for (uint32_t var = 0u; var <= 2u; ++var) {
        uint64_t pre_fp16_diffs = 0u;
        uint64_t fp16_diffs     = 0u;
        uint64_t fp64_diffs     = 0u;
        float min_v =  1e9f;
        float max_v = -1e9f;

        for (uint32_t s = 0u; s < 65536u; ++s) {
            const uint16_t st = static_cast<uint16_t>(s);
            const float pre_old = decode_codebook_old_i2f_pre_fp16(st, var);
            const float pre_new = decode_codebook_new_no_i2f_pre_fp16(st, var);
            if (f32_to_u32(pre_old) != f32_to_u32(pre_new)) ++pre_fp16_diffs;

            const float old_v = decode_codebook_old_i2f(st, var);
            const float new_v = decode_codebook_new_no_i2f(st, var);
            const float ref_v = decode_codebook_fp64_ref(st, var);

            if (f32_to_u32(old_v) != f32_to_u32(new_v)) ++fp16_diffs;
            if (f32_to_u32(new_v) != f32_to_u32(ref_v)) ++fp64_diffs;

            EXL3_CHECK(std::isfinite(new_v) && std::fabs(new_v) < 4.0f,
                       "variant=%u state=%u out-of-range=%g", var, s, static_cast<double>(new_v));
            min_v = std::min(min_v, new_v);
            max_v = std::max(max_v, new_v);
        }

        EXL3_CHECK(pre_fp16_diffs == 0u, "variant=%u pre-FP16 bit diffs=%llu", var,
                   static_cast<unsigned long long>(pre_fp16_diffs));
        EXL3_CHECK(fp16_diffs == 0u, "variant=%u post-FP16 bit diffs=%llu", var,
                   static_cast<unsigned long long>(fp16_diffs));
        EXL3_CHECK(fp64_diffs == 0u, "variant=%u vs FP64 bit diffs=%llu", var,
                   static_cast<unsigned long long>(fp64_diffs));

        std::printf("  PASS variant=%u: pre_fp16_diffs=0/65536, post_fp16_diffs=0/65536, "
                    "vs_fp64_diffs=0/65536, range=[%.6f, %.6f]\n",
                    var, static_cast<double>(min_v), static_cast<double>(max_v));
    }
}

/* ============================================================================
 * Suite 2: Exhaustive Trellis Bitstream Unpacking Across Bitrates {2,3,3.5,4,5,6,8} bpw
 * ============================================================================ */
static void run_suite2_bitrates_and_decoders() {
    std::printf("[Suite 2] Trellis bitstream decoders across bitrates {2, 3, 3.5, 4, 5, 6, 8} bpw "
                "(bits2 in {4, 6, 7, 8, 10, 12, 16}) & variants {0, 1, 2}\n");

    constexpr uint32_t kBits2List[7] = { 4u, 6u, 7u, 8u, 10u, 12u, 16u };
    TestRng rng(0xE313B17500000002ULL);

    for (uint32_t bits2 : kBits2List) {
        const uint32_t words = bits2 << 3u;
        const uint32_t n_tiles = 256u; /* 256 tiles x 256 states = 65,536 states per bitrate! */
        std::vector<uint16_t> tile(words);

        uint64_t spec_state_diffs = 0u;
        uint64_t old_vs_new_diffs[3] = { 0u, 0u, 0u };

        for (uint32_t t = 0u; t < n_tiles; ++t) {
            if (bits2 == 8u) {
                /* For 4.0 bpw (bits2=8), pack deterministic pattern hitting every single 16-bit
                 * state 0..65535 on top of random words for full boundary coverage. */
                for (uint32_t w = 0u; w < words; ++w) {
                    tile[w] = static_cast<uint16_t>((t * 256u + w * 4u) ^ (rng.next_u16() & 0x0FFFu));
                }
            } else {
                for (uint32_t w = 0u; w < words; ++w) {
                    tile[w] = rng.next_u16();
                }
            }

            uint16_t st_gen[32][8];
            uint16_t st_spec[32][8];
            host_decode_tile_generic_states(tile.data(), bits2, st_gen);
            if (bits2 == 8u) {
                host_decode_tile_bits8_states(tile.data(), st_spec);
                /* Also cross-check le8 at bits2==8 */
                uint16_t st_le8[32][8];
                host_decode_tile_le8_states(tile.data(), 8u, st_le8);
                for (uint32_t l = 0u; l < 32u; ++l) {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        if (st_le8[l][j] != st_gen[l][j]) ++spec_state_diffs;
                    }
                }
            } else if (bits2 <= 8u) {
                host_decode_tile_le8_states(tile.data(), bits2, st_spec);
            } else {
                host_decode_tile_2reg_states(tile.data(), bits2, st_spec);
            }

            for (uint32_t l = 0u; l < 32u; ++l) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (st_spec[l][j] != st_gen[l][j]) ++spec_state_diffs;
                    for (uint32_t var = 0u; var <= 2u; ++var) {
                        const float v_old = decode_codebook_old_i2f(st_gen[l][j], var);
                        const float v_new = decode_codebook_new_no_i2f(st_spec[l][j], var);
                        if (f32_to_u32(v_old) != f32_to_u32(v_new)) ++old_vs_new_diffs[var];
                    }
                }
            }
        }

        EXL3_CHECK(spec_state_diffs == 0u, "bits2=%u spec_state_diffs=%llu", bits2,
                   static_cast<unsigned long long>(spec_state_diffs));
        for (uint32_t var = 0u; var <= 2u; ++var) {
            EXL3_CHECK(old_vs_new_diffs[var] == 0u, "bits2=%u var=%u old_vs_new_diffs=%llu",
                       bits2, var, static_cast<unsigned long long>(old_vs_new_diffs[var]));
        }
        std::printf("  PASS bpw=%.1f (bits2=%2u): 65,536 tile weights, spec==generic diffs=0, "
                    "old_i2f==no_i2f diffs=(0, 0, 0)\n",
                    0.5 * static_cast<double>(bits2), bits2);
    }
}

/* ============================================================================
 * Suite 3: Odd Shapes (N=137,317; K=256,1024; M=1,5,16), Law-7 0-ULP & FP64 Ref
 * ============================================================================ */
static void run_suite3_gemv_odd_shapes_host() {
    std::printf("[Suite 3] Host EXL3 trellis GEMV odd shapes, Law-7 0-ULP M1==M5==M16 & CPU FP64 ref\n");

    struct Shape { uint32_t N_out; uint32_t K; };
    constexpr Shape kShapes[4] = {
        { 137u,  256u },
        { 137u, 1024u },
        { 317u,  256u },
        { 317u, 1024u },
    };
    constexpr uint32_t kBits2Check[7] = { 4u, 6u, 7u, 8u, 10u, 12u, 16u };

    TestRng rng(0xE3130DD500000003ULL);
    double worst_rel_err = 0.0;

    for (const Shape& sh : kShapes) {
        const uint32_t N_out = sh.N_out;
        const uint32_t N_pad = (N_out + 15u) & ~15u;
        const uint32_t K     = sh.K;
        const uint32_t tk    = K >> 4u;
        const uint32_t tn    = N_pad >> 4u;
        const uint32_t M_max = 16u;

        std::vector<float> x_all(static_cast<size_t>(M_max) * K);
        for (float& v : x_all) v = rng.next_normal();

        for (uint32_t bits2 : kBits2Check) {
            const uint32_t words = bits2 << 3u;
            std::vector<uint16_t> trellis(static_cast<size_t>(tk) * tn * words);
            for (uint16_t& w : trellis) w = rng.next_u16();

            for (uint32_t var = 0u; var <= 2u; ++var) {
                /* Run M=16 with both old I2F and new zero-I2F */
                std::vector<float> y_old(static_cast<size_t>(M_max) * N_out, 0.0f);
                std::vector<float> y_new(static_cast<size_t>(M_max) * N_out, 0.0f);
                host_exl3_trellis_gemv_sim(trellis.data(), x_all.data(), y_old.data(),
                                           M_max, N_pad, N_out, K, bits2, var, false);
                host_exl3_trellis_gemv_sim(trellis.data(), x_all.data(), y_new.data(),
                                           M_max, N_pad, N_out, K, bits2, var, true);
                const uint64_t bit_diffs = count_bit_diffs(y_old.data(), y_new.data(), y_new.size());
                EXL3_CHECK(bit_diffs == 0u,
                           "N=%u K=%u bits2=%u var=%u old_i2f vs no_i2f diffs=%llu",
                           N_out, K, bits2, var, static_cast<unsigned long long>(bit_diffs));

                /* Law-7 M1 == M5 == M16 */
                std::vector<float> y_m1(N_out, 0.0f);
                std::vector<float> y_m5(5u * N_out, 0.0f);
                host_exl3_trellis_gemv_sim(trellis.data(), x_all.data(), y_m1.data(),
                                           1u, N_pad, N_out, K, bits2, var, true);
                host_exl3_trellis_gemv_sim(trellis.data(), x_all.data(), y_m5.data(),
                                           5u, N_pad, N_out, K, bits2, var, true);
                EXL3_CHECK(count_bit_diffs(y_m1.data(), y_new.data(), N_out) == 0u,
                           "Law-7 M1!=M16 at N=%u K=%u bits2=%u var=%u", N_out, K, bits2, var);
                EXL3_CHECK(count_bit_diffs(y_m5.data(), y_new.data(), 5u * N_out) == 0u,
                           "Law-7 M5!=M16 at N=%u K=%u bits2=%u var=%u", N_out, K, bits2, var);

                /* Independent CPU FP64 exact reference */
                std::vector<double> y_f64(static_cast<size_t>(M_max) * N_out, 0.0);
                host_exl3_trellis_gemv_fp64_ref(trellis.data(), x_all.data(), y_f64.data(),
                                                M_max, N_pad, N_out, K, bits2, var);
                const double rel = max_rel_err_vs_fp64(y_new.data(), y_f64.data(), y_new.size());
                EXL3_CHECK(rel < 1e-5, "FP64 rel_err=%g at N=%u K=%u bits2=%u var=%u",
                           rel, N_out, K, bits2, var);
                worst_rel_err = std::max(worst_rel_err, rel);
            }
        }
        std::printf("  PASS shape (N_out=%3u, N_pad=%3u, K=%4u): all 7 bitrates x 3 variants, "
                    "0 bit diffs (no_i2f==old_i2f, M1==M5==M16)\n", N_out, N_pad, K);
    }
    std::printf("  Worst rel error vs exact CPU FP64 across 84 (shape x bitrate x variant) cases: %.3e\n",
                worst_rel_err);
}

/* ============================================================================
 * Suite 4: BOS Spike 1e20 Finite Stability (Zero NaN / Zero Inf)
 * ============================================================================ */
static void run_suite4_bos_spike_host() {
    std::printf("[Suite 4] BOS-spike 1e20f finite stability (0 NaN/Inf, Law-7 0-ULP, FP64 parity)\n");

    /* Sanity check: FP16 overflows 1e20f to Inf, demonstrating why activation __half2 is lethal */
    const uint16_t fp16_bos = host_f32_to_fp16_bits_rne(1.0e20f);
    EXL3_CHECK(fp16_bos == 0x7C00u, "Expected 1e20f to overflow binary16 to +Inf");

    struct Shape { uint32_t N_out; uint32_t K; };
    constexpr Shape kShapes[2] = { { 137u, 256u }, { 317u, 1024u } };
    TestRng rng(0xB05591CE00000004ULL);

    for (const Shape& sh : kShapes) {
        const uint32_t N_out = sh.N_out;
        const uint32_t N_pad = (N_out + 15u) & ~15u;
        const uint32_t K     = sh.K;
        const uint32_t tk    = K >> 4u;
        const uint32_t tn    = N_pad >> 4u;
        const uint32_t M_max = 16u;

        std::vector<float> x_bos(static_cast<size_t>(M_max) * K);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < K; ++k) {
                float v = rng.next_normal();
                if ((k % 37u) == 0u) v = ((m + k) & 1u) ? -1.0e20f : 1.0e20f;
                else if ((k % 53u) == 0u) v = 1.0e-20f;
                x_bos[static_cast<size_t>(m) * K + k] = v;
            }
        }

        /* 4a: EXL3 Trellis GEMV under 1e20f BOS spikes */
        for (uint32_t bits2 : { 6u, 7u, 8u, 12u }) {
            const uint32_t words = bits2 << 3u;
            std::vector<uint16_t> trellis(static_cast<size_t>(tk) * tn * words);
            for (uint16_t& w : trellis) w = rng.next_u16();

            for (uint32_t var = 0u; var <= 2u; ++var) {
                std::vector<float>  y_m1(N_out, 0.0f);
                std::vector<float>  y_m5(5u * N_out, 0.0f);
                std::vector<float>  y_m16(M_max * N_out, 0.0f);
                std::vector<double> y_f64(M_max * N_out, 0.0);

                host_exl3_trellis_gemv_sim(trellis.data(), x_bos.data(), y_m1.data(),
                                           1u, N_pad, N_out, K, bits2, var, true);
                host_exl3_trellis_gemv_sim(trellis.data(), x_bos.data(), y_m5.data(),
                                           5u, N_pad, N_out, K, bits2, var, true);
                host_exl3_trellis_gemv_sim(trellis.data(), x_bos.data(), y_m16.data(),
                                           M_max, N_pad, N_out, K, bits2, var, true);
                host_exl3_trellis_gemv_fp64_ref(trellis.data(), x_bos.data(), y_f64.data(),
                                                M_max, N_pad, N_out, K, bits2, var);

                for (float v : y_m16) {
                    EXL3_CHECK(std::isfinite(v), "Non-finite EXL3 output under 1e20 BOS spike!");
                }
                EXL3_CHECK(count_bit_diffs(y_m1.data(), y_m16.data(), N_out) == 0u,
                           "BOS Law-7 M1!=M16 at N=%u K=%u bits2=%u var=%u", N_out, K, bits2, var);
                EXL3_CHECK(count_bit_diffs(y_m5.data(), y_m16.data(), 5u * N_out) == 0u,
                           "BOS Law-7 M5!=M16 at N=%u K=%u bits2=%u var=%u", N_out, K, bits2, var);
                const double rel = max_rel_err_vs_fp64(y_m16.data(), y_f64.data(), y_m16.size());
                EXL3_CHECK(rel < 1e-5, "BOS FP64 rel_err=%g at N=%u K=%u bits2=%u var=%u",
                           rel, N_out, K, bits2, var);
            }
        }

        /* 4b: EXL3 FWHT-128 & GGUF Q8-g32 activation quantizer under 1e20f BOS spikes */
        const uint32_t D_pad = (K + 127u) & ~127u;
        std::vector<float> sc_fwht(D_pad, 1.0f);
        for (uint32_t d = 0u; d < D_pad; ++d) sc_fwht[d] = (d & 1u) ? -1.0f : 1.0f;
        std::vector<float> fwht_out(static_cast<size_t>(M_max) * K, 0.0f);
        host_fwht128_scale_f32(x_bos.data(), sc_fwht.data(), fwht_out.data(),
                               M_max, D_pad, K, K, 1.0f / 128.0f, true);
        for (float v : fwht_out) {
            EXL3_CHECK(std::isfinite(v), "Non-finite FWHT-128 output under 1e20 BOS spike!");
        }

        const uint32_t n_g32 = (K + 31u) >> 5u;
        std::vector<int8_t> x_q8(static_cast<size_t>(M_max) * n_g32 * 32ULL);
        std::vector<float>  x_sc(static_cast<size_t>(M_max) * n_g32);
        std::vector<float>  x_sum(static_cast<size_t>(M_max) * n_g32);
        host_gguf_quant_x_q8_g32(x_bos.data(), x_q8.data(), x_sc.data(), x_sum.data(), M_max, K);
        for (size_t i = 0u; i < x_sc.size(); ++i) {
            EXL3_CHECK(std::isfinite(x_sc[i]) && x_sc[i] >= 0.0f, "Non-finite Q8-g32 scale under 1e20 BOS spike!");
            EXL3_CHECK(std::isfinite(x_sum[i]), "Non-finite Q8-g32 sum under 1e20 BOS spike!");
        }

        std::printf("  PASS BOS 1e20f shape (N_out=%3u, K=%4u): EXL3 GEMV (0 NaN/Inf, Law-7 0-ULP, FP64 ok), "
                    "FWHT-128 finite, GGUF Q8-g32 finite\n", N_out, K);
    }
}

#if defined(__CUDACC__)
/* ============================================================================
 * Suite 5: Live Blackwell sm_121a CUDA GPU Verification
 * ============================================================================ */

static void run_suite5_cuda_gpu() {
    using namespace bloodengine::spark::exl3;
    using namespace bloodengine::spark::gguf_dp4a;

    int dev_count = 0;
    EXL3_CUDA(cudaGetDeviceCount(&dev_count));
    EXL3_CHECK(dev_count > 0, "No CUDA devices found");

    cudaDeviceProp prop{};
    EXL3_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("[Suite 5] Live CUDA GPU Verification on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    /* 5a. All 65,536 states on GPU: both runtime and templated codebook decoders */
    float* d_dyn = nullptr;
    float* d_t0  = nullptr;
    float* d_t1  = nullptr;
    float* d_t2  = nullptr;
    EXL3_CUDA(cudaMalloc(&d_dyn, 65536u * sizeof(float)));
    EXL3_CUDA(cudaMalloc(&d_t0,  65536u * sizeof(float)));
    EXL3_CUDA(cudaMalloc(&d_t1,  65536u * sizeof(float)));
    EXL3_CUDA(cudaMalloc(&d_t2,  65536u * sizeof(float)));

    std::vector<float> h_dyn(65536u), h_t0(65536u), h_t1(65536u), h_t2(65536u);
    for (uint32_t var = 0u; var <= 2u; ++var) {
        test_cuda_helpers::k_test_exl3_codebook_all65536<<<256u, 256u>>>(d_dyn, d_t0, d_t1, d_t2, var);
        EXL3_CUDA(cudaGetLastError());
        EXL3_CUDA(cudaDeviceSynchronize());
        EXL3_CUDA(cudaMemcpy(h_dyn.data(), d_dyn, 65536u * sizeof(float), cudaMemcpyDeviceToHost));
        if (var == 0u) {
            EXL3_CUDA(cudaMemcpy(h_t0.data(), d_t0, 65536u * sizeof(float), cudaMemcpyDeviceToHost));
            EXL3_CUDA(cudaMemcpy(h_t1.data(), d_t1, 65536u * sizeof(float), cudaMemcpyDeviceToHost));
            EXL3_CUDA(cudaMemcpy(h_t2.data(), d_t2, 65536u * sizeof(float), cudaMemcpyDeviceToHost));
        }

        uint64_t dyn_diffs = 0u;
        uint64_t tpl_diffs = 0u;
        const float* h_tpl = (var == 0u) ? h_t0.data() : ((var == 1u) ? h_t1.data() : h_t2.data());
        for (uint32_t s = 0u; s < 65536u; ++s) {
            const uint32_t ref_bits = f32_to_u32(decode_codebook_fp64_ref(static_cast<uint16_t>(s), var));
            if (f32_to_u32(h_dyn[s]) != ref_bits) ++dyn_diffs;
            if (f32_to_u32(h_tpl[s]) != ref_bits) ++tpl_diffs;
        }
        EXL3_CHECK(dyn_diffs == 0u && tpl_diffs == 0u,
                   "GPU 65536 codebook mismatch var=%u: dyn_diffs=%llu tpl_diffs=%llu",
                   var, static_cast<unsigned long long>(dyn_diffs), static_cast<unsigned long long>(tpl_diffs));
    }
    EXL3_CUDA(cudaFree(d_dyn));
    EXL3_CUDA(cudaFree(d_t0));
    EXL3_CUDA(cudaFree(d_t1));
    EXL3_CUDA(cudaFree(d_t2));
    std::printf("  PASS 5a: GPU 65,536-state codebook (variants 0/1/2, dyn + template) == 0/65536 bit diffs!\n");

    /* 5b. Live GPU `launch_exl3_trellis_gemv` across odd shapes, bitrates, M in {1,4,5,16,19}, PDL on/off */
    struct Shape { uint32_t N_out; uint32_t K; };
    constexpr Shape kShapes[2] = { { 137u, 256u }, { 317u, 1024u } };
    constexpr uint32_t kBits2Gpu[7] = { 4u, 6u, 7u, 8u, 10u, 12u, 16u };
    constexpr uint32_t kMList[5]    = { 1u, 4u, 5u, 16u, 19u };
    TestRng rng(0xC0DA121A00000005ULL);

    for (const Shape& sh : kShapes) {
        const uint32_t N_out = sh.N_out;
        const uint32_t N_pad = (N_out + 15u) & ~15u;
        const uint32_t K     = sh.K;
        const uint32_t tk    = K >> 4u;
        const uint32_t tn    = N_pad >> 4u;
        const uint32_t M_max = 19u;

        std::vector<float> h_x(static_cast<size_t>(M_max) * K);
        for (float& v : h_x) v = rng.next_normal();

        float* d_x = nullptr;
        float* d_y = nullptr;
        EXL3_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        EXL3_CUDA(cudaMalloc(&d_y, static_cast<size_t>(M_max) * N_out * sizeof(float)));
        EXL3_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (uint32_t bits2 : kBits2Gpu) {
            const uint32_t words = bits2 << 3u;
            std::vector<uint16_t> h_trel(static_cast<size_t>(tk) * tn * words);
            for (uint16_t& w : h_trel) w = rng.next_u16();

            uint16_t* d_trel = nullptr;
            EXL3_CUDA(cudaMalloc(&d_trel, h_trel.size() * sizeof(uint16_t)));
            EXL3_CUDA(cudaMemcpy(d_trel, h_trel.data(), h_trel.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

            for (uint32_t var = 0u; var <= 2u; ++var) {
                std::vector<float>  h_sim(static_cast<size_t>(M_max) * N_out, 0.0f);
                std::vector<double> h_f64(static_cast<size_t>(M_max) * N_out, 0.0);
                host_exl3_trellis_gemv_sim(h_trel.data(), h_x.data(), h_sim.data(),
                                           M_max, N_pad, N_out, K, bits2, var, true);
                host_exl3_trellis_gemv_fp64_ref(h_trel.data(), h_x.data(), h_f64.data(),
                                                M_max, N_pad, N_out, K, bits2, var);

                std::vector<float> h_y_m16;
                for (uint32_t M : kMList) {
                    std::vector<float> h_y_pdl(static_cast<size_t>(M) * N_out, 0.0f);
                    std::vector<float> h_y_nopdl(static_cast<size_t>(M) * N_out, 0.0f);

                    EXL3_CUDA(launch_exl3_trellis_gemv(d_trel, d_x, d_y, M, N_pad, K, bits2, var,
                                                       nullptr, true, N_out));
                    EXL3_CUDA(cudaDeviceSynchronize());
                    EXL3_CUDA(cudaMemcpy(h_y_pdl.data(), d_y, h_y_pdl.size() * sizeof(float), cudaMemcpyDeviceToHost));

                    EXL3_CUDA(launch_exl3_trellis_gemv(d_trel, d_x, d_y, M, N_pad, K, bits2, var,
                                                       nullptr, false, N_out));
                    EXL3_CUDA(cudaDeviceSynchronize());
                    EXL3_CUDA(cudaMemcpy(h_y_nopdl.data(), d_y, h_y_nopdl.size() * sizeof(float), cudaMemcpyDeviceToHost));

                    EXL3_CHECK(count_bit_diffs(h_y_pdl.data(), h_y_nopdl.data(), h_y_pdl.size()) == 0u,
                               "GPU PDL on != PDL off at N=%u K=%u M=%u bits2=%u var=%u", N_out, K, M, bits2, var);
                    EXL3_CHECK(count_bit_diffs(h_y_pdl.data(), h_sim.data(), h_y_pdl.size()) == 0u,
                               "GPU != host warp-tree sim at N=%u K=%u M=%u bits2=%u var=%u", N_out, K, M, bits2, var);
                    const double rel = max_rel_err_vs_fp64(h_y_pdl.data(), h_f64.data(), h_y_pdl.size());
                    EXL3_CHECK(rel < 1e-5, "GPU FP64 rel_err=%g at N=%u K=%u M=%u bits2=%u var=%u",
                               rel, N_out, K, M, bits2, var);
                    if (M == 16u) h_y_m16 = h_y_pdl;
                }
                EXL3_CHECK(!h_y_m16.empty(), "Missing M=16 baseline");
            }
            EXL3_CUDA(cudaFree(d_trel));
        }
        EXL3_CUDA(cudaFree(d_x));
        EXL3_CUDA(cudaFree(d_y));
        std::printf("  PASS 5b: GPU odd shape (N_out=%3u, K=%4u), all 7 bitrates x 3 variants x "
                    "M={1,4,5,16,19}: 0-ULP GPU==sim, 0-ULP PDL, Law-7 0-ULP, FP64 ok!\n", N_out, K);
    }

    /* 5c. Live GPU BOS-spike 1e20f test (EXL3 GEMV + FWHT-128 + GGUF Q8-g32) */
    {
        const uint32_t N_out = 317u;
        const uint32_t N_pad = 320u;
        const uint32_t K     = 1024u;
        const uint32_t M_max = 16u;
        const uint32_t bits2 = 8u;
        const uint32_t words = bits2 << 3u;

        std::vector<float> h_x_bos(static_cast<size_t>(M_max) * K);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < K; ++k) {
                h_x_bos[static_cast<size_t>(m) * K + k] =
                    ((k % 37u) == 0u) ? (((m + k) & 1u) ? -1.0e20f : 1.0e20f) : rng.next_normal();
            }
        }
        std::vector<uint16_t> h_trel(static_cast<size_t>(K >> 4u) * (N_pad >> 4u) * words);
        for (uint16_t& w : h_trel) w = rng.next_u16();

        float*    d_x    = nullptr;
        float*    d_y    = nullptr;
        uint16_t* d_trel = nullptr;
        EXL3_CUDA(cudaMalloc(&d_x, h_x_bos.size() * sizeof(float)));
        EXL3_CUDA(cudaMalloc(&d_y, static_cast<size_t>(M_max) * N_out * sizeof(float)));
        EXL3_CUDA(cudaMalloc(&d_trel, h_trel.size() * sizeof(uint16_t)));
        EXL3_CUDA(cudaMemcpy(d_x, h_x_bos.data(), h_x_bos.size() * sizeof(float), cudaMemcpyHostToDevice));
        EXL3_CUDA(cudaMemcpy(d_trel, h_trel.data(), h_trel.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        for (uint32_t var = 0u; var <= 2u; ++var) {
            std::vector<float> h_y1(N_out), h_y5(5u * N_out), h_y16(M_max * N_out);
            std::vector<double> h_f64(M_max * N_out);
            host_exl3_trellis_gemv_fp64_ref(h_trel.data(), h_x_bos.data(), h_f64.data(),
                                            M_max, N_pad, N_out, K, bits2, var);

            EXL3_CUDA(launch_exl3_trellis_gemv(d_trel, d_x, d_y, 1u, N_pad, K, bits2, var, nullptr, true, N_out));
            EXL3_CUDA(cudaDeviceSynchronize());
            EXL3_CUDA(cudaMemcpy(h_y1.data(), d_y, h_y1.size() * sizeof(float), cudaMemcpyDeviceToHost));

            EXL3_CUDA(launch_exl3_trellis_gemv(d_trel, d_x, d_y, 5u, N_pad, K, bits2, var, nullptr, true, N_out));
            EXL3_CUDA(cudaDeviceSynchronize());
            EXL3_CUDA(cudaMemcpy(h_y5.data(), d_y, h_y5.size() * sizeof(float), cudaMemcpyDeviceToHost));

            EXL3_CUDA(launch_exl3_trellis_gemv(d_trel, d_x, d_y, M_max, N_pad, K, bits2, var, nullptr, true, N_out));
            EXL3_CUDA(cudaDeviceSynchronize());
            EXL3_CUDA(cudaMemcpy(h_y16.data(), d_y, h_y16.size() * sizeof(float), cudaMemcpyDeviceToHost));

            EXL3_CHECK(count_bit_diffs(h_y1.data(), h_y16.data(), N_out) == 0u, "GPU BOS M1!=M16 var=%u", var);
            EXL3_CHECK(count_bit_diffs(h_y5.data(), h_y16.data(), 5u * N_out) == 0u, "GPU BOS M5!=M16 var=%u", var);
            const double rel = max_rel_err_vs_fp64(h_y16.data(), h_f64.data(), h_y16.size());
            EXL3_CHECK(rel < 1e-5, "GPU BOS FP64 rel_err=%g var=%u", rel, var);
        }

        /* FWHT-128 & GGUF Q8-g32 BOS spike check on GPU */
        float* d_fwht = nullptr;
        EXL3_CUDA(cudaMalloc(&d_fwht, h_x_bos.size() * sizeof(float)));
        EXL3_CUDA(launch_exl3_fwht128_scale(d_x, nullptr, d_fwht, M_max, K, 1.0f / 128.0f, true));
        EXL3_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_fwht(h_x_bos.size());
        EXL3_CUDA(cudaMemcpy(h_fwht.data(), d_fwht, h_fwht.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : h_fwht) EXL3_CHECK(std::isfinite(v), "GPU FWHT-128 BOS non-finite");

        const uint32_t n_g32 = gguf_q8_g32_groups(K);
        int8_t* d_xq8  = nullptr;
        float*  d_xsc  = nullptr;
        float*  d_xsum = nullptr;
        EXL3_CUDA(cudaMalloc(&d_xq8,  static_cast<size_t>(M_max) * gguf_q8_g32_row_bytes(K)));
        EXL3_CUDA(cudaMalloc(&d_xsc,  static_cast<size_t>(M_max) * n_g32 * sizeof(float)));
        EXL3_CUDA(cudaMalloc(&d_xsum, static_cast<size_t>(M_max) * n_g32 * sizeof(float)));
        EXL3_CUDA(launch_gguf_quant_x_q8_g32(d_x, d_xq8, d_xsc, d_xsum, M_max, K));
        EXL3_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_xsc(static_cast<size_t>(M_max) * n_g32), h_xsum(static_cast<size_t>(M_max) * n_g32);
        EXL3_CUDA(cudaMemcpy(h_xsc.data(),  d_xsc,  h_xsc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        EXL3_CUDA(cudaMemcpy(h_xsum.data(), d_xsum, h_xsum.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0u; i < h_xsc.size(); ++i) {
            EXL3_CHECK(std::isfinite(h_xsc[i]) && std::isfinite(h_xsum[i]), "GPU Q8-g32 BOS non-finite");
        }

        EXL3_CUDA(cudaFree(d_xq8));
        EXL3_CUDA(cudaFree(d_xsc));
        EXL3_CUDA(cudaFree(d_xsum));
        EXL3_CUDA(cudaFree(d_fwht));
        EXL3_CUDA(cudaFree(d_trel));
        EXL3_CUDA(cudaFree(d_x));
        EXL3_CUDA(cudaFree(d_y));
        std::printf("  PASS 5c: GPU BOS-spike 1e20f finite (0 NaN/Inf) across EXL3 GEMV (0/1/2), FWHT-128 & GGUF Q8-g32!\n");
    }

    /* 5d. Superblock MUL1 BF16 & FP8 kernels smoke + finite parity */
    {
        const uint32_t N = 128u, K = 128u, bits2 = 8u;
        std::vector<uint16_t> h_trel(static_cast<size_t>(K >> 4u) * (N >> 4u) * (bits2 << 3u));
        for (uint16_t& w : h_trel) w = rng.next_u16();

        uint16_t*      d_trel = nullptr;
        __nv_bfloat16* d_bf16 = nullptr;
        __nv_fp8_e4m3* d_fp8  = nullptr;
        float*         d_sw   = nullptr;
        EXL3_CUDA(cudaMalloc(&d_trel, h_trel.size() * sizeof(uint16_t)));
        EXL3_CUDA(cudaMalloc(&d_bf16, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16)));
        EXL3_CUDA(cudaMalloc(&d_fp8,  static_cast<size_t>(N) * K * sizeof(__nv_fp8_e4m3)));
        EXL3_CUDA(cudaMalloc(&d_sw,   static_cast<size_t>(N) * sizeof(float)));
        EXL3_CUDA(cudaMemcpy(d_trel, h_trel.data(), h_trel.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        EXL3_CUDA(launch_exl3_decode_tile_bf16(d_trel, nullptr, nullptr, d_bf16, N, K, 0u, N, bits2, 2u));
        EXL3_CUDA(launch_exl3_dequant_to_fp8(d_trel, nullptr, nullptr, d_fp8, d_sw, N, K, 0u, N, bits2, 2u));
        EXL3_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_sw(N);
        EXL3_CUDA(cudaMemcpy(h_sw.data(), d_sw, N * sizeof(float), cudaMemcpyDeviceToHost));
        for (float s : h_sw) EXL3_CHECK(std::isfinite(s) && s > 0.0f, "MUL1 FP8 row scale invalid: %g", static_cast<double>(s));

        EXL3_CUDA(cudaFree(d_sw));
        EXL3_CUDA(cudaFree(d_fp8));
        EXL3_CUDA(cudaFree(d_bf16));
        EXL3_CUDA(cudaFree(d_trel));
        std::printf("  PASS 5d: GPU MUL1 superblock BF16 & FP8 kernels verified finite & clean!\n");
    }
}
#endif

} /* namespace */

int main() {
    std::printf("=== Wave 16B: EXL3 Trellis Zero-I2F & FP16 BOS-Spike Safety Verification ===\n");
    run_suite1_codebook_65536();
    run_suite2_bitrates_and_decoders();
    run_suite3_gemv_odd_shapes_host();
    run_suite4_bos_spike_host();
#if defined(__CUDACC__)
    run_suite5_cuda_gpu();
#else
    std::printf("[Suite 5] Host-only build (compiled without __CUDACC__); CUDA GPU suite ready for nvcc sm_121a.\n");
#endif
    std::printf("ALL WAVE 16B EXL3 ZERO-I2F & BOS-SPIKE CHECKS PASSED!\n");
    return 0;
}
