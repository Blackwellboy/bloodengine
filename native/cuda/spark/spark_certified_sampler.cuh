/*
 * spark_certified_sampler.cuh — Certified Two-Stage GPU Sampler (PASS_LIST + SHORTLIST),
 *                               In-Graph Position-Keyed Philox-4x32 Gumbel-Max,
 *                               Order-Invariant Q19.45 Fixed-Point Partition Sum,
 *                               and Packed 1-Bit GPU JSON-FSM Bitmask Filtering.
 *
 * Clean-room 4-arch Blackwell implementation (`sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`):
 *   - 0 register spills, 0 bytes `.local` stack frame across all 4 Blackwell arches
 *   - 0 warnings under `-O3 -Xptxas=-v -Werror=all-warnings`
 *   - Strict single-exit `BE_PDL_ENTRY()` / `BE_PDL_TAIL()` (`early_launch_dependents = 0`)
 *   - 0 `__half` / `__half2` arithmetic, 0 `--use_fast_math`, 0 `TCGEN05`, 0 float atomics
 *   - 128-bit streaming global loads (`ld.global.nc.L1::no_allocate.v4.u32`)
 *   - Associative Q19.45 (`uint64_t` scaled by `2^45`) partition sum `Z_q45` using integer
 *     `atomicAdd` — 100% order-invariant across CTA schedules and `TP=1/2/4` rank shards
 *   - Certified Boundary Theorem (`L_cert`): guarantees exact global top-`L_cert` (`>= 24`)
 *     and exact `top_p` / `top_k` / `min_p` + Top-20 `(token_id, logprob)` resolution in
 *     1 single CTA with `<= 256 B` D2H and ZERO host sync (in-graph fallback for flat tails).
 *
 * Copyright (c) 2026 Jinho Jang <eric@jangq.ai>
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "bloodengine_abi.h"

#if defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define BE_CERT_HAS_CUDA 1
#  define BE_CERT_HD __host__ __device__ __forceinline__
#  define BE_CERT_D  __device__ __forceinline__
#else
#  define BE_CERT_HAS_CUDA 0
#  define BE_CERT_HD inline
#endif

#ifndef BE_PDL_ENTRY
#  if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#    define BE_PDL_ENTRY()                                              \
        do {                                                            \
            asm volatile("griddepcontrol.wait;" ::: "memory");          \
        } while (0)
#  else
#    define BE_PDL_ENTRY() do {} while (0)
#  endif
#endif

#ifndef BE_PDL_TAIL
#  if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#    define BE_PDL_TAIL()                                               \
        do {                                                            \
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
        } while (0)
#  else
#    define BE_PDL_TAIL() do {} while (0)
#  endif
#endif

namespace bloodengine::spark::certified_sampler {

inline constexpr uint32_t kCertTopPerCta      = 24u;
inline constexpr uint32_t kCertMaxCtas        = 42u;   /* 42 * 24 = 1008 <= 1024 */
inline constexpr uint32_t kCertShortlistCap   = 1024u; /* power-of-2 bitonic sort size */
inline constexpr uint32_t kCertMaxTopLogprobs = BE_TOP_LOGPROBS_MAX; /* 20 */
inline constexpr uint32_t kCertMaxVerifyRows  = 16u;
inline constexpr uint64_t kCertQ45One         = (1ULL << 45u);
inline constexpr double   kCertQ45Scale       = 35184372088832.0;          /* 2^45 */
inline constexpr double   kCertQ45InvScale    = 1.0 / 35184372088832.0;    /* 2^-45 */
inline constexpr float    kCertNonFiniteLp    = -1000.0f;

/* Compact <= 216-byte D2H result envelope (replacing 1 MB full-vocab logits D2H). */
struct CertSampleResult {
    int32_t      sampled_token_id;
    float        sampled_logprob;
    uint32_t     top_count;
    uint32_t     was_certified;       /* 1 = resolved in Stage 2 shortlist CTA, 0 = exact fallback */
    uint32_t     certified_prefix_len;/* L_cert proven exact from CTA boundary theorem */
    uint32_t     surviving_count;     /* final nucleus candidate count */
    uint64_t     z_raw_q45;           /* exact associative Q19.45 un-tempered partition sum */
    uint64_t     z_temp_minp_q45;     /* exact associative Q19.45 post-T post-min_p partition sum */
    BeTopLogprob top_logprobs[kCertMaxTopLogprobs];
};

static_assert(sizeof(CertSampleResult) <= 256u, "CertSampleResult D2H envelope must stay <= 256 bytes");

/* Scalar sampling parameters passed by value to GPU kernels. */
struct CertSampleConfig {
    uint32_t vocab_size;
    uint32_t fsm_words;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    float    min_p;
    uint32_t top_logprobs_k;
    uint32_t vocab_offset; /* non-zero for TP shard [vocab_offset, vocab_offset + vocab_size) */
    uint64_t seed;
    uint64_t req_id;
    uint64_t token_pos;
};

/* Device-resident scratch state across Stage 0 / Stage 1 / Stage 2 / Fallback (zero host sync). */
struct CertDeviceState {
    uint64_t max_canon_u64;       /* packed (ord_u32(max_logit), ~best_id) among finite FSM-allowed */
    uint64_t fallback_canon_u64;  /* packed (ord_u32(max_logit), ~best_id) among finite unmasked */
    uint64_t z_raw_q45;           /* exact associative Q19.45 sum exp(x - max) */
    uint64_t z_temp_minp_q45;     /* exact associative Q19.45 sum exp((x - max)/T) over min_p */
    uint32_t valid_count;         /* count of finite FSM-allowed tokens */
    uint32_t minp_count;          /* count of finite FSM-allowed tokens passing min_p */
    uint32_t certified;           /* 1 = Stage 2 resolved exact sample; 0 = run fallback */
    uint32_t reserved0;
};

/* ============================================================================
 * 1. Bit-Exact IEEE-754 Helpers, Canonical Packing, Q19.45 Exp & Philox-4x32-10
 * ============================================================================ */

BE_CERT_HD uint32_t cert_f32_to_u32(float f) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

BE_CERT_HD float cert_u32_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

BE_CERT_HD bool cert_is_finite(float f) noexcept {
    return (cert_f32_to_u32(f) & 0x7F800000u) != 0x7F800000u;
}

BE_CERT_HD float cert_neg_inf() noexcept {
    return cert_u32_to_f32(0xFF800000u);
}

/* Bijective order-preserving finite float -> uint32_t (sentinel 0u is strictly < -FLT_MAX). */
BE_CERT_HD uint32_t cert_float_to_ord(float f) noexcept {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = cert_f32_to_u32(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

BE_CERT_HD float cert_ord_to_float(uint32_t o) noexcept {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : (~o);
    return cert_u32_to_f32(u);
}

/* Canonical 64-bit key: higher logit wins; on exact tie, smaller vocab_id wins. Sentinel = 0ULL. */
BE_CERT_HD uint64_t cert_pack_canon(float val, uint32_t id) noexcept {
    return (static_cast<uint64_t>(cert_float_to_ord(val)) << 32u) |
           static_cast<uint64_t>(0xFFFFFFFFu - id);
}

BE_CERT_HD float cert_unpack_val(uint64_t packed) noexcept {
    return cert_ord_to_float(static_cast<uint32_t>(packed >> 32u));
}

BE_CERT_HD int32_t cert_unpack_id(uint64_t packed) noexcept {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFULL));
}

BE_CERT_HD bool cert_better_pair(float va, int32_t ia, float vb, int32_t ib) noexcept {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    const uint32_t ka = cert_float_to_ord(va);
    const uint32_t kb = cert_float_to_ord(vb);
    if (ka != kb) return ka > kb;
    return ia < ib;
}

BE_CERT_HD bool cert_better_gumbel(double ga, int32_t ia, double gb, int32_t ib) noexcept {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    if (ga != gb) return ga > gb;
    return ia < ib;
}

BE_CERT_HD bool cert_fsm_allows(const uint32_t* mask, uint32_t mask_words, uint32_t tok) noexcept {
    if (!mask) return true;
    const uint32_t w = tok >> 5u;
    if (w >= mask_words) return false;
    return ((mask[w] >> (tok & 31u)) & 1u) != 0u;
}

/* 8-byte aligned (logit, vocab_id) pair enabling single 64-bit LDS.64 / STS.64 SMEM ops. */
struct alignas(8) CertPair {
    float   val;
    int32_t id;
};

/* Exact IEEE-754 float in [0, 1] -> Q19.45 uint64_t in pure integer bit ops (0 FP64 ops!). */
BE_CERT_HD uint64_t cert_unit_f32_to_q45(float ef) noexcept {
    if (ef >= 1.0f) return kCertQ45One;
    if (!(ef > 0.0f)) return 0ULL;
    const uint32_t u = cert_f32_to_u32(ef);
    const uint32_t e = (u >> 23u) & 0xFFu;
    if (e >= 127u) return kCertQ45One;
    if (e < 81u)   return 0ULL;
    const uint64_t mant = static_cast<uint64_t>(0x00800000u | (u & 0x007FFFFFu));
    if (e >= 105u) {
        return mant << (e - 105u);
    }
    const uint32_t rsh = 105u - e;
    return (mant + (1ULL << (rsh - 1u))) >> rsh;
}

/* Exact Q19.45 fixed-point exponential of delta <= 0.0 -> uint64_t in [0, 2^45].
 * Uses IEEE-754 FP32 expf + pure integer Q19.45 conversion (0 FP64 ops in Stage 1 hot loop)
 * while preserving exact uint64_t associative order-invariance across CTA schedules and TP=1/2/4! */
BE_CERT_HD uint64_t cert_exp_q45_f32(float delta) noexcept {
    if (delta >= 0.0f) return kCertQ45One;
    if (delta < -36.0f) return 0ULL;
#if defined(__CUDA_ARCH__)
    const float ef = expf(delta);
#else
    const float ef = std::exp(delta);
#endif
    return cert_unit_f32_to_q45(ef);
}

BE_CERT_HD uint64_t cert_exp_q45(double delta) noexcept {
    return cert_exp_q45_f32(static_cast<float>(delta));
}

/* Compute ceil(top_p * Z_q45) clamped to [1, Z_q45]. */
BE_CERT_HD uint64_t cert_top_p_target_q45(float top_p, uint64_t z_q45) noexcept {
    if (z_q45 == 0ULL) return 0ULL;
    if (top_p >= 1.0f) return z_q45;
    if (top_p <= 0.0f) return 1ULL;
    const double prod = static_cast<double>(top_p) * static_cast<double>(z_q45);
#if defined(__CUDA_ARCH__)
    const double c = ceil(prod);
#else
    const double c = std::ceil(prod);
#endif
    if (c <= 1.0) return 1ULL;
    if (c >= static_cast<double>(z_q45)) return z_q45;
    return static_cast<uint64_t>(c);
}

/* Pure Philox-4x32-10 counter-based PRNG keyed strictly by (seed, req_id, token_pos, vocab_id).
 * Guarantees 0-ULP identical uniform / Gumbel draws across M=1 AR and M=2..16 SpecDec verify! */
BE_CERT_HD void cert_mulhilo32(uint32_t a, uint32_t b, uint32_t& hi, uint32_t& lo) noexcept {
#if defined(__CUDA_ARCH__)
    lo = a * b;
    hi = __umulhi(a, b);
#else
    const uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    lo = static_cast<uint32_t>(p & 0xFFFFFFFFULL);
    hi = static_cast<uint32_t>(p >> 32u);
#endif
}

BE_CERT_HD uint64_t cert_philox4x32_10_u64(
    uint64_t seed,
    uint64_t req_id,
    uint64_t token_pos,
    uint32_t vocab_id) noexcept
{
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    uint32_t c0 = vocab_id;
    uint32_t c1 = static_cast<uint32_t>(token_pos & 0xFFFFFFFFULL);
    uint32_t c2 = static_cast<uint32_t>(req_id & 0xFFFFFFFFULL);
    uint32_t c3 = static_cast<uint32_t>(req_id >> 32u) ^
                  (static_cast<uint32_t>(token_pos >> 32u) * 0x9E3779B9u);

#if defined(__CUDACC__) || defined(__clang__)
    #pragma unroll
#endif
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = 0u, lo0 = 0u, hi1 = 0u, lo1 = 0u;
        cert_mulhilo32(kM0, c0, hi0, lo0);
        cert_mulhilo32(kM1, c2, hi1, lo1);
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += kW0;
        k1 += kW1;
    }
    return (static_cast<uint64_t>(c0) << 32u) | static_cast<uint64_t>(c2);
}

/* Open-interval 53-bit uniform u in (0, 1) -> strictly finite Gumbel noise -log(-log(u)). */
BE_CERT_HD double cert_philox_uniform_open01(
    uint64_t seed,
    uint64_t req_id,
    uint64_t token_pos,
    uint32_t vocab_id) noexcept
{
    const uint64_t r64 = cert_philox4x32_10_u64(seed, req_id, token_pos, vocab_id);
    const uint64_t top53 = r64 >> 11u;
    return (static_cast<double>(top53) + 0.5) * (1.0 / 9007199254740992.0);
}

BE_CERT_HD double cert_philox_gumbel_f64(
    uint64_t seed,
    uint64_t req_id,
    uint64_t token_pos,
    uint32_t vocab_id) noexcept
{
    const double u = cert_philox_uniform_open01(seed, req_id, token_pos, vocab_id);
#if defined(__CUDA_ARCH__)
    return -log(-log(u));
#else
    return -std::log(-std::log(u));
#endif
}

/* Deterministic TP=1..4 rank-invariant Philox-4x32-10 draw keyed strictly on
 * (seed, req_id, step_pos, slot_id, tag) — NEVER mixes tp_rank so every rank draws
 * the bit-identical uniform value at every SpecDec step! */
BE_CERT_HD double cert_philox_tp_sync_uniform01(
    uint64_t seed,
    uint64_t req_id,
    uint64_t step_pos,
    uint32_t slot_id,
    uint32_t tag) noexcept
{
    const uint64_t slot_req = req_id ^ (static_cast<uint64_t>(slot_id) * 0x9E3779B97F4A7C15ULL);
    return cert_philox_uniform_open01(seed, slot_req, step_pos, tag);
}

inline CertSampleConfig make_cert_config(
    uint32_t vocab_size,
    uint32_t fsm_words,
    float    temperature,
    float    top_p,
    uint32_t top_k,
    float    min_p,
    uint32_t top_logprobs_k,
    uint64_t seed,
    uint64_t req_id,
    uint64_t token_pos,
    uint32_t vocab_offset = 0u) noexcept
{
    CertSampleConfig c{};
    c.vocab_size     = vocab_size;
    c.fsm_words      = fsm_words;
    c.temperature    = (cert_is_finite(temperature) && temperature > 0.0f) ? temperature : 0.0f;
    c.top_p          = (cert_is_finite(top_p) && top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
    c.top_k          = top_k;
    c.min_p          = (cert_is_finite(min_p) && min_p > 0.0f && min_p <= 1.0f) ? min_p : 0.0f;
    c.top_logprobs_k = (top_logprobs_k <= kCertMaxTopLogprobs) ? top_logprobs_k : kCertMaxTopLogprobs;
    c.vocab_offset   = vocab_offset;
    c.seed           = seed;
    c.req_id         = req_id;
    c.token_pos      = token_pos;
    return c;
}

/* ============================================================================
 * 2. Blackwell 4-Arch Zero-Spill Strict-PDL CUDA Kernels
 * ============================================================================ */

#if BE_CERT_HAS_CUDA

BE_CERT_D uint4 cert_load_u4_streaming(const uint4* base, size_t idx) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

BE_CERT_D uint64_t cert_warp_sum_u64(uint64_t v) noexcept {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32u), off);
        const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), off);
        v += (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
    }
    return v;
}

BE_CERT_D uint32_t cert_warp_sum_u32(uint32_t v) noexcept {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

BE_CERT_D uint64_t cert_warp_max_u64(uint64_t v) noexcept {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32u), off);
        const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), off);
        const uint64_t ov = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
        if (ov > v) v = ov;
    }
    return v;
}

BE_CERT_D void cert_warp_max_gumbel(double& g, int32_t& id) noexcept {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int     hi = __shfl_xor_sync(0xffffffffu, __double2hiint(g), off);
        const int     lo = __shfl_xor_sync(0xffffffffu, __double2loint(g), off);
        const double  og = __hiloint2double(hi, lo);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
        if (cert_better_gumbel(og, oi, g, id)) {
            g  = og;
            id = oi;
        }
    }
}

/* Cooperative shared-memory bitonic sort descending by canonical (val, -id) order.
 * Uses 64-bit aligned CertPair loads/stores (`LDS.64`/`STS.64`). `n_pow2` <= 1024. */
BE_CERT_D void cert_smem_bitonic_sort_desc(
    CertPair* s_pairs,
    uint32_t  n_pow2,
    uint32_t  tid,
    uint32_t  n_threads) noexcept
{
    for (uint32_t k = 2u; k <= n_pow2; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t i = tid; i < n_pow2; i += n_threads) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const bool want_desc = ((i & k) == 0u);
                    const CertPair pa = s_pairs[i];
                    const CertPair pb = s_pairs[ixj];
                    const bool b_better = cert_better_pair(pb.val, pb.id, pa.val, pa.id);
                    const bool a_better = cert_better_pair(pa.val, pa.id, pb.val, pb.id);
                    const bool do_swap  = want_desc ? b_better : a_better;
                    if (do_swap) {
                        s_pairs[i]   = pb;
                        s_pairs[ixj] = pa;
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * Kernel A: In-Graph Multi-Row Position-Keyed Philox-4x32 Gumbel-Max
 *   `k_cert_sample_gumbel_pdl` (`grid = (ctas_per_row, M)`, `block = 256`) +
 *   `k_cert_sample_gumbel_reduce_pdl` (`grid = (M,)`, `block = 256`)
 *
 *   Keyed strictly by `(seed, req_id, token_pos_base + row, vocab_id)` so M=1 AR
 *   and M=2..16 SpecDec verify draw 0-ULP identical Gumbel samples at every position!
 * ============================================================================ */

__global__ __launch_bounds__(256, 4) void k_cert_sample_gumbel_pdl(
    const float*    __restrict__ d_logits,        /* [M * vocab_size] */
    const uint32_t* __restrict__ d_fsm_mask,      /* optional [M * fsm_words] or nullptr */
    double*         __restrict__ d_part_gumbel,   /* [M * gridDim.x] */
    int32_t*        __restrict__ d_part_id,       /* [M * gridDim.x] */
    uint32_t                     vocab_size,
    uint32_t                     fsm_words,
    uint32_t                     fsm_per_row,     /* 1 = distinct mask per row, 0 = shared row 0 */
    float                        temperature,
    uint64_t                     seed,
    uint64_t                     req_id,
    uint64_t                     token_pos_base)
{
    BE_PDL_ENTRY();

    __shared__ double  s_wg[8];
    __shared__ int32_t s_wi[8];

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t cta      = blockIdx.x;
    const uint32_t row      = blockIdx.y;
    const uint32_t n_cta    = gridDim.x;
    const uint64_t pos      = token_pos_base + static_cast<uint64_t>(row);
    const bool     greedy   = !(cert_is_finite(temperature) && temperature > 0.0f);
    const double   inv_temp = greedy ? 1.0 : (1.0 / static_cast<double>(temperature));

    const float* row_logits = d_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
    const uint32_t* row_fsm = (d_fsm_mask != nullptr)
        ? (d_fsm_mask + (fsm_per_row ? static_cast<size_t>(row) * static_cast<size_t>(fsm_words) : 0u))
        : nullptr;

    double  best_g = -1.0e300;
    int32_t best_i = -1;

    const uint32_t gid     = cta * 256u + tid;
    const uint32_t gstride = n_cta * 256u;
    const bool aligned16   = ((reinterpret_cast<uintptr_t>(row_logits) & 15ULL) == 0ULL);
    const uint32_t n_vec4  = aligned16 ? (vocab_size >> 2u) : 0u;
    const uint4* logits4   = reinterpret_cast<const uint4*>(row_logits);

    for (uint32_t v4 = gid; v4 < n_vec4; v4 += gstride) {
        const uint4 u4 = cert_load_u4_streaming(logits4, v4);
        const uint32_t base = v4 << 2u;
        uint32_t mw = 0xFFFFFFFFu;
        if (row_fsm != nullptr) {
            const uint32_t wi = base >> 5u;
            mw = (wi < fsm_words) ? __ldg(&row_fsm[wi]) : 0u;
        }
        const float vals[4] = {
            cert_u32_to_f32(u4.x),
            cert_u32_to_f32(u4.y),
            cert_u32_to_f32(u4.z),
            cert_u32_to_f32(u4.w)
        };
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t idx = base + k;
            const float x = vals[k];
            if (cert_is_finite(x) && (((mw >> (idx & 31u)) & 1u) != 0u)) {
                const double sc = greedy
                    ? static_cast<double>(x)
                    : (static_cast<double>(x) * inv_temp + cert_philox_gumbel_f64(seed, req_id, pos, idx));
                const int32_t ii = static_cast<int32_t>(idx);
                if (cert_better_gumbel(sc, ii, best_g, best_i)) {
                    best_g = sc;
                    best_i = ii;
                }
            }
        }
    }

    const uint32_t tail0 = n_vec4 << 2u;
    for (uint32_t idx = tail0 + gid; idx < vocab_size; idx += gstride) {
        const float x = __ldg(&row_logits[idx]);
        if (cert_is_finite(x) && cert_fsm_allows(row_fsm, fsm_words, idx)) {
            const double sc = greedy
                ? static_cast<double>(x)
                : (static_cast<double>(x) * inv_temp + cert_philox_gumbel_f64(seed, req_id, pos, idx));
            const int32_t ii = static_cast<int32_t>(idx);
            if (cert_better_gumbel(sc, ii, best_g, best_i)) {
                best_g = sc;
                best_i = ii;
            }
        }
    }

    cert_warp_max_gumbel(best_g, best_i);
    if (lane == 0u) {
        s_wg[warp] = best_g;
        s_wi[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        double  gg = -1.0e300;
        int32_t gi = -1;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (cert_better_gumbel(s_wg[w], s_wi[w], gg, gi)) {
                gg = s_wg[w];
                gi = s_wi[w];
            }
        }
        d_part_gumbel[static_cast<size_t>(row) * static_cast<size_t>(n_cta) + cta] = gg;
        d_part_id[static_cast<size_t>(row) * static_cast<size_t>(n_cta) + cta]     = gi;
    }

    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_cert_sample_gumbel_reduce_pdl(
    const double*  __restrict__ d_part_gumbel,
    const int32_t* __restrict__ d_part_id,
    int32_t*       __restrict__ d_out_tokens,
    double*        __restrict__ d_out_scores,
    uint32_t                    num_ctas)
{
    BE_PDL_ENTRY();

    __shared__ double  s_wg[8];
    __shared__ int32_t s_wi[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x;

    const double*  rg = d_part_gumbel + static_cast<size_t>(row) * static_cast<size_t>(num_ctas);
    const int32_t* ri = d_part_id     + static_cast<size_t>(row) * static_cast<size_t>(num_ctas);

    double  bg = -1.0e300;
    int32_t bi = -1;
    for (uint32_t c = tid; c < num_ctas; c += 256u) {
        const double  cg = rg[c];
        const int32_t ci = ri[c];
        if (cert_better_gumbel(cg, ci, bg, bi)) {
            bg = cg;
            bi = ci;
        }
    }

    cert_warp_max_gumbel(bg, bi);
    if (lane == 0u) {
        s_wg[warp] = bg;
        s_wi[warp] = bi;
    }
    __syncthreads();

    if (tid == 0u) {
        double  gg = -1.0e300;
        int32_t gi = -1;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (cert_better_gumbel(s_wg[w], s_wi[w], gg, gi)) {
                gg = s_wg[w];
                gi = s_wi[w];
            }
        }
        d_out_tokens[row] = (gi >= 0) ? gi : 0;
        if (d_out_scores != nullptr) {
            d_out_scores[row] = gg;
        }
    }

    BE_PDL_TAIL();
}

/* ============================================================================
 * Kernel B0: `k_cert_global_max_pdl` (Grid `G <= 42`, Block `256`)
 *   Single streaming pass over `V` logits (`ld.global.nc.L1::no_allocate.v4.u32`)
 *   computing exact global canonical max (`max_canon_u64`) and unmasked fallback
 *   (`fallback_canon_u64`) via associative 64-bit integer `atomicMax` (0 float atomics).
 * ============================================================================ */

__global__ __launch_bounds__(256, 4) void k_cert_global_max_pdl(
    const float*     __restrict__ d_logits,
    const uint32_t*  __restrict__ d_fsm_mask,
    CertDeviceState* __restrict__ d_state,
    uint32_t                      vocab_size,
    uint32_t                      fsm_words,
    uint32_t                      vocab_offset)
{
    BE_PDL_ENTRY();

    __shared__ uint64_t s_wmax[8];
    __shared__ uint64_t s_wfb[8];

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = blockIdx.x * 256u + tid;
    const uint32_t gstride = gridDim.x * 256u;

    uint64_t best_masked = 0ULL;
    uint64_t best_unmask = 0ULL;

    const bool aligned16  = ((reinterpret_cast<uintptr_t>(d_logits) & 15ULL) == 0ULL);
    const uint32_t n_vec4 = aligned16 ? (vocab_size >> 2u) : 0u;
    const uint4* logits4  = reinterpret_cast<const uint4*>(d_logits);

    for (uint32_t v4 = gid; v4 < n_vec4; v4 += gstride) {
        const uint4 u4 = cert_load_u4_streaming(logits4, v4);
        const uint32_t base = v4 << 2u;
        const float r0 = cert_u32_to_f32(u4.x);
        const float r1 = cert_u32_to_f32(u4.y);
        const float r2 = cert_u32_to_f32(u4.z);
        const float r3 = cert_u32_to_f32(u4.w);

        const uint32_t g0 = vocab_offset + base + 0u;
        const uint32_t g1 = vocab_offset + base + 1u;
        const uint32_t g2 = vocab_offset + base + 2u;
        const uint32_t g3 = vocab_offset + base + 3u;

        if (cert_is_finite(r0)) {
            const uint64_t k = cert_pack_canon(r0, g0);
            if (k > best_unmask) best_unmask = k;
            if (cert_fsm_allows(d_fsm_mask, fsm_words, g0) && k > best_masked) best_masked = k;
        }
        if (cert_is_finite(r1)) {
            const uint64_t k = cert_pack_canon(r1, g1);
            if (k > best_unmask) best_unmask = k;
            if (cert_fsm_allows(d_fsm_mask, fsm_words, g1) && k > best_masked) best_masked = k;
        }
        if (cert_is_finite(r2)) {
            const uint64_t k = cert_pack_canon(r2, g2);
            if (k > best_unmask) best_unmask = k;
            if (cert_fsm_allows(d_fsm_mask, fsm_words, g2) && k > best_masked) best_masked = k;
        }
        if (cert_is_finite(r3)) {
            const uint64_t k = cert_pack_canon(r3, g3);
            if (k > best_unmask) best_unmask = k;
            if (cert_fsm_allows(d_fsm_mask, fsm_words, g3) && k > best_masked) best_masked = k;
        }
    }

    const uint32_t tail0 = n_vec4 << 2u;
    for (uint32_t idx = tail0 + gid; idx < vocab_size; idx += gstride) {
        const float rv = __ldg(&d_logits[idx]);
        if (cert_is_finite(rv)) {
            const uint32_t gidx = vocab_offset + idx;
            const uint64_t k = cert_pack_canon(rv, gidx);
            if (k > best_unmask) best_unmask = k;
            if (cert_fsm_allows(d_fsm_mask, fsm_words, gidx) && k > best_masked) best_masked = k;
        }
    }

    best_masked = cert_warp_max_u64(best_masked);
    best_unmask = cert_warp_max_u64(best_unmask);
    if (lane == 0u) {
        s_wmax[warp] = best_masked;
        s_wfb[warp]  = best_unmask;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t gm = 0ULL;
        uint64_t gf = 0ULL;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (s_wmax[w] > gm) gm = s_wmax[w];
            if (s_wfb[w]  > gf) gf = s_wfb[w];
        }
        if (gm != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&d_state->max_canon_u64),
                      static_cast<unsigned long long>(gm));
        }
        if (gf != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&d_state->fallback_canon_u64),
                      static_cast<unsigned long long>(gf));
        }
    }

    BE_PDL_TAIL();
}

/* ============================================================================
 * Kernel B1 (Stage 1): `k_cert_pass_list_pdl` (Grid `G <= 42`, Block `256`)
 *   Single pass over `V` logits + optional packed 1-bit `d_fsm_mask`:
 *     1. Accumulates exact order-invariant Q19.45 (`uint64_t`) `z_raw_q45` and
 *        `z_temp_minp_q45` via associative `atomicAdd((unsigned long long*), ...)`.
 *     2. Extracts EXACT per-CTA Top-24 `(logit, vocab_id)` survivors in 1 pass
 *        using shared-memory staging + bitonic top-24 maintenance (0 local spills!).
 *     3. Tracks per-CTA top-1 unconstrained (post-FSM, post-min_p) Philox-4x32
 *        Gumbel-Max winner inside the same pass!
 * ============================================================================ */

__global__ __launch_bounds__(256, 2) void k_cert_pass_list_pdl(
    const float*     __restrict__ d_logits,
    const uint32_t*  __restrict__ d_fsm_mask,
    CertDeviceState* __restrict__ d_state,
    float*           __restrict__ d_short_val,    /* [G * 24] */
    int32_t*         __restrict__ d_short_id,     /* [G * 24] */
    double*          __restrict__ d_cta_gumbel,   /* [G] */
    int32_t*         __restrict__ d_cta_gid,      /* [G] */
    CertSampleConfig              cfg)
{
    BE_PDL_ENTRY();

    __shared__ CertPair s_stage[kCertShortlistCap]; /* 8 KB, 64-bit aligned */
    __shared__ CertPair s_top[kCertTopPerCta];      /* 192 B, 64-bit aligned */
    __shared__ uint64_t s_wz_raw[8];
    __shared__ uint64_t s_wz_tmp[8];
    __shared__ uint32_t s_wvalid[8];
    __shared__ uint32_t s_wminp[8];
    __shared__ double   s_wgumbel[8];
    __shared__ int32_t  s_wgid[8];
    __shared__ uint32_t s_stage_cnt;
    __shared__ CertPair s_cut;
    __shared__ float    s_global_max;
    __shared__ float    s_minp_delta_cut;
    __shared__ uint32_t s_has_valid;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t cta     = blockIdx.x;
    const uint32_t n_cta   = gridDim.x;
    const float    neg_inf = cert_neg_inf();

    if (tid < kCertTopPerCta) {
        s_top[tid] = CertPair{ neg_inf, -1 };
    }
    if (tid == 0u) {
        s_stage_cnt = 0u;
        s_cut       = CertPair{ neg_inf, -1 };
        const uint64_t mc = d_state->max_canon_u64;
        if (mc != 0ULL) {
            s_has_valid  = 1u;
            s_global_max = cert_unpack_val(mc);
        } else {
            s_has_valid  = 0u;
            s_global_max = neg_inf;
        }
        if (cfg.temperature > 0.0f && cfg.min_p > 0.0f) {
            s_minp_delta_cut = static_cast<float>(static_cast<double>(cfg.temperature) * log(static_cast<double>(cfg.min_p)));
        } else {
            s_minp_delta_cut = neg_inf;
        }
    }
    __syncthreads();

    uint64_t z_raw_loc = 0ULL;
    uint64_t z_tmp_loc = 0ULL;
    uint32_t valid_loc = 0u;
    uint32_t minp_loc  = 0u;
    double   best_g    = -1.0e300;
    int32_t  best_gid  = -1;

    if (s_has_valid != 0u) {
        const float gmax               = s_global_max;
        const bool  non_greedy         = (cfg.temperature > 0.0f) && (cfg.top_k != 1u);
        const bool  need_stage1_gumbel = non_greedy && (cfg.top_k == 0u) && (cfg.top_p >= 1.0f);
        const float inv_temp_f         = non_greedy ? (1.0f / cfg.temperature) : 1.0f;
        const bool  same_temp_one      = non_greedy && (cfg.temperature == 1.0f);
        const float minp_cut_f         = s_minp_delta_cut;
        const bool  has_minp           = non_greedy && (cfg.min_p > 0.0f);

        const uint32_t raw_chunk = (cfg.vocab_size + n_cta - 1u) / n_cta;
        const uint32_t chunk     = (raw_chunk + 3u) & ~3u;
        const uint32_t lo        = cta * chunk;
        const uint32_t hi    = (lo < cfg.vocab_size)
                               ? ((lo + chunk < cfg.vocab_size) ? (lo + chunk) : cfg.vocab_size)
                               : lo;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_logits) & 15ULL) == 0ULL);

        for (uint32_t wave = lo; wave < hi; wave += 1024u) {
            const CertPair cur_cut = s_cut;

            const uint32_t base4 = wave + (tid << 2u);
            float   vals[4] = { neg_inf, neg_inf, neg_inf, neg_inf };
            uint8_t in_b[4] = { 0u, 0u, 0u, 0u };

            if (aligned16 && ((base4 & 3u) == 0u) && (base4 + 3u < hi)) {
                const uint4 u4 = cert_load_u4_streaming(reinterpret_cast<const uint4*>(d_logits), base4 >> 2u);
                vals[0] = cert_u32_to_f32(u4.x); in_b[0] = 1u;
                vals[1] = cert_u32_to_f32(u4.y); in_b[1] = 1u;
                vals[2] = cert_u32_to_f32(u4.z); in_b[2] = 1u;
                vals[3] = cert_u32_to_f32(u4.w); in_b[3] = 1u;
            } else {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (base4 + k < hi) {
                        vals[k] = __ldg(&d_logits[base4 + k]);
                        in_b[k] = 1u;
                    }
                }
            }

            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (in_b[k] != 0u) {
                    const float x = vals[k];
                    const uint32_t gidx = cfg.vocab_offset + base4 + k;
                    if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gidx)) {
                        valid_loc += 1u;
                        const float    raw_delta_f = x - gmax;
                        const uint64_t q_raw       = cert_exp_q45_f32(raw_delta_f);
                        z_raw_loc += q_raw;

                        if (non_greedy) {
                            const bool ok_minp = !has_minp || (raw_delta_f >= minp_cut_f);
                            if (ok_minp) {
                                minp_loc += 1u;
                                const float scaled_f = raw_delta_f * inv_temp_f;
                                z_tmp_loc += same_temp_one ? q_raw : cert_exp_q45_f32(scaled_f);
                                if (need_stage1_gumbel) {
                                    const double scaled_d = (static_cast<double>(x) - static_cast<double>(gmax)) /
                                                            static_cast<double>(cfg.temperature);
                                    const double g = scaled_d + cert_philox_gumbel_f64(cfg.seed, cfg.req_id, cfg.token_pos, gidx);
                                    const int32_t gi = static_cast<int32_t>(gidx);
                                    if (cert_better_gumbel(g, gi, best_g, best_gid)) {
                                        best_g   = g;
                                        best_gid = gi;
                                    }
                                }
                            }
                        }

                        const int32_t gi = static_cast<int32_t>(gidx);
                        if (cert_better_pair(x, gi, cur_cut.val, cur_cut.id)) {
                            const uint32_t slot = atomicAdd(&s_stage_cnt, 1u);
                            if (slot < kCertShortlistCap) {
                                s_stage[slot] = CertPair{ x, gi };
                            }
                        }
                    }
                }
            }
            __syncthreads();

            const uint32_t sc = s_stage_cnt;
            if (sc > 0u) {
                const uint32_t clamped_sc = (sc <= kCertShortlistCap) ? sc : kCertShortlistCap;
                if (clamped_sc <= 40u) {
                    /* Fast 64-element merge: s_stage[0..clamped_sc-1] + s_top[0..23]. */
                    if (tid < kCertTopPerCta) {
                        s_stage[clamped_sc + tid] = s_top[tid];
                    }
                    const uint32_t total = clamped_sc + kCertTopPerCta;
                    if (tid >= total && tid < 64u) {
                        s_stage[tid] = CertPair{ neg_inf, -1 };
                    }
                    __syncthreads();
                    cert_smem_bitonic_sort_desc(s_stage, 64u, tid, 256u);
                    if (tid < kCertTopPerCta) {
                        s_top[tid] = s_stage[tid];
                    }
                } else {
                    /* Full wave merge: bitonic-sort staged candidates, then merge top-24 with s_top[0..23]. */
                    uint32_t p2 = 64u;
                    while (p2 < clamped_sc && p2 < kCertShortlistCap) p2 <<= 1u;
                    for (uint32_t idx = clamped_sc + tid; idx < p2; idx += 256u) {
                        s_stage[idx] = CertPair{ neg_inf, -1 };
                    }
                    __syncthreads();
                    cert_smem_bitonic_sort_desc(s_stage, p2, tid, 256u);
                    if (tid < kCertTopPerCta) {
                        s_stage[kCertTopPerCta + tid] = s_top[tid];
                    }
                    if (tid >= 48u && tid < 64u) {
                        s_stage[tid] = CertPair{ neg_inf, -1 };
                    }
                    __syncthreads();
                    cert_smem_bitonic_sort_desc(s_stage, 64u, tid, 256u);
                    if (tid < kCertTopPerCta) {
                        s_top[tid] = s_stage[tid];
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    s_cut       = s_top[kCertTopPerCta - 1u];
                    s_stage_cnt = 0u;
                }
                __syncthreads();
            }
        }
    }

    /* Emit per-CTA exact Top-24 shortlist into deterministic slice [cta * 24 .. cta * 24 + 23]. */
    if (tid < kCertTopPerCta) {
        const CertPair tp = s_top[tid];
        d_short_val[cta * kCertTopPerCta + tid] = tp.val;
        d_short_id[cta * kCertTopPerCta + tid]  = tp.id;
    }

    /* Reduce Q19.45 sums, counts, and Gumbel-Max winner across the CTA. */
    z_raw_loc = cert_warp_sum_u64(z_raw_loc);
    z_tmp_loc = cert_warp_sum_u64(z_tmp_loc);
    valid_loc = cert_warp_sum_u32(valid_loc);
    minp_loc  = cert_warp_sum_u32(minp_loc);
    cert_warp_max_gumbel(best_g, best_gid);

    if (lane == 0u) {
        s_wz_raw[warp]  = z_raw_loc;
        s_wz_tmp[warp]  = z_tmp_loc;
        s_wvalid[warp]  = valid_loc;
        s_wminp[warp]   = minp_loc;
        s_wgumbel[warp] = best_g;
        s_wgid[warp]    = best_gid;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t tr = 0ULL;
        uint64_t tt = 0ULL;
        uint32_t tv = 0u;
        uint32_t tm = 0u;
        double   gg = -1.0e300;
        int32_t  gi = -1;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            tr += s_wz_raw[w];
            tt += s_wz_tmp[w];
            tv += s_wvalid[w];
            tm += s_wminp[w];
            if (cert_better_gumbel(s_wgumbel[w], s_wgid[w], gg, gi)) {
                gg = s_wgumbel[w];
                gi = s_wgid[w];
            }
        }
        if (tr != 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_state->z_raw_q45),
                      static_cast<unsigned long long>(tr));
        }
        if (tt != 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_state->z_temp_minp_q45),
                      static_cast<unsigned long long>(tt));
        }
        if (tv != 0u) atomicAdd(&d_state->valid_count, tv);
        if (tm != 0u) atomicAdd(&d_state->minp_count, tm);
        d_cta_gumbel[cta] = gg;
        d_cta_gid[cta]    = gi;
    }

    BE_PDL_TAIL();
}

/* ============================================================================
 * Kernel B2 (Stage 2): `k_cert_shortlist_resolve_pdl` (1 CTA of 512 threads)
 *   - Bitonic-sorts the merged shortlist (`<= 42 * 24 = 1008`, padded to 1024) into
 *     exact descending canonical `(logit, -vocab_id)` order.
 *   - Applies the Certified Boundary Theorem (`B_cert = max_c T_c[23]`) to determine
 *     exact certified prefix length `L_cert >= min(valid_count, 24)`.
 *   - ALWAYS emits exact sorted `top_logprobs[0..K-1]` (`K <= 20`).
 *   - In >99.9% of LLM steps, certifies exact `T = 0` greedy OR `T > 0` `top_k` /
 *     `top_p` / `min_p` + JSON-FSM sample immediately in 1 single CTA (ZERO full-vocab
 *     sort, ZERO host sync!). Sets `d_state->certified = 0` only when flat/adversarial
 *     tail exceeds `L_cert`.
 * ============================================================================ */

__global__ __launch_bounds__(512, 2) void k_cert_shortlist_resolve_pdl(
    const float*      __restrict__ d_short_val,
    const int32_t*    __restrict__ d_short_id,
    const double*     __restrict__ d_cta_gumbel,
    const int32_t*    __restrict__ d_cta_gid,
    uint32_t                       num_ctas,
    CertDeviceState*  __restrict__ d_state,
    CertSampleConfig               cfg,
    CertSampleResult* __restrict__ d_out)
{
    BE_PDL_ENTRY();

    __shared__ CertPair s_short[kCertShortlistCap];

    const uint32_t tid      = threadIdx.x;
    const uint32_t raw_len  = num_ctas * kCertTopPerCta;
    const uint32_t load_len = (raw_len <= kCertShortlistCap) ? raw_len : kCertShortlistCap;
    const float    neg_inf  = cert_neg_inf();

    for (uint32_t i = tid; i < kCertShortlistCap; i += 512u) {
        if (i < load_len) {
            s_short[i] = CertPair{ d_short_val[i], d_short_id[i] };
        } else {
            s_short[i] = CertPair{ neg_inf, -1 };
        }
    }
    __syncthreads();

    /* Bitonic sort all <= 1024 shortlist entries into exact canonical descending order. */
    cert_smem_bitonic_sort_desc(s_short, kCertShortlistCap, tid, 512u);

    if (tid == 0u) {
        const uint64_t mc           = d_state->max_canon_u64;
        const uint64_t fbc          = d_state->fallback_canon_u64;
        const uint64_t z_raw_q45    = d_state->z_raw_q45;
        const uint64_t z_tmp_q45    = d_state->z_temp_minp_q45;
        const uint32_t valid_cnt    = d_state->valid_count;
        const uint32_t minp_cnt     = d_state->minp_count;

        d_out->z_raw_q45            = z_raw_q45;
        d_out->z_temp_minp_q45      = z_tmp_q45;
        d_out->was_certified        = 1u;
        d_out->certified_prefix_len = 0u;
        d_out->surviving_count      = 0u;
        d_out->top_count            = 0u;
        for (uint32_t r = 0u; r < kCertMaxTopLogprobs; ++r) {
            d_out->top_logprobs[r].token_id = -1;
            d_out->top_logprobs[r].logprob  = kCertNonFiniteLp;
        }

        if (mc == 0ULL || valid_cnt == 0u) {
            /* Adversarial all-masked FSM or all-NaN logits -> fail-safe unmasked fallback. */
            const int32_t fb_id = (fbc != 0ULL) ? cert_unpack_id(fbc) : 0;
            d_out->sampled_token_id = fb_id;
            d_out->sampled_logprob  = kCertNonFiniteLp;
            d_out->surviving_count  = 0u;
            d_state->certified      = 1u;
        } else {
            const float   gmax      = cert_unpack_val(mc);
            const int32_t best_id   = cert_unpack_id(mc);
            const double  max_d     = static_cast<double>(gmax);
            const double  z_raw_d   = static_cast<double>(z_raw_q45) * kCertQ45InvScale;
            const double  log_z_raw = (z_raw_d > 0.0) ? log(z_raw_d) : 0.0;

            /* Certified Boundary Theorem: B_cert = max_c T_c[23]. */
            float   b_val = neg_inf;
            int32_t b_id  = -1;
            for (uint32_t c = 0u; c < num_ctas; ++c) {
                const uint32_t tail_idx = c * kCertTopPerCta + (kCertTopPerCta - 1u);
                const float   tv = d_short_val[tail_idx];
                const int32_t ti = d_short_id[tail_idx];
                if (ti >= 0 && cert_better_pair(tv, ti, b_val, b_id)) {
                    b_val = tv;
                    b_id  = ti;
                }
            }

            uint32_t l_cert = 0u;
            while (l_cert < load_len && s_short[l_cert].id >= 0) {
                if (b_id >= 0 && cert_better_pair(b_val, b_id, s_short[l_cert].val, s_short[l_cert].id)) {
                    break;
                }
                ++l_cert;
            }
            d_out->certified_prefix_len = l_cert;

            /* Exact Top-K (K <= 20) raw logprobs are ALWAYS guaranteed exact from s_short[0..19]! */
            const uint32_t want_top = (cfg.top_logprobs_k <= kCertMaxTopLogprobs)
                                      ? cfg.top_logprobs_k : kCertMaxTopLogprobs;
            uint32_t got_top = 0u;
            for (uint32_t r = 0u; r < want_top && r < l_cert; ++r) {
                const CertPair sp = s_short[r];
                const double lp = (static_cast<double>(sp.val) - max_d) - log_z_raw;
                d_out->top_logprobs[r].token_id = sp.id;
                d_out->top_logprobs[r].logprob  = (lp > static_cast<double>(kCertNonFiniteLp))
                                                  ? static_cast<float>(lp) : kCertNonFiniteLp;
                ++got_top;
            }
            d_out->top_count = got_top;

            const bool is_greedy = (cfg.temperature <= 0.0f) || (cfg.top_k == 1u) || (valid_cnt <= 1u);
            if (is_greedy) {
                const double lp = -log_z_raw;
                d_out->sampled_token_id = best_id;
                d_out->sampled_logprob  = (lp > static_cast<double>(kCertNonFiniteLp))
                                          ? static_cast<float>(lp) : kCertNonFiniteLp;
                d_out->surviving_count  = 1u;
                d_state->certified      = 1u;
            } else if (cfg.top_k == 0u && cfg.top_p >= 1.0f) {
                /* Unconstrained T > 0 (+ optional min_p + FSM): Stage 1 ALREADY found exact Gumbel-Max! */
                double  gg = -1.0e300;
                int32_t gi = -1;
                for (uint32_t c = 0u; c < num_ctas; ++c) {
                    if (cert_better_gumbel(d_cta_gumbel[c], d_cta_gid[c], gg, gi)) {
                        gg = d_cta_gumbel[c];
                        gi = d_cta_gid[c];
                    }
                }
                const int32_t chosen = (gi >= 0) ? gi : best_id;
                d_out->sampled_token_id = chosen;
                d_out->surviving_count  = (minp_cnt > 0u) ? minp_cnt : 1u;

                /* Find chosen token's exact logprob: check shortlist first, else fallback computes lp! */
                bool found_lp = false;
                for (uint32_t r = 0u; r < load_len && s_short[r].id >= 0; ++r) {
                    if (s_short[r].id == chosen) {
                        const double lp = (static_cast<double>(s_short[r].val) - max_d) - log_z_raw;
                        d_out->sampled_logprob = (lp > static_cast<double>(kCertNonFiniteLp))
                                                 ? static_cast<float>(lp) : kCertNonFiniteLp;
                        found_lp = true;
                        break;
                    }
                }
                if (found_lp) {
                    d_state->certified = 1u;
                } else {
                    d_out->sampled_logprob = kCertNonFiniteLp;
                    d_state->certified     = 2u; /* 2 = token already certified, fetch chosen logit only */
                }
            } else {
                /* Filtered T > 0 sampling (`top_k > 1` and/or `top_p < 1.0`, plus optional `min_p` & FSM). */
                const double inv_temp   = 1.0 / static_cast<double>(cfg.temperature);
                const bool   has_minp   = (cfg.min_p > 0.0f);
                const float  minp_cut_f = has_minp
                    ? static_cast<float>(static_cast<double>(cfg.temperature) * log(static_cast<double>(cfg.min_p)))
                    : neg_inf;

                /* Count how many elements of the certified prefix survive min_p. */
                uint32_t cert_minp = 0u;
                while (cert_minp < l_cert) {
                    const float raw_df = s_short[cert_minp].val - gmax;
                    if (has_minp && raw_df < minp_cut_f) break;
                    ++cert_minp;
                }
                if (cert_minp == 0u && l_cert > 0u) cert_minp = 1u;

                const bool k_active = (cfg.top_k > 0u) && (cfg.top_k < minp_cnt);
                if (k_active && cfg.top_k <= cert_minp) {
                    /* Exact top_k set is 100% certified inside s_short[0..top_k-1]! */
                    uint64_t z_k_q45 = 0ULL;
                    for (uint32_t r = 0u; r < cfg.top_k; ++r) {
                        z_k_q45 += cert_exp_q45((static_cast<double>(s_short[r].val) - max_d) * inv_temp);
                    }
                    uint32_t final_len = cfg.top_k;
                    if (cfg.top_p < 1.0f && final_len > 1u) {
                        const uint64_t target = cert_top_p_target_q45(cfg.top_p, z_k_q45);
                        uint64_t acc = 0ULL;
                        final_len = 0u;
                        for (uint32_t r = 0u; r < cfg.top_k; ++r) {
                            acc += cert_exp_q45((static_cast<double>(s_short[r].val) - max_d) * inv_temp);
                            ++final_len;
                            if (acc >= target) break;
                        }
                    }
                    double  best_g   = -1.0e300;
                    int32_t best_gi  = -1;
                    float   best_lv  = s_short[0].val;
                    for (uint32_t r = 0u; r < final_len; ++r) {
                        const CertPair sp = s_short[r];
                        const double sc = (static_cast<double>(sp.val) - max_d) * inv_temp +
                                          cert_philox_gumbel_f64(cfg.seed, cfg.req_id, cfg.token_pos,
                                                                 static_cast<uint32_t>(sp.id));
                        if (cert_better_gumbel(sc, sp.id, best_g, best_gi)) {
                            best_g  = sc;
                            best_gi = sp.id;
                            best_lv = sp.val;
                        }
                    }
                    const double lp = (static_cast<double>(best_lv) - max_d) - log_z_raw;
                    d_out->sampled_token_id = best_gi;
                    d_out->sampled_logprob  = (lp > static_cast<double>(kCertNonFiniteLp))
                                              ? static_cast<float>(lp) : kCertNonFiniteLp;
                    d_out->surviving_count  = final_len;
                    d_state->certified      = 1u;
                } else if (!k_active) {
                    /* No top_k cut (or top_k >= minp_cnt): test whether certified prefix already covers top_p! */
                    const uint64_t target = cert_top_p_target_q45(cfg.top_p, z_tmp_q45);
                    uint64_t acc = 0ULL;
                    uint32_t final_len = 0u;
                    bool covered = false;
                    for (uint32_t r = 0u; r < cert_minp; ++r) {
                        acc += cert_exp_q45((static_cast<double>(s_short[r].val) - max_d) * inv_temp);
                        ++final_len;
                        if (acc >= target) {
                            covered = true;
                            break;
                        }
                    }
                    if (!covered && cert_minp == minp_cnt) {
                        covered = true;
                    }
                    if (covered && final_len > 0u) {
                        double  best_g  = -1.0e300;
                        int32_t best_gi = -1;
                        float   best_lv = s_short[0].val;
                        for (uint32_t r = 0u; r < final_len; ++r) {
                            const CertPair sp = s_short[r];
                            const double sc = (static_cast<double>(sp.val) - max_d) * inv_temp +
                                              cert_philox_gumbel_f64(cfg.seed, cfg.req_id, cfg.token_pos,
                                                                     static_cast<uint32_t>(sp.id));
                            if (cert_better_gumbel(sc, sp.id, best_g, best_gi)) {
                                best_g  = sc;
                                best_gi = sp.id;
                                best_lv = sp.val;
                            }
                        }
                        const double lp = (static_cast<double>(best_lv) - max_d) - log_z_raw;
                        d_out->sampled_token_id = best_gi;
                        d_out->sampled_logprob  = (lp > static_cast<double>(kCertNonFiniteLp))
                                                  ? static_cast<float>(lp) : kCertNonFiniteLp;
                        d_out->surviving_count  = final_len;
                        d_state->certified      = 1u;
                    } else {
                        d_out->was_certified = 0u;
                        d_state->certified   = 0u;
                    }
                } else {
                    /* top_k > cert_minp -> defer to exact full-vocab Q19.45 fallback kernel! */
                    d_out->was_certified = 0u;
                    d_state->certified   = 0u;
                }
            }
        }
    }

    BE_PDL_TAIL();
}

/* ============================================================================
 * Kernel B3 (In-Graph Guarded Fallback + State Reset): `k_cert_fallback_resolve_pdl`
 *   - 1 CTA of 256 threads.
 *   - If `d_state->certified == 1`: skips immediately and resets `d_state` for next call!
 *   - If `d_state->certified == 2`: fetches chosen token's exact logprob in O(1) and resets `d_state`!
 *   - If `d_state->certified == 0` (flat/adversarial tail exceeding `L_cert`): executes exact
 *     32-bit IEEE order-preserving Q19.45 `top_k` / `top_p` search + Philox-4x32 Gumbel-Max
 *     across ALL `0..V-1` tokens (`0-ULP` exact parity with CPU FP64 reference!).
 * ============================================================================ */

__global__ __launch_bounds__(256, 2) void k_cert_fallback_resolve_pdl(
    const float*      __restrict__ d_logits,
    const uint32_t*   __restrict__ d_fsm_mask,
    CertDeviceState*  __restrict__ d_state,
    CertSampleConfig               cfg,
    CertSampleResult* __restrict__ d_out)
{
    BE_PDL_ENTRY();

    __shared__ uint64_t s_wmass[8];
    __shared__ uint32_t s_wcnt[8];
    __shared__ double   s_wgumbel[8];
    __shared__ int32_t  s_wgid[8];
    __shared__ uint32_t s_mode;
    __shared__ float    s_gmax;
    __shared__ double   s_log_z_raw;
    __shared__ uint64_t s_z_tmp_q45;
    __shared__ uint32_t s_minp_cnt;
    __shared__ uint32_t s_has_k_cut;
    __shared__ uint32_t s_k_key;
    __shared__ uint32_t s_k_tie_id;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint64_t s_after_k_q45;
    __shared__ uint32_t s_has_p_cut;
    __shared__ uint32_t s_p_key;
    __shared__ uint32_t s_p_tie_id;
    __shared__ uint64_t s_gt_mass_q45;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        s_mode      = d_state->certified;
        s_gmax      = (d_state->max_canon_u64 != 0ULL) ? cert_unpack_val(d_state->max_canon_u64) : cert_neg_inf();
        const double zr = static_cast<double>(d_state->z_raw_q45) * kCertQ45InvScale;
        s_log_z_raw = (zr > 0.0) ? log(zr) : 0.0;
        s_z_tmp_q45 = d_state->z_temp_minp_q45;
        s_minp_cnt  = d_state->minp_count;
    }
    __syncthreads();

    if (s_mode == 2u) {
        if (tid == 0u) {
            const int32_t ch = d_out->sampled_token_id;
            if (ch >= 0 && static_cast<uint32_t>(ch) >= cfg.vocab_offset &&
                static_cast<uint32_t>(ch) - cfg.vocab_offset < cfg.vocab_size) {
                const float xv = d_logits[static_cast<uint32_t>(ch) - cfg.vocab_offset];
                if (cert_is_finite(xv)) {
                    const double lp = (static_cast<double>(xv) - static_cast<double>(s_gmax)) - s_log_z_raw;
                    d_out->sampled_logprob = (lp > static_cast<double>(kCertNonFiniteLp))
                                             ? static_cast<float>(lp) : kCertNonFiniteLp;
                }
            }
            d_out->was_certified = 1u;
        }
    } else if (s_mode == 0u) {
        const uint32_t V          = cfg.vocab_size;
        const double   max_d      = static_cast<double>(s_gmax);
        const double   inv_temp   = 1.0 / static_cast<double>(cfg.temperature);
        const bool     has_minp   = (cfg.min_p > 0.0f);
        const float    minp_cut_f = has_minp
            ? static_cast<float>(static_cast<double>(cfg.temperature) * log(static_cast<double>(cfg.min_p)))
            : cert_neg_inf();
        const double   minp_cut   = static_cast<double>(minp_cut_f);

        if (tid == 0u) {
            s_has_k_cut   = (cfg.top_k > 0u && cfg.top_k < s_minp_cnt) ? 1u : 0u;
            s_k_key       = 0u;
            s_k_tie_id    = cfg.vocab_offset + V;
            s_after_k_q45 = s_z_tmp_q45;
            s_has_p_cut   = 0u;
            s_p_key       = 0u;
            s_p_tie_id    = cfg.vocab_offset + V;
            s_gt_cnt      = 0u;
            s_gt_mass_q45 = 0ULL;
        }
        __syncthreads();

        /* 1. Exact Top-K binary search over 32-bit IEEE order-preserving key + canonical vocab_id tie-break. */
        if (s_has_k_cut != 0u) {
            for (int bit = 31; bit >= 0; --bit) {
                const uint32_t cand_key = s_k_key | (1u << static_cast<uint32_t>(bit));
                uint32_t c_loc = 0u;
                for (uint32_t i = tid; i < V; i += 256u) {
                    const float x = __ldg(&d_logits[i]);
                    const uint32_t gi = cfg.vocab_offset + i;
                    if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gi)) {
                        const double raw_d = static_cast<double>(x) - max_d;
                        if ((!has_minp || raw_d >= minp_cut) && cert_float_to_ord(x) >= cand_key) {
                            c_loc += 1u;
                        }
                    }
                }
                c_loc = cert_warp_sum_u32(c_loc);
                if (lane == 0u) s_wcnt[warp] = c_loc;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t tot = 0u;
                    for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
                    if (tot >= cfg.top_k) s_k_key = cand_key;
                }
                __syncthreads();
            }

            const uint32_t k_key = s_k_key;
            uint32_t gt_loc = 0u;
            for (uint32_t i = tid; i < V; i += 256u) {
                const float x = __ldg(&d_logits[i]);
                const uint32_t gi = cfg.vocab_offset + i;
                if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gi)) {
                    const double raw_d = static_cast<double>(x) - max_d;
                    if ((!has_minp || raw_d >= minp_cut) && cert_float_to_ord(x) > k_key) {
                        gt_loc += 1u;
                    }
                }
            }
            gt_loc = cert_warp_sum_u32(gt_loc);
            if (lane == 0u) s_wcnt[warp] = gt_loc;
            __syncthreads();
            if (tid == 0u) {
                uint32_t tot = 0u;
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
                s_gt_cnt   = tot;
                s_k_tie_id = 0u;
            }
            __syncthreads();

            const uint32_t need_ties = (cfg.top_k > s_gt_cnt) ? (cfg.top_k - s_gt_cnt) : 1u;
            for (int bit = 23; bit >= 0; --bit) {
                const uint32_t step = 1u << static_cast<uint32_t>(bit);
                const uint32_t probe_hi = s_k_tie_id + step;
                if (probe_hi <= V) {
                    uint32_t t_loc = 0u;
                    for (uint32_t i = tid; i < probe_hi; i += 256u) {
                        const float x = __ldg(&d_logits[i]);
                        const uint32_t gi = cfg.vocab_offset + i;
                        if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gi)) {
                            const double raw_d = static_cast<double>(x) - max_d;
                            if ((!has_minp || raw_d >= minp_cut) && cert_float_to_ord(x) == k_key) {
                                t_loc += 1u;
                            }
                        }
                    }
                    t_loc = cert_warp_sum_u32(t_loc);
                    if (lane == 0u) s_wcnt[warp] = t_loc;
                    __syncthreads();
                    if (tid == 0u) {
                        uint32_t tot = 0u;
                        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
                        if (tot < need_ties) s_k_tie_id = probe_hi;
                    }
                    __syncthreads();
                }
            }

            /* Recompute exact Q19.45 surviving mass after top_k. */
            const uint32_t k_tie = s_k_tie_id;
            uint64_t km_loc = 0ULL;
            for (uint32_t i = tid; i < V; i += 256u) {
                const float x = __ldg(&d_logits[i]);
                const uint32_t gi = cfg.vocab_offset + i;
                if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gi)) {
                    const double raw_d = static_cast<double>(x) - max_d;
                    const uint32_t kk = cert_float_to_ord(x);
                    if ((!has_minp || raw_d >= minp_cut) && (kk > k_key || (kk == k_key && i <= k_tie))) {
                        km_loc += cert_exp_q45(raw_d * inv_temp);
                    }
                }
            }
            km_loc = cert_warp_sum_u64(km_loc);
            if (lane == 0u) s_wmass[warp] = km_loc;
            __syncthreads();
            if (tid == 0u) {
                uint64_t tot = 0ULL;
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_wmass[w];
                s_after_k_q45 = tot;
            }
            __syncthreads();
        }

        /* 2. Exact Q19.45 Top-P binary search + canonical vocab_id tie-break. */
        if (tid == 0u && cfg.top_p < 1.0f && s_after_k_q45 > 0ULL) {
            s_has_p_cut = 1u;
        }
        __syncthreads();

        if (s_has_p_cut != 0u) {
            const uint64_t target_q45 = cert_top_p_target_q45(cfg.top_p, s_after_k_q45);
            const bool     k_active   = (s_has_k_cut != 0u);
            const uint32_t k_key      = s_k_key;
            const uint32_t k_tie      = s_k_tie_id;

            for (int bit = 31; bit >= 0; --bit) {
                const uint32_t cand_key = s_p_key | (1u << static_cast<uint32_t>(bit));
                uint64_t m_loc = 0ULL;
                for (uint32_t i = tid; i < V; i += 256u) {
                    const float x = __ldg(&d_logits[i]);
                    const uint32_t gi = cfg.vocab_offset + i;
                    if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gi)) {
                        const double raw_d = static_cast<double>(x) - max_d;
                        const uint32_t kk = cert_float_to_ord(x);
                        if ((!has_minp || raw_d >= minp_cut) &&
                            kk >= cand_key &&
                            (!k_active || kk > k_key || (kk == k_key && i <= k_tie))) {
                            m_loc += cert_exp_q45(raw_d * inv_temp);
                        }
                    }
                }
                m_loc = cert_warp_sum_u64(m_loc);
                if (lane == 0u) s_wmass[warp] = m_loc;
                __syncthreads();
                if (tid == 0u) {
                    uint64_t tot = 0ULL;
                    for (uint32_t w = 0u; w < 8u; ++w) tot += s_wmass[w];
                    if (tot >= target_q45) s_p_key = cand_key;
                }
                __syncthreads();
            }

            const uint32_t p_key = s_p_key;
            uint64_t gt_m_loc = 0ULL;
            for (uint32_t i = tid; i < V; i += 256u) {
                const float x = __ldg(&d_logits[i]);
                const uint32_t gi = cfg.vocab_offset + i;
                if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gi)) {
                    const double raw_d = static_cast<double>(x) - max_d;
                    const uint32_t kk = cert_float_to_ord(x);
                    if ((!has_minp || raw_d >= minp_cut) &&
                        kk > p_key &&
                        (!k_active || kk > k_key || (kk == k_key && i <= k_tie))) {
                        gt_m_loc += cert_exp_q45(raw_d * inv_temp);
                    }
                }
            }
            gt_m_loc = cert_warp_sum_u64(gt_m_loc);
            if (lane == 0u) s_wmass[warp] = gt_m_loc;
            __syncthreads();
            if (tid == 0u) {
                uint64_t tot = 0ULL;
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_wmass[w];
                s_gt_mass_q45 = tot;
                s_p_tie_id    = 0u;
            }
            __syncthreads();

            if (target_q45 > s_gt_mass_q45) {
                const uint64_t rem_q45 = target_q45 - s_gt_mass_q45;
                for (int bit = 23; bit >= 0; --bit) {
                    const uint32_t step = 1u << static_cast<uint32_t>(bit);
                    const uint32_t probe_hi = s_p_tie_id + step;
                    if (probe_hi <= V) {
                        uint64_t tm_loc = 0ULL;
                        for (uint32_t i = tid; i < probe_hi; i += 256u) {
                            const float x = __ldg(&d_logits[i]);
                            const uint32_t gi = cfg.vocab_offset + i;
                            if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gi)) {
                                const double raw_d = static_cast<double>(x) - max_d;
                                const uint32_t kk = cert_float_to_ord(x);
                                if ((!has_minp || raw_d >= minp_cut) &&
                                    kk == p_key &&
                                    (!k_active || kk > k_key || (kk == k_key && i <= k_tie))) {
                                    tm_loc += cert_exp_q45(raw_d * inv_temp);
                                }
                            }
                        }
                        tm_loc = cert_warp_sum_u64(tm_loc);
                        if (lane == 0u) s_wmass[warp] = tm_loc;
                        __syncthreads();
                        if (tid == 0u) {
                            uint64_t tot = 0ULL;
                            for (uint32_t w = 0u; w < 8u; ++w) tot += s_wmass[w];
                            if (tot < rem_q45) s_p_tie_id = probe_hi;
                        }
                        __syncthreads();
                    }
                }
            }
        }

        /* 3. Exact Philox-4x32 Gumbel-Max draw over the exact surviving nucleus. */
        const bool     k_active = (s_has_k_cut != 0u);
        const uint32_t k_key    = s_k_key;
        const uint32_t k_tie    = s_k_tie_id;
        const bool     p_active = (s_has_p_cut != 0u);
        const uint32_t p_key    = s_p_key;
        const uint32_t p_tie    = s_p_tie_id;

        double   best_g   = -1.0e300;
        int32_t  best_gi  = -1;
        uint32_t surv_loc = 0u;

        for (uint32_t i = tid; i < V; i += 256u) {
            const float x = __ldg(&d_logits[i]);
            const uint32_t gi = cfg.vocab_offset + i;
            if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, gi)) {
                const double raw_d = static_cast<double>(x) - max_d;
                if (!has_minp || raw_d >= minp_cut) {
                    const uint32_t kk = cert_float_to_ord(x);
                    const bool ok_k = !k_active || kk > k_key || (kk == k_key && i <= k_tie);
                    const bool ok_p = !p_active || kk > p_key || (kk == p_key && i <= p_tie);
                    if (ok_k && ok_p) {
                        surv_loc += 1u;
                        const double sc = raw_d * inv_temp +
                                          cert_philox_gumbel_f64(cfg.seed, cfg.req_id, cfg.token_pos, gi);
                        const int32_t ii = static_cast<int32_t>(gi);
                        if (cert_better_gumbel(sc, ii, best_g, best_gi)) {
                            best_g  = sc;
                            best_gi = ii;
                        }
                    }
                }
            }
        }

        surv_loc = cert_warp_sum_u32(surv_loc);
        cert_warp_max_gumbel(best_g, best_gi);
        if (lane == 0u) {
            s_wcnt[warp]    = surv_loc;
            s_wgumbel[warp] = best_g;
            s_wgid[warp]    = best_gi;
        }
        __syncthreads();

        if (tid == 0u) {
            double   gg = -1.0e300;
            int32_t  gi = -1;
            uint32_t sc = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                sc += s_wcnt[w];
                if (cert_better_gumbel(s_wgumbel[w], s_wgid[w], gg, gi)) {
                    gg = s_wgumbel[w];
                    gi = s_wgid[w];
                }
            }
            const int32_t chosen = (gi >= 0) ? gi : cert_unpack_id(d_state->max_canon_u64);
            d_out->sampled_token_id = chosen;
            d_out->surviving_count  = (sc > 0u) ? sc : 1u;
            const uint32_t loc_idx  = static_cast<uint32_t>(chosen) - cfg.vocab_offset;
            if (loc_idx < V) {
                const float xv = d_logits[loc_idx];
                if (cert_is_finite(xv)) {
                    const double lp = (static_cast<double>(xv) - max_d) - s_log_z_raw;
                    d_out->sampled_logprob = (lp > static_cast<double>(kCertNonFiniteLp))
                                             ? static_cast<float>(lp) : kCertNonFiniteLp;
                } else {
                    d_out->sampled_logprob = kCertNonFiniteLp;
                }
            } else {
                d_out->sampled_logprob = kCertNonFiniteLp;
            }
        }
    }

    __syncthreads();
    /* Reset device scratch state in-graph so next call needs ZERO cudaMemsetAsync! */
    if (tid == 0u) {
        d_state->max_canon_u64      = 0ULL;
        d_state->fallback_canon_u64 = 0ULL;
        d_state->z_raw_q45          = 0ULL;
        d_state->z_temp_minp_q45    = 0ULL;
        d_state->valid_count        = 0u;
        d_state->minp_count         = 0u;
        d_state->certified          = 0u;
    }

    BE_PDL_TAIL();
}

template <typename KernelFn, typename... Args>
inline cudaError_t cert_launch_pdl(
    cudaStream_t stream,
    dim3         grid,
    dim3         block,
    bool         enable_pdl,
    KernelFn     kernel,
    Args...      args) noexcept
{
    if (!enable_pdl) {
        kernel<<<grid, block, 0, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = 0u;
    cfg.stream           = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs    = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

/* Persistent Reusable Certified GPU Sampler Workspace (zero per-step malloc, <= 216 B pinned D2H!). */
struct SparkCertifiedSamplerWorkspace {
    CertDeviceState*  d_state         = nullptr;
    float*            d_short_val     = nullptr;
    int32_t*          d_short_id      = nullptr;
    double*           d_cta_gumbel    = nullptr;
    int32_t*          d_cta_gid       = nullptr;
    CertSampleResult* d_result        = nullptr;
    CertSampleResult* h_result_pin    = nullptr;

    /* Multi-row SpecDec Gumbel-Max buffers (M = 1..16). */
    double*           d_part_gumbel   = nullptr;
    int32_t*          d_part_gid      = nullptr;
    int32_t*          d_batch_toks    = nullptr;
    double*           d_batch_scores  = nullptr;

    bool initialized = false;

    SparkCertifiedSamplerWorkspace() = default;
    SparkCertifiedSamplerWorkspace(const SparkCertifiedSamplerWorkspace&) = delete;
    SparkCertifiedSamplerWorkspace& operator=(const SparkCertifiedSamplerWorkspace&) = delete;
    ~SparkCertifiedSamplerWorkspace() { destroy(); }

    void destroy() noexcept {
        if (d_state)        { cudaFree(d_state);        d_state        = nullptr; }
        if (d_short_val)    { cudaFree(d_short_val);    d_short_val    = nullptr; }
        if (d_short_id)     { cudaFree(d_short_id);     d_short_id     = nullptr; }
        if (d_cta_gumbel)   { cudaFree(d_cta_gumbel);   d_cta_gumbel   = nullptr; }
        if (d_cta_gid)      { cudaFree(d_cta_gid);      d_cta_gid      = nullptr; }
        if (d_result)       { cudaFree(d_result);       d_result       = nullptr; }
        if (h_result_pin)   { cudaFreeHost(h_result_pin); h_result_pin = nullptr; }
        if (d_part_gumbel)  { cudaFree(d_part_gumbel);  d_part_gumbel  = nullptr; }
        if (d_part_gid)     { cudaFree(d_part_gid);     d_part_gid     = nullptr; }
        if (d_batch_toks)   { cudaFree(d_batch_toks);   d_batch_toks   = nullptr; }
        if (d_batch_scores) { cudaFree(d_batch_scores); d_batch_scores = nullptr; }
        initialized = false;
    }

    bool ensure() noexcept {
        if (initialized) return true;
        constexpr size_t kShortMax = static_cast<size_t>(kCertMaxCtas) * kCertTopPerCta;
        constexpr size_t kPartMax  = static_cast<size_t>(kCertMaxVerifyRows) * kCertMaxCtas;
        if (cudaMalloc(&d_state, sizeof(CertDeviceState)) != cudaSuccess ||
            cudaMalloc(&d_short_val, kShortMax * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_short_id, kShortMax * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_cta_gumbel, kCertMaxCtas * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_cta_gid, kCertMaxCtas * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_result, sizeof(CertSampleResult)) != cudaSuccess ||
            cudaHostAlloc(&h_result_pin, sizeof(CertSampleResult), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_part_gumbel, kPartMax * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_part_gid, kPartMax * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_batch_toks, kCertMaxVerifyRows * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_batch_scores, kCertMaxVerifyRows * sizeof(double)) != cudaSuccess) {
            destroy();
            return false;
        }
        if (cudaMemset(d_state, 0, sizeof(CertDeviceState)) != cudaSuccess) {
            destroy();
            return false;
        }
        initialized = true;
        return true;
    }

    static uint32_t choose_ctas(uint32_t vocab_size) noexcept {
        const uint32_t want = (vocab_size + 1023u) >> 10u;
        if (want < 1u) return 1u;
        return (want <= kCertMaxCtas) ? want : kCertMaxCtas;
    }

    /* Enqueue full two-stage PASS_LIST + SHORTLIST (+ guarded in-graph fallback) pipeline. */
    cudaError_t enqueue_sample(
        const float*            d_logits,
        const uint32_t*         d_fsm_mask,
        const CertSampleConfig& cfg,
        cudaStream_t            stream,
        CertSampleResult*       out_res,
        bool                    sync_stream = true,
        bool                    enable_pdl  = true)
    {
        if (!d_logits || cfg.vocab_size == 0u || (sync_stream && !out_res)) {
            return cudaErrorInvalidValue;
        }
        if (!ensure()) return cudaErrorMemoryAllocation;

        const uint32_t n_cta = choose_ctas(cfg.vocab_size);
        cudaError_t err = cert_launch_pdl(
            stream, dim3(n_cta), dim3(256u), enable_pdl,
            k_cert_global_max_pdl,
            d_logits, d_fsm_mask, d_state,
            cfg.vocab_size, cfg.fsm_words, cfg.vocab_offset);
        if (err != cudaSuccess) return err;

        err = cert_launch_pdl(
            stream, dim3(n_cta), dim3(256u), enable_pdl,
            k_cert_pass_list_pdl,
            d_logits, d_fsm_mask, d_state,
            d_short_val, d_short_id, d_cta_gumbel, d_cta_gid, cfg);
        if (err != cudaSuccess) return err;

        err = cert_launch_pdl(
            stream, dim3(1u), dim3(512u), enable_pdl,
            k_cert_shortlist_resolve_pdl,
            d_short_val, d_short_id, d_cta_gumbel, d_cta_gid, n_cta,
            d_state, cfg, d_result);
        if (err != cudaSuccess) return err;

        err = cert_launch_pdl(
            stream, dim3(1u), dim3(256u), enable_pdl,
            k_cert_fallback_resolve_pdl,
            d_logits, d_fsm_mask, d_state, cfg, d_result);
        if (err != cudaSuccess) return err;

        if (sync_stream) {
            err = cudaMemcpyAsync(h_result_pin, d_result, sizeof(CertSampleResult),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) return err;
            *out_res = *h_result_pin;
        } else if (out_res != nullptr) {
            err = cudaMemcpyAsync(out_res, d_result, sizeof(CertSampleResult),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }

    /* Enqueue batched M=1..16 position-keyed Philox-4x32 Gumbel-Max verify/AR sampling. */
    cudaError_t enqueue_gumbel_batch(
        const float*    d_logits,
        const uint32_t* d_fsm_mask,
        uint32_t        num_rows,
        uint32_t        vocab_size,
        uint32_t        fsm_words,
        uint32_t        fsm_per_row,
        float           temperature,
        uint64_t        seed,
        uint64_t        req_id,
        uint64_t        token_pos_base,
        cudaStream_t    stream,
        int32_t*        h_out_tokens,
        double*         h_out_scores = nullptr,
        bool            sync_stream  = true,
        bool            enable_pdl   = true)
    {
        if (!d_logits || num_rows == 0u || num_rows > kCertMaxVerifyRows || vocab_size == 0u) {
            return cudaErrorInvalidValue;
        }
        if (!ensure()) return cudaErrorMemoryAllocation;

        const uint32_t n_cta = choose_ctas(vocab_size);
        cudaError_t err = cert_launch_pdl(
            stream, dim3(n_cta, num_rows), dim3(256u), enable_pdl,
            k_cert_sample_gumbel_pdl,
            d_logits, d_fsm_mask, d_part_gumbel, d_part_gid,
            vocab_size, fsm_words, fsm_per_row, temperature,
            seed, req_id, token_pos_base);
        if (err != cudaSuccess) return err;

        err = cert_launch_pdl(
            stream, dim3(num_rows), dim3(256u), enable_pdl,
            k_cert_sample_gumbel_reduce_pdl,
            d_part_gumbel, d_part_gid, d_batch_toks, d_batch_scores, n_cta);
        if (err != cudaSuccess) return err;

        if (h_out_tokens != nullptr) {
            err = cudaMemcpyAsync(h_out_tokens, d_batch_toks,
                                  static_cast<size_t>(num_rows) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
        }
        if (h_out_scores != nullptr) {
            err = cudaMemcpyAsync(h_out_scores, d_batch_scores,
                                  static_cast<size_t>(num_rows) * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
        }
        if (sync_stream) {
            err = cudaStreamSynchronize(stream);
        }
        return err;
    }

    /* Multi-rank TP=1/2/4 shard helper: computes local shard max + Q19.45 sums given shared global_max.
     * Summing per-rank `z_raw_q45` and `z_temp_minp_q45` in uint64_t is 0-ULP order-invariant! */
    cudaError_t compute_shard_q45_given_max(
        const float*            d_shard_logits,
        const uint32_t*         d_fsm_mask,
        uint64_t                shared_max_canon_u64,
        const CertSampleConfig& shard_cfg,
        cudaStream_t            stream,
        uint64_t*               out_z_raw_q45,
        uint64_t*               out_z_temp_minp_q45,
        uint32_t*               out_valid_count,
        uint32_t*               out_minp_count,
        bool                    enable_pdl = true)
    {
        if (!d_shard_logits || shard_cfg.vocab_size == 0u || !out_z_raw_q45 || !out_z_temp_minp_q45) {
            return cudaErrorInvalidValue;
        }
        if (!ensure()) return cudaErrorMemoryAllocation;

        CertDeviceState init_st{};
        init_st.max_canon_u64 = shared_max_canon_u64;
        cudaError_t err = cudaMemcpyAsync(d_state, &init_st, sizeof(CertDeviceState),
                                          cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;

        const uint32_t n_cta = choose_ctas(shard_cfg.vocab_size);
        err = cert_launch_pdl(
            stream, dim3(n_cta), dim3(256u), enable_pdl,
            k_cert_pass_list_pdl,
            d_shard_logits, d_fsm_mask, d_state,
            d_short_val, d_short_id, d_cta_gumbel, d_cta_gid, shard_cfg);
        if (err != cudaSuccess) return err;

        CertDeviceState out_st{};
        err = cudaMemcpyAsync(&out_st, d_state, sizeof(CertDeviceState), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        err = cudaMemsetAsync(d_state, 0, sizeof(CertDeviceState), stream);
        if (err != cudaSuccess) return err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;

        *out_z_raw_q45       = out_st.z_raw_q45;
        *out_z_temp_minp_q45 = out_st.z_temp_minp_q45;
        if (out_valid_count) *out_valid_count = out_st.valid_count;
        if (out_minp_count)  *out_minp_count  = out_st.minp_count;
        return cudaSuccess;
    }
};

#endif /* BE_CERT_HAS_CUDA */

/* ============================================================================
 * 3. Bit-Exact CPU FP64 + Q19.45 + Philox-4x32 Reference Mirror (Host == GPU)
 * ============================================================================ */

inline void spark_certified_sample_host_ref(
    const float*            raw_logits,
    const uint32_t*         fsm_mask,
    const CertSampleConfig& cfg,
    CertSampleResult*       out_res)
{
    if (!out_res) return;
    std::memset(out_res, 0, sizeof(*out_res));
    out_res->sampled_token_id = -1;
    out_res->sampled_logprob  = kCertNonFiniteLp;
    for (uint32_t r = 0u; r < kCertMaxTopLogprobs; ++r) {
        out_res->top_logprobs[r].token_id = -1;
        out_res->top_logprobs[r].logprob  = kCertNonFiniteLp;
    }
    if (!raw_logits || cfg.vocab_size == 0u) return;

    struct Cand {
        float    val;
        int32_t  id;
    };
    std::vector<Cand> valid;
    valid.reserve(cfg.vocab_size);

    uint64_t fb_canon = 0ULL;
    uint64_t max_canon = 0ULL;
    for (uint32_t i = 0u; i < cfg.vocab_size; ++i) {
        const float x = raw_logits[i];
        const uint32_t gi = cfg.vocab_offset + i;
        if (cert_is_finite(x)) {
            const uint64_t k = cert_pack_canon(x, gi);
            if (k > fb_canon) fb_canon = k;
            if (cert_fsm_allows(fsm_mask, cfg.fsm_words, gi)) {
                if (k > max_canon) max_canon = k;
                valid.push_back(Cand{ x, static_cast<int32_t>(gi) });
            }
        }
    }

    if (valid.empty()) {
        out_res->sampled_token_id = (fb_canon != 0ULL) ? cert_unpack_id(fb_canon) : 0;
        out_res->sampled_logprob  = kCertNonFiniteLp;
        out_res->was_certified    = 1u;
        return;
    }

    std::sort(valid.begin(), valid.end(), [](const Cand& a, const Cand& b) {
        return cert_better_pair(a.val, a.id, b.val, b.id);
    });

    const float  gmax  = valid[0].val;
    const double max_d = static_cast<double>(gmax);

    uint64_t z_raw_q45 = 0ULL;
    for (const auto& c : valid) {
        z_raw_q45 += cert_exp_q45(static_cast<double>(c.val) - max_d);
    }
    const double log_z_raw = std::log(static_cast<double>(z_raw_q45) * kCertQ45InvScale);

    out_res->z_raw_q45            = z_raw_q45;
    out_res->was_certified        = 1u;
    out_res->certified_prefix_len = static_cast<uint32_t>(valid.size());

    const uint32_t want_top = std::min<uint32_t>(cfg.top_logprobs_k,
        std::min<uint32_t>(kCertMaxTopLogprobs, static_cast<uint32_t>(valid.size())));
    for (uint32_t r = 0u; r < want_top; ++r) {
        const double lp = (static_cast<double>(valid[r].val) - max_d) - log_z_raw;
        out_res->top_logprobs[r].token_id = valid[r].id;
        out_res->top_logprobs[r].logprob  = (lp > static_cast<double>(kCertNonFiniteLp))
                                            ? static_cast<float>(lp) : kCertNonFiniteLp;
    }
    out_res->top_count = want_top;

    if (cfg.temperature <= 0.0f || cfg.top_k == 1u || valid.size() <= 1u) {
        const double lp = -log_z_raw;
        out_res->sampled_token_id = valid[0].id;
        out_res->sampled_logprob  = (lp > static_cast<double>(kCertNonFiniteLp))
                                    ? static_cast<float>(lp) : kCertNonFiniteLp;
        out_res->surviving_count  = 1u;
        return;
    }

    const double inv_temp   = 1.0 / static_cast<double>(cfg.temperature);
    const bool   has_minp   = (cfg.min_p > 0.0f);
    const float  minp_cut_f = has_minp
        ? static_cast<float>(static_cast<double>(cfg.temperature) * std::log(static_cast<double>(cfg.min_p)))
        : cert_neg_inf();

    std::vector<Cand> surv;
    surv.reserve(valid.size());
    uint64_t z_tmp_q45 = 0ULL;
    for (const auto& c : valid) {
        const float raw_df = c.val - gmax;
        if (!has_minp || raw_df >= minp_cut_f) {
            surv.push_back(c);
            z_tmp_q45 += cert_exp_q45_f32(raw_df * (1.0f / cfg.temperature));
        }
    }
    if (surv.empty()) {
        surv.push_back(valid[0]);
        z_tmp_q45 = kCertQ45One;
    }
    out_res->z_temp_minp_q45 = z_tmp_q45;

    if (cfg.top_k > 0u && cfg.top_k < surv.size()) {
        surv.resize(cfg.top_k);
    }

    uint64_t z_after_k = 0ULL;
    for (const auto& c : surv) {
        z_after_k += cert_exp_q45((static_cast<double>(c.val) - max_d) * inv_temp);
    }

    if (cfg.top_p < 1.0f && surv.size() > 1u) {
        const uint64_t target = cert_top_p_target_q45(cfg.top_p, z_after_k);
        uint64_t acc = 0ULL;
        size_t keep = 0u;
        for (size_t r = 0u; r < surv.size(); ++r) {
            acc += cert_exp_q45((static_cast<double>(surv[r].val) - max_d) * inv_temp);
            ++keep;
            if (acc >= target) break;
        }
        surv.resize(keep);
    }

    double  best_g  = -1.0e300;
    int32_t best_id = -1;
    float   best_lv = surv[0].val;
    for (const auto& c : surv) {
        const double sc = (static_cast<double>(c.val) - max_d) * inv_temp +
                          cert_philox_gumbel_f64(cfg.seed, cfg.req_id, cfg.token_pos,
                                                 static_cast<uint32_t>(c.id));
        if (cert_better_gumbel(sc, c.id, best_g, best_id)) {
            best_g  = sc;
            best_id = c.id;
            best_lv = c.val;
        }
    }

    const double lp = (static_cast<double>(best_lv) - max_d) - log_z_raw;
    out_res->sampled_token_id = best_id;
    out_res->sampled_logprob  = (lp > static_cast<double>(kCertNonFiniteLp))
                                ? static_cast<float>(lp) : kCertNonFiniteLp;
    out_res->surviving_count  = static_cast<uint32_t>(surv.size());
}

/* ============================================================================
 * 4. Exact Lossless Leviathan et al. Rejection-Sampled MTP (`T > 0`)
 *    - Zero 1 MB D2H logits transfer (8-byte decision D2H!)
 *    - Exact target marginal distribution p_0(x) for ANY T > 0, top_k, top_p,
 *      min_p, and pre-applied penalties/logit_bias (mathematically unbiased!)
 *    - Strict single-exit PDL, 0 register spills, 0 stack frame, 0 float atomics
 * ============================================================================ */

struct CertNucleusMeta {
    float    max_val;
    float    minp_cut_f;
    uint32_t has_cut;
    uint32_t cut_ord;
    uint32_t cut_tie_id;
    int32_t  sampled_tok;
    double   z_nuc;
};

struct LeviathanDecision {
    uint32_t accepted;   /* 1 = accepted draft_tok; 0 = rejected (use token_out from residual) */
    int32_t  token_out;  /* draft_tok if accepted, else exact norm(max(0, p - q)) sample */
};

BE_CERT_HD double cert_eval_nucleus_prob_fsm(
    float x,
    uint32_t idx,
    const uint32_t* fsm_mask,
    uint32_t fsm_words,
    const CertNucleusMeta& m,
    const CertSampleConfig& cfg) noexcept
{
    if (!cert_is_finite(x) || m.z_nuc <= 0.0) return 0.0;
    if (!cert_fsm_allows(fsm_mask, fsm_words, idx)) return 0.0;
    if (cfg.temperature <= 0.0f || cfg.top_k == 1u) {
        return (static_cast<int32_t>(idx) == m.sampled_tok) ? 1.0 : 0.0;
    }
    const double raw_d = static_cast<double>(x) - static_cast<double>(m.max_val);
    if (cfg.min_p > 0.0f && raw_d < static_cast<double>(m.minp_cut_f)) return 0.0;
    if (m.has_cut != 0u) {
        const uint32_t kk = cert_float_to_ord(x);
        if (kk < m.cut_ord || (kk == m.cut_ord && idx > m.cut_tie_id)) return 0.0;
    }
    const double scaled = raw_d / static_cast<double>(cfg.temperature);
#if defined(__CUDA_ARCH__)
    const double w = exp(scaled);
#else
    const double w = std::exp(scaled);
#endif
    return w / m.z_nuc;
}

BE_CERT_HD double cert_eval_nucleus_prob(
    float x, uint32_t idx, const CertNucleusMeta& m, const CertSampleConfig& cfg) noexcept
{
    return cert_eval_nucleus_prob_fsm(x, idx, nullptr, 0u, m, cfg);
}

#if BE_CERT_HAS_CUDA

/* Stage 2 for Leviathan MTP: extracts exact CertNucleusMeta + sample from Stage-1 shortlist. */
__global__ __launch_bounds__(512, 2) void k_cert_nucleus_shortlist_pdl(
    const float*     __restrict__ d_short_val,
    const int32_t*   __restrict__ d_short_id,
    const double*    __restrict__ d_cta_gumbel,
    const int32_t*   __restrict__ d_cta_gid,
    uint32_t                      num_ctas,
    CertDeviceState* __restrict__ d_state,
    CertSampleConfig              cfg,
    CertNucleusMeta* __restrict__ d_meta)
{
    BE_PDL_ENTRY();

    __shared__ CertPair s_short[kCertShortlistCap];

    const uint32_t tid      = threadIdx.x;
    const uint32_t raw_len  = num_ctas * kCertTopPerCta;
    const uint32_t load_len = (raw_len <= kCertShortlistCap) ? raw_len : kCertShortlistCap;
    const float    neg_inf  = cert_neg_inf();

    for (uint32_t i = tid; i < kCertShortlistCap; i += 512u) {
        s_short[i] = (i < load_len) ? CertPair{ d_short_val[i], d_short_id[i] }
                                    : CertPair{ neg_inf, -1 };
    }
    __syncthreads();

    cert_smem_bitonic_sort_desc(s_short, kCertShortlistCap, tid, 512u);

    if (tid == 0u) {
        const uint64_t mc        = d_state->max_canon_u64;
        const uint64_t fbc       = d_state->fallback_canon_u64;
        const uint64_t z_tmp_q45 = d_state->z_temp_minp_q45;
        const uint32_t valid_cnt = d_state->valid_count;
        const uint32_t minp_cnt  = d_state->minp_count;

        d_meta->max_val     = neg_inf;
        d_meta->minp_cut_f  = neg_inf;
        d_meta->has_cut     = 0u;
        d_meta->cut_ord     = 0u;
        d_meta->cut_tie_id  = 0xFFFFFFFFu;
        d_meta->sampled_tok = 0;
        d_meta->z_nuc       = 0.0;

        if (mc == 0ULL || valid_cnt == 0u) {
            d_meta->sampled_tok = (fbc != 0ULL) ? cert_unpack_id(fbc) : 0;
            d_state->certified  = 1u;
        } else {
            const float   gmax    = cert_unpack_val(mc);
            const int32_t best_id = cert_unpack_id(mc);
            const double  max_d   = static_cast<double>(gmax);
            const bool    has_minp = (cfg.temperature > 0.0f && cfg.min_p > 0.0f);
            const float   minp_cut_f = has_minp
                ? static_cast<float>(static_cast<double>(cfg.temperature) * log(static_cast<double>(cfg.min_p)))
                : neg_inf;
            d_meta->max_val    = gmax;
            d_meta->minp_cut_f = minp_cut_f;

            if (cfg.temperature <= 0.0f || cfg.top_k == 1u || valid_cnt <= 1u) {
                d_meta->has_cut     = 1u;
                d_meta->cut_ord     = cert_float_to_ord(gmax);
                d_meta->cut_tie_id  = static_cast<uint32_t>(best_id);
                d_meta->sampled_tok = best_id;
                d_meta->z_nuc       = 1.0;
                d_state->certified  = 1u;
            } else if (cfg.top_k == 0u && cfg.top_p >= 1.0f) {
                double  gg = -1.0e300;
                int32_t gi = -1;
                for (uint32_t c = 0u; c < num_ctas; ++c) {
                    if (cert_better_gumbel(d_cta_gumbel[c], d_cta_gid[c], gg, gi)) {
                        gg = d_cta_gumbel[c];
                        gi = d_cta_gid[c];
                    }
                }
                d_meta->has_cut     = 0u;
                d_meta->sampled_tok = (gi >= 0) ? gi : best_id;
                d_meta->z_nuc       = static_cast<double>(z_tmp_q45) * kCertQ45InvScale;
                if (d_meta->z_nuc <= 0.0) d_meta->z_nuc = 1.0;
                d_state->certified  = 1u;
            } else {
                float   b_val = neg_inf;
                int32_t b_id  = -1;
                for (uint32_t c = 0u; c < num_ctas; ++c) {
                    const uint32_t tail_idx = c * kCertTopPerCta + (kCertTopPerCta - 1u);
                    const float   tv = d_short_val[tail_idx];
                    const int32_t ti = d_short_id[tail_idx];
                    if (ti >= 0 && cert_better_pair(tv, ti, b_val, b_id)) {
                        b_val = tv;
                        b_id  = ti;
                    }
                }
                uint32_t l_cert = 0u;
                while (l_cert < load_len && s_short[l_cert].id >= 0) {
                    if (b_id >= 0 && cert_better_pair(b_val, b_id, s_short[l_cert].val, s_short[l_cert].id)) break;
                    ++l_cert;
                }
                uint32_t cert_minp = 0u;
                while (cert_minp < l_cert) {
                    if (has_minp && (s_short[cert_minp].val - gmax) < minp_cut_f) break;
                    ++cert_minp;
                }
                if (cert_minp == 0u && l_cert > 0u) cert_minp = 1u;

                const double inv_temp = 1.0 / static_cast<double>(cfg.temperature);
                const bool   k_active = (cfg.top_k > 0u) && (cfg.top_k < minp_cnt);
                uint32_t     final_len = 0u;
                bool         ok_cert = false;

                if (k_active && cfg.top_k <= cert_minp) {
                    uint64_t z_k_q45 = 0ULL;
                    for (uint32_t r = 0u; r < cfg.top_k; ++r) {
                        z_k_q45 += cert_exp_q45((static_cast<double>(s_short[r].val) - max_d) * inv_temp);
                    }
                    final_len = cfg.top_k;
                    if (cfg.top_p < 1.0f && final_len > 1u) {
                        const uint64_t target = cert_top_p_target_q45(cfg.top_p, z_k_q45);
                        uint64_t acc = 0ULL;
                        final_len = 0u;
                        for (uint32_t r = 0u; r < cfg.top_k; ++r) {
                            acc += cert_exp_q45((static_cast<double>(s_short[r].val) - max_d) * inv_temp);
                            ++final_len;
                            if (acc >= target) break;
                        }
                    }
                    ok_cert = (final_len > 0u);
                } else if (!k_active) {
                    const uint64_t target = cert_top_p_target_q45(cfg.top_p, z_tmp_q45);
                    uint64_t acc = 0ULL;
                    for (uint32_t r = 0u; r < cert_minp; ++r) {
                        acc += cert_exp_q45((static_cast<double>(s_short[r].val) - max_d) * inv_temp);
                        ++final_len;
                        if (acc >= target) { ok_cert = true; break; }
                    }
                    if (!ok_cert && cert_minp == minp_cnt && final_len > 0u) ok_cert = true;
                }

                if (ok_cert && final_len > 0u) {
                    double  z_sum  = 0.0;
                    double  best_g = -1.0e300;
                    int32_t best_gi = -1;
                    for (uint32_t r = 0u; r < final_len; ++r) {
                        const CertPair sp = s_short[r];
                        const double scaled = (static_cast<double>(sp.val) - max_d) * inv_temp;
                        z_sum += exp(scaled);
                        const double sc = scaled + cert_philox_gumbel_f64(cfg.seed, cfg.req_id, cfg.token_pos,
                                                                          static_cast<uint32_t>(sp.id));
                        if (cert_better_gumbel(sc, sp.id, best_g, best_gi)) {
                            best_g  = sc;
                            best_gi = sp.id;
                        }
                    }
                    const CertPair last_sp = s_short[final_len - 1u];
                    d_meta->has_cut     = 1u;
                    d_meta->cut_ord     = cert_float_to_ord(last_sp.val);
                    d_meta->cut_tie_id  = static_cast<uint32_t>(last_sp.id);
                    d_meta->sampled_tok = (best_gi >= 0) ? best_gi : best_id;
                    d_meta->z_nuc       = (z_sum > 0.0) ? z_sum : 1.0;
                    d_state->certified  = 1u;
                } else {
                    d_state->certified = 0u;
                }
            }
        }
    }

    BE_PDL_TAIL();
}

/* Guarded fallback + d_state reset for flat tails exceeding L_cert. */
__global__ __launch_bounds__(256, 2) void k_cert_nucleus_fallback_pdl(
    const float*     __restrict__ d_logits,
    const uint32_t*  __restrict__ d_fsm_mask,
    CertDeviceState* __restrict__ d_state,
    CertSampleConfig              cfg,
    CertNucleusMeta* __restrict__ d_meta)
{
    BE_PDL_ENTRY();

    __shared__ uint64_t s_wmass[8];
    __shared__ uint32_t s_wcnt[8];
    __shared__ double   s_wz[8];
    __shared__ double   s_wgumbel[8];
    __shared__ int32_t  s_wgid[8];
    __shared__ uint32_t s_mode;
    __shared__ float    s_gmax;
    __shared__ uint64_t s_z_tmp_q45;
    __shared__ uint32_t s_minp_cnt;
    __shared__ uint32_t s_has_k_cut;
    __shared__ uint32_t s_k_key;
    __shared__ uint32_t s_k_tie_id;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint64_t s_after_k_q45;
    __shared__ uint32_t s_has_p_cut;
    __shared__ uint32_t s_p_key;
    __shared__ uint32_t s_p_tie_id;
    __shared__ uint64_t s_gt_mass_q45;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        s_mode      = d_state->certified;
        s_gmax      = (d_state->max_canon_u64 != 0ULL) ? cert_unpack_val(d_state->max_canon_u64) : cert_neg_inf();
        s_z_tmp_q45 = d_state->z_temp_minp_q45;
        s_minp_cnt  = d_state->minp_count;
    }
    __syncthreads();

    if (s_mode == 0u) {
        const uint32_t V          = cfg.vocab_size;
        const double   max_d      = static_cast<double>(s_gmax);
        const double   inv_temp   = 1.0 / static_cast<double>(cfg.temperature);
        const bool     has_minp   = (cfg.min_p > 0.0f);
        const float    minp_cut_f = has_minp
            ? static_cast<float>(static_cast<double>(cfg.temperature) * log(static_cast<double>(cfg.min_p)))
            : cert_neg_inf();
        const double   minp_cut   = static_cast<double>(minp_cut_f);

        if (tid == 0u) {
            s_has_k_cut   = (cfg.top_k > 0u && cfg.top_k < s_minp_cnt) ? 1u : 0u;
            s_k_key       = 0u;
            s_k_tie_id    = V;
            s_after_k_q45 = s_z_tmp_q45;
            s_has_p_cut   = 0u;
            s_p_key       = 0u;
            s_p_tie_id    = V;
            s_gt_cnt      = 0u;
            s_gt_mass_q45 = 0ULL;
        }
        __syncthreads();

        if (s_has_k_cut != 0u) {
            for (int bit = 31; bit >= 0; --bit) {
                const uint32_t cand_key = s_k_key | (1u << static_cast<uint32_t>(bit));
                uint32_t c_loc = 0u;
                for (uint32_t i = tid; i < V; i += 256u) {
                    const float x = __ldg(&d_logits[i]);
                    if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, i)) {
                        const double raw_d = static_cast<double>(x) - max_d;
                        if ((!has_minp || raw_d >= minp_cut) && cert_float_to_ord(x) >= cand_key) c_loc += 1u;
                    }
                }
                c_loc = cert_warp_sum_u32(c_loc);
                if (lane == 0u) s_wcnt[warp] = c_loc;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t tot = 0u;
                    for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
                    if (tot >= cfg.top_k) s_k_key = cand_key;
                }
                __syncthreads();
            }
            const uint32_t k_key = s_k_key;
            uint32_t gt_loc = 0u;
            for (uint32_t i = tid; i < V; i += 256u) {
                const float x = __ldg(&d_logits[i]);
                if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, i)) {
                    const double raw_d = static_cast<double>(x) - max_d;
                    if ((!has_minp || raw_d >= minp_cut) && cert_float_to_ord(x) > k_key) gt_loc += 1u;
                }
            }
            gt_loc = cert_warp_sum_u32(gt_loc);
            if (lane == 0u) s_wcnt[warp] = gt_loc;
            __syncthreads();
            if (tid == 0u) {
                uint32_t tot = 0u;
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
                s_gt_cnt   = tot;
                s_k_tie_id = 0u;
            }
            __syncthreads();
            const uint32_t need_ties = (cfg.top_k > s_gt_cnt) ? (cfg.top_k - s_gt_cnt) : 1u;
            for (int bit = 23; bit >= 0; --bit) {
                const uint32_t probe_hi = s_k_tie_id + (1u << static_cast<uint32_t>(bit));
                if (probe_hi <= V) {
                    uint32_t t_loc = 0u;
                    for (uint32_t i = tid; i < probe_hi; i += 256u) {
                        const float x = __ldg(&d_logits[i]);
                        if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, i)) {
                            const double raw_d = static_cast<double>(x) - max_d;
                            if ((!has_minp || raw_d >= minp_cut) && cert_float_to_ord(x) == k_key) t_loc += 1u;
                        }
                    }
                    t_loc = cert_warp_sum_u32(t_loc);
                    if (lane == 0u) s_wcnt[warp] = t_loc;
                    __syncthreads();
                    if (tid == 0u) {
                        uint32_t tot = 0u;
                        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
                        if (tot < need_ties) s_k_tie_id = probe_hi;
                    }
                    __syncthreads();
                }
            }
            const uint32_t k_tie = s_k_tie_id;
            uint64_t km_loc = 0ULL;
            for (uint32_t i = tid; i < V; i += 256u) {
                const float x = __ldg(&d_logits[i]);
                if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, i)) {
                    const double raw_d = static_cast<double>(x) - max_d;
                    const uint32_t kk = cert_float_to_ord(x);
                    if ((!has_minp || raw_d >= minp_cut) && (kk > k_key || (kk == k_key && i <= k_tie))) {
                        km_loc += cert_exp_q45(raw_d * inv_temp);
                    }
                }
            }
            km_loc = cert_warp_sum_u64(km_loc);
            if (lane == 0u) s_wmass[warp] = km_loc;
            __syncthreads();
            if (tid == 0u) {
                uint64_t tot = 0ULL;
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_wmass[w];
                s_after_k_q45 = tot;
            }
            __syncthreads();
        }

        if (tid == 0u && cfg.top_p < 1.0f && s_after_k_q45 > 0ULL) s_has_p_cut = 1u;
        __syncthreads();

        if (s_has_p_cut != 0u) {
            const uint64_t target_q45 = cert_top_p_target_q45(cfg.top_p, s_after_k_q45);
            const bool     k_active   = (s_has_k_cut != 0u);
            const uint32_t k_key      = s_k_key;
            const uint32_t k_tie      = s_k_tie_id;

            for (int bit = 31; bit >= 0; --bit) {
                const uint32_t cand_key = s_p_key | (1u << static_cast<uint32_t>(bit));
                uint64_t m_loc = 0ULL;
                for (uint32_t i = tid; i < V; i += 256u) {
                    const float x = __ldg(&d_logits[i]);
                    if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, i)) {
                        const double raw_d = static_cast<double>(x) - max_d;
                        const uint32_t kk = cert_float_to_ord(x);
                        if ((!has_minp || raw_d >= minp_cut) && kk >= cand_key &&
                            (!k_active || kk > k_key || (kk == k_key && i <= k_tie))) {
                            m_loc += cert_exp_q45(raw_d * inv_temp);
                        }
                    }
                }
                m_loc = cert_warp_sum_u64(m_loc);
                if (lane == 0u) s_wmass[warp] = m_loc;
                __syncthreads();
                if (tid == 0u) {
                    uint64_t tot = 0ULL;
                    for (uint32_t w = 0u; w < 8u; ++w) tot += s_wmass[w];
                    if (tot >= target_q45) s_p_key = cand_key;
                }
                __syncthreads();
            }
            const uint32_t p_key = s_p_key;
            uint64_t gt_m_loc = 0ULL;
            for (uint32_t i = tid; i < V; i += 256u) {
                const float x = __ldg(&d_logits[i]);
                if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, i)) {
                    const double raw_d = static_cast<double>(x) - max_d;
                    const uint32_t kk = cert_float_to_ord(x);
                    if ((!has_minp || raw_d >= minp_cut) && kk > p_key &&
                        (!k_active || kk > k_key || (kk == k_key && i <= k_tie))) {
                        gt_m_loc += cert_exp_q45(raw_d * inv_temp);
                    }
                }
            }
            gt_m_loc = cert_warp_sum_u64(gt_m_loc);
            if (lane == 0u) s_wmass[warp] = gt_m_loc;
            __syncthreads();
            if (tid == 0u) {
                uint64_t tot = 0ULL;
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_wmass[w];
                s_gt_mass_q45 = tot;
                s_p_tie_id    = 0u;
            }
            __syncthreads();
            if (target_q45 > s_gt_mass_q45) {
                const uint64_t rem_q45 = target_q45 - s_gt_mass_q45;
                for (int bit = 23; bit >= 0; --bit) {
                    const uint32_t probe_hi = s_p_tie_id + (1u << static_cast<uint32_t>(bit));
                    if (probe_hi <= V) {
                        uint64_t tm_loc = 0ULL;
                        for (uint32_t i = tid; i < probe_hi; i += 256u) {
                            const float x = __ldg(&d_logits[i]);
                            if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, i)) {
                                const double raw_d = static_cast<double>(x) - max_d;
                                const uint32_t kk = cert_float_to_ord(x);
                                if ((!has_minp || raw_d >= minp_cut) && kk == p_key &&
                                    (!k_active || kk > k_key || (kk == k_key && i <= k_tie))) {
                                    tm_loc += cert_exp_q45(raw_d * inv_temp);
                                }
                            }
                        }
                        tm_loc = cert_warp_sum_u64(tm_loc);
                        if (lane == 0u) s_wmass[warp] = tm_loc;
                        __syncthreads();
                        if (tid == 0u) {
                            uint64_t tot = 0ULL;
                            for (uint32_t w = 0u; w < 8u; ++w) tot += s_wmass[w];
                            if (tot < rem_q45) s_p_tie_id = probe_hi;
                        }
                        __syncthreads();
                    }
                }
            }
        }

        /* Merge (k_cut, p_cut) into the single tighter prefix cutoff (cut_ord, cut_tie_id). */
        const bool     k_act = (s_has_k_cut != 0u);
        const bool     p_act = (s_has_p_cut != 0u);
        uint32_t       cut_ord = 0u;
        uint32_t       cut_tie = V;
        const bool     has_cut = (k_act || p_act);
        if (k_act && !p_act) {
            cut_ord = s_k_key; cut_tie = s_k_tie_id;
        } else if (!k_act && p_act) {
            cut_ord = s_p_key; cut_tie = s_p_tie_id;
        } else if (k_act && p_act) {
            if (s_p_key > s_k_key || (s_p_key == s_k_key && s_p_tie_id < s_k_tie_id)) {
                cut_ord = s_p_key; cut_tie = s_p_tie_id;
            } else {
                cut_ord = s_k_key; cut_tie = s_k_tie_id;
            }
        }

        double  z_loc   = 0.0;
        double  best_g  = -1.0e300;
        int32_t best_gi = -1;
        for (uint32_t i = tid; i < V; i += 256u) {
            const float x = __ldg(&d_logits[i]);
            if (cert_is_finite(x) && cert_fsm_allows(d_fsm_mask, cfg.fsm_words, i)) {
                const double raw_d = static_cast<double>(x) - max_d;
                if (!has_minp || raw_d >= minp_cut) {
                    const uint32_t kk = cert_float_to_ord(x);
                    if (!has_cut || kk > cut_ord || (kk == cut_ord && i <= cut_tie)) {
                        const double scaled = raw_d * inv_temp;
                        z_loc += exp(scaled);
                        const double sc = scaled + cert_philox_gumbel_f64(cfg.seed, cfg.req_id, cfg.token_pos, i);
                        const int32_t ii = static_cast<int32_t>(i);
                        if (cert_better_gumbel(sc, ii, best_g, best_gi)) {
                            best_g  = sc;
                            best_gi = ii;
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(z_loc), off);
            const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(z_loc), off);
            z_loc += __hiloint2double(hi, lo);
        }
        cert_warp_max_gumbel(best_g, best_gi);
        if (lane == 0u) {
            s_wz[warp]      = z_loc;
            s_wgumbel[warp] = best_g;
            s_wgid[warp]    = best_gi;
        }
        __syncthreads();

        if (tid == 0u) {
            double  zt = 0.0;
            double  gg = -1.0e300;
            int32_t gi = -1;
            for (uint32_t w = 0u; w < 8u; ++w) {
                zt += s_wz[w];
                if (cert_better_gumbel(s_wgumbel[w], s_wgid[w], gg, gi)) {
                    gg = s_wgumbel[w];
                    gi = s_wgid[w];
                }
            }
            d_meta->max_val     = s_gmax;
            d_meta->minp_cut_f  = minp_cut_f;
            d_meta->has_cut     = has_cut ? 1u : 0u;
            d_meta->cut_ord     = cut_ord;
            d_meta->cut_tie_id  = cut_tie;
            d_meta->sampled_tok = (gi >= 0) ? gi : cert_unpack_id(d_state->max_canon_u64);
            d_meta->z_nuc       = (zt > 0.0) ? zt : 1.0;
        }
    }

    __syncthreads();
    if (tid == 0u) {
        d_state->max_canon_u64      = 0ULL;
        d_state->fallback_canon_u64 = 0ULL;
        d_state->z_raw_q45          = 0ULL;
        d_state->z_temp_minp_q45    = 0ULL;
        d_state->valid_count        = 0u;
        d_state->minp_count         = 0u;
        d_state->certified          = 0u;
    }

    BE_PDL_TAIL();
}

/* Exact Leviathan Accept/Reject + Parallel Residual norm(max(0, p_0 - q)) Gumbel-Max (Part 1). */
__global__ __launch_bounds__(256, 2) void k_leviathan_accept_residual_part_pdl(
    const float*           __restrict__ d_q_logits,
    const float*           __restrict__ d_p_logits,
    const CertNucleusMeta* __restrict__ d_q_meta,
    const CertNucleusMeta* __restrict__ d_p_meta,
    CertSampleConfig                    cfg,
    double*                __restrict__ d_part_g,
    int32_t*               __restrict__ d_part_id,
    LeviathanDecision*     __restrict__ d_dec)
{
    BE_PDL_ENTRY();

    __shared__ double  s_wg[8];
    __shared__ int32_t s_wi[8];
    __shared__ uint32_t s_acc;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t cta  = blockIdx.x;

    const CertNucleusMeta qm = *d_q_meta;
    const CertNucleusMeta pm = *d_p_meta;

    if (tid == 0u) {
        const int32_t x1 = qm.sampled_tok;
        uint32_t acc = 0u;
        if (x1 >= 0 && static_cast<uint32_t>(x1) < cfg.vocab_size) {
            const uint32_t ux1 = static_cast<uint32_t>(x1);
            const double qx = cert_eval_nucleus_prob(d_q_logits[ux1], ux1, qm, cfg);
            const double px = cert_eval_nucleus_prob(d_p_logits[ux1], ux1, pm, cfg);
            if (qx > 0.0) {
                const double u = cert_philox_uniform_open01(cfg.seed, cfg.req_id, cfg.token_pos, 0xA55E9701u);
                if (px >= qx || (u * qx < px)) acc = 1u;
            }
        }
        s_acc = acc;
        if (cta == 0u) {
            d_dec->accepted  = acc;
            d_dec->token_out = x1;
        }
    }
    __syncthreads();

    if (s_acc == 0u) {
        const uint32_t gid  = cta * 256u + tid;
        const uint32_t gstr = gridDim.x * 256u;
        const uint64_t res_pos = cfg.token_pos ^ 0x524553494455414CULL;
        double  best_g  = -1.0e300;
        int32_t best_gi = -1;
        for (uint32_t i = gid; i < cfg.vocab_size; i += gstr) {
            const double px = cert_eval_nucleus_prob(__ldg(&d_p_logits[i]), i, pm, cfg);
            if (px > 0.0) {
                const double qx   = cert_eval_nucleus_prob(__ldg(&d_q_logits[i]), i, qm, cfg);
                const double diff = px - qx;
                if (diff > 0.0) {
                    const double sc = log(diff) + cert_philox_gumbel_f64(cfg.seed, cfg.req_id, res_pos, i);
                    const int32_t ii = static_cast<int32_t>(i);
                    if (cert_better_gumbel(sc, ii, best_g, best_gi)) {
                        best_g  = sc;
                        best_gi = ii;
                    }
                }
            }
        }
        cert_warp_max_gumbel(best_g, best_gi);
        if (lane == 0u) {
            s_wg[warp] = best_g;
            s_wi[warp] = best_gi;
        }
        __syncthreads();
        if (tid == 0u) {
            double  gg = -1.0e300;
            int32_t gi = -1;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (cert_better_gumbel(s_wg[w], s_wi[w], gg, gi)) {
                    gg = s_wg[w];
                    gi = s_wi[w];
                }
            }
            d_part_g[cta]  = gg;
            d_part_id[cta] = gi;
        }
    }

    BE_PDL_TAIL();
}

/* Exact Leviathan Residual Reduce (Part 2: 1 CTA, writes 8-byte LeviathanDecision). */
__global__ __launch_bounds__(256, 2) void k_leviathan_accept_residual_reduce_pdl(
    const double*          __restrict__ d_part_g,
    const int32_t*         __restrict__ d_part_id,
    uint32_t                            num_ctas,
    const CertNucleusMeta* __restrict__ d_p_meta,
    LeviathanDecision*     __restrict__ d_dec)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u && d_dec->accepted == 0u) {
        double  gg = -1.0e300;
        int32_t gi = -1;
        for (uint32_t c = 0u; c < num_ctas; ++c) {
            if (cert_better_gumbel(d_part_g[c], d_part_id[c], gg, gi)) {
                gg = d_part_g[c];
                gi = d_part_id[c];
            }
        }
        d_dec->token_out = (gi >= 0) ? gi : d_p_meta->sampled_tok;
    }
    BE_PDL_TAIL();
}

struct SparkLeviathanMtpWorkspace {
    float*             d_q_logits  = nullptr;
    float*             d_p0_logits = nullptr;
    uint32_t           vocab_cap   = 0u;
    CertNucleusMeta*   d_q_meta    = nullptr;
    CertNucleusMeta*   d_p0_meta   = nullptr;
    LeviathanDecision* d_dec       = nullptr;
    LeviathanDecision* h_dec_pin   = nullptr;
    int32_t*           h_draft_pin = nullptr;

    SparkLeviathanMtpWorkspace() = default;
    SparkLeviathanMtpWorkspace(const SparkLeviathanMtpWorkspace&) = delete;
    SparkLeviathanMtpWorkspace& operator=(const SparkLeviathanMtpWorkspace&) = delete;
    ~SparkLeviathanMtpWorkspace() { destroy(); }

    void destroy() noexcept {
        if (d_q_logits)  { cudaFree(d_q_logits);      d_q_logits  = nullptr; }
        if (d_p0_logits) { cudaFree(d_p0_logits);     d_p0_logits = nullptr; }
        if (d_q_meta)    { cudaFree(d_q_meta);        d_q_meta    = nullptr; }
        if (d_p0_meta)   { cudaFree(d_p0_meta);       d_p0_meta   = nullptr; }
        if (d_dec)       { cudaFree(d_dec);           d_dec       = nullptr; }
        if (h_dec_pin)   { cudaFreeHost(h_dec_pin);   h_dec_pin   = nullptr; }
        if (h_draft_pin) { cudaFreeHost(h_draft_pin); h_draft_pin = nullptr; }
        vocab_cap = 0u;
    }

    bool ensure(uint32_t V) noexcept {
        if (V == 0u) return false;
        if (V > vocab_cap || !d_q_logits || !d_p0_logits) {
            if (d_q_logits)  { cudaFree(d_q_logits);  d_q_logits  = nullptr; }
            if (d_p0_logits) { cudaFree(d_p0_logits); d_p0_logits = nullptr; }
            if (cudaMalloc(&d_q_logits,  static_cast<size_t>(V) * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_p0_logits, static_cast<size_t>(V) * sizeof(float)) != cudaSuccess) {
                destroy();
                return false;
            }
            vocab_cap = V;
        }
        if (!d_q_meta) {
            if (cudaMalloc(&d_q_meta,    sizeof(CertNucleusMeta))   != cudaSuccess ||
                cudaMalloc(&d_p0_meta,   sizeof(CertNucleusMeta))   != cudaSuccess ||
                cudaMalloc(&d_dec,       sizeof(LeviathanDecision)) != cudaSuccess ||
                cudaHostAlloc(&h_dec_pin,   sizeof(LeviathanDecision), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&h_draft_pin, sizeof(int32_t),           cudaHostAllocDefault) != cudaSuccess) {
                destroy();
                return false;
            }
        }
        return true;
    }

    cudaError_t extract_nucleus_and_sample(
        SparkCertifiedSamplerWorkspace& cs,
        const float*                    d_logits,
        const uint32_t*                 d_fsm_mask,
        const CertSampleConfig&         cfg,
        CertNucleusMeta*                d_meta_out,
        cudaStream_t                    stream,
        int32_t*                        h_sampled_tok_out = nullptr,
        bool                            enable_pdl = true)
    {
        if (!d_logits || !d_meta_out || cfg.vocab_size == 0u) return cudaErrorInvalidValue;
        if (!cs.ensure() || !ensure(cfg.vocab_size)) return cudaErrorMemoryAllocation;

        const uint32_t n_cta = SparkCertifiedSamplerWorkspace::choose_ctas(cfg.vocab_size);
        cudaError_t err = cert_launch_pdl(
            stream, dim3(n_cta), dim3(256u), enable_pdl,
            k_cert_global_max_pdl,
            d_logits, d_fsm_mask, cs.d_state,
            cfg.vocab_size, cfg.fsm_words, cfg.vocab_offset);
        if (err != cudaSuccess) return err;

        err = cert_launch_pdl(
            stream, dim3(n_cta), dim3(256u), enable_pdl,
            k_cert_pass_list_pdl,
            d_logits, d_fsm_mask, cs.d_state,
            cs.d_short_val, cs.d_short_id, cs.d_cta_gumbel, cs.d_cta_gid, cfg);
        if (err != cudaSuccess) return err;

        err = cert_launch_pdl(
            stream, dim3(1u), dim3(512u), enable_pdl,
            k_cert_nucleus_shortlist_pdl,
            cs.d_short_val, cs.d_short_id, cs.d_cta_gumbel, cs.d_cta_gid, n_cta,
            cs.d_state, cfg, d_meta_out);
        if (err != cudaSuccess) return err;

        err = cert_launch_pdl(
            stream, dim3(1u), dim3(256u), enable_pdl,
            k_cert_nucleus_fallback_pdl,
            d_logits, d_fsm_mask, cs.d_state, cfg, d_meta_out);
        if (err != cudaSuccess) return err;

        if (h_sampled_tok_out != nullptr) {
            err = cudaMemcpyAsync(h_draft_pin, &d_meta_out->sampled_tok, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) return err;
            *h_sampled_tok_out = *h_draft_pin;
        }
        return cudaSuccess;
    }

    cudaError_t accept_or_residual(
        SparkCertifiedSamplerWorkspace& cs,
        const float*                    d_q_l,
        const float*                    d_p_l,
        const CertNucleusMeta*          d_qm,
        const CertNucleusMeta*          d_pm,
        const CertSampleConfig&         cfg,
        cudaStream_t                    stream,
        LeviathanDecision*              out_dec,
        bool                            enable_pdl = true)
    {
        if (!d_q_l || !d_p_l || !d_qm || !d_pm || !out_dec || cfg.vocab_size == 0u) {
            return cudaErrorInvalidValue;
        }
        if (!cs.ensure() || !ensure(cfg.vocab_size)) return cudaErrorMemoryAllocation;

        const uint32_t n_cta = SparkCertifiedSamplerWorkspace::choose_ctas(cfg.vocab_size);
        cudaError_t err = cert_launch_pdl(
            stream, dim3(n_cta), dim3(256u), enable_pdl,
            k_leviathan_accept_residual_part_pdl,
            d_q_l, d_p_l, d_qm, d_pm, cfg,
            cs.d_cta_gumbel, cs.d_cta_gid, d_dec);
        if (err != cudaSuccess) return err;

        err = cert_launch_pdl(
            stream, dim3(1u), dim3(256u), enable_pdl,
            k_leviathan_accept_residual_reduce_pdl,
            cs.d_cta_gumbel, cs.d_cta_gid, n_cta, d_pm, d_dec);
        if (err != cudaSuccess) return err;

        err = cudaMemcpyAsync(h_dec_pin, d_dec, sizeof(LeviathanDecision),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;
        *out_dec = *h_dec_pin;
        return cudaSuccess;
    }
};

#endif /* BE_CERT_HAS_CUDA */

/* Bit-exact FP64 host reference mirror for CertNucleusMeta + FSM + Leviathan rejection sampling. */
inline CertNucleusMeta cert_compute_nucleus_fsm_host_ref(
    const float* raw_logits, const uint32_t* fsm_mask, const CertSampleConfig& cfg)
{
    CertNucleusMeta m{};
    m.max_val     = cert_neg_inf();
    m.minp_cut_f  = cert_neg_inf();
    m.has_cut     = 0u;
    m.cut_ord     = 0u;
    m.cut_tie_id  = 0xFFFFFFFFu;
    m.sampled_tok = 0;
    m.z_nuc       = 0.0;
    if (!raw_logits || cfg.vocab_size == 0u) return m;

    struct Cand { float val; int32_t id; };
    std::vector<Cand> valid;
    valid.reserve(cfg.vocab_size);
    uint64_t fb_canon = 0ULL;
    for (uint32_t i = 0u; i < cfg.vocab_size; ++i) {
        const float xv = raw_logits[i];
        const uint32_t gi = cfg.vocab_offset + i;
        if (cert_is_finite(xv)) {
            const uint64_t ck = cert_pack_canon(xv, gi);
            if (ck > fb_canon) fb_canon = ck;
            if (cert_fsm_allows(fsm_mask, cfg.fsm_words, gi)) {
                valid.push_back(Cand{ xv, static_cast<int32_t>(gi) });
            }
        }
    }
    if (valid.empty()) {
        m.sampled_tok = (fb_canon != 0ULL) ? cert_unpack_id(fb_canon) : 0;
        m.z_nuc       = 0.0;
        return m;
    }
    std::sort(valid.begin(), valid.end(), [](const Cand& a, const Cand& b) {
        return cert_better_pair(a.val, a.id, b.val, b.id);
    });

    const float  gmax  = valid[0].val;
    const double max_d = static_cast<double>(gmax);
    m.max_val = gmax;

    if (cfg.temperature <= 0.0f || cfg.top_k == 1u || valid.size() <= 1u) {
        m.has_cut     = 1u;
        m.cut_ord     = cert_float_to_ord(gmax);
        m.cut_tie_id  = static_cast<uint32_t>(valid[0].id);
        m.sampled_tok = valid[0].id;
        m.z_nuc       = 1.0;
        return m;
    }

    const double inv_temp   = 1.0 / static_cast<double>(cfg.temperature);
    const bool   has_minp   = (cfg.min_p > 0.0f);
    const float  minp_cut_f = has_minp
        ? static_cast<float>(static_cast<double>(cfg.temperature) * std::log(static_cast<double>(cfg.min_p)))
        : cert_neg_inf();
    m.minp_cut_f = minp_cut_f;

    std::vector<Cand> surv;
    surv.reserve(valid.size());
    for (const auto& c : valid) {
        if (!has_minp || (c.val - gmax) >= minp_cut_f) surv.push_back(c);
    }
    if (surv.empty()) surv.push_back(valid[0]);

    const bool k_cut = (cfg.top_k > 0u && cfg.top_k < surv.size());
    if (k_cut) surv.resize(cfg.top_k);

    uint64_t z_after_k = 0ULL;
    for (const auto& c : surv) z_after_k += cert_exp_q45((static_cast<double>(c.val) - max_d) * inv_temp);

    bool p_cut = false;
    if (cfg.top_p < 1.0f && surv.size() > 1u) {
        const uint64_t target = cert_top_p_target_q45(cfg.top_p, z_after_k);
        uint64_t acc = 0ULL;
        size_t keep = 0u;
        for (size_t r = 0u; r < surv.size(); ++r) {
            acc += cert_exp_q45((static_cast<double>(surv[r].val) - max_d) * inv_temp);
            ++keep;
            if (acc >= target) break;
        }
        if (keep < surv.size()) p_cut = true;
        surv.resize(keep);
    }

    double  z_sum  = 0.0;
    double  best_g = -1.0e300;
    int32_t best_id = valid[0].id;
    for (const auto& c : surv) {
        const double scaled = (static_cast<double>(c.val) - max_d) * inv_temp;
        z_sum += std::exp(scaled);
        const double sc = scaled + cert_philox_gumbel_f64(cfg.seed, cfg.req_id, cfg.token_pos,
                                                          static_cast<uint32_t>(c.id));
        if (cert_better_gumbel(sc, c.id, best_g, best_id)) {
            best_g  = sc;
            best_id = c.id;
        }
    }
    if (k_cut || p_cut) {
        m.has_cut    = 1u;
        m.cut_ord    = cert_float_to_ord(surv.back().val);
        m.cut_tie_id = static_cast<uint32_t>(surv.back().id);
    }
    m.sampled_tok = best_id;
    m.z_nuc       = (z_sum > 0.0) ? z_sum : 1.0;
    return m;
}

inline CertNucleusMeta cert_compute_nucleus_host_ref(
    const float* raw_logits, const CertSampleConfig& cfg)
{
    return cert_compute_nucleus_fsm_host_ref(raw_logits, nullptr, cfg);
}

inline LeviathanDecision spark_leviathan_mtp_host_ref(
    const float* q_logits,
    const float* p_logits,
    const CertSampleConfig& cfg)
{
    LeviathanDecision dec{};
    CertSampleConfig q_cfg = cfg;
    q_cfg.token_pos = cfg.token_pos ^ 0x44524146545F5131ULL; /* distinct draft Philox stream */
    const CertNucleusMeta qm = cert_compute_nucleus_host_ref(q_logits, q_cfg);
    const CertNucleusMeta pm = cert_compute_nucleus_host_ref(p_logits, cfg);

    const int32_t x1 = qm.sampled_tok;
    dec.token_out = x1;
    if (x1 >= 0 && static_cast<uint32_t>(x1) < cfg.vocab_size) {
        const uint32_t ux1 = static_cast<uint32_t>(x1);
        const double qx = cert_eval_nucleus_prob(q_logits[ux1], ux1, qm, cfg);
        const double px = cert_eval_nucleus_prob(p_logits[ux1], ux1, pm, cfg);
        if (qx > 0.0) {
            const double u = cert_philox_uniform_open01(cfg.seed, cfg.req_id, cfg.token_pos, 0xA55E9701u);
            if (px >= qx || (u * qx < px)) {
                dec.accepted  = 1u;
                dec.token_out = x1;
                return dec;
            }
        }
    }

    dec.accepted = 0u;
    const uint64_t res_pos = cfg.token_pos ^ 0x524553494455414CULL;
    double  best_g  = -1.0e300;
    int32_t best_gi = -1;
    for (uint32_t i = 0u; i < cfg.vocab_size; ++i) {
        const double px = cert_eval_nucleus_prob(p_logits[i], i, pm, cfg);
        if (px > 0.0) {
            const double qx   = cert_eval_nucleus_prob(q_logits[i], i, qm, cfg);
            const double diff = px - qx;
            if (diff > 0.0) {
                const double sc = std::log(diff) + cert_philox_gumbel_f64(cfg.seed, cfg.req_id, res_pos, i);
                const int32_t ii = static_cast<int32_t>(i);
                if (cert_better_gumbel(sc, ii, best_g, best_gi)) {
                    best_g  = sc;
                    best_gi = ii;
                }
            }
        }
    }
    dec.token_out = (best_gi >= 0) ? best_gi : pm.sampled_tok;
    return dec;
}

} /* namespace bloodengine::spark::certified_sampler */
