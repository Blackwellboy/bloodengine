/*
 * spark_engram_fp8_fused.cuh — Bounded <= 4.0 GiB Packed FP8-E4M3 Direct-IO Engram Cache,
 *                              NVMe ASPM/L1.2 Keepalive Worker, Zero-SMEM Single-Pass PDL
 *                              `k_engram_fp8_row_rms`, and Merged 384-Thread 4-Stream PDL
 *                              `k_engram_merged_4stream_gate` for Blackwell GB10 (sm_121a).
 *
 * Components:
 *   A. Bounded Packed FP8-E4M3 Direct-IO Engram Cache (`BeEngramFp8LruCache`) +
 *      NVMe Keepalive Worker (`BeNvmeKeepalive`):
 *      - Packs gathered conditional-memory rows as FP8-E4M3 bytes + 1 FP32 or BF16 row scale
 *        (~3.92x smaller than FP32, ~1.96x smaller than BF16 -> ~3.92x smaller H2D transfer).
 *      - Strict bounded memory ceiling (default 4.0 GiB, configurable; advisory only — never
 *        refuses a load, seamlessly falling back to Direct-IO passthrough if ceiling is tiny).
 *      - Single prefaulted 4 KiB-aligned slab covering Direct-IO bounce buffer, FP8 payload,
 *        scale table, intrusive LRU nodes, and power-of-two hash buckets: O(1) hash-indexed
 *        LRU eviction and 0 heap allocations after `init()`.
 *      - Direct-IO reads (`O_DIRECT` + `POSIX_FADV_DONTNEED` on Linux; `F_NOCACHE` +
 *        `F_RDAHEAD=0` on macOS) for 0.0 MiB OS page-cache bloat.
 *      - Optional `BeNvmeKeepalive`: lightweight background worker issuing rotating-LBA
 *        4 KiB (or filesystem `dio_align`) Direct-IO preads after 7 ms of idle time
 *        (configurable via `BE_NVME_KEEPALIVE_MS`, rotating across 64 distinct 4 KiB
 *        offsets) to keep PCIe Gen5 NVMe drives out of APST Stage-1/Stage-2 sleep.
 *   B. Zero-SMEM Single-Pass PDL Fused `k_engram_fp8_row_rms`:
 *      - Unpacks FP8-E4M3 row bytes -> IEEE FP32 (via `cvt.rn.f16x2.e4m3x2` -> immediate FP32,
 *        zero `__half2` arithmetic), applies overflow-proof factored row-scale RMSNorm in FP32
 *        (safe for BOS-spike scales > 65,504 up to FLT_MAX), and multiplies by `rms_weight`
 *        in one single pass with only 8-float warp scratch, strict single-exit PDL, 0 spills,
 *        and 0 stack frame.
 *   C. Merged 4-Stream Conditional-Memory Gather + Key-Projection + RMSNorm + Gate Kernel
 *      (`k_engram_merged_4stream_gate`):
 *      - Fuses 4 parallel conditional-memory streams (`[4, D]` packed FP8 gather -> RMSNorm ->
 *        key/value projection -> sigmoid/SiLU/signed-sqrt gate -> residual add into
 *        `hidden[M, H]`) into a single 384-thread (4 streams x 3 warps) PDL kernel with 0
 *        intermediate HBM round-trips, 0 spills, 0 stack frame, and 0-ULP Law-7 parity across
 *        `M = 1` vs `M = 2..16`.
 *
 * Dual-compilation: compiles cleanly with both host C++17 (`clang++`/`g++`) and CUDA
 * (`nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 -Werror=all-warnings`).
 *
 * Licensed under the MIT License.
 */
#pragma once

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__has_include)
#  if __has_include("be_engram.h")
#    include "be_engram.h"
#  else
#    include "../../include/be_engram.h"
#  endif
#else
#  include "be_engram.h"
#endif

#if defined(__CUDACC__)
#  include <cuda_bf16.h>
#  include <cuda_fp16.h>
#  include <cuda_fp8.h>
#  include <cuda_runtime.h>
#  if defined(__has_include)
#    if __has_include("be_quant_math.cuh")
#      include "be_quant_math.cuh"
#    else
#      include "../common/be_quant_math.cuh"
#    endif
#  else
#    include "be_quant_math.cuh"
#  endif
#  define BE_ENGRAM_FP8_HAS_CUDA 1
#  define BE_ENGRAM_HD __host__ __device__ __forceinline__
#else
#  define BE_ENGRAM_FP8_HAS_CUDA 0
#  define BE_ENGRAM_HD static inline
#endif

namespace bloodengine::spark::engram_fp8 {

/* ============================================================================
 * Constants & Enums
 * ============================================================================ */

static constexpr size_t   kDefaultCacheMaxBytes        = 4ULL * 1024ULL * 1024ULL * 1024ULL; /* 4.0 GiB */
static constexpr uint32_t kDefaultKeepaliveIntervalMs  = 7u;     /* < Stage-1 APST threshold (25 ms) */
static constexpr uint32_t kDefaultKeepaliveReadBytes   = 4096u;  /* 4 KiB aligned O_DIRECT */
static constexpr uint32_t kDefaultKeepaliveLbaSlots    = 64u;    /* rotating 4 KiB LBA across 64 offsets */
static constexpr uint32_t kInvalidSlot                 = 0xFFFFFFFFu;
static constexpr uint32_t kEngramStreams               = 4u;
static constexpr uint32_t kMergedBlockThreads          = 384u; /* 4 streams x 96 threads (3 warps/stream) */
static constexpr uint32_t kThreadsPerStream            = 96u;
static constexpr uint32_t kWarpsPerStream              = 3u;
static constexpr uint32_t kRmsBlockThreads             = 256u;
static constexpr uint32_t kRmsWarps                    = 8u;
static constexpr float    kFp8E4m3Max                  = 448.0f;

enum class BeEngramScaleKind : uint8_t {
    FP32 = 0u, /* 4 bytes per row: D + 4 B (e.g. D=192 -> 196 B, 3.92x vs FP32, 1.96x vs BF16) */
    BF16 = 1u  /* 2 bytes per row: D + 2 B (e.g. D=96  ->  98 B, 3.92x vs FP32, 1.96x vs BF16) */
};

enum class BeEngramGateAct : uint8_t {
    SIGMOID             = 0u, /* sigmoid(dot(q_norm, k_norm) / sqrt(D)) */
    SILU                = 1u, /* silu(dot(q_norm, k_norm) / sqrt(D)) */
    SIGNED_SQRT_SIGMOID = 2u  /* sigmoid(copysign(sqrt(max(|s|, 1e-6)), s)) */
};

enum class BeEngramResidualMode : uint8_t {
    SPLIT_4STREAM = 0u, /* hidden[M, 4, D] (H = 4*D): stream s updates hidden[m, s*D + d] */
    SUM_TO_HIDDEN = 1u  /* hidden[M, D]    (H = D):   all 4 streams sum into hidden[m, d] */
};

/* ============================================================================
 * Portable Bit-Exact FP8-E4M3 / BF16 / BOS-Safe RMSNorm Math Primitives
 * (Zero __half2 arithmetic; identical semantics across Host C++17 and sm_121a)
 * ============================================================================ */

BE_ENGRAM_HD uint32_t be_f32_to_u32(float v) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
#endif
}

BE_ENGRAM_HD float be_u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(float));
    return v;
#endif
}

BE_ENGRAM_HD float be_rsqrtf(float x) {
#if defined(__CUDA_ARCH__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

BE_ENGRAM_HD float be_fmaf(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

BE_ENGRAM_HD float be_bf16_bits_to_f32(uint16_t bits) {
    return be_u32_to_f32(static_cast<uint32_t>(bits) << 16u);
}

BE_ENGRAM_HD uint16_t be_f32_to_bf16_bits_rn(float v) {
    const uint32_t x = be_f32_to_u32(v);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16u) | 0x0040u);
    }
    const uint32_t hi = x >> 16u;
    const uint32_t lo = x & 0xFFFFu;
    const uint32_t round_up = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + round_up);
}

/* Exact OCP FP8-E4M3FN decode -> IEEE FP32 (portable bit-exact across all 256 codes). */
BE_ENGRAM_HD float be_fp8_e4m3_to_f32_portable(uint8_t raw) {
    const uint32_t sign = (static_cast<uint32_t>(raw) & 0x80u) << 24u;
    const uint32_t exp  = (static_cast<uint32_t>(raw) >> 3u) & 0x0Fu;
    const uint32_t man  = static_cast<uint32_t>(raw) & 0x07u;
    if (exp == 15u && man == 7u) {
        return be_u32_to_f32(sign | 0x7FC00000u); /* quiet NaN */
    }
    if (exp == 0u) {
        if (man == 0u) {
            return be_u32_to_f32(sign); /* exact +/-0.0f */
        }
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return be_u32_to_f32(sign | be_f32_to_u32(mag));
    }
    const uint32_t f_bits = sign | ((exp + 120u) << 23u) | (man << 20u);
    return be_u32_to_f32(f_bits);
}

/* Exact OCP FP8-E4M3FN RNE satfinite encode: IEEE FP32 -> uint8_t (saturates at +/-448.0f). */
BE_ENGRAM_HD uint8_t be_f32_to_fp8_e4m3_portable(float v) {
    const uint32_t u     = be_f32_to_u32(v);
    const uint8_t  sign8 = static_cast<uint8_t>((u >> 24u) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint8_t>(sign8 | 0x7Fu); /* NaN */
    }
    if (abs_u >= 0x43E00000u) {
        return static_cast<uint8_t>(sign8 | 0x7Eu); /* saturate finite +/-448.0f */
    }
    if (abs_u == 0u) {
        return sign8; /* +/-0.0f */
    }
    const int      f_exp = static_cast<int>((abs_u >> 23u) & 0xFFu) - 127;
    const uint32_t f_man = abs_u & 0x7FFFFFu;
    if (f_exp >= -6) {
        const uint32_t man3 = f_man >> 20u;
        const uint32_t rem  = f_man & 0xFFFFFu;
        const bool round_up = (rem > 0x80000u) || (rem == 0x80000u && (man3 & 1u) != 0u);
        uint32_t code = (static_cast<uint32_t>(f_exp + 7) << 3u) | man3;
        if (round_up) ++code;
        if (code > 0x7Eu) code = 0x7Eu;
        return static_cast<uint8_t>(sign8 | static_cast<uint8_t>(code));
    }
    if (f_exp < -10) {
        return sign8; /* strictly below 0.5 * min_subnormal */
    }
    const uint32_t sig  = 0x800000u | f_man;
    const uint32_t sh   = static_cast<uint32_t>(14 - f_exp); /* in [21, 24] */
    uint32_t       q    = (sh < 32u) ? (sig >> sh) : 0u;
    const uint32_t mask = (1u << sh) - 1u;
    const uint32_t half = 1u << (sh - 1u);
    const uint32_t rem  = sig & mask;
    const bool round_up = (rem > half) || (rem == half && (q & 1u) != 0u);
    if (round_up) ++q;
    return static_cast<uint8_t>(sign8 | static_cast<uint8_t>(q));
}

BE_ENGRAM_HD float be_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

BE_ENGRAM_HD float be_apply_gate_act(float score, BeEngramGateAct act) {
    if (act == BeEngramGateAct::SILU) {
        return score * be_sigmoid_f32(score);
    }
    if (act == BeEngramGateAct::SIGNED_SQRT_SIGMOID) {
        float sc = score;
        if (sc == 0.0f) sc = 0.0f; /* canonicalize -0.0f -> +0.0f */
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        return be_sigmoid_f32(copysignf(mag, sc));
    }
    return be_sigmoid_f32(score);
}

/* Overflow-proof factored RMSNorm multiplier:
 * Given x_i = row_scale * u_i with u_i in [-448, +448] and mean_u2 = (1/D) * sum(u_i^2),
 * returns `row_scale / sqrt(mean((row_scale * u)^2) + eps)` without ever squaring
 * `row_scale` when |row_scale| >= 1.0f -> 0 NaN/Inf for BOS spikes > 65,504 up to FLT_MAX! */
BE_ENGRAM_HD float be_engram_factored_rms_scale(float mean_u2, float row_scale, float eps) {
    const float as = fabsf(row_scale);
    if (as == 0.0f || !isfinite(as)) {
        return 0.0f;
    }
    if (as >= 1.0f) {
        const float inv_s   = 1.0f / as;
        const float eps_eff = (eps * inv_s) * inv_s;
        const float denom   = mean_u2 + eps_eff;
        if (denom <= 0.0f) {
            return 0.0f;
        }
        return copysignf(be_rsqrtf(denom), row_scale);
    }
    const float s2    = as * as;
    const float denom = be_fmaf(mean_u2, s2, eps);
    if (denom <= 0.0f) {
        return 0.0f;
    }
    return row_scale * be_rsqrtf(denom);
}

/* Quantize an FP32 row [0..D) into packed FP8-E4M3 + 1 row scale (FP32 or BF16). */
static inline float be_engram_quantize_row_f32(
    const float* src,
    uint32_t D,
    BeEngramScaleKind scale_kind,
    uint8_t* dst_fp8,
    uint16_t* out_scale_bf16 = nullptr)
{
    if (!src || !dst_fp8 || D == 0u) {
        if (out_scale_bf16) *out_scale_bf16 = 0u;
        return 0.0f;
    }
    float absmax = 0.0f;
    for (uint32_t d = 0u; d < D; ++d) {
        const float v = src[d];
        if (std::isfinite(v)) {
            const float av = std::fabs(v);
            if (av > absmax) absmax = av;
        }
    }
    if (absmax == 0.0f) {
        std::memset(dst_fp8, 0, D);
        if (out_scale_bf16) *out_scale_bf16 = 0u;
        return 0.0f;
    }
    float scale = absmax / kFp8E4m3Max;
    uint16_t bf16_bits = 0u;
    if (scale_kind == BeEngramScaleKind::BF16) {
        bf16_bits = be_f32_to_bf16_bits_rn(scale);
        /* Ensure nonzero BF16 scale when absmax > 0 */
        if ((bf16_bits & 0x7FFFu) == 0u) {
            bf16_bits = 0x0080u; /* smallest positive normal BF16 (2^-126) */
        }
        scale = be_bf16_bits_to_f32(bf16_bits);
    } else {
        bf16_bits = be_f32_to_bf16_bits_rn(scale);
    }
    if (out_scale_bf16) *out_scale_bf16 = bf16_bits;
    for (uint32_t d = 0u; d < D; ++d) {
        const float v = std::isfinite(src[d]) ? src[d] : 0.0f;
        dst_fp8[d] = be_f32_to_fp8_e4m3_portable(v / scale);
    }
    return scale;
}

/* Quantize a BF16 row [0..D) into packed FP8-E4M3 + 1 row scale (FP32 or BF16). */
static inline float be_engram_quantize_row_bf16(
    const uint16_t* src_bf16,
    uint32_t D,
    BeEngramScaleKind scale_kind,
    uint8_t* dst_fp8,
    uint16_t* out_scale_bf16 = nullptr)
{
    if (!src_bf16 || !dst_fp8 || D == 0u) {
        if (out_scale_bf16) *out_scale_bf16 = 0u;
        return 0.0f;
    }
    float absmax = 0.0f;
    for (uint32_t d = 0u; d < D; ++d) {
        const float v = be_bf16_bits_to_f32(src_bf16[d]);
        if (std::isfinite(v)) {
            const float av = std::fabs(v);
            if (av > absmax) absmax = av;
        }
    }
    if (absmax == 0.0f) {
        std::memset(dst_fp8, 0, D);
        if (out_scale_bf16) *out_scale_bf16 = 0u;
        return 0.0f;
    }
    float scale = absmax / kFp8E4m3Max;
    uint16_t bf16_bits = 0u;
    if (scale_kind == BeEngramScaleKind::BF16) {
        bf16_bits = be_f32_to_bf16_bits_rn(scale);
        if ((bf16_bits & 0x7FFFu) == 0u) {
            bf16_bits = 0x0080u;
        }
        scale = be_bf16_bits_to_f32(bf16_bits);
    } else {
        bf16_bits = be_f32_to_bf16_bits_rn(scale);
    }
    if (out_scale_bf16) *out_scale_bf16 = bf16_bits;
    for (uint32_t d = 0u; d < D; ++d) {
        const float v = be_bf16_bits_to_f32(src_bf16[d]);
        const float fv = std::isfinite(v) ? v : 0.0f;
        dst_fp8[d] = be_f32_to_fp8_e4m3_portable(fv / scale);
    }
    return scale;
}

/* ============================================================================
 * Direct-IO File Helpers (O_DIRECT + POSIX_FADV_DONTNEED / macOS F_NOCACHE)
 * ============================================================================ */

static inline int be_engram_open_direct_ro(
    const char* path,
    uint32_t* out_dio_align = nullptr,
    bool* out_direct_io = nullptr)
{
    if (out_dio_align) *out_dio_align = 512u;
    if (out_direct_io) *out_direct_io = false;
    if (!path || !path[0]) return -1;

#if defined(__linux__) && defined(O_DIRECT)
    int fd = ::open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        const uint32_t align = be_engram_query_dio_align(fd);
        void* probe = nullptr;
        const size_t palign = (align > 4096u) ? static_cast<size_t>(align) : 4096u;
        bool dio_ok = false;
        if (::posix_memalign(&probe, palign, align) == 0 && probe) {
            ssize_t pr = 0;
            do {
                pr = ::pread(fd, probe, align, 0);
            } while (pr < 0 && errno == EINTR);
            dio_ok = (pr >= 0);
            std::free(probe);
        }
        if (dio_ok) {
            if (out_dio_align) *out_dio_align = align;
            if (out_direct_io) *out_direct_io = true;
            return fd;
        }
        ::close(fd);
    }
    fd = ::open(path, O_RDONLY);
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (out_dio_align) *out_dio_align = 512u;
    if (out_direct_io) *out_direct_io = false;
    return fd;
#else
    const int fd = ::open(path, O_RDONLY);
    if (fd >= 0) {
#ifdef F_NOCACHE
        (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
    }
    if (out_dio_align) *out_dio_align = 512u;
    if (out_direct_io) *out_direct_io = false;
    return fd;
#endif
}

static inline void be_engram_drop_page_cache(int fd, off_t off, off_t len, bool is_direct_io) {
#if defined(__linux__)
    if (fd >= 0 && !is_direct_io) {
        (void)::posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED);
    }
#else
    (void)fd;
    (void)off;
    (void)len;
    (void)is_direct_io;
#endif
}

/* ============================================================================
 * Component A1: Bounded <= 4.0 GiB Packed FP8-E4M3 Direct-IO Engram Cache
 *               (`BeEngramFp8LruCache`)
 * ============================================================================ */

struct BeEngramFp8CacheConfig {
    size_t            max_bytes       = kDefaultCacheMaxBytes; /* 4.0 GiB strict byte ceiling */
    uint32_t          row_dim         = BE_ENGRAM_HEAD_DIM;    /* 96 elements default */
    BeEngramScaleKind scale_kind      = BeEngramScaleKind::BF16;
    uint32_t          dio_align       = 512u;
    bool              prefault_slab   = true;

    static BeEngramFp8CacheConfig from_env(
        uint32_t dim = BE_ENGRAM_HEAD_DIM,
        BeEngramScaleKind kind = BeEngramScaleKind::BF16)
    {
        BeEngramFp8CacheConfig cfg{};
        cfg.row_dim    = dim;
        cfg.scale_kind = kind;
        if (const char* mb_s = std::getenv("BE_ENGRAM_FP8_CACHE_MB")) {
            char* end = nullptr;
            const long long mb = std::strtoll(mb_s, &end, 10);
            if (end != mb_s && mb >= 0) {
                cfg.max_bytes = static_cast<size_t>(mb) << 20u;
            }
        }
        return cfg;
    }
};

struct BeEngramFp8CacheStats {
    size_t   max_bytes           = 0u;
    size_t   total_slab_bytes    = 0u;
    size_t   packed_row_bytes    = 0u;
    uint32_t capacity            = 0u;
    uint32_t occupancy           = 0u;
    uint32_t hash_buckets        = 0u;
    uint64_t hits                = 0u;
    uint64_t misses              = 0u;
    uint64_t inserts             = 0u;
    uint64_t evictions           = 0u;
    uint64_t dio_reads           = 0u;
    uint64_t dio_bytes_read      = 0u;
    uint64_t bypass_loads        = 0u;
    double   compression_vs_f32  = 0.0;
    double   compression_vs_bf16 = 0.0;
    double   page_cache_delta_mb = 0.0;
};

class BeEngramFp8LruCache {
public:
    struct LruNode {
        uint64_t key;
        uint32_t lru_prev;
        uint32_t lru_next;
        uint32_t hash_prev;
        uint32_t hash_next;
        uint32_t bucket_idx;
        uint32_t valid;
    };
    static_assert(sizeof(LruNode) == 32u, "LruNode must stay compact at 32 bytes");

    BeEngramFp8LruCache() = default;
    BeEngramFp8LruCache(const BeEngramFp8LruCache&) = delete;
    BeEngramFp8LruCache& operator=(const BeEngramFp8LruCache&) = delete;

    ~BeEngramFp8LruCache() {
        destroy();
    }

    static inline size_t align_up_sz(size_t v, size_t a) noexcept {
        return (v + a - 1u) & ~(a - 1u);
    }

    static inline uint32_t pow2_floor_u32(uint32_t v) noexcept {
        if (v == 0u) return 1u;
        uint32_t p = 1u;
        while ((p << 1u) != 0u && (p << 1u) <= v) {
            p <<= 1u;
        }
        return p;
    }

    static inline uint32_t pow2_ceil_u32(uint32_t v) noexcept {
        if (v <= 1u) return 1u;
        uint32_t p = 1u;
        while (p < v && (p << 1u) != 0u) {
            p <<= 1u;
        }
        return p;
    }

    static inline uint64_t make_row_key(uint32_t shard_id, uint64_t row_idx) noexcept {
        return (static_cast<uint64_t>(shard_id & 0xFFFFu) << 48u) | (row_idx & 0x0000FFFFFFFFFFFFULL);
    }

    /* Advisory init: NEVER refuses load. If max_bytes is too small to fit even 1 slot + DIO
     * bounce buffer, enters bypass mode (capacity == 0, allocated_bytes == 0 <= max_bytes)
     * and still serves Direct-IO passthrough reads cleanly. */
    int init(const BeEngramFp8CacheConfig& cfg) {
        std::lock_guard<std::mutex> lk(mu_);
        destroy_locked();

        if (cfg.row_dim == 0u) return -1;
        max_bytes_   = cfg.max_bytes;
        row_dim_     = cfg.row_dim;
        scale_kind_  = cfg.scale_kind;
        scale_bytes_ = (cfg.scale_kind == BeEngramScaleKind::BF16) ? 2u : 4u;
        dio_align_   = (cfg.dio_align >= 512u && (cfg.dio_align & (cfg.dio_align - 1u)) == 0u)
                           ? cfg.dio_align
                           : 512u;

        stats_ = BeEngramFp8CacheStats{};
        stats_.max_bytes           = max_bytes_;
        stats_.packed_row_bytes    = static_cast<size_t>(row_dim_) + scale_bytes_;
        stats_.compression_vs_f32  = (4.0 * static_cast<double>(row_dim_)) /
                                     static_cast<double>(stats_.packed_row_bytes);
        stats_.compression_vs_bf16 = (2.0 * static_cast<double>(row_dim_)) /
                                     static_cast<double>(stats_.packed_row_bytes);

        /* Choose bounded Direct-IO bounce buffer size (always a multiple of dio_align_). */
        const size_t raw_bf16_row = static_cast<size_t>(row_dim_) * sizeof(uint16_t);
        const size_t min_bounce   = align_up_sz(raw_bf16_row + dio_align_, dio_align_);
        size_t bounce_bytes = min_bounce;
        if (max_bytes_ >= (2ULL << 20u)) {
            bounce_bytes = std::max(min_bounce, static_cast<size_t>(65536u));
        } else if (max_bytes_ >= 32768u) {
            bounce_bytes = std::max(min_bounce, static_cast<size_t>(8192u));
        } else if (max_bytes_ >= 8192u) {
            bounce_bytes = std::max(min_bounce, static_cast<size_t>(4096u));
        }
        bounce_bytes = align_up_sz(bounce_bytes, dio_align_);

        /* Compute exact maximum slot capacity whose single-slab layout fits strictly <= max_bytes_. */
        auto layout_total = [&](uint32_t cap, uint32_t buckets) -> size_t {
            size_t off = align_up_sz(bounce_bytes, 64u);
            off = align_up_sz(off + static_cast<size_t>(cap) * row_dim_, 64u);
            off = align_up_sz(off + static_cast<size_t>(cap) * scale_bytes_, 64u);
            off = align_up_sz(off + static_cast<size_t>(cap) * sizeof(LruNode), 64u);
            off += static_cast<size_t>(buckets) * sizeof(uint32_t);
            return off;
        };

        auto buckets_for_cap = [](uint32_t cap) -> uint32_t {
            if (cap <= 1u) return 1u;
            /* Keep load factor <= 1.0 when affordable, or <= 2.0 (power of 2) near ceiling */
            return pow2_ceil_u32(cap);
        };

        if (max_bytes_ == 0u || layout_total(1u, 1u) > max_bytes_) {
            /* Advisory bypass mode: 0 bytes allocated, never refuses load. */
            capacity_         = 0u;
            num_buckets_      = 0u;
            dio_bounce_bytes_ = 0u;
            total_slab_bytes_ = 0u;
            stats_.capacity   = 0u;
            return 0;
        }

        const size_t min_per_slot = static_cast<size_t>(row_dim_) + scale_bytes_ + sizeof(LruNode);
        uint64_t hi = (max_bytes_ - bounce_bytes) / std::max<size_t>(min_per_slot, 1u);
        if (hi > 0x3FFFFFFFULL) hi = 0x3FFFFFFFULL;
        uint64_t lo = 1ULL;
        uint32_t best_cap = 1u;
        uint32_t best_bkt = 1u;

        while (lo <= hi) {
            const uint64_t mid64 = lo + ((hi - lo) >> 1u);
            const uint32_t mid   = static_cast<uint32_t>(mid64);
            uint32_t bkt         = buckets_for_cap(mid);
            if (layout_total(mid, bkt) > max_bytes_) {
                /* Try floor power-of-2 buckets (load factor <= 2.0, still strictly O(1)) */
                const uint32_t bkt_half = pow2_floor_u32(mid);
                if (layout_total(mid, bkt_half) <= max_bytes_) {
                    best_cap = mid;
                    best_bkt = bkt_half;
                    lo = mid64 + 1ULL;
                } else {
                    hi = mid64 - 1ULL;
                }
            } else {
                best_cap = mid;
                best_bkt = bkt;
                lo = mid64 + 1ULL;
            }
        }

        const size_t slab_bytes = layout_total(best_cap, best_bkt);
        if (slab_bytes > max_bytes_) {
            capacity_ = 0u;
            total_slab_bytes_ = 0u;
            return 0;
        }

        void* raw = nullptr;
        const size_t mem_align = (dio_align_ > 4096u) ? static_cast<size_t>(dio_align_) : 4096u;
        if (::posix_memalign(&raw, mem_align, slab_bytes) != 0 || !raw) {
            /* Advisory: fall back to bypass mode if OS declines allocation */
            capacity_         = 0u;
            total_slab_bytes_ = 0u;
            return 0;
        }

        if (cfg.prefault_slab) {
            be_engram_prefault_host_buf(raw, slab_bytes);
        }

        slab_             = static_cast<uint8_t*>(raw);
        total_slab_bytes_ = slab_bytes;
        dio_bounce_bytes_ = bounce_bytes;
        capacity_         = best_cap;
        num_buckets_      = best_bkt;
        bucket_mask_      = best_bkt - 1u;

        size_t off = 0u;
        dio_bounce_ = slab_ + off;
        off = align_up_sz(off + dio_bounce_bytes_, 64u);

        fp8_data_ = slab_ + off;
        off = align_up_sz(off + static_cast<size_t>(capacity_) * row_dim_, 64u);

        scale_data_ = slab_ + off;
        off = align_up_sz(off + static_cast<size_t>(capacity_) * scale_bytes_, 64u);

        nodes_ = reinterpret_cast<LruNode*>(slab_ + off);
        off = align_up_sz(off + static_cast<size_t>(capacity_) * sizeof(LruNode), 64u);

        buckets_ = reinterpret_cast<uint32_t*>(slab_ + off);

        /* Initialize hash buckets and intrusive free-slot list (0 heap allocs) */
        for (uint32_t b = 0u; b < num_buckets_; ++b) {
            buckets_[b] = kInvalidSlot;
        }
        for (uint32_t s = 0u; s < capacity_; ++s) {
            nodes_[s].key        = 0ULL;
            nodes_[s].lru_prev   = kInvalidSlot;
            nodes_[s].lru_next   = (s + 1u < capacity_) ? (s + 1u) : kInvalidSlot;
            nodes_[s].hash_prev  = kInvalidSlot;
            nodes_[s].hash_next  = kInvalidSlot;
            nodes_[s].bucket_idx = 0u;
            nodes_[s].valid      = 0u;
        }
        free_head_ = 0u;
        lru_head_  = kInvalidSlot;
        lru_tail_  = kInvalidSlot;
        occupancy_ = 0u;

        stats_.total_slab_bytes = total_slab_bytes_;
        stats_.capacity         = capacity_;
        stats_.occupancy        = 0u;
        stats_.hash_buckets     = num_buckets_;
        return 0;
    }

    void destroy() {
        std::lock_guard<std::mutex> lk(mu_);
        destroy_locked();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!slab_ || capacity_ == 0u) return;
        for (uint32_t b = 0u; b < num_buckets_; ++b) {
            buckets_[b] = kInvalidSlot;
        }
        for (uint32_t s = 0u; s < capacity_; ++s) {
            nodes_[s].key        = 0ULL;
            nodes_[s].lru_prev   = kInvalidSlot;
            nodes_[s].lru_next   = (s + 1u < capacity_) ? (s + 1u) : kInvalidSlot;
            nodes_[s].hash_prev  = kInvalidSlot;
            nodes_[s].hash_next  = kInvalidSlot;
            nodes_[s].bucket_idx = 0u;
            nodes_[s].valid      = 0u;
        }
        free_head_       = 0u;
        lru_head_        = kInvalidSlot;
        lru_tail_        = kInvalidSlot;
        occupancy_       = 0u;
        stats_.occupancy = 0u;
    }

    /* O(1) lookup: copies packed FP8 row and FP32 row scale, promoting entry to MRU head. */
    bool lookup(uint64_t key, uint8_t* out_fp8, float* out_scale) {
        std::lock_guard<std::mutex> lk(mu_);
        if (capacity_ == 0u) {
            ++stats_.misses;
            return false;
        }
        const uint32_t slot = find_slot_locked(key);
        if (slot == kInvalidSlot) {
            ++stats_.misses;
            return false;
        }
        touch_mru_locked(slot);
        if (out_fp8) {
            std::memcpy(out_fp8, fp8_data_ + static_cast<size_t>(slot) * row_dim_, row_dim_);
        }
        if (out_scale) {
            *out_scale = read_slot_scale_locked(slot);
        }
        ++stats_.hits;
        return true;
    }

    /* Non-mutating membership check (does not alter LRU order or hit/miss counters). */
    bool contains(uint64_t key) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (capacity_ == 0u) return false;
        return find_slot_locked(key) != kInvalidSlot;
    }

    /* O(1) insert of already-packed FP8 row + FP32 scale (evicts LRU tail if full). */
    void insert_packed(uint64_t key, const uint8_t* fp8_row, float row_scale) {
        if (!fp8_row) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (capacity_ == 0u) return;
        insert_packed_locked(key, fp8_row, row_scale);
    }

    /* Quantize FP32 row -> FP8-E4M3 + scale and insert into O(1) LRU cache. Returns stored scale. */
    float insert_from_f32(
        uint64_t key,
        const float* src_f32,
        uint8_t* opt_out_fp8 = nullptr)
    {
        if (!src_f32) return 0.0f;
        std::lock_guard<std::mutex> lk(mu_);
        if (capacity_ == 0u) {
            if (opt_out_fp8) {
                return be_engram_quantize_row_f32(src_f32, row_dim_, scale_kind_, opt_out_fp8);
            }
            return 0.0f;
        }
        const uint32_t slot = acquire_slot_locked(key);
        uint8_t* dst = fp8_data_ + static_cast<size_t>(slot) * row_dim_;
        uint16_t bf16_sc = 0u;
        const float sc = be_engram_quantize_row_f32(src_f32, row_dim_, scale_kind_, dst, &bf16_sc);
        write_slot_scale_locked(slot, sc, bf16_sc);
        if (opt_out_fp8) {
            std::memcpy(opt_out_fp8, dst, row_dim_);
        }
        ++stats_.inserts;
        return sc;
    }

    /* Quantize BF16 row -> FP8-E4M3 + scale and insert into O(1) LRU cache. Returns stored scale. */
    float insert_from_bf16(
        uint64_t key,
        const uint16_t* src_bf16,
        uint8_t* opt_out_fp8 = nullptr)
    {
        if (!src_bf16) return 0.0f;
        std::lock_guard<std::mutex> lk(mu_);
        if (capacity_ == 0u) {
            if (opt_out_fp8) {
                return be_engram_quantize_row_bf16(src_bf16, row_dim_, scale_kind_, opt_out_fp8);
            }
            return 0.0f;
        }
        const uint32_t slot = acquire_slot_locked(key);
        uint8_t* dst = fp8_data_ + static_cast<size_t>(slot) * row_dim_;
        uint16_t bf16_sc = 0u;
        const float sc = be_engram_quantize_row_bf16(src_bf16, row_dim_, scale_kind_, dst, &bf16_sc);
        write_slot_scale_locked(slot, sc, bf16_sc);
        if (opt_out_fp8) {
            std::memcpy(opt_out_fp8, dst, row_dim_);
        }
        ++stats_.inserts;
        return sc;
    }

    /* Cache lookup with automatic Direct-IO (O_DIRECT / F_NOCACHE) miss fill from a BF16
     * Engram file descriptor. Zero heap allocations on cache hit OR miss (when cached);
     * works cleanly even in advisory bypass mode (capacity == 0). */
    bool get_or_load_bf16_row(
        uint64_t key,
        int fd,
        uint64_t file_byte_off,
        uint32_t fd_dio_align,
        bool is_direct_io,
        uint8_t* out_fp8,
        float* out_scale)
    {
        if (!out_fp8 || !out_scale || fd < 0) return false;
        std::lock_guard<std::mutex> lk(mu_);

        if (capacity_ > 0u) {
            const uint32_t hit_slot = find_slot_locked(key);
            if (hit_slot != kInvalidSlot) {
                touch_mru_locked(hit_slot);
                std::memcpy(out_fp8, fp8_data_ + static_cast<size_t>(hit_slot) * row_dim_, row_dim_);
                *out_scale = read_slot_scale_locked(hit_slot);
                ++stats_.hits;
                return true;
            }
        }
        ++stats_.misses;

        const double pc0 = be_engram_linux_cached_mb();
        const uint64_t align = (fd_dio_align >= 512u && (fd_dio_align & (fd_dio_align - 1u)) == 0u)
                                   ? static_cast<uint64_t>(fd_dio_align)
                                   : static_cast<uint64_t>(dio_align_);
        const uint64_t align_mask = align - 1ULL;
        const size_t raw_bytes = static_cast<size_t>(row_dim_) * sizeof(uint16_t);
        const uint64_t aligned_off = file_byte_off & ~align_mask;
        const uint64_t aligned_end = (file_byte_off + raw_bytes + align_mask) & ~align_mask;
        const size_t span = static_cast<size_t>(aligned_end - aligned_off);
        const size_t rel  = static_cast<size_t>(file_byte_off - aligned_off);

        uint8_t* bounce = dio_bounce_;
        void* temp_bounce = nullptr;
        if (!bounce || span > dio_bounce_bytes_) {
            /* Advisory bypass mode or oversized row: temporary aligned read buffer */
            const size_t mal = (align > 4096ULL) ? static_cast<size_t>(align) : 4096u;
            if (::posix_memalign(&temp_bounce, mal, span) != 0 || !temp_bounce) {
                return false;
            }
            bounce = static_cast<uint8_t*>(temp_bounce);
        }

        size_t total_got = 0u;
        while (total_got < span) {
            ssize_t got = 0;
            do {
                got = ::pread(
                    fd,
                    bounce + total_got,
                    span - total_got,
                    static_cast<off_t>(aligned_off + total_got));
            } while (got < 0 && errno == EINTR);
            if (got <= 0) break;
            total_got += static_cast<size_t>(got);
        }
        be_engram_drop_page_cache(fd, static_cast<off_t>(aligned_off), static_cast<off_t>(span), is_direct_io);

        if (total_got < rel + raw_bytes) {
            if (temp_bounce) std::free(temp_bounce);
            return false;
        }
        ++stats_.dio_reads;
        stats_.dio_bytes_read += total_got;

        const double pc1 = be_engram_linux_cached_mb();
        if (pc1 > pc0) stats_.page_cache_delta_mb += (pc1 - pc0);

        const uint16_t* row_bf16 = reinterpret_cast<const uint16_t*>(bounce + rel);
        uint16_t bf16_sc = 0u;
        float sc = 0.0f;

        if (capacity_ > 0u) {
            const uint32_t slot = acquire_slot_locked(key);
            uint8_t* dst = fp8_data_ + static_cast<size_t>(slot) * row_dim_;
            sc = be_engram_quantize_row_bf16(row_bf16, row_dim_, scale_kind_, dst, &bf16_sc);
            write_slot_scale_locked(slot, sc, bf16_sc);
            std::memcpy(out_fp8, dst, row_dim_);
            *out_scale = sc;
            ++stats_.inserts;
        } else {
            sc = be_engram_quantize_row_bf16(row_bf16, row_dim_, scale_kind_, out_fp8, &bf16_sc);
            *out_scale = sc;
            ++stats_.bypass_loads;
        }

        if (temp_bounce) std::free(temp_bounce);
        return true;
    }

    size_t max_bytes() const noexcept { return max_bytes_; }
    size_t total_slab_bytes() const noexcept { return total_slab_bytes_; }
    size_t packed_row_bytes() const noexcept { return static_cast<size_t>(row_dim_) + scale_bytes_; }
    uint32_t row_dim() const noexcept { return row_dim_; }
    uint32_t capacity() const noexcept { return capacity_; }
    uint32_t hash_buckets() const noexcept { return num_buckets_; }
    bool is_bypass_mode() const noexcept { return capacity_ == 0u; }

    uint32_t size() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return occupancy_;
    }

    double compression_vs_f32() const noexcept {
        const size_t pb = packed_row_bytes();
        return (pb > 0u) ? ((4.0 * static_cast<double>(row_dim_)) / static_cast<double>(pb)) : 0.0;
    }

    double compression_vs_bf16() const noexcept {
        const size_t pb = packed_row_bytes();
        return (pb > 0u) ? ((2.0 * static_cast<double>(row_dim_)) / static_cast<double>(pb)) : 0.0;
    }

    BeEngramFp8CacheStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        BeEngramFp8CacheStats s = stats_;
        s.occupancy = occupancy_;
        return s;
    }

private:
    static inline uint32_t hash_key_u64(uint64_t k, uint32_t mask) noexcept {
        uint64_t z = k ^ BE_ENGRAM_GOLDEN;
        z = (z ^ (z >> 30u)) * BE_ENGRAM_MIX1;
        z = (z ^ (z >> 27u)) * BE_ENGRAM_MIX2;
        z ^= (z >> 31u);
        return static_cast<uint32_t>(z) & mask;
    }

    void destroy_locked() noexcept {
        if (slab_) {
            std::free(slab_);
            slab_ = nullptr;
        }
        dio_bounce_       = nullptr;
        fp8_data_         = nullptr;
        scale_data_       = nullptr;
        nodes_            = nullptr;
        buckets_          = nullptr;
        total_slab_bytes_ = 0u;
        dio_bounce_bytes_ = 0u;
        capacity_         = 0u;
        num_buckets_      = 0u;
        bucket_mask_      = 0u;
        occupancy_        = 0u;
        free_head_        = kInvalidSlot;
        lru_head_         = kInvalidSlot;
        lru_tail_         = kInvalidSlot;
    }

    uint32_t find_slot_locked(uint64_t key) const noexcept {
        const uint32_t b = hash_key_u64(key, bucket_mask_);
        uint32_t cur = buckets_[b];
        while (cur != kInvalidSlot) {
            if (nodes_[cur].valid != 0u && nodes_[cur].key == key) {
                return cur;
            }
            cur = nodes_[cur].hash_next;
        }
        return kInvalidSlot;
    }

    void unlink_hash_locked(uint32_t slot) noexcept {
        LruNode& n = nodes_[slot];
        const uint32_t b = n.bucket_idx;
        if (n.hash_prev != kInvalidSlot) {
            nodes_[n.hash_prev].hash_next = n.hash_next;
        } else {
            buckets_[b] = n.hash_next;
        }
        if (n.hash_next != kInvalidSlot) {
            nodes_[n.hash_next].hash_prev = n.hash_prev;
        }
        n.hash_prev = kInvalidSlot;
        n.hash_next = kInvalidSlot;
    }

    void link_hash_locked(uint32_t slot, uint64_t key) noexcept {
        const uint32_t b = hash_key_u64(key, bucket_mask_);
        LruNode& n = nodes_[slot];
        n.key        = key;
        n.bucket_idx = b;
        n.hash_prev  = kInvalidSlot;
        n.hash_next  = buckets_[b];
        if (buckets_[b] != kInvalidSlot) {
            nodes_[buckets_[b]].hash_prev = slot;
        }
        buckets_[b] = slot;
        n.valid     = 1u;
    }

    void unlink_lru_locked(uint32_t slot) noexcept {
        LruNode& n = nodes_[slot];
        if (n.lru_prev != kInvalidSlot) {
            nodes_[n.lru_prev].lru_next = n.lru_next;
        } else {
            lru_head_ = n.lru_next;
        }
        if (n.lru_next != kInvalidSlot) {
            nodes_[n.lru_next].lru_prev = n.lru_prev;
        } else {
            lru_tail_ = n.lru_prev;
        }
        n.lru_prev = kInvalidSlot;
        n.lru_next = kInvalidSlot;
    }

    void push_mru_head_locked(uint32_t slot) noexcept {
        LruNode& n = nodes_[slot];
        n.lru_prev = kInvalidSlot;
        n.lru_next = lru_head_;
        if (lru_head_ != kInvalidSlot) {
            nodes_[lru_head_].lru_prev = slot;
        } else {
            lru_tail_ = slot;
        }
        lru_head_ = slot;
    }

    void touch_mru_locked(uint32_t slot) noexcept {
        if (slot == lru_head_) return;
        unlink_lru_locked(slot);
        push_mru_head_locked(slot);
    }

    /* Acquire an O(1) slot for `key`: updates in place if already present, pops from free list
     * if available, or evicts `lru_tail_` in O(1) if at strict capacity ceiling. */
    uint32_t acquire_slot_locked(uint64_t key) noexcept {
        const uint32_t existing = find_slot_locked(key);
        if (existing != kInvalidSlot) {
            touch_mru_locked(existing);
            return existing;
        }
        uint32_t slot = kInvalidSlot;
        if (free_head_ != kInvalidSlot) {
            slot = free_head_;
            free_head_ = nodes_[slot].lru_next;
            nodes_[slot].lru_prev = kInvalidSlot;
            nodes_[slot].lru_next = kInvalidSlot;
            ++occupancy_;
        } else {
            /* O(1) LRU eviction of tail slot */
            slot = lru_tail_;
            unlink_lru_locked(slot);
            unlink_hash_locked(slot);
            nodes_[slot].valid = 0u;
            ++stats_.evictions;
        }
        link_hash_locked(slot, key);
        push_mru_head_locked(slot);
        stats_.occupancy = occupancy_;
        return slot;
    }

    void write_slot_scale_locked(uint32_t slot, float scale_f32, uint16_t scale_bf16) noexcept {
        if (scale_kind_ == BeEngramScaleKind::BF16) {
            std::memcpy(scale_data_ + static_cast<size_t>(slot) * 2u, &scale_bf16, sizeof(uint16_t));
        } else {
            std::memcpy(scale_data_ + static_cast<size_t>(slot) * 4u, &scale_f32, sizeof(float));
        }
    }

    float read_slot_scale_locked(uint32_t slot) const noexcept {
        if (scale_kind_ == BeEngramScaleKind::BF16) {
            uint16_t bits = 0u;
            std::memcpy(&bits, scale_data_ + static_cast<size_t>(slot) * 2u, sizeof(uint16_t));
            return be_bf16_bits_to_f32(bits);
        }
        float sc = 0.0f;
        std::memcpy(&sc, scale_data_ + static_cast<size_t>(slot) * 4u, sizeof(float));
        return sc;
    }

    void insert_packed_locked(uint64_t key, const uint8_t* fp8_row, float row_scale) noexcept {
        const uint32_t slot = acquire_slot_locked(key);
        std::memcpy(fp8_data_ + static_cast<size_t>(slot) * row_dim_, fp8_row, row_dim_);
        const uint16_t bf16_sc = be_f32_to_bf16_bits_rn(row_scale);
        write_slot_scale_locked(slot, row_scale, bf16_sc);
        ++stats_.inserts;
    }

    mutable std::mutex    mu_{};
    size_t                max_bytes_        = 0u;
    size_t                total_slab_bytes_ = 0u;
    size_t                dio_bounce_bytes_ = 0u;
    uint32_t              row_dim_          = 0u;
    uint32_t              scale_bytes_      = 2u;
    uint32_t              dio_align_        = 512u;
    BeEngramScaleKind     scale_kind_       = BeEngramScaleKind::BF16;
    uint32_t              capacity_         = 0u;
    uint32_t              num_buckets_      = 0u;
    uint32_t              bucket_mask_      = 0u;
    uint32_t              occupancy_        = 0u;
    uint32_t              free_head_        = kInvalidSlot;
    uint32_t              lru_head_         = kInvalidSlot;
    uint32_t              lru_tail_         = kInvalidSlot;

    uint8_t*              slab_             = nullptr;
    uint8_t*              dio_bounce_       = nullptr;
    uint8_t*              fp8_data_         = nullptr;
    uint8_t*              scale_data_       = nullptr;
    LruNode*              nodes_            = nullptr;
    uint32_t*             buckets_          = nullptr;
    BeEngramFp8CacheStats stats_{};
};

/* ============================================================================
 * Component A2: NVMe APST / ASPM Keepalive Worker (`BeNvmeKeepalive`)
 *   - Default 7 ms interval (env `BE_NVME_KEEPALIVE_MS`, 0 disables), staying
 *     strictly below Stage-1 (25 ms) and Stage-2 (120 ms) APST wakeup stalls.
 *   - Rotating 4 KiB O_DIRECT LBA reads across 64 offsets (prevents single-LBA
 *     controller DRAM-cache hit from bypassing real NVMe link/NAND wakeup).
 * ============================================================================ */

static inline uint32_t be_nvme_keepalive_env_interval_ms(
    uint32_t fallback_ms = kDefaultKeepaliveIntervalMs) noexcept
{
    if (const char* s = std::getenv("BE_NVME_KEEPALIVE_MS")) {
        if (s[0] != '\0') {
            char* end = nullptr;
            const long long v = std::strtoll(s, &end, 10);
            if (end != s && v >= 0LL) {
                return static_cast<uint32_t>(std::min<long long>(v, 60000LL));
            }
        }
    }
    return fallback_ms;
}

struct BeNvmeKeepaliveStats {
    bool     running      = false;
    uint32_t interval_ms  = kDefaultKeepaliveIntervalMs;
    uint32_t read_bytes   = kDefaultKeepaliveReadBytes;
    uint32_t lba_slots    = kDefaultKeepaliveLbaSlots;
    uint32_t unique_lbas  = 0u;
    uint64_t last_lba_off = 0u;
    bool     direct_io    = false;
    uint64_t pings_issued = 0u;
    uint64_t ping_errors  = 0u;
    uint64_t bytes_read   = 0u;
};

class BeNvmeKeepalive {
public:
    BeNvmeKeepalive() = default;
    BeNvmeKeepalive(const BeNvmeKeepalive&) = delete;
    BeNvmeKeepalive& operator=(const BeNvmeKeepalive&) = delete;

    ~BeNvmeKeepalive() {
        stop();
    }

    static inline uint64_t monotonic_ns() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    /* Start keepalive worker by opening `file_path` with O_DIRECT / F_NOCACHE.
     * Passing `interval_ms == 0u` resolves `BE_NVME_KEEPALIVE_MS` (default 7 ms; 0 disables). */
    bool start_path(
        const char* file_path,
        uint32_t interval_ms = 0u,
        uint32_t requested_read_bytes = kDefaultKeepaliveReadBytes)
    {
        stop();
        if (!file_path || !file_path[0]) return false;
        uint32_t eff_interval = interval_ms;
        if (eff_interval == 0u) {
            eff_interval = be_nvme_keepalive_env_interval_ms(kDefaultKeepaliveIntervalMs);
            if (eff_interval == 0u) return false;
        }
        uint32_t dio_align = 4096u;
        bool is_dio = false;
        const int fd = be_engram_open_direct_ro(file_path, &dio_align, &is_dio);
        if (fd < 0) return false;
        const uint32_t min_read = std::max<uint32_t>(
            kDefaultKeepaliveReadBytes, is_dio ? dio_align : 512u);
        const uint32_t eff_read = std::max(requested_read_bytes, min_read);
        if (!start_internal(fd, /*owns_fd=*/true, is_dio, eff_interval, eff_read)) {
            ::close(fd);
            return false;
        }
        return true;
    }

    /* Start keepalive worker on an already-opened non-owning descriptor.
     * Passing `interval_ms == 0u` resolves `BE_NVME_KEEPALIVE_MS` (default 7 ms; 0 disables). */
    bool start_fd(
        int fd,
        bool is_direct_io,
        uint32_t interval_ms = 0u,
        uint32_t read_bytes = kDefaultKeepaliveReadBytes)
    {
        stop();
        if (fd < 0) return false;
        uint32_t eff_interval = interval_ms;
        if (eff_interval == 0u) {
            eff_interval = be_nvme_keepalive_env_interval_ms(kDefaultKeepaliveIntervalMs);
            if (eff_interval == 0u) return false;
        }
        const uint32_t eff_read = std::max<uint32_t>(
            (read_bytes >= 512u) ? read_bytes : kDefaultKeepaliveReadBytes,
            kDefaultKeepaliveReadBytes);
        return start_internal(fd, /*owns_fd=*/false, is_direct_io, eff_interval, eff_read);
    }

    /* Record real NVMe I/O activity so keepalive stays silent while I/O is active. */
    void notify_activity() noexcept {
        last_io_ns_.store(monotonic_ns(), std::memory_order_release);
    }

    /* Idempotent clean shutdown: wakes worker immediately via condvar and joins cleanly. */
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_.load(std::memory_order_acquire) && !worker_.joinable()) {
                release_resources_locked();
                return;
            }
            running_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        std::lock_guard<std::mutex> lk(mu_);
        release_resources_locked();
    }

    bool is_running() const noexcept {
        return running_.load(std::memory_order_acquire);
    }

    BeNvmeKeepaliveStats stats() const noexcept {
        BeNvmeKeepaliveStats s{};
        const uint64_t pings = pings_issued_.load(std::memory_order_relaxed);
        s.running      = running_.load(std::memory_order_acquire);
        s.interval_ms  = interval_ms_;
        s.read_bytes   = read_bytes_;
        s.lba_slots    = lba_slots_;
        s.unique_lbas  = static_cast<uint32_t>(
            std::min<uint64_t>(pings, static_cast<uint64_t>(lba_slots_)));
        s.last_lba_off = last_lba_off_.load(std::memory_order_relaxed);
        s.direct_io    = direct_io_;
        s.pings_issued = pings;
        s.ping_errors  = ping_errors_.load(std::memory_order_relaxed);
        s.bytes_read   = bytes_read_.load(std::memory_order_relaxed);
        return s;
    }

private:
    bool start_internal(
        int fd,
        bool owns_fd,
        bool is_dio,
        uint32_t interval_ms,
        uint32_t read_bytes)
    {
        std::lock_guard<std::mutex> lk(mu_);
        const uint32_t eff_interval = (interval_ms > 0u) ? interval_ms : kDefaultKeepaliveIntervalMs;
        const size_t aligned_sz = (static_cast<size_t>(read_bytes) + 4095u) & ~static_cast<size_t>(4095u);
        void* buf = nullptr;
        if (::posix_memalign(&buf, 4096u, aligned_sz) != 0 || !buf) {
            return false;
        }
        std::memset(buf, 0, aligned_sz);

        uint64_t file_sz = 0ULL;
        struct stat st{};
        if (::fstat(fd, &st) == 0 && st.st_size > 0) {
            file_sz = static_cast<uint64_t>(st.st_size);
        }
        const uint64_t max_slots = (file_sz >= aligned_sz) ? (file_sz / aligned_sz) : 1ULL;
        const uint32_t lba_slots = static_cast<uint32_t>(
            std::min<uint64_t>(kDefaultKeepaliveLbaSlots, std::max<uint64_t>(1ULL, max_slots)));

        fd_          = fd;
        owns_fd_     = owns_fd;
        direct_io_   = is_dio;
        interval_ms_ = eff_interval;
        read_bytes_  = static_cast<uint32_t>(aligned_sz);
        lba_slots_   = lba_slots;
        lba_cursor_  = 0ULL;
        aligned_buf_ = static_cast<uint8_t*>(buf);

        pings_issued_.store(0u, std::memory_order_relaxed);
        ping_errors_.store(0u, std::memory_order_relaxed);
        bytes_read_.store(0u, std::memory_order_relaxed);
        last_lba_off_.store(0u, std::memory_order_relaxed);
        last_io_ns_.store(monotonic_ns(), std::memory_order_release);
        running_.store(true, std::memory_order_release);

        worker_ = std::thread([this]() { worker_loop(); });
        return true;
    }

    void release_resources_locked() noexcept {
        if (aligned_buf_) {
            std::free(aligned_buf_);
            aligned_buf_ = nullptr;
        }
        if (fd_ >= 0) {
            be_engram_drop_page_cache(
                fd_, 0,
                static_cast<off_t>(static_cast<uint64_t>(lba_slots_) * read_bytes_),
                direct_io_);
            if (owns_fd_) {
                ::close(fd_);
            }
            fd_ = -1;
        }
        owns_fd_   = false;
        direct_io_ = false;
    }

    void worker_loop() {
        const uint64_t interval_ns = static_cast<uint64_t>(interval_ms_) * 1000000ULL;
        std::unique_lock<std::mutex> lk(mu_);
        while (running_.load(std::memory_order_acquire)) {
            const uint64_t now = monotonic_ns();
            const uint64_t last = last_io_ns_.load(std::memory_order_acquire);
            const uint64_t elapsed = (now >= last) ? (now - last) : 0ULL;
            if (elapsed < interval_ns) {
                const uint64_t wait_ns = interval_ns - elapsed;
                cv_.wait_for(
                    lk,
                    std::chrono::nanoseconds(wait_ns),
                    [this]() { return !running_.load(std::memory_order_acquire); });
                continue;
            }

            const int fd = fd_;
            uint8_t* buf = aligned_buf_;
            const uint32_t rbytes = read_bytes_;
            const uint32_t slots  = (lba_slots_ > 0u) ? lba_slots_ : 1u;
            const uint64_t slot   = lba_cursor_ % static_cast<uint64_t>(slots);
            ++lba_cursor_;
            const uint64_t off    = slot * static_cast<uint64_t>(rbytes);
            const bool is_dio     = direct_io_;
            lk.unlock();

            if (fd >= 0 && buf && rbytes > 0u) {
                ssize_t got = 0;
                do {
                    got = ::pread(fd, buf, rbytes, static_cast<off_t>(off));
                } while (got < 0 && errno == EINTR);
                be_engram_drop_page_cache(fd, static_cast<off_t>(off), static_cast<off_t>(rbytes), is_dio);
                last_lba_off_.store(off, std::memory_order_relaxed);
                if (got > 0) {
                    pings_issued_.fetch_add(1u, std::memory_order_relaxed);
                    bytes_read_.fetch_add(static_cast<uint64_t>(got), std::memory_order_relaxed);
                } else {
                    ping_errors_.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            last_io_ns_.store(monotonic_ns(), std::memory_order_release);

            lk.lock();
        }
    }

    mutable std::mutex      mu_{};
    std::condition_variable cv_{};
    std::thread             worker_{};
    std::atomic<bool>       running_{false};
    std::atomic<uint64_t>   last_io_ns_{0u};
    std::atomic<uint64_t>   pings_issued_{0u};
    std::atomic<uint64_t>   ping_errors_{0u};
    std::atomic<uint64_t>   bytes_read_{0u};
    std::atomic<uint64_t>   last_lba_off_{0u};

    int                     fd_          = -1;
    bool                    owns_fd_     = false;
    bool                    direct_io_   = false;
    uint32_t                interval_ms_ = kDefaultKeepaliveIntervalMs;
    uint32_t                read_bytes_  = kDefaultKeepaliveReadBytes;
    uint32_t                lba_slots_   = kDefaultKeepaliveLbaSlots;
    uint64_t                lba_cursor_  = 0ULL;
    uint8_t*                aligned_buf_ = nullptr;
};

/* ============================================================================
 * Component B: Zero-SMEM Single-Pass PDL Fused `k_engram_fp8_row_rms`
 * Component C: Merged 384-Thread 4-Stream PDL `k_engram_merged_4stream_gate`
 * ============================================================================ */

#if BE_ENGRAM_FP8_HAS_CUDA

/* Device-side FP8-E4M3 -> FP32 unpack (cvt.rn.f16x2.e4m3x2 -> immediate FP32, zero __half2 math). */
__device__ __forceinline__ float dev_fp8_e4m3_to_f32(uint8_t raw) {
    return bloodengine::cuda_math::fp8_e4m3_to_f32(raw);
}

__device__ __forceinline__ float2 dev_fp8_e4m3x2_to_f32x2(uint16_t raw2) {
    return bloodengine::cuda_math::fp8_e4m3x2_to_f32x2(raw2);
}

__device__ __forceinline__ float dev_warp_sum_f32(float v) {
    return bloodengine::cuda_math::warp_reduce_sum(v);
}

/* Shared core for `k_engram_fp8_row_rms` (supports both FP32 and BF16 row scales):
 * - Single-pass register-resident path for D <= 2048 (0 HBM re-reads, 0 spills, 0 stack!).
 * - Aligned uint32_t 4-byte vectorized E4M3x2 PTX unpack for D % 4 == 0, scalar single-pass
 *   for odd/unaligned D (e.g. D = 317).
 * - Only 8-float warp scratch (`s_warp[8]`, 32 bytes total SMEM).
 * - Factored RMSNorm scaling guarantees 0 NaN/Inf for BOS spikes > 65,504 up to FLT_MAX. */
__device__ __forceinline__ void dev_engram_fp8_row_rms_body(
    const uint8_t* __restrict__ row_fp8,
    float row_scale,
    const float*   __restrict__ rms_weight,
    float*         __restrict__ row_out,
    uint32_t D,
    float eps,
    float (&s_warp)[kRmsWarps])
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    const bool aligned4 = ((D & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(row_fp8) & 3u) == 0u);

    if (D <= 1024u && aligned4) {
        /* 1-pass coalesced 4-byte E4M3x2 load per thread (only 4 scalar FP32 registers!) */
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        const uint32_t base = tid * 4u;
        float sq = 0.0f;
        if (base < D) {
            const uint32_t pack4 = *reinterpret_cast<const uint32_t*>(row_fp8 + base);
            const float2 p01 = dev_fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(pack4 & 0xFFFFu));
            const float2 p23 = dev_fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(pack4 >> 16u));
            u0 = p01.x;
            u1 = p01.y;
            u2 = p23.x;
            u3 = p23.y;
            sq = fmaf(u0, u0, fmaf(u1, u1, fmaf(u2, u2, u3 * u3)));
        }
        const float ws = dev_warp_sum_f32(sq);
        if (lane == 0u) s_warp[warp] = ws;
        __syncthreads();
        if (warp == 0u) {
            const float t = dev_warp_sum_f32((lane < kRmsWarps) ? s_warp[lane] : 0.0f);
            if (lane == 0u) s_warp[0] = t;
        }
        __syncthreads();
        const float mean_u2 = s_warp[0] / static_cast<float>(D);
        const float sf      = be_engram_factored_rms_scale(mean_u2, row_scale, eps);
        if (base < D) {
            const float w0 = rms_weight ? __ldg(rms_weight + base + 0u) : 1.0f;
            const float w1 = rms_weight ? __ldg(rms_weight + base + 1u) : 1.0f;
            const float w2 = rms_weight ? __ldg(rms_weight + base + 2u) : 1.0f;
            const float w3 = rms_weight ? __ldg(rms_weight + base + 3u) : 1.0f;
            row_out[base + 0u] = (u0 * sf) * w0;
            row_out[base + 1u] = (u1 * sf) * w1;
            row_out[base + 2u] = (u2 * sf) * w2;
            row_out[base + 3u] = (u3 * sf) * w3;
        }
    } else if (D <= 2048u) {
        /* 1-pass scalar register-resident path for odd/unaligned D (e.g. D=317) or 1024 < D <= 2048.
         * Explicit scalar registers u0..u7 (no dynamic array indexing -> 0 spills, 0 stack!). */
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
        float sq = 0.0f;
        if (tid +    0u < D) { u0 = dev_fp8_e4m3_to_f32(row_fp8[tid +    0u]); sq = fmaf(u0, u0, sq); }
        if (tid +  256u < D) { u1 = dev_fp8_e4m3_to_f32(row_fp8[tid +  256u]); sq = fmaf(u1, u1, sq); }
        if (tid +  512u < D) { u2 = dev_fp8_e4m3_to_f32(row_fp8[tid +  512u]); sq = fmaf(u2, u2, sq); }
        if (tid +  768u < D) { u3 = dev_fp8_e4m3_to_f32(row_fp8[tid +  768u]); sq = fmaf(u3, u3, sq); }
        if (tid + 1024u < D) { u4 = dev_fp8_e4m3_to_f32(row_fp8[tid + 1024u]); sq = fmaf(u4, u4, sq); }
        if (tid + 1280u < D) { u5 = dev_fp8_e4m3_to_f32(row_fp8[tid + 1280u]); sq = fmaf(u5, u5, sq); }
        if (tid + 1536u < D) { u6 = dev_fp8_e4m3_to_f32(row_fp8[tid + 1536u]); sq = fmaf(u6, u6, sq); }
        if (tid + 1792u < D) { u7 = dev_fp8_e4m3_to_f32(row_fp8[tid + 1792u]); sq = fmaf(u7, u7, sq); }

        const float ws = dev_warp_sum_f32(sq);
        if (lane == 0u) s_warp[warp] = ws;
        __syncthreads();
        if (warp == 0u) {
            const float t = dev_warp_sum_f32((lane < kRmsWarps) ? s_warp[lane] : 0.0f);
            if (lane == 0u) s_warp[0] = t;
        }
        __syncthreads();
        const float mean_u2 = s_warp[0] / static_cast<float>(D);
        const float sf      = be_engram_factored_rms_scale(mean_u2, row_scale, eps);

        if (tid +    0u < D) row_out[tid +    0u] = (u0 * sf) * (rms_weight ? __ldg(rms_weight + tid +    0u) : 1.0f);
        if (tid +  256u < D) row_out[tid +  256u] = (u1 * sf) * (rms_weight ? __ldg(rms_weight + tid +  256u) : 1.0f);
        if (tid +  512u < D) row_out[tid +  512u] = (u2 * sf) * (rms_weight ? __ldg(rms_weight + tid +  512u) : 1.0f);
        if (tid +  768u < D) row_out[tid +  768u] = (u3 * sf) * (rms_weight ? __ldg(rms_weight + tid +  768u) : 1.0f);
        if (tid + 1024u < D) row_out[tid + 1024u] = (u4 * sf) * (rms_weight ? __ldg(rms_weight + tid + 1024u) : 1.0f);
        if (tid + 1280u < D) row_out[tid + 1280u] = (u5 * sf) * (rms_weight ? __ldg(rms_weight + tid + 1280u) : 1.0f);
        if (tid + 1536u < D) row_out[tid + 1536u] = (u6 * sf) * (rms_weight ? __ldg(rms_weight + tid + 1536u) : 1.0f);
        if (tid + 1792u < D) row_out[tid + 1792u] = (u7 * sf) * (rms_weight ? __ldg(rms_weight + tid + 1792u) : 1.0f);
    } else {
        /* Streaming fallback for very wide D > 2048 (still only 8-float SMEM, 0 spills, 0 stack). */
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += kRmsBlockThreads) {
            const float u = dev_fp8_e4m3_to_f32(row_fp8[d]);
            sq = fmaf(u, u, sq);
        }
        const float ws = dev_warp_sum_f32(sq);
        if (lane == 0u) s_warp[warp] = ws;
        __syncthreads();
        if (warp == 0u) {
            const float t = dev_warp_sum_f32((lane < kRmsWarps) ? s_warp[lane] : 0.0f);
            if (lane == 0u) s_warp[0] = t;
        }
        __syncthreads();
        const float mean_u2 = s_warp[0] / static_cast<float>(D);
        const float sf      = be_engram_factored_rms_scale(mean_u2, row_scale, eps);
        for (uint32_t d = tid; d < D; d += kRmsBlockThreads) {
            const float u = dev_fp8_e4m3_to_f32(row_fp8[d]);
            const float w = rms_weight ? __ldg(rms_weight + d) : 1.0f;
            row_out[d] = (u * sf) * w;
        }
    }
}

/* Strict single-exit PDL kernel: FP8-E4M3 row unpack + FP32 scale + RMSNorm + weight. */
__global__ __launch_bounds__(256, 4) void k_engram_fp8_row_rms(
    const uint8_t* __restrict__ fp8_rows,    /* [M, D] packed FP8-E4M3 */
    const float*   __restrict__ row_scales,  /* [M] FP32 row scales (BOS-spike safe) */
    const float*   __restrict__ rms_weight,  /* [D] FP32 RMSNorm weights (nullable -> 1.0f) */
    float*         __restrict__ out_f32,     /* [M, D] FP32 output */
    uint32_t M,
    uint32_t D,
    float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_warp[kRmsWarps];
    const uint32_t m = blockIdx.x;
    if (m < M && D > 0u) {
        const size_t row_off = static_cast<size_t>(m) * D;
        dev_engram_fp8_row_rms_body(
            fp8_rows + row_off,
            row_scales[m],
            rms_weight,
            out_f32 + row_off,
            D,
            eps,
            s_warp);
    }
    BE_PDL_TAIL();
}

/* Companion overload taking compact 2-byte BF16 row scales from `BeEngramFp8LruCache`. */
__global__ __launch_bounds__(256, 4) void k_engram_fp8_row_rms_bf16scale(
    const uint8_t*  __restrict__ fp8_rows,        /* [M, D] packed FP8-E4M3 */
    const uint16_t* __restrict__ row_scales_bf16, /* [M] BF16 row scales (full FP32 exp range) */
    const float*    __restrict__ rms_weight,      /* [D] FP32 RMSNorm weights (nullable -> 1.0f) */
    float*          __restrict__ out_f32,         /* [M, D] FP32 output */
    uint32_t M,
    uint32_t D,
    float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_warp[kRmsWarps];
    const uint32_t m = blockIdx.x;
    if (m < M && D > 0u) {
        const size_t row_off = static_cast<size_t>(m) * D;
        dev_engram_fp8_row_rms_body(
            fp8_rows + row_off,
            be_bf16_bits_to_f32(row_scales_bf16[m]),
            rms_weight,
            out_f32 + row_off,
            D,
            eps,
            s_warp);
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_engram_fp8_row_rms(
    cudaStream_t stream,
    const uint8_t* fp8_rows,
    const float* row_scales,
    const float* rms_weight,
    float* out_f32,
    uint32_t M,
    uint32_t D,
    float eps = 1e-6f,
    bool enable_pdl = true)
{
    if (M == 0u || D == 0u) return cudaSuccess;
    return bloodengine::cuda_math::be_launch_pdl(
        stream, dim3(M), dim3(kRmsBlockThreads), 0u, enable_pdl,
        k_engram_fp8_row_rms, fp8_rows, row_scales, rms_weight, out_f32, M, D, eps);
}

inline cudaError_t launch_engram_fp8_row_rms_bf16scale(
    cudaStream_t stream,
    const uint8_t* fp8_rows,
    const uint16_t* row_scales_bf16,
    const float* rms_weight,
    float* out_f32,
    uint32_t M,
    uint32_t D,
    float eps = 1e-6f,
    bool enable_pdl = true)
{
    if (M == 0u || D == 0u) return cudaSuccess;
    return bloodengine::cuda_math::be_launch_pdl(
        stream, dim3(M), dim3(kRmsBlockThreads), 0u, enable_pdl,
        k_engram_fp8_row_rms_bf16scale, fp8_rows, row_scales_bf16, rms_weight, out_f32, M, D, eps);
}

/* ============================================================================
 * Component C: Merged 384-Thread 4-Stream Conditional-Memory Gather +
 *              Key-Projection + RMSNorm + Gate + Residual Add Kernel
 *              (`k_engram_merged_4stream_gate`)
 *
 * Grid:  dim3(M)  (1 CTA per token -> 0-ULP M=1 == M=2..16 Law-7 parity!)
 * Block: dim3(384) (4 parallel streams x 96 threads = 4 x 3 dedicated warps!)
 *
 * Fuses 4 logical stages with 0 intermediate HBM round-trips:
 *   1. Gather row r = gather_idx ? gather_idx[m*4 + s] : (m*4 + s) from packed FP8 table.
 *   2. Factored BOS-safe RMSNorm(e[s], rms_w[s], eps) + key/value projections + query RMSNorm.
 *   3. Fused gate = act(dot(q_norm[s], k[s]) / sqrt(D)) (sigmoid / SiLU / signed-sqrt-sigmoid).
 *   4. Residual add into hidden[M, H] (SPLIT_4STREAM: H=4*D; SUM_TO_HIDDEN: H=D).
 * ============================================================================ */

__device__ __forceinline__ void dev_engram_accum_elem(
    const uint8_t* __restrict__ row_fp8,
    const float*   __restrict__ q_ptr,
    const float*   __restrict__ rms_w,
    const float*   __restrict__ k_proj_w,
    const float*   __restrict__ v_proj_w,
    const float*   __restrict__ q_rms_w,
    size_t sw_off,
    uint32_t d,
    float& u_sq,
    float& q_sq,
    float& raw_dot,
    float& out_v)
{
    const float u  = dev_fp8_e4m3_to_f32(row_fp8[d]);
    const float q  = q_ptr[d];
    const float wr = rms_w    ? __ldg(rms_w    + sw_off + d) : 1.0f;
    const float wk = k_proj_w ? __ldg(k_proj_w + sw_off + d) : 1.0f;
    const float wv = v_proj_w ? __ldg(v_proj_w + sw_off + d) : 1.0f;
    const float wq = q_rms_w  ? __ldg(q_rms_w  + sw_off + d) : 1.0f;
    u_sq    = fmaf(u, u, u_sq);
    q_sq    = fmaf(q, q, q_sq);
    raw_dot = fmaf(q * wq, (u * wr) * wk, raw_dot);
    out_v   = (u * wr) * wv;
}

__global__ __launch_bounds__(384, 2) void k_engram_merged_4stream_gate(
    const uint8_t*  __restrict__ fp8_table,  /* [num_rows, D] packed FP8-E4M3 */
    const float*    __restrict__ row_scales, /* [num_rows] FP32 row scales (BOS-spike safe) */
    const uint32_t* __restrict__ gather_idx, /* nullable [M, 4] indirect row indices */
    const float*    __restrict__ rms_w,      /* nullable [4, D] stream RMSNorm weight */
    const float*    __restrict__ k_proj_w,   /* nullable [4, D] key projection weight */
    const float*    __restrict__ v_proj_w,   /* nullable [4, D] value projection weight */
    const float*    __restrict__ q_rms_w,    /* nullable [4, D] query RMSNorm weight */
    const float*    __restrict__ q_in,       /* nullable [M, 4, D] explicit query (else hidden) */
    float*          __restrict__ hidden,     /* [M, H] in-place residual (H = 4*D or H = D) */
    uint32_t M,
    uint32_t D,
    uint32_t H,
    float eps,
    uint32_t gate_act_u32,
    uint32_t residual_mode_u32)
{
    BE_PDL_ENTRY();
    __shared__ float    s_red[kEngramStreams][kWarpsPerStream][3]; /* 36 floats = 144 B */
    __shared__ float    s_eff_scale[kEngramStreams];               /*  4 floats =  16 B */
    __shared__ uint32_t s_row_id[kEngramStreams];                  /*  4 u32    =  16 B */

    const uint32_t m = blockIdx.x;
    if (m < M && D > 0u) {
        const uint32_t tid        = threadIdx.x;                  /* 0..383 */
        const uint32_t s          = tid / kThreadsPerStream;      /* 0..3 */
        const uint32_t ltid       = tid - s * kThreadsPerStream;  /* 0..95 */
        const uint32_t lwarp      = ltid >> 5u;                   /* 0..2 */
        const uint32_t lane       = ltid & 31u;                   /* 0..31 */
        const bool sum_to_hidden  = (residual_mode_u32 == static_cast<uint32_t>(BeEngramResidualMode::SUM_TO_HIDDEN));
        const BeEngramGateAct act = static_cast<BeEngramGateAct>(gate_act_u32);

        const uint32_t row_id = gather_idx
                                    ? gather_idx[static_cast<size_t>(m) * kEngramStreams + s]
                                    : (m * kEngramStreams + s);
        if (ltid == 0u) {
            s_row_id[s] = row_id;
        }

        const uint8_t* row_fp8 = fp8_table + static_cast<size_t>(row_id) * D;
        const size_t   sw_off  = static_cast<size_t>(s) * D;
        const float*   q_ptr   = q_in
                                     ? (q_in + (static_cast<size_t>(m) * kEngramStreams + s) * D)
                                     : (sum_to_hidden
                                            ? (hidden + static_cast<size_t>(m) * H)
                                            : (hidden + static_cast<size_t>(m) * H + sw_off));

        /* Fast in-register value cache for SPLIT_4STREAM with D <= 1056 (11 * 96 >= 1024).
         * Explicit scalar registers v0..v10 guarantee 0 spills and 0 stack frame. */
        const bool reg_fast = (!sum_to_hidden) && (D <= 1056u) && (H >= kEngramStreams * D);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        float v8 = 0.0f, v9 = 0.0f, v10 = 0.0f;

        float u_sq    = 0.0f;
        float q_sq    = 0.0f;
        float raw_dot = 0.0f;

        if (reg_fast) {
            if (ltid +   0u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid +   0u, u_sq, q_sq, raw_dot, v0);
            if (ltid +  96u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid +  96u, u_sq, q_sq, raw_dot, v1);
            if (ltid + 192u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 192u, u_sq, q_sq, raw_dot, v2);
            if (ltid + 288u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 288u, u_sq, q_sq, raw_dot, v3);
            if (ltid + 384u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 384u, u_sq, q_sq, raw_dot, v4);
            if (ltid + 480u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 480u, u_sq, q_sq, raw_dot, v5);
            if (ltid + 576u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 576u, u_sq, q_sq, raw_dot, v6);
            if (ltid + 672u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 672u, u_sq, q_sq, raw_dot, v7);
            if (ltid + 768u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 768u, u_sq, q_sq, raw_dot, v8);
            if (ltid + 864u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 864u, u_sq, q_sq, raw_dot, v9);
            if (ltid + 960u < D) dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, ltid + 960u, u_sq, q_sq, raw_dot, v10);
        } else {
            for (uint32_t d = ltid; d < D; d += kThreadsPerStream) {
                float dummy = 0.0f;
                dev_engram_accum_elem(row_fp8, q_ptr, rms_w, k_proj_w, v_proj_w, q_rms_w, sw_off, d, u_sq, q_sq, raw_dot, dummy);
            }
        }

        u_sq    = dev_warp_sum_f32(u_sq);
        q_sq    = dev_warp_sum_f32(q_sq);
        raw_dot = dev_warp_sum_f32(raw_dot);
        if (lane == 0u) {
            s_red[s][lwarp][0] = u_sq;
            s_red[s][lwarp][1] = q_sq;
            s_red[s][lwarp][2] = raw_dot;
        }
        __syncthreads();

        /* 4 lanes of warp 0 compute all 4 stream gates in deterministic (w0 + w1) + w2 order */
        if (tid < kEngramStreams) {
            const uint32_t st    = tid;
            const float tot_u    = (s_red[st][0][0] + s_red[st][1][0]) + s_red[st][2][0];
            const float tot_q    = (s_red[st][0][1] + s_red[st][1][1]) + s_red[st][2][1];
            const float tot_dot  = (s_red[st][0][2] + s_red[st][1][2]) + s_red[st][2][2];
            const float inv_d    = 1.0f / static_cast<float>(D);
            const float r_scale  = row_scales[s_row_id[st]];
            const float e_sf     = be_engram_factored_rms_scale(tot_u * inv_d, r_scale, eps);
            const float q_denom  = tot_q * inv_d + eps;
            const float q_inv    = (q_denom > 0.0f) ? rsqrtf(q_denom) : 0.0f;
            const float inv_sq_d = rsqrtf(static_cast<float>(D));
            const float score    = (tot_dot * q_inv) * (e_sf * inv_sq_d);
            const float gate     = be_apply_gate_act(score, act);
            s_eff_scale[st]      = gate * e_sf;
        }
        __syncthreads();

        /* Stage 4: Residual add into hidden[M, H] (0 intermediate HBM round-trips, 0 atomics) */
        if (reg_fast) {
            const float es = s_eff_scale[s];
            float* dst = hidden + static_cast<size_t>(m) * H + sw_off;
            if (ltid +   0u < D) dst[ltid +   0u] = fmaf(es, v0,  dst[ltid +   0u]);
            if (ltid +  96u < D) dst[ltid +  96u] = fmaf(es, v1,  dst[ltid +  96u]);
            if (ltid + 192u < D) dst[ltid + 192u] = fmaf(es, v2,  dst[ltid + 192u]);
            if (ltid + 288u < D) dst[ltid + 288u] = fmaf(es, v3,  dst[ltid + 288u]);
            if (ltid + 384u < D) dst[ltid + 384u] = fmaf(es, v4,  dst[ltid + 384u]);
            if (ltid + 480u < D) dst[ltid + 480u] = fmaf(es, v5,  dst[ltid + 480u]);
            if (ltid + 576u < D) dst[ltid + 576u] = fmaf(es, v6,  dst[ltid + 576u]);
            if (ltid + 672u < D) dst[ltid + 672u] = fmaf(es, v7,  dst[ltid + 672u]);
            if (ltid + 768u < D) dst[ltid + 768u] = fmaf(es, v8,  dst[ltid + 768u]);
            if (ltid + 864u < D) dst[ltid + 864u] = fmaf(es, v9,  dst[ltid + 864u]);
            if (ltid + 960u < D) dst[ltid + 960u] = fmaf(es, v10, dst[ltid + 960u]);
        } else if (!sum_to_hidden) {
            const float es = s_eff_scale[s];
            float* dst = hidden + static_cast<size_t>(m) * H;
            for (uint32_t d = ltid; d < D; d += kThreadsPerStream) {
                const uint32_t h_idx = s * D + d;
                if (h_idx < H) {
                    const float u  = dev_fp8_e4m3_to_f32(row_fp8[d]);
                    const float wr = rms_w    ? __ldg(rms_w    + sw_off + d) : 1.0f;
                    const float wv = v_proj_w ? __ldg(v_proj_w + sw_off + d) : 1.0f;
                    dst[h_idx] = fmaf(es, (u * wr) * wv, dst[h_idx]);
                }
            }
        } else {
            /* SUM_TO_HIDDEN: all 384 threads cooperatively write each d in fixed s=0..3 order */
            const uint32_t out_d = (H < D) ? H : D;
            float* dst = hidden + static_cast<size_t>(m) * H;
            for (uint32_t d = tid; d < out_d; d += kMergedBlockThreads) {
                float acc = dst[d];
                #pragma unroll
                for (uint32_t st = 0u; st < kEngramStreams; ++st) {
                    const float es   = s_eff_scale[st];
                    const uint32_t r = s_row_id[st];
                    const size_t off = static_cast<size_t>(st) * D + d;
                    const float u    = dev_fp8_e4m3_to_f32(fp8_table[static_cast<size_t>(r) * D + d]);
                    const float wr   = rms_w    ? __ldg(rms_w    + off) : 1.0f;
                    const float wv   = v_proj_w ? __ldg(v_proj_w + off) : 1.0f;
                    acc = fmaf(es, (u * wr) * wv, acc);
                }
                dst[d] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_engram_merged_4stream_gate(
    cudaStream_t stream,
    const uint8_t* fp8_table,
    const float* row_scales,
    const uint32_t* gather_idx,
    const float* rms_w,
    const float* k_proj_w,
    const float* v_proj_w,
    const float* q_rms_w,
    const float* q_in,
    float* hidden,
    uint32_t M,
    uint32_t D,
    uint32_t H,
    float eps = 1e-6f,
    BeEngramGateAct gate_act = BeEngramGateAct::SIGMOID,
    BeEngramResidualMode residual_mode = BeEngramResidualMode::SPLIT_4STREAM,
    bool enable_pdl = true)
{
    if (M == 0u || D == 0u || H == 0u) return cudaSuccess;
    return bloodengine::cuda_math::be_launch_pdl(
        stream, dim3(M), dim3(kMergedBlockThreads), 0u, enable_pdl,
        k_engram_merged_4stream_gate,
        fp8_table, row_scales, gather_idx, rms_w, k_proj_w, v_proj_w, q_rms_w, q_in, hidden,
        M, D, H, eps,
        static_cast<uint32_t>(gate_act),
        static_cast<uint32_t>(residual_mode));
}

#endif /* BE_ENGRAM_FP8_HAS_CUDA */

/* ============================================================================
 * Host Mirror Execution of Kernel Algorithms (Used for macOS Host Validation
 * & Cross-Checking Exact Kernel Reduction Semantics Without a CUDA GPU)
 * ============================================================================ */

static inline void engram_fp8_row_rms_host(
    const uint8_t* fp8_rows,
    const float* row_scales,
    const float* rms_weight,
    float* out_f32,
    uint32_t M,
    uint32_t D,
    float eps)
{
    if (!fp8_rows || !row_scales || !out_f32 || M == 0u || D == 0u) return;
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t row_off = static_cast<size_t>(m) * D;
        const uint8_t* rfp8  = fp8_rows + row_off;
        float* rout          = out_f32 + row_off;

        /* Mirror 8-warp x 32-lane block reduction deterministically per row m */
        float warp_sum[kRmsWarps] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t w = 0u; w < kRmsWarps; ++w) {
            float lane_val[32];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t tid = (w << 5u) | lane;
                float sq = 0.0f;
                if (D <= 1024u && (D & 3u) == 0u) {
                    const uint32_t base = tid * 4u;
                    if (base < D) {
                        const float u0 = be_fp8_e4m3_to_f32_portable(rfp8[base + 0u]);
                        const float u1 = be_fp8_e4m3_to_f32_portable(rfp8[base + 1u]);
                        const float u2 = be_fp8_e4m3_to_f32_portable(rfp8[base + 2u]);
                        const float u3 = be_fp8_e4m3_to_f32_portable(rfp8[base + 3u]);
                        sq = std::fma(u0, u0, std::fma(u1, u1, std::fma(u2, u2, u3 * u3)));
                    }
                } else {
                    for (uint32_t d = tid; d < D; d += kRmsBlockThreads) {
                        const float u = be_fp8_e4m3_to_f32_portable(rfp8[d]);
                        sq = std::fma(u, u, sq);
                    }
                }
                lane_val[lane] = sq;
            }
            for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
                float next_val[32];
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    next_val[lane] = lane_val[lane] + lane_val[lane ^ offset];
                }
                std::memcpy(lane_val, next_val, sizeof(lane_val));
            }
            warp_sum[w] = lane_val[0];
        }
        float lane0_w[32];
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            lane0_w[lane] = (lane < kRmsWarps) ? warp_sum[lane] : 0.0f;
        }
        for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
            float next_val[32];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                next_val[lane] = lane0_w[lane] + lane0_w[lane ^ offset];
            }
            std::memcpy(lane0_w, next_val, sizeof(lane0_w));
        }
        const float total_sq = lane0_w[0];
        const float mean_u2 = total_sq / static_cast<float>(D);
        const float sf      = be_engram_factored_rms_scale(mean_u2, row_scales[m], eps);
        for (uint32_t d = 0u; d < D; ++d) {
            const float u = be_fp8_e4m3_to_f32_portable(rfp8[d]);
            const float w = rms_weight ? rms_weight[d] : 1.0f;
            rout[d] = (u * sf) * w;
        }
    }
}

static inline void engram_merged_4stream_gate_host(
    const uint8_t* fp8_table,
    const float* row_scales,
    const uint32_t* gather_idx,
    const float* rms_w,
    const float* k_proj_w,
    const float* v_proj_w,
    const float* q_rms_w,
    const float* q_in,
    float* hidden,
    uint32_t M,
    uint32_t D,
    uint32_t H,
    float eps,
    BeEngramGateAct gate_act,
    BeEngramResidualMode residual_mode)
{
    if (!fp8_table || !row_scales || !hidden || M == 0u || D == 0u || H == 0u) return;
    const bool sum_to_hidden = (residual_mode == BeEngramResidualMode::SUM_TO_HIDDEN);
    const float inv_d        = 1.0f / static_cast<float>(D);
    const float inv_sq_d     = 1.0f / std::sqrt(static_cast<float>(D));

    for (uint32_t m = 0u; m < M; ++m) {
        uint32_t row_ids[kEngramStreams] = {0u, 0u, 0u, 0u};
        float eff_scale[kEngramStreams]  = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t s = 0u; s < kEngramStreams; ++s) {
            const uint32_t r = gather_idx
                                   ? gather_idx[static_cast<size_t>(m) * kEngramStreams + s]
                                   : (m * kEngramStreams + s);
            row_ids[s] = r;
            const uint8_t* row_fp8 = fp8_table + static_cast<size_t>(r) * D;
            const size_t   sw_off  = static_cast<size_t>(s) * D;
            const float*   q_ptr   = q_in
                                         ? (q_in + (static_cast<size_t>(m) * kEngramStreams + s) * D)
                                         : (sum_to_hidden
                                                ? (hidden + static_cast<size_t>(m) * H)
                                                : (hidden + static_cast<size_t>(m) * H + sw_off));

            float w_usq[kWarpsPerStream] = {0.0f, 0.0f, 0.0f};
            float w_qsq[kWarpsPerStream] = {0.0f, 0.0f, 0.0f};
            float w_dot[kWarpsPerStream] = {0.0f, 0.0f, 0.0f};

            for (uint32_t lw = 0u; lw < kWarpsPerStream; ++lw) {
                float lu[32], lq[32], ld[32];
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t ltid = (lw << 5u) | lane;
                    float usq = 0.0f, qsq = 0.0f, dot = 0.0f;
                    for (uint32_t d = ltid; d < D; d += kThreadsPerStream) {
                        const float u  = be_fp8_e4m3_to_f32_portable(row_fp8[d]);
                        const float q  = q_ptr[d];
                        const float wr = rms_w    ? rms_w[sw_off + d]    : 1.0f;
                        const float wk = k_proj_w ? k_proj_w[sw_off + d] : 1.0f;
                        const float wq = q_rms_w  ? q_rms_w[sw_off + d]  : 1.0f;
                        usq = std::fma(u, u, usq);
                        qsq = std::fma(q, q, qsq);
                        dot = std::fma(q * wq, (u * wr) * wk, dot);
                    }
                    lu[lane] = usq;
                    lq[lane] = qsq;
                    ld[lane] = dot;
                }
                for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
                    float nu[32], nq[32], nd[32];
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        nu[lane] = lu[lane] + lu[lane ^ offset];
                        nq[lane] = lq[lane] + lq[lane ^ offset];
                        nd[lane] = ld[lane] + ld[lane ^ offset];
                    }
                    std::memcpy(lu, nu, sizeof(lu));
                    std::memcpy(lq, nq, sizeof(lq));
                    std::memcpy(ld, nd, sizeof(ld));
                }
                w_usq[lw] = lu[0];
                w_qsq[lw] = lq[0];
                w_dot[lw] = ld[0];
            }
            const float tot_u   = (w_usq[0] + w_usq[1]) + w_usq[2];
            const float tot_q   = (w_qsq[0] + w_qsq[1]) + w_qsq[2];
            const float tot_dot = (w_dot[0] + w_dot[1]) + w_dot[2];
            const float e_sf    = be_engram_factored_rms_scale(tot_u * inv_d, row_scales[r], eps);
            const float q_denom = tot_q * inv_d + eps;
            const float q_inv   = (q_denom > 0.0f) ? (1.0f / std::sqrt(q_denom)) : 0.0f;
            const float score   = (tot_dot * q_inv) * (e_sf * inv_sq_d);
            const float gate    = be_apply_gate_act(score, gate_act);
            eff_scale[s]        = gate * e_sf;
        }

        float* dst = hidden + static_cast<size_t>(m) * H;
        if (!sum_to_hidden) {
            for (uint32_t s = 0u; s < kEngramStreams; ++s) {
                const float es = eff_scale[s];
                const uint8_t* row_fp8 = fp8_table + static_cast<size_t>(row_ids[s]) * D;
                const size_t sw_off = static_cast<size_t>(s) * D;
                for (uint32_t d = 0u; d < D; ++d) {
                    const uint32_t h_idx = s * D + d;
                    if (h_idx < H) {
                        const float u  = be_fp8_e4m3_to_f32_portable(row_fp8[d]);
                        const float wr = rms_w    ? rms_w[sw_off + d]    : 1.0f;
                        const float wv = v_proj_w ? v_proj_w[sw_off + d] : 1.0f;
                        dst[h_idx] = std::fma(es, (u * wr) * wv, dst[h_idx]);
                    }
                }
            }
        } else {
            const uint32_t out_d = (H < D) ? H : D;
            for (uint32_t d = 0u; d < out_d; ++d) {
                float acc = dst[d];
                for (uint32_t s = 0u; s < kEngramStreams; ++s) {
                    const float es = eff_scale[s];
                    const uint32_t r = row_ids[s];
                    const size_t off = static_cast<size_t>(s) * D + d;
                    const float u  = be_fp8_e4m3_to_f32_portable(fp8_table[static_cast<size_t>(r) * D + d]);
                    const float wr = rms_w    ? rms_w[off]    : 1.0f;
                    const float wv = v_proj_w ? v_proj_w[off] : 1.0f;
                    acc = std::fma(es, (u * wr) * wv, acc);
                }
                dst[d] = acc;
            }
        }
    }
}

} /* namespace bloodengine::spark::engram_fp8 */
