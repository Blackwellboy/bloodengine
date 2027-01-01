/*
 * test_engram_fp8_fused.cu — Dual Host (macOS/Linux C++17) & Blackwell sm_121a CUDA
 *                            Verification Suite for `spark_engram_fp8_fused.cuh`.
 *
 * Test coverage:
 *   1. Bounded `BeEngramFp8LruCache` + `BeNvmeKeepalive`:
 *      - Exact 256-code OCP FP8-E4M3FN encode/decode round-trip (+ GPU hardware parity on CUDA)
 *      - Strict byte-ceiling enforcement across multiple ceilings & advisory bypass mode
 *      - Exact ~3.92x packed size vs FP32 (~1.96x vs BF16) H2D reduction
 *      - O(1) hash-indexed LRU eviction correctness & 20,000-op zero-heap-churn stress
 *      - End-to-end Direct-IO (`O_DIRECT` / `F_NOCACHE`) file-backed miss/hit + BOS-spike row
 *      - `BeNvmeKeepalive` clean start/stop lifecycle, idle 512 B pings, activity suppression, 0 leaks
 *   2. `k_engram_fp8_row_rms`:
 *      - Accuracy vs exact FP64 reference across odd/aligned shapes
 *        (`M in {1, 7, 137}`, `D in {128, 317, 1024}`, plus `D = 2049` wide fallback)
 *      - BOS-spike large-scale safety (`> 65,504` up to `1e28`, negative/tiny/zero scales -> 0 NaN/Inf)
 *      - 0-ULP `M=1 == M=7 == M=137` parity (+ PDL on == PDL off on CUDA)
 *   3. `k_engram_merged_4stream_gate`:
 *      - Exact parity vs unfused 4-stage FP64 reference across `SPLIT_4STREAM` (`H=4*D`) and
 *        `SUM_TO_HIDDEN` (`H=D`), `D in {96, 128, 317, 1024, 1536}`, indirect gather, BOS spikes
 *        (`> 65,504`), and `SIGMOID` / `SILU` / `SIGNED_SQRT_SIGMOID` gates
 *      - 0-ULP Law-7 parity across `M = 1 == M = 5 == M = 16` (+ PDL on == PDL off on CUDA)
 *
 * Host build (macOS / Linux):
 *   clang++ -O3 -std=c++17 -Wall -Wextra -Werror \
 *     -I<repo>/native/include -I<repo>/native/cuda/common -I<repo>/native/cuda/spark \
 *     -x c++ native/cuda/tests/test_engram_fp8_fused.cu -o /tmp/test_w15c -lpthread
 *
 * CUDA build (Blackwell GB10 sm_121a):
 *   nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 -Werror=all-warnings -Xptxas=-v \
 *     -I<repo>/native/include -I<repo>/native/cuda/common -I<repo>/native/cuda/spark \
 *     native/cuda/tests/test_engram_fp8_fused.cu -o /tmp/test_w15c -lpthread
 *
 * Licensed under the MIT License.
 */
#if defined(__has_include)
#  if __has_include("spark_engram_fp8_fused.cuh")
#    include "spark_engram_fp8_fused.cuh"
#  else
#    include "../spark/spark_engram_fp8_fused.cuh"
#  endif
#else
#  include "spark_engram_fp8_fused.cuh"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace bloodengine::spark::engram_fp8;

#if BE_ENGRAM_FP8_HAS_CUDA
namespace test_cuda_helpers {

__global__ __launch_bounds__(256, 4) void k_test_decode_all_e4m3(float* __restrict__ out256) {
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 256u) {
        out256[i] = dev_fp8_e4m3_to_f32(static_cast<uint8_t>(i));
    }
    BE_PDL_TAIL();
}

} /* namespace test_cuda_helpers */
#endif

namespace {

static int g_failures = 0;

#define W15C_CHECK(cond, ...)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);                    \
            std::fprintf(stderr, __VA_ARGS__);                                               \
            std::fprintf(stderr, "\n");                                                      \
            ++g_failures;                                                                    \
        }                                                                                    \
    } while (0)

#if BE_ENGRAM_FP8_HAS_CUDA
#define W15C_CUDA(call)                                                                      \
    do {                                                                                     \
        const cudaError_t _err = (call);                                                     \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "  [FAIL] CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(_err));                                          \
            ++g_failures;                                                                    \
            return;                                                                          \
        }                                                                                    \
    } while (0)
#endif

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

    float normal_f32(float stddev = 1.0f) {
        const double u1 = uniform01();
        const double u2 = uniform01();
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.28318530717958647692 * u2;
        return static_cast<float>(r * std::cos(th)) * stddev;
    }

    uint8_t next_finite_fp8() {
        /* Pick uniformly from all 254 finite OCP E4M3FN codes (excluding 0x7F and 0xFF) */
        uint8_t c = static_cast<uint8_t>(next_u32() & 0xFFu);
        if ((c & 0x7Fu) == 0x7Fu) {
            c = static_cast<uint8_t>(c & 0xFEu);
        }
        return c;
    }
};

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
}

static inline uint64_t count_bit_diffs(const float* a, const float* b, size_t n) {
    uint64_t diffs = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) {
            ++diffs;
        }
    }
    return diffs;
}

/* ============================================================================
 * Test 1: Bounded BeEngramFp8LruCache + Direct-IO + BeNvmeKeepalive
 * ============================================================================ */

static void test_1_fp8_lru_cache_and_keepalive() {
    std::printf("[Test 1] Bounded BeEngramFp8LruCache + Direct-IO + BeNvmeKeepalive...\n");

    /* 1a. Verify exact 254-code OCP FP8-E4M3FN encode/decode round-trip + NaN/saturation */
    uint32_t rt_mismatches = 0u;
    for (uint32_t c = 0u; c < 256u; ++c) {
        const uint8_t raw = static_cast<uint8_t>(c);
        const float decoded = be_fp8_e4m3_to_f32_portable(raw);
        if ((raw & 0x7Fu) == 0x7Fu) {
            W15C_CHECK(std::isnan(decoded), "Expected NaN for FP8 code 0x%02X", c);
            continue;
        }
        W15C_CHECK(std::isfinite(decoded), "Expected finite float for FP8 code 0x%02X", c);
        const uint8_t reencoded = be_f32_to_fp8_e4m3_portable(decoded);
        if (reencoded != raw) {
            ++rt_mismatches;
        }
    }
    W15C_CHECK(rt_mismatches == 0u, "FP8-E4M3FN round-trip mismatches=%u", rt_mismatches);
    W15C_CHECK(be_f32_to_fp8_e4m3_portable(999.0f) == 0x7Eu, "Expected +sat to 0x7E (+448.0)");
    W15C_CHECK(be_f32_to_fp8_e4m3_portable(-999.0f) == 0xFEu, "Expected -sat to 0xFE (-448.0)");
    W15C_CHECK(be_fp8_e4m3_to_f32_portable(0x7Eu) == 448.0f, "Expected 0x7E == 448.0f");
    W15C_CHECK(be_fp8_e4m3_to_f32_portable(0x01u) == (1.0f / 512.0f), "Expected 0x01 == 2^-9");

#if BE_ENGRAM_FP8_HAS_CUDA
    {
        float* d_out256 = nullptr;
        W15C_CUDA(cudaMalloc(&d_out256, 256u * sizeof(float)));
        W15C_CUDA(bloodengine::cuda_math::be_launch_pdl(
            nullptr, dim3(1), dim3(256), 0u, true, test_cuda_helpers::k_test_decode_all_e4m3, d_out256));
        W15C_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_gpu256(256u);
        W15C_CUDA(cudaMemcpy(h_gpu256.data(), d_out256, 256u * sizeof(float), cudaMemcpyDeviceToHost));
        W15C_CUDA(cudaFree(d_out256));
        uint32_t gpu_host_diffs = 0u;
        for (uint32_t c = 0u; c < 256u; ++c) {
            if ((c & 0x7Fu) == 0x7Fu) {
                W15C_CHECK(std::isnan(h_gpu256[c]), "GPU E4M3 NaN mismatch at 0x%02X", c);
            } else {
                const float ref = be_fp8_e4m3_to_f32_portable(static_cast<uint8_t>(c));
                if (f32_bits(h_gpu256[c]) != f32_bits(ref)) ++gpu_host_diffs;
            }
        }
        W15C_CHECK(gpu_host_diffs == 0u, "GPU vs host E4M3 decode diffs=%u", gpu_host_diffs);
    }
#endif

    /* 1b. Verify default 4.0 GiB ceiling & ~3.92x packed compression vs FP32 (~1.96x vs BF16) */
    {
        BeEngramFp8CacheConfig def_cfg{};
        W15C_CHECK(def_cfg.max_bytes == 4ULL * 1024ULL * 1024ULL * 1024ULL,
                   "Default cache ceiling must be exact 4.0 GiB");
        W15C_CHECK(kDefaultKeepaliveIntervalMs == 250u, "Default keepalive interval must be 250 ms");
        W15C_CHECK(kDefaultKeepaliveReadBytes == 512u, "Default keepalive read size must be 512 B");

        /* D = 96 (canonical Engram head dim) + BF16 scale (2 B) => 98 B vs 384 B FP32 (3.9184x) */
        BeEngramFp8CacheConfig cfg96{};
        cfg96.max_bytes  = 256u * 1024u;
        cfg96.row_dim    = BE_ENGRAM_HEAD_DIM; /* 96 */
        cfg96.scale_kind = BeEngramScaleKind::BF16;
        BeEngramFp8LruCache cache96;
        W15C_CHECK(cache96.init(cfg96) == 0, "cache96.init failed");
        const double ratio_f32_96  = cache96.compression_vs_f32();
        const double ratio_bf16_96 = cache96.compression_vs_bf16();
        W15C_CHECK(cache96.packed_row_bytes() == 98u, "Expected 98 B packed row for D=96 BF16 scale");
        W15C_CHECK(std::fabs(ratio_f32_96 - (384.0 / 98.0)) < 1e-9 && ratio_f32_96 > 3.91,
                   "Expected ~3.92x vs FP32, got %.4fx", ratio_f32_96);
        W15C_CHECK(std::fabs(ratio_bf16_96 - (192.0 / 98.0)) < 1e-9 && ratio_bf16_96 > 1.95,
                   "Expected ~1.96x vs BF16, got %.4fx", ratio_bf16_96);

        /* D = 192 + FP32 scale (4 B) => 196 B vs 768 B FP32 (3.9184x) */
        BeEngramFp8CacheConfig cfg192{};
        cfg192.max_bytes  = 256u * 1024u;
        cfg192.row_dim    = 192u;
        cfg192.scale_kind = BeEngramScaleKind::FP32;
        BeEngramFp8LruCache cache192;
        W15C_CHECK(cache192.init(cfg192) == 0, "cache192.init failed");
        const double ratio_f32_192 = cache192.compression_vs_f32();
        W15C_CHECK(cache192.packed_row_bytes() == 196u, "Expected 196 B packed row for D=192 FP32 scale");
        W15C_CHECK(std::fabs(ratio_f32_192 - (768.0 / 196.0)) < 1e-9 && ratio_f32_192 > 3.91,
                   "Expected ~3.92x vs FP32 for D=192, got %.4fx", ratio_f32_192);

        std::printf("  packed_compression: D=96(BF16sc)=%.4fx_vs_FP32 (%.4fx_vs_BF16, %zuB/row) | "
                    "D=192(FP32sc)=%.4fx_vs_FP32 (%zuB/row)\n",
                    ratio_f32_96, ratio_bf16_96, cache96.packed_row_bytes(),
                    ratio_f32_192, cache192.packed_row_bytes());
    }

    /* 1c. Strict byte-ceiling enforcement across multiple ceilings + advisory bypass mode */
    {
        const size_t ceilings[4] = {65536u, 100000u, 262144u, 1048576u};
        for (size_t ceiling : ceilings) {
            BeEngramFp8CacheConfig cfg{};
            cfg.max_bytes  = ceiling;
            cfg.row_dim    = BE_ENGRAM_HEAD_DIM;
            cfg.scale_kind = BeEngramScaleKind::BF16;
            BeEngramFp8LruCache c;
            W15C_CHECK(c.init(cfg) == 0, "init failed for ceiling=%zu", ceiling);
            W15C_CHECK(c.total_slab_bytes() <= ceiling,
                       "Ceiling violated: slab=%zu > max=%zu", c.total_slab_bytes(), ceiling);
            W15C_CHECK(c.capacity() > 0u, "Expected positive capacity for ceiling=%zu", ceiling);
        }

        /* Advisory bypass: tiny or zero ceiling must NEVER refuse load */
        for (size_t tiny : {static_cast<size_t>(0u), static_cast<size_t>(128u)}) {
            BeEngramFp8CacheConfig cfg{};
            cfg.max_bytes  = tiny;
            cfg.row_dim    = BE_ENGRAM_HEAD_DIM;
            cfg.scale_kind = BeEngramScaleKind::BF16;
            BeEngramFp8LruCache c;
            W15C_CHECK(c.init(cfg) == 0, "Advisory cache must not fail init for tiny ceiling=%zu", tiny);
            W15C_CHECK(c.is_bypass_mode(), "Expected bypass mode for ceiling=%zu", tiny);
            W15C_CHECK(c.total_slab_bytes() == 0u && c.total_slab_bytes() <= tiny,
                       "Bypass mode must allocate 0 bytes");
        }
    }

    /* 1d. O(1) Hash-Indexed LRU Eviction Order & 20,000-Op Churn Stress (0 slab growth) */
    {
        BeEngramFp8CacheConfig cfg{};
        cfg.max_bytes  = 32768u;
        cfg.row_dim    = BE_ENGRAM_HEAD_DIM;
        cfg.scale_kind = BeEngramScaleKind::FP32;
        BeEngramFp8LruCache cache;
        W15C_CHECK(cache.init(cfg) == 0, "LRU test cache init failed");
        const uint32_t cap = cache.capacity();
        const size_t initial_slab = cache.total_slab_bytes();
        W15C_CHECK(cap >= 16u, "Expected capacity >= 16, got %u", cap);
        W15C_CHECK(initial_slab <= cfg.max_bytes, "Slab exceeds ceiling");

        std::vector<uint8_t> row_buf(cfg.row_dim);
        std::vector<uint8_t> out_buf(cfg.row_dim);
        float out_sc = 0.0f;

        /* Fill exact capacity: keys 0..cap-1 (0 is oldest / LRU, cap-1 is MRU) */
        for (uint32_t k = 0u; k < cap; ++k) {
            for (uint32_t d = 0u; d < cfg.row_dim; ++d) {
                row_buf[d] = static_cast<uint8_t>(((k * 13u + d * 7u) & 0x7Eu));
            }
            cache.insert_packed(static_cast<uint64_t>(k), row_buf.data(), 1.25f + static_cast<float>(k));
        }
        W15C_CHECK(cache.size() == cap, "Expected full occupancy %u, got %u", cap, cache.size());
        W15C_CHECK(cache.stats().evictions == 0u, "Expected 0 evictions before overflow");

        /* Promote key 0 to MRU via lookup -> key 1 becomes true LRU tail */
        W15C_CHECK(cache.lookup(0ULL, out_buf.data(), &out_sc), "Expected hit on key 0");
        W15C_CHECK(std::fabs(out_sc - 1.25f) < 1e-6f, "Key 0 scale mismatch");

        /* Insert key = cap -> MUST evict key 1 (LRU), preserving key 0 (MRU) */
        std::fill(row_buf.begin(), row_buf.end(), static_cast<uint8_t>(0x38u));
        cache.insert_packed(static_cast<uint64_t>(cap), row_buf.data(), 42.0f);
        W15C_CHECK(cache.size() == cap, "Occupancy must stay capped at %u", cap);
        W15C_CHECK(cache.stats().evictions == 1u, "Expected exactly 1 eviction");
        W15C_CHECK(cache.contains(0ULL), "Key 0 (promoted MRU) must remain resident");
        W15C_CHECK(!cache.contains(1ULL), "Key 1 (true LRU) must be evicted");
        W15C_CHECK(cache.contains(static_cast<uint64_t>(cap)), "Newly inserted key must be resident");

        /* Verify clear() resets occupancy & membership cleanly with 0 slab reallocation */
        cache.clear();
        W15C_CHECK(cache.size() == 0u, "Expected size() == 0 after clear()");
        W15C_CHECK(!cache.contains(0ULL), "Key 0 must not exist after clear()");
        W15C_CHECK(cache.total_slab_bytes() == initial_slab, "clear() must keep fixed slab intact");

        /* 20,000-op churn stress across 4*cap keys */
        DetRng rng(0x15C00001ULL);
        const uint32_t key_space = cap * 4u;
        for (uint32_t op = 0u; op < 20000u; ++op) {
            const uint32_t k = rng.next_u32() % key_space;
            const uint8_t tag = static_cast<uint8_t>((k * 17u + 3u) & 0x7Eu);
            const float expect_sc = 0.5f + static_cast<float>(k) * 0.25f;
            if (cache.lookup(static_cast<uint64_t>(k), out_buf.data(), &out_sc)) {
                W15C_CHECK(out_buf[0] == tag && out_buf[cfg.row_dim - 1u] == tag,
                           "Corrupt payload on hit for key %u", k);
                W15C_CHECK(std::fabs(out_sc - expect_sc) < 1e-6f,
                           "Corrupt scale on hit for key %u", k);
            } else {
                std::fill(row_buf.begin(), row_buf.end(), tag);
                cache.insert_packed(static_cast<uint64_t>(k), row_buf.data(), expect_sc);
            }
        }
        const BeEngramFp8CacheStats st = cache.stats();
        W15C_CHECK(st.occupancy == cap, "Expected occupancy == cap after stress");
        W15C_CHECK(st.evictions > 1000u, "Expected heavy LRU eviction turnover, got %llu",
                   static_cast<unsigned long long>(st.evictions));
        W15C_CHECK(st.total_slab_bytes == initial_slab && st.total_slab_bytes <= cfg.max_bytes,
                   "Slab size must stay strictly constant and <= ceiling");

        std::printf("  lru_stress: ceiling=%zuB slab=%zuB cap=%u buckets=%u hits=%llu misses=%llu evictions=%llu\n",
                    cfg.max_bytes, st.total_slab_bytes, st.capacity, st.hash_buckets,
                    static_cast<unsigned long long>(st.hits),
                    static_cast<unsigned long long>(st.misses),
                    static_cast<unsigned long long>(st.evictions));
    }

    /* 1e. End-to-End Direct-IO File-Backed Miss + Hit + Advisory Bypass Read + Keepalive */
    {
        const std::string tmp_path = "/tmp/be_w15c_engram_shard_" +
                                     std::to_string(static_cast<unsigned long>(::getpid())) + ".bin";
        const uint32_t num_rows = 512u;
        const uint32_t D = BE_ENGRAM_HEAD_DIM; /* 96 -> 192 B/row -> 98,304 B exact multiple of 4096 */
        std::vector<uint16_t> shard_bf16(static_cast<size_t>(num_rows) * D);
        DetRng rng(0x15C0D100ULL);
        for (uint32_t r = 0u; r < num_rows; ++r) {
            const float row_mag = (r == 77u) ? 120000.0f : 2.5f; /* Row 77 = BOS spike > 65,504! */
            for (uint32_t d = 0u; d < D; ++d) {
                const float v = rng.normal_f32(row_mag);
                shard_bf16[static_cast<size_t>(r) * D + d] = be_f32_to_bf16_bits_rn(v);
            }
        }
        {
            FILE* f = std::fopen(tmp_path.c_str(), "wb");
            W15C_CHECK(f != nullptr, "Failed to create temp shard file %s", tmp_path.c_str());
            if (f) {
                const size_t wrote = std::fwrite(shard_bf16.data(), sizeof(uint16_t), shard_bf16.size(), f);
                std::fclose(f);
                W15C_CHECK(wrote == shard_bf16.size(), "Short write to temp shard file");
            }
        }

        uint32_t dio_align = 512u;
        bool is_dio = false;
        const int fd = be_engram_open_direct_ro(tmp_path.c_str(), &dio_align, &is_dio);
        W15C_CHECK(fd >= 0, "be_engram_open_direct_ro failed");

        if (fd >= 0) {
            BeEngramFp8CacheConfig cfg{};
            cfg.max_bytes  = 65536u;
            cfg.row_dim    = D;
            cfg.scale_kind = BeEngramScaleKind::BF16;
            cfg.dio_align  = dio_align;
            BeEngramFp8LruCache cache;
            W15C_CHECK(cache.init(cfg) == 0, "Direct-IO cache init failed");

            std::vector<uint8_t> fp8_a(D), fp8_b(D);
            float sc_a = 0.0f, sc_b = 0.0f;

            /* Load normal row 13 and BOS-spike row 77 (> 65,504) on miss, then verify 0-IO hit */
            const uint32_t test_rows[2] = {13u, 77u};
            for (uint32_t r : test_rows) {
                const uint64_t key = BeEngramFp8LruCache::make_row_key(1u, r);
                const uint64_t off = static_cast<uint64_t>(r) * D * sizeof(uint16_t);
                const uint64_t reads_before = cache.stats().dio_reads;
                W15C_CHECK(cache.get_or_load_bf16_row(key, fd, off, dio_align, is_dio, fp8_a.data(), &sc_a),
                           "Direct-IO miss load failed for row %u", r);
                W15C_CHECK(cache.stats().dio_reads == reads_before + 1u,
                           "Expected exactly 1 DIO read on cache miss");
                W15C_CHECK(std::isfinite(sc_a) && sc_a > 0.0f, "Expected finite positive scale for row %u", r);

                /* Verify second call is a 0-IO cache hit with bit-exact FP8 + scale */
                W15C_CHECK(cache.get_or_load_bf16_row(key, fd, off, dio_align, is_dio, fp8_b.data(), &sc_b),
                           "Cache hit lookup failed for row %u", r);
                W15C_CHECK(cache.stats().dio_reads == reads_before + 1u,
                           "Cache hit must issue 0 disk reads");
                W15C_CHECK(fp8_a == fp8_b && f32_bits(sc_a) == f32_bits(sc_b),
                           "Cache hit data mismatch for row %u", r);

                /* Verify dequantized accuracy against source BF16 row */
                double max_abs = 0.0, max_ref = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    const double ref = static_cast<double>(be_bf16_bits_to_f32(shard_bf16[static_cast<size_t>(r) * D + d]));
                    const double got = static_cast<double>(be_fp8_e4m3_to_f32_portable(fp8_a[d])) * static_cast<double>(sc_a);
                    W15C_CHECK(std::isfinite(got), "Non-finite dequantized value for row %u", r);
                    max_abs = std::max(max_abs, std::fabs(got - ref));
                    max_ref = std::max(max_ref, std::fabs(ref));
                }
                const double rel = (max_ref > 0.0) ? (max_abs / max_ref) : 0.0;
                W15C_CHECK(rel < 0.08, "Unexpectedly large FP8 quant error %.4f for row %u", rel, r);
            }

            /* Advisory bypass mode (0 B ceiling) must still load from fd cleanly */
            {
                BeEngramFp8CacheConfig bcfg{};
                bcfg.max_bytes = 0u;
                bcfg.row_dim   = D;
                BeEngramFp8LruCache bypass_cache;
                W15C_CHECK(bypass_cache.init(bcfg) == 0 && bypass_cache.is_bypass_mode(),
                           "Bypass cache init failed");
                const uint64_t key = BeEngramFp8LruCache::make_row_key(1u, 77u);
                const uint64_t off = 77ULL * D * sizeof(uint16_t);
                W15C_CHECK(bypass_cache.get_or_load_bf16_row(key, fd, off, dio_align, is_dio, fp8_b.data(), &sc_b),
                           "Bypass Direct-IO load failed");
                W15C_CHECK(bypass_cache.stats().bypass_loads == 1u, "Expected bypass_loads == 1");
                W15C_CHECK(fp8_a == fp8_b && f32_bits(sc_a) == f32_bits(sc_b),
                           "Bypass load must match cached row bit-for-bit");
            }
            ::close(fd);
        }

        /* 1f. BeNvmeKeepalive clean start/stop lifecycle, idle pings, activity suppression, 0 leaks */
        {
            BeNvmeKeepalive ka;
            W15C_CHECK(!ka.is_running(), "Keepalive should not be running before start");
            W15C_CHECK(ka.start_path(tmp_path.c_str(), /*interval_ms=*/15u, kDefaultKeepaliveReadBytes),
                       "BeNvmeKeepalive::start_path failed");
            W15C_CHECK(ka.is_running(), "Keepalive must report running after start");

            /* Active traffic window: calling notify_activity() every 5 ms keeps pings quiet */
            for (int i = 0; i < 6; ++i) {
                ka.notify_activity();
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            const uint64_t pings_during_active = ka.stats().pings_issued;

            /* Idle window: allow multiple 15 ms keepalive ticks to fire */
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            const BeNvmeKeepaliveStats kst = ka.stats();
            W15C_CHECK(kst.pings_issued >= pings_during_active + 2u,
                       "Expected >= 2 idle keepalive pings, got %llu (active=%llu)",
                       static_cast<unsigned long long>(kst.pings_issued),
                       static_cast<unsigned long long>(pings_during_active));
            W15C_CHECK(kst.ping_errors == 0u, "Expected 0 keepalive ping errors, got %llu",
                       static_cast<unsigned long long>(kst.ping_errors));
            W15C_CHECK(kst.bytes_read == kst.pings_issued * static_cast<uint64_t>(kst.read_bytes),
                       "Keepalive bytes_read mismatch");

            /* Verify clean, immediate stop (< 100 ms even with 250 ms default interval!) */
            ka.stop();
            W15C_CHECK(!ka.is_running(), "Keepalive must report stopped after stop()");
            /* Idempotent second stop + restart with 250 ms default interval + instant stop */
            ka.stop();
            W15C_CHECK(ka.start_path(tmp_path.c_str(), kDefaultKeepaliveIntervalMs, kDefaultKeepaliveReadBytes),
                       "Keepalive restart failed");
            const auto t0 = std::chrono::steady_clock::now();
            ka.stop();
            const double stop_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            W15C_CHECK(!ka.is_running() && stop_ms < 100.0,
                       "Expected rapid stop (< 100 ms), took %.2f ms", stop_ms);

            std::printf("  nvme_keepalive: pings=%llu bytes=%llu read_sz=%uB errors=%llu stop_ms=%.3f\n",
                        static_cast<unsigned long long>(kst.pings_issued),
                        static_cast<unsigned long long>(kst.bytes_read),
                        kst.read_bytes,
                        static_cast<unsigned long long>(kst.ping_errors),
                        stop_ms);
        }

        ::unlink(tmp_path.c_str());
    }
}

/* ============================================================================
 * Test 2: k_engram_fp8_row_rms Accuracy vs FP64 + Odd Shapes + BOS Spikes
 * ============================================================================ */

static void compute_fp8_row_rms_fp64_ref(
    const uint8_t* fp8_rows,
    const float* row_scales,
    const float* rms_weight,
    double* out_f64,
    uint32_t M,
    uint32_t D,
    double eps)
{
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t off = static_cast<size_t>(m) * D;
        const double sc  = static_cast<double>(row_scales[m]);
        double sum_u2 = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            const double u = static_cast<double>(be_fp8_e4m3_to_f32_portable(fp8_rows[off + d]));
            sum_u2 += u * u;
        }
        const double mean_u2 = sum_u2 / static_cast<double>(D);
        double sf = 0.0;
        if (sc != 0.0 && std::isfinite(sc)) {
            const double asc = std::fabs(sc);
            if (asc >= 1.0) {
                const double inv_s = 1.0 / asc;
                const double denom = mean_u2 + (eps * inv_s) * inv_s;
                sf = (denom > 0.0) ? std::copysign(1.0 / std::sqrt(denom), sc) : 0.0;
            } else {
                const double denom = mean_u2 * (asc * asc) + eps;
                sf = (denom > 0.0) ? (sc / std::sqrt(denom)) : 0.0;
            }
        }
        for (uint32_t d = 0u; d < D; ++d) {
            const double u = static_cast<double>(be_fp8_e4m3_to_f32_portable(fp8_rows[off + d]));
            const double w = rms_weight ? static_cast<double>(rms_weight[d]) : 1.0;
            out_f64[off + d] = (u * sf) * w;
        }
    }
}

static void run_fp8_row_rms_impl(
    const uint8_t* h_fp8,
    const float* h_scales,
    const float* h_weight,
    float* h_out,
    uint32_t M,
    uint32_t D,
    float eps,
    bool enable_pdl)
{
#if BE_ENGRAM_FP8_HAS_CUDA
    uint8_t* d_fp8    = nullptr;
    float*   d_scales = nullptr;
    float*   d_weight = nullptr;
    float*   d_out    = nullptr;
    const size_t n_elems = static_cast<size_t>(M) * D;
    W15C_CUDA(cudaMalloc(&d_fp8, n_elems * sizeof(uint8_t)));
    W15C_CUDA(cudaMalloc(&d_scales, M * sizeof(float)));
    W15C_CUDA(cudaMalloc(&d_weight, D * sizeof(float)));
    W15C_CUDA(cudaMalloc(&d_out, n_elems * sizeof(float)));
    W15C_CUDA(cudaMemcpy(d_fp8, h_fp8, n_elems * sizeof(uint8_t), cudaMemcpyHostToDevice));
    W15C_CUDA(cudaMemcpy(d_scales, h_scales, M * sizeof(float), cudaMemcpyHostToDevice));
    W15C_CUDA(cudaMemcpy(d_weight, h_weight, D * sizeof(float), cudaMemcpyHostToDevice));
    W15C_CUDA(launch_engram_fp8_row_rms(nullptr, d_fp8, d_scales, d_weight, d_out, M, D, eps, enable_pdl));
    W15C_CUDA(cudaDeviceSynchronize());
    W15C_CUDA(cudaMemcpy(h_out, d_out, n_elems * sizeof(float), cudaMemcpyDeviceToHost));
    W15C_CUDA(cudaFree(d_fp8));
    W15C_CUDA(cudaFree(d_scales));
    W15C_CUDA(cudaFree(d_weight));
    W15C_CUDA(cudaFree(d_out));
#else
    (void)enable_pdl;
    engram_fp8_row_rms_host(h_fp8, h_scales, h_weight, h_out, M, D, eps);
#endif
}

static void test_2_fp8_row_rms() {
    std::printf("[Test 2] k_engram_fp8_row_rms accuracy vs FP64 (odd shapes + BOS spikes > 65,504)...\n");

    const uint32_t m_list[3] = {1u, 7u, 137u};
    const uint32_t d_list[4] = {128u, 317u, 1024u, 2049u};
    const float eps = 1e-6f;

    double global_max_abs = 0.0;
    double global_max_rel = 0.0;
    uint64_t total_nonfinite = 0u;
    uint64_t total_law7_diffs = 0u;

    DetRng rng(0x15C00002ULL);

    for (uint32_t D : d_list) {
        const uint32_t max_m = 137u;
        std::vector<uint8_t> h_fp8(static_cast<size_t>(max_m) * D);
        std::vector<float>   h_scales(max_m);
        std::vector<float>   h_weight(D);

        for (uint32_t d = 0u; d < D; ++d) {
            h_weight[d] = 0.5f + rng.normal_f32(0.35f);
        }
        for (uint32_t m = 0u; m < max_m; ++m) {
            for (uint32_t d = 0u; d < D; ++d) {
                h_fp8[static_cast<size_t>(m) * D + d] = rng.next_finite_fp8();
            }
            h_scales[m] = 0.05f + std::fabs(rng.normal_f32(2.0f));
        }

        /* Inject BOS-spike scales (> 65,504 up to 1e28), negative, tiny, and exact zero scales */
        h_scales[0] = 92500.0f;    /* BOS spike > 65,504 right on row 0 (also tested for M=1!) */
        h_scales[1] = 250000.0f;   /* BOS spike > 65,504 */
        h_scales[2] = 1.0e12f;     /* Severe BOS spike */
        h_scales[3] = 1.0e28f;     /* Extreme BOS spike (x^2 would overflow FP32 without factoring!) */
        h_scales[4] = -80000.0f;   /* Negative large scale */
        h_scales[5] = 1.0e-22f;    /* Tiny near-zero scale */
        h_scales[6] = 0.0f;        /* Exact zero scale */

        std::vector<float> solo_row0(D, 0.0f);

        for (uint32_t M : m_list) {
            const size_t n = static_cast<size_t>(M) * D;
            std::vector<float>  got(n, 0.0f);
            std::vector<double> ref(n, 0.0);

            run_fp8_row_rms_impl(h_fp8.data(), h_scales.data(), h_weight.data(), got.data(), M, D, eps, true);
            compute_fp8_row_rms_fp64_ref(h_fp8.data(), h_scales.data(), h_weight.data(), ref.data(), M, D, static_cast<double>(eps));

            double max_abs = 0.0;
            double max_rel = 0.0;
            uint64_t nonfinite = 0u;
            for (size_t i = 0u; i < n; ++i) {
                if (!std::isfinite(got[i])) {
                    ++nonfinite;
                    continue;
                }
                const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
                const double rel = err / std::max(std::fabs(ref[i]), 1e-6);
                if (err > max_abs) max_abs = err;
                if (rel > max_rel) max_rel = rel;
            }
            total_nonfinite += nonfinite;
            if (max_abs > global_max_abs) global_max_abs = max_abs;
            if (max_rel > global_max_rel) global_max_rel = max_rel;

            W15C_CHECK(nonfinite == 0u, "Non-finite outputs (%llu) for M=%u D=%u",
                       static_cast<unsigned long long>(nonfinite), M, D);
            W15C_CHECK(max_rel < 1e-5, "Max rel err %.3e >= 1e-5 for M=%u D=%u", max_rel, M, D);

            if (M == 1u) {
                std::memcpy(solo_row0.data(), got.data(), D * sizeof(float));
            } else {
                const uint64_t diffs = count_bit_diffs(solo_row0.data(), got.data(), D);
                total_law7_diffs += diffs;
                W15C_CHECK(diffs == 0u, "Row-0 M=1 vs M=%u D=%u had %llu bit diffs",
                           M, D, static_cast<unsigned long long>(diffs));
            }

#if BE_ENGRAM_FP8_HAS_CUDA
            if (M == 7u) {
                std::vector<float> got_nopdl(n, 0.0f);
                run_fp8_row_rms_impl(h_fp8.data(), h_scales.data(), h_weight.data(), got_nopdl.data(), M, D, eps, false);
                const uint64_t pdl_diffs = count_bit_diffs(got.data(), got_nopdl.data(), n);
                W15C_CHECK(pdl_diffs == 0u, "PDL on vs off diffs=%llu for M=%u D=%u",
                           static_cast<unsigned long long>(pdl_diffs), M, D);

                /* Also verify compact BF16-scale overload matches FP32-scale overload on BF16 scales */
                std::vector<uint16_t> h_sc_bf16(M);
                std::vector<float>    h_sc_bf16_f32(M);
                for (uint32_t r = 0u; r < M; ++r) {
                    h_sc_bf16[r]     = be_f32_to_bf16_bits_rn(h_scales[r]);
                    h_sc_bf16_f32[r] = be_bf16_bits_to_f32(h_sc_bf16[r]);
                }
                std::vector<float> got_f32sc(n, 0.0f), got_bf16sc(n, 0.0f);
                run_fp8_row_rms_impl(h_fp8.data(), h_sc_bf16_f32.data(), h_weight.data(), got_f32sc.data(), M, D, eps, true);
                uint8_t*  d_fp8_b  = nullptr;
                uint16_t* d_sc_b   = nullptr;
                float*    d_w_b    = nullptr;
                float*    d_out_b  = nullptr;
                W15C_CUDA(cudaMalloc(&d_fp8_b, n * sizeof(uint8_t)));
                W15C_CUDA(cudaMalloc(&d_sc_b, M * sizeof(uint16_t)));
                W15C_CUDA(cudaMalloc(&d_w_b, D * sizeof(float)));
                W15C_CUDA(cudaMalloc(&d_out_b, n * sizeof(float)));
                W15C_CUDA(cudaMemcpy(d_fp8_b, h_fp8.data(), n * sizeof(uint8_t), cudaMemcpyHostToDevice));
                W15C_CUDA(cudaMemcpy(d_sc_b, h_sc_bf16.data(), M * sizeof(uint16_t), cudaMemcpyHostToDevice));
                W15C_CUDA(cudaMemcpy(d_w_b, h_weight.data(), D * sizeof(float), cudaMemcpyHostToDevice));
                W15C_CUDA(launch_engram_fp8_row_rms_bf16scale(nullptr, d_fp8_b, d_sc_b, d_w_b, d_out_b, M, D, eps, true));
                W15C_CUDA(cudaDeviceSynchronize());
                W15C_CUDA(cudaMemcpy(got_bf16sc.data(), d_out_b, n * sizeof(float), cudaMemcpyDeviceToHost));
                W15C_CUDA(cudaFree(d_fp8_b));
                W15C_CUDA(cudaFree(d_sc_b));
                W15C_CUDA(cudaFree(d_w_b));
                W15C_CUDA(cudaFree(d_out_b));
                const uint64_t bf16sc_diffs = count_bit_diffs(got_f32sc.data(), got_bf16sc.data(), n);
                W15C_CHECK(bf16sc_diffs == 0u, "BF16-scale vs FP32-scale diffs=%llu for M=%u D=%u",
                           static_cast<unsigned long long>(bf16sc_diffs), M, D);
            }
#endif
        }
    }

    std::printf("  fp8_row_rms (M={1,7,137} x D={128,317,1024,2049} + BOS<=1e28): "
                "max_abs=%.3e max_rel=%.3e nonfinite=%llu row0_law7_diffs=%llu [%s]\n",
                global_max_abs, global_max_rel,
                static_cast<unsigned long long>(total_nonfinite),
                static_cast<unsigned long long>(total_law7_diffs),
                BE_ENGRAM_FP8_HAS_CUDA ? "CUDA_GPU" : "HOST_MIRROR");
}

/* ============================================================================
 * Test 3: k_engram_merged_4stream_gate vs Unfused 4-Stage FP64 Reference +
 *         0-ULP M=1 == M=5 == M=16 Law-7 Parity
 * ============================================================================ */

static void compute_merged_4stream_unfused_fp64_ref(
    const uint8_t* fp8_table,
    const float* row_scales,
    const uint32_t* gather_idx,
    const float* rms_w,
    const float* k_proj_w,
    const float* v_proj_w,
    const float* q_rms_w,
    const float* q_in,
    const float* hidden_in,
    double* hidden_out_f64,
    uint32_t M,
    uint32_t D,
    uint32_t H,
    double eps,
    BeEngramGateAct gate_act,
    BeEngramResidualMode residual_mode)
{
    const bool sum_to_hidden = (residual_mode == BeEngramResidualMode::SUM_TO_HIDDEN);
    for (size_t i = 0u; i < static_cast<size_t>(M) * H; ++i) {
        hidden_out_f64[i] = static_cast<double>(hidden_in[i]);
    }

    /* Explicitly materialize all 4 unfused stages in FP64 */
    std::vector<double> stage1_e(static_cast<size_t>(M) * kEngramStreams * D, 0.0);
    std::vector<double> stage2_k(static_cast<size_t>(M) * kEngramStreams * D, 0.0);
    std::vector<double> stage2_v(static_cast<size_t>(M) * kEngramStreams * D, 0.0);
    std::vector<double> stage2_q(static_cast<size_t>(M) * kEngramStreams * D, 0.0);
    std::vector<double> stage3_gate(static_cast<size_t>(M) * kEngramStreams, 0.0);

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t s = 0u; s < kEngramStreams; ++s) {
            const uint32_t r = gather_idx
                                   ? gather_idx[static_cast<size_t>(m) * kEngramStreams + s]
                                   : (m * kEngramStreams + s);
            const size_t ms_off = (static_cast<size_t>(m) * kEngramStreams + s) * D;
            const size_t sw_off = static_cast<size_t>(s) * D;
            const double r_sc   = static_cast<double>(row_scales[r]);

            /* Stage 1: Conditional-memory gather & FP8 -> FP64 dequant */
            double sum_u2 = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const double u = static_cast<double>(be_fp8_e4m3_to_f32_portable(fp8_table[static_cast<size_t>(r) * D + d]));
                stage1_e[ms_off + d] = u;
                sum_u2 += u * u;
            }

            /* Stage 2: Per-stream RMSNorm + key/value projection + query RMSNorm */
            const double mean_u2 = sum_u2 / static_cast<double>(D);
            double e_sf = 0.0;
            if (r_sc != 0.0 && std::isfinite(r_sc)) {
                const double asc = std::fabs(r_sc);
                if (asc >= 1.0) {
                    const double inv_s = 1.0 / asc;
                    const double denom = mean_u2 + (eps * inv_s) * inv_s;
                    e_sf = (denom > 0.0) ? std::copysign(1.0 / std::sqrt(denom), r_sc) : 0.0;
                } else {
                    const double denom = mean_u2 * (asc * asc) + eps;
                    e_sf = (denom > 0.0) ? (r_sc / std::sqrt(denom)) : 0.0;
                }
            }

            const float* q_ptr = q_in
                                     ? (q_in + ms_off)
                                     : (sum_to_hidden
                                            ? (hidden_in + static_cast<size_t>(m) * H)
                                            : (hidden_in + static_cast<size_t>(m) * H + sw_off));
            double sum_q2 = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const double qv = static_cast<double>(q_ptr[d]);
                sum_q2 += qv * qv;
            }
            const double q_denom = sum_q2 / static_cast<double>(D) + eps;
            const double q_inv   = (q_denom > 0.0) ? (1.0 / std::sqrt(q_denom)) : 0.0;

            for (uint32_t d = 0u; d < D; ++d) {
                const double wr = rms_w    ? static_cast<double>(rms_w[sw_off + d])    : 1.0;
                const double wk = k_proj_w ? static_cast<double>(k_proj_w[sw_off + d]) : 1.0;
                const double wv = v_proj_w ? static_cast<double>(v_proj_w[sw_off + d]) : 1.0;
                const double wq = q_rms_w  ? static_cast<double>(q_rms_w[sw_off + d])  : 1.0;
                const double e_norm = stage1_e[ms_off + d] * e_sf * wr;
                stage2_k[ms_off + d] = e_norm * wk;
                stage2_v[ms_off + d] = e_norm * wv;
                stage2_q[ms_off + d] = static_cast<double>(q_ptr[d]) * q_inv * wq;
            }

            /* Stage 3: Fused dot(q_norm, k) / sqrt(D) -> gate activation */
            double dot = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                dot += stage2_q[ms_off + d] * stage2_k[ms_off + d];
            }
            const double score = dot / std::sqrt(static_cast<double>(D));
            double gate = 0.0;
            if (gate_act == BeEngramGateAct::SILU) {
                const double sig = (score >= 0.0)
                                       ? (1.0 / (1.0 + std::exp(-score)))
                                       : (std::exp(score) / (1.0 + std::exp(score)));
                gate = score * sig;
            } else if (gate_act == BeEngramGateAct::SIGNED_SQRT_SIGMOID) {
                const double sc  = (score == 0.0) ? 0.0 : score;
                const double mag = std::sqrt(std::max(std::fabs(sc), 1e-6));
                const double ss  = std::copysign(mag, sc);
                gate = (ss >= 0.0)
                           ? (1.0 / (1.0 + std::exp(-ss)))
                           : (std::exp(ss) / (1.0 + std::exp(ss)));
            } else {
                gate = (score >= 0.0)
                           ? (1.0 / (1.0 + std::exp(-score)))
                           : (std::exp(score) / (1.0 + std::exp(score)));
            }
            stage3_gate[static_cast<size_t>(m) * kEngramStreams + s] = gate;
        }

        /* Stage 4: Residual add into hidden[M, H] */
        double* dst = hidden_out_f64 + static_cast<size_t>(m) * H;
        if (!sum_to_hidden) {
            for (uint32_t s = 0u; s < kEngramStreams; ++s) {
                const double g = stage3_gate[static_cast<size_t>(m) * kEngramStreams + s];
                const size_t ms_off = (static_cast<size_t>(m) * kEngramStreams + s) * D;
                for (uint32_t d = 0u; d < D; ++d) {
                    const uint32_t h_idx = s * D + d;
                    if (h_idx < H) {
                        dst[h_idx] += g * stage2_v[ms_off + d];
                    }
                }
            }
        } else {
            const uint32_t out_d = (H < D) ? H : D;
            for (uint32_t d = 0u; d < out_d; ++d) {
                double acc = dst[d];
                for (uint32_t s = 0u; s < kEngramStreams; ++s) {
                    const double g = stage3_gate[static_cast<size_t>(m) * kEngramStreams + s];
                    const size_t ms_off = (static_cast<size_t>(m) * kEngramStreams + s) * D;
                    acc += g * stage2_v[ms_off + d];
                }
                dst[d] = acc;
            }
        }
    }
}

static void run_merged_4stream_impl(
    const uint8_t* h_fp8_table,
    uint32_t num_rows,
    const float* h_row_scales,
    const uint32_t* h_gather_idx,
    const float* h_rms_w,
    const float* h_k_proj_w,
    const float* h_v_proj_w,
    const float* h_q_rms_w,
    const float* h_q_in,
    float* h_hidden_inout,
    uint32_t M,
    uint32_t D,
    uint32_t H,
    float eps,
    BeEngramGateAct gate_act,
    BeEngramResidualMode residual_mode,
    bool enable_pdl)
{
#if BE_ENGRAM_FP8_HAS_CUDA
    uint8_t*  d_fp8   = nullptr;
    float*    d_sc    = nullptr;
    uint32_t* d_gidx  = nullptr;
    float*    d_rmsw  = nullptr;
    float*    d_kw    = nullptr;
    float*    d_vw    = nullptr;
    float*    d_qw    = nullptr;
    float*    d_qin   = nullptr;
    float*    d_hid   = nullptr;

    const size_t tbl_bytes = static_cast<size_t>(num_rows) * D * sizeof(uint8_t);
    const size_t w4_bytes  = static_cast<size_t>(kEngramStreams) * D * sizeof(float);
    const size_t hid_bytes = static_cast<size_t>(M) * H * sizeof(float);

    W15C_CUDA(cudaMalloc(&d_fp8, tbl_bytes));
    W15C_CUDA(cudaMalloc(&d_sc, num_rows * sizeof(float)));
    W15C_CUDA(cudaMalloc(&d_rmsw, w4_bytes));
    W15C_CUDA(cudaMalloc(&d_kw, w4_bytes));
    W15C_CUDA(cudaMalloc(&d_vw, w4_bytes));
    W15C_CUDA(cudaMalloc(&d_qw, w4_bytes));
    W15C_CUDA(cudaMalloc(&d_hid, hid_bytes));

    W15C_CUDA(cudaMemcpy(d_fp8, h_fp8_table, tbl_bytes, cudaMemcpyHostToDevice));
    W15C_CUDA(cudaMemcpy(d_sc, h_row_scales, num_rows * sizeof(float), cudaMemcpyHostToDevice));
    W15C_CUDA(cudaMemcpy(d_rmsw, h_rms_w, w4_bytes, cudaMemcpyHostToDevice));
    W15C_CUDA(cudaMemcpy(d_kw, h_k_proj_w, w4_bytes, cudaMemcpyHostToDevice));
    W15C_CUDA(cudaMemcpy(d_vw, h_v_proj_w, w4_bytes, cudaMemcpyHostToDevice));
    W15C_CUDA(cudaMemcpy(d_qw, h_q_rms_w, w4_bytes, cudaMemcpyHostToDevice));
    W15C_CUDA(cudaMemcpy(d_hid, h_hidden_inout, hid_bytes, cudaMemcpyHostToDevice));

    if (h_gather_idx) {
        const size_t gi_bytes = static_cast<size_t>(M) * kEngramStreams * sizeof(uint32_t);
        W15C_CUDA(cudaMalloc(&d_gidx, gi_bytes));
        W15C_CUDA(cudaMemcpy(d_gidx, h_gather_idx, gi_bytes, cudaMemcpyHostToDevice));
    }
    if (h_q_in) {
        const size_t qi_bytes = static_cast<size_t>(M) * kEngramStreams * D * sizeof(float);
        W15C_CUDA(cudaMalloc(&d_qin, qi_bytes));
        W15C_CUDA(cudaMemcpy(d_qin, h_q_in, qi_bytes, cudaMemcpyHostToDevice));
    }

    W15C_CUDA(launch_engram_merged_4stream_gate(
        nullptr, d_fp8, d_sc, d_gidx, d_rmsw, d_kw, d_vw, d_qw, d_qin, d_hid,
        M, D, H, eps, gate_act, residual_mode, enable_pdl));
    W15C_CUDA(cudaDeviceSynchronize());
    W15C_CUDA(cudaMemcpy(h_hidden_inout, d_hid, hid_bytes, cudaMemcpyDeviceToHost));

    if (d_qin)  W15C_CUDA(cudaFree(d_qin));
    if (d_gidx) W15C_CUDA(cudaFree(d_gidx));
    W15C_CUDA(cudaFree(d_hid));
    W15C_CUDA(cudaFree(d_qw));
    W15C_CUDA(cudaFree(d_vw));
    W15C_CUDA(cudaFree(d_kw));
    W15C_CUDA(cudaFree(d_rmsw));
    W15C_CUDA(cudaFree(d_sc));
    W15C_CUDA(cudaFree(d_fp8));
#else
    (void)num_rows;
    (void)enable_pdl;
    engram_merged_4stream_gate_host(
        h_fp8_table, h_row_scales, h_gather_idx, h_rms_w, h_k_proj_w, h_v_proj_w, h_q_rms_w, h_q_in,
        h_hidden_inout, M, D, H, eps, gate_act, residual_mode);
#endif
}

struct MergedCase {
    uint32_t             D;
    BeEngramResidualMode mode;
    BeEngramGateAct      act;
    bool                 use_indirect_gather;
    bool                 use_explicit_q;
};

static void test_3_merged_4stream_gate() {
    std::printf("[Test 3] k_engram_merged_4stream_gate vs unfused 4-stage FP64 + Law-7 M=1==M=5==M=16...\n");

    const MergedCase cases[] = {
        {  96u, BeEngramResidualMode::SPLIT_4STREAM, BeEngramGateAct::SIGMOID,             true,  false},
        { 128u, BeEngramResidualMode::SPLIT_4STREAM, BeEngramGateAct::SILU,                true,  true },
        { 317u, BeEngramResidualMode::SPLIT_4STREAM, BeEngramGateAct::SIGMOID,             true,  false},
        { 317u, BeEngramResidualMode::SUM_TO_HIDDEN, BeEngramGateAct::SILU,                true,  false},
        {1024u, BeEngramResidualMode::SPLIT_4STREAM, BeEngramGateAct::SIGNED_SQRT_SIGMOID, true,  false},
        {1024u, BeEngramResidualMode::SUM_TO_HIDDEN, BeEngramGateAct::SIGMOID,             false, true },
        {1536u, BeEngramResidualMode::SPLIT_4STREAM, BeEngramGateAct::SIGMOID,             true,  false},
    };

    const uint32_t max_m = 16u;
    const uint32_t m_parity[3] = {1u, 5u, 16u};
    const float eps = 1e-6f;

    double global_max_abs = 0.0;
    double global_max_rel = 0.0;
    uint64_t total_nonfinite = 0u;
    uint64_t total_law7_diffs = 0u;

    DetRng rng(0x15C00003ULL);

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const MergedCase& tc = cases[ci];
        const uint32_t D = tc.D;
        const uint32_t H = (tc.mode == BeEngramResidualMode::SPLIT_4STREAM) ? (kEngramStreams * D) : D;
        const uint32_t num_rows = 128u;

        std::vector<uint8_t>  fp8_table(static_cast<size_t>(num_rows) * D);
        std::vector<float>    row_scales(num_rows);
        std::vector<uint32_t> gather_idx(static_cast<size_t>(max_m) * kEngramStreams);
        std::vector<float>    rms_w(static_cast<size_t>(kEngramStreams) * D);
        std::vector<float>    k_proj_w(static_cast<size_t>(kEngramStreams) * D);
        std::vector<float>    v_proj_w(static_cast<size_t>(kEngramStreams) * D);
        std::vector<float>    q_rms_w(static_cast<size_t>(kEngramStreams) * D);
        std::vector<float>    q_in(static_cast<size_t>(max_m) * kEngramStreams * D);
        std::vector<float>    hidden_init(static_cast<size_t>(max_m) * H);

        for (size_t i = 0u; i < fp8_table.size(); ++i) fp8_table[i] = rng.next_finite_fp8();
        for (uint32_t r = 0u; r < num_rows; ++r) {
            row_scales[r] = 0.1f + std::fabs(rng.normal_f32(1.5f));
        }
        /* Inject BOS-spike scales (> 65,504 up to 1e18) into gathered rows! */
        row_scales[0]  = 95000.0f;
        row_scales[1]  = 1.0e18f;
        row_scales[17] = 180000.0f;
        row_scales[33] = 0.0f;

        for (uint32_t m = 0u; m < max_m; ++m) {
            for (uint32_t s = 0u; s < kEngramStreams; ++s) {
                if (m == 0u && s == 0u) {
                    gather_idx[m * kEngramStreams + s] = 17u; /* BOS-spike row on token 0! */
                } else if (m == 0u && s == 1u) {
                    gather_idx[m * kEngramStreams + s] = 1u;  /* Extreme 1e18 scale on token 0! */
                } else if (m == 2u && s == 3u) {
                    gather_idx[m * kEngramStreams + s] = 33u; /* Exact zero-scale row */
                } else {
                    gather_idx[m * kEngramStreams + s] = rng.next_u32() % num_rows;
                }
            }
        }
        for (size_t i = 0u; i < rms_w.size(); ++i) {
            rms_w[i]    = 0.8f + rng.normal_f32(0.25f);
            k_proj_w[i] = rng.normal_f32(0.75f);
            v_proj_w[i] = rng.normal_f32(0.65f);
            q_rms_w[i]  = 0.8f + rng.normal_f32(0.25f);
        }
        for (size_t i = 0u; i < q_in.size(); ++i)        q_in[i] = rng.normal_f32(1.2f);
        for (size_t i = 0u; i < hidden_init.size(); ++i) hidden_init[i] = rng.normal_f32(1.5f);

        const uint32_t* gidx_ptr = tc.use_indirect_gather ? gather_idx.data() : nullptr;
        const float*    qin_ptr  = tc.use_explicit_q ? q_in.data() : nullptr;

        std::vector<float> out_m1;
        std::vector<float> out_m5;
        std::vector<float> out_m16;

        for (uint32_t M : m_parity) {
            const size_t n = static_cast<size_t>(M) * H;
            std::vector<float>  got(hidden_init.begin(), hidden_init.begin() + static_cast<ptrdiff_t>(n));
            std::vector<double> ref(n, 0.0);

            run_merged_4stream_impl(
                fp8_table.data(), num_rows, row_scales.data(), gidx_ptr,
                rms_w.data(), k_proj_w.data(), v_proj_w.data(), q_rms_w.data(), qin_ptr,
                got.data(), M, D, H, eps, tc.act, tc.mode, true);

            compute_merged_4stream_unfused_fp64_ref(
                fp8_table.data(), row_scales.data(), gidx_ptr,
                rms_w.data(), k_proj_w.data(), v_proj_w.data(), q_rms_w.data(), qin_ptr,
                hidden_init.data(), ref.data(), M, D, H, static_cast<double>(eps), tc.act, tc.mode);

            double max_abs = 0.0;
            double max_rel = 0.0;
            double sum_sq_err = 0.0;
            double sum_sq_ref = 0.0;
            uint64_t nonfinite = 0u;
            for (size_t i = 0u; i < n; ++i) {
                if (!std::isfinite(got[i])) {
                    ++nonfinite;
                    continue;
                }
                const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
                /* Normalize relative error against max(|ref|, |hidden_in|, 1.0) to avoid
                 * artificial blow-up on exact residual cancellation (hidden_in + gate*v ~ 0). */
                const double denom = std::max(
                    std::max(std::fabs(ref[i]), std::fabs(static_cast<double>(hidden_init[i]))),
                    1.0);
                const double rel = err / denom;
                if (err > max_abs) max_abs = err;
                if (rel > max_rel) max_rel = rel;
                sum_sq_err += err * err;
                sum_sq_ref += ref[i] * ref[i];
            }
            const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
            total_nonfinite += nonfinite;
            if (max_abs > global_max_abs) global_max_abs = max_abs;
            if (max_rel > global_max_rel) global_max_rel = max_rel;

            W15C_CHECK(nonfinite == 0u, "Case %zu (D=%u, M=%u) nonfinite=%llu",
                       ci, D, M, static_cast<unsigned long long>(nonfinite));
            W15C_CHECK(max_abs < 2e-5 && max_rel < 1e-5 && rel_l2 < 1e-6,
                       "Case %zu (D=%u, H=%u, M=%u) FP64 parity exceeded: max_abs=%.3e max_rel=%.3e rel_l2=%.3e",
                       ci, D, H, M, max_abs, max_rel, rel_l2);

            if (M == 1u)       out_m1  = got;
            else if (M == 5u)  out_m5  = got;
            else if (M == 16u) out_m16 = got;

#if BE_ENGRAM_FP8_HAS_CUDA
            if (M == 5u) {
                std::vector<float> got_nopdl(hidden_init.begin(), hidden_init.begin() + static_cast<ptrdiff_t>(n));
                run_merged_4stream_impl(
                    fp8_table.data(), num_rows, row_scales.data(), gidx_ptr,
                    rms_w.data(), k_proj_w.data(), v_proj_w.data(), q_rms_w.data(), qin_ptr,
                    got_nopdl.data(), M, D, H, eps, tc.act, tc.mode, false);
                const uint64_t pdl_diffs = count_bit_diffs(got.data(), got_nopdl.data(), n);
                W15C_CHECK(pdl_diffs == 0u, "Case %zu PDL on vs off diffs=%llu",
                           ci, static_cast<unsigned long long>(pdl_diffs));
            }
#endif
        }

        /* Law-7 exact 0-ULP parity: M=1 == M=5 == M=16 */
        const uint64_t diff_1_5  = count_bit_diffs(out_m1.data(), out_m5.data(), H);
        const uint64_t diff_1_16 = count_bit_diffs(out_m1.data(), out_m16.data(), H);
        const uint64_t diff_5_16 = count_bit_diffs(out_m5.data(), out_m16.data(), static_cast<size_t>(5u) * H);
        total_law7_diffs += diff_1_5 + diff_1_16 + diff_5_16;

        W15C_CHECK(diff_1_5 == 0u && diff_1_16 == 0u && diff_5_16 == 0u,
                   "Case %zu (D=%u, H=%u) Law-7 0-ULP parity violated: d(1,5)=%llu d(1,16)=%llu d(5,16)=%llu",
                   ci, D, H,
                   static_cast<unsigned long long>(diff_1_5),
                   static_cast<unsigned long long>(diff_1_16),
                   static_cast<unsigned long long>(diff_5_16));
    }

    std::printf("  merged_4stream_gate (7 configs, D={96,128,317,1024,1536}, SPLIT+SUM, SIGMOID+SILU+SSIG): "
                "max_abs=%.3e max_rel=%.3e nonfinite=%llu law7_M1_M5_M16_diffs=%llu [%s]\n",
                global_max_abs, global_max_rel,
                static_cast<unsigned long long>(total_nonfinite),
                static_cast<unsigned long long>(total_law7_diffs),
                BE_ENGRAM_FP8_HAS_CUDA ? "CUDA_GPU" : "HOST_MIRROR");
}

} /* namespace */

int main() {
    std::printf("=== BloodEngine Wave 15C Engram FP8 Fused Verification Suite (%s) ===\n",
                BE_ENGRAM_FP8_HAS_CUDA ? "CUDA sm_121a" : "Host C++17");
    test_1_fp8_lru_cache_and_keepalive();
    test_2_fp8_row_rms();
    test_3_merged_4stream_gate();

    if (g_failures == 0) {
        std::printf("=== ALL WAVE 15C TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== WAVE 15C FAILED (%d failures) ===\n", g_failures);
    return 1;
}
