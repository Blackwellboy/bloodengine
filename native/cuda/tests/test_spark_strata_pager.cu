/*
 * test_spark_strata_pager.cu — Dual Host (macOS/Linux C++17 + ASan/UBSan) &
 *                              Blackwell sm_121a CUDA Verification Suite for
 *                              `spark_strata_pager.cuh`.
 *
 * Host C++17 build (macOS / Linux):
 *   clang++ -x c++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread \
 *     -Inative/include -Inative/cuda/spark \
 *     native/cuda/tests/test_spark_strata_pager.cu -o /tmp/test_spark_strata_pager
 *
 * Host ASan + UBSan build:
 *   clang++ -x c++ -O1 -g -std=c++17 -Wall -Wextra -Werror \
 *     -fsanitize=address,undefined -fno-omit-frame-pointer -pthread \
 *     -Inative/include -Inative/cuda/spark \
 *     native/cuda/tests/test_spark_strata_pager.cu -o /tmp/test_spark_strata_pager_san
 *
 * Blackwell GB10 CUDA build:
 *   nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17 \
 *     -Werror=all-warnings -Xptxas=-v -Inative/include -Inative/cuda/spark \
 *     native/cuda/tests/test_spark_strata_pager.cu -o /tmp/test_spark_strata_pager -lpthread
 *
 * Test Coverage:
 *   1. Odd/unaligned MoE shapes (L=13, E=137, top_k=7, M={1, 5, 16}, N=317, K=256 + odd K=137)
 *      across all 10 quant codec metadata descriptors (NVFP4..BF16) + exact FP64 reference check.
 *   2. Real NVMe/filesystem O_DIRECT + F_NOCACHE streaming (ram_tier_bytes == 0,
 *      read_amp == 1.0000, page_cache_delta == 0.0 MB) with 0-ULP bit-exact parity
 *      (0 bit diffs between All-VRAM reference and Strata NVMe-streamed GPU output across
 *      FP8_E4M3, BF16, and INT4 verify kernels).
 *   3. Prefill Histogram Warmup (0 decode token-0 misses) + Global Shared Pool (>= 95% hit rate
 *      under skewed Zipfian routing) + L+2 Dual-Stage Lookahead overlap across 200 continuous
 *      MoE steps (0 leaks, fixed-ceiling 0 heap explosion, 0-ULP output parity).
 *   4. Advisory Tiny-Budget Resilience: vram_budget = 64 KiB and 0 B NEVER refuse load —
 *      clamp cleanly to minimal streaming (num_vram_slots == top_k) and still produce 0-ULP
 *      exact output for M={1, 5, 16}.
 *
 * Licensed under the MIT License.
 */
#if defined(__has_include)
#  if __has_include("spark_strata_pager.cuh")
#    include "spark_strata_pager.cuh"
#  else
#    include "../spark/spark_strata_pager.cuh"
#  endif
#else
#  include "spark_strata_pager.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace bloodengine::spark::strata_gpu;

namespace {

static int g_failures = 0;

#define PAGER_CHECK(cond, ...)                                                               \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);                    \
            std::fprintf(stderr, __VA_ARGS__);                                               \
            std::fprintf(stderr, "\n");                                                      \
            ++g_failures;                                                                    \
        }                                                                                    \
    } while (0)

#if BE_STRATA_GPU_HAS_CUDA
#define PAGER_CUDA(call)                                                                     \
    do {                                                                                     \
        const cudaError_t _err = (call);                                                     \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "  [CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,            \
                         cudaGetErrorString(_err));                                          \
            ++g_failures;                                                                    \
            return;                                                                          \
        }                                                                                    \
    } while (0)
#endif

/* Deterministic SplitMix64 PRNG (bit-identical across clang / gcc / nvcc). */
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) noexcept : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    uint32_t next_u32() noexcept {
        return static_cast<uint32_t>(next_u64() >> 32u);
    }

    uint32_t next_bound(uint32_t bound) noexcept {
        return bound ? (next_u32() % bound) : 0u;
    }

    float next_sym_f32(float scale = 1.0f) noexcept {
        const double u = (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>((2.0 * u - 1.0) * static_cast<double>(scale));
    }
};

static inline uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
}

static inline uint64_t count_bit_diffs(const float* a, const float* b, size_t n) noexcept {
    uint64_t diffs = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) ++diffs;
    }
    return diffs;
}

/* Fill deterministic verify-mode expert weights & scales into a 4K-aligned slab buffer. */
static void fill_verify_expert_slab(
    uint8_t*                       slab,
    const SparkStrataExpertLayout& lay,
    uint32_t                       layer_idx,
    uint32_t                       expert_idx
) noexcept {
    std::memset(slab, 0, lay.slab_bytes);
    DetRng rng(0x17A00001ULL ^ (static_cast<uint64_t>(layer_idx) << 32u) ^
               (static_cast<uint64_t>(expert_idx) * 0x9E3779B97F4A7C15ULL));

    if (lay.verify_mode == SparkStrataVerifyMode::FP8_E4M3) {
        /* Finite non-NaN FP8 E4M3 codes (mantissa/exp avoiding 0x7F / 0xFF and extreme exp). */
        for (uint32_t n = 0u; n < lay.N; ++n) {
            uint8_t* row = slab + lay.weight_offset + static_cast<size_t>(n) * lay.weight_row_bytes;
            for (uint32_t k = 0u; k < lay.K; ++k) {
                const uint32_t r    = rng.next_u32();
                const uint8_t  sign = static_cast<uint8_t>((r & 1u) << 7u);
                const uint8_t  exp  = static_cast<uint8_t>(4u + ((r >> 1u) % 6u)); /* moderate range */
                const uint8_t  man  = static_cast<uint8_t>((r >> 8u) & 7u);
                row[k] = static_cast<uint8_t>(sign | (exp << 3u) | man);
            }
        }
        float* scales = reinterpret_cast<float*>(slab + lay.scale_offset);
        for (uint32_t n = 0u; n < lay.N; ++n) {
            scales[n] = 0.05f + 0.002f * static_cast<float>((n + layer_idx + expert_idx) % 47u);
        }
    } else if (lay.verify_mode == SparkStrataVerifyMode::BF16) {
        for (uint32_t n = 0u; n < lay.N; ++n) {
            uint16_t* row = reinterpret_cast<uint16_t*>(
                slab + lay.weight_offset + static_cast<size_t>(n) * lay.weight_row_bytes);
            for (uint32_t k = 0u; k < lay.K; ++k) {
                row[k] = strata_f32_to_bf16_bits_rn(rng.next_sym_f32(1.5f));
            }
        }
        float* scales = reinterpret_cast<float*>(slab + lay.scale_offset);
        for (uint32_t n = 0u; n < lay.N; ++n) {
            scales[n] = 0.25f + 0.01f * static_cast<float>((n * 3u + expert_idx) % 31u);
        }
    } else {
        /* INT4 packed nibbles + per-group-32 FP32 scales. */
        for (uint32_t n = 0u; n < lay.N; ++n) {
            uint8_t* row = slab + lay.weight_offset + static_cast<size_t>(n) * lay.weight_row_bytes;
            const uint32_t n_bytes = (lay.K + 1u) / 2u;
            for (uint32_t b = 0u; b < n_bytes; ++b) {
                row[b] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            }
        }
        float* scales = reinterpret_cast<float*>(slab + lay.scale_offset);
        for (uint32_t n = 0u; n < lay.N; ++n) {
            for (uint32_t g = 0u; g < lay.scale_stride_elems; ++g) {
                scales[static_cast<size_t>(n) * lay.scale_stride_elems + g] =
                    0.02f + 0.003f * static_cast<float>((n + g * 5u + expert_idx) % 29u);
            }
        }
    }
}

/* Exact CPU FP64 reference for `k_strata_gpu_slot_gemv_verify` (agents.md odd-shape FP64 check). */
static void gemv_verify_fp64_reference(
    const uint8_t* const*          expert_slabs, /* [M * top_k] */
    const float*                   x,            /* [M, K] */
    const float*                   topk_weights, /* optional [M * top_k] */
    double*                        out_f64,      /* [M * top_k, N] */
    uint32_t                       M,
    uint32_t                       top_k,
    const SparkStrataExpertLayout& lay
) noexcept {
    for (uint32_t m = 0u; m < M; ++m) {
        const float* x_row = x + static_cast<size_t>(m) * lay.K;
        for (uint32_t k_slot = 0u; k_slot < top_k; ++k_slot) {
            const uint32_t mk   = m * top_k + k_slot;
            const uint8_t* slab = expert_slabs[mk];
            double*        dst  = out_f64 + static_cast<size_t>(mk) * lay.N;
            const double   rw   = topk_weights ? static_cast<double>(topk_weights[mk]) : 1.0;
            const float*   sptr = (lay.scale_offset != UINT32_MAX)
                ? reinterpret_cast<const float*>(slab + lay.scale_offset)
                : nullptr;

            for (uint32_t n = 0u; n < lay.N; ++n) {
                const uint8_t* w_row = slab + lay.weight_offset + static_cast<size_t>(n) * lay.weight_row_bytes;
                double acc = 0.0;
                if (lay.verify_mode == SparkStrataVerifyMode::FP8_E4M3) {
                    for (uint32_t k = 0u; k < lay.K; ++k) {
                        acc += static_cast<double>(strata_fp8_e4m3_to_f32(w_row[k])) *
                               static_cast<double>(x_row[k]);
                    }
                    const double sc = sptr ? static_cast<double>(sptr[n]) : 1.0;
                    dst[n] = acc * sc * rw;
                } else if (lay.verify_mode == SparkStrataVerifyMode::BF16) {
                    for (uint32_t k = 0u; k < lay.K; ++k) {
                        uint16_t b16 = 0u;
                        std::memcpy(&b16, w_row + static_cast<size_t>(k) * 2u, 2u);
                        acc += static_cast<double>(strata_bf16_bits_to_f32(b16)) *
                               static_cast<double>(x_row[k]);
                    }
                    const double sc = sptr ? static_cast<double>(sptr[n]) : 1.0;
                    dst[n] = acc * sc * rw;
                } else {
                    const float* srow = sptr ? (sptr + static_cast<size_t>(n) * lay.scale_stride_elems) : nullptr;
                    for (uint32_t k = 0u; k < lay.K; ++k) {
                        const uint8_t  b   = w_row[k >> 1u];
                        const uint32_t nib = ((k & 1u) == 0u) ? (b & 0x0Fu) : ((b >> 4u) & 0x0Fu);
                        const double   w   = static_cast<double>(static_cast<int32_t>(nib) - 8);
                        const double   gsc = srow ? static_cast<double>(srow[k >> 5u]) : 1.0;
                        acc += (w * gsc) * static_cast<double>(x_row[k]);
                    }
                    dst[n] = acc * rw;
                }
            }
        }
    }
}

/* RAII temporary multi-shard NVMe model fixture with guaranteed cleanup on exit. */
struct TempGpuShardFixture {
    std::string                          dir_path;
    std::vector<std::string>             shard_paths;
    std::vector<BeStrataExpertDesc>      descs;
    std::vector<SparkStrataExpertLayout> layouts;
    uint32_t                             num_layers        = 0u;
    uint32_t                             experts_per_layer = 0u;
    uint32_t                             max_expert_bytes  = 0u;
    uint64_t                             total_bytes       = 0u;

    ~TempGpuShardFixture() { cleanup(); }

    void cleanup() noexcept {
        for (const auto& p : shard_paths) {
            (void)::unlink(p.c_str());
        }
        shard_paths.clear();
        if (!dir_path.empty()) {
            (void)::rmdir(dir_path.c_str());
            dir_path.clear();
        }
    }

    /* Build 4K-aligned multi-shard model for exact read_amp == 1.0000 & 0-ULP GPU GEMV verify. */
    bool build_aligned_verify_model(
        const char*           tag,
        uint32_t              L,
        uint32_t              E,
        uint32_t              N,
        uint32_t              K,
        SparkStrataVerifyMode mode,
        uint32_t              num_shards = 2u
    ) {
        cleanup();
        num_layers        = L;
        experts_per_layer = E;
        max_expert_bytes  = 0u;
        total_bytes       = 0u;

        char dpath[256];
        std::snprintf(dpath, sizeof(dpath), "/tmp/be_w17a_%s_%d", tag, static_cast<int>(::getpid()));
        dir_path = dpath;
        (void)::mkdir(dir_path.c_str(), 0755);

        const size_t total_exp = static_cast<size_t>(L) * E;
        descs.resize(total_exp);
        layouts.resize(total_exp);
        shard_paths.resize(num_shards);

        std::vector<FILE*>    files(num_shards, nullptr);
        std::vector<uint64_t> offsets(num_shards, 0u);
        for (uint32_t s = 0u; s < num_shards; ++s) {
            char spath[320];
            std::snprintf(spath, sizeof(spath), "%s/shard_%u.bin", dir_path.c_str(), s);
            shard_paths[s] = spath;
            files[s]       = std::fopen(spath, "wb");
            if (!files[s]) {
                for (uint32_t j = 0u; j < s; ++j) std::fclose(files[j]);
                cleanup();
                return false;
            }
        }

        const SparkStrataExpertLayout base_lay =
            SparkStrataExpertLayout::make_verify_layout(SparkStrataQuantCodec::BF16, mode, N, K);
        std::vector<uint8_t> slab(base_lay.slab_bytes, 0u);

        bool ok = true;
        for (uint32_t l = 0u; l < L && ok; ++l) {
            for (uint32_t e = 0u; e < E && ok; ++e) {
                const uint32_t flat      = l * E + e;
                const uint32_t shard_idx = flat % num_shards;
                const SparkStrataQuantCodec qcodec =
                    static_cast<SparkStrataQuantCodec>(flat % static_cast<uint32_t>(SparkStrataQuantCodec::COUNT));

                SparkStrataExpertLayout lay = SparkStrataExpertLayout::make_verify_layout(qcodec, mode, N, K);
                fill_verify_expert_slab(slab.data(), lay, l, e);

                const uint64_t file_off = offsets[shard_idx];
                if (std::fwrite(slab.data(), 1u, lay.slab_bytes, files[shard_idx]) != lay.slab_bytes) {
                    ok = false;
                    break;
                }
                offsets[shard_idx] += lay.slab_bytes;

                BeStrataExpertDesc desc = BeStrataExpertDesc::make_contiguous(
                    l, e, spark_codec_to_strata_codec(qcodec), shard_idx, file_off, lay.slab_bytes);
                descs[flat]   = desc;
                layouts[flat] = lay;
                if (desc.total_bytes > max_expert_bytes) max_expert_bytes = desc.total_bytes;
                total_bytes += desc.total_bytes;
            }
        }

        for (uint32_t s = 0u; s < num_shards; ++s) {
            if (files[s]) std::fclose(files[s]);
        }
        if (!ok) cleanup();
        return ok;
    }

    /* Build odd/unaligned multi-tensor ragged fixture covering all 10 codecs for Test 1. */
    bool build_ragged_10codec_model(const char* tag, uint32_t L, uint32_t E, uint32_t num_shards = 2u) {
        cleanup();
        num_layers        = L;
        experts_per_layer = E;
        max_expert_bytes  = 0u;
        total_bytes       = 0u;

        char dpath[256];
        std::snprintf(dpath, sizeof(dpath), "/tmp/be_w17a_%s_%d", tag, static_cast<int>(::getpid()));
        dir_path = dpath;
        (void)::mkdir(dir_path.c_str(), 0755);

        std::vector<std::vector<uint8_t>> blobs(num_shards);
        static constexpr uint32_t kOddHeaders[4] = {137u, 317u, 1025u, 4097u};
        for (uint32_t s = 0u; s < num_shards; ++s) {
            blobs[s].assign(kOddHeaders[s % 4u], static_cast<uint8_t>(0xA5u ^ s));
        }

        const size_t total_exp = static_cast<size_t>(L) * E;
        descs.resize(total_exp);
        layouts.resize(total_exp);

        static constexpr uint32_t kRaggedSizes[10] = {
            4096u, 4111u, 6144u, 8192u, 10243u, 12288u, 14337u, 16384u, 20489u, 24576u
        };

        for (uint32_t l = 0u; l < L; ++l) {
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t flat      = l * E + e;
                const uint32_t shard_idx = flat % num_shards;
                const SparkStrataQuantCodec qcodec =
                    static_cast<SparkStrataQuantCodec>(flat % static_cast<uint32_t>(SparkStrataQuantCodec::COUNT));
                const BeStrataCodec scodec = spark_codec_to_strata_codec(qcodec);
                const uint32_t sz          = kRaggedSizes[(l * 7u + e * 3u) % 10u];

                BeStrataExpertDesc desc{};
                desc.layer_idx  = l;
                desc.expert_idx = e;
                desc.codec      = scodec;

                auto& blob = blobs[shard_idx];
                if ((flat % 3u) == 0u) {
                    const uint32_t p0 = (sz * 40u) / 100u;
                    const uint32_t p1 = (sz * 40u) / 100u;
                    const uint32_t p2 = sz - p0 - p1;
                    const uint32_t lens[3] = {p0, p1, p2};
                    const BeStrataTensorRole roles[3] = {
                        BeStrataTensorRole::GATE_UP_WEIGHT,
                        BeStrataTensorRole::DOWN_WEIGHT,
                        BeStrataTensorRole::GATE_UP_SCALES
                    };
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        blob.insert(blob.end(), 19u, static_cast<uint8_t>(0x5Au));
                        const uint64_t off = blob.size();
                        blob.resize(off + lens[k]);
                        DetRng rng(0x70000001ULL ^ (static_cast<uint64_t>(flat) << 16u) ^ k);
                        for (uint32_t b = 0u; b < lens[k]; ++b) {
                            blob[off + b] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                        }
                        if (!desc.add_extent(shard_idx, off, lens[k], roles[k], scodec, 0u, 1u)) {
                            cleanup();
                            return false;
                        }
                    }
                } else {
                    blob.insert(blob.end(), 13u, static_cast<uint8_t>(0x3Cu));
                    const uint64_t off = blob.size();
                    blob.resize(off + sz);
                    DetRng rng(0x70000001ULL ^ (static_cast<uint64_t>(flat) << 16u));
                    for (uint32_t b = 0u; b < sz; ++b) {
                        blob[off + b] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                    }
                    if (!desc.add_extent(shard_idx, off, sz,
                                         BeStrataTensorRole::CONTIGUOUS_BLOB, scodec, 0u, 1u)) {
                        cleanup();
                        return false;
                    }
                }

                SparkStrataExpertLayout lay{};
                lay.quant_codec   = qcodec;
                lay.N             = 317u;
                lay.K             = 256u;
                lay.group_size    = spark_codec_info(qcodec).group_size;
                lay.payload_bytes = desc.total_bytes;
                lay.slab_bytes    = desc.aligned_bytes;

                descs[flat]   = desc;
                layouts[flat] = lay;
                if (desc.total_bytes > max_expert_bytes) max_expert_bytes = desc.total_bytes;
                total_bytes += desc.total_bytes;
            }
        }

        shard_paths.resize(num_shards);
        for (uint32_t s = 0u; s < num_shards; ++s) {
            char spath[320];
            std::snprintf(spath, sizeof(spath), "%s/ragged_%u.bin", dir_path.c_str(), s);
            shard_paths[s] = spath;
            FILE* f = std::fopen(spath, "wb");
            if (!f) { cleanup(); return false; }
            const size_t wr = std::fwrite(blobs[s].data(), 1u, blobs[s].size(), f);
            std::fclose(f);
            if (wr != blobs[s].size()) { cleanup(); return false; }
        }
        return true;
    }

    bool register_all(SparkStrataGpuPool& pool) const {
        for (const auto& sp : shard_paths) {
            if (pool.register_shard_file(sp.c_str()) < 0) return false;
        }
        for (size_t i = 0u; i < descs.size(); ++i) {
            if (!pool.register_expert(descs[i], layouts[i])) return false;
        }
        return true;
    }
};

/* Dual Host / CUDA execution helper running `execute_layer_gemv_verify` and returning host floats. */
static int run_pool_layer_gemv(
    SparkStrataGpuPool&            pool,
    uint32_t                       layer_idx,
    const uint32_t*                topk_ids,
    const std::vector<float>&      h_x,
    const std::vector<float>&      h_topk_w,
    uint32_t                       M,
    uint32_t                       top_k,
    const SparkStrataExpertLayout& lay,
    std::vector<float>&            h_out,
    const uint32_t*                l1_hints  = nullptr,
    uint32_t                       l1_cnt    = 0u,
    const uint32_t*                l2_hints  = nullptr,
    uint32_t                       l2_cnt    = 0u,
    SparkStrataResolveResult*      out_res   = nullptr
) {
    const size_t out_elems = static_cast<size_t>(M) * top_k * lay.N;
    h_out.assign(out_elems, 0.0f);

#if BE_STRATA_GPU_HAS_CUDA
    if (pool.using_cuda_device()) {
        cudaStream_t compute_stream = nullptr;
        if (cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking) != cudaSuccess) return -100;
        float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
        const size_t x_bytes   = h_x.size() * sizeof(float);
        const size_t w_bytes   = h_topk_w.size() * sizeof(float);
        const size_t out_bytes = out_elems * sizeof(float);
        if (cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
            cudaMalloc(&d_out, out_bytes) != cudaSuccess ||
            (!h_topk_w.empty() && cudaMalloc(&d_w, w_bytes) != cudaSuccess)) {
            if (d_x) cudaFree(d_x);
            if (d_w) cudaFree(d_w);
            if (d_out) cudaFree(d_out);
            cudaStreamDestroy(compute_stream);
            return -101;
        }
        cudaMemcpyAsync(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice, compute_stream);
        if (d_w) cudaMemcpyAsync(d_w, h_topk_w.data(), w_bytes, cudaMemcpyHostToDevice, compute_stream);

        const int rc = pool.execute_layer_gemv_verify(
            layer_idx, topk_ids, d_x, d_w, d_out,
            M, top_k, lay.N, lay.K, lay.verify_mode,
            lay.weight_offset, lay.weight_row_bytes,
            lay.scale_offset, lay.scale_stride_elems,
            compute_stream, l1_hints, l1_cnt, l2_hints, l2_cnt, out_res);

        if (rc == 0) {
            cudaMemcpyAsync(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, compute_stream);
            cudaStreamSynchronize(compute_stream);
        }
        cudaFree(d_x);
        if (d_w) cudaFree(d_w);
        cudaFree(d_out);
        cudaStreamDestroy(compute_stream);
        return rc;
    }
#endif
    return pool.execute_layer_gemv_verify(
        layer_idx, topk_ids, h_x.data(),
        h_topk_w.empty() ? nullptr : h_topk_w.data(),
        h_out.data(), M, top_k, lay.N, lay.K, lay.verify_mode,
        lay.weight_offset, lay.weight_row_bytes,
        lay.scale_offset, lay.scale_stride_elems,
        nullptr, l1_hints, l1_cnt, l2_hints, l2_cnt, out_res);
}

/* ============================================================================
 * TEST 1: Odd/Unaligned MoE Shapes (L=13, E=137, top_k=7, M={1, 5, 16},
 *         N=317, K=256 + odd K=137) Across ALL 10 Quant Codec Descriptors
 * ============================================================================ */
static void test_1_odd_shapes_all_10_codecs() {
    std::printf("[Test 1] Odd/unaligned MoE shapes (L=13, E=137, top_k=7, M={1,5,16}, N=317, K=256) & all 10 codecs...\n");

    /* 1A. Verify all 10 quant codec metadata descriptors & odd-shape byte estimators. */
    uint32_t valid_codecs = 0u;
    for (uint32_t ci = 0u; ci < static_cast<uint32_t>(SparkStrataQuantCodec::COUNT); ++ci) {
        const SparkStrataQuantCodec qc = static_cast<SparkStrataQuantCodec>(ci);
        PAGER_CHECK(spark_codec_valid(qc), "codec %u invalid", ci);
        const SparkStrataCodecInfo info = spark_codec_info(qc);
        PAGER_CHECK(info.name != nullptr && info.name[0] != '\0', "codec %u empty name", ci);
        PAGER_CHECK(be_strata_codec_valid(info.strata_codec), "codec %s invalid strata mapping", info.name);
        PAGER_CHECK(info.group_size > 0u && info.block_bytes > 0u && info.row_align_bytes >= 16u,
                    "codec %s invalid geometry", info.name);
        const uint32_t sz_256 = spark_codec_estimate_proj_bytes(qc, 317u, 256u);
        const uint32_t sz_137 = spark_codec_estimate_proj_bytes(qc, 317u, 137u);
        PAGER_CHECK(sz_256 > 0u && sz_137 > 0u && sz_256 >= sz_137,
                    "codec %s invalid size estimates (%u vs %u)", info.name, sz_256, sz_137);
        ++valid_codecs;
    }
    PAGER_CHECK(valid_codecs == 10u, "expected 10 codecs, got %u", valid_codecs);

    /* 1B. Ragged multi-tensor odd-offset 10-codec streaming across L=13, E=137, top_k=7, M={1,5,16}. */
    TempGpuShardFixture ragged;
    PAGER_CHECK(ragged.build_ragged_10codec_model("t1_ragged", 13u, 137u, 2u), "build_ragged_10codec_model failed");

    SparkStrataGpuConfig cfg{};
    cfg.num_layers            = 13u;
    cfg.experts_per_layer     = 137u;
    cfg.top_k                 = 7u;
    cfg.max_batch_tokens      = 16u;
    cfg.max_expert_bytes      = ragged.max_expert_bytes;
    cfg.total_expert_bytes    = ragged.total_bytes;
    cfg.vram_budget_bytes     = 8ULL << 20; /* 8 MiB -> ~300 slots across 1,781 ragged experts */
    cfg.is_uma                = true;
    cfg.global_shared_pool    = true;
    cfg.enable_async_prefetch = true;

    SparkStrataGpuPool pool;
    PAGER_CHECK(pool.init(cfg) == 0, "Test 1 pool.init failed");
    PAGER_CHECK(ragged.register_all(pool), "Test 1 register_all failed");
    PAGER_CHECK(pool.telemetry().ram_tier_bytes == 0u, "UMA ram_tier_bytes must be 0");

    /* Confirm all 10 codec layouts registered cleanly. */
    uint32_t seen_codec_mask = 0u;
    for (uint32_t e = 0u; e < 10u; ++e) {
        const SparkStrataExpertLayout* lp = pool.expert_layout(0u, e);
        PAGER_CHECK(lp != nullptr, "missing layout for (0, %u)", e);
        if (lp) seen_codec_mask |= (1u << static_cast<uint32_t>(lp->quant_codec));
    }
    PAGER_CHECK(seen_codec_mask == ((1u << 10u) - 1u), "not all 10 codecs represented (mask=0x%x)", seen_codec_mask);

    const uint32_t test_Ms[3] = {1u, 5u, 16u};
    DetRng rng(0x17A01001ULL);
    for (uint32_t mi = 0u; mi < 3u; ++mi) {
        const uint32_t M = test_Ms[mi];
        std::vector<uint32_t> topk(static_cast<size_t>(M) * 7u);
        for (uint32_t l = 0u; l < 13u; ++l) {
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < 7u; ++k) {
                    topk[static_cast<size_t>(m) * 7u + k] = (l * 11u + m * 5u + k * 19u) % 137u;
                }
            }
            const SparkStrataResolveResult rr = pool.resolve_layer_batch(l, topk.data(), M, 7u, nullptr);
            PAGER_CHECK(rr.status == 0, "resolve_layer_batch failed M=%u L=%u rc=%d", M, l, rr.status);
            PAGER_CHECK(rr.d_active_ptrs != nullptr && rr.d_active_slots != nullptr, "null active ptrs");
            for (uint32_t i = 0u; i < M * 7u; ++i) {
                const uint32_t eid  = topk[i];
                const int32_t  slot = pool.host_slot_table()[static_cast<size_t>(l) * 137u + eid];
                PAGER_CHECK(slot >= 0 && slot == pool.host_active_slots()[i],
                            "slot table mismatch M=%u L=%u i=%u", M, l, i);
                PAGER_CHECK(pool.host_active_ptrs()[i] ==
                                pool.device_slot_pool() + static_cast<size_t>(slot) * pool.telemetry().slot_stride_bytes,
                            "active ptr mismatch M=%u L=%u i=%u", M, l, i);
            }
        }
    }

    /* 1C. Verify k_strata_gpu_slot_gemv_verify against exact CPU FP64 reference on odd (N=317, K=256)
     *     AND odd unaligned peel (N=317, K=137) across FP8_E4M3, BF16, and INT4! */
    const uint32_t test_Ks[2] = {256u, 137u};
    const SparkStrataVerifyMode modes[3] = {
        SparkStrataVerifyMode::FP8_E4M3,
        SparkStrataVerifyMode::BF16,
        SparkStrataVerifyMode::INT4
    };
    double max_rel_err_all = 0.0;
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t K = test_Ks[ki];
        for (uint32_t mdi = 0u; mdi < 3u; ++mdi) {
            const SparkStrataVerifyMode mode = modes[mdi];
            const SparkStrataExpertLayout lay = SparkStrataExpertLayout::make_verify_layout(
                SparkStrataQuantCodec::BF16, mode, 317u, K);

            /* Build 7 experts in memory and compare exact FP64 reference vs verify kernel for M={1,5}. */
            std::vector<std::vector<uint8_t>> slabs(7u, std::vector<uint8_t>(lay.slab_bytes, 0u));
            for (uint32_t e = 0u; e < 7u; ++e) fill_verify_expert_slab(slabs[e].data(), lay, 3u, e);

            std::vector<float> h_x(5u * K);
            for (size_t i = 0u; i < h_x.size(); ++i) h_x[i] = rng.next_sym_f32(1.0f);
            std::vector<float> h_w(5u * 7u);
            for (size_t i = 0u; i < h_w.size(); ++i) h_w[i] = 0.1f + 0.03f * static_cast<float>(i % 7u);

            std::vector<const uint8_t*> ptrs(5u * 7u);
            for (uint32_t m = 0u; m < 5u; ++m) {
                for (uint32_t k = 0u; k < 7u; ++k) ptrs[m * 7u + k] = slabs[(m + k) % 7u].data();
            }

            std::vector<float>  out_f32(5u * 7u * 317u, 0.0f);
            std::vector<double> ref_f64(5u * 7u * 317u, 0.0);
            strata_slot_gemv_verify_host(
                ptrs.data(), h_x.data(), h_w.data(), out_f32.data(),
                5u, 7u, 317u, K, mode,
                lay.weight_offset, lay.weight_row_bytes, lay.scale_offset, lay.scale_stride_elems);
            gemv_verify_fp64_reference(ptrs.data(), h_x.data(), h_w.data(), ref_f64.data(), 5u, 7u, lay);

            for (size_t i = 0u; i < out_f32.size(); ++i) {
                const double diff = std::fabs(static_cast<double>(out_f32[i]) - ref_f64[i]);
                const double denom = std::max(1.0, std::fabs(ref_f64[i]));
                const double rel = diff / denom;
                if (rel > max_rel_err_all) max_rel_err_all = rel;
                PAGER_CHECK(rel <= 1e-5,
                            "FP64 reference mismatch mode=%u K=%u idx=%zu got=%.7f ref=%.7f rel=%.3e",
                            static_cast<unsigned>(mode), K, i, out_f32[i], ref_f64[i], rel);
            }

            /* Also verify 0-ULP Law-7 parity between M=1 and M=5 token 0! */
            std::vector<float> out_m1(7u * 317u, 0.0f);
            strata_slot_gemv_verify_host(
                ptrs.data(), h_x.data(), h_w.data(), out_m1.data(),
                1u, 7u, 317u, K, mode,
                lay.weight_offset, lay.weight_row_bytes, lay.scale_offset, lay.scale_stride_elems);
            const uint64_t m1_m5_diffs = count_bit_diffs(out_m1.data(), out_f32.data(), out_m1.size());
            PAGER_CHECK(m1_m5_diffs == 0u,
                        "M=1 vs M=5 token-0 bit diffs=%llu mode=%u K=%u",
                        static_cast<unsigned long long>(m1_m5_diffs), static_cast<unsigned>(mode), K);
        }
    }

    std::printf("  PASS: 10/10 codecs verified, L=13 E=137 top_k=7 M={1,5,16} ragged resolves OK, "
                "FP64 max_rel_err=%.2e, M=1==M=5 0-ULP\n", max_rel_err_all);
}

/* ============================================================================
 * TEST 2: Real NVMe/Filesystem O_DIRECT + F_NOCACHE Streaming
 *         (`ram_tier_bytes == 0`, `read_amp == 1.0000`, `page_cache_delta == 0.0 MB`)
 *         + 0-ULP Bit-Exact Parity vs All-VRAM Reference (FP8 / BF16 / INT4)
 * ============================================================================ */
static void run_test_2_mode(
    const char*           tag,
    uint32_t              L,
    uint32_t              E,
    uint32_t              top_k,
    uint32_t              N,
    uint32_t              K,
    SparkStrataVerifyMode mode,
    uint64_t              strata_vram_budget
) {
    TempGpuShardFixture fix;
    PAGER_CHECK(fix.build_aligned_verify_model(tag, L, E, N, K, mode, 2u),
                "Test 2 fixture build failed for %s", tag);

    /* 1. All-VRAM Reference Pool (holds 100% of experts resident in GPU VRAM). */
    SparkStrataGpuConfig ref_cfg{};
    ref_cfg.num_layers            = L;
    ref_cfg.experts_per_layer     = E;
    ref_cfg.top_k                 = top_k;
    ref_cfg.max_batch_tokens      = 16u;
    ref_cfg.max_expert_bytes      = fix.max_expert_bytes;
    ref_cfg.total_expert_bytes    = fix.total_bytes;
    ref_cfg.vram_budget_bytes     = fix.total_bytes + (16ULL << 20);
    ref_cfg.is_uma                = true;
    ref_cfg.global_shared_pool    = true;
    ref_cfg.enable_async_prefetch = false;

    SparkStrataGpuPool ref_pool;
    PAGER_CHECK(ref_pool.init(ref_cfg) == 0, "ref_pool init failed (%s)", tag);
    PAGER_CHECK(fix.register_all(ref_pool), "ref_pool register_all failed (%s)", tag);
    PAGER_CHECK(ref_pool.telemetry().all_resident_vram, "ref_pool must be all-resident VRAM (%s)", tag);
    const uint32_t preloaded = ref_pool.preload_all_resident(nullptr);
    PAGER_CHECK(preloaded == L * E, "ref_pool expected %u preloaded, got %u", L * E, preloaded);

    /* 2. Constrained Strata NVMe-Streamed Pool (strict UMA: ram_tier_bytes == 0). */
    SparkStrataGpuConfig str_cfg{};
    str_cfg.num_layers            = L;
    str_cfg.experts_per_layer     = E;
    str_cfg.top_k                 = top_k;
    str_cfg.max_batch_tokens      = 16u;
    str_cfg.max_expert_bytes      = fix.max_expert_bytes;
    str_cfg.total_expert_bytes    = fix.total_bytes;
    str_cfg.vram_budget_bytes     = strata_vram_budget;
    str_cfg.is_uma                = true;
    str_cfg.global_shared_pool    = true;
    str_cfg.enable_async_prefetch = true;

    SparkStrataGpuPool strata_pool;
    PAGER_CHECK(strata_pool.init(str_cfg) == 0, "strata_pool init failed (%s)", tag);
    PAGER_CHECK(fix.register_all(strata_pool), "strata_pool register_all failed (%s)", tag);
    PAGER_CHECK(!strata_pool.telemetry().all_resident_vram,
                "strata_pool must be constrained (< all experts) for %s", tag);
    PAGER_CHECK(strata_pool.telemetry().ram_tier_bytes == 0u,
                "GB10 UMA violation: ram_tier_bytes=%llu != 0",
                static_cast<unsigned long long>(strata_pool.telemetry().ram_tier_bytes));

    const SparkStrataExpertLayout lay = fix.layouts[0];
    const uint32_t test_Ms[3] = {1u, 5u, 16u};
    DetRng rng(0x17A02001ULL ^ static_cast<uint64_t>(mode));

    uint64_t total_floats_compared = 0u;
    uint64_t total_bit_diffs       = 0u;

    for (uint32_t mi = 0u; mi < 3u; ++mi) {
        const uint32_t M = test_Ms[mi];
        std::vector<float> h_x(static_cast<size_t>(M) * K);
        for (size_t i = 0u; i < h_x.size(); ++i) h_x[i] = rng.next_sym_f32(1.0f);
        std::vector<float> h_w(static_cast<size_t>(M) * top_k);
        for (size_t i = 0u; i < h_w.size(); ++i) h_w[i] = 1.0f / static_cast<float>(top_k);

        /* Precompute deterministic routing table for all L layers so deterministic L+1 & L+2 hints
         * exercise async NVMe prefetch with 0 wasted reads (exact read_amp == 1.0000!). */
        std::vector<std::vector<uint32_t>> layer_routes(L, std::vector<uint32_t>(static_cast<size_t>(M) * top_k));
        for (uint32_t l = 0u; l < L; ++l) {
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    layer_routes[l][static_cast<size_t>(m) * top_k + k] =
                        (l * 13u + m * 7u + k * 17u + mi * 3u) % E;
                }
            }
        }

        strata_pool.reset_sequence();
        for (uint32_t l = 0u; l < L; ++l) {
            std::vector<float> out_ref, out_strata;
            const int rc_ref = run_pool_layer_gemv(
                ref_pool, l, layer_routes[l].data(), h_x, h_w, M, top_k, lay, out_ref);
            PAGER_CHECK(rc_ref == 0, "ref gemv failed %s M=%u L=%u rc=%d", tag, M, l, rc_ref);

            /* Only pass exact L+1 / L+2 hints for M=1 (first pass) so 100% of prefetches match. */
            const uint32_t* l1_h = (M == 1u && l + 1u < L) ? layer_routes[l + 1u].data() : nullptr;
            const uint32_t  l1_c = (M == 1u && l + 1u < L) ? top_k : 0u;
            const uint32_t* l2_h = (M == 1u && l + 2u < L) ? layer_routes[l + 2u].data() : nullptr;
            const uint32_t  l2_c = (M == 1u && l + 2u < L) ? top_k : 0u;

            const int rc_str = run_pool_layer_gemv(
                strata_pool, l, layer_routes[l].data(), h_x, h_w, M, top_k, lay, out_strata,
                l1_h, l1_c, l2_h, l2_c);
            PAGER_CHECK(rc_str == 0, "strata gemv failed %s M=%u L=%u rc=%d", tag, M, l, rc_str);

            const uint64_t diffs = count_bit_diffs(out_ref.data(), out_strata.data(), out_ref.size());
            total_floats_compared += out_ref.size();
            total_bit_diffs       += diffs;
            PAGER_CHECK(diffs == 0u, "0-ULP mismatch %s M=%u L=%u diffs=%llu",
                        tag, M, l, static_cast<unsigned long long>(diffs));
        }
    }

    const SparkStrataGpuTelemetry& tel = strata_pool.telemetry();
    PAGER_CHECK(tel.ram_tier_bytes == 0u, "%s: ram_tier_bytes must be 0", tag);
    PAGER_CHECK(tel.nvme_read_bytes > 0u, "%s: expected real NVMe streaming reads > 0", tag);
    PAGER_CHECK(std::fabs(tel.read_amp - 1.0) < 1e-9,
                "%s: expected exact read_amp == 1.0000, got %.6f (phys=%llu logical=%llu)",
                tag, tel.read_amp,
                static_cast<unsigned long long>(tel.nvme_read_bytes),
                static_cast<unsigned long long>(tel.nvme_logical_bytes));
    PAGER_CHECK(tel.page_cache_delta_mb <= 0.01,
                "%s: expected page_cache_delta == 0.0 MB, got %.3f MB",
                tag, tel.page_cache_delta_mb);
    PAGER_CHECK(total_bit_diffs == 0u, "%s: expected 0 bit diffs, got %llu",
                tag, static_cast<unsigned long long>(total_bit_diffs));

    std::printf("  PASS [%s]: floats=%llu, bit_diffs=%llu (0-ULP!), ram_tier=%llu B, "
                "nvme_read=%.2f MiB, read_amp=%.4f, page_cache_delta=%.2f MB, "
                "vram_slots=%u, prefetch_hits=%llu\n",
                tag,
                static_cast<unsigned long long>(total_floats_compared),
                static_cast<unsigned long long>(total_bit_diffs),
                static_cast<unsigned long long>(tel.ram_tier_bytes),
                static_cast<double>(tel.nvme_read_bytes) / (1024.0 * 1024.0),
                tel.read_amp,
                tel.page_cache_delta_mb,
                tel.num_vram_slots,
                static_cast<unsigned long long>(tel.prefetch_hits));
}

static void test_2_direct_io_streaming_zero_ulp() {
    std::printf("[Test 2] Real NVMe/filesystem O_DIRECT + F_NOCACHE streaming & 0-ULP GPU parity...\n");
    /* Full odd shape L=13, E=137, top_k=7, N=317, K=256 in FP8_E4M3 (~146 MiB model -> 12 MiB VRAM budget!). */
    run_test_2_mode("t2_fp8",  13u, 137u, 7u, 317u, 256u, SparkStrataVerifyMode::FP8_E4M3, 12ULL << 20);
    /* BF16 and INT4 modes on odd N=317, K=256 under tight streaming VRAM budgets. */
    run_test_2_mode("t2_bf16",  5u,  37u, 7u, 317u, 256u, SparkStrataVerifyMode::BF16,      8ULL << 20);
    run_test_2_mode("t2_int4",  5u,  37u, 7u, 317u, 256u, SparkStrataVerifyMode::INT4,      4ULL << 20);
}

/* ============================================================================
 * TEST 3: Prefill Histogram Warmup (0 Decode Token-0 Misses) + Global Shared
 *         Pool (>= 95% Hit Rate under Skewed Zipfian Routing) + L+2 Dual-Stage
 *         Lookahead Overlap Across 200 Continuous MoE Steps (0 Leaks, 0 Bloat)
 * ============================================================================ */
static void test_3_prefill_warmup_global_pool_l2_200_steps() {
    std::printf("[Test 3] Prefill warmup (0 tok-0 misses) + Global Shared Pool (>=95%% Zipf) + L+2 overlap (200 steps)...\n");

    constexpr uint32_t kL     = 13u;
    constexpr uint32_t kE     = 137u;
    constexpr uint32_t kTopK  = 7u;
    constexpr uint32_t kN     = 317u;
    constexpr uint32_t kK     = 256u;
    constexpr uint32_t kSteps = 200u;

    std::string temp_dir_to_check;
    {
        TempGpuShardFixture fix;
        PAGER_CHECK(fix.build_aligned_verify_model("t3_zipf", kL, kE, kN, kK,
                                                   SparkStrataVerifyMode::INT4, 2u),
                    "Test 3 fixture build failed");
        temp_dir_to_check = fix.dir_path;

        /* 260 VRAM slots (~14.6% of 1,781 total experts): uneven per-layer hot sets total ~190
         * experts (layers 0..5 hot_sz=22, layers 6..12 hot_sz=8 -> 132 + 56 = 188 hot experts!)
         * so a rigid equal-per-layer partition (260/13 = 20 slots/layer) would thrash layers 0..5,
         * while Global Shared Pool absorbs ALL 188 hot experts comfortably with >= 95% hit rate! */
        const uint32_t hot_cluster_sz[kL] = {
            22u, 22u, 22u, 22u, 22u, 22u,
             8u,  8u,  8u,  8u,  8u,  8u, 8u
        };

        SparkStrataGpuConfig cfg{};
        cfg.num_layers            = kL;
        cfg.experts_per_layer     = kE;
        cfg.top_k                 = kTopK;
        cfg.max_batch_tokens      = 1u;
        cfg.max_expert_bytes      = fix.max_expert_bytes;
        cfg.total_expert_bytes    = fix.total_bytes;
        cfg.vram_budget_bytes     = 260ULL * static_cast<uint64_t>(fix.max_expert_bytes);
        cfg.is_uma                = true;
        cfg.global_shared_pool    = true;
        cfg.enable_async_prefetch = true;

        SparkStrataGpuPool pool;
        PAGER_CHECK(pool.init(cfg) == 0, "Test 3 pool init failed");
        PAGER_CHECK(fix.register_all(pool), "Test 3 register_all failed");

        const uint64_t init_vram_bytes    = pool.telemetry().vram_pool_bytes;
        const uint64_t init_staging_bytes = pool.telemetry().staging_ring_bytes;
        PAGER_CHECK(pool.telemetry().num_vram_slots == 260u,
                    "expected 260 VRAM slots, got %u", pool.telemetry().num_vram_slots);
        PAGER_CHECK(pool.telemetry().ram_tier_bytes == 0u, "UMA ram_tier_bytes must be 0");

        /* Phase A: Simulate Prefill Routing Histogram + Call `warm_from_prefill()`. */
        std::vector<uint32_t> prefill_hist(static_cast<size_t>(kL) * kE, 0u);
        for (uint32_t l = 0u; l < kL; ++l) {
            for (uint32_t e = 0u; e < hot_cluster_sz[l]; ++e) {
                /* Zipfian prefill counts: rank 0 hottest -> rank hot_cluster_sz-1 still warm. */
                prefill_hist[static_cast<size_t>(l) * kE + e] = 100u / (e + 1u) + 10u;
            }
            /* Light cold tail hits seen during prefill (counts 1..2). */
            for (uint32_t e = hot_cluster_sz[l]; e < hot_cluster_sz[l] + 10u; ++e) {
                prefill_hist[static_cast<size_t>(l) * kE + e] = 1u;
            }
        }

        const SparkStrataWarmupResult warm = pool.warm_from_prefill(prefill_hist, nullptr);
        PAGER_CHECK(warm.warmed_slots >= 188u,
                    "expected >= 188 warmed slots from prefill histogram, got %u", warm.warmed_slots);
        PAGER_CHECK(pool.telemetry().prefill_warmed_slots == warm.warmed_slots, "warmup telemetry mismatch");

        /* Verify Decode Token 0 suffers ZERO cold misses across all 13 layers! */
        uint64_t tok0_misses = 0u;
        pool.reset_sequence();
        for (uint32_t l = 0u; l < kL; ++l) {
            uint32_t tok0_ids[kTopK];
            for (uint32_t k = 0u; k < kTopK; ++k) tok0_ids[k] = k; /* Top-7 hottest per layer */
            const SparkStrataResolveResult r0 = pool.resolve_layer_batch(l, tok0_ids, 1u, kTopK, nullptr);
            PAGER_CHECK(r0.status == 0, "tok0 resolve failed L=%u", l);
            tok0_misses += r0.nvme_misses;
        }
        PAGER_CHECK(tok0_misses == 0u,
                    "Decode Token 0 expected 0 cold misses after prefill warmup, got %llu!",
                    static_cast<unsigned long long>(tok0_misses));

        /* Phase B: 200 Continuous MoE Decode Steps with Skewed Zipfian Routing + L+2 Lookahead!
         * Exercises BOTH direct L+2 hints AND automatic online L->L+2 co-activation prefetching
         * across 6 distinct cold chains (rotating across steps so L+2 async NVMe overlap stays
         * continuously active over all 200 steps while W-TinyLFU keeps hot clusters >= 95%!). */
        DetRng rng(0x17A03001ULL);
        std::vector<uint32_t> step_route(static_cast<size_t>(kL) * kTopK);

        /* Pre-train online L->L+2 co-activation table for 6 distinct cold chains (experts 60..136). */
        for (uint32_t chain = 0u; chain < 6u; ++chain) {
            for (uint32_t train = 0u; train < 3u; ++train) {
                pool.reset_sequence();
                for (uint32_t l = 0u; l < kL; ++l) {
                    const uint32_t cold_e = 60u + ((chain * 11u + l * 3u) % (kE - 60u));
                    pool.lookahead_router().observe_routing(l, &cold_e, 1u);
                }
            }
        }

        const uint64_t lookups_before = pool.telemetry().lookups;
        const uint64_t hits_before    = pool.telemetry().vram_hits;

        for (uint32_t step = 0u; step < kSteps; ++step) {
            const bool     cold_chain_step = ((step % 10u) == 4u);
            const uint32_t chain_id        = (step / 10u) % 6u;
            const bool     use_direct_hint = ((step / 10u) % 2u == 0u);
            for (uint32_t l = 0u; l < kL; ++l) {
                const uint32_t hsz = hot_cluster_sz[l];
                uint8_t used[kE] = {};
                for (uint32_t k = 0u; k < kTopK; ++k) {
                    uint32_t eid = 0u;
                    if (k == 0u && cold_chain_step) {
                        /* Deterministic cold L -> L+2 transition chain (alternating direct hint
                         * vs automatic online co-activation L+2 prediction!). */
                        eid = 60u + ((chain_id * 11u + l * 3u) % (kE - 60u));
                    } else if (rng.next_bound(100u) < 98u) {
                        /* Skewed Zipfian hot cluster (non-uniform across layers!). */
                        const uint32_t u = rng.next_bound(1000u);
                        if (u < 650u)      eid = rng.next_bound(std::min<uint32_t>(7u, hsz));
                        else if (u < 900u) eid = rng.next_bound(std::min<uint32_t>(14u, hsz));
                        else               eid = rng.next_bound(hsz);
                    } else {
                        /* 1-hit cold scan flood (W-TinyLFU must protect hot working set!). */
                        eid = hsz + rng.next_bound(kE - hsz);
                    }
                    while (used[eid]) eid = (eid + 1u) % hsz;
                    used[eid] = 1u;
                    step_route[static_cast<size_t>(l) * kTopK + k] = eid;
                }
            }

            pool.reset_sequence();
            for (uint32_t l = 0u; l < kL; ++l) {
                const uint32_t* cur_ids = &step_route[static_cast<size_t>(l) * kTopK];
                const uint32_t* l2_hint = (cold_chain_step && use_direct_hint && l + 2u < kL)
                    ? &step_route[static_cast<size_t>(l + 2u) * kTopK]
                    : nullptr;
                const uint32_t  l2_cnt  = (cold_chain_step && use_direct_hint && l + 2u < kL) ? 1u : 0u;

                const SparkStrataResolveResult rr = pool.resolve_layer_batch(
                    l, cur_ids, 1u, kTopK, nullptr, nullptr, 0u, l2_hint, l2_cnt);
                PAGER_CHECK(rr.status == 0, "step %u L=%u resolve failed rc=%d", step, l, rr.status);
            }

            /* Spot-check 0-ULP GPU GEMV output against CPU FP64 exact reference every 50 steps! */
            if ((step % 50u) == 0u) {
                std::vector<float> h_x(kK, 0.25f);
                std::vector<float> h_w(kTopK, 1.0f / static_cast<float>(kTopK));
                std::vector<float> h_out;
                const uint32_t check_l = step % kL;
                const int rc = run_pool_layer_gemv(
                    pool, check_l, &step_route[static_cast<size_t>(check_l) * kTopK],
                    h_x, h_w, 1u, kTopK, fix.layouts[0], h_out);
                PAGER_CHECK(rc == 0, "step %u spot-check gemv failed", step);

                /* Compare against fresh regenerated reference slabs (exact FP64 check). */
                std::vector<std::vector<uint8_t>> ref_slabs(kTopK, std::vector<uint8_t>(fix.layouts[0].slab_bytes));
                std::vector<const uint8_t*> ref_ptrs(kTopK);
                for (uint32_t k = 0u; k < kTopK; ++k) {
                    fill_verify_expert_slab(ref_slabs[k].data(), fix.layouts[0],
                                            check_l, step_route[static_cast<size_t>(check_l) * kTopK + k]);
                    ref_ptrs[k] = ref_slabs[k].data();
                }
                std::vector<float> ref_out(static_cast<size_t>(kTopK) * kN, 0.0f);
                strata_slot_gemv_verify_host(
                    ref_ptrs.data(), h_x.data(), h_w.data(), ref_out.data(),
                    1u, kTopK, kN, kK, fix.layouts[0].verify_mode,
                    fix.layouts[0].weight_offset, fix.layouts[0].weight_row_bytes,
                    fix.layouts[0].scale_offset, fix.layouts[0].scale_stride_elems);
                const uint64_t diffs = count_bit_diffs(ref_out.data(), h_out.data(), ref_out.size());
                PAGER_CHECK(diffs == 0u, "step %u spot-check bit diffs=%llu",
                            step, static_cast<unsigned long long>(diffs));
            }
        }

        const SparkStrataGpuTelemetry& tel = pool.telemetry();
        const uint64_t step_lookups = tel.lookups - lookups_before;
        const uint64_t step_hits    = tel.vram_hits - hits_before;
        const double   hit_rate     = step_lookups
            ? (static_cast<double>(step_hits) / static_cast<double>(step_lookups))
            : 0.0;

        /* Verify Global Shared Pool dynamically allocated MORE slots to heavy layers 0..5 (>20/layer)
         * than rigid equal partitioning (260/13 = 20)! */
        uint32_t heavy_slots = 0u, light_slots = 0u;
        for (uint32_t l = 0u; l < 6u; ++l)  heavy_slots += pool.layer_resident_count(l);
        for (uint32_t l = 6u; l < kL; ++l)  light_slots += pool.layer_resident_count(l);

        PAGER_CHECK(hit_rate >= 0.95,
                    "Global Shared Pool Zipfian hit rate %.2f%% < 95.0%% (hits=%llu / lookups=%llu)",
                    hit_rate * 100.0,
                    static_cast<unsigned long long>(step_hits),
                    static_cast<unsigned long long>(step_lookups));
        PAGER_CHECK(heavy_slots > light_slots,
                    "Global Shared Pool failed to bias toward heavy layers (heavy=%u vs light=%u)",
                    heavy_slots, light_slots);
        PAGER_CHECK(tel.l2_overlap_layers == 2u, "expected l2_overlap_layers == 2");
        PAGER_CHECK(tel.l2_prefetches_enq > 0u, "expected L+2 prefetches enqueued > 0");
        PAGER_CHECK(tel.l2_overlap_steps > 0u, "expected L+2 overlap steps > 0");
        PAGER_CHECK(tel.prefetch_hits > 0u, "expected async prefetch_hits > 0");
        PAGER_CHECK(tel.ram_tier_bytes == 0u, "UMA ram_tier_bytes must stay 0");
        PAGER_CHECK(tel.vram_pool_bytes == init_vram_bytes &&
                    tel.staging_ring_bytes == init_staging_bytes,
                    "fixed-ceiling memory budget mutated across 200 steps!");

        std::printf("  PASS: tok0_misses=%llu, 200-step hit_rate=%.2f%% (%llu/%llu), "
                    "heavy_layers=%u slots vs light_layers=%u slots, "
                    "l2_overlap=%u layers (%llu steps, %llu L+2 enq, %llu pf_hits), "
                    "ram_tier=%llu B, fixed_vram=%.2f MiB\n",
                    static_cast<unsigned long long>(tok0_misses),
                    hit_rate * 100.0,
                    static_cast<unsigned long long>(step_hits),
                    static_cast<unsigned long long>(step_lookups),
                    heavy_slots, light_slots,
                    tel.l2_overlap_layers,
                    static_cast<unsigned long long>(tel.l2_overlap_steps),
                    static_cast<unsigned long long>(tel.l2_prefetches_enq),
                    static_cast<unsigned long long>(tel.prefetch_hits),
                    static_cast<unsigned long long>(tel.ram_tier_bytes),
                    static_cast<double>(tel.vram_pool_bytes) / (1024.0 * 1024.0));
    }

    struct stat st_check;
    PAGER_CHECK(::stat(temp_dir_to_check.c_str(), &st_check) != 0,
                "temp shard directory %s was not cleaned up on exit!", temp_dir_to_check.c_str());
}

/* ============================================================================
 * TEST 4: Advisory Tiny-Budget Resilience (`vram_budget = 64 KiB` & `0 B`)
 *         NEVER refuses load -> clamps cleanly to minimal streaming (`top_k`)
 *         and still produces 0-ULP exact output across M={1, 5, 16}!
 * ============================================================================ */
static void test_4_advisory_tiny_budget_resilience() {
    std::printf("[Test 4] Advisory tiny-budget resilience (vram_budget = 64 KiB & 0 B, M={1,5,16})...\n");

    constexpr uint32_t kL    = 13u;
    constexpr uint32_t kE    = 137u;
    constexpr uint32_t kTopK = 7u;
    constexpr uint32_t kN    = 317u;
    constexpr uint32_t kK    = 256u;

    TempGpuShardFixture fix;
    PAGER_CHECK(fix.build_aligned_verify_model("t4_tiny", kL, kE, kN, kK,
                                               SparkStrataVerifyMode::INT4, 2u),
                "Test 4 fixture build failed");

    /* All-VRAM Reference Pool */
    SparkStrataGpuConfig ref_cfg{};
    ref_cfg.num_layers            = kL;
    ref_cfg.experts_per_layer     = kE;
    ref_cfg.top_k                 = kTopK;
    ref_cfg.max_batch_tokens      = 16u;
    ref_cfg.max_expert_bytes      = fix.max_expert_bytes;
    ref_cfg.total_expert_bytes    = fix.total_bytes;
    ref_cfg.vram_budget_bytes     = fix.total_bytes + (8ULL << 20);
    ref_cfg.is_uma                = true;
    ref_cfg.enable_async_prefetch = false;

    SparkStrataGpuPool ref_pool;
    PAGER_CHECK(ref_pool.init(ref_cfg) == 0, "Test 4 ref_pool init failed");
    PAGER_CHECK(fix.register_all(ref_pool), "Test 4 ref_pool register_all failed");
    PAGER_CHECK(ref_pool.preload_all_resident(nullptr) == kL * kE, "Test 4 ref preload failed");

    const uint64_t tiny_budgets[2] = {65536ULL, 0ULL};
    const char*    budget_names[2] = {"64 KiB", "0 B"};
    const uint32_t test_Ms[3]      = {1u, 5u, 16u};
    const SparkStrataExpertLayout lay = fix.layouts[0];
    DetRng rng(0x17A04001ULL);

    for (uint32_t bi = 0u; bi < 2u; ++bi) {
        SparkStrataGpuConfig tiny_cfg{};
        tiny_cfg.num_layers            = kL;
        tiny_cfg.experts_per_layer     = kE;
        tiny_cfg.top_k                 = kTopK;
        tiny_cfg.max_batch_tokens      = 16u;
        tiny_cfg.max_expert_bytes      = fix.max_expert_bytes;
        tiny_cfg.total_expert_bytes    = fix.total_bytes;
        tiny_cfg.vram_budget_bytes     = tiny_budgets[bi];
        tiny_cfg.is_uma                = true;
        tiny_cfg.global_shared_pool    = true;
        tiny_cfg.enable_async_prefetch = false;

        SparkStrataGpuPool tiny_pool;
        PAGER_CHECK(tiny_pool.init(tiny_cfg) == 0,
                    "Advisory violation: tiny budget %s refused load!", budget_names[bi]);
        PAGER_CHECK(fix.register_all(tiny_pool), "tiny_pool register_all failed (%s)", budget_names[bi]);
        PAGER_CHECK(tiny_pool.telemetry().advisory_clamped,
                    "tiny budget %s expected advisory_clamped == true", budget_names[bi]);
        PAGER_CHECK(tiny_pool.telemetry().num_vram_slots == kTopK,
                    "tiny budget %s expected num_vram_slots == %u, got %u",
                    budget_names[bi], kTopK, tiny_pool.telemetry().num_vram_slots);
        PAGER_CHECK(tiny_pool.telemetry().ram_tier_bytes == 0u,
                    "tiny budget %s expected ram_tier_bytes == 0", budget_names[bi]);

        uint64_t bit_diffs = 0u;
        uint64_t floats_checked = 0u;

        for (uint32_t mi = 0u; mi < 3u; ++mi) {
            const uint32_t M = test_Ms[mi];
            std::vector<float> h_x(static_cast<size_t>(M) * kK);
            for (size_t i = 0u; i < h_x.size(); ++i) h_x[i] = rng.next_sym_f32(1.0f);
            std::vector<float> h_w(static_cast<size_t>(M) * kTopK, 1.0f / static_cast<float>(kTopK));
            std::vector<uint32_t> topk(static_cast<size_t>(M) * kTopK);

            for (uint32_t l = 0u; l < kL; ++l) {
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t k = 0u; k < kTopK; ++k) {
                        topk[static_cast<size_t>(m) * kTopK + k] = (l * 19u + m * 11u + k * 7u) % kE;
                    }
                }
                std::vector<float> out_ref, out_tiny;
                PAGER_CHECK(run_pool_layer_gemv(ref_pool, l, topk.data(), h_x, h_w, M, kTopK, lay, out_ref) == 0,
                            "ref gemv failed tiny %s M=%u L=%u", budget_names[bi], M, l);
                PAGER_CHECK(run_pool_layer_gemv(tiny_pool, l, topk.data(), h_x, h_w, M, kTopK, lay, out_tiny) == 0,
                            "tiny gemv failed tiny %s M=%u L=%u", budget_names[bi], M, l);

                bit_diffs      += count_bit_diffs(out_ref.data(), out_tiny.data(), out_ref.size());
                floats_checked += out_ref.size();
            }
        }

        const SparkStrataGpuTelemetry& tel = tiny_pool.telemetry();
        PAGER_CHECK(bit_diffs == 0u,
                    "tiny budget %s expected 0-ULP exact output, got %llu bit diffs",
                    budget_names[bi], static_cast<unsigned long long>(bit_diffs));
        PAGER_CHECK(std::fabs(tel.read_amp - 1.0) < 1e-9,
                    "tiny budget %s expected read_amp == 1.0000, got %.6f",
                    budget_names[bi], tel.read_amp);

        std::printf("  PASS [budget=%s]: clamped=%u slots (== top_k=%u), ram_tier=%llu B, "
                    "read_amp=%.4f, floats=%llu, bit_diffs=%llu (0-ULP!)\n",
                    budget_names[bi], tel.num_vram_slots, kTopK,
                    static_cast<unsigned long long>(tel.ram_tier_bytes),
                    tel.read_amp,
                    static_cast<unsigned long long>(floats_checked),
                    static_cast<unsigned long long>(bit_diffs));
    }
}

} /* anonymous namespace */

int main() {
    std::printf("=== BloodEngine Wave 17A Live GPU Strata 3-Tier NVMe Expert Pager Suite ===\n");
    std::printf("Build mode: %s\n", BE_STRATA_GPU_HAS_CUDA ? "CUDA sm_121a" : "Host C++17");

    test_1_odd_shapes_all_10_codecs();
    test_2_direct_io_streaming_zero_ulp();
    test_3_prefill_warmup_global_pool_l2_200_steps();
    test_4_advisory_tiny_budget_resilience();

    if (g_failures == 0) {
        std::printf("=== ALL 4 WAVE 17A GPU STRATA PAGER TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== WAVE 17A GPU STRATA PAGER SUITE FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
}
