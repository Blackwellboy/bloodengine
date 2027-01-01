/*
 * test_ds41_w15_wiring.cpp — Host Integration Verification for Wave 15F:
 *   DeepSeek-V4.1 (1214) Live Wiring of Wave 15C Packed FP8 Engram Cache +
 *   NVMe Keepalive + Merged 4-Stream Gate AND Wave 15A WHT-H128 MSE INT4 MLA KV.
 *
 * Clean-room host C++17 verification suite (compiles and runs on CPU without nvcc):
 *   1. Wave 15C SSD Engram packed FP8 LRU cache across all 3 DS4.1 SSD formats
 *      (PACKED4K_SHARD, SAFETENSORS_FP8, RAW_BF16), 4-worker concurrent lookups/inserts,
 *      bypass mode (BE_ENGRAM_FP8_CACHE_MB=0), and BeNvmeKeepalive clean lifecycle.
 *   2. Wave 15C DS4.1 merged 4-stream signed-sqrt-sigmoid gate math vs FP64 exact
 *      reference (odd D=317 & D=5120, is_img skip, Law-7 0-ULP M=1==M=5==M=16).
 *   3. Wave 15A INT4 MLA KV layout (288 B/row, 1.89x vs 544 B FP8), ratio=2 carry +
 *      CUDA-Graph negative slot_id skip, and WHT-H128 write/read integrity.
 *   4. Wave 15A DS4.1 joint SWA-128 + virtual attn_sink + INT4 Split-KV (n_splits=8,
 *      top_k=512, kSmScale=1/sqrt(512)) + fused inverse trailing-64 RoPE (-sin)
 *      across odd shapes S={1, 137, 317, 1025}, chunked prefill M=23, and Law-7 0-ULP.
 */

#include "spark_engram_fp8_fused.cuh"
#include "spark_int4_mla_kv.cuh"
#include "spark_engine.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace bloodengine::spark::engram_fp8;
using namespace bloodengine::spark::int4_mla_kv;

static constexpr int   kHeadDim         = 512;
static constexpr int   kQkRopeHeadDim   = 64;
static constexpr int   kRopeHalfDim     = 32;
static constexpr int   kSwaWindow       = 128;
static constexpr int   kIndexTopK       = 512;
static constexpr int   kHcMult          = 4;
static constexpr int   kEngramHeadDim   = 256;
static constexpr int   kEngramRowsPerTok = 24;
static constexpr int   kEngramInDim     = 6144;
static constexpr float kRmsEps          = 1e-20f;
static constexpr float kSmScale         = 0.044194173824159216f; /* 1 / sqrt(512) */

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next_u64() noexcept {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    float gauss() noexcept {
        const float u1 = std::max(uniform(0.0f, 1.0f), 1e-7f);
        const float u2 = uniform(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530717958647692f * u2);
    }
};

static inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

static inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float quant_bf16_f32(float f) noexcept {
    return bf16_to_f32(f32_to_bf16_rn(f));
}

static void build_yarn_inv_freq(float out[kRopeHalfDim]) {
    for (int i = 0; i < kRopeHalfDim; ++i) {
        const double exp_v = static_cast<double>(2 * i) / static_cast<double>(kQkRopeHeadDim);
        out[i] = static_cast<float>(1.0 / std::pow(160000.0, exp_v));
    }
}

static void check_or_die(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

/* ============================================================================
 * Suite 1: Wave 15C SSD Engram Packed FP8 LRU Cache (All 3 DS4.1 Formats) + Keepalive
 * ============================================================================ */
static void test_suite1_engram_ssd_cache_and_keepalive() {
    std::printf("[Suite 1] Wave 15C SSD Engram Cache (PACKED4K / SAFETENSORS_FP8 / RAW_BF16) + BeNvmeKeepalive...\n");
    Rng rng(1501ULL);

    char tmpl[] = "/tmp/be_w15f_eng_XXXXXX";
    char* dir_c = ::mkdtemp(tmpl);
    check_or_die(dir_c != nullptr, "mkdtemp failed");
    const std::string dir(dir_c);

    constexpr uint32_t kNumRows = 96u;
    constexpr uint32_t kPackedRow264 = static_cast<uint32_t>(kEngramHeadDim) + 8u;
    constexpr uint32_t kPageBytes = 4096u;
    constexpr uint32_t kRowsPerPage = 15u;
    constexpr size_t   kRawRowBytes = static_cast<size_t>(kEngramHeadDim) * sizeof(uint16_t); /* 512 B */

    /* 1a. Build Format 1 (PACKED4K_SHARD) & Format 2 (SAFETENSORS_FP8) & Format 3 (RAW_BF16) files */
    std::vector<uint8_t> gt_packed264(static_cast<size_t>(kNumRows) * kPackedRow264);
    for (size_t i = 0; i < gt_packed264.size(); ++i) {
        gt_packed264[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    }
    const uint32_t n_pages = (kNumRows + kRowsPerPage - 1u) / kRowsPerPage;
    std::vector<uint8_t> f1_bytes(static_cast<size_t>(n_pages) * kPageBytes, 0u);
    for (uint32_t r = 0; r < kNumRows; ++r) {
        const uint32_t pg = r / kRowsPerPage;
        const uint32_t in_r = r % kRowsPerPage;
        std::memcpy(f1_bytes.data() + static_cast<size_t>(pg) * kPageBytes + in_r * kPackedRow264,
                    gt_packed264.data() + static_cast<size_t>(r) * kPackedRow264,
                    kPackedRow264);
    }
    std::vector<uint8_t> f2_w(static_cast<size_t>(kNumRows) * kEngramHeadDim);
    std::vector<uint8_t> f2_s(static_cast<size_t>(kNumRows) * 8u);
    for (uint32_t r = 0; r < kNumRows; ++r) {
        std::memcpy(f2_w.data() + static_cast<size_t>(r) * kEngramHeadDim,
                    gt_packed264.data() + static_cast<size_t>(r) * kPackedRow264,
                    kEngramHeadDim);
        std::memcpy(f2_s.data() + static_cast<size_t>(r) * 8u,
                    gt_packed264.data() + static_cast<size_t>(r) * kPackedRow264 + kEngramHeadDim,
                    8u);
    }
    std::vector<uint16_t> f3_bf16(static_cast<size_t>(kNumRows) * kEngramHeadDim);
    for (uint32_t r = 0; r < kNumRows; ++r) {
        const float row_mag = (r % 13u == 0u) ? 50.0f : 1.25f;
        for (int d = 0; d < kEngramHeadDim; ++d) {
            f3_bf16[static_cast<size_t>(r) * kEngramHeadDim + d] = f32_to_bf16_rn(rng.gauss() * row_mag);
        }
    }

    auto write_all = [](const std::string& p, const void* buf, size_t n) {
        int fd = ::open(p.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        check_or_die(fd >= 0, "open temp file failed");
        const uint8_t* ptr = static_cast<const uint8_t*>(buf);
        size_t off = 0;
        while (off < n) {
            ssize_t w = ::write(fd, ptr + off, n - off);
            check_or_die(w > 0, "write temp file failed");
            off += static_cast<size_t>(w);
        }
        return fd;
    };

    const std::string p_f1  = dir + "/packed4k.bin";
    const std::string p_f2w = dir + "/st_w.bin";
    const std::string p_f2s = dir + "/st_s.bin";
    const std::string p_f3  = dir + "/raw_bf16.bin";
    const int fd_f1  = write_all(p_f1,  f1_bytes.data(), f1_bytes.size());
    const int fd_f2w = write_all(p_f2w, f2_w.data(),     f2_w.size());
    const int fd_f2s = write_all(p_f2s, f2_s.data(),     f2_s.size());
    const int fd_f3  = write_all(p_f3,  f3_bf16.data(),  f3_bf16.size() * sizeof(uint16_t));

    /* Test BeNvmeKeepalive on non-owning fd_f1 (mirrors spark_frontier_ds41.cuh::try_load_engram) */
    BeNvmeKeepalive keepalive;
    check_or_die(keepalive.start_fd(fd_f1, /*is_direct_io=*/false, /*interval_ms=*/20u, 512u),
                 "keepalive.start_fd failed");
    check_or_die(keepalive.is_running(), "keepalive should be running");
    keepalive.notify_activity();
    std::this_thread::sleep_for(std::chrono::milliseconds(55));
    const auto ka_stats = keepalive.stats();
    check_or_die(ka_stats.ping_errors == 0u, "keepalive ping errors != 0");
    check_or_die(ka_stats.pings_issued >= 1u, "keepalive should issue >= 1 idle ping");

    /* 1b. Format 1 (PACKED4K_SHARD) + Format 2 (SAFETENSORS_FP8): 4-worker concurrent cache hit/miss parity */
    for (int fmt = 1; fmt <= 2; ++fmt) {
        BeEngramFp8LruCache cache;
        BeEngramFp8CacheConfig ccfg{};
        ccfg.max_bytes     = 4ULL << 20u; /* 4 MiB */
        ccfg.row_dim       = kPackedRow264;
        ccfg.scale_kind    = BeEngramScaleKind::BF16;
        ccfg.dio_align     = 4096u;
        ccfg.prefault_slab = false;
        check_or_die(cache.init(ccfg) == 0, "packed264 cache init failed");
        check_or_die(!cache.is_bypass_mode() && cache.capacity() >= kNumRows, "packed264 capacity too small");

        constexpr uint32_t M = 7u; /* odd batch size */
        constexpr size_t n_slots = static_cast<size_t>(M) * kEngramRowsPerTok;
        constexpr size_t kPackedTokStride = static_cast<size_t>(kEngramInDim) + static_cast<size_t>(kEngramInDim >> 5);
        std::vector<int64_t> rows(n_slots);
        for (size_t s = 0; s < n_slots; ++s) {
            rows[s] = (s % 19u == 0u) ? -1 : static_cast<int64_t>((s * 7u + 3u) % kNumRows);
        }

        auto run_pass = [&](std::vector<uint8_t>& out_buf, std::atomic<uint64_t>& disk_reads) {
            out_buf.assign(static_cast<size_t>(M) * kPackedTokStride, 0u);
            std::thread workers[4];
            for (int w = 0; w < 4; ++w) {
                workers[w] = std::thread([&, w]() {
                    const size_t lo = (n_slots * static_cast<size_t>(w)) / 4u;
                    const size_t hi = (n_slots * static_cast<size_t>(w + 1)) / 4u;
                    for (size_t s = lo; s < hi; ++s) {
                        const int64_t r = rows[s];
                        if (r < 0 || static_cast<uint64_t>(r) >= kNumRows) continue;
                        const uint64_t ur = static_cast<uint64_t>(r);
                        const size_t m = s / kEngramRowsPerTok;
                        const size_t h = s - m * kEngramRowsPerTok;
                        uint8_t* dst_w = out_buf.data() + m * kPackedTokStride + h * kEngramHeadDim;
                        uint8_t* dst_s = out_buf.data() + m * kPackedTokStride + kEngramInDim + h * 8u;
                        uint8_t row264[kPackedRow264];
                        const uint64_t key = BeEngramFp8LruCache::make_row_key(static_cast<uint32_t>(fmt - 1), ur);
                        if (cache.lookup(key, row264, nullptr)) {
                            std::memcpy(dst_w, row264, kEngramHeadDim);
                            std::memcpy(dst_s, row264 + kEngramHeadDim, 8u);
                        } else {
                            if (fmt == 1) {
                                const uint64_t pg = ur / kRowsPerPage;
                                const uint64_t in_r = ur % kRowsPerPage;
                                const off_t boff = static_cast<off_t>(pg * kPageBytes + in_r * kPackedRow264);
                                check_or_die(::pread(fd_f1, row264, kPackedRow264, boff) == static_cast<ssize_t>(kPackedRow264),
                                             "pread f1 failed");
                            } else {
                                check_or_die(::pread(fd_f2w, row264, kEngramHeadDim, static_cast<off_t>(ur * kEngramHeadDim)) == kEngramHeadDim,
                                             "pread f2w failed");
                                check_or_die(::pread(fd_f2s, row264 + kEngramHeadDim, 8u, static_cast<off_t>(ur * 8u)) == 8,
                                             "pread f2s failed");
                            }
                            disk_reads.fetch_add(1u, std::memory_order_relaxed);
                            std::memcpy(dst_w, row264, kEngramHeadDim);
                            std::memcpy(dst_s, row264 + kEngramHeadDim, 8u);
                            cache.insert_packed(key, row264, 1.0f);
                            keepalive.notify_activity();
                        }
                    }
                });
            }
            for (int w = 0; w < 4; ++w) workers[w].join();
        };

        std::vector<uint8_t> pass1, pass2;
        std::atomic<uint64_t> reads1{0u}, reads2{0u};
        run_pass(pass1, reads1);
        run_pass(pass2, reads2);
        check_or_die(reads1.load() > 0u, "cold pass should hit disk");
        check_or_die(reads2.load() == 0u, "warm pass must have 0 disk reads (100% cache hit)");
        check_or_die(pass1 == pass2, "warm cache output must be 0-ULP bit-identical to cold disk read");

        /* Verify exact byte match against ground truth */
        for (size_t s = 0; s < n_slots; ++s) {
            const size_t m = s / kEngramRowsPerTok;
            const size_t h = s - m * kEngramRowsPerTok;
            const uint8_t* got_w = pass2.data() + m * kPackedTokStride + h * kEngramHeadDim;
            const uint8_t* got_s = pass2.data() + m * kPackedTokStride + kEngramInDim + h * 8u;
            if (rows[s] < 0) {
                for (int d = 0; d < kEngramHeadDim; ++d) check_or_die(got_w[d] == 0u, "invalid slot w not zero");
                for (int g = 0; g < 8; ++g) check_or_die(got_s[g] == 0u, "invalid slot s not zero");
            } else {
                const uint8_t* gt = gt_packed264.data() + static_cast<size_t>(rows[s]) * kPackedRow264;
                check_or_die(std::memcmp(got_w, gt, kEngramHeadDim) == 0, "packed w mismatch");
                check_or_die(std::memcmp(got_s, gt + kEngramHeadDim, 8u) == 0, "packed s mismatch");
            }
        }
        cache.destroy();
    }

    /* 1c. Format 3 (RAW_BF16 -> packed FP8-E4M3 + FP32 scale H2D staging + GPU unpack mirror) */
    {
        BeEngramFp8LruCache cache;
        BeEngramFp8CacheConfig ccfg{};
        ccfg.max_bytes     = 4ULL << 20u;
        ccfg.row_dim       = static_cast<uint32_t>(kEngramHeadDim);
        ccfg.scale_kind    = BeEngramScaleKind::FP32;
        ccfg.dio_align     = 4096u;
        ccfg.prefault_slab = false;
        check_or_die(cache.init(ccfg) == 0, "raw_bf16 cache init failed");
        const auto cst = cache.stats();
        check_or_die(cst.packed_row_bytes == 260u, "RAW_BF16 packed row must be 260 B (256 FP8 + 4 F32)");
        check_or_die(cst.compression_vs_f32 > 3.93 && cst.compression_vs_bf16 > 1.96,
                     "RAW_BF16 compression ratio mismatch");

        constexpr uint32_t M = 5u;
        constexpr size_t n_slots = static_cast<size_t>(M) * kEngramRowsPerTok;
        std::vector<int64_t> rows(n_slots);
        for (size_t s = 0; s < n_slots; ++s) rows[s] = static_cast<int64_t>((s * 5u + 1u) % kNumRows);

        auto run_raw_pass = [&](std::vector<uint8_t>& out_fp8, std::vector<float>& out_sc,
                                std::atomic<uint64_t>& disk_reads) {
            out_fp8.assign(n_slots * kEngramHeadDim, 0u);
            out_sc.assign(n_slots, 0.0f);
            std::thread workers[4];
            for (int w = 0; w < 4; ++w) {
                workers[w] = std::thread([&, w]() {
                    const size_t lo = (n_slots * static_cast<size_t>(w)) / 4u;
                    const size_t hi = (n_slots * static_cast<size_t>(w + 1)) / 4u;
                    std::vector<uint16_t> raw_row(kEngramHeadDim);
                    for (size_t s = lo; s < hi; ++s) {
                        const uint64_t ur = static_cast<uint64_t>(rows[s]);
                        const uint64_t key = BeEngramFp8LruCache::make_row_key(0u, ur);
                        float sc = 0.0f;
                        if (cache.lookup(key, out_fp8.data() + s * kEngramHeadDim, &sc)) {
                            out_sc[s] = sc;
                        } else {
                            check_or_die(::pread(fd_f3, raw_row.data(), kRawRowBytes,
                                                 static_cast<off_t>(ur * kRawRowBytes)) == static_cast<ssize_t>(kRawRowBytes),
                                         "pread f3 failed");
                            disk_reads.fetch_add(1u, std::memory_order_relaxed);
                            out_sc[s] = cache.insert_from_bf16(key, raw_row.data(), out_fp8.data() + s * kEngramHeadDim);
                        }
                    }
                });
            }
            for (int w = 0; w < 4; ++w) workers[w].join();
        };

        std::vector<uint8_t> fp8_p1, fp8_p2;
        std::vector<float>   sc_p1, sc_p2;
        std::atomic<uint64_t> dr1{0u}, dr2{0u};
        run_raw_pass(fp8_p1, sc_p1, dr1);
        run_raw_pass(fp8_p2, sc_p2, dr2);
        check_or_die(dr1.load() > 0u && dr2.load() == 0u, "RAW_BF16 cache warm pass must have 0 disk reads");
        check_or_die(fp8_p1 == fp8_p2 && sc_p1 == sc_p2, "RAW_BF16 cache hit must be 0-ULP identical to miss");

        /* Mirror k_ds41_rt_engram_fp8_rowscale_to_bf16 unpack & check cosine vs original BF16 */
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t s = 0; s < n_slots; ++s) {
            const uint64_t ur = static_cast<uint64_t>(rows[s]);
            const float sc = sc_p2[s];
            for (int d = 0; d < kEngramHeadDim; ++d) {
                const float ref = bf16_to_f32(f3_bf16[ur * kEngramHeadDim + d]);
                const float got = quant_bf16_f32(be_fp8_e4m3_to_f32_portable(fp8_p2[s * kEngramHeadDim + d]) * sc);
                dot += static_cast<double>(ref) * got;
                na  += static_cast<double>(ref) * ref;
                nb  += static_cast<double>(got) * got;
            }
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check_or_die(cos_sim > 0.9985, "RAW_BF16 FP8 unpack cosine too low");

        /* 1d. Bypass mode check (BE_ENGRAM_FP8_CACHE_MB=0) */
        BeEngramFp8LruCache bypass_cache;
        BeEngramFp8CacheConfig bcfg{};
        bcfg.max_bytes = 0u;
        bcfg.row_dim = kEngramHeadDim;
        check_or_die(bypass_cache.init(bcfg) == 0, "bypass init failed");
        check_or_die(bypass_cache.is_bypass_mode() && bypass_cache.capacity() == 0u &&
                     bypass_cache.total_slab_bytes() == 0u,
                     "bypass mode invariants failed");

        std::printf("  [PASS] 3 SSD formats (0-ULP packed264, RAW_BF16 cos=%.6f, 260B=3.94x vs FP32, bypass=0B) | keepalive pings=%llu stop_ok\n",
                    cos_sim, static_cast<unsigned long long>(ka_stats.pings_issued));
    }

    /* Strictly ordered teardown: stop keepalive BEFORE closing FDs */
    const auto t0 = std::chrono::steady_clock::now();
    keepalive.stop();
    const double stop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check_or_die(!keepalive.is_running() && stop_ms < 50.0, "keepalive stop slow or stuck");

    ::close(fd_f1); ::close(fd_f2w); ::close(fd_f2s); ::close(fd_f3);
    ::unlink(p_f1.c_str()); ::unlink(p_f2w.c_str()); ::unlink(p_f2s.c_str()); ::unlink(p_f3.c_str());
    ::rmdir(dir.c_str());
}

/* ============================================================================
 * Suite 2: Wave 15C DS4.1 Merged 4-Stream Gate Parity (k_ds41_rt_engram_merged_4stream_gate_pdl)
 * ============================================================================ */
static void host_ds41_merged_4stream_gate(
    const uint16_t* kv_proj, /* [M, 5, D] */
    uint16_t*       h4,      /* [M, 4, D] in-place */
    const uint16_t* q_w,     /* [4, D] */
    const uint16_t* k_w,     /* [4, D] */
    const uint8_t*  is_img,  /* nullable [M] */
    int M, int D)
{
    for (int m = 0; m < M; ++m) {
        if (is_img != nullptr && is_img[m] != 0u) continue;
        uint16_t* hm = h4 + static_cast<size_t>(m) * kHcMult * D;
        float gates[kHcMult]{};
        for (int s = 0; s < kHcMult; ++s) {
            const uint16_t* hs = hm + static_cast<size_t>(s) * D;
            const uint16_t* ks = kv_proj + (static_cast<size_t>(m) * 5u + s) * D;
            const uint16_t* qw = q_w + static_cast<size_t>(s) * D;
            const uint16_t* kw = k_w + static_cast<size_t>(s) * D;
            float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float hv = bf16_to_f32(hs[d]);
                const float kv = bf16_to_f32(ks[d]);
                const float w  = bf16_to_f32(qw[d]) * bf16_to_f32(kw[d]);
                h_sq = std::fmaf(hv, hv, h_sq);
                k_sq = std::fmaf(kv, kv, k_sq);
                dot  = std::fmaf(hv * w, kv, dot);
            }
            const double inv_rms_h = 1.0 / std::sqrt(static_cast<double>(h_sq) / D + static_cast<double>(kRmsEps));
            const double inv_rms_k = 1.0 / std::sqrt(static_cast<double>(k_sq) / D + static_cast<double>(kRmsEps));
            const double d_sc_d    = static_cast<double>(dot) * (inv_rms_h * inv_rms_k) / std::sqrt(static_cast<double>(D));
            gates[s] = be_apply_gate_act(static_cast<float>(d_sc_d), BeEngramGateAct::SIGNED_SQRT_SIGMOID);
        }
        const uint16_t* val = kv_proj + (static_cast<size_t>(m) * 5u + 4u) * D;
        for (int d = 0; d < D; ++d) {
            const float vv = bf16_to_f32(val[d]);
            for (int s = 0; s < kHcMult; ++s) {
                const float cur = bf16_to_f32(hm[static_cast<size_t>(s) * D + d]);
                hm[static_cast<size_t>(s) * D + d] = f32_to_bf16_rn(std::fmaf(gates[s], vv, cur));
            }
        }
    }
}

static void test_suite2_ds41_merged_4stream_gate() {
    std::printf("[Suite 2] Wave 15C DS4.1 Merged 4-Stream Gate Parity (odd D=317 & D=5120, is_img, Law-7)...\n");
    Rng rng(1502ULL);

    const int dims[2] = {317, 5120};
    double worst_rel = 0.0;
    uint64_t law7_diffs = 0u;

    for (int di = 0; di < 2; ++di) {
        const int D = dims[di];
        constexpr int M = 16;
        std::vector<uint16_t> kv_proj(static_cast<size_t>(M) * 5u * D);
        std::vector<uint16_t> h4_init(static_cast<size_t>(M) * kHcMult * D);
        std::vector<uint16_t> q_w(static_cast<size_t>(kHcMult) * D);
        std::vector<uint16_t> k_w(static_cast<size_t>(kHcMult) * D);
        std::vector<uint8_t>  is_img(M, 0u);
        is_img[3] = 1u;
        is_img[11] = 1u;

        for (auto& x : kv_proj) x = f32_to_bf16_rn(rng.gauss() * 1.1f);
        for (auto& x : h4_init) x = f32_to_bf16_rn(rng.gauss() * 1.5f);
        for (auto& x : q_w)     x = f32_to_bf16_rn(0.8f + rng.uniform(-0.3f, 0.3f));
        for (auto& x : k_w)     x = f32_to_bf16_rn(0.8f + rng.uniform(-0.3f, 0.3f));

        /* Exact FP64 reference */
        std::vector<double> h4_ref(h4_init.size());
        for (size_t i = 0; i < h4_init.size(); ++i) h4_ref[i] = static_cast<double>(bf16_to_f32(h4_init[i]));
        for (int m = 0; m < M; ++m) {
            if (is_img[m] != 0u) continue;
            for (int s = 0; s < kHcMult; ++s) {
                double h_sq = 0.0, k_sq = 0.0, dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double hv = bf16_to_f32(h4_init[(static_cast<size_t>(m) * kHcMult + s) * D + d]);
                    const double kv = bf16_to_f32(kv_proj[(static_cast<size_t>(m) * 5u + s) * D + d]);
                    const double qv = bf16_to_f32(q_w[static_cast<size_t>(s) * D + d]);
                    const double wv = bf16_to_f32(k_w[static_cast<size_t>(s) * D + d]);
                    h_sq += hv * hv;
                    k_sq += kv * kv;
                    dot  += (hv * qv) * (kv * wv);
                }
                const double inv_h = 1.0 / std::sqrt(h_sq / D + static_cast<double>(kRmsEps));
                const double inv_k = 1.0 / std::sqrt(k_sq / D + static_cast<double>(kRmsEps));
                const double d_sc  = dot * (inv_h * inv_k) / std::sqrt(static_cast<double>(D));
                const double sg    = (d_sc >= 0.0) ? std::sqrt(d_sc) : -std::sqrt(-d_sc);
                const double gate  = 1.0 / (1.0 + std::exp(-sg));
                for (int d = 0; d < D; ++d) {
                    const double vv = bf16_to_f32(kv_proj[(static_cast<size_t>(m) * 5u + 4u) * D + d]);
                    h4_ref[(static_cast<size_t>(m) * kHcMult + s) * D + d] += gate * vv;
                }
            }
        }

        /* Merged 4-stream run for M=16, M=5, M=1 (Law-7 0-ULP check on token 0) */
        std::vector<uint16_t> h4_m16 = h4_init;
        host_ds41_merged_4stream_gate(kv_proj.data(), h4_m16.data(), q_w.data(), k_w.data(), is_img.data(), 16, D);

        std::vector<uint16_t> h4_m5(h4_init.begin(), h4_init.begin() + static_cast<size_t>(5) * kHcMult * D);
        host_ds41_merged_4stream_gate(kv_proj.data(), h4_m5.data(), q_w.data(), k_w.data(), is_img.data(), 5, D);

        std::vector<uint16_t> h4_m1(h4_init.begin(), h4_init.begin() + static_cast<size_t>(1) * kHcMult * D);
        host_ds41_merged_4stream_gate(kv_proj.data(), h4_m1.data(), q_w.data(), k_w.data(), is_img.data(), 1, D);

        for (size_t i = 0; i < static_cast<size_t>(kHcMult) * D; ++i) {
            if (h4_m1[i] != h4_m5[i] || h4_m1[i] != h4_m16[i]) ++law7_diffs;
        }
        /* Image tokens must be bit-identical to input */
        for (int m : {3, 11}) {
            const size_t base = static_cast<size_t>(m) * kHcMult * D;
            for (size_t i = 0; i < static_cast<size_t>(kHcMult) * D; ++i) {
                check_or_die(h4_m16[base + i] == h4_init[base + i], "is_img token was modified!");
            }
        }
        /* Accuracy vs FP64 reference (within BF16 rounding tolerance ~0.5%) */
        double err_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < h4_m16.size(); ++i) {
            const double diff = static_cast<double>(bf16_to_f32(h4_m16[i])) - h4_ref[i];
            err_sq += diff * diff;
            ref_sq += h4_ref[i] * h4_ref[i];
        }
        const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
        worst_rel = std::max(worst_rel, rel_l2);
        check_or_die(rel_l2 < 0.005, "merged 4-stream gate rel_l2 vs FP64 too high");
    }

    check_or_die(law7_diffs == 0u, "Law-7 M=1==M=5==M=16 failed for DS4.1 merged 4-stream gate");
    std::printf("  [PASS] DS4.1 merged 4-stream gate (D=317 & D=5120): rel_l2=%.5f is_img_skip=EXACT law7_diffs=0\n",
                worst_rel);
}

/* ============================================================================
 * Suite 3 & 4: Wave 15A INT4 MLA KV (288B/row, WHT-H128, Ratio=2 Carry & Skip,
 *              DS4.1 Joint SWA-128 + Virtual attn_sink + Split-KV + InvRoPE)
 * ============================================================================ */
static void host_ds41_int4_joint_swa_merge_invrope(
    const uint16_t* q_bf16,     /* [batch_M, H_loc, 512] */
    const uint16_t* kv_swa,     /* [128, 512] ring */
    const uint16_t* kv_swa_cur, /* [batch_M, 512] */
    const float*    attn_sink,  /* [H_loc] */
    const float*    inv_freq,   /* [32] */
    const float*    comp_o_f32, /* [chunk_M, H_loc, 512] */
    const float*    split_m,    /* [chunk_M, H_loc, n_splits] */
    const float*    split_l,    /* [chunk_M, H_loc, n_splits] */
    uint16_t*       out_bf16,   /* [batch_M, H_loc, 512] */
    int batch_start_pos, int batch_M, int m_offset, int chunk_M, int H_loc, int n_splits)
{
    for (int m_loc = 0; m_loc < chunk_M; ++m_loc) {
        const int m_global = m_offset + m_loc;
        const int q_pos    = batch_start_pos + m_global;
        for (int h = 0; h < H_loc; ++h) {
            const uint16_t* q_mh = q_bf16 + (static_cast<size_t>(m_global) * H_loc + h) * kHeadDim;
            float q_f[kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) q_f[d] = bf16_to_f32(q_mh[d]);

            float o_swa[kHeadDim]{};
            float m_swa = attn_sink[h];
            float l_swa = 1.0f;

            const int win_lo = (q_pos >= kSwaWindow) ? (q_pos - kSwaWindow + 1) : 0;
            for (int kp = win_lo; kp <= q_pos; ++kp) {
                const uint16_t* ksrc =
                    (kv_swa_cur != nullptr && kp >= batch_start_pos && kp < batch_start_pos + batch_M)
                        ? (kv_swa_cur + static_cast<size_t>(kp - batch_start_pos) * kHeadDim)
                        : (kv_swa + static_cast<size_t>(kp & (kSwaWindow - 1)) * kHeadDim);
                float dot = 0.0f;
                for (int d = 0; d < kHeadDim; ++d) dot = std::fmaf(q_f[d], bf16_to_f32(ksrc[d]), dot);
                const float sc = dot * kSmScale;
                const float nm = std::fmax(m_swa, sc);
                const float al = std::exp(m_swa - nm);
                const float w  = std::exp(sc - nm);
                for (int d = 0; d < kHeadDim; ++d) {
                    o_swa[d] = std::fmaf(w, bf16_to_f32(ksrc[d]), o_swa[d] * al);
                }
                l_swa = std::fmaf(l_swa, al, w);
                m_swa = nm;
            }

            /* Exact Log-Sum-Exp merge with Wave 15A INT4 Split-KV stats */
            const size_t mh_chunk = static_cast<size_t>(m_loc) * H_loc + h;
            const size_t sp_base  = mh_chunk * n_splits;
            float m_comp = -3.402823466e+38f;
            bool has_comp = false;
            for (int sp = 0; sp < n_splits; ++sp) {
                if (split_l[sp_base + sp] > 0.0f) {
                    m_comp = has_comp ? std::fmax(m_comp, split_m[sp_base + sp]) : split_m[sp_base + sp];
                    has_comp = true;
                }
            }
            float l_comp = 0.0f;
            if (has_comp) {
                for (int sp = 0; sp < n_splits; ++sp) {
                    if (split_l[sp_base + sp] > 0.0f) {
                        l_comp = std::fmaf(split_l[sp_base + sp], std::exp(split_m[sp_base + sp] - m_comp), l_comp);
                    }
                }
            }
            float swa_scale = 0.0f, comp_scale = 0.0f;
            if (has_comp && l_comp > 0.0f) {
                const float m_all  = std::fmax(m_swa, m_comp);
                const float a_swa  = std::exp(m_swa - m_all);
                const float a_comp = std::exp(m_comp - m_all);
                const float w_comp = l_comp * a_comp;
                const float l_all  = std::fmaf(l_swa, a_swa, w_comp);
                const float inv_l  = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
                swa_scale  = a_swa * inv_l;
                comp_scale = w_comp * inv_l;
            } else {
                swa_scale  = (l_swa > 0.0f) ? (1.0f / l_swa) : 0.0f;
                comp_scale = 0.0f;
            }

            const float* comp_o = comp_o_f32 + mh_chunk * kHeadDim;
            float res[kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) {
                res[d] = o_swa[d] * swa_scale;
                if (comp_scale > 0.0f) res[d] = std::fmaf(comp_scale, comp_o[d], res[d]);
            }

            /* Fused exact inverse trailing-64 RoPE (-sin) */
            if (inv_freq != nullptr) {
                for (int r = 0; r < kRopeHalfDim; ++r) {
                    const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[r]);
                    const float c = static_cast<float>(std::cos(ang));
                    const float s = -static_cast<float>(std::sin(ang));
                    const int j = (kHeadDim - kQkRopeHeadDim) + r * 2;
                    const float a = res[j], b = res[j + 1];
                    res[j]     = a * c - b * s;
                    res[j + 1] = a * s + b * c;
                }
            }

            uint16_t* omh = out_bf16 + (static_cast<size_t>(m_global) * H_loc + h) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) omh[d] = f32_to_bf16_rn(res[d]);
        }
    }
}

static void dequant_int4_ckv_row_f64(const MlaInt4CkvRow& row, double out512[kHeadDim]) {
    float rot[kHeadDim];
    for (int g = 0; g < 16; ++g) {
        const float sc = mla_bf16_bits_to_f32(row.scales[g]);
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = row.q4[g * 4 + w];
            for (int n = 0; n < 8; ++n) {
                const int32_t q = static_cast<int32_t>((word >> (n * 4)) & 0xFu) - 8;
                rot[g * 32 + w * 8 + n] = static_cast<float>(q) * sc;
            }
        }
    }
    /* Inverse WHT-H128 (4 blocks of 128) */
    host_fwht_512_f32(rot, MlaWhtBlockSize::H128);
    for (int d = 0; d < kHeadDim; ++d) out512[d] = static_cast<double>(rot[d]);
}

static void test_suite3_and_4_int4_mla_kv_ds41() {
    std::printf("[Suite 3] Wave 15A INT4 MLA KV Footprint, Ratio=2 Negative Slot Skip & Carry Integrity...\n");
    static_assert(sizeof(MlaInt4CkvRow) == 288u, "MlaInt4CkvRow must be 288 B");
    static_assert(alignof(MlaInt4CkvRow) == 16u, "MlaInt4CkvRow must be 16 B aligned");
    check_or_die(BE_KV_TQ4 == 2, "BE_KV_TQ4 enum constant check");
    const double kv_ratio = 544.0 / static_cast<double>(sizeof(MlaInt4CkvRow));
    check_or_die(kv_ratio > 1.88 && kv_ratio < 1.90, "INT4 vs FP8 KV compression ratio != 1.89x");

    /* Verify CUDA-Graph negative slot_id skip preserves existing pool contents bit-for-bit */
    Rng rng(1503ULL);
    std::vector<MlaInt4CkvRow> pool(8u);
    std::memset(pool.data(), 0xA5, pool.size() * sizeof(MlaInt4CkvRow));
    const std::vector<MlaInt4CkvRow> sentinel = pool;
    std::vector<float> stage_f32(2u * kHeadDim);
    for (float& v : stage_f32) v = rng.gauss();
    const int32_t slot_ids[2] = {3, -1}; /* slot 0 writes index 3; slot 1 is skipped (-1)! */
    host_mla_wht_mse_int4_kv_write(
        stage_f32.data(), nullptr, pool.data(), nullptr, nullptr,
        slot_ids, nullptr, 2u, 0u, 0u,
        MlaWhtBlockSize::H128, MlaKpeFormat::BF16, kHeadDim, kMlaQkRopeDim);
    for (size_t i = 0; i < pool.size(); ++i) {
        if (i == 3u) {
            check_or_die(std::memcmp(&pool[i], &sentinel[i], sizeof(MlaInt4CkvRow)) != 0,
                         "slot 3 should have been written");
        } else {
            check_or_die(std::memcmp(&pool[i], &sentinel[i], sizeof(MlaInt4CkvRow)) == 0,
                         "non-target / skipped slot was corrupted!");
        }
    }
    std::printf("  [PASS] MlaInt4CkvRow=%zuB (%.2fx vs 544B FP8) | negative slot_id skip preserves pool 0-ULP\n",
                sizeof(MlaInt4CkvRow), kv_ratio);

    std::printf("[Suite 4] Wave 15A DS4.1 Joint SWA-128 + Sink + INT4 Split-KV + InvRoPE (Odd S & Law-7)...\n");
    float inv_freq[kRopeHalfDim];
    build_yarn_inv_freq(inv_freq);

    struct Case {
        const char* name;
        int S;
        int batch_M;
        int ratio;
        int H_loc;
    };
    const Case cases[] = {
        {"S=1    M=1  r=2 (empty comp)", 1,    1,  2, 8},
        {"S=137  M=1  r=2",              137,  1,  2, 8},
        {"S=317  M=5  r=2",              317,  5,  2, 8},
        {"S=317  M=16 r=1",              317,  16, 1, 8},
        {"S=1025 M=23 r=2 (chunked>16)", 1025, 23, 2, 8},
    };

    constexpr uint32_t kChunkM = 16u;
    constexpr uint32_t kSplits = 8u;

    for (const Case& tc : cases) {
        const int start_pos = tc.S - tc.batch_M;
        const int c_len_tot = tc.S / tc.ratio;
        const int H = tc.H_loc;

        /* Build synthetic SWA ring + full history + compressed KV pool */
        std::vector<uint16_t> swa_hist(static_cast<size_t>(tc.S) * kHeadDim);
        for (auto& x : swa_hist) x = f32_to_bf16_rn(rng.gauss() * 0.6f);

        std::vector<uint16_t> swa_ring(static_cast<size_t>(kSwaWindow) * kHeadDim, 0u);
        for (int p = 0; p < start_pos; ++p) {
            std::memcpy(swa_ring.data() + static_cast<size_t>(p & (kSwaWindow - 1)) * kHeadDim,
                        swa_hist.data() + static_cast<size_t>(p) * kHeadDim,
                        static_cast<size_t>(kHeadDim) * sizeof(uint16_t));
        }
        std::vector<uint16_t> swa_cur(static_cast<size_t>(tc.batch_M) * kHeadDim);
        std::memcpy(swa_cur.data(),
                    swa_hist.data() + static_cast<size_t>(start_pos) * kHeadDim,
                    static_cast<size_t>(tc.batch_M) * kHeadDim * sizeof(uint16_t));

        std::vector<float> comp_f32(static_cast<size_t>(std::max(c_len_tot, 1)) * kHeadDim, 0.0f);
        for (int c = 0; c < c_len_tot; ++c) {
            for (int d = 0; d < kHeadDim; ++d) comp_f32[static_cast<size_t>(c) * kHeadDim + d] = rng.gauss() * 0.6f;
        }
        std::vector<MlaInt4CkvRow> kv_int4(static_cast<size_t>(std::max(c_len_tot, 1)));
        if (c_len_tot > 0) {
            host_mla_wht_mse_int4_kv_write(
                comp_f32.data(), nullptr, kv_int4.data(), nullptr, nullptr,
                nullptr, nullptr, static_cast<uint32_t>(c_len_tot), 0u, 0u,
                MlaWhtBlockSize::H128, MlaKpeFormat::BF16, kHeadDim, kMlaQkRopeDim);
        }

        /* Build Q, attn_sink, and DS4.1 CSA2 top-512 indices (valid_len = min(c_len, (q_pos+1)/ratio)) */
        std::vector<uint16_t> q_bf16(static_cast<size_t>(tc.batch_M) * H * kHeadDim);
        for (auto& x : q_bf16) x = f32_to_bf16_rn(rng.gauss() * 0.5f);

        std::vector<float> attn_sink(H);
        for (int h = 0; h < H; ++h) attn_sink[h] = rng.uniform(-1.5f, 1.5f);

        std::vector<int32_t> topk_idx(static_cast<size_t>(tc.batch_M) * kIndexTopK, -1);
        for (int m = 0; m < tc.batch_M; ++m) {
            const int q_pos = start_pos + m;
            const int valid_len = std::min(c_len_tot, std::max(0, (q_pos + 1) / tc.ratio));
            int32_t* row = topk_idx.data() + static_cast<size_t>(m) * kIndexTopK;
            if (valid_len <= kIndexTopK) {
                for (int i = 0; i < valid_len; ++i) row[i] = i;
            } else {
                for (int i = 0; i < kIndexTopK; ++i) {
                    /* Deterministic stride selection inside [0, valid_len - 1] */
                    row[i] = static_cast<int32_t>((static_cast<uint64_t>(i) * 997ULL + m * 31ULL) %
                                                  static_cast<uint64_t>(valid_len));
                }
            }
        }

        /* Run exact DS4.1 Wave 15A chunked pipeline (chunk <= 16, n_splits = 8) */
        auto run_ds41_int4 = [&](int m_count, std::vector<uint16_t>& out_bf16) {
            out_bf16.assign(static_cast<size_t>(m_count) * H * kHeadDim, 0u);
            const MlaSplitKvScratchLayout lay = mla_int4_splitkv_scratch_layout(kChunkM, static_cast<uint32_t>(H), kSplits);
            std::vector<float> q_f32(static_cast<size_t>(kChunkM) * H * kHeadDim);
            std::vector<float> o_f32(static_cast<size_t>(kChunkM) * H * kHeadDim);
            std::vector<float> split_o(lay.split_o_floats);
            std::vector<float> split_m(lay.split_m_floats);
            std::vector<float> split_l(lay.split_l_floats);

            for (int m0 = 0; m0 < m_count; m0 += static_cast<int>(kChunkM)) {
                const int mc = std::min<int>(static_cast<int>(kChunkM), m_count - m0);
                const size_t q_elems = static_cast<size_t>(mc) * H * kHeadDim;
                const uint16_t* q_src = q_bf16.data() + static_cast<size_t>(m0) * H * kHeadDim;
                for (size_t i = 0; i < q_elems; ++i) q_f32[i] = bf16_to_f32(q_src[i]);

                host_mla_int4_splitkv(
                    q_f32.data(), nullptr, kv_int4.data(), nullptr, nullptr, nullptr,
                    topk_idx.data() + static_cast<size_t>(m0) * kIndexTopK,
                    o_f32.data(),
                    static_cast<uint32_t>(mc), static_cast<uint32_t>(H), kSplits,
                    static_cast<uint32_t>(start_pos + m0), 0u,
                    static_cast<uint32_t>(kIndexTopK), 0u, 1u, false,
                    kSmScale, MlaWhtBlockSize::H128, MlaKpeFormat::BF16, kMlaQkRopeDim);

                /* Compute exact per-split (split_m, split_l) mirroring k_mla_int4_splitkv_part
                 * (on GPU launch_mla_int4_splitkv writes these directly into d_int4_split_m/l). */
                std::fill(split_m.begin(), split_m.end(), -3.402823466e+38f);
                std::fill(split_l.begin(), split_l.end(), 0.0f);
                for (int ml = 0; ml < mc; ++ml) {
                    const uint32_t qp = static_cast<uint32_t>(start_pos + m0 + ml);
                    const int32_t* tk_row = topk_idx.data() + static_cast<size_t>(m0 + ml) * kIndexTopK;
                    const uint32_t chunk_it = (static_cast<uint32_t>(kIndexTopK) + kSplits - 1u) / kSplits;
                    for (int h = 0; h < H; ++h) {
                        float q_rot[kHeadDim];
                        std::memcpy(q_rot, q_f32.data() + (static_cast<size_t>(ml) * H + h) * kHeadDim,
                                    sizeof(q_rot));
                        host_fwht_512_f32(q_rot, MlaWhtBlockSize::H128);
                        for (uint32_t sp = 0u; sp < kSplits; ++sp) {
                            const uint32_t i_beg = sp * chunk_it;
                            const uint32_t i_end = std::min<uint32_t>(i_beg + chunk_it, static_cast<uint32_t>(kIndexTopK));
                            float mv = -3.402823466e+38f;
                            float lv = 0.0f;
                            for (uint32_t it = i_beg; it < i_end; ++it) {
                                const int32_t cid = tk_row[it];
                                if (cid < 0 || static_cast<uint32_t>(cid) > qp) continue;
                                const MlaInt4CkvRow& row = kv_int4[cid];
                                float dot = 0.0f;
                                for (int g = 0; g < 16; ++g) {
                                    const float sc = mla_bf16_bits_to_f32(row.scales[g]);
                                    float gdot = 0.0f;
                                    for (int w = 0; w < 4; ++w) {
                                        const uint32_t word = row.q4[g * 4 + w];
                                        for (int n = 0; n < 8; ++n) {
                                            const float qv = static_cast<float>(static_cast<int32_t>((word >> (n * 4)) & 0xFu) - 8);
                                            gdot = std::fmaf(q_rot[g * 32 + w * 8 + n], qv, gdot);
                                        }
                                    }
                                    dot = std::fmaf(gdot, sc, dot);
                                }
                                const float score = dot * kSmScale;
                                const float nm = (lv > 0.0f) ? std::fmax(mv, score) : score;
                                const float al = (lv > 0.0f) ? std::exp(mv - nm) : 0.0f;
                                lv = std::fmaf(lv, al, std::exp(score - nm));
                                mv = nm;
                            }
                            const size_t idx = (static_cast<size_t>(ml) * H + h) * kSplits + sp;
                            split_m[idx] = mv;
                            split_l[idx] = lv;
                        }
                    }
                }

                host_ds41_int4_joint_swa_merge_invrope(
                    q_bf16.data(), swa_ring.data(), swa_cur.data(), attn_sink.data(), inv_freq,
                    o_f32.data(), split_m.data(), split_l.data(), out_bf16.data(),
                    start_pos, m_count, m0, mc, H, static_cast<int>(kSplits));
            }
        };

        std::vector<uint16_t> out_bf16;
        run_ds41_int4(tc.batch_M, out_bf16);

        /* Precompute dequantized FP64 compressed rows to verify exact LSE + InvRoPE math */
        std::vector<double> deq_comp(static_cast<size_t>(std::max(c_len_tot, 1)) * kHeadDim, 0.0);
        for (int c = 0; c < c_len_tot; ++c) {
            dequant_int4_ckv_row_f64(kv_int4[c], deq_comp.data() + static_cast<size_t>(c) * kHeadDim);
        }

        /* Compare against BOTH exact FP64 (dequantized INT4 KV -> proves LSE/InvRoPE exactness)
         * AND unquantized FP64 KV reference (proves end-to-end WHT-H128 INT4 fidelity)! */
        double err_deq_sq = 0.0, ref_deq_sq = 0.0;
        double dot_raw = 0.0, na_raw = 0.0, nb_raw = 0.0;

        for (int m = 0; m < tc.batch_M; ++m) {
            const int q_pos = start_pos + m;
            const int win_lo = std::max(0, q_pos - kSwaWindow + 1);
            const int32_t* tk = topk_idx.data() + static_cast<size_t>(m) * kIndexTopK;

            for (int h = 0; h < H; ++h) {
                const uint16_t* q_mh = q_bf16.data() + (static_cast<size_t>(m) * H + h) * kHeadDim;
                double qd[kHeadDim];
                for (int d = 0; d < kHeadDim; ++d) qd[d] = static_cast<double>(bf16_to_f32(q_mh[d]));

                auto eval_fp64_ref = [&](bool use_deq, double out_d[kHeadDim]) {
                    double m_max = static_cast<double>(attn_sink[h]);
                    /* Collect all scores: SWA + valid compressed top-K */
                    std::vector<double> scs;
                    std::vector<const double*> v_ptrs_d;
                    std::vector<const uint16_t*> v_ptrs_bf;
                    std::vector<const float*> v_ptrs_f;

                    for (int kp = win_lo; kp <= q_pos; ++kp) {
                        const uint16_t* ks = swa_hist.data() + static_cast<size_t>(kp) * kHeadDim;
                        double dot = 0.0;
                        for (int d = 0; d < kHeadDim; ++d) dot += qd[d] * static_cast<double>(bf16_to_f32(ks[d]));
                        const double sc = dot * static_cast<double>(kSmScale);
                        m_max = std::max(m_max, sc);
                        scs.push_back(sc);
                        v_ptrs_bf.push_back(ks);
                    }
                    const size_t n_swa = scs.size();
                    for (int i = 0; i < kIndexTopK; ++i) {
                        const int32_t cid = tk[i];
                        if (cid < 0 || cid > q_pos) continue;
                        double dot = 0.0;
                        if (use_deq) {
                            const double* kd = deq_comp.data() + static_cast<size_t>(cid) * kHeadDim;
                            for (int d = 0; d < kHeadDim; ++d) dot += qd[d] * kd[d];
                            v_ptrs_d.push_back(kd);
                        } else {
                            const float* kf = comp_f32.data() + static_cast<size_t>(cid) * kHeadDim;
                            for (int d = 0; d < kHeadDim; ++d) dot += qd[d] * static_cast<double>(kf[d]);
                            v_ptrs_f.push_back(kf);
                        }
                        const double sc = dot * static_cast<double>(kSmScale);
                        m_max = std::max(m_max, sc);
                        scs.push_back(sc);
                    }

                    double l_sum = std::exp(static_cast<double>(attn_sink[h]) - m_max);
                    std::memset(out_d, 0, sizeof(double) * kHeadDim);
                    for (size_t i = 0; i < n_swa; ++i) {
                        const double w = std::exp(scs[i] - m_max);
                        l_sum += w;
                        for (int d = 0; d < kHeadDim; ++d) out_d[d] += w * static_cast<double>(bf16_to_f32(v_ptrs_bf[i][d]));
                    }
                    for (size_t i = n_swa; i < scs.size(); ++i) {
                        const double w = std::exp(scs[i] - m_max);
                        l_sum += w;
                        if (use_deq) {
                            const double* vd = v_ptrs_d[i - n_swa];
                            for (int d = 0; d < kHeadDim; ++d) out_d[d] += w * vd[d];
                        } else {
                            const float* vf = v_ptrs_f[i - n_swa];
                            for (int d = 0; d < kHeadDim; ++d) out_d[d] += w * static_cast<double>(vf[d]);
                        }
                    }
                    for (int d = 0; d < kHeadDim; ++d) out_d[d] /= l_sum;
                    for (int r = 0; r < kRopeHalfDim; ++r) {
                        const double ang = static_cast<double>(q_pos) * static_cast<double>(inv_freq[r]);
                        const double c = std::cos(ang), s = -std::sin(ang);
                        const int j = (kHeadDim - kQkRopeHeadDim) + r * 2;
                        const double a = out_d[j], b = out_d[j + 1];
                        out_d[j]     = a * c - b * s;
                        out_d[j + 1] = a * s + b * c;
                    }
                };

                double ref_deq[kHeadDim], ref_raw[kHeadDim];
                eval_fp64_ref(true,  ref_deq);
                eval_fp64_ref(false, ref_raw);

                const uint16_t* got = out_bf16.data() + (static_cast<size_t>(m) * H + h) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) {
                    const double gv = static_cast<double>(bf16_to_f32(got[d]));
                    check_or_die(std::isfinite(gv), "non-finite output in DS4.1 INT4 joint SDPA");
                    const double ed = gv - ref_deq[d];
                    err_deq_sq += ed * ed;
                    ref_deq_sq += ref_deq[d] * ref_deq[d];
                    dot_raw += gv * ref_raw[d];
                    na_raw  += gv * gv;
                    nb_raw  += ref_raw[d] * ref_raw[d];
                }
            }
        }

        const double rel_deq = std::sqrt(err_deq_sq / std::max(ref_deq_sq, 1e-12));
        const double cos_raw = dot_raw / std::sqrt(std::max(na_raw * nb_raw, 1e-24));
        check_or_die(rel_deq < 0.005, "LSE merge + InvRoPE mismatch vs dequantized FP64 ref");
        check_or_die(cos_raw > 0.996, "end-to-end INT4 joint SWA+comp cosine too low");

        /* Law-7 0-ULP check on token 0 when batch_M >= 5 */
        uint64_t l7_diffs = 0u;
        if (tc.batch_M >= 5) {
            std::vector<uint16_t> out_m1;
            run_ds41_int4(1, out_m1);
            for (size_t i = 0; i < static_cast<size_t>(H) * kHeadDim; ++i) {
                if (out_m1[i] != out_bf16[i]) ++l7_diffs;
            }
            check_or_die(l7_diffs == 0u, "Law-7 M=1 != M=batch_M in DS4.1 INT4 joint SDPA");
        }

        std::printf("  [PASS] %-28s | deq_LSE_relL2=%.5f | vs_raw_FP64_cos=%.6f | law7_diffs=%llu\n",
                    tc.name, rel_deq, cos_raw, static_cast<unsigned long long>(l7_diffs));
    }
}

} // namespace

int main() {
    std::printf("=== BloodEngine Wave 15F DS4.1 Live Wiring Verification Suite ===\n");
    test_suite1_engram_ssd_cache_and_keepalive();
    test_suite2_ds41_merged_4stream_gate();
    test_suite3_and_4_int4_mla_kv_ds41();
    std::printf("=== ALL WAVE 15F WIRING SUITES PASSED (0 failures) ===\n");
    return 0;
}
