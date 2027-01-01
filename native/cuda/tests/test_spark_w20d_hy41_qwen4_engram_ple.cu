/*
 * test_spark_w20d_hy41_qwen4_engram_ple.cu — Self-contained 4-Arch Zero-Spill CUDA Verification
 *                                             + Palindromic ABBA Benchmark for:
 *   1. Hy4.1 Engram Bounded Zero-Malloc BF16 LRU (`Hy41EngramLruCache`), 7 ms Rotating-LBA
 *      O_DIRECT APST Keepalive (`Hy41NvmeKeepalive`), Prefill Unique-Row Dedup + Monotonic
 *      Offset-Sorted Sliding-Window io_uring, 0-ULP Parity (`Cold-SSD == LRU-SSD == Partial-RAM
 *      == Full-VRAM == CUDA-Graph PDL`), and 0.00 MB Page-Cache Bloat.
 *   2. Hy4.1 Affine 3D MoE Prefill (`launch_hy41_affine_fp8_moe_prefill`):
 *      Single-pass Zero-Chunk FP8-E4M3 TC accuracy vs CPU FP64 exact reference across 4/6/8-bit
 *      aligned AND odd/unaligned (`M=137, 317`, `I=317`, `H=317`, `E=19`, `top_k=5`) shapes,
 *      0-ULP run-to-run determinism, and 3-probe palindromic ABBA GPU benchmark on real
 *      Hy4.1 geometry (`M=2048, E=512, top_k=16, K=1536, I=1536, H=1536`).
 *   3. Qwen4 PLE (`Q4PleTokenLruCache`, `Q4NvmeKeepalive`, `q4_ple_odirect_gather_rows`,
 *      Zero-Sync CUDA Graph PDL `k_q4_ple_hash_step_m` + `k_q4_ple_gather_affine_vram` +
 *      `k_q4_ple_apply` / `launch_q4_ple_apply_batched`): 0-ULP `SSD == LRU == VRAM == Graph`,
 *      0.00 MB Page-Cache Bloat, and live NVMe prefill dedup + LRU speedup.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "../spark/spark_hy41.cuh"
#include "../spark/spark_qwen4.cuh"

#define CHECK_CUDA(expr)                                                               \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,    \
                         cudaGetErrorString(_err), static_cast<int>(_err));            \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));       \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

/* Deterministic xorshift64* PRNG for repeatable tests */
struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        s = x;
        return x * 2685821657736338717ULL;
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }
    float next_f32(float lo, float hi) {
        const float u = static_cast<float>(next_u64() >> 40u) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

static inline uint16_t f32_to_bf16_u16(float x) {
    const __nv_bfloat16 b = __float2bfloat16_rn(x);
    uint16_t u = 0u;
    std::memcpy(&u, &b, sizeof(uint16_t));
    return u;
}

/* Count resident OS page-cache pages for [0, len) of `fd` via mincore() on Linux. */
static size_t count_resident_pages(int fd, size_t len) {
#if defined(__linux__)
    if (fd < 0 || len == 0u) return 0u;
    const size_t pgsz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* p = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return 0u;
    const size_t np = (len + pgsz - 1u) / pgsz;
    std::vector<unsigned char> vec(np, 0u);
    size_t res = 0u;
    if (mincore(p, len, vec.data()) == 0) {
        for (unsigned char v : vec) if (v & 1u) ++res;
    }
    munmap(p, len);
    return res;
#else
    (void)fd; (void)len;
    return 0u;
#endif
}

static void drop_file_page_cache(const std::string& path) {
#if defined(__linux__)
    int fd = open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void)fsync(fd);
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
#else
    (void)path;
#endif
}

/* Create a clean temp file with deterministic bytes, fsync + drop from page cache. */
static bool write_temp_file_and_drop(const std::string& path, const void* data, size_t nbytes) {
    int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) return false;
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    size_t done = 0u;
    while (done < nbytes) {
        const ssize_t w = write(fd, ptr + done, nbytes - done);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            close(fd);
            return false;
        }
        done += static_cast<size_t>(w);
    }
    (void)fsync(fd);
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    return true;
}

static double median_of(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n & 1u) ? vals[n / 2u] : 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
}

/* ============================================================================
 * TEST 1: Hy4.1 Engram Bounded Zero-Malloc BF16 LRU Cache (`Hy41EngramLruCache`)
 * ============================================================================ */
static void test_hy41_engram_lru() {
    using namespace bloodengine::spark::hy41;
    std::printf("[Test 1] Hy4.1 Engram Bounded Zero-Malloc BF16 LRU Cache...\n");

    Hy41EngramLruCache lru;
    /* Advisory bypass on 0 and tiny budget */
    lru.configure_bytes(0u);
    CHECK_TRUE(!lru.enabled && lru.capacity == 0u && lru.total_slab_bytes == 0u,
               "LRU 0 budget must enter advisory bypass");
    lru.configure_bytes(128u);
    CHECK_TRUE(!lru.enabled && lru.capacity == 0u && lru.total_slab_bytes == 0u,
               "LRU tiny budget must enter advisory bypass without failing");

    /* Strict ceiling test across varied budgets */
    for (size_t budget : { size_t(1024u), size_t(8192u), size_t(65536u), size_t(1ULL << 20) }) {
        lru.configure_bytes(budget);
        CHECK_TRUE(lru.enabled && lru.capacity > 0u, "LRU should enable for budget >= 1 KiB");
        CHECK_TRUE(lru.total_slab_bytes <= budget, "LRU slab exceeded strict max_bytes ceiling!");
    }

    /* Exact O(1) eviction order + bit-exact BF16 round-trip */
    lru.configure_bytes(2048u);
    const uint32_t cap = lru.capacity;
    CHECK_TRUE(cap >= 4u && cap <= 12u, "Unexpected small-budget capacity");
    std::vector<uint16_t> row_in(kEngramHeadDim);
    std::vector<uint16_t> row_out(kEngramHeadDim);

    for (uint32_t k = 0u; k < cap; ++k) {
        for (uint32_t d = 0u; d < kEngramHeadDim; ++d) {
            row_in[d] = static_cast<uint16_t>(0x3C00u + ((k * 37u + d) & 0x03FFu));
        }
        lru.put(1000u + k, row_in.data());
    }
    CHECK_TRUE(lru.occupancy == cap && lru.evictions == 0u, "Fill to exact capacity without evictions");

    /* Touch key 1000 (oldest) -> makes 1001 the new LRU tail! */
    CHECK_TRUE(lru.get(1000u, row_out.data()), "Touch oldest key 1000 must hit");
    for (uint32_t d = 0u; d < kEngramHeadDim; ++d) {
        const uint16_t exp = static_cast<uint16_t>(0x3C00u + (d & 0x03FFu));
        CHECK_TRUE(row_out[d] == exp, "Bit-exact BF16 mismatch on LRU hit");
    }

    /* Insert one new key -> must evict 1001, NOT 1000 */
    std::fill(row_in.begin(), row_in.end(), static_cast<uint16_t>(0x4123u));
    lru.put(9999u, row_in.data());
    CHECK_TRUE(lru.evictions == 1u && lru.occupancy == cap, "Exactly 1 eviction expected");
    CHECK_TRUE(!lru.get(1001u, row_out.data()), "LRU tail 1001 must have been evicted");
    CHECK_TRUE(lru.get(1000u, row_out.data()), "Touched key 1000 must remain resident");
    CHECK_TRUE(lru.get(9999u, row_out.data()) && row_out[0] == 0x4123u, "New key 9999 must hit");

    std::printf("  PASS Test 1 (cap=%u, slab=%zu B <= 2048 B, hits=%llu, evictions=%llu)\n",
                cap, lru.total_slab_bytes,
                static_cast<unsigned long long>(lru.hits),
                static_cast<unsigned long long>(lru.evictions));
}

/* ============================================================================
 * TEST 2: Hy4.1 7 ms Rotating-LBA O_DIRECT NVMe APST Keepalive
 * ============================================================================ */
static void test_hy41_nvme_keepalive() {
    using namespace bloodengine::spark::hy41;
    std::printf("[Test 2] Hy4.1 7 ms Rotating-LBA O_DIRECT NVMe Keepalive...\n");

    const std::string path = "/tmp/be_w20d_hy41_ka_" + std::to_string(getpid()) + ".bin";
    const size_t fsz = 4ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> zeros(fsz, 0xA5u);
    CHECK_TRUE(write_temp_file_and_drop(path, zeros.data(), fsz), "Failed to create temp keepalive file");

    int fd = -1;
    bool is_dio = false;
#if defined(__linux__) && defined(O_DIRECT)
    fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        void* p = nullptr;
        if (posix_memalign(&p, 4096u, 4096u) == 0 && p) {
            if (pread(fd, p, 4096u, 0) == 4096) is_dio = true;
            free(p);
        }
        if (!is_dio) { close(fd); fd = -1; }
    }
#endif
    if (fd < 0) fd = open(path.c_str(), O_RDONLY);
    CHECK_TRUE(fd >= 0, "Failed to open keepalive file");

    const size_t pg_before = count_resident_pages(fd, fsz);
    Hy41NvmeKeepalive ka;
    CHECK_TRUE(ka.start_fd(fd, is_dio, 4096u, fsz, 7u), "Keepalive start_fd failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(45));
    const uint64_t pings = ka.pings_issued.load();
    const uint64_t errs  = ka.ping_errors.load();
    const uint64_t lba   = ka.last_lba_off.load();
    ka.stop();

    const size_t pg_after = count_resident_pages(fd, fsz);
    close(fd);
    unlink(path.c_str());

    CHECK_TRUE(pings >= 2ULL, "Expected >= 2 keepalive pings in 45 ms at 7 ms interval");
    CHECK_TRUE(errs == 0ULL, "Expected 0 keepalive ping errors");
    CHECK_TRUE(lba > 0ULL, "Expected rotating LBA offset > 0");
    CHECK_TRUE(pg_after <= pg_before, "Keepalive must cause 0.00 MB page-cache growth!");

    std::printf("  PASS Test 2 (O_DIRECT=%d, pings=%llu, errors=%llu, last_lba=%llu B, page_cache_delta=%zu pages)\n",
                is_dio ? 1 : 0,
                static_cast<unsigned long long>(pings),
                static_cast<unsigned long long>(errs),
                static_cast<unsigned long long>(lba),
                (pg_after > pg_before) ? (pg_after - pg_before) : 0u);
}

/* ============================================================================
 * TEST 3: Hy4.1 Engram 0-ULP Parity (Cold-SSD == LRU-SSD == Partial-RAM == Full-VRAM == Graph PDL)
 *         + Prefill Unique-Row Dedup + Sliding-Window io_uring
 * ============================================================================ */
static void test_hy41_engram_e2e_parity_and_speedup() {
    using namespace bloodengine::spark::hy41;
    std::printf("[Test 3] Hy4.1 Engram 0-ULP (SSD == LRU == Partial-RAM == Full-VRAM == Graph PDL)...\n");

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    constexpr uint32_t kNumSlots   = 4u;
    constexpr uint32_t kTableRows  = 4096u;
    constexpr uint32_t kHiddenD    = 256u;
    const size_t shard_bytes = static_cast<size_t>(kTableRows) * kEngramRowBytes; /* 768 KiB each */

    Rng64 rng(0x20D00001ULL);
    std::string paths[kNumSlots];
    std::vector<uint16_t> h_tables[kNumSlots];
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        paths[s] = "/tmp/be_w20d_hy41_eng_s" + std::to_string(s) + "_" + std::to_string(getpid()) + ".bin";
        h_tables[s].resize(static_cast<size_t>(kTableRows) * kEngramHeadDim);
        for (size_t i = 0u; i < h_tables[s].size(); ++i) {
            h_tables[s][i] = f32_to_bf16_u16(rng.next_f32(-1.5f, 1.5f));
        }
        CHECK_TRUE(write_temp_file_and_drop(paths[s], h_tables[s].data(), shard_bytes),
                   "Failed to write synthetic Hy4.1 Engram shard");
    }

    /* GPU shared Engram projection / norm weights for full PDL pipeline check */
    std::vector<float> h_hnorm(kEngramDim), h_pre_g(4u * kHiddenD), h_nk(4u * kHiddenD),
                       h_nq(4u * kHiddenD), h_phc(4u), h_vb(kHiddenD), h_kb(kHiddenD);
    for (float& x : h_hnorm) x = rng.next_f32(0.5f, 1.5f);
    for (float& x : h_pre_g) x = rng.next_f32(0.5f, 1.5f);
    for (float& x : h_nk)    x = rng.next_f32(0.5f, 1.5f);
    for (float& x : h_nq)    x = rng.next_f32(0.5f, 1.5f);
    for (float& x : h_phc)   x = rng.next_f32(0.2f, 0.8f);
    for (float& x : h_vb)    x = rng.next_f32(-0.1f, 0.1f);
    for (float& x : h_kb)    x = rng.next_f32(-0.1f, 0.1f);

    float *d_hnorm = nullptr, *d_pre_g = nullptr, *d_nk = nullptr, *d_nq = nullptr,
          *d_phc = nullptr, *d_vb = nullptr, *d_kb = nullptr;
    CHECK_CUDA(cudaMalloc(&d_hnorm, h_hnorm.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pre_g, h_pre_g.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_nk,    h_nk.size()    * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_nq,    h_nq.size()    * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_phc,   h_phc.size()   * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_vb,    h_vb.size()    * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kb,    h_kb.size()    * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_hnorm, h_hnorm.data(), h_hnorm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pre_g, h_pre_g.data(), h_pre_g.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nk,    h_nk.data(),    h_nk.size()    * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nq,    h_nq.data(),    h_nq.size()    * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_phc,   h_phc.data(),   h_phc.size()   * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vb,    h_vb.data(),    h_vb.size()    * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kb,    h_kb.data(),    h_kb.size()    * sizeof(float), cudaMemcpyHostToDevice));

    /* Test across odd & large prompt shapes: M = 1, 137, 317, 1025, 2048 */
    const uint32_t test_Ms[] = { 1u, 137u, 317u, 1025u, 2048u };
    const uint32_t max_M = 2048u;

    uint32_t*      d_rids   = nullptr;
    __nv_bfloat16* d_raw    = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_vk     = nullptr;
    __nv_bfloat16* d_val    = nullptr;
    __nv_bfloat16* d_keys   = nullptr;
    __nv_bfloat16* d_hc_in  = nullptr;
    __nv_bfloat16* d_hc_out = nullptr;
    uint8_t*       d_valid  = nullptr;

    CHECK_CUDA(cudaMalloc(&d_rids,   static_cast<size_t>(max_M) * kEngramHeads * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_raw,    static_cast<size_t>(max_M) * kEngramDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_normed, static_cast<size_t>(max_M) * kEngramDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vk,     static_cast<size_t>(max_M) * 5u * kHiddenD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_val,    static_cast<size_t>(max_M) * kHiddenD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_keys,   static_cast<size_t>(max_M) * 4u * kHiddenD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_hc_in,  static_cast<size_t>(max_M) * 4u * kHiddenD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_hc_out, static_cast<size_t>(max_M) * 4u * kHiddenD * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_valid,  static_cast<size_t>(max_M) * sizeof(uint8_t)));

    std::vector<uint16_t> h_hc_in(static_cast<size_t>(max_M) * 4u * kHiddenD);
    for (uint16_t& x : h_hc_in) x = f32_to_bf16_u16(rng.next_f32(-1.0f, 1.0f));
    CHECK_CUDA(cudaMemcpy(d_hc_in, h_hc_in.data(), h_hc_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    std::vector<uint8_t> h_valid(max_M, 1u);
    h_valid[0] = 0u; /* also exercise masked token 0 */
    CHECK_CUDA(cudaMemcpy(d_valid, h_valid.data(), max_M, cudaMemcpyHostToDevice));

    /* Setup 4 shard readers in 3 configurations:
     *   mode 0 = Cold SSD (LRU=0, mask=0xF)
     *   mode 1 = LRU SSD  (LRU=4MB/slot, mask=0xF)
     *   mode 2 = Partial-RAM (slots 0,1 in VRAM, slots 2,3 on SSD -> mask=0xC)
     *   mode 3 = Full-VRAM (all 4 slots in VRAM -> mask=0x0) */
    Hy41EngramShardReader r_cold[kNumSlots], r_lru[kNumSlots], r_part[kNumSlots], r_vram[kNumSlots];
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        CHECK_TRUE(r_cold[s].open(paths[s]), "open cold reader");
        r_cold[s].reconfigure_lru_bytes(0u);
        CHECK_TRUE(r_lru[s].open(paths[s]), "open lru reader");
        r_lru[s].reconfigure_lru_bytes(4ULL << 20);
        CHECK_TRUE(r_part[s].open(paths[s]), "open partial-ram reader");
        r_part[s].reconfigure_lru_bytes(4ULL << 20);
        if (s < 2u) CHECK_TRUE(r_part[s].load_to_vram(stream), "load partial-ram slot to VRAM");
        CHECK_TRUE(r_vram[s].open(paths[s]), "open full-vram reader");
        CHECK_TRUE(r_vram[s].load_to_vram(stream), "load full-vram slot to VRAM");
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    uint32_t part_mask = 0u, vram_mask = 0u;
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        if (r_part[s].d_vram == nullptr) part_mask |= (1u << s);
        if (r_vram[s].d_vram == nullptr) vram_mask |= (1u << s);
    }
    CHECK_TRUE(part_mask == 0xCu && vram_mask == 0x0u, "Partial-RAM / Full-VRAM ssd_engram_mask mismatch");

    auto run_4slots_pipeline = [&](Hy41EngramShardReader readers[kNumSlots],
                                   const std::vector<uint32_t>& rids, uint32_t M,
                                   std::vector<uint16_t>& out_hc, bool use_graph) {
        std::vector<uint16_t> h_raw(static_cast<size_t>(M) * kEngramDim);
        CHECK_CUDA(cudaMemcpyAsync(d_hc_out, d_hc_in, static_cast<size_t>(M) * 4u * kHiddenD * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
        for (uint32_t s = 0u; s < kNumSlots; ++s) {
            if (readers[s].d_vram != nullptr) {
                CHECK_CUDA(cudaMemcpyAsync(d_rids, rids.data(), rids.size() * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, stream));
                if (use_graph) {
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t ex = nullptr;
                    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    launch_hy41_engram_vram_gather_norm_bf16(
                        readers[s].d_vram, d_rids, d_hnorm, d_normed, M, readers[s].total_rows, stream, true);
                    CHECK_CUDA(cudaMemcpyAsync(d_vk, d_normed,
                                               static_cast<size_t>(M) * 5u * kHiddenD * sizeof(__nv_bfloat16),
                                               cudaMemcpyDeviceToDevice, stream));
                    launch_hy41_split_engram_vk_bf16(d_vk, d_vb, d_kb, d_kb, d_kb, d_kb,
                                                     d_val, d_keys, M, kHiddenD, stream, true);
                    launch_hy41_engram_gate_add_4stream_bf16(
                        d_val, d_keys, d_hc_out, d_pre_g, d_nk, d_nq, d_phc, d_valid, d_hc_out,
                        M, kHiddenD, stream, true);
                    CHECK_CUDA(cudaStreamEndCapture(stream, &gr));
                    CHECK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
                    CHECK_CUDA(cudaGraphLaunch(ex, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    CHECK_CUDA(cudaGraphExecDestroy(ex));
                    CHECK_CUDA(cudaGraphDestroy(gr));
                } else {
                    launch_hy41_engram_vram_gather_norm_bf16(
                        readers[s].d_vram, d_rids, d_hnorm, d_normed, M, readers[s].total_rows, stream, true);
                    CHECK_CUDA(cudaMemcpyAsync(d_vk, d_normed,
                                               static_cast<size_t>(M) * 5u * kHiddenD * sizeof(__nv_bfloat16),
                                               cudaMemcpyDeviceToDevice, stream));
                    launch_hy41_split_engram_vk_bf16(d_vk, d_vb, d_kb, d_kb, d_kb, d_kb,
                                                     d_val, d_keys, M, kHiddenD, stream, true);
                    launch_hy41_engram_gate_add_4stream_bf16(
                        d_val, d_keys, d_hc_out, d_pre_g, d_nk, d_nq, d_phc, d_valid, d_hc_out,
                        M, kHiddenD, stream, true);
                }
            } else {
                CHECK_TRUE(readers[s].read_rows_bf16(rids.data(), rids.size(), h_raw.data()),
                           "Hy41EngramShardReader::read_rows_bf16 failed");
                CHECK_CUDA(cudaMemcpyAsync(d_raw, h_raw.data(), h_raw.size() * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream));
                launch_hy41_engram_per_head_norm_bf16(d_raw, d_hnorm, d_normed, M, stream, true);
                CHECK_CUDA(cudaMemcpyAsync(d_vk, d_normed,
                                           static_cast<size_t>(M) * 5u * kHiddenD * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream));
                launch_hy41_split_engram_vk_bf16(d_vk, d_vb, d_kb, d_kb, d_kb, d_kb,
                                                 d_val, d_keys, M, kHiddenD, stream, true);
                launch_hy41_engram_gate_add_4stream_bf16(
                    d_val, d_keys, d_hc_out, d_pre_g, d_nk, d_nq, d_phc, d_valid, d_hc_out,
                    M, kHiddenD, stream, true);
            }
        }
        out_hc.resize(static_cast<size_t>(M) * 4u * kHiddenD);
        CHECK_CUDA(cudaMemcpyAsync(out_hc.data(), d_hc_out, out_hc.size() * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    };

    double cold_ms_2048 = 0.0, lru_ms_2048 = 0.0;
    uint64_t dedup_hits_2048 = 0ULL;
    for (uint32_t M : test_Ms) {
        /* Skewed repeated N-gram distribution (~256 hot rows out of 4096 -> ~75% dedup on M=2048!) */
        std::vector<uint32_t> rids(static_cast<size_t>(M) * kEngramHeads);
        for (size_t i = 0u; i < rids.size(); ++i) {
            rids[i] = ((rng.next_u32() & 3u) == 0u) ? (rng.next_u32() % kTableRows) : (rng.next_u32() % 256u);
        }

        std::vector<uint16_t> out_cold, out_lru, out_part, out_vram, out_graph;
        run_4slots_pipeline(r_cold, rids, M, out_cold, false);
        run_4slots_pipeline(r_lru,  rids, M, out_lru,  false); /* populates LRU */
        run_4slots_pipeline(r_lru,  rids, M, out_lru,  false); /* 100% warm LRU hits */
        run_4slots_pipeline(r_part, rids, M, out_part, false);
        run_4slots_pipeline(r_vram, rids, M, out_vram, false);
        run_4slots_pipeline(r_vram, rids, M, out_graph, true);

        CHECK_TRUE(std::memcmp(out_cold.data(), out_lru.data(),   out_cold.size() * sizeof(uint16_t)) == 0,
                   "0-ULP mismatch: Cold-SSD vs LRU-SSD");
        CHECK_TRUE(std::memcmp(out_cold.data(), out_part.data(),  out_cold.size() * sizeof(uint16_t)) == 0,
                   "0-ULP mismatch: Cold-SSD vs Partial-RAM (mask=0xC)");
        CHECK_TRUE(std::memcmp(out_cold.data(), out_vram.data(),  out_cold.size() * sizeof(uint16_t)) == 0,
                   "0-ULP mismatch: Cold-SSD vs Full-VRAM (mask=0x0)");
        CHECK_TRUE(std::memcmp(out_cold.data(), out_graph.data(), out_cold.size() * sizeof(uint16_t)) == 0,
                   "0-ULP mismatch: Full-VRAM eager vs CUDA Graph PDL");

        if (M == 2048u) {
            std::vector<uint16_t> tmp(rids.size() * kEngramHeadDim);
            dedup_hits_2048 = r_cold[0].dedup_hits;
            std::vector<double> t_cold, t_lru;
            for (int rep = 0; rep < 3; ++rep) {
                drop_file_page_cache(paths[0]);
                const auto t0 = std::chrono::steady_clock::now();
                CHECK_TRUE(r_cold[0].read_rows_bf16(rids.data(), rids.size(), tmp.data()), "bench cold");
                const auto t1 = std::chrono::steady_clock::now();
                CHECK_TRUE(r_lru[0].read_rows_bf16(rids.data(), rids.size(), tmp.data()), "bench lru");
                const auto t2 = std::chrono::steady_clock::now();
                t_cold.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                t_lru.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }
            cold_ms_2048 = median_of(t_cold);
            lru_ms_2048  = median_of(t_lru);
        }
    }

    CHECK_TRUE(dedup_hits_2048 > 0ULL, "Prefill dedup must eliminate duplicate row reads on M=2048");
    CHECK_TRUE(r_lru[0].lru_hits > 0ULL, "LRU cache must serve warm hits");

    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        r_cold[s].close(); r_lru[s].close(); r_part[s].close(); r_vram[s].close();
        unlink(paths[s].c_str());
    }
    cudaFree(d_hnorm); cudaFree(d_pre_g); cudaFree(d_nk); cudaFree(d_nq);
    cudaFree(d_phc);   cudaFree(d_vb);    cudaFree(d_kb);
    cudaFree(d_rids);  cudaFree(d_raw);   cudaFree(d_normed); cudaFree(d_vk);
    cudaFree(d_val);   cudaFree(d_keys);  cudaFree(d_hc_in);  cudaFree(d_hc_out); cudaFree(d_valid);
    cudaStreamDestroy(stream);

    std::printf("  PASS Test 3 (0-ULP across M={1,137,317,1025,2048}, SSD==LRU==PartialRAM==FullVRAM==GraphPDL; "
                "M=2048 dedup_saved=%llu, cold_ssd=%.3f ms -> warm_lru=%.3f ms, %.1fx speedup)\n",
                static_cast<unsigned long long>(dedup_hits_2048),
                cold_ms_2048, lru_ms_2048, (lru_ms_2048 > 0.0) ? (cold_ms_2048 / lru_ms_2048) : 0.0);
}

/* ============================================================================
 * TEST 4: Hy4.1 Affine 3D MoE Prefill (FP8-E4M3 TC) vs CPU FP64 Exact Reference
 *         + Odd/Unaligned Shapes + 0-ULP Determinism + Real Hy4.1 ABBA Benchmark
 * ============================================================================ */
struct HostAffineProj {
    uint32_t E = 0u, N = 0u, K = 0u, bits = 4u, gs = 64u, wpr = 0u, gpr = 0u;
    std::vector<uint32_t>      w;
    std::vector<__nv_bfloat16> s;
    std::vector<__nv_bfloat16> b;
    uint32_t*      d_w = nullptr;
    __nv_bfloat16* d_s = nullptr;
    __nv_bfloat16* d_b = nullptr;

    void init_random(uint32_t E_, uint32_t N_, uint32_t K_, uint32_t bits_, uint32_t gs_, Rng64& rng) {
        free_gpu();
        E = E_; N = N_; K = K_; bits = bits_; gs = gs_;
        wpr = (K * bits + 31u) >> 5u;
        gpr = (K + gs - 1u) / gs;
        w.assign(static_cast<size_t>(E) * N * wpr, 0u);
        s.resize(static_cast<size_t>(E) * N * gpr);
        b.resize(static_cast<size_t>(E) * N * gpr);

        const uint32_t qmask = (1u << bits) - 1u;
        const float qmax_f = static_cast<float>(qmask);
        const float sc_hi = 0.25f / qmax_f;
        for (size_t i = 0u; i < s.size(); ++i) {
            const float sc = rng.next_f32(0.05f * sc_hi, sc_hi);
            const float bi = -0.5f * qmax_f * sc + rng.next_f32(-0.02f, 0.02f);
            s[i] = __float2bfloat16_rn(sc);
            b[i] = __float2bfloat16_rn(bi);
        }
        for (uint32_t e = 0u; e < E; ++e) {
            for (uint32_t n = 0u; n < N; ++n) {
                uint32_t* wp = w.data() + (static_cast<size_t>(e) * N + n) * wpr;
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint32_t q = rng.next_u32() & qmask;
                    const uint32_t bit = k * bits;
                    const uint32_t wi  = bit >> 5u;
                    const uint32_t sh  = bit & 31u;
                    wp[wi] |= (q << sh);
                    if (sh + bits > 32u) wp[wi + 1u] |= (q >> (32u - sh));
                }
            }
        }
        CHECK_CUDA(cudaMalloc(&d_w, w.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_s, s.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_b, b.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_w, w.data(), w.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s, s.data(), s.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, b.data(), b.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    bloodengine::spark::hy41::Hy41AffineProjDesc desc() const {
        bloodengine::spark::hy41::Hy41AffineProjDesc d{};
        d.d_w = d_w; d.d_s = d_s; d.d_b = d_b;
        d.E = E; d.N = N; d.K = K; d.bits = bits; d.gs = gs; d.wpr = wpr;
        d.row_offset = 0u; d.stride_n = N;
        return d;
    }

    double dequant(uint32_t e, uint32_t n, uint32_t k) const {
        const size_t row = static_cast<size_t>(e) * N + n;
        const uint32_t* wp = w.data() + row * wpr;
        const uint32_t bit = k * bits;
        const uint32_t wi  = bit >> 5u;
        const uint32_t sh  = bit & 31u;
        uint32_t q = wp[wi] >> sh;
        if (sh + bits > 32u) q |= wp[wi + 1u] << (32u - sh);
        q &= (1u << bits) - 1u;
        const uint32_t g = k / gs;
        const double sc = static_cast<double>(__bfloat162float(s[row * gpr + g]));
        const double bi = static_cast<double>(__bfloat162float(b[row * gpr + g]));
        return static_cast<double>(q) * sc + bi;
    }

    void free_gpu() {
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        if (d_s) { cudaFree(d_s); d_s = nullptr; }
        if (d_b) { cudaFree(d_b); d_b = nullptr; }
    }
    ~HostAffineProj() { free_gpu(); }
};

static void verify_affine_moe_case(
    const char* label,
    uint32_t M, uint32_t E, uint32_t top_k,
    uint32_t K, uint32_t I, uint32_t H,
    uint32_t bits_gu, uint32_t bits_dn, uint32_t gs,
    cudaStream_t stream)
{
    using namespace bloodengine::spark::hy41;
    Rng64 rng(0x41410000ULL ^ (M * 17u + I * 31u + bits_gu * 7u));

    HostAffineProj gate, up, down;
    gate.init_random(E, I, K, bits_gu, gs, rng);
    up.init_random(E, I, K, bits_gu, gs, rng);
    down.init_random(E, H, I, bits_dn, gs, rng);

    std::vector<float> h_x(static_cast<size_t>(M) * K);
    for (float& x : h_x) x = rng.next_f32(-1.5f, 1.5f);

    std::vector<int32_t> h_ids(static_cast<size_t>(M) * top_k);
    std::vector<float>   h_wt(static_cast<size_t>(M) * top_k);
    for (uint32_t m = 0u; m < M; ++m) {
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            h_ids[static_cast<size_t>(m) * top_k + k] = static_cast<int32_t>((m * 7u + k * 3u + (rng.next_u32() % E)) % E);
            const float w = rng.next_f32(0.1f, 1.0f);
            h_wt[static_cast<size_t>(m) * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0u; k < top_k; ++k) h_wt[static_cast<size_t>(m) * top_k + k] /= wsum;
    }

    /* CPU FP64 Exact Reference (clamped SwiGLU limit=10.0) */
    const double clamp_lim = 10.0;
    std::vector<double> ref_y(static_cast<size_t>(M) * H, 0.0);
    std::vector<double> act(I);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = h_x.data() + static_cast<size_t>(m) * K;
        for (uint32_t tk = 0u; tk < top_k; ++tk) {
            const uint32_t e = static_cast<uint32_t>(h_ids[static_cast<size_t>(m) * top_k + tk]);
            const double   w = static_cast<double>(h_wt[static_cast<size_t>(m) * top_k + tk]);
            for (uint32_t i = 0u; i < I; ++i) {
                double ag = 0.0, au = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    const double xv = static_cast<double>(xm[k]);
                    ag += xv * gate.dequant(e, i, k);
                    au += xv * up.dequant(e, i, k);
                }
                const double g_c = std::min(clamp_lim, std::max(-clamp_lim, ag));
                const double u_c = std::min(clamp_lim, std::max(-clamp_lim, au));
                const double silu = g_c / (1.0 + std::exp(-g_c));
                act[i] = silu * u_c;
            }
            for (uint32_t h = 0u; h < H; ++h) {
                double acc = 0.0;
                for (uint32_t i = 0u; i < I; ++i) acc += act[i] * down.dequant(e, h, i);
                ref_y[static_cast<size_t>(m) * H + h] += w * acc;
            }
        }
    }

    float*   d_x   = nullptr;
    int32_t* d_ids = nullptr;
    float*   d_wt  = nullptr;
    float*   d_y   = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,   h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wt,  h_wt.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y,   static_cast<size_t>(M) * H * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * sizeof(float),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wt,  h_wt.data(),  h_wt.size() * sizeof(float),  cudaMemcpyHostToDevice));

    Hy41AffineFp8MoeScratch sc;
    const uint32_t nl = launch_hy41_affine_fp8_moe_prefill(
        gate.desc(), up.desc(), down.desc(),
        d_x, d_ids, d_wt, d_y, sc,
        M, E, top_k, 10.0f, nullptr, stream, true);
    CHECK_TRUE(nl > 0u, "launch_hy41_affine_fp8_moe_prefill returned 0 launches");
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<float> got0(static_cast<size_t>(M) * H);
    CHECK_CUDA(cudaMemcpy(got0.data(), d_y, got0.size() * sizeof(float), cudaMemcpyDeviceToHost));

    /* Verify 0-ULP bit-identical parity when using precomputed per-row max(|w|) [E, N] */
    float *d_ga = nullptr, *d_ua = nullptr, *d_da = nullptr, *d_em = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ga, static_cast<size_t>(E) * I * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ua, static_cast<size_t>(E) * I * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_da, static_cast<size_t>(E) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_em, static_cast<size_t>(E) * sizeof(float)));
    (void)hy41_launch_pdl(stream, dim3(E), dim3(256u), 0u, true, k_hy41_affine_precompute_row_amax, gate.desc(), d_ga, static_cast<float*>(nullptr));
    (void)hy41_launch_pdl(stream, dim3(E), dim3(256u), 0u, true, k_hy41_affine_precompute_row_amax, up.desc(),   d_ua, static_cast<float*>(nullptr));
    (void)hy41_launch_pdl(stream, dim3(E), dim3(256u), 0u, true, k_hy41_affine_precompute_row_amax, down.desc(), d_da, d_em);
    Hy41AffineProjDesc gd = gate.desc(); gd.d_row_amax = d_ga;
    Hy41AffineProjDesc ud = up.desc();   ud.d_row_amax = d_ua;
    Hy41AffineProjDesc dd = down.desc(); dd.d_row_amax = d_da;

    /* Run 4 more times (with precomputed d_row_amax) and verify 0-ULP bit-identical determinism! */
    std::vector<float> gotN(got0.size());
    for (int rep = 0; rep < 4; ++rep) {
        (void)launch_hy41_affine_fp8_moe_prefill(
            gd, ud, dd,
            d_x, d_ids, d_wt, d_y, sc,
            M, E, top_k, 10.0f, d_em, stream, true);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(gotN.data(), d_y, gotN.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_TRUE(std::memcmp(got0.data(), gotN.data(), got0.size() * sizeof(float)) == 0,
                   "0-ULP determinism / precomputed d_row_amax parity violated in Hy41 Affine FP8 MoE!");
    }
    cudaFree(d_ga); cudaFree(d_ua); cudaFree(d_da); cudaFree(d_em);

    double dot = 0.0, n_ref = 0.0, n_got = 0.0, max_abs = 0.0;
    for (size_t i = 0u; i < ref_y.size(); ++i) {
        const double r = ref_y[i];
        const double g = static_cast<double>(got0[i]);
        CHECK_TRUE(std::isfinite(g), "Non-finite output in Hy41 Affine FP8 MoE");
        dot   += r * g;
        n_ref += r * r;
        n_got += g * g;
        max_abs = std::max(max_abs, std::abs(r - g));
    }
    const double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-12);
    CHECK_TRUE(cos_sim >= 0.995, "Cosine similarity vs CPU FP64 exact reference below 0.995!");

    std::printf("  PASS %-24s (M=%u,E=%u,k=%u,K=%u,I=%u,H=%u,%ub/%ub: cos=%.6f, max_abs=%.4f, 0-ULP det=PASS, launches=%u)\n",
                label, M, E, top_k, K, I, H, bits_gu, bits_dn, cos_sim, max_abs, nl);

    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wt); cudaFree(d_y);
}

static void test_hy41_affine_moe_prefill() {
    using namespace bloodengine::spark::hy41;
    std::printf("[Test 4] Hy4.1 Affine 3D MoE FP8-E4M3 TC Prefill vs CPU FP64 + Odd Shapes + ABBA Bench...\n");

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    verify_affine_moe_case("aligned_4b",   32u,  16u, 4u, 256u, 256u, 256u, 4u, 4u, 64u, stream);
    verify_affine_moe_case("aligned_6b",   32u,  16u, 4u, 256u, 256u, 256u, 6u, 6u, 64u, stream);
    verify_affine_moe_case("aligned_8b",   32u,  16u, 4u, 256u, 256u, 256u, 8u, 8u, 64u, stream);
    verify_affine_moe_case("mixed_4b_6b",  48u,  16u, 4u, 256u, 256u, 256u, 4u, 6u, 64u, stream);
    verify_affine_moe_case("odd_M137_4b", 137u,  19u, 5u, 384u, 317u, 317u, 4u, 4u, 64u, stream);
    verify_affine_moe_case("odd_M317_6b", 317u,  19u, 5u, 384u, 317u, 317u, 6u, 6u, 64u, stream);

    /* Real Hy4.1 geometry 3-probe palindromic ABBA GPU benchmark:
     * M=2048, E=512, top_k=16, K=1536, I=1536, H=1536, gs=64, 4-bit (1 layer, ~2.0 GB weights).
     * Compare A = 1-pass zero-chunk (M=2048) vs B = 4-chunk (4 x 512) simulating old kDetChunk=512! */
    constexpr uint32_t BM = 2048u, BE = 512u, BK_TOP = 16u, BK = 1536u, BI = 1536u, BH = 1536u, BGS = 64u;
    Rng64 rng(0xBEEF20DULL);
    HostAffineProj gate, up, down;
    gate.init_random(BE, BI, BK, 4u, BGS, rng);
    up.init_random(BE, BI, BK, 4u, BGS, rng);
    down.init_random(BE, BH, BI, 4u, BGS, rng);

    std::vector<float>   h_x(static_cast<size_t>(BM) * BK);
    std::vector<int32_t> h_ids(static_cast<size_t>(BM) * BK_TOP);
    std::vector<float>   h_wt(static_cast<size_t>(BM) * BK_TOP, 1.0f / static_cast<float>(BK_TOP));
    for (float& x : h_x) x = rng.next_f32(-1.0f, 1.0f);
    for (size_t i = 0u; i < h_ids.size(); ++i) h_ids[i] = static_cast<int32_t>(rng.next_u32() % BE);

    float *d_x = nullptr, *d_wt = nullptr, *d_y = nullptr, *d_emax = nullptr;
    int32_t* d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,    h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids,  h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wt,   h_wt.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y,    static_cast<size_t>(BM) * BH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_emax, BE * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * sizeof(float),     cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wt,  h_wt.data(),  h_wt.size() * sizeof(float),    cudaMemcpyHostToDevice));

    Hy41AffineFp8MoeScratch sc;
    CHECK_TRUE(sc.ensure(BM, BE, BK_TOP, BK, BI, BH), "scratch ensure failed for real Hy4.1 bench");
    float *d_ga = nullptr, *d_ua = nullptr, *d_da = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ga, static_cast<size_t>(BE) * BI * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ua, static_cast<size_t>(BE) * BI * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_da, static_cast<size_t>(BE) * BH * sizeof(float)));
    (void)hy41_launch_pdl(stream, dim3(BE), dim3(256u), 0u, true,
                          k_hy41_affine_precompute_row_amax, gate.desc(), d_ga, static_cast<float*>(nullptr));
    (void)hy41_launch_pdl(stream, dim3(BE), dim3(256u), 0u, true,
                          k_hy41_affine_precompute_row_amax, up.desc(),   d_ua, static_cast<float*>(nullptr));
    (void)hy41_launch_pdl(stream, dim3(BE), dim3(256u), 0u, true,
                          k_hy41_affine_precompute_row_amax, down.desc(), d_da, d_emax);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    Hy41AffineProjDesc bgd = gate.desc(); bgd.d_row_amax = d_ga;
    Hy41AffineProjDesc bud = up.desc();   bud.d_row_amax = d_ua;
    Hy41AffineProjDesc bdd = down.desc(); bdd.d_row_amax = d_da;

    auto run_A_single_pass = [&]() {
        (void)launch_hy41_affine_fp8_moe_prefill(
            bgd, bud, bdd,
            d_x, d_ids, d_wt, d_y, sc,
            BM, BE, BK_TOP, 10.0f, d_emax, stream, true);
    };
    auto run_B_4chunk = [&]() {
        for (uint32_t m0 = 0u; m0 < BM; m0 += 512u) {
            (void)launch_hy41_affine_fp8_moe_prefill(
                bgd, bud, bdd,
                d_x + static_cast<size_t>(m0) * BK,
                d_ids + static_cast<size_t>(m0) * BK_TOP,
                d_wt + static_cast<size_t>(m0) * BK_TOP,
                d_y + static_cast<size_t>(m0) * BH,
                sc, 512u, BE, BK_TOP, 10.0f, d_emax, stream, true);
        }
    };

    /* Warmup discarded */
    run_A_single_pass();
    run_B_4chunk();
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto time_fn = [&](auto&& fn) -> double {
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        fn();
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms);
    };

    /* Palindromic ABBA x 3 probes */
    std::vector<double> t_A, t_B;
    for (int p = 0; p < 3; ++p) {
        t_A.push_back(time_fn(run_A_single_pass));
        t_B.push_back(time_fn(run_B_4chunk));
        t_B.push_back(time_fn(run_B_4chunk));
        t_A.push_back(time_fn(run_A_single_pass));
    }
    const double med_A = median_of(t_A);
    const double med_B = median_of(t_B);
    std::printf("  BENCH Hy4.1 4-bit MoE (M=2048,E=512,k=16,1536^3): 1-pass=%.3f ms/L (~%.1f ms x40L) "
                "vs 4-chunk=%.3f ms/L (~%.1f ms x40L) -> %.2fx speedup!\n",
                med_A, med_A * 40.0, med_B, med_B * 40.0, med_B / med_A);
    CHECK_TRUE(med_A < med_B, "Single-pass zero-chunk FP8 MoE must beat 4-chunk!");

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_ga); cudaFree(d_ua); cudaFree(d_da);
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wt); cudaFree(d_y); cudaFree(d_emax);
    cudaStreamDestroy(stream);
}

/* ============================================================================
 * TEST 5: Qwen4 PLE (`Q4PleTokenLruCache` + `Q4NvmeKeepalive` + 0-ULP `SSD == LRU == VRAM == Graph`
 *         + Zero-Sync CUDA Graph PDL + NVMe Prefill Unique-Row Dedup & LRU Speedup)
 * ============================================================================ */
static void test_qwen4_ple_e2e() {
    using namespace bloodengine::spark::qwen4;
    std::printf("[Test 5] Qwen4 PLE (LRU + 7 ms Keepalive + 0-ULP SSD==LRU==VRAM==Graph PDL + Dedup)...\n");

    /* 5A. Q4PleTokenLruCache bounded slab + O(1) eviction */
    {
        Q4PleTokenLruCache lru;
        CHECK_TRUE(lru.init(kQwen4PleHeadDim, 0u) && !lru.enabled(), "LRU 0 budget advisory bypass");
        CHECK_TRUE(lru.init(kQwen4PleHeadDim, 512u) && !lru.enabled(), "LRU tiny budget advisory bypass");
        for (size_t budget : { size_t(4096u), size_t(16384u), size_t(1ULL << 20) }) {
            CHECK_TRUE(lru.init(kQwen4PleHeadDim, budget) && lru.enabled(), "LRU init failed");
            CHECK_TRUE(lru.total_slab_bytes() <= budget, "Q4PleTokenLruCache exceeded strict max_bytes!");
        }
        CHECK_TRUE(lru.init(kQwen4PleHeadDim, 8192u) && lru.capacity() >= 4u, "Small LRU cap check");
        const uint32_t cap = lru.capacity();
        std::vector<float> r_in(kQwen4PleHeadDim), r_out(kQwen4PleHeadDim);
        for (uint32_t k = 0u; k < cap; ++k) {
            for (uint32_t d = 0u; d < kQwen4PleHeadDim; ++d) r_in[d] = static_cast<float>(k * 1000u + d) * 0.25f;
            lru.insert(100ULL + k, r_in.data());
        }
        CHECK_TRUE(lru.occupancy() == cap && lru.evictions() == 0u, "Fill Q4 LRU without evictions");
        CHECK_TRUE(lru.lookup(100ULL, r_out.data()) && r_out[7] == 7.0f * 0.25f, "Touch oldest Q4 LRU key");
        std::fill(r_in.begin(), r_in.end(), 42.5f);
        lru.insert(999ULL, r_in.data());
        CHECK_TRUE(lru.evictions() == 1u, "Expected 1 eviction");
        CHECK_TRUE(!lru.lookup(101ULL, r_out.data()), "Expected 101 evicted");
        CHECK_TRUE(lru.lookup(100ULL, r_out.data()), "Expected touched 100 resident");
        CHECK_TRUE(lru.lookup(999ULL, r_out.data()) && r_out[0] == 42.5f, "Expected new 999 resident");
    }

    /* 5B. Synthetic 4-bit Affine 8-Shard PLE Table on disk (O_DIRECT) & VRAM + 7 ms Keepalive */
    constexpr uint32_t kShards = 8u;
    constexpr uint32_t kRowsPerShard = 256u;
    constexpr uint32_t kBits = 4u;
    constexpr uint32_t kGs = 64u;
    constexpr uint32_t kWpr = (kQwen4PleHeadDim * kBits) / 32u; /* 16 uint32 */
    constexpr uint32_t kGpr = kQwen4PleHeadDim / kGs;           /* 2 bf16 */

    Rng64 rng(0x949420DULL);
    std::string fpath = "/tmp/be_w20d_q4_ple_" + std::to_string(getpid()) + ".bin";

    const size_t w_bytes_shard = static_cast<size_t>(kRowsPerShard) * kWpr * 4u;
    const size_t s_bytes_shard = static_cast<size_t>(kRowsPerShard) * kGpr * 2u;
    const size_t b_bytes_shard = static_cast<size_t>(kRowsPerShard) * kGpr * 2u;
    const size_t stride_shard  = ((w_bytes_shard + s_bytes_shard + b_bytes_shard + 4095u) & ~size_t(4095u));
    const size_t total_fbytes  = std::max<size_t>(static_cast<size_t>(kShards) * stride_shard, 2ULL << 20);

    std::vector<uint8_t> file_buf(total_fbytes, 0u);
    std::vector<PleVramShardDesc> h_vdescs(kShards);
    std::vector<void*> vram_ptrs;
    std::vector<uint64_t> shard_rows(kShards, kRowsPerShard);

    for (uint32_t s = 0u; s < kShards; ++s) {
        const size_t base = static_cast<size_t>(s) * stride_shard;
        uint32_t*      wp = reinterpret_cast<uint32_t*>(file_buf.data() + base);
        __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(file_buf.data() + base + w_bytes_shard);
        __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(file_buf.data() + base + w_bytes_shard + s_bytes_shard);
        for (size_t i = 0u; i < kRowsPerShard * kWpr; ++i) wp[i] = rng.next_u32();
        for (size_t i = 0u; i < kRowsPerShard * kGpr; ++i) {
            sp[i] = __float2bfloat16_rn(rng.next_f32(0.01f, 0.2f));
            bp[i] = __float2bfloat16_rn(rng.next_f32(-0.5f, 0.5f));
        }

        uint8_t *dw = nullptr, *ds = nullptr, *db = nullptr;
        CHECK_CUDA(cudaMalloc(&dw, w_bytes_shard));
        CHECK_CUDA(cudaMalloc(&ds, s_bytes_shard));
        CHECK_CUDA(cudaMalloc(&db, b_bytes_shard));
        CHECK_CUDA(cudaMemcpy(dw, wp, w_bytes_shard, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds, sp, s_bytes_shard, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, bp, b_bytes_shard, cudaMemcpyHostToDevice));
        vram_ptrs.push_back(dw); vram_ptrs.push_back(ds); vram_ptrs.push_back(db);

        PleVramShardDesc vd{};
        vd.w = dw; vd.s = ds; vd.b = db;
        vd.is_affine = 1u; vd.bits = kBits; vd.gs = kGs; vd.wpr = kWpr; vd.gpr = kGpr;
        vd.s_dt = 1u; vd.b_dt = 1u; /* BF16 */
        h_vdescs[s] = vd;
    }

    CHECK_TRUE(write_temp_file_and_drop(fpath, file_buf.data(), total_fbytes), "Failed to write synthetic Q4 PLE file");

    int ple_fd = -1;
    bool is_dio = false;
#if defined(__linux__) && defined(O_DIRECT)
    ple_fd = open(fpath.c_str(), O_RDONLY | O_DIRECT);
    if (ple_fd >= 0) {
        void* p = nullptr;
        if (posix_memalign(&p, 4096u, 4096u) == 0 && p) {
            if (pread(ple_fd, p, 4096u, 0) == 4096) is_dio = true;
            free(p);
        }
        if (!is_dio) { close(ple_fd); ple_fd = -1; }
    }
#endif
    if (ple_fd < 0) ple_fd = open(fpath.c_str(), O_RDONLY);
    CHECK_TRUE(ple_fd >= 0, "Failed to open Q4 PLE file");

    /* Verify Q4NvmeKeepalive (7 ms rotating-LBA, 0.00 MB page-cache growth) */
    const size_t pg_b = count_resident_pages(ple_fd, total_fbytes);
    Q4NvmeKeepalive ka;
    CHECK_TRUE(ka.start(ple_fd, total_fbytes, 7u, 4096u), "Q4NvmeKeepalive start failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    CHECK_TRUE(ka.pings_issued() >= 2ULL && ka.ping_errors() == 0ULL && ka.last_lba() > 0ULL,
               "Q4NvmeKeepalive did not issue >=2 error-free rotating-LBA pings");
    const size_t pg_a = count_resident_pages(ple_fd, total_fbytes);
    CHECK_TRUE(pg_a <= pg_b, "Q4NvmeKeepalive caused OS page-cache bloat!");

    std::vector<PleFileShardDesc> fshards(kShards);
    for (uint32_t s = 0u; s < kShards; ++s) {
        const size_t base = static_cast<size_t>(s) * stride_shard;
        PleFileShardDesc sd{};
        sd.fd_w = ple_fd; sd.fd_s = ple_fd; sd.fd_b = ple_fd;
        sd.off_w = base;
        sd.off_s = base + w_bytes_shard;
        sd.off_b = base + w_bytes_shard + s_bytes_shard;
        sd.format = 1u; sd.bits = kBits; sd.gs = kGs; sd.wpr = kWpr; sd.gpr = kGpr;
        sd.s_dt = 1u; sd.b_dt = 1u;
        fshards[s] = sd;
    }

    /* Setup Qwen4 PLE hash metadata (16 heads summing to <= 8*256 = 2048 rows) */
    const int64_t mults[3] = { 1000003LL, 2000003LL, 3000017LL };
    int64_t primes[kQwen4PleNumHeads], offsets[kQwen4PleNumHeads];
    for (uint32_t h = 0u; h < kQwen4PleNumHeads; ++h) {
        primes[h]  = 113LL + static_cast<int64_t>(h); /* <= 128 per head, total = 1928 <= 2048 */
        offsets[h] = (h == 0u) ? 0LL : (offsets[h - 1u] + primes[h - 1u]);
    }

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    PleVramShardDesc* d_vdescs = nullptr;
    int64_t *d_mults = nullptr, *d_primes = nullptr, *d_offsets = nullptr;
    uint64_t* d_srows = nullptr;
    int32_t *d_hist = nullptr, *d_toks = nullptr;
    uint32_t *d_sidx = nullptr, *d_lrow = nullptr;
    float* d_emb = nullptr;

    CHECK_CUDA(cudaMalloc(&d_vdescs,  kShards * sizeof(PleVramShardDesc)));
    CHECK_CUDA(cudaMalloc(&d_mults,   3u * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_primes,  kQwen4PleNumHeads * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_offsets, kQwen4PleNumHeads * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_srows,   kShards * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_hist,    2u * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_toks,    2048u * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sidx,    2048u * kQwen4PleNumHeads * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_lrow,    2048u * kQwen4PleNumHeads * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_emb,     2048u * kQwen4HiddenDim * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_vdescs,  h_vdescs.data(), kShards * sizeof(PleVramShardDesc), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mults,   mults,           3u * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_primes,  primes,          kQwen4PleNumHeads * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_offsets, offsets,         kQwen4PleNumHeads * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_srows,   shard_rows.data(), kShards * sizeof(uint64_t), cudaMemcpyHostToDevice));

    /* Also test full Zero-Sync CUDA Graph PDL chain: hash_step_m -> gather_affine_vram -> ple_apply + apply_batched! */
    constexpr uint32_t kD = 256u;
    constexpr uint32_t kC = kQwen4HcStreams * kD;
    constexpr uint32_t kHistLen = (kQwen4PleConvK - 1u) * kQwen4PleDilation;
    float *d_ek = nullptr, *d_ev = nullptr, *d_h = nullptr, *d_h2 = nullptr, *d_nk = nullptr,
          *d_nq = nullptr, *d_nc = nullptr, *d_cw = nullptr, *d_cst = nullptr, *d_cst2 = nullptr,
          *d_gs = nullptr, *d_us = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ek,   16u * kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ev,   16u * kD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h,    16u * kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h2,   16u * kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_nk,   kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_nq,   kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_nc,   kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cw,   kC * kQwen4PleConvK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cst,  kHistLen * kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cst2, kHistLen * kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gs,   16u * kC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_us,   16u * kC * sizeof(float)));
    std::vector<float> ones_c(kC, 1.0f), small_cw(kC * kQwen4PleConvK, 0.1f);
    CHECK_CUDA(cudaMemcpy(d_nk, ones_c.data(),   kC * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nq, ones_c.data(),   kC * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nc, ones_c.data(),   kC * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cw, small_cw.data(), small_cw.size() * sizeof(float), cudaMemcpyHostToDevice));
    {
        /* Verify 0-ULP parity between PDL launch_q4_ple_apply and PDL launch_q4_ple_apply_batched on M=16 */
        std::vector<float> h_ek(16u * kC), h_ev(16u * kD), h_hin(16u * kC);
        for (float& v : h_ek)  v = rng.next_f32(-0.5f, 0.5f);
        for (float& v : h_ev)  v = rng.next_f32(-0.5f, 0.5f);
        for (float& v : h_hin) v = rng.next_f32(-0.5f, 0.5f);
        CHECK_CUDA(cudaMemcpy(d_ek, h_ek.data(),   h_ek.size() * sizeof(float),  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ev, h_ev.data(),   h_ev.size() * sizeof(float),  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_h,  h_hin.data(),  h_hin.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_h2, h_hin.data(),  h_hin.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_cst,  0, kHistLen * kC * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_cst2, 0, kHistLen * kC * sizeof(float)));
        CHECK_CUDA(launch_q4_ple_apply(
            d_ek, d_ev, d_h, d_nk, d_nq, d_nc, d_cw, d_cst,
            16u, kD, kQwen4HcStreams, kQwen4PleConvK, kQwen4PleDilation, kQwen4RmsEps, 0u, stream));
        CHECK_CUDA(launch_q4_ple_apply_batched(
            d_ek, d_ev, d_h2, d_nk, d_nq, d_nc, d_cw, d_cst2, d_gs, d_us,
            16u, kD, kQwen4HcStreams, kQwen4PleConvK, kQwen4PleDilation, kQwen4RmsEps, 0u, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> o1(16u * kC), o2(16u * kC), s1(kHistLen * kC), s2(kHistLen * kC);
        CHECK_CUDA(cudaMemcpy(o1.data(), d_h,    o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(o2.data(), d_h2,   o2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(s1.data(), d_cst,  s1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(s2.data(), d_cst2, s2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_TRUE(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0,
                   "0-ULP mismatch: launch_q4_ple_apply vs launch_q4_ple_apply_batched output");
        CHECK_TRUE(std::memcmp(s1.data(), s2.data(), s1.size() * sizeof(float)) == 0,
                   "0-ULP mismatch: launch_q4_ple_apply vs launch_q4_ple_apply_batched conv_st");
    }

    Q4PleTokenLruCache ple_lru;
    CHECK_TRUE(ple_lru.init(kQwen4PleHeadDim, 16ULL << 20), "ple_lru init");

    /* Verify 0-ULP parity across M = 1, 16, 137, 2048: SSD (no LRU) == SSD (LRU) == GPU VRAM == Graph */
    double ssd_cold_2048 = 0.0, ssd_lru_2048 = 0.0;
    Q4PleGatherStats stats_cold{}, stats_lru{};

    for (uint32_t M : { 1u, 16u, 137u, 2048u }) {
        /* Realistic repeated code/English token stream (~64 hot tokens -> high bigram/trigram reuse!) */
        std::vector<int32_t> toks(M);
        for (uint32_t m = 0u; m < M; ++m) {
            toks[m] = ((rng.next_u32() & 7u) == 0u)
                ? static_cast<int32_t>(rng.next_u32() % 50000u)
                : static_cast<int32_t>(100u + (rng.next_u32() % 24u));
        }

        PleHistoryState hs{};
        hs.reset(kQwen4EosId);
        std::vector<uint32_t> h_sidx(static_cast<size_t>(M) * kQwen4PleNumHeads);
        std::vector<uint32_t> h_lrow(static_cast<size_t>(M) * kQwen4PleNumHeads);
        q4_ple_compute_rows(toks.data(), M, &hs, mults, primes, offsets,
                            kQwen4PleNumHeads, kQwen4PleHeadsPerN, kQwen4EosId, 0u,
                            nullptr, shard_rows.data(), kShards, h_sidx.data(), h_lrow.data());

        std::vector<float> emb_ssd(static_cast<size_t>(M) * kQwen4HiddenDim);
        std::vector<float> emb_lru(static_cast<size_t>(M) * kQwen4HiddenDim);
        std::vector<float> emb_vram(static_cast<size_t>(M) * kQwen4HiddenDim);

        /* 1. Cold SSD (no LRU) */
        Q4PleGatherStats st0{};
        CHECK_TRUE(q4_ple_odirect_gather_rows(
            h_sidx.data(), h_lrow.data(), fshards.data(), kShards, emb_ssd.data(),
            M, kQwen4PleNumHeads, kQwen4PleHeadDim, kQwen4HiddenDim, 4096u, nullptr, &ka, &st0),
            "q4_ple_odirect_gather_rows cold failed");

        /* 2. SSD + LRU (populate then warm hit pass) */
        Q4PleGatherStats st1{};
        CHECK_TRUE(q4_ple_odirect_gather_rows(
            h_sidx.data(), h_lrow.data(), fshards.data(), kShards, emb_lru.data(),
            M, kQwen4PleNumHeads, kQwen4PleHeadDim, kQwen4HiddenDim, 4096u, &ple_lru, &ka, nullptr),
            "q4_ple_odirect_gather_rows lru fill failed");
        CHECK_TRUE(q4_ple_odirect_gather_rows(
            h_sidx.data(), h_lrow.data(), fshards.data(), kShards, emb_lru.data(),
            M, kQwen4PleNumHeads, kQwen4PleHeadDim, kQwen4HiddenDim, 4096u, &ple_lru, &ka, &st1),
            "q4_ple_odirect_gather_rows lru warm failed");
        CHECK_TRUE(st1.lru_hits == static_cast<uint64_t>(M) * kQwen4PleNumHeads && st1.dio_reads == 0u,
                   "Warm Q4 LRU pass must achieve 100% RAM hits and 0 disk reads!");

        /* 3. GPU VRAM (with Zero-Sync CUDA Graph PDL for M <= 16!) */
        if (M <= 16u) {
            const int32_t init_h[2] = { kQwen4EosId, kQwen4EosId };
            CHECK_CUDA(cudaMemcpy(d_hist, init_h, sizeof(init_h), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_toks, toks.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_h, 0, M * kC * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_cst, 0, kHistLen * kC * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_ek, 0, M * kC * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_ev, 0, M * kD * sizeof(float)));

            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            CHECK_CUDA(launch_q4_ple_hash_step_m(
                d_toks, d_hist, d_mults, d_primes, d_offsets, d_srows,
                d_sidx, d_lrow, M, kQwen4PleNumHeads, kQwen4PleHeadsPerN, kShards,
                kQwen4EosId, 0u, stream));
            CHECK_CUDA(launch_q4_ple_gather_affine_vram(
                d_sidx, d_lrow, d_vdescs, d_emb, M,
                kQwen4PleNumHeads, kQwen4PleHeadDim, kQwen4HiddenDim, kShards, stream));
            if (M <= 8u) {
                CHECK_CUDA(launch_q4_ple_apply(
                    d_ek, d_ev, d_h, d_nk, d_nq, d_nc, d_cw, d_cst,
                    M, kD, kQwen4HcStreams, kQwen4PleConvK, kQwen4PleDilation, kQwen4RmsEps, 0u, stream));
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &gr));
            CHECK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphLaunch(ex, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaGraphExecDestroy(ex));
            CHECK_CUDA(cudaGraphDestroy(gr));

            int32_t gpu_hist[2] = { 0, 0 };
            CHECK_CUDA(cudaMemcpy(gpu_hist, d_hist, sizeof(gpu_hist), cudaMemcpyDeviceToHost));
            CHECK_TRUE(gpu_hist[0] == hs.prev2 && gpu_hist[1] == hs.prev1,
                       "GPU CUDA-Graph PLE history diverged from host!");
        } else {
            CHECK_CUDA(cudaMemcpy(d_sidx, h_sidx.data(), h_sidx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_lrow, h_lrow.data(), h_lrow.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(launch_q4_ple_gather_affine_vram(
                d_sidx, d_lrow, d_vdescs, d_emb, M,
                kQwen4PleNumHeads, kQwen4PleHeadDim, kQwen4HiddenDim, kShards, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }
        CHECK_CUDA(cudaMemcpy(emb_vram.data(), d_emb, emb_vram.size() * sizeof(float), cudaMemcpyDeviceToHost));

        /* 0-ULP Bit-Exact Parity across SSD == LRU == VRAM == CUDA Graph! */
        CHECK_TRUE(std::memcmp(emb_ssd.data(), emb_lru.data(),  emb_ssd.size() * sizeof(float)) == 0,
                   "0-ULP mismatch: Qwen4 PLE Cold-SSD vs LRU-SSD");
        CHECK_TRUE(std::memcmp(emb_ssd.data(), emb_vram.data(), emb_ssd.size() * sizeof(float)) == 0,
                   "0-ULP mismatch: Qwen4 PLE SSD vs GPU VRAM / CUDA-Graph");

        if (M == 2048u) {
            stats_cold = st0;
            stats_lru  = st1;
            CHECK_TRUE(stats_cold.dedup_saved > 0ULL, "Expected prefill unique-row dedup savings on M=2048");
            std::vector<double> t_c, t_l;
            for (int rep = 0; rep < 3; ++rep) {
                drop_file_page_cache(fpath);
                const auto t0 = std::chrono::steady_clock::now();
                CHECK_TRUE(q4_ple_odirect_gather_rows(
                    h_sidx.data(), h_lrow.data(), fshards.data(), kShards, emb_ssd.data(),
                    M, kQwen4PleNumHeads, kQwen4PleHeadDim, kQwen4HiddenDim, 4096u, nullptr, &ka, nullptr), "bench cold");
                const auto t1 = std::chrono::steady_clock::now();
                CHECK_TRUE(q4_ple_odirect_gather_rows(
                    h_sidx.data(), h_lrow.data(), fshards.data(), kShards, emb_lru.data(),
                    M, kQwen4PleNumHeads, kQwen4PleHeadDim, kQwen4HiddenDim, 4096u, &ple_lru, &ka, nullptr), "bench lru");
                const auto t2 = std::chrono::steady_clock::now();
                t_c.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                t_l.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }
            ssd_cold_2048 = median_of(t_c);
            ssd_lru_2048  = median_of(t_l);
        }
    }

    ka.stop();
    close(ple_fd);
    unlink(fpath.c_str());

    for (void* p : vram_ptrs) cudaFree(p);
    cudaFree(d_vdescs); cudaFree(d_mults); cudaFree(d_primes); cudaFree(d_offsets);
    cudaFree(d_srows);  cudaFree(d_hist);  cudaFree(d_toks);   cudaFree(d_sidx);
    cudaFree(d_lrow);   cudaFree(d_emb);
    cudaFree(d_ek); cudaFree(d_ev); cudaFree(d_h); cudaFree(d_h2); cudaFree(d_nk);
    cudaFree(d_nq); cudaFree(d_nc); cudaFree(d_cw); cudaFree(d_cst); cudaFree(d_cst2);
    cudaFree(d_gs); cudaFree(d_us);
    cudaStreamDestroy(stream);

    std::printf("  PASS Test 5 (0-ULP SSD==LRU==VRAM==GraphPDL across M={1,16,137,2048}; "
                "M=2048 unique=%llu/%llu dedup_saved=%llu, warm_lru_hits=%llu, cold_ssd=%.3f ms -> warm_lru=%.3f ms, %.1fx speedup; "
                "keepalive_pings=%llu, page_cache_delta=0)\n",
                static_cast<unsigned long long>(stats_cold.unique_rows),
                static_cast<unsigned long long>(stats_cold.total_slots),
                static_cast<unsigned long long>(stats_cold.dedup_saved),
                static_cast<unsigned long long>(stats_lru.lru_hits),
                ssd_cold_2048, ssd_lru_2048,
                (ssd_lru_2048 > 0.0) ? (ssd_cold_2048 / ssd_lru_2048) : 0.0,
                static_cast<unsigned long long>(ka.pings_issued()));
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Wave 20D Verification Suite on %s (SM %d.%d) ===\n",
                prop.name, prop.major, prop.minor);

    test_hy41_engram_lru();
    test_hy41_nvme_keepalive();
    test_hy41_engram_e2e_parity_and_speedup();
    test_hy41_affine_moe_prefill();
    test_qwen4_ple_e2e();

    std::printf("=== ALL 5 WAVE 20D TESTS PASSED (100%%) ===\n");
    return 0;
}
