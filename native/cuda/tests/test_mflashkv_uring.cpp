/*
 * test_mflashkv_uring.cpp — Standalone C++17 Verification Suite for BloodEngine MFlashKV Co-Design:
 *   1. 6-turn growing multi-turn agent simulation (2K -> 4.7K -> 6.8K -> 9.2K -> 13.5K -> 16.9K
 *      tokens) + 100-turn stress check verifying immutable 4K blocks written ONCE asynchronously
 *      during terminal-wait, ssd_blk_hits incrementing every turn, 0 corrupt blocks,
 *      read_amp == 1.0000, fixed 4 MiB bounce ring with 0 B heap growth after init, >1 MiB
 *      large-block streaming, and exact 64 B ConnectX-7 RoCEv2 BeMFlashRemoteFetchDesc ABI.
 *   2. In-flight flush coherence test (Turn N+1 reads blocks while background flush is still in
 *      queue -> waits cleanly on flush_pending barrier and returns bit-exact data even after
 *      caller mutates its source KV buffer immediately post-enqueue).
 *   3. Corrupted block / checksum tamper rejection test (payload bit-flip, cold trailer bit-flip,
 *      and truncation in .bkb cleanly rejected without crash and destination buffer zeroed).
 *   4. MFlashKV L+2 Dual-Stage Lookahead + Global Shared Pool + Prefill Warmup in be_expert_strata.h
 *      proving global shared pool beats equal per-layer partitioning on skewed MoE workloads,
 *      prefill histogram warmup gives 100% decode token-0 VRAM hits, and L+2 dual-stage lookahead
 *      (direct projection + zero-alloc online co-activation) delivers true 2x overlap window.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include "be_expert_strata.h"
#include "spark_mflashkv_uring.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <new>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

/* ============================================================================
 * Global C++ Heap Allocation Tracker (proves 0 B heap growth after init!)
 * ============================================================================ */

static std::atomic<bool>     g_track_heap{false};
static std::atomic<uint64_t> g_heap_alloc_count{0u};
static std::atomic<uint64_t> g_heap_alloc_bytes{0u};

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

__attribute__((noinline))
void* operator new(std::size_t sz) {
    if (g_track_heap.load(std::memory_order_relaxed)) {
        g_heap_alloc_count.fetch_add(1u, std::memory_order_relaxed);
        g_heap_alloc_bytes.fetch_add(static_cast<uint64_t>(sz), std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

__attribute__((noinline))
void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

__attribute__((noinline))
void operator delete(void* p) noexcept {
    std::free(p);
}

__attribute__((noinline))
void operator delete[](void* p) noexcept {
    std::free(p);
}

__attribute__((noinline))
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

__attribute__((noinline))
void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace {

int g_failures = 0;

#define MFKV_CHECK(cond, fmt, ...)                                                        \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

static inline uint64_t splitmix64_val(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

static void fill_kv_pattern(uint8_t* dst, size_t len, uint64_t seed) noexcept {
    size_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = splitmix64_val(seed + i);
        memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < len) {
        const uint64_t v = splitmix64_val(seed + i);
        memcpy(dst + i, &v, len - i);
    }
}

static void remove_dir_recursive(const std::string& path) noexcept {
    DIR* d = ::opendir(path.c_str());
    if (!d) {
        (void)::unlink(path.c_str());
        return;
    }
    struct dirent* ent = nullptr;
    while ((ent = ::readdir(d)) != nullptr) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        std::string child = path + "/" + ent->d_name;
        struct stat st{};
        if (::lstat(child.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            remove_dir_recursive(child);
        } else {
            (void)::unlink(child.c_str());
        }
    }
    ::closedir(d);
    (void)::rmdir(path.c_str());
}

struct TempCacheDir {
    std::string path;
    explicit TempCacheDir(const char* tag) {
        char buf[256];
        snprintf(buf, sizeof(buf), "/tmp/be_mfkv_%s_%d", tag, static_cast<int>(::getpid()));
        path = buf;
        remove_dir_recursive(path);
        (void)::mkdir(path.c_str(), 0755);
    }
    ~TempCacheDir() { remove_dir_recursive(path); }
};

struct HeapTrackGuard {
    uint64_t start_cnt = 0u;
    uint64_t start_bytes = 0u;
    HeapTrackGuard() noexcept {
        g_heap_alloc_count.store(0u, std::memory_order_seq_cst);
        g_heap_alloc_bytes.store(0u, std::memory_order_seq_cst);
        g_track_heap.store(true, std::memory_order_seq_cst);
    }
    ~HeapTrackGuard() noexcept {
        g_track_heap.store(false, std::memory_order_seq_cst);
    }
    uint64_t allocs() const noexcept { return g_heap_alloc_count.load(std::memory_order_seq_cst); }
    uint64_t bytes()  const noexcept { return g_heap_alloc_bytes.load(std::memory_order_seq_cst); }
};

static bool flip_file_bit(const char* path, off_t byte_offset) noexcept {
    int fd = ::open(path, O_RDWR);
    if (fd < 0) return false;
    uint8_t b = 0u;
    if (::pread(fd, &b, 1u, byte_offset) != 1) { ::close(fd); return false; }
    b ^= 0x01u;
    const bool ok = (::pwrite(fd, &b, 1u, byte_offset) == 1);
    ::close(fd);
    return ok;
}

/* ============================================================================
 * TEST 1: 6-Turn Growing Multi-Turn Agent Simulation + 100-Turn 0-Heap-Growth
 *         + 64 B RoCEv2 Descriptor ABI + >1 MiB Streaming Verification
 * ============================================================================ */
static void test_1_multiturn_agent_zero_ram_growth() {
    printf("[Test 1] 6-turn growing multi-turn agent (2K->4.7K->6.8K->9.2K->13.5K->16.9K) + 100-turn 0B heap...\n");

    /* Verify exact 64 B ConnectX-7 RoCEv2 remote fetch descriptor ABI. */
    static_assert(sizeof(BeMFlashRemoteFetchDesc) == 64u, "64 B RoCEv2 desc");
    alignas(64) uint64_t mailbox = 0u;
    uint8_t dummy_kv[64] = {};
    const BeMFlashHash128 h_abi{ 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL };
    const BeMFlashRemoteFetchDesc kv_desc = be_mfkv_make_remote_kv_desc(
        h_abi, dummy_kv, 0x1234u, 262144u, 1u, 42u, &mailbox
    );
    MFKV_CHECK(sizeof(kv_desc) == 64u, "remote KV desc must be 64 B");
    MFKV_CHECK(kv_desc.kind == BE_MFKV_REMOTE_KV_BLOCK_4K && kv_desc.peer_rank == 1u &&
               kv_desc.req_seq_id == 42u && kv_desc.block_hash_lo == h_abi.lo &&
               kv_desc.completion_va == reinterpret_cast<uint64_t>(&mailbox),
               "remote KV desc fields mismatch");

    const BeMFlashRemoteFetchDesc exp_desc = be_mfkv_make_remote_expert_desc(
        7u, 19u, 0xBEEFCAFEULL, dummy_kv, 0x5678u, 4096u, 131072u, 2u, 99u, &mailbox
    );
    MFKV_CHECK(exp_desc.kind == BE_MFKV_REMOTE_MOE_EXPERT &&
               exp_desc.block_hash_lo == ((7ULL << 32u) | 19ULL) &&
               exp_desc.block_hash_hi == 0xBEEFCAFEULL &&
               exp_desc.remote_offset == 4096u,
               "remote expert desc fields mismatch");

    TempCacheDir tmp("t1");
    BeMFlashKvEngine engine;
    BeMFlashKvConfig cfg{};
    cfg.cache_dir     = tmp.path.c_str();
    cfg.budget_bytes  = 1ULL << 30;
    cfg.use_direct_io = true;
    MFKV_CHECK(engine.init(cfg) == 0, "engine.init failed");

    const BeMFlashKvStats init_st = engine.stats();
    MFKV_CHECK(init_st.bounce_ring_bytes == 4ULL * 1024ULL * 1024ULL,
               "expected fixed 4 MiB bounce ring, got %llu B",
               static_cast<unsigned long long>(init_st.bounce_ring_bytes));
    MFKV_CHECK(init_st.dio_align >= 512u && (init_st.dio_align & (init_st.dio_align - 1u)) == 0u,
               "invalid dio_align=%u", init_st.dio_align);

    /* Simulate a growing 6-turn agent conversation crossing 4K boundaries (up to 16,900 tokens = 4 full 4K blocks).
     * Each 4K KV block consists of 4 scattered paged-KV slices (4 x 32 KiB = 128 KiB, exact 512 B multiple!). */
    static constexpr uint32_t kNumTurns        = 6u;
    static constexpr uint32_t kTurnTokens[6]   = { 2000u, 4700u, 6800u, 9200u, 13500u, 16900u };
    static constexpr uint32_t kExpectedHits[6] = { 0u, 0u, 1u, 1u, 2u, 3u }; /* cumulative: 0,0,1,2,4,7 */
    static constexpr uint32_t kMaxBlocks       = 4u;
    static constexpr uint32_t kSlicesPerBlock  = 4u;
    static constexpr size_t   kSliceBytes      = 32768u; /* 32 KiB */
    static constexpr size_t   kBlockBytes      = kSlicesPerBlock * kSliceBytes; /* 128 KiB */
    static constexpr uint64_t kModelTag        = 0x5157454E344D4F45ULL;

    /* Pre-allocate all test tokens & simulated GPU paged-KV slabs BEFORE enabling 0-heap-alloc guard! */
    std::vector<int32_t> tokens(17000u, 0);
    for (size_t i = 0u; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int32_t>((splitmix64_val(i + 1337ULL) % 150000ULL) + 1ULL);
    }

    std::vector<uint8_t> ref_blocks(kMaxBlocks * kBlockBytes, 0u);
    std::vector<uint8_t> dst_blocks(kMaxBlocks * kBlockBytes, 0u);
    for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
        fill_kv_pattern(ref_blocks.data() + b * kBlockBytes, kBlockBytes, 0xA000ULL + b * 0x100000ULL);
    }

    /* Pre-compute chained 128-bit hashes for blocks 0..3. */
    BeMFlashHash128 blk_hashes[kMaxBlocks];
    {
        BeMFlashHash128 prev{};
        for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
            blk_hashes[b] = be_mfkv_hash_4k_block(
                prev, b, kModelTag, tokens.data() + b * BE_MFKV_BLOCK_TOKENS, BE_MFKV_BLOCK_TOKENS
            );
            prev = blk_hashes[b];
        }
    }

    uint64_t prev_total_hits = 0u;
    uint64_t heap_allocs_6t  = 0u;
    uint64_t heap_bytes_6t   = 0u;

    {
        HeapTrackGuard zero_heap;

        for (uint32_t t = 0u; t < kNumTurns; ++t) {
            const uint32_t n_tok = kTurnTokens[t];
            const uint32_t full_blocks = n_tok / BE_MFKV_BLOCK_TOKENS;

            /* Step A: At turn start, restore untouched earlier 4K blocks via zero-concat restore_4k_chain_iov! */
            if (full_blocks > 0u) {
                memset(dst_blocks.data(), 0xCC, full_blocks * kBlockBytes);
                be_ssd_iov_t        dst_iovs[kMaxBlocks][kSlicesPerBlock];
                BeMFlashBlockIoDesc chain[kMaxBlocks];
                for (uint32_t b = 0u; b < full_blocks; ++b) {
                    for (uint32_t s = 0u; s < kSlicesPerBlock; ++s) {
                        dst_iovs[b][s].ptr = dst_blocks.data() + b * kBlockBytes + s * kSliceBytes;
                        dst_iovs[b][s].len = kSliceBytes;
                    }
                    chain[b].block_hash     = blk_hashes[b];
                    chain[b].model_tag      = kModelTag;
                    chain[b].iovs           = dst_iovs[b];
                    chain[b].n_iovs         = kSlicesPerBlock;
                    chain[b].expected_bytes = static_cast<uint32_t>(kBlockBytes);
                }

                BeMFlashChainRestoreResult rres{};
                const int rc = engine.restore_4k_chain_iov(chain, full_blocks, &rres);
                MFKV_CHECK(rc == 0, "turn %u restore_4k_chain_iov failed (rc=%d)", t + 1u, rc);
                MFKV_CHECK(rres.blocks_restored == kExpectedHits[t],
                           "turn %u expected %u restored blocks, got %u",
                           t + 1u, kExpectedHits[t], rres.blocks_restored);
                MFKV_CHECK(rres.checksum_rejects == 0u, "turn %u saw unexpected checksum rejects", t + 1u);
                if (rres.blocks_restored > 0u) {
                    MFKV_CHECK(std::fabs(rres.read_amp() - 1.0) < 1e-9,
                               "turn %u read_amp=%.6f != 1.0000", t + 1u, rres.read_amp());
                    for (uint32_t b = 0u; b < rres.blocks_restored; ++b) {
                        MFKV_CHECK(memcmp(dst_blocks.data() + b * kBlockBytes,
                                          ref_blocks.data() + b * kBlockBytes, kBlockBytes) == 0,
                                   "turn %u block %u restored payload mismatch!", t + 1u, b);
                    }
                }
            }

            /* Step B: After decode + tool call emits, enqueue all complete 4K blocks asynchronously
             * during terminal-wait pause (already-persisted blocks are deduplicated and written ONCE!). */
            for (uint32_t b = 0u; b < full_blocks; ++b) {
                be_ssd_iov_t src_iovs[kSlicesPerBlock];
                for (uint32_t s = 0u; s < kSlicesPerBlock; ++s) {
                    src_iovs[s].ptr = ref_blocks.data() + b * kBlockBytes + s * kSliceBytes;
                    src_iovs[s].len = kSliceBytes;
                }
                MFKV_CHECK(engine.enqueue_4k_block_async(
                               blk_hashes[b], kModelTag, BE_MFKV_BLOCK_TOKENS,
                               src_iovs, kSlicesPerBlock) == 0,
                           "turn %u enqueue_4k_block_async failed for block %u", t + 1u, b);
            }

            /* Simulate terminal-wait pause (background writer drains async I/O with 0 ms user stall). */
            engine.flush_all_pending();

            const BeMFlashKvStats st = engine.stats();
            if (t >= 2u) {
                MFKV_CHECK(st.ssd_blk_hits > prev_total_hits,
                           "turn %u ssd_blk_hits did not increment (%llu vs %llu)",
                           t + 1u,
                           static_cast<unsigned long long>(st.ssd_blk_hits),
                           static_cast<unsigned long long>(prev_total_hits));
            }
            prev_total_hits = st.ssd_blk_hits;
        }

        /* Also run 100 consecutive multi-turn tool calls to prove ZERO unbounded heap growth! */
        for (uint32_t turn = 0u; turn < 100u; ++turn) {
            const uint32_t blk_id = turn % kMaxBlocks;
            be_ssd_iov_t iovs[kSlicesPerBlock];
            for (uint32_t s = 0u; s < kSlicesPerBlock; ++s) {
                iovs[s].ptr = dst_blocks.data() + blk_id * kBlockBytes + s * kSliceBytes;
                iovs[s].len = kSliceBytes;
            }
            BeMFlashChainRestoreResult rres{};
            MFKV_CHECK(engine.restore_4k_block_iov(blk_hashes[blk_id], kModelTag, iovs, kSlicesPerBlock, &rres) == 0,
                       "100-turn restore failed at turn %u", turn);
            MFKV_CHECK(rres.blocks_restored == 1u && std::fabs(rres.read_amp() - 1.0) < 1e-9,
                       "100-turn read_amp mismatch at turn %u", turn);
            /* Re-enqueue same immutable block -> must be deduplicated, never rewritten! */
            MFKV_CHECK(engine.enqueue_4k_block_async(
                           blk_hashes[blk_id], kModelTag, BE_MFKV_BLOCK_TOKENS,
                           iovs, kSlicesPerBlock) == 0,
                       "100-turn dedup enqueue failed at turn %u", turn);
        }

        heap_allocs_6t = zero_heap.allocs();
        heap_bytes_6t  = zero_heap.bytes();
    }

    const BeMFlashKvStats st6 = engine.stats();
    MFKV_CHECK(st6.ssd_blk_writes == kMaxBlocks,
               "immutable 4K blocks must be written ONCE: expected %u writes, got %llu",
               kMaxBlocks, static_cast<unsigned long long>(st6.ssd_blk_writes));
    MFKV_CHECK(st6.ssd_blk_hits == 107u, /* 7 hits in 6-turn sim + 100 hits in 100-turn stress */
               "expected 107 ssd_blk_hits (7 + 100), got %llu",
               static_cast<unsigned long long>(st6.ssd_blk_hits));
    MFKV_CHECK(st6.dedup_skips >= 106u, "expected >= 106 dedup skips, got %llu",
               static_cast<unsigned long long>(st6.dedup_skips));
    MFKV_CHECK(st6.corrupt_blocks_seen == 0u && st6.checksum_rejects == 0u,
               "expected 0 corrupt blocks");
    MFKV_CHECK(std::fabs(st6.read_amp() - 1.0) < 1e-9,
               "expected exact read_amp == 1.0000, got %.6f", st6.read_amp());
    MFKV_CHECK(st6.bounce_ring_bytes == 4ULL * 1024ULL * 1024ULL, "bounce ring size drifted");
    MFKV_CHECK(heap_allocs_6t == 0u && heap_bytes_6t == 0u,
               "expected 0 B heap growth after init, observed %llu allocs (%llu B)!",
               static_cast<unsigned long long>(heap_allocs_6t),
               static_cast<unsigned long long>(heap_bytes_6t));

    /* Bonus check: >1 MiB single 4K block (1.5 MiB) streams cleanly through fixed 4 MiB bounce with 0 B heap! */
    static constexpr size_t kLargeBytes = 1536u * 1024u; /* 1.5 MiB > 1 MiB bounce slot */
    std::vector<uint8_t> big_src(kLargeBytes, 0u);
    std::vector<uint8_t> big_dst(kLargeBytes, 0u);
    fill_kv_pattern(big_src.data(), kLargeBytes, 0x77777777ULL);
    const BeMFlashHash128 h_big{ 0xCAFEBABE00000001ULL, 0xDEADBEEF00000002ULL };
    be_ssd_iov_t big_siov[2] = { { big_src.data(), 1000000u }, { big_src.data() + 1000000u, kLargeBytes - 1000000u } };
    be_ssd_iov_t big_diov[2] = { { big_dst.data(), 700000u },  { big_dst.data() + 700000u,  kLargeBytes - 700000u } };
    {
        HeapTrackGuard big_zero_heap;
        MFKV_CHECK(engine.enqueue_4k_block_async(h_big, kModelTag, 4096u, big_siov, 2u, true) == 0,
                   "large >1 MiB async enqueue failed");
        BeMFlashChainRestoreResult bres{};
        MFKV_CHECK(engine.restore_4k_block_iov(h_big, kModelTag, big_diov, 2u, &bres) == 0,
                   "large >1 MiB restore failed");
        MFKV_CHECK(bres.blocks_restored == 1u && std::fabs(bres.read_amp() - 1.0) < 1e-9,
                   "large >1 MiB read_amp=%.6f != 1.0000", bres.read_amp());
        MFKV_CHECK(memcmp(big_src.data(), big_dst.data(), kLargeBytes) == 0, "large >1 MiB payload mismatch");
        MFKV_CHECK(big_zero_heap.allocs() == 0u && big_zero_heap.bytes() == 0u,
                   "large >1 MiB path allocated %llu B on heap!",
                   static_cast<unsigned long long>(big_zero_heap.bytes()));
    }

    printf("  PASS: writes=%llu (written ONCE), hits=%llu, dedup=%llu, corrupt=0, read_amp=%.4f, bounce=4.0 MiB, heap_delta=0 B, roce_desc=%zu B\n",
           static_cast<unsigned long long>(st6.ssd_blk_writes),
           static_cast<unsigned long long>(st6.ssd_blk_hits),
           static_cast<unsigned long long>(st6.dedup_skips),
           st6.read_amp(), sizeof(BeMFlashRemoteFetchDesc));
}

/* ============================================================================
 * TEST 2: In-Flight Flush Coherence Test
 * ============================================================================ */
static void test_2_inflight_flush_coherence() {
    printf("[Test 2] In-flight flush coherence (Turn N+1 reads queued block -> clean barrier + bit-exact)...\n");

    TempCacheDir tmp("t2");
    BeMFlashKvEngine engine;
    BeMFlashKvConfig cfg{};
    cfg.cache_dir            = tmp.path.c_str();
    cfg.budget_bytes         = 1ULL << 30;
    cfg.use_direct_io        = true;
    cfg.debug_write_delay_us = 30000u; /* 30 ms simulated NVMe write duration in background writer */
    MFKV_CHECK(engine.init(cfg) == 0, "engine.init failed");

    static constexpr size_t   kBlockBytes = 256u * 1024u; /* 256 KiB */
    static constexpr uint64_t kModelTag   = 0x4D464B5630303032ULL;

    std::vector<uint8_t> ref_a(kBlockBytes), ref_b(kBlockBytes);
    std::vector<uint8_t> src_a(kBlockBytes), src_b(kBlockBytes);
    std::vector<uint8_t> dst_a(kBlockBytes, 0u), dst_b(kBlockBytes, 0u);
    fill_kv_pattern(ref_a.data(), kBlockBytes, 0x20260001ULL);
    fill_kv_pattern(ref_b.data(), kBlockBytes, 0x20260002ULL);
    memcpy(src_a.data(), ref_a.data(), kBlockBytes);
    memcpy(src_b.data(), ref_b.data(), kBlockBytes);

    const BeMFlashHash128 hash_a{ 0xAAA1000000000001ULL, 0xBBB1000000000001ULL };
    const BeMFlashHash128 hash_b{ 0xAAA2000000000002ULL, 0xBBB2000000000002ULL };

    be_ssd_iov_t siov_a[2] = { { src_a.data(), 131072u }, { src_a.data() + 131072u, 131072u } };
    be_ssd_iov_t siov_b[2] = { { src_b.data(), 65536u },  { src_b.data() + 65536u,  196608u } };

    /* Turn N enqueues blocks A and B asynchronously -> must return immediately (0 ms save stall!). */
    const auto t0 = std::chrono::steady_clock::now();
    MFKV_CHECK(engine.enqueue_4k_block_async(hash_a, kModelTag, 4096u, siov_a, 2u) == 0, "enqueue A failed");
    MFKV_CHECK(engine.enqueue_4k_block_async(hash_b, kModelTag, 4096u, siov_b, 2u) == 0, "enqueue B failed");
    const auto enq_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();

    /* Immediately clobber caller's source buffers to prove bounce-ring isolation! */
    memset(src_a.data(), 0xEE, kBlockBytes);
    memset(src_b.data(), 0xDD, kBlockBytes);

    /* Confirm both blocks are genuinely in flight before Turn N+1 requests them! */
    const bool b_was_pending = engine.is_pending(hash_b);
    MFKV_CHECK(enq_us < 15000, "enqueue blocked caller for %lld us (expected async non-blocking!)",
               static_cast<long long>(enq_us));
    MFKV_CHECK(b_was_pending, "expected block B to still be in flight in async flush queue!");

    /* Turn N+1 immediately restores [A, B] while background flush is still in queue! */
    be_ssd_iov_t diov_a[1] = { { dst_a.data(), kBlockBytes } };
    be_ssd_iov_t diov_b[2] = { { dst_b.data(), 100000u }, { dst_b.data() + 100000u, kBlockBytes - 100000u } };
    BeMFlashBlockIoDesc chain[2];
    chain[0] = BeMFlashBlockIoDesc{ hash_a, kModelTag, diov_a, 1u, static_cast<uint32_t>(kBlockBytes) };
    chain[1] = BeMFlashBlockIoDesc{ hash_b, kModelTag, diov_b, 2u, static_cast<uint32_t>(kBlockBytes) };

    BeMFlashChainRestoreResult rres{};
    const int rc = engine.restore_4k_chain_iov(chain, 2u, &rres);
    MFKV_CHECK(rc == 0, "in-flight restore_4k_chain_iov failed (rc=%d)", rc);
    MFKV_CHECK(rres.blocks_restored == 2u, "expected 2 restored blocks, got %u", rres.blocks_restored);
    MFKV_CHECK(rres.inflight_waits >= 1u, "expected >= 1 in-flight barrier wait, got %u", rres.inflight_waits);
    MFKV_CHECK(std::fabs(rres.read_amp() - 1.0) < 1e-9, "expected read_amp == 1.0000, got %.6f", rres.read_amp());
    MFKV_CHECK(memcmp(dst_a.data(), ref_a.data(), kBlockBytes) == 0, "block A payload mismatch after barrier!");
    MFKV_CHECK(memcmp(dst_b.data(), ref_b.data(), kBlockBytes) == 0, "block B payload mismatch after barrier!");

    printf("  PASS: async_enqueue=%lld us (0 ms stall vs 30 ms write), inflight_waits=%u, 2/2 blocks bit-exact, read_amp=%.4f\n",
           static_cast<long long>(enq_us), rres.inflight_waits, rres.read_amp());
}

/* ============================================================================
 * TEST 3: Corrupted Block / Checksum Tamper Rejection Test
 * ============================================================================ */
static void test_3_corrupted_block_tamper_rejection() {
    printf("[Test 3] Corrupted block / checksum tamper rejection (bit-flip in .bkb cleanly rejected)...\n");

    TempCacheDir tmp("t3");
    static constexpr size_t   kBlockBytes = 65536u; /* 64 KiB */
    static constexpr uint64_t kModelTag   = 0x54414D5045523033ULL;

    std::vector<uint8_t> ref[3];
    std::vector<uint8_t> dst[3];
    BeMFlashHash128 hashes[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        ref[i].resize(kBlockBytes);
        dst[i].assign(kBlockBytes, 0xABu);
        fill_kv_pattern(ref[i].data(), kBlockBytes, 0x33330000ULL + i * 9999ULL);
        hashes[i] = BeMFlashHash128{ 0x1000000000000000ULL + i, 0x2000000000000000ULL + i };
    }

    char path0[640], path1[640], path2[640];
    {
        BeMFlashKvEngine engine;
        BeMFlashKvConfig cfg{};
        cfg.cache_dir     = tmp.path.c_str();
        cfg.use_direct_io = true;
        MFKV_CHECK(engine.init(cfg) == 0, "engine.init failed");

        for (uint32_t i = 0u; i < 3u; ++i) {
            be_ssd_iov_t iov = { ref[i].data(), kBlockBytes };
            MFKV_CHECK(engine.enqueue_4k_block_async(hashes[i], kModelTag, 4096u, &iov, 1u) == 0,
                       "enqueue %u failed", i);
        }
        engine.flush_all_pending();

        engine.block_file_path(hashes[0], path0, sizeof(path0));
        engine.block_file_path(hashes[1], path1, sizeof(path1));
        engine.block_file_path(hashes[2], path2, sizeof(path2));

        /* Sanity check: untampered chain restores 3/3 bit-exact. */
        be_ssd_iov_t diovs[3];
        BeMFlashBlockIoDesc chain[3];
        for (uint32_t i = 0u; i < 3u; ++i) {
            diovs[i] = { dst[i].data(), kBlockBytes };
            chain[i] = BeMFlashBlockIoDesc{ hashes[i], kModelTag, &diovs[i], 1u, static_cast<uint32_t>(kBlockBytes) };
        }
        BeMFlashChainRestoreResult ok_res{};
        MFKV_CHECK(engine.restore_4k_chain_iov(chain, 3u, &ok_res) == 0 && ok_res.blocks_restored == 3u,
                   "baseline untampered chain restore failed");

        /* Case A: Flip 1 single bit in middle of Block 1's .bkb payload! */
        MFKV_CHECK(flip_file_bit(path1, 32771), "failed to flip bit in block 1 .bkb");
        memset(dst[1].data(), 0xEE, kBlockBytes);

        BeMFlashChainRestoreResult tamper_res{};
        const int trc = engine.restore_4k_chain_iov(chain, 3u, &tamper_res);
        MFKV_CHECK(trc == -4, "expected -4 on tampered .bkb, got %d", trc);
        MFKV_CHECK(tamper_res.blocks_restored == 1u && tamper_res.first_miss_index == 1u &&
                   tamper_res.checksum_rejects == 1u,
                   "unexpected tamper chain result: restored=%u first_miss=%u rejects=%u",
                   tamper_res.blocks_restored, tamper_res.first_miss_index, tamper_res.checksum_rejects);
        MFKV_CHECK(memcmp(dst[0].data(), ref[0].data(), kBlockBytes) == 0, "untouched block 0 mismatch");
        /* Confirm corrupt destination buffer was cleanly zeroed! */
        bool all_zero = true;
        for (uint8_t byte : dst[1]) { if (byte != 0u) { all_zero = false; break; } }
        MFKV_CHECK(all_zero, "corrupt block 1 destination buffer was not zeroed on rejection!");
        MFKV_CHECK(engine.stats().checksum_rejects == 1u && engine.stats().corrupt_blocks_seen == 1u,
                   "engine checksum_rejects stat mismatch");

        /* Case B: Truncate Block 0's .bkb -> cleanly rejected without crash! */
        MFKV_CHECK(::truncate(path0, static_cast<off_t>(kBlockBytes / 2u)) == 0, "truncate block 0 failed");
        BeMFlashChainRestoreResult trunc_res{};
        const int qrc = engine.restore_4k_block_iov(hashes[0], kModelTag, &diovs[0], 1u, &trunc_res);
        MFKV_CHECK(qrc == -4 && trunc_res.blocks_restored == 0u && trunc_res.checksum_rejects == 1u,
                   "truncated .bkb not rejected cleanly (rc=%d)", qrc);
    }

    /* Case C: Cold reopen trailer bit-flip on Block 2 -> cleanly rejected on trailer digest verification! */
    struct stat st2{};
    MFKV_CHECK(::stat(path2, &st2) == 0 && st2.st_size > 64, "stat block 2 failed");
    MFKV_CHECK(flip_file_bit(path2, st2.st_size - 500), "flip bit in block 2 trailer failed");
    {
        BeMFlashKvEngine cold_engine;
        BeMFlashKvConfig cfg{};
        cfg.cache_dir     = tmp.path.c_str();
        cfg.use_direct_io = true;
        MFKV_CHECK(cold_engine.init(cfg) == 0, "cold_engine.init failed");
        be_ssd_iov_t iov2 = { dst[2].data(), kBlockBytes };
        BeMFlashChainRestoreResult cold_res{};
        const int crc = cold_engine.restore_4k_block_iov(hashes[2], kModelTag, &iov2, 1u, &cold_res);
        MFKV_CHECK(crc == -4 && cold_res.blocks_restored == 0u && cold_res.checksum_rejects == 1u,
                   "cold tampered trailer not rejected cleanly (rc=%d)", crc);
    }

    printf("  PASS: payload bit-flip, file truncation, and cold trailer tamper all cleanly rejected (-4, 0 crashes)\n");
}

/* ============================================================================
 * TEST 4: MFlashKV L+2 Dual-Stage Lookahead + Global Shared Pool + Prefill Warmup
 *         in be_expert_strata.h
 * ============================================================================ */

static void fill_expert_pattern(uint8_t* dst, uint32_t len, uint32_t layer, uint32_t expert) noexcept {
    fill_kv_pattern(dst, len, (static_cast<uint64_t>(layer) << 32u) ^ (static_cast<uint64_t>(expert) << 8u) ^ 0xE7E7ULL);
}

static bool verify_expert_bytes(const uint8_t* actual, uint32_t len, uint32_t layer, uint32_t expert) noexcept {
    if (!actual || len == 0u) return false;
    uint8_t expected[16384];
    if (len > sizeof(expected)) return false;
    fill_expert_pattern(expected, len, layer, expert);
    return memcmp(actual, expected, len) == 0;
}

static void test_4_strata_mflashkv_l2_global_pool_prefill_warmup() {
    printf("[Test 4] Strata MFlashKV: Global Shared Pool vs Partitioned + Prefill Warmup + L+2 Dual-Stage...\n");

    static constexpr uint32_t kLayers       = 12u;
    static constexpr uint32_t kExperts      = 64u;
    static constexpr uint32_t kExpertBytes  = 16384u; /* 16 KiB each, 512 B & 4K aligned */

    TempCacheDir tmp("t4_strata");
    std::string shard_path = tmp.path + "/moe_experts.bin";
    std::vector<BeStrataExpertDesc> descs(kLayers * kExperts);
    {
        std::vector<uint8_t> blob(static_cast<size_t>(kLayers) * kExperts * kExpertBytes, 0u);
        for (uint32_t l = 0u; l < kLayers; ++l) {
            for (uint32_t e = 0u; e < kExperts; ++e) {
                const size_t flat = static_cast<size_t>(l) * kExperts + e;
                const uint64_t off = flat * kExpertBytes;
                fill_expert_pattern(blob.data() + off, kExpertBytes, l, e);
                descs[flat] = BeStrataExpertDesc::make_contiguous(
                    l, e, BeStrataCodec::NVFP4, 0u, off, kExpertBytes
                );
            }
        }
        FILE* f = fopen(shard_path.c_str(), "wb");
        MFKV_CHECK(f != nullptr, "failed to create MoE shard file");
        if (f) {
            MFKV_CHECK(fwrite(blob.data(), 1u, blob.size(), f) == blob.size(), "shard write failed");
            fclose(f);
        }
    }

    auto register_all = [&](BeStrataStore& s) {
        MFKV_CHECK(s.register_shard_file(shard_path.c_str()) == 0, "register_shard_file failed");
        for (const auto& d : descs) MFKV_CHECK(s.register_expert(d), "register_expert failed");
    };

    /* ---- Part 4A: Global Shared Cross-Layer Pool vs Equal Per-Layer Partitioning (Skewed MoE) ---- */
    {
        static constexpr uint32_t kHotSlots = 72u; /* 72 / 12 = 6 slots/layer if equally partitioned! */
        /* Skewed workload: L0 & L1 each need 20 hot experts (40 total); L2..L11 each need 2 hot experts
         * (20 total). Total working set = 60 <= 72 hot slots!
         * Rigid equal partitioning gives L0 & L1 only 6 slots each -> severe thrashing!
         * Global shared pool dynamically shifts slots to L0 & L1 -> near 100% hit rate! */
        BeStrataBudgetPlan plan_global{};
        plan_global.streaming_mode        = true;
        plan_global.slot_stride_bytes     = kExpertBytes;
        plan_global.hot_slots             = kHotSlots;
        plan_global.protected_slots       = 58u;
        plan_global.probation_slots       = 14u;
        plan_global.prefetch_slots        = 8u;
        plan_global.bounce_slots          = 1u;
        plan_global.total_experts         = kLayers * kExperts;
        plan_global.global_shared_pool    = true;

        BeStrataBudgetPlan plan_part = plan_global;
        plan_part.global_shared_pool   = false;
        plan_part.per_layer_slot_quota = kHotSlots / kLayers;

        BeStrataStore store_global, store_part;
        MFKV_CHECK(store_global.init_with_plan(plan_global, kLayers, kExperts, false) == 0, "global init failed");
        MFKV_CHECK(store_part.init_with_plan(plan_part, kLayers, kExperts, false) == 0, "part init failed");
        register_all(store_global);
        register_all(store_part);

        /* Verify pin_expert immunity in global shared pool! */
        store_global.pin_expert(2u, 0u);
        MFKV_CHECK(store_global.preload_pinned() == 1u, "preload_pinned failed");

        for (uint32_t step = 0u; step < 300u; ++step) {
            for (uint32_t l = 0u; l < kLayers; ++l) {
                uint32_t batch[4];
                if (l < 2u) {
                    /* High-skew layers: 20 hot experts cycled across requests */
                    for (uint32_t k = 0u; k < 4u; ++k) batch[k] = (step * 4u + k) % 20u;
                } else {
                    /* Low-skew layers: only 2 hot experts */
                    batch[0] = 0u; batch[1] = 1u; batch[2] = 0u; batch[3] = 1u;
                }
                int32_t sg[4], sp[4];
                const uint8_t* pg[4];
                const uint8_t* pp[4];
                MFKV_CHECK(store_global.materialize_batch(l, batch, 4u, sg, pg) == 0, "global mat failed");
                MFKV_CHECK(store_part.materialize_batch(l, batch, 4u, sp, pp) == 0, "part mat failed");
            }
        }

        const double hr_global = store_global.stats().hot_hit_rate();
        const double hr_part   = store_part.stats().hot_hit_rate();
        const uint32_t l0_res_global = store_global.layer_resident_count(0u);
        const uint32_t l0_res_part   = store_part.layer_resident_count(0u);

        MFKV_CHECK(store_global.is_global_shared_pool() && !store_part.is_global_shared_pool(),
                   "pool mode flag mismatch");
        MFKV_CHECK(l0_res_global >= 18u && l0_res_part <= 6u,
                   "expected global pool to allocate >=18 slots to skewed L0 (got %u vs part %u)",
                   l0_res_global, l0_res_part);
        MFKV_CHECK(hr_global >= 0.95 && hr_global > hr_part + 0.10,
                   "global shared pool (%.2f%%) failed to decisively beat equal per-layer (%.2f%%)!",
                   hr_global * 100.0, hr_part * 100.0);
        MFKV_CHECK(store_global.host_slot_table()[2u * kExperts + 0u] >= 0,
                   "pinned expert (2,0) was evicted from global shared pool!");

        /* Verify B=128 concurrent requests sharing unified global pool via materialize_batched_requests! */
        std::vector<uint32_t> req128(128u * 2u);
        std::vector<int32_t>  slots128(128u * 2u, -1);
        std::vector<const uint8_t*> ptrs128(128u * 2u, nullptr);
        for (uint32_t b = 0u; b < 128u; ++b) {
            req128[b * 2u + 0u] = b % 20u;
            req128[b * 2u + 1u] = (b + 7u) % 20u;
        }
        MFKV_CHECK(store_global.materialize_batched_requests(0u, req128.data(), 128u, 2u,
                                                             slots128.data(), ptrs128.data()) == 0,
                   "B=128 materialize_batched_requests failed");
        for (uint32_t b = 0u; b < 128u; ++b) {
            MFKV_CHECK(verify_expert_bytes(ptrs128[b * 2u], kExpertBytes, 0u, req128[b * 2u]),
                       "B=128 payload mismatch at req %u", b);
        }

        printf("  [4A] Global Shared Pool: %.1f%% hit (L0=%u slots) vs Equal Partition: %.1f%% hit (L0=%u slots), B=128 OK\n",
               hr_global * 100.0, l0_res_global, hr_part * 100.0, l0_res_part);
    }

    /* ---- Part 4B: Prefill Routing Warmup (`warm_from_prefill_histogram`) ---- */
    {
        BeStrataBudgetPlan plan{};
        plan.streaming_mode        = true;
        plan.slot_stride_bytes     = kExpertBytes;
        plan.hot_slots             = 48u;
        plan.protected_slots       = 38u;
        plan.probation_slots       = 10u;
        plan.prefetch_slots        = 8u;
        plan.bounce_slots          = 1u;
        plan.total_experts         = kLayers * kExperts;
        plan.global_shared_pool    = true;

        BeStrataStore store;
        MFKV_CHECK(store.init_with_plan(plan, kLayers, kExperts, false) == 0, "warmup store init failed");
        register_all(store);

        /* Prefill histogram: 48 hottest (layer, expert) pairs across layers (skewed: L0 has 12, L1..L9 have 4 each). */
        std::vector<uint32_t> hist(kLayers * kExperts, 0u);
        for (uint32_t e = 0u; e < 12u; ++e) hist[0u * kExperts + e] = 200u - e * 5u;
        for (uint32_t l = 1u; l < 10u; ++l) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                hist[l * kExperts + (l * 3u + k) % kExperts] = 120u - l * 4u - k;
            }
        }

        const BeStrataPrefillWarmupResult wres = store.warm_from_prefill_histogram(hist.data(), hist.size());
        MFKV_CHECK(wres.warmed_slots == 48u, "expected 48 warmed slots, got %u", wres.warmed_slots);
        MFKV_CHECK(wres.bytes_loaded == 48ULL * kExpertBytes, "warmup bytes_loaded mismatch");
        MFKV_CHECK(store.stats().prefill_warmed_slots == 48u, "stats prefill_warmed_slots mismatch");

        /* Decode Token 0: EVERY prefill-hot expert must hit immediately in VRAM with 0 extra SSD reads! */
        const uint64_t reads_before = store.stats().ssd_reads_issued;
        for (uint32_t l = 0u; l < 10u; ++l) {
            uint32_t ids[4];
            for (uint32_t k = 0u; k < 4u; ++k) ids[k] = (l == 0u) ? k : ((l * 3u + k) % kExperts);
            int32_t slots[4] = {};
            uint32_t misses[4] = {};
            const uint32_t n_miss = store.resolve_batch(l, ids, 4u, slots, misses);
            MFKV_CHECK(n_miss == 0u, "decode token-0 had %u misses at L=%u after prefill warmup!", n_miss, l);
            const uint8_t* ptrs[4] = {};
            MFKV_CHECK(store.materialize_batch(l, ids, 4u, slots, ptrs) == 0, "token-0 mat failed");
            for (uint32_t k = 0u; k < 4u; ++k) {
                MFKV_CHECK(verify_expert_bytes(ptrs[k], kExpertBytes, l, ids[k]),
                           "warmed expert payload mismatch at L=%u E=%u", l, ids[k]);
            }
        }
        MFKV_CHECK(store.stats().ssd_reads_issued == reads_before,
                   "decode token-0 issued %llu extra SSD reads after prefill warmup!",
                   static_cast<unsigned long long>(store.stats().ssd_reads_issued - reads_before));

        printf("  [4B] Prefill Warmup: warmed=%u/48 slots, decode token-0 misses=0, extra_ssd_reads=0\n",
               wres.warmed_slots);
    }

    /* ---- Part 4C: Deterministic L+2 Dual-Stage Lookahead (Direct + Zero-Alloc Co-Activation + 2x Overlap) ---- */
    {
        BeStrataBudgetPlan plan{};
        plan.streaming_mode        = true;
        plan.slot_stride_bytes     = kExpertBytes;
        plan.hot_slots             = 64u;
        plan.protected_slots       = 51u;
        plan.probation_slots       = 13u;
        plan.prefetch_slots        = 16u; /* holds concurrent L+1 and L+2 overlap windows cleanly */
        plan.bounce_slots          = 1u;
        plan.total_experts         = kLayers * kExperts;
        plan.global_shared_pool    = true;

        BeStrataStore store;
        MFKV_CHECK(store.init_with_plan(plan, kLayers, kExperts, true) == 0, "L+2 store init failed");
        register_all(store);
        store.start_worker_if_needed();

        BeStrataLookaheadRouter router;
        router.init(&store, kLayers, kExperts, 2u);

        /* Deterministic cold routing schedule across layers 0..11 (4 experts/layer). */
        uint32_t route[kLayers][4];
        for (uint32_t l = 0u; l < kLayers; ++l) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                route[l][k] = (l * 5u + k * 7u + 11u) % kExperts;
            }
        }

        /* Lightweight L+2 router projection weights W_l2 [E, D] predicting route[l+2][0..1] from x_L! */
        static constexpr uint32_t kProjDim = 8u;
        std::vector<float> W_l2(kLayers * kExperts * kProjDim, 0.0f);
        float x_L[kProjDim] = { 1.0f, 0.5f, -0.25f, 0.75f, 0.2f, -0.4f, 0.8f, 0.3f };
        for (uint32_t l = 0u; l + 2u < kLayers; ++l) {
            float* Wl = W_l2.data() + static_cast<size_t>(l) * kExperts * kProjDim;
            /* Align rows for route[l+2][0] and route[l+2][1] positively with x_L! */
            for (uint32_t d = 0u; d < kProjDim; ++d) {
                Wl[route[l + 2u][0] * kProjDim + d] = 2.0f * x_L[d];
                Wl[route[l + 2u][1] * kProjDim + d] = 1.5f * x_L[d];
            }
        }

        /* Step 1: Online training of (L, e_L) -> (L+2, e_{L+2}) co-activation table with 0 heap allocs! */
        uint64_t train_heap_allocs = 0u;
        {
            HeapTrackGuard zero_train_heap;
            for (uint32_t pass = 0u; pass < 3u; ++pass) {
                router.reset_sequence();
                for (uint32_t l = 0u; l < kLayers; ++l) {
                    router.observe_routing(l, route[l], 4u);
                }
            }
            uint32_t coact_pred[4] = {};
            const uint32_t n_pred = router.predict_l2_coactivation(0u, route[0], 4u, 4u, coact_pred);
            MFKV_CHECK(n_pred == 4u, "expected 4 co-activation predictions for L=0->L=2, got %u", n_pred);
            train_heap_allocs = zero_train_heap.allocs();
        }
        MFKV_CHECK(train_heap_allocs == 0u,
                   "L+2 co-activation online training performed %llu heap allocs (expected 0!)",
                   static_cast<unsigned long long>(train_heap_allocs));
        MFKV_CHECK(router.l2_transitions_trained > 0u, "expected l2_transitions_trained > 0");

        /* Step 2: Execute layers 0..11 with deterministic L+2 dual-stage lookahead (2 direct + 2 coact),
         * proving 0 heap allocs on submit_lookahead_l2 AND true 2x overlap window (L+2 stays staged
         * uninterrupted while L+1 executes, yielding 0 extra SSD reads when L+2 arrives!). */
        uint32_t overlap_verified_layers = 0u;
        uint32_t zero_io_l2_layers       = 0u;
        uint64_t total_l2_direct         = 0u;
        uint64_t total_l2_coact          = 0u;
        uint64_t l2_submit_heap_allocs   = 0u;

        for (uint32_t l = 0u; l < kLayers; ++l) {
            /* Before layer l executes, issue L+2 dual-stage lookahead for target = l + 2! */
            if (l + 2u < kLayers) {
                HeapTrackGuard zero_submit_heap;
                uint32_t direct_ids[2] = {};
                const uint32_t n_dir = router.predict_l2_from_projection_f32(
                    x_L, W_l2.data() + static_cast<size_t>(l) * kExperts * kProjDim,
                    kProjDim, 2u, direct_ids
                );
                MFKV_CHECK(n_dir == 2u, "direct L+2 projection failed at L=%u", l);

                BeStrataL2SubmitResult det{};
                (void)router.submit_lookahead_l2(l, direct_ids, n_dir, route[l], 4u, 2u, &det);
                MFKV_CHECK(det.target_layer == l + 2u && det.overlap_layers == 2u,
                           "L+2 submit detail mismatch at L=%u", l);
                total_l2_direct += det.direct_enqueued;
                total_l2_coact  += det.coact_enqueued;
                l2_submit_heap_allocs += zero_submit_heap.allocs();
            }

            if (l >= 2u) {
                /* Layer l was prefetched TWO layers ago (at l-2)! Collect & verify 0 extra disk reads! */
                const uint32_t promoted = router.collect(l);
                MFKV_CHECK(promoted == 4u, "L=%u expected 4 promoted L+2 prefetches, got %u", l, promoted);
                const uint64_t reads_before = store.stats().ssd_reads_issued;
                int32_t slots[4] = {};
                const uint8_t* ptrs[4] = {};
                MFKV_CHECK(store.materialize_batch(l, route[l], 4u, slots, ptrs) == 0,
                           "materialize L=%u failed", l);
                if (store.stats().ssd_reads_issued == reads_before) ++zero_io_l2_layers;
                MFKV_CHECK(store.stats().ssd_reads_issued == reads_before,
                           "L=%u issued extra SSD reads despite L+2 lookahead!", l);
                for (uint32_t k = 0u; k < 4u; ++k) {
                    MFKV_CHECK(verify_expert_bytes(ptrs[k], kExpertBytes, l, route[l][k]),
                               "L+2 prefetched payload mismatch at L=%u E=%u", l, route[l][k]);
                }
            } else {
                int32_t slots[4] = {};
                const uint8_t* ptrs[4] = {};
                MFKV_CHECK(store.materialize_batch(l, route[l], 4u, slots, ptrs) == 0,
                           "warmup layer L=%u materialize failed", l);
            }

            /* Verify 2x overlap window: while layer `l` just finished, the L+2 prefetch submitted at
             * `l - 1` (targeting `l + 1`) remained staged undisturbed across layer `l`! */
            if (l >= 1u && l + 1u < kLayers) {
                if (store.count_staged_for_layer(l + 1u) == 4u) {
                    ++overlap_verified_layers;
                }
            }
        }

        MFKV_CHECK(l2_submit_heap_allocs == 0u,
                   "submit_lookahead_l2 performed %llu heap allocs (expected 0!)",
                   static_cast<unsigned long long>(l2_submit_heap_allocs));
        MFKV_CHECK(zero_io_l2_layers == (kLayers - 2u),
                   "expected all %u L+2 layers to execute with 0 extra disk I/O, got %u",
                   kLayers - 2u, zero_io_l2_layers);
        MFKV_CHECK(overlap_verified_layers == (kLayers - 2u),
                   "expected %u verified 2-layer overlap windows, got %u",
                   kLayers - 2u, overlap_verified_layers);
        MFKV_CHECK(total_l2_direct == 20u && total_l2_coact == 20u,
                   "expected 20 direct + 20 co-activation L+2 prefetches, got %llu + %llu",
                   static_cast<unsigned long long>(total_l2_direct),
                   static_cast<unsigned long long>(total_l2_coact));

        printf("  [4C] L+2 Dual-Stage Lookahead: direct=%llu + coact=%llu, 2x_overlap=%u/%u layers, 0-IO=%u/%u, heap_allocs=0\n",
               static_cast<unsigned long long>(total_l2_direct),
               static_cast<unsigned long long>(total_l2_coact),
               overlap_verified_layers, kLayers - 2u,
               zero_io_l2_layers, kLayers - 2u);
    }

    printf("  PASS: MFlashKV Global Pool + Prefill Warmup + L+2 Dual-Stage Lookahead all verified!\n");
}

} /* anonymous namespace */

int main() {
    printf("=== BloodEngine Wave 14F MFlashKV Co-Design Test Suite ===\n");
    test_1_multiturn_agent_zero_ram_growth();
    test_2_inflight_flush_coherence();
    test_3_corrupted_block_tamper_rejection();
    test_4_strata_mflashkv_l2_global_pool_prefill_warmup();

    if (g_failures == 0) {
        printf("=== ALL 4 MFLASHKV TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    fprintf(stderr, "=== MFLASHKV TEST SUITE FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
}
