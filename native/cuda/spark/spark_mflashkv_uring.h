/*
 * spark_mflashkv_uring.h — Asynchronous Terminal-Wait 4K-Block SSD Prefix Cache Engine
 *                          (Linux raw io_uring O_DIRECT + STATX_DIOALIGN, macOS F_NOCACHE fallback,
 *                          fixed 4 MiB prefaulted bounce ring with 0 B heap growth, PR #58 8-lane
 *                          128-bit streaming checksum, and 64 B ConnectX-7 RoCEv2 remote fetch ABI).
 *
 * Clean-room header-only C++17 implementation applying MiniMax MFlashKV co-design to BloodEngine:
 *   1. Zero-RAM-Growth / Bypass Host DRAM:
 *      - Strictly fixed 4 MiB prefaulted (`MADV_POPULATE_WRITE`) aligned bounce ring
 *        (`BE_MFKV_BOUNCE_SLOTS = 4` x `1 MiB` = 4 MiB total hard ceiling) + `POSIX_FADV_DONTNEED`.
 *      - Fixed-size mmap-backed open-addressed block index (`BE_MFKV_INDEX_CAP = 2048` slots) and
 *        bounded flush ring (`BE_MFKV_FLUSH_Q_CAP = 32` slots): 0 B heap growth across 100+ turns.
 *   2. Asynchronous Terminal-Wait Background Flush Queue:
 *      - Enqueues immutable 4K-token KV delta blocks (`blocks/<hash128>.bkb`) into a bounded ring
 *        drained by a dedicated background writer thread using `IORING_OP_WRITE_FIXED` (`O_DIRECT`)
 *        during tool-call terminal-wait pauses (0 ms user-visible save stall).
 *      - Strict `flush_pending(block_hash)` coherence barrier when Turn N+1 requests an in-flight block.
 *   3. Zero-Concat Direct Scatter-Gather Restore (`restore_4k_chain_iov`):
 *      - Offset-0 payload + 512 B self-describing trailer layout ensures payload is always DIO-aligned.
 *      - Restores untouched earlier 4K KV blocks directly into destination paged-KV / VMM slab
 *        pointers via batched `IORING_OP_READ_FIXED` with PR #58 8-lane streaming 128-bit checksum
 *        (`be_ssd_sum_128_update` / `be_ssd_mix_64_update`) verification and `read_amp == 1.0000`
 *        (`512 B` `STATX_DIOALIGN` aligned).
 *   4. Disaggregated 200G RoCEv2 Remote-NVMe Descriptor (`BeMFlashRemoteFetchDesc`, exact 64 B):
 *      - Clean cacheline-aligned ABI descriptor for GPU-driven / proxy-thread fetching of cold
 *        4K KV blocks or cold MoE experts from sibling Sparks over ConnectX-7.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_SPARK_MFLASHKV_URING_H
#define BLOODENGINE_SPARK_MFLASHKV_URING_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__)
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#if defined(__has_include)
#if __has_include(<sys/syscall.h>)
#include <sys/syscall.h>
#endif
#if __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>) && __has_include(<poll.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/uio.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#define BE_MFKV_HAS_RAW_URING 1
#endif
#endif
#endif
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

#include "be_ssd_cache.h"

/* ============================================================================
 * 1. Core Constants & Fixed Memory-Ceiling Contracts
 * ============================================================================ */

inline constexpr uint32_t BE_MFKV_BLOCK_TOKENS           = 4096u;
inline constexpr uint32_t BE_MFKV_BOUNCE_SLOTS           = 4u;
inline constexpr uint32_t BE_MFKV_MAX_WRITE_BOUNCE_SLOTS = 3u; /* >= 1 slot always reserved for reader */
inline constexpr size_t   BE_MFKV_BOUNCE_SLOT_BYTES      = (1u << 20); /* 1 MiB per slot */
inline constexpr size_t   BE_MFKV_BOUNCE_TOTAL_BYTES     = BE_MFKV_BOUNCE_SLOTS * BE_MFKV_BOUNCE_SLOT_BYTES; /* 4 MiB */
inline constexpr uint32_t BE_MFKV_FLUSH_Q_CAP            = 32u;
inline constexpr uint32_t BE_MFKV_INDEX_CAP              = 2048u; /* power of 2: 8.38M tokens fixed index */
inline constexpr uint32_t BE_MFKV_MAX_IOVS               = 32u;
inline constexpr uint32_t BE_MFKV_MAX_CHAIN_BATCH        = 32u;
inline constexpr uint32_t BE_MFKV_DEFAULT_DIO_ALIGN      = 512u;
inline constexpr uint32_t BE_MFKV_PAGE_ALIGN             = 4096u;
inline constexpr uint32_t BE_MFKV_TRAILER_MAGIC          = 0x31464D42u; /* 'BMF1' */
inline constexpr uint32_t BE_MFKV_TRAILER_VERSION        = 1u;
inline constexpr uint32_t BE_MFKV_TRAILER_BYTES          = 512u;

/* ============================================================================
 * 2. Disaggregated 200G RoCEv2 Remote-NVMe Descriptor (Exact 64 B ABI)
 * ============================================================================ */

enum BeMFlashRemoteKind : uint8_t {
    BE_MFKV_REMOTE_KV_BLOCK_4K = 0u, /* Cold 4K-token KV delta block */
    BE_MFKV_REMOTE_MOE_EXPERT  = 1u  /* Cold MoE expert weight slab */
};

enum BeMFlashRemoteFlags : uint16_t {
    BE_MFKV_RFLAG_NONE         = 0u,
    BE_MFKV_RFLAG_RDMA_READ    = 1u << 0, /* One-sided RDMA READ from peer NVMe staging MR */
    BE_MFKV_RFLAG_RDMA_WRITE   = 1u << 1, /* Peer proxy reads NVMe -> RDMA WRITE to local dst_va */
    BE_MFKV_RFLAG_VERIFY_128B  = 1u << 2, /* Verify 128-bit streaming checksum on completion */
    BE_MFKV_RFLAG_GPU_DOORBELL = 1u << 3  /* Signal GPU completion mailbox via inline RDMA trailer */
};

struct alignas(64) BeMFlashRemoteFetchDesc {
    uint64_t block_hash_lo;  /*  0..7:  128-bit block hash lo (or (layer<<32)|expert for MoE) */
    uint64_t block_hash_hi;  /*  8..15: 128-bit block hash hi (or model_tag for MoE) */
    uint64_t dst_va;         /* 16..23: Local destination GPU/UMA VA (paged-KV slab or hot slot) */
    uint64_t remote_offset;  /* 24..31: Remote file/slab byte offset (DIO-aligned) */
    uint32_t dst_lkey;       /* 32..35: ConnectX-7 MR lkey for local destination buffer */
    uint32_t remote_rkey;    /* 36..39: ConnectX-7 MR rkey on sibling Spark (if direct RDMA) */
    uint32_t byte_length;    /* 40..43: Payload byte length to transfer */
    uint32_t peer_rank;      /* 44..47: Sibling Spark rank target (0..3) */
    uint32_t req_seq_id;     /* 48..51: Monotonic sequence ID for GPU/proxy completion trailer */
    uint16_t flags;          /* 52..53: BeMFlashRemoteFlags bitmask */
    uint8_t  kind;           /* 54:     BeMFlashRemoteKind (KV_BLOCK_4K or MOE_EXPERT) */
    uint8_t  rail_mask;      /* 55:     ConnectX-7 dual-port 200G rail selection bitmask */
    uint64_t completion_va;  /* 56..63: Local UMA completion mailbox VA (atomic u64 written on done) */
};

#if defined(__cplusplus)
static_assert(sizeof(BeMFlashRemoteFetchDesc) == 64u, "BeMFlashRemoteFetchDesc must be exactly 64 bytes");
static_assert(alignof(BeMFlashRemoteFetchDesc) == 64u, "BeMFlashRemoteFetchDesc must be 64-byte aligned");
#else
_Static_assert(sizeof(BeMFlashRemoteFetchDesc) == 64u, "BeMFlashRemoteFetchDesc must be exactly 64 bytes");
#endif

/* ============================================================================
 * 3. Content-Addressed 128-Bit 4K Block Hash & Self-Describing 512 B Trailer
 * ============================================================================ */

struct BeMFlashHash128 {
    uint64_t lo = 0u;
    uint64_t hi = 0u;

    bool operator==(const BeMFlashHash128& o) const noexcept { return lo == o.lo && hi == o.hi; }
    bool operator!=(const BeMFlashHash128& o) const noexcept { return !(*this == o); }
    bool is_zero() const noexcept { return lo == 0u && hi == 0u; }
};

inline BeMFlashRemoteFetchDesc be_mfkv_make_remote_kv_desc(
    BeMFlashHash128 hash,
    void*           local_dst_ptr,
    uint32_t        dst_lkey,
    uint32_t        byte_length,
    uint32_t        peer_rank,
    uint32_t        req_seq_id,
    uint64_t*       completion_mailbox = nullptr,
    uint8_t         rail_mask          = 0x03u,
    uint16_t        flags              = static_cast<uint16_t>(
        BE_MFKV_RFLAG_RDMA_WRITE | BE_MFKV_RFLAG_VERIFY_128B | BE_MFKV_RFLAG_GPU_DOORBELL)
) noexcept {
    BeMFlashRemoteFetchDesc d{};
    d.block_hash_lo = hash.lo;
    d.block_hash_hi = hash.hi;
    d.dst_va        = reinterpret_cast<uint64_t>(local_dst_ptr);
    d.remote_offset = 0u;
    d.dst_lkey      = dst_lkey;
    d.remote_rkey   = 0u;
    d.byte_length   = byte_length;
    d.peer_rank     = peer_rank;
    d.req_seq_id    = req_seq_id;
    d.flags         = flags;
    d.kind          = BE_MFKV_REMOTE_KV_BLOCK_4K;
    d.rail_mask     = rail_mask;
    d.completion_va = reinterpret_cast<uint64_t>(completion_mailbox);
    return d;
}

inline BeMFlashRemoteFetchDesc be_mfkv_make_remote_expert_desc(
    uint32_t  layer_idx,
    uint32_t  expert_idx,
    uint64_t  model_tag,
    void*     local_dst_ptr,
    uint32_t  dst_lkey,
    uint64_t  remote_offset,
    uint32_t  byte_length,
    uint32_t  peer_rank,
    uint32_t  req_seq_id,
    uint64_t* completion_mailbox = nullptr,
    uint8_t   rail_mask          = 0x03u,
    uint16_t  flags              = static_cast<uint16_t>(
        BE_MFKV_RFLAG_RDMA_READ | BE_MFKV_RFLAG_GPU_DOORBELL)
) noexcept {
    BeMFlashRemoteFetchDesc d{};
    d.block_hash_lo = (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(expert_idx);
    d.block_hash_hi = model_tag;
    d.dst_va        = reinterpret_cast<uint64_t>(local_dst_ptr);
    d.remote_offset = remote_offset;
    d.dst_lkey      = dst_lkey;
    d.remote_rkey   = 0u;
    d.byte_length   = byte_length;
    d.peer_rank     = peer_rank;
    d.req_seq_id    = req_seq_id;
    d.flags         = flags;
    d.kind          = BE_MFKV_REMOTE_MOE_EXPERT;
    d.rail_mask     = rail_mask;
    d.completion_va = reinterpret_cast<uint64_t>(completion_mailbox);
    return d;
}

/* Compute prefix-chained 128-bit content-addressed hash for a 4K-token KV delta block using
 * be_ssd_mix_64_update + be_ssd_hash_tokens_128 (collision-resistant across prefix history). */
inline BeMFlashHash128 be_mfkv_hash_4k_block(
    BeMFlashHash128 prev_hash,
    uint32_t        block_idx,
    uint64_t        model_tag,
    const int32_t*  tokens,
    size_t          n_tokens
) noexcept {
    uint64_t meta[5] = {
        prev_hash.lo,
        prev_hash.hi,
        model_tag,
        static_cast<uint64_t>(block_idx),
        static_cast<uint64_t>(n_tokens)
    };
    be_ssd_mix_state_t mix_st;
    be_ssd_mix_64_init(&mix_st, sizeof(meta) + n_tokens * sizeof(int32_t));
    be_ssd_mix_64_update(&mix_st, meta, sizeof(meta));
    if (tokens && n_tokens > 0u) {
        be_ssd_mix_64_update(&mix_st, tokens, n_tokens * sizeof(int32_t));
    }
    const uint64_t mix_lo = be_ssd_mix_64_final(&mix_st);

    uint64_t tok_lo = 0u, tok_hi = 0u;
    if (tokens && n_tokens > 0u) {
        be_ssd_hash_tokens_128(tokens, n_tokens, model_tag ^ prev_hash.hi ^ block_idx, &tok_lo, &tok_hi);
    } else {
        tok_lo = be_ssd_fmix_64(prev_hash.lo ^ model_tag ^ block_idx);
        tok_hi = be_ssd_fmix_64(prev_hash.hi ^ ~model_tag ^ (static_cast<uint64_t>(block_idx) << 17u));
    }

    BeMFlashHash128 out{};
    out.lo = mix_lo ^ be_ssd_rotl64(tok_lo, 19u);
    out.hi = tok_hi ^ be_ssd_fmix_64(mix_lo ^ prev_hash.hi ^ (static_cast<uint64_t>(block_idx) * 0x9E3779B97F4A7C15ULL));
    if (out.is_zero()) out.lo = 1u;
    return out;
}

struct alignas(64) BeMFlashBlockTrailer {
    uint32_t magic;
    uint32_t version;
    uint64_t hash_lo;
    uint64_t hash_hi;
    uint64_t model_tag;
    uint64_t payload_bytes;
    uint64_t aligned_payload;
    uint64_t payload_sum_lo;
    uint64_t payload_sum_hi;
    uint32_t token_count;
    uint32_t dio_align;
    uint64_t trailer_mix64; /* be_ssd_mix_64 over the 72 header bytes preceding this field */
    uint8_t  pad[BE_MFKV_TRAILER_BYTES - 80u];
};

static_assert(sizeof(BeMFlashBlockTrailer) == BE_MFKV_TRAILER_BYTES,
              "BeMFlashBlockTrailer must be exactly 512 bytes");

inline uint64_t be_mfkv_trailer_digest(const BeMFlashBlockTrailer& tr) noexcept {
    be_ssd_mix_state_t st;
    const size_t prefix_len = offsetof(BeMFlashBlockTrailer, trailer_mix64);
    be_ssd_mix_64_init(&st, prefix_len);
    be_ssd_mix_64_update(&st, &tr, prefix_len);
    return be_ssd_mix_64_final(&st);
}

inline uint64_t be_mfkv_align_up_u64(uint64_t v, uint64_t align) noexcept {
    if (align <= 1u) return v;
    const uint64_t mask = align - 1u;
    return (v + mask) & ~mask;
}

/* ============================================================================
 * 4. Low-Level Prefaulting, STATX_DIOALIGN Probing & Raw Linux io_uring
 * ============================================================================ */

inline void be_mfkv_prefault_mem(void* ptr, size_t bytes) noexcept {
    if (!ptr || bytes == 0u) return;
#if defined(__linux__)
    if (bytes >= (2u << 20)) {
        (void)::madvise(ptr, bytes, MADV_HUGEPAGE);
    }
    if (::madvise(ptr, bytes, MADV_POPULATE_WRITE) == 0) {
        return;
    }
#endif
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(ptr);
    for (size_t off = 0u; off < bytes; off += BE_MFKV_PAGE_ALIGN) {
        vp[off] = 0u;
    }
    vp[bytes - 1u] = 0u;
}

inline uint32_t be_mfkv_query_dio_align(int fd) noexcept {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(__NR_statx) && defined(AT_EMPTY_PATH)
    if (fd >= 0) {
        struct statx stx;
        memset(&stx, 0, sizeof(stx));
        if (::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
            (stx.stx_mask & STATX_DIOALIGN) != 0u &&
            stx.stx_dio_offset_align > 0u && stx.stx_dio_mem_align > 0u) {
            uint32_t a = stx.stx_dio_offset_align;
            if (stx.stx_dio_mem_align > a) a = stx.stx_dio_mem_align;
            if (a >= 512u && a <= 65536u && (a & (a - 1u)) == 0u) return a;
        }
    }
#else
    (void)fd;
#endif
    return BE_MFKV_DEFAULT_DIO_ALIGN;
}

inline int be_mfkv_open_file(const char* path, bool for_write, bool want_dio, bool* out_used_dio = nullptr) noexcept {
    if (out_used_dio) *out_used_dio = false;
    if (!path || !path[0]) return -1;
    int flags = for_write ? (O_WRONLY | O_CREAT | O_TRUNC) : O_RDONLY;
    bool tried_dio = false;
#if defined(__linux__) && defined(O_DIRECT)
    if (want_dio) {
        flags |= O_DIRECT;
        tried_dio = true;
    }
#endif
    int fd = ::open(path, flags, 0644);
#if defined(__linux__) && defined(O_DIRECT)
    if (fd < 0 && tried_dio && (errno == EINVAL || errno == EPERM)) {
        flags &= ~O_DIRECT;
        tried_dio = false;
        fd = ::open(path, flags, 0644);
    }
#endif
    if (fd < 0) return -1;
#if defined(__APPLE__)
    if (want_dio) {
#ifdef F_NOCACHE
        (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
        tried_dio = true;
    }
#endif
    if (out_used_dio) *out_used_dio = tried_dio;
    return fd;
}

inline void be_mfkv_fadvise_dontneed(int fd) noexcept {
#if defined(__linux__)
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#else
    (void)fd;
#endif
}

inline bool be_mfkv_pwrite_exact(int fd, const void* buf, size_t len, uint64_t off) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0u;
    while (done < len) {
        ssize_t n = 0;
        do {
            n = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
        } while (n < 0 && errno == EINTR);
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

inline bool be_mfkv_pread_exact(int fd, void* buf, size_t len, uint64_t off) noexcept {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0u;
    while (done < len) {
        ssize_t n = 0;
        do {
            n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        } while (n < 0 && errno == EINTR);
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

#if defined(BE_MFKV_HAS_RAW_URING)
/* Zero-dependency raw Linux io_uring context supporting BOTH IORING_OP_WRITE_FIXED and
 * batched IORING_OP_READ_FIXED over the fixed 4 MiB registered bounce ring (+ optional VMM slab). */
struct BeMFlashUringCtx {
    static constexpr uint32_t MAX_REG_BUFS = BE_MFKV_BOUNCE_SLOTS + 1u; /* 4 bounce + 1 optional VMM slab */

    int                  fd           = -1;
    uint32_t             sq_entries   = 0u;
    uint32_t             cq_entries   = 0u;
    void*                sq_ptr       = nullptr;
    size_t               sq_map_sz    = 0u;
    void*                cq_ptr       = nullptr;
    size_t               cq_map_sz    = 0u;
    struct io_uring_sqe* sqes         = nullptr;
    size_t               sqes_sz      = 0u;
    uint32_t*            sq_head      = nullptr;
    uint32_t*            sq_tail      = nullptr;
    uint32_t*            sq_mask      = nullptr;
    uint32_t*            sq_array     = nullptr;
    uint32_t*            cq_head      = nullptr;
    uint32_t*            cq_tail      = nullptr;
    uint32_t*            cq_mask      = nullptr;
    struct io_uring_cqe* cqes         = nullptr;
    struct iovec         reg_iovs[MAX_REG_BUFS] = {};
    uint32_t             reg_count    = 0u;
    uint32_t             inflight_ops = 0u;
    bool                 fixed_bufs   = false;
    bool                 retired      = false;
    int                  timeout_ms   = 15000;

    bool init(uint32_t qdepth, uint8_t* bounce_base, void* extra_slab = nullptr, size_t extra_slab_sz = 0u) noexcept {
        destroy();
        retired      = false;
        fixed_bufs   = false;
        inflight_ops = 0u;
        timeout_ms   = 15000;
        if (const char* env = getenv("BE_MFKV_TIMEOUT_MS")) {
            const int v = atoi(env);
            if (v > 0) timeout_ms = v;
        }
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
#ifdef IORING_SETUP_COOP_TASKRUN
        p.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
        const uint32_t eff_qd = (qdepth >= 16u) ? qdepth : 16u;
        fd = static_cast<int>(::syscall(__NR_io_uring_setup, eff_qd, &p));
#ifdef IORING_SETUP_COOP_TASKRUN
        if (fd < 0 && errno == EINVAL) {
            memset(&p, 0, sizeof(p));
            fd = static_cast<int>(::syscall(__NR_io_uring_setup, eff_qd, &p));
        }
#endif
        if (fd < 0) return false;
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;

        sq_map_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_map_sz = p.cq_off.cqes  + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            const size_t mx = (sq_map_sz > cq_map_sz) ? sq_map_sz : cq_map_sz;
            sq_map_sz = cq_map_sz = mx;
        }
        sq_ptr = ::mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        uint8_t* sb = static_cast<uint8_t*>(sq_ptr);
        uint8_t* cb = static_cast<uint8_t*>(cq_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        (void)register_buffers(bounce_base, extra_slab, extra_slab_sz);
        return true;
    }

    bool register_buffers(uint8_t* bounce_base, void* extra_slab, size_t extra_slab_sz) noexcept {
        if (retired || fd < 0 || !bounce_base) return false;
        if (fixed_bufs) {
            (void)::syscall(__NR_io_uring_register, fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            fixed_bufs = false;
            reg_count  = 0u;
        }
        uint32_t cnt = BE_MFKV_BOUNCE_SLOTS;
        for (uint32_t i = 0u; i < BE_MFKV_BOUNCE_SLOTS; ++i) {
            reg_iovs[i].iov_base = bounce_base + static_cast<size_t>(i) * BE_MFKV_BOUNCE_SLOT_BYTES;
            reg_iovs[i].iov_len  = BE_MFKV_BOUNCE_SLOT_BYTES;
        }
        if (extra_slab && extra_slab_sz > 0u) {
            reg_iovs[cnt].iov_base = extra_slab;
            reg_iovs[cnt].iov_len  = extra_slab_sz;
            ++cnt;
        }
        if (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, reg_iovs, cnt) == 0) {
            fixed_bufs = true;
            reg_count  = cnt;
            return true;
        }
        if (cnt > BE_MFKV_BOUNCE_SLOTS) {
            if (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS,
                          reg_iovs, BE_MFKV_BOUNCE_SLOTS) == 0) {
                fixed_bufs = true;
                reg_count  = BE_MFKV_BOUNCE_SLOTS;
                return true;
            }
        }
        return false;
    }

    void destroy() noexcept {
        if (!retired && fd >= 0 && fixed_bufs) {
            (void)::syscall(__NR_io_uring_register, fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            fixed_bufs = false;
        }
        reg_count = 0u;
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { ::munmap(cq_ptr, cq_map_sz); }
        if (sq_ptr) { ::munmap(sq_ptr, sq_map_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (fd >= 0) { ::close(fd); fd = -1; }
        inflight_ops = 0u;
    }

    void cancel_and_retire(uint32_t pending_ops) noexcept {
        retired = true;
        bool submitted_cancel = false;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head < sq_entries) {
            const uint32_t mask = *sq_mask;
            const uint32_t idx  = tail & mask;
            struct io_uring_sqe& sqe = sqes[idx];
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_ASYNC_CANCEL;
#if defined(IORING_ASYNC_CANCEL_ALL) && defined(IORING_ASYNC_CANCEL_ANY)
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY;
#elif defined(IORING_ASYNC_CANCEL_ALL)
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL;
#endif
            sqe.user_data = UINT64_MAX;
            sq_array[idx] = idx;
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail + 1u;
            submitted_cancel = (::syscall(__NR_io_uring_enter, fd, 1u, 0u, 0u, nullptr, 0) >= 1);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        uint32_t drained = 0u;
        bool saw_cancel = !submitted_cancel;
        while (drained < pending_ops || !saw_cancel) {
            uint32_t chead = *cq_head;
            const uint32_t ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t cmask = *cq_mask;
            if (chead != ctail) {
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    if (cqe.user_data == UINT64_MAX) saw_cancel = true;
                    else ++drained;
                    ++chead;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            const int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            if (rem_ms <= 0) break;
            struct pollfd pfd{ fd, POLLIN, 0 };
            const int pr = ::poll(&pfd, 1, rem_ms);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) break;
        }
        inflight_ops = 0u;
    }

    bool find_registered_buf(const void* ptr, size_t len, uint16_t* out_idx) const noexcept {
        if (!fixed_bufs || !ptr || len == 0u) return false;
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr);
        for (uint32_t i = 0u; i < reg_count; ++i) {
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(reg_iovs[i].iov_base);
            const size_t blen = reg_iovs[i].iov_len;
            if (p0 >= b0 && (p0 - b0) + len <= blen) {
                if (out_idx) *out_idx = static_cast<uint16_t>(i);
                return true;
            }
        }
        return false;
    }

    bool queue_rw_sqe(
        bool     is_write,
        int      file_fd,
        uint64_t file_off,
        void*    buf,
        uint32_t len,
        uint64_t user_tag
    ) noexcept {
        if (retired || fd < 0 || file_fd < 0 || !buf || len == 0u) return false;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head >= sq_entries) return false;

        const uint32_t mask = *sq_mask;
        const uint32_t idx  = tail & mask;
        struct io_uring_sqe& sqe = sqes[idx];
        memset(&sqe, 0, sizeof(sqe));
        uint16_t bidx = 0u;
        const bool use_fixed = find_registered_buf(buf, len, &bidx);
        if (is_write) {
            sqe.opcode = use_fixed ? IORING_OP_WRITE_FIXED : IORING_OP_WRITE;
        } else {
            sqe.opcode = use_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
        }
        sqe.fd        = file_fd;
        sqe.off       = file_off;
        sqe.addr      = reinterpret_cast<uint64_t>(buf);
        sqe.len       = len;
        sqe.buf_index = bidx;
        sqe.user_data = user_tag;
        sq_array[idx] = idx;
        std::atomic_thread_fence(std::memory_order_release);
        *sq_tail = tail + 1u;
        return true;
    }

    template <typename OnCqeFn>
    bool submit_and_reap(uint32_t queued, OnCqeFn&& on_cqe) noexcept {
        if (retired || fd < 0) return false;
        if (queued == 0u) return true;
        uint32_t rem = queued;
        uint32_t submitted = 0u;
        while (rem > 0u) {
            const long sr = ::syscall(__NR_io_uring_enter, fd, rem, 0u, 0u, nullptr, 0);
            if (sr < 0 && errno == EINTR) continue;
            if (sr <= 0) {
                cancel_and_retire(inflight_ops + submitted);
                return false;
            }
            const uint32_t s = static_cast<uint32_t>(sr);
            submitted    += s;
            inflight_ops += s;
            rem = (s >= rem) ? 0u : (rem - s);
        }

        uint32_t reaped = 0u;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (reaped < submitted) {
            uint32_t chead = *cq_head;
            const uint32_t ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (chead == ctail) {
                const auto now = std::chrono::steady_clock::now();
                const int rem_ms = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                if (rem_ms <= 0) {
                    cancel_and_retire(inflight_ops);
                    return false;
                }
                struct pollfd pfd{ fd, POLLIN, 0 };
                const int pr = ::poll(&pfd, 1, rem_ms);
                if (pr < 0 && errno == EINTR) continue;
                if (pr <= 0) {
                    cancel_and_retire(inflight_ops);
                    return false;
                }
                continue;
            }
            const uint32_t cmask = *cq_mask;
            while (chead != ctail) {
                const struct io_uring_cqe& cqe = cqes[chead & cmask];
                if (inflight_ops > 0u) --inflight_ops;
                ++reaped;
                on_cqe(cqe.user_data, cqe.res);
                ++chead;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *cq_head = chead;
        }
        return true;
    }

    bool write_fixed_sync(int file_fd, uint64_t file_off, void* buf, uint32_t len) noexcept {
        if (!queue_rw_sqe(true, file_fd, file_off, buf, len, 1u)) return false;
        int32_t res_out = -EIO;
        const bool ok = submit_and_reap(1u, [&](uint64_t, int32_t res) { res_out = res; });
        return ok && res_out == static_cast<int32_t>(len);
    }
};
#endif

/* ============================================================================
 * 5. Public Request / Result / Stats Types
 * ============================================================================ */

struct BeMFlashKvConfig {
    const char* cache_dir           = nullptr;
    uint64_t    budget_bytes        = 64ULL << 30;
    bool        use_direct_io       = true;
    uint32_t    debug_write_delay_us = 0u; /* Optional deterministic flush-overlap test knob (0 in prod) */
};

struct BeMFlashBlockIoDesc {
    BeMFlashHash128     block_hash{};
    uint64_t            model_tag      = 0u;
    const be_ssd_iov_t* iovs           = nullptr;
    uint32_t            n_iovs         = 0u;
    uint32_t            expected_bytes = 0u; /* 0 = sum(iovs[i].len) */
};

struct BeMFlashChainRestoreResult {
    uint32_t blocks_requested = 0u;
    uint32_t blocks_restored  = 0u;
    uint32_t first_miss_index = UINT32_MAX;
    uint32_t checksum_rejects = 0u;
    uint32_t inflight_waits   = 0u;
    uint64_t logical_bytes    = 0u;
    uint64_t ssd_bytes_read   = 0u;

    double read_amp() const noexcept {
        return (logical_bytes > 0u)
            ? (static_cast<double>(ssd_bytes_read) / static_cast<double>(logical_bytes))
            : 1.0;
    }
};

struct BeMFlashKvStats {
    uint64_t ssd_blk_writes         = 0u;
    uint64_t ssd_blk_hits           = 0u;
    uint64_t ssd_blk_misses         = 0u;
    uint64_t dedup_skips            = 0u;
    uint64_t async_enqueued         = 0u;
    uint64_t inflight_barrier_waits = 0u;
    uint64_t checksum_rejects       = 0u;
    uint64_t corrupt_blocks_seen    = 0u;
    uint64_t logical_bytes_written  = 0u;
    uint64_t ssd_bytes_written      = 0u;
    uint64_t logical_bytes_restored = 0u;
    uint64_t ssd_bytes_read         = 0u;
    uint64_t metadata_bytes_read    = 0u;
    uint64_t uring_write_ops        = 0u;
    uint64_t uring_read_batches     = 0u;
    uint64_t bounce_ring_bytes      = 0u;
    uint64_t index_table_bytes      = 0u;
    uint32_t dio_align              = BE_MFKV_DEFAULT_DIO_ALIGN;
    uint32_t uring_enabled          = 0u;
    uint32_t direct_io_enabled      = 0u;
    uint32_t active_index_entries   = 0u;

    double read_amp() const noexcept {
        return (logical_bytes_restored > 0u)
            ? (static_cast<double>(ssd_bytes_read) / static_cast<double>(logical_bytes_restored))
            : 1.0;
    }
};

/* ============================================================================
 * 6. `BeMFlashKvEngine` — Async Terminal-Wait 4K-Block SSD Prefix Cache Engine
 * ============================================================================ */

struct BeMFlashKvEngine {
    enum JobState : uint8_t {
        JOB_EMPTY   = 0u,
        JOB_STAGING = 1u,
        JOB_QUEUED  = 2u,
        JOB_WRITING = 3u
    };

    struct FlushJob {
        BeMFlashHash128 block_hash{};
        uint64_t        model_tag       = 0u;
        uint64_t        payload_sum_lo  = 0u;
        uint64_t        payload_sum_hi  = 0u;
        uint32_t        token_count     = 0u;
        uint32_t        payload_bytes   = 0u;
        uint32_t        aligned_payload = 0u;
        uint32_t        trailer_bytes   = BE_MFKV_TRAILER_BYTES;
        int32_t         bounce_slot     = -1; /* Always >= 0 when in fq_ring (deadlock-free!) */
        bool            precopied       = false;
        uint32_t        n_iovs          = 0u;
        be_ssd_iov_t    iovs[BE_MFKV_MAX_IOVS] = {};
        JobState        state           = JOB_EMPTY;
    };

    struct BlockIndexEntry {
        uint64_t hash_lo         = 0u;
        uint64_t hash_hi         = 0u;
        uint64_t model_tag       = 0u;
        uint64_t payload_sum_lo  = 0u;
        uint64_t payload_sum_hi  = 0u;
        uint32_t payload_bytes   = 0u;
        uint32_t aligned_payload = 0u;
        uint32_t token_count     = 0u;
        uint32_t dio_align       = BE_MFKV_DEFAULT_DIO_ALIGN;
        uint64_t last_tick       = 0u;
        uint8_t  occupied        = 0u; /* 0=empty, 1=live, 2=tombstone */
        uint8_t  reserved[7]     = {};
    };

    static_assert(sizeof(BlockIndexEntry) == 72u, "BlockIndexEntry layout");

    char                    dir_path[512]              = {};
    uint64_t                budget_bytes               = 64ULL << 30;
    uint32_t                dio_align                  = BE_MFKV_DEFAULT_DIO_ALIGN;
    uint32_t                debug_write_delay_us       = 0u;
    bool                    want_direct_io             = true;
    bool                    initialized                = false;

    /* Fixed 4 MiB prefaulted bounce ring (4 x 1 MiB) + fixed mmap block index (0 B heap growth!). */
    uint8_t*                bounce_mem                 = nullptr;
    size_t                  bounce_mapped_bytes        = 0u;
    BlockIndexEntry*        index_slots                = nullptr;
    size_t                  index_mapped_bytes         = 0u;
    uint64_t                index_tick                 = 0u;

    /* Optional registered external paged-KV / VMM slab for zero-bounce IORING_OP_READ_FIXED. */
    void*                   registered_kv_slab         = nullptr;
    size_t                  registered_kv_slab_bytes   = 0u;

    /* Bounce-slot ownership, bounded async flush ring, and background writer thread. */
    mutable std::mutex      mu;
    std::condition_variable writer_cv;
    std::condition_variable state_cv;
    bool                    bounce_in_use[BE_MFKV_BOUNCE_SLOTS] = {};
    uint32_t                active_write_bounces       = 0u;
    FlushJob                flush_jobs[BE_MFKV_FLUSH_Q_CAP] = {};
    uint32_t                fq_ring[BE_MFKV_FLUSH_Q_CAP]    = {};
    uint32_t                fq_head                    = 0u;
    uint32_t                fq_tail                    = 0u;
    uint32_t                fq_count                   = 0u;
    bool                    writer_started             = false;
    bool                    writer_stop                = false;
    std::thread             writer_thread;

#if defined(BE_MFKV_HAS_RAW_URING)
    BeMFlashUringCtx        write_uring;
    BeMFlashUringCtx        read_uring;
#endif

    BeMFlashKvStats         run_stats{};

    BeMFlashKvEngine() = default;
    BeMFlashKvEngine(const BeMFlashKvEngine&) = delete;
    BeMFlashKvEngine& operator=(const BeMFlashKvEngine&) = delete;
    ~BeMFlashKvEngine() { close(); }

    void block_file_path(BeMFlashHash128 hash, char* out, size_t out_sz) const noexcept {
        snprintf(out, out_sz, "%s/blocks/%016llx%016llx.bkb",
                 dir_path,
                 static_cast<unsigned long long>(hash.hi),
                 static_cast<unsigned long long>(hash.lo));
    }

    uint8_t* bounce_slot_ptr(uint32_t slot_idx) noexcept {
        return bounce_mem + static_cast<size_t>(slot_idx) * BE_MFKV_BOUNCE_SLOT_BYTES;
    }

    int init(const BeMFlashKvConfig& cfg) {
        close();
        if (!cfg.cache_dir || !cfg.cache_dir[0]) return -1;

        snprintf(dir_path, sizeof(dir_path), "%s", cfg.cache_dir);
        (void)::mkdir(dir_path, 0755);
        char bdir[544];
        snprintf(bdir, sizeof(bdir), "%s/blocks", dir_path);
        (void)::mkdir(bdir, 0755);

        budget_bytes         = (cfg.budget_bytes > 0u) ? cfg.budget_bytes : (64ULL << 30);
        want_direct_io       = cfg.use_direct_io;
        debug_write_delay_us = cfg.debug_write_delay_us;
        run_stats            = BeMFlashKvStats{};
        index_tick           = 0u;
        fq_head = fq_tail = fq_count = 0u;
        active_write_bounces = 0u;
        for (uint32_t i = 0u; i < BE_MFKV_BOUNCE_SLOTS; ++i) bounce_in_use[i] = false;
        for (uint32_t i = 0u; i < BE_MFKV_FLUSH_Q_CAP; ++i) flush_jobs[i] = FlushJob{};

        /* Allocate strictly fixed 4 MiB prefaulted aligned bounce ring (0 B heap growth!). */
        bounce_mapped_bytes = BE_MFKV_BOUNCE_TOTAL_BYTES;
        void* bm = ::mmap(nullptr, bounce_mapped_bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (bm == MAP_FAILED) { close(); return -2; }
        bounce_mem = static_cast<uint8_t*>(bm);
        be_mfkv_prefault_mem(bounce_mem, bounce_mapped_bytes);
        run_stats.bounce_ring_bytes = bounce_mapped_bytes;

        /* Allocate strictly fixed open-addressed block index table via mmap (0 B heap growth!). */
        const size_t raw_idx_bytes = static_cast<size_t>(BE_MFKV_INDEX_CAP) * sizeof(BlockIndexEntry);
        index_mapped_bytes = static_cast<size_t>(be_mfkv_align_up_u64(raw_idx_bytes, BE_MFKV_PAGE_ALIGN));
        void* im = ::mmap(nullptr, index_mapped_bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (im == MAP_FAILED) { close(); return -3; }
        index_slots = static_cast<BlockIndexEntry*>(im);
        be_mfkv_prefault_mem(index_slots, index_mapped_bytes);
        run_stats.index_table_bytes = index_mapped_bytes;

        /* Probe filesystem STATX_DIOALIGN and O_DIRECT support cleanly inside blocks dir. */
        dio_align = BE_MFKV_DEFAULT_DIO_ALIGN;
        bool dio_ok = false;
        {
            char probe_path[608];
            snprintf(probe_path, sizeof(probe_path), "%s/blocks/.dio_probe_%d",
                     dir_path, static_cast<int>(::getpid()));
            bool opened_dio = false;
            int pfd = be_mfkv_open_file(probe_path, true, want_direct_io, &opened_dio);
            if (pfd >= 0) {
                uint32_t probed = be_mfkv_query_dio_align(pfd);
                if (probed >= 512u && probed <= 65536u && (probed & (probed - 1u)) == 0u) {
                    dio_align = probed;
                }
                if (opened_dio) {
                    if (be_mfkv_pwrite_exact(pfd, bounce_mem, dio_align, 0u)) {
                        dio_ok = true;
                    } else {
                        dio_ok = false;
                    }
                }
                be_mfkv_fadvise_dontneed(pfd);
                ::close(pfd);
                (void)::unlink(probe_path);
            }
        }
        run_stats.dio_align         = dio_align;
        run_stats.direct_io_enabled = dio_ok ? 1u : 0u;
        want_direct_io              = want_direct_io && dio_ok;

#if defined(BE_MFKV_HAS_RAW_URING)
        const bool allow_uring = (getenv("BE_MFKV_NO_URING") == nullptr || getenv("BE_MFKV_NO_URING")[0] == '\0' ||
                                  getenv("BE_MFKV_NO_URING")[0] == '0');
        if (allow_uring) {
            const bool w_ok = write_uring.init(16u, bounce_mem);
            const bool r_ok = read_uring.init(32u, bounce_mem);
            if (w_ok && r_ok) {
                run_stats.uring_enabled = 1u;
            } else {
                write_uring.destroy();
                read_uring.destroy();
            }
        }
#endif

        /* Launch persistent background terminal-wait writer thread ONCE at init(). */
        writer_stop    = false;
        writer_started = true;
        writer_thread  = std::thread([this]() { this->writer_loop(); });
        initialized    = true;
        return 0;
    }

    /* Register an external destination paged-KV / VMM slab for direct zero-bounce IORING_OP_READ_FIXED. */
    bool register_kv_slab(void* slab_ptr, size_t slab_bytes) noexcept {
        registered_kv_slab       = slab_ptr;
        registered_kv_slab_bytes = slab_bytes;
#if defined(BE_MFKV_HAS_RAW_URING)
        if (run_stats.uring_enabled && !read_uring.retired && read_uring.fd >= 0 && bounce_mem) {
            return read_uring.register_buffers(bounce_mem, slab_ptr, slab_bytes);
        }
#endif
        return slab_ptr != nullptr && slab_bytes > 0u;
    }

    void close() {
        if (writer_started) {
            {
                std::lock_guard<std::mutex> lk(mu);
                writer_stop = true;
            }
            writer_cv.notify_all();
            if (writer_thread.joinable()) {
                writer_thread.join();
            }
            writer_started = false;
            writer_stop    = false;
        }

        bool skip_bounce_unmap = false;
#if defined(BE_MFKV_HAS_RAW_URING)
        skip_bounce_unmap = write_uring.retired || read_uring.retired;
        write_uring.destroy();
        read_uring.destroy();
#endif
        if (bounce_mem) {
            if (!skip_bounce_unmap) {
                (void)::munmap(bounce_mem, bounce_mapped_bytes);
            }
            bounce_mem          = nullptr;
            bounce_mapped_bytes = 0u;
        }
        if (index_slots) {
            (void)::munmap(index_slots, index_mapped_bytes);
            index_slots        = nullptr;
            index_mapped_bytes = 0u;
        }
        registered_kv_slab       = nullptr;
        registered_kv_slab_bytes = 0u;
        initialized              = false;
    }

    /* Query whether a 4K block is currently queued or actively flushing on the background writer. */
    bool is_pending(BeMFlashHash128 block_hash) const noexcept {
        if (block_hash.is_zero()) return false;
        std::lock_guard<std::mutex> lk(mu);
        return find_pending_locked(block_hash) >= 0;
    }

    /* Strict in-flight flush coherence barrier: waits ONLY until any queued/in-flight write for
     * `block_hash` is durably renamed to `blocks/<hash128>.bkb` and published in the index!
     * Returns true if the caller had to wait for an in-flight block, false if already flushed. */
    bool flush_pending(BeMFlashHash128 block_hash) {
        if (!initialized || block_hash.is_zero()) return false;
        std::unique_lock<std::mutex> lk(mu);
        if (find_pending_locked(block_hash) < 0) return false;
        state_cv.wait(lk, [this, block_hash]() {
            return find_pending_locked(block_hash) < 0;
        });
        return true;
    }

    /* Drain all in-flight asynchronous terminal-wait flushes cleanly. */
    void flush_all_pending() {
        if (!initialized) return;
        std::unique_lock<std::mutex> lk(mu);
        state_cv.wait(lk, [this]() {
            if (fq_count > 0u) return false;
            for (uint32_t i = 0u; i < BE_MFKV_FLUSH_Q_CAP; ++i) {
                if (flush_jobs[i].state != JOB_EMPTY) return false;
            }
            return true;
        });
    }

    /* Enqueue an immutable 4K-token KV delta block for asynchronous background flush during
     * tool-call terminal-wait pauses (0 ms user-visible save stall, 0 B heap allocation!).
     * - Deduplicates blocks already persisted in index, on disk, or currently in flight.
     * - Blocks <= 1 MiB (including 512 B trailer) are serialized into one of the fixed 4 MiB
     *   prefaulted bounce slots and written asynchronously via IORING_OP_WRITE_FIXED.
     * - Blocks > 1 MiB stream in 1 MiB chunks through a claimed bounce slot asynchronously if
     *   `caller_retains_iovs == true`, or synchronously through the bounce slot otherwise. */
    int enqueue_4k_block_async(
        BeMFlashHash128     block_hash,
        uint64_t            model_tag,
        uint32_t            token_count,
        const be_ssd_iov_t* iovs,
        uint32_t            n_iovs,
        bool                caller_retains_iovs = false
    ) {
        if (!initialized || block_hash.is_zero() || !iovs || n_iovs == 0u || n_iovs > BE_MFKV_MAX_IOVS) {
            return -1;
        }

        uint64_t payload_bytes_u64 = 0u;
        for (uint32_t i = 0u; i < n_iovs; ++i) {
            payload_bytes_u64 += iovs[i].len;
        }
        if (payload_bytes_u64 == 0u || payload_bytes_u64 > UINT32_MAX) return -1;
        const uint32_t payload_bytes   = static_cast<uint32_t>(payload_bytes_u64);
        const uint32_t aligned_payload = static_cast<uint32_t>(be_mfkv_align_up_u64(payload_bytes, dio_align));
        const uint32_t trailer_bytes   = (dio_align > BE_MFKV_TRAILER_BYTES) ? dio_align : BE_MFKV_TRAILER_BYTES;
        const uint64_t total_file_len  = static_cast<uint64_t>(aligned_payload) + trailer_bytes;

        /* Fast content-addressed deduplication check under lock (already persisted OR in flight). */
        {
            std::lock_guard<std::mutex> lk(mu);
            if (index_find_locked(block_hash) >= 0 || find_pending_locked(block_hash) >= 0) {
                run_stats.dedup_skips++;
                return 0;
            }
        }

        /* Cold-start disk deduplication check: avoid rewriting already-valid block on disk. */
        {
            BlockIndexEntry disk_ent{};
            if (probe_block_trailer_on_disk(block_hash, model_tag, &disk_ent, nullptr) == 0) {
                std::lock_guard<std::mutex> lk(mu);
                index_insert_locked(disk_ent);
                run_stats.dedup_skips++;
                return 0;
            }
        }

        const bool fits_single_bounce = (total_file_len <= BE_MFKV_BOUNCE_SLOT_BYTES);

        /* Large block (> 1 MiB) where caller does NOT pin source buffers: stream safely through
         * a single claimed fixed bounce slot before returning (still 0 B heap growth!). */
        if (!fits_single_bounce && !caller_retains_iovs) {
            uint32_t bslot = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                state_cv.wait(lk, [this]() {
                    return active_write_bounces < BE_MFKV_MAX_WRITE_BOUNCE_SLOTS &&
                           find_free_bounce_locked() >= 0;
                });
                bslot = static_cast<uint32_t>(find_free_bounce_locked());
                bounce_in_use[bslot] = true;
                ++active_write_bounces;
            }

            FlushJob sync_job{};
            sync_job.block_hash      = block_hash;
            sync_job.model_tag       = model_tag;
            sync_job.token_count     = token_count;
            sync_job.payload_bytes   = payload_bytes;
            sync_job.aligned_payload = aligned_payload;
            sync_job.trailer_bytes   = trailer_bytes;
            sync_job.bounce_slot     = static_cast<int32_t>(bslot);
            sync_job.precopied       = false;
            sync_job.n_iovs          = n_iovs;
            for (uint32_t i = 0u; i < n_iovs; ++i) sync_job.iovs[i] = iovs[i];

            be_ssd_sum_state_t sum_st;
            be_ssd_sum_128_init(&sum_st, payload_bytes);
            for (uint32_t i = 0u; i < n_iovs; ++i) {
                if (iovs[i].ptr && iovs[i].len > 0u) {
                    be_ssd_sum_128_update(&sum_st, iovs[i].ptr, iovs[i].len);
                }
            }
            be_ssd_sum_128_final(&sum_st, &sync_job.payload_sum_lo, &sync_job.payload_sum_hi);

            uint64_t wr_bytes = 0u;
            uint64_t uring_ops = 0u;
            const bool ok = persist_job_to_disk(sync_job, false, &wr_bytes, &uring_ops);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (ok) {
                    BlockIndexEntry ent{};
                    ent.hash_lo         = block_hash.lo;
                    ent.hash_hi         = block_hash.hi;
                    ent.model_tag       = model_tag;
                    ent.payload_sum_lo  = sync_job.payload_sum_lo;
                    ent.payload_sum_hi  = sync_job.payload_sum_hi;
                    ent.payload_bytes   = payload_bytes;
                    ent.aligned_payload = aligned_payload;
                    ent.token_count     = token_count;
                    ent.dio_align       = dio_align;
                    index_insert_locked(ent);
                    run_stats.ssd_blk_writes++;
                    run_stats.logical_bytes_written += payload_bytes;
                    run_stats.ssd_bytes_written     += wr_bytes;
                    run_stats.uring_write_ops       += uring_ops;
                }
                bounce_in_use[bslot] = false;
                --active_write_bounces;
            }
            state_cv.notify_all();
            return ok ? 0 : -6;
        }

        /* Async Terminal-Wait Path: reserve a FlushJob slot + fixed bounce slot up front (deadlock-free!). */
        int32_t job_idx = -1;
        int32_t bslot   = -1;
        {
            std::unique_lock<std::mutex> lk(mu);
            state_cv.wait(lk, [this]() {
                return (fq_count < BE_MFKV_FLUSH_Q_CAP) &&
                       (active_write_bounces < BE_MFKV_MAX_WRITE_BOUNCE_SLOTS) &&
                       (find_empty_job_locked() >= 0) &&
                       (find_free_bounce_locked() >= 0);
            });
            /* Re-check deduplication after potential wait. */
            if (index_find_locked(block_hash) >= 0 || find_pending_locked(block_hash) >= 0) {
                run_stats.dedup_skips++;
                return 0;
            }
            job_idx = find_empty_job_locked();
            bslot   = find_free_bounce_locked();
            bounce_in_use[static_cast<uint32_t>(bslot)] = true;
            ++active_write_bounces;

            FlushJob& job = flush_jobs[static_cast<uint32_t>(job_idx)];
            job.block_hash      = block_hash;
            job.model_tag       = model_tag;
            job.token_count     = token_count;
            job.payload_bytes   = payload_bytes;
            job.aligned_payload = aligned_payload;
            job.trailer_bytes   = trailer_bytes;
            job.bounce_slot     = bslot;
            job.precopied       = fits_single_bounce;
            job.n_iovs          = n_iovs;
            job.state           = JOB_STAGING;
        }

        /* Off-lock serialization into the owned fixed bounce slot + PR #58 8-lane 128-bit checksum! */
        FlushJob& job = flush_jobs[static_cast<uint32_t>(job_idx)];
        be_ssd_sum_state_t sum_st;
        be_ssd_sum_128_init(&sum_st, payload_bytes);
        if (fits_single_bounce) {
            uint8_t* dst = bounce_slot_ptr(static_cast<uint32_t>(bslot));
            size_t off = 0u;
            for (uint32_t i = 0u; i < n_iovs; ++i) {
                if (iovs[i].ptr && iovs[i].len > 0u) {
                    memcpy(dst + off, iovs[i].ptr, iovs[i].len);
                    be_ssd_sum_128_update(&sum_st, dst + off, iovs[i].len);
                    off += iovs[i].len;
                }
            }
            if (aligned_payload > payload_bytes) {
                memset(dst + payload_bytes, 0, aligned_payload - payload_bytes);
            }
            be_ssd_sum_128_final(&sum_st, &job.payload_sum_lo, &job.payload_sum_hi);
            write_trailer_into_buf(dst + aligned_payload, job);
        } else {
            for (uint32_t i = 0u; i < n_iovs; ++i) {
                job.iovs[i] = iovs[i];
                if (iovs[i].ptr && iovs[i].len > 0u) {
                    be_ssd_sum_128_update(&sum_st, iovs[i].ptr, iovs[i].len);
                }
            }
            be_ssd_sum_128_final(&sum_st, &job.payload_sum_lo, &job.payload_sum_hi);
        }

        /* Publish into bounded flush ring and wake background writer thread (0 ms save stall!). */
        {
            std::lock_guard<std::mutex> lk(mu);
            job.state = JOB_QUEUED;
            fq_ring[fq_tail] = static_cast<uint32_t>(job_idx);
            fq_tail = (fq_tail + 1u) % BE_MFKV_FLUSH_Q_CAP;
            ++fq_count;
            run_stats.async_enqueued++;
        }
        writer_cv.notify_one();
        return 0;
    }

    /* Zero-Concat Direct Scatter-Gather Restore of a contiguous chain of 4K-token KV blocks.
     * - Synchronizes automatically via `flush_pending(hash)` if any requested block is still in flight.
     * - Restores via batched `IORING_OP_READ_FIXED` (`O_DIRECT` + `STATX_DIOALIGN`) or macOS `F_NOCACHE`.
     * - Verifies every restored block with PR #58's 8-lane streaming 128-bit checksum.
     * - Guarantees `read_amp == 1.0000` for 512 B-aligned KV blocks and 0 B heap allocation! */
    int restore_4k_chain_iov(
        const BeMFlashBlockIoDesc* chain,
        uint32_t                   num_blocks,
        BeMFlashChainRestoreResult* out_res = nullptr
    ) {
        BeMFlashChainRestoreResult res{};
        res.blocks_requested = num_blocks;
        if (!initialized || !chain || num_blocks == 0u) {
            if (out_res) *out_res = res;
            return -1;
        }

        int final_rc = 0;
        uint32_t processed = 0u;
        while (processed < num_blocks) {
            const uint32_t batch_n = (num_blocks - processed > BE_MFKV_MAX_CHAIN_BATCH)
                ? BE_MFKV_MAX_CHAIN_BATCH
                : (num_blocks - processed);

            int              fds[BE_MFKV_MAX_CHAIN_BATCH];
            BlockIndexEntry  entries[BE_MFKV_MAX_CHAIN_BATCH];
            uint32_t         want_bytes[BE_MFKV_MAX_CHAIN_BATCH];
            for (uint32_t i = 0u; i < batch_n; ++i) fds[i] = -1;

            /* Phase 1: In-flight barrier coherence + index lookup + file open (contiguous prefix). */
            uint32_t ready_n = 0u;
            bool stopped_early = false;
            for (uint32_t i = 0u; i < batch_n; ++i) {
                const BeMFlashBlockIoDesc& desc = chain[processed + i];
                if (desc.block_hash.is_zero() || !desc.iovs || desc.n_iovs == 0u) {
                    res.first_miss_index = processed + i;
                    stopped_early = true;
                    break;
                }
                uint64_t sum_len = 0u;
                for (uint32_t k = 0u; k < desc.n_iovs; ++k) sum_len += desc.iovs[k].len;
                const uint32_t exp_len = (desc.expected_bytes > 0u)
                    ? desc.expected_bytes
                    : static_cast<uint32_t>(sum_len);
                if (exp_len == 0u || sum_len < exp_len) {
                    res.first_miss_index = processed + i;
                    stopped_early = true;
                    break;
                }

                /* Strict in-flight flush coherence barrier BEFORE reading! */
                if (flush_pending(desc.block_hash)) {
                    res.inflight_waits++;
                    std::lock_guard<std::mutex> lk(mu);
                    run_stats.inflight_barrier_waits++;
                }

                BlockIndexEntry ent{};
                bool found = false;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    const int32_t idx = index_find_locked(desc.block_hash);
                    if (idx >= 0) {
                        ent = index_slots[static_cast<uint32_t>(idx)];
                        index_slots[static_cast<uint32_t>(idx)].last_tick = ++index_tick;
                        found = true;
                    }
                }

                if (!found) {
                    uint64_t meta_bytes = 0u;
                    const int prc = probe_block_trailer_on_disk(desc.block_hash, desc.model_tag, &ent, &meta_bytes);
                    if (meta_bytes > 0u) {
                        std::lock_guard<std::mutex> lk(mu);
                        run_stats.metadata_bytes_read += meta_bytes;
                    }
                    if (prc == -4) {
                        /* Corrupted trailer on cold open: cleanly reject without crash! */
                        res.checksum_rejects++;
                        res.first_miss_index = processed + i;
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            run_stats.checksum_rejects++;
                            run_stats.corrupt_blocks_seen++;
                        }
                        final_rc = -4;
                        stopped_early = true;
                        break;
                    }
                    if (prc != 0) {
                        res.first_miss_index = processed + i;
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            run_stats.ssd_blk_misses++;
                        }
                        stopped_early = true;
                        break;
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    index_insert_locked(ent);
                }

                if ((desc.model_tag != 0u && ent.model_tag != desc.model_tag) ||
                    ent.payload_bytes != exp_len) {
                    res.checksum_rejects++;
                    res.first_miss_index = processed + i;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        run_stats.checksum_rejects++;
                        run_stats.corrupt_blocks_seen++;
                    }
                    final_rc = -4;
                    stopped_early = true;
                    break;
                }

                char bpath[640];
                block_file_path(desc.block_hash, bpath, sizeof(bpath));
                int fd = be_mfkv_open_file(bpath, false, want_direct_io, nullptr);
                if (fd < 0) {
                    res.first_miss_index = processed + i;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        run_stats.ssd_blk_misses++;
                    }
                    stopped_early = true;
                    break;
                }

                fds[ready_n]        = fd;
                entries[ready_n]    = ent;
                want_bytes[ready_n] = exp_len;
                ++ready_n;
            }

            /* Phase 2: Batched Zero-Concat Scatter-Gather Read + PR #58 8-Lane 128-Bit Verification. */
            uint32_t b = 0u;
            while (b < ready_n) {
                /* Try batched parallel IORING_OP_READ_FIXED across up to 4 blocks <= 1 MiB! */
#if defined(BE_MFKV_HAS_RAW_URING)
                if (run_stats.uring_enabled && !read_uring.retired && read_uring.fd >= 0 &&
                    entries[b].aligned_payload <= BE_MFKV_BOUNCE_SLOT_BYTES) {
                    uint32_t claimed_slots[BE_MFKV_BOUNCE_SLOTS];
                    uint32_t batch_idx[BE_MFKV_BOUNCE_SLOTS];
                    uint32_t n_claimed = 0u;

                    /* Claim 1..4 free bounce slots (never deadlocks: reader always has >= 1 slot). */
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        state_cv.wait(lk, [this]() { return find_free_bounce_locked() >= 0; });
                        while (n_claimed < BE_MFKV_BOUNCE_SLOTS && (b + n_claimed) < ready_n &&
                               entries[b + n_claimed].aligned_payload <= BE_MFKV_BOUNCE_SLOT_BYTES) {
                            const int32_t s = find_free_bounce_locked();
                            if (s < 0) break;
                            bounce_in_use[static_cast<uint32_t>(s)] = true;
                            claimed_slots[n_claimed] = static_cast<uint32_t>(s);
                            batch_idx[n_claimed]     = b + n_claimed;
                            ++n_claimed;
                        }
                    }

                    bool io_ok[BE_MFKV_BOUNCE_SLOTS] = {};
                    uint32_t queued = 0u;
                    for (uint32_t q = 0u; q < n_claimed; ++q) {
                        const uint32_t bi = batch_idx[q];
                        const BeMFlashBlockIoDesc& desc = chain[processed + bi];
                        void* direct_dst = can_direct_single_iov(desc, entries[bi])
                            ? desc.iovs[0].ptr
                            : static_cast<void*>(bounce_slot_ptr(claimed_slots[q]));
                        if (read_uring.queue_rw_sqe(false, fds[bi], 0u, direct_dst,
                                                    entries[bi].aligned_payload, q)) {
                            ++queued;
                        }
                    }

                    bool batch_ok = (queued == n_claimed) &&
                        read_uring.submit_and_reap(queued, [&](uint64_t tag, int32_t cres) {
                            if (tag < n_claimed) {
                                const uint32_t bi = batch_idx[static_cast<size_t>(tag)];
                                io_ok[static_cast<size_t>(tag)] =
                                    (cres == static_cast<int32_t>(entries[bi].aligned_payload));
                            }
                        });
                    if (batch_ok) {
                        std::lock_guard<std::mutex> lk(mu);
                        run_stats.uring_read_batches++;
                    }

                    bool chain_broken = false;
                    for (uint32_t q = 0u; q < n_claimed; ++q) {
                        const uint32_t bi = batch_idx[q];
                        const BeMFlashBlockIoDesc& desc = chain[processed + bi];
                        if (chain_broken) continue;

                        bool blk_ok = batch_ok && io_ok[q];
                        if (blk_ok) {
                            be_ssd_sum_state_t sum_st;
                            be_ssd_sum_128_init(&sum_st, want_bytes[bi]);
                            if (can_direct_single_iov(desc, entries[bi])) {
                                be_ssd_sum_128_update(&sum_st, desc.iovs[0].ptr, want_bytes[bi]);
                            } else {
                                scatter_and_sum(bounce_slot_ptr(claimed_slots[q]),
                                                desc.iovs, desc.n_iovs, want_bytes[bi], &sum_st);
                            }
                            uint64_t c_lo = 0u, c_hi = 0u;
                            be_ssd_sum_128_final(&sum_st, &c_lo, &c_hi);
                            if (c_lo != entries[bi].payload_sum_lo || c_hi != entries[bi].payload_sum_hi) {
                                zero_iovs(desc.iovs, desc.n_iovs, want_bytes[bi]);
                                res.checksum_rejects++;
                                res.first_miss_index = processed + bi;
                                {
                                    std::lock_guard<std::mutex> lk(mu);
                                    run_stats.checksum_rejects++;
                                    run_stats.corrupt_blocks_seen++;
                                }
                                final_rc = -4;
                                chain_broken = true;
                            } else {
                                res.blocks_restored++;
                                res.logical_bytes  += want_bytes[bi];
                                res.ssd_bytes_read += entries[bi].aligned_payload;
                            }
                        } else {
                            zero_iovs(desc.iovs, desc.n_iovs, want_bytes[bi]);
                            res.checksum_rejects++;
                            res.first_miss_index = processed + bi;
                            {
                                std::lock_guard<std::mutex> lk(mu);
                                run_stats.checksum_rejects++;
                                run_stats.corrupt_blocks_seen++;
                            }
                            final_rc = -4;
                            chain_broken = true;
                        }
                    }

                    /* Release claimed bounce slots back to fixed 4 MiB ring! */
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        for (uint32_t q = 0u; q < n_claimed; ++q) {
                            bounce_in_use[claimed_slots[q]] = false;
                        }
                    }
                    state_cv.notify_all();

                    b += n_claimed;
                    if (chain_broken) {
                        stopped_early = true;
                        break;
                    }
                    continue;
                }
#endif
                /* Streaming direct/bounce scatter-gather path (macOS F_NOCACHE, >1 MiB blocks, or fallback). */
                const BeMFlashBlockIoDesc& desc = chain[processed + b];
                uint64_t disk_read = 0u;
                const int brc = read_single_block_stream(fds[b], entries[b], desc, want_bytes[b], &disk_read);
                if (brc == 0) {
                    res.blocks_restored++;
                    res.logical_bytes  += want_bytes[b];
                    res.ssd_bytes_read += disk_read;
                    ++b;
                } else {
                    zero_iovs(desc.iovs, desc.n_iovs, want_bytes[b]);
                    res.checksum_rejects++;
                    res.first_miss_index = processed + b;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        run_stats.checksum_rejects++;
                        run_stats.corrupt_blocks_seen++;
                    }
                    final_rc = -4;
                    stopped_early = true;
                    break;
                }
            }

            /* Close all opened fds with POSIX_FADV_DONTNEED so OS page cache stays at ~0 MiB! */
            for (uint32_t i = 0u; i < ready_n; ++i) {
                if (fds[i] >= 0) {
                    be_mfkv_fadvise_dontneed(fds[i]);
                    ::close(fds[i]);
                    fds[i] = -1;
                }
            }

            processed += batch_n;
            if (stopped_early) break;
        }

        if (res.blocks_restored > 0u) {
            std::lock_guard<std::mutex> lk(mu);
            run_stats.ssd_blk_hits           += res.blocks_restored;
            run_stats.logical_bytes_restored += res.logical_bytes;
            run_stats.ssd_bytes_read         += res.ssd_bytes_read;
        }
        if (out_res) *out_res = res;
        return final_rc;
    }

    /* Convenience single-block restore wrapper. */
    int restore_4k_block_iov(
        BeMFlashHash128             block_hash,
        uint64_t                    model_tag,
        const be_ssd_iov_t*         iovs,
        uint32_t                    n_iovs,
        BeMFlashChainRestoreResult* out_res = nullptr
    ) {
        BeMFlashBlockIoDesc desc{};
        desc.block_hash = block_hash;
        desc.model_tag  = model_tag;
        desc.iovs       = iovs;
        desc.n_iovs     = n_iovs;
        return restore_4k_chain_iov(&desc, 1u, out_res);
    }

    BeMFlashKvStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu);
        return run_stats;
    }

private:
    static inline uint32_t hash_slot_start(BeMFlashHash128 h) noexcept {
        const uint64_t mix = be_ssd_fmix_64(h.lo ^ be_ssd_rotl64(h.hi, 29u));
        return static_cast<uint32_t>(mix & (BE_MFKV_INDEX_CAP - 1u));
    }

    int32_t index_find_locked(BeMFlashHash128 h) const noexcept {
        if (!index_slots || h.is_zero()) return -1;
        const uint32_t start = hash_slot_start(h);
        for (uint32_t p = 0u; p < BE_MFKV_INDEX_CAP; ++p) {
            const uint32_t idx = (start + p) & (BE_MFKV_INDEX_CAP - 1u);
            const BlockIndexEntry& e = index_slots[idx];
            if (e.occupied == 0u) return -1;
            if (e.occupied == 1u && e.hash_lo == h.lo && e.hash_hi == h.hi) {
                return static_cast<int32_t>(idx);
            }
        }
        return -1;
    }

    void index_insert_locked(const BlockIndexEntry& ent) noexcept {
        if (!index_slots) return;
        const BeMFlashHash128 h{ ent.hash_lo, ent.hash_hi };
        const int32_t existing = index_find_locked(h);
        if (existing >= 0) {
            index_slots[static_cast<uint32_t>(existing)] = ent;
            index_slots[static_cast<uint32_t>(existing)].occupied  = 1u;
            index_slots[static_cast<uint32_t>(existing)].last_tick = ++index_tick;
            return;
        }
        /* Evict oldest entry if load > 75% so open-addressed lookup stays strictly O(1). */
        if (run_stats.active_index_entries >= (BE_MFKV_INDEX_CAP * 3u) / 4u) {
            uint32_t oldest_idx  = 0u;
            uint64_t oldest_tick = UINT64_MAX;
            for (uint32_t i = 0u; i < BE_MFKV_INDEX_CAP; ++i) {
                if (index_slots[i].occupied == 1u && index_slots[i].last_tick < oldest_tick) {
                    oldest_tick = index_slots[i].last_tick;
                    oldest_idx  = i;
                }
            }
            if (oldest_tick != UINT64_MAX) {
                index_slots[oldest_idx].occupied = 2u;
                if (run_stats.active_index_entries > 0u) --run_stats.active_index_entries;
            }
        }
        const uint32_t start = hash_slot_start(h);
        for (uint32_t p = 0u; p < BE_MFKV_INDEX_CAP; ++p) {
            const uint32_t idx = (start + p) & (BE_MFKV_INDEX_CAP - 1u);
            if (index_slots[idx].occupied != 1u) {
                index_slots[idx] = ent;
                index_slots[idx].occupied  = 1u;
                index_slots[idx].last_tick = ++index_tick;
                run_stats.active_index_entries++;
                return;
            }
        }
    }

    int32_t find_pending_locked(BeMFlashHash128 h) const noexcept {
        for (uint32_t i = 0u; i < BE_MFKV_FLUSH_Q_CAP; ++i) {
            if (flush_jobs[i].state != JOB_EMPTY && flush_jobs[i].block_hash == h) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    }

    int32_t find_empty_job_locked() const noexcept {
        for (uint32_t i = 0u; i < BE_MFKV_FLUSH_Q_CAP; ++i) {
            if (flush_jobs[i].state == JOB_EMPTY) return static_cast<int32_t>(i);
        }
        return -1;
    }

    int32_t find_free_bounce_locked() const noexcept {
        for (uint32_t i = 0u; i < BE_MFKV_BOUNCE_SLOTS; ++i) {
            if (!bounce_in_use[i]) return static_cast<int32_t>(i);
        }
        return -1;
    }

    static inline void write_trailer_into_buf(uint8_t* dst, const FlushJob& job) noexcept {
        memset(dst, 0, job.trailer_bytes);
        BeMFlashBlockTrailer tr{};
        tr.magic           = BE_MFKV_TRAILER_MAGIC;
        tr.version         = BE_MFKV_TRAILER_VERSION;
        tr.hash_lo         = job.block_hash.lo;
        tr.hash_hi         = job.block_hash.hi;
        tr.model_tag       = job.model_tag;
        tr.payload_bytes   = job.payload_bytes;
        tr.aligned_payload = job.aligned_payload;
        tr.payload_sum_lo  = job.payload_sum_lo;
        tr.payload_sum_hi  = job.payload_sum_hi;
        tr.token_count     = job.token_count;
        tr.dio_align       = job.trailer_bytes;
        tr.trailer_mix64   = be_mfkv_trailer_digest(tr);
        memcpy(dst, &tr, sizeof(tr));
    }

    bool can_direct_single_iov(const BeMFlashBlockIoDesc& desc, const BlockIndexEntry& ent) const noexcept {
        if (desc.n_iovs != 1u || !desc.iovs[0].ptr) return false;
        if (ent.payload_bytes != ent.aligned_payload) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(desc.iovs[0].ptr);
        uint32_t a = (ent.dio_align >= 512u) ? ent.dio_align : BE_MFKV_DEFAULT_DIO_ALIGN;
        if (dio_align > a) a = dio_align;
        if ((addr & (static_cast<uintptr_t>(a) - 1u)) != 0u) return false;
        if ((desc.iovs[0].len & (static_cast<size_t>(a) - 1u)) != 0u) return false;
        if (desc.iovs[0].len < ent.aligned_payload) return false;
        return true;
    }

    static inline void scatter_and_sum(
        const uint8_t*      src,
        const be_ssd_iov_t* iovs,
        uint32_t            n_iovs,
        uint32_t            total_bytes,
        be_ssd_sum_state_t* sum_st
    ) noexcept {
        uint32_t off = 0u;
        for (uint32_t k = 0u; k < n_iovs && off < total_bytes; ++k) {
            if (!iovs[k].ptr || iovs[k].len == 0u) continue;
            const uint32_t rem  = total_bytes - off;
            const uint32_t take = (iovs[k].len < rem) ? static_cast<uint32_t>(iovs[k].len) : rem;
            memcpy(iovs[k].ptr, src + off, take);
            be_ssd_sum_128_update(sum_st, src + off, take);
            off += take;
        }
    }

    static inline void zero_iovs(const be_ssd_iov_t* iovs, uint32_t n_iovs, uint32_t total_bytes) noexcept {
        uint32_t off = 0u;
        for (uint32_t k = 0u; k < n_iovs && off < total_bytes; ++k) {
            if (!iovs[k].ptr || iovs[k].len == 0u) continue;
            const uint32_t rem  = total_bytes - off;
            const uint32_t take = (iovs[k].len < rem) ? static_cast<uint32_t>(iovs[k].len) : rem;
            memset(iovs[k].ptr, 0, take);
            off += take;
        }
    }

    int probe_block_trailer_on_disk(
        BeMFlashHash128  block_hash,
        uint64_t         expected_model_tag,
        BlockIndexEntry* out_ent,
        uint64_t*        out_meta_bytes
    ) noexcept {
        if (out_meta_bytes) *out_meta_bytes = 0u;
        char bpath[640];
        block_file_path(block_hash, bpath, sizeof(bpath));
        struct stat st{};
        if (::stat(bpath, &st) != 0 || !S_ISREG(st.st_mode)) return 1;

        const uint64_t file_sz = static_cast<uint64_t>(st.st_size);
        const uint32_t tr_sz   = (dio_align > BE_MFKV_TRAILER_BYTES) ? dio_align : BE_MFKV_TRAILER_BYTES;
        if (file_sz < tr_sz) return -4;

        int fd = be_mfkv_open_file(bpath, false, want_direct_io, nullptr);
        if (fd < 0) return 1;

        alignas(4096) uint8_t tr_buf[4096];
        const size_t read_sz = (tr_sz <= sizeof(tr_buf)) ? tr_sz : BE_MFKV_TRAILER_BYTES;
        const bool ok = be_mfkv_pread_exact(fd, tr_buf, read_sz, file_sz - read_sz);
        be_mfkv_fadvise_dontneed(fd);
        ::close(fd);
        if (!ok) return -4;
        if (out_meta_bytes) *out_meta_bytes = read_sz;

        BeMFlashBlockTrailer tr{};
        memcpy(&tr, tr_buf, sizeof(tr));
        if (tr.magic != BE_MFKV_TRAILER_MAGIC || tr.version != BE_MFKV_TRAILER_VERSION ||
            tr.hash_lo != block_hash.lo || tr.hash_hi != block_hash.hi ||
            (expected_model_tag != 0u && tr.model_tag != expected_model_tag) ||
            tr.payload_bytes == 0u || tr.aligned_payload < tr.payload_bytes ||
            tr.aligned_payload + read_sz != file_sz ||
            tr.trailer_mix64 != be_mfkv_trailer_digest(tr)) {
            return -4;
        }
        if (out_ent) {
            out_ent->hash_lo         = tr.hash_lo;
            out_ent->hash_hi         = tr.hash_hi;
            out_ent->model_tag       = tr.model_tag;
            out_ent->payload_sum_lo  = tr.payload_sum_lo;
            out_ent->payload_sum_hi  = tr.payload_sum_hi;
            out_ent->payload_bytes   = static_cast<uint32_t>(tr.payload_bytes);
            out_ent->aligned_payload = static_cast<uint32_t>(tr.aligned_payload);
            out_ent->token_count     = tr.token_count;
            out_ent->dio_align       = (tr.dio_align >= 512u) ? tr.dio_align : BE_MFKV_DEFAULT_DIO_ALIGN;
            out_ent->occupied        = 1u;
        }
        return 0;
    }

    int read_single_block_stream(
        int                        fd,
        const BlockIndexEntry&     ent,
        const BeMFlashBlockIoDesc& desc,
        uint32_t                   want_bytes,
        uint64_t*                  out_disk_bytes
    ) {
        if (out_disk_bytes) *out_disk_bytes = 0u;
        be_ssd_sum_state_t sum_st;
        be_ssd_sum_128_init(&sum_st, want_bytes);

        /* Fast zero-copy direct DIO straight into destination paged-KV / VMM slab! */
        if (can_direct_single_iov(desc, ent)) {
            uint8_t* dst = static_cast<uint8_t*>(desc.iovs[0].ptr);
            if (!be_mfkv_pread_exact(fd, dst, ent.aligned_payload, 0u)) return -4;
            if (out_disk_bytes) *out_disk_bytes = ent.aligned_payload;
            be_ssd_sum_128_update(&sum_st, dst, want_bytes);
        } else {
            /* Stream through ONE claimed fixed bounce slot (0 B heap allocation!). */
            uint32_t bslot = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                state_cv.wait(lk, [this]() { return find_free_bounce_locked() >= 0; });
                bslot = static_cast<uint32_t>(find_free_bounce_locked());
                bounce_in_use[bslot] = true;
            }
            uint8_t* buf = bounce_slot_ptr(bslot);
            uint64_t file_pos = 0u;
            uint32_t iov_idx  = 0u;
            size_t   iov_off  = 0u;
            uint32_t pay_got  = 0u;
            bool ok = true;

            while (file_pos < ent.aligned_payload) {
                const uint64_t rem_file = ent.aligned_payload - file_pos;
                const size_t chunk = (rem_file > BE_MFKV_BOUNCE_SLOT_BYTES)
                    ? BE_MFKV_BOUNCE_SLOT_BYTES
                    : static_cast<size_t>(rem_file);
#if defined(BE_MFKV_HAS_RAW_URING)
                if (run_stats.uring_enabled && !read_uring.retired && read_uring.fd >= 0) {
                    int32_t cres = -EIO;
                    const bool qok = read_uring.queue_rw_sqe(false, fd, file_pos, buf,
                                                             static_cast<uint32_t>(chunk), 1u) &&
                                     read_uring.submit_and_reap(1u, [&](uint64_t, int32_t r) { cres = r; });
                    ok = qok && (cres == static_cast<int32_t>(chunk));
                    if (ok) {
                        std::lock_guard<std::mutex> lk(mu);
                        run_stats.uring_read_batches++;
                    }
                } else
#endif
                {
                    ok = be_mfkv_pread_exact(fd, buf, chunk, file_pos);
                }
                if (!ok) break;
                file_pos += chunk;

                size_t cur = 0u;
                while (cur < chunk && pay_got < want_bytes && iov_idx < desc.n_iovs) {
                    if (!desc.iovs[iov_idx].ptr || desc.iovs[iov_idx].len == 0u) {
                        ++iov_idx;
                        iov_off = 0u;
                        continue;
                    }
                    const size_t rem_iov = desc.iovs[iov_idx].len - iov_off;
                    const size_t rem_pay = want_bytes - pay_got;
                    size_t take = chunk - cur;
                    if (rem_iov < take) take = rem_iov;
                    if (rem_pay < take) take = rem_pay;
                    memcpy(static_cast<uint8_t*>(desc.iovs[iov_idx].ptr) + iov_off, buf + cur, take);
                    be_ssd_sum_128_update(&sum_st, buf + cur, take);
                    cur     += take;
                    iov_off += take;
                    pay_got += static_cast<uint32_t>(take);
                    if (iov_off == desc.iovs[iov_idx].len) {
                        ++iov_idx;
                        iov_off = 0u;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu);
                bounce_in_use[bslot] = false;
            }
            state_cv.notify_all();

            if (!ok || pay_got < want_bytes) return -4;
            if (out_disk_bytes) *out_disk_bytes = file_pos;
        }

        uint64_t c_lo = 0u, c_hi = 0u;
        be_ssd_sum_128_final(&sum_st, &c_lo, &c_hi);
        if (c_lo != ent.payload_sum_lo || c_hi != ent.payload_sum_hi) {
            return -4;
        }
        return 0;
    }

    bool persist_job_to_disk(
        const FlushJob& job,
        bool            from_writer_thread,
        uint64_t*       out_bytes_written,
        uint64_t*       out_uring_ops
    ) noexcept {
        if (out_bytes_written) *out_bytes_written = 0u;
        if (out_uring_ops)     *out_uring_ops     = 0u;
        if (job.bounce_slot < 0) return false;

        char bpath[640];
        char tpath[656];
        block_file_path(job.block_hash, bpath, sizeof(bpath));
        snprintf(tpath, sizeof(tpath), "%s.tmp", bpath);

        int fd = be_mfkv_open_file(tpath, true, want_direct_io, nullptr);
        if (fd < 0) return false;

        uint8_t* bptr = bounce_slot_ptr(static_cast<uint32_t>(job.bounce_slot));
        uint64_t written = 0u;
        uint64_t uops    = 0u;
        bool ok = true;

        auto write_chunk = [&](const uint8_t* ptr, uint32_t len, uint64_t foff) -> bool {
#if defined(BE_MFKV_HAS_RAW_URING)
            if (from_writer_thread && run_stats.uring_enabled && !write_uring.retired && write_uring.fd >= 0) {
                if (write_uring.write_fixed_sync(fd, foff, const_cast<uint8_t*>(ptr), len)) {
                    ++uops;
                    return true;
                }
            }
#else
            (void)from_writer_thread;
#endif
            return be_mfkv_pwrite_exact(fd, ptr, len, foff);
        };

        if (job.precopied) {
            const uint32_t total_len = job.aligned_payload + job.trailer_bytes;
            ok = write_chunk(bptr, total_len, 0u);
            if (ok) written = total_len;
        } else {
            /* Stream large (>1 MiB) block in 1 MiB fixed bounce chunks with 0 B heap allocation! */
            uint64_t foff = 0u;
            size_t filled = 0u;
            for (uint32_t i = 0u; ok && i < job.n_iovs; ++i) {
                const uint8_t* sp = static_cast<const uint8_t*>(job.iovs[i].ptr);
                size_t sl = job.iovs[i].len;
                while (ok && sl > 0u) {
                    const size_t room = BE_MFKV_BOUNCE_SLOT_BYTES - filled;
                    const size_t take = (sl < room) ? sl : room;
                    memcpy(bptr + filled, sp, take);
                    filled += take;
                    sp     += take;
                    sl     -= take;
                    if (filled == BE_MFKV_BOUNCE_SLOT_BYTES) {
                        ok = write_chunk(bptr, static_cast<uint32_t>(filled), foff);
                        if (ok) { foff += filled; written += filled; filled = 0u; }
                    }
                }
            }
            if (ok) {
                const size_t rem_pad = (job.aligned_payload > job.payload_bytes)
                    ? static_cast<size_t>(job.aligned_payload - job.payload_bytes)
                    : 0u;
                if (rem_pad > 0u) {
                    if (filled + rem_pad > BE_MFKV_BOUNCE_SLOT_BYTES) {
                        ok = write_chunk(bptr, static_cast<uint32_t>(filled), foff);
                        if (ok) { foff += filled; written += filled; filled = 0u; }
                    }
                    if (ok) {
                        memset(bptr + filled, 0, rem_pad);
                        filled += rem_pad;
                    }
                }
            }
            if (ok) {
                if (filled + job.trailer_bytes > BE_MFKV_BOUNCE_SLOT_BYTES) {
                    ok = write_chunk(bptr, static_cast<uint32_t>(filled), foff);
                    if (ok) { foff += filled; written += filled; filled = 0u; }
                }
                if (ok) {
                    write_trailer_into_buf(bptr + filled, job);
                    filled += job.trailer_bytes;
                    ok = write_chunk(bptr, static_cast<uint32_t>(filled), foff);
                    if (ok) { foff += filled; written += filled; filled = 0u; }
                }
            }
        }

        be_mfkv_fadvise_dontneed(fd);
        ::close(fd);

        if (!ok || ::rename(tpath, bpath) != 0) {
            (void)::unlink(tpath);
            return false;
        }
        if (out_bytes_written) *out_bytes_written = written;
        if (out_uring_ops)     *out_uring_ops     = uops;
        return true;
    }

    void writer_loop() {
        while (true) {
            uint32_t job_idx = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                writer_cv.wait(lk, [this]() { return writer_stop || fq_count > 0u; });
                if (writer_stop && fq_count == 0u) return;
                job_idx = fq_ring[fq_head];
                fq_head = (fq_head + 1u) % BE_MFKV_FLUSH_Q_CAP;
                --fq_count;
                flush_jobs[job_idx].state = JOB_WRITING;
            }

            if (debug_write_delay_us > 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(debug_write_delay_us));
            }

            const FlushJob& job = flush_jobs[job_idx];
            uint64_t wr_bytes  = 0u;
            uint64_t uring_ops = 0u;
            const bool ok = persist_job_to_disk(job, true, &wr_bytes, &uring_ops);

            {
                std::lock_guard<std::mutex> lk(mu);
                if (ok) {
                    BlockIndexEntry ent{};
                    ent.hash_lo         = job.block_hash.lo;
                    ent.hash_hi         = job.block_hash.hi;
                    ent.model_tag       = job.model_tag;
                    ent.payload_sum_lo  = job.payload_sum_lo;
                    ent.payload_sum_hi  = job.payload_sum_hi;
                    ent.payload_bytes   = job.payload_bytes;
                    ent.aligned_payload = job.aligned_payload;
                    ent.token_count     = job.token_count;
                    ent.dio_align       = dio_align;
                    index_insert_locked(ent);
                    run_stats.ssd_blk_writes++;
                    run_stats.logical_bytes_written += job.payload_bytes;
                    run_stats.ssd_bytes_written     += wr_bytes;
                    run_stats.uring_write_ops       += uring_ops;
                }
                if (job.bounce_slot >= 0 && static_cast<uint32_t>(job.bounce_slot) < BE_MFKV_BOUNCE_SLOTS) {
                    bounce_in_use[static_cast<uint32_t>(job.bounce_slot)] = false;
                    if (active_write_bounces > 0u) --active_write_bounces;
                }
                flush_jobs[job_idx].state       = JOB_EMPTY;
                flush_jobs[job_idx].bounce_slot = -1;
                flush_jobs[job_idx].block_hash  = BeMFlashHash128{};
            }
            state_cv.notify_all();
        }
    }
};

#endif /* BLOODENGINE_SPARK_MFLASHKV_URING_H */
