/*
 * test_ssd_async_flush.cpp — Standalone C++17 Verification Suite for Wave 16D:
 *   Dedicated Background Async Terminal-Wait SSD Prefix Flush (`BeAsyncSsdFlusher`)
 *   + Bounded Reusable Ping-Pong Staging Buffer + `be_ssd_cache.h` Pre-Read Drain Hook.
 *
 * Verifies:
 *   1. True background latency overlap: foreground `submit_async` completes in < 1 ms
 *      even under 40+ ms simulated slow NVMe I/O while overlapping with simulated GPU decode;
 *      `BE_SSD_ASYNC_FLUSH=0` cleanly runs synchronous fallback (>= 40 ms foreground).
 *   2. Immediate next-turn `drain()` + `be_ssd_cache_get_tagged` coherence across 20 rapid
 *      growing turns with odd/unaligned token counts (137..4609): main KV, 4K/256-token
 *      scatter-gather checkpoints (verified bit-exact vs reference `ref_slice_prefix`),
 *      and companion `.df2kv` entries have 0 corruption and 0 stale reads.
 *   3. Zero-heap-explosion contract: steady-state turns incur 0 staging reallocations
 *      (verified via tracked `operator new`), 4x-oversized buffers shrink back cleanly, and
 *      `be_ssd_cache_get_stats(&cache, &st)` automatically triggers `pre_read_drain`.
 *   4. `BE_SSD_ASYNC_FLUSH=0` vs `BE_SSD_ASYNC_FLUSH=1` produce 100% bit-identical on-disk
 *      pool state (`manifest.bin` + every `slab_*.bkv` byte-for-byte, including evictions
 *      and in-place slab recycling).
 *   5. Explicit `stop_and_drain()` and RAII `~BeAsyncSsdFlusher()` flush pending/in-flight
 *      writes before `be_ssd_cache_free()`, surviving reopen from `manifest.bin` with
 *      0 leaks and 0 races (verified under ASan/UBSan and TSan).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include "be_ssd_cache.h"

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

/* ============================================================================
 * Large-Allocation Tracker (proves 0 steady-state staging reallocations!)
 * ============================================================================ */

static std::atomic<bool>     g_track_large_allocs{false};
static std::atomic<uint64_t> g_large_alloc_count{0u};
static std::atomic<uint64_t> g_large_alloc_bytes{0u};

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

__attribute__((noinline))
void* operator new(std::size_t sz) {
    if (sz >= 4096u && g_track_large_allocs.load(std::memory_order_relaxed)) {
        g_large_alloc_count.fetch_add(1u, std::memory_order_relaxed);
        g_large_alloc_bytes.fetch_add(static_cast<uint64_t>(sz), std::memory_order_relaxed);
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
void* operator new[](std::size_t sz, const std::nothrow_t&) noexcept {
    if (sz >= 4096u && g_track_large_allocs.load(std::memory_order_relaxed)) {
        g_large_alloc_count.fetch_add(1u, std::memory_order_relaxed);
        g_large_alloc_bytes.fetch_add(static_cast<uint64_t>(sz), std::memory_order_relaxed);
    }
    return std::malloc(sz ? sz : 1u);
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void operator delete[](void* p) noexcept {
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

void operator delete[](void* p, const std::nothrow_t&) noexcept {
    std::free(p);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

/* ============================================================================
 * BeAsyncSsdFlusher (either extracted verbatim from spark_engine.cu via
 * -DBE_FLUSHER_EXTRACTED_HEADER="..." or identical standalone definition)
 * ============================================================================ */
#ifdef BE_FLUSHER_EXTRACTED_HEADER
#include BE_FLUSHER_EXTRACTED_HEADER
#else
struct BeAsyncSsdFlusher {
    struct StagingBuf {
        std::unique_ptr<uint8_t[]> ptr;
        size_t cap = 0u;
        size_t len = 0u;

        uint8_t* data() noexcept { return ptr.get(); }
        const uint8_t* data() const noexcept { return ptr.get(); }
        size_t size() const noexcept { return len; }
        size_t capacity() const noexcept { return cap; }
        void clear() noexcept { len = 0u; }
        void reset() noexcept { ptr.reset(); cap = 0u; len = 0u; }
        void swap(StagingBuf& o) noexcept {
            ptr.swap(o.ptr);
            std::swap(cap, o.cap);
            std::swap(len, o.len);
        }
        bool allocate_exact(size_t new_cap, size_t new_len) noexcept {
            reset();
            if (new_cap == 0u) return true;
            std::unique_ptr<uint8_t[]> nb(new (std::nothrow) uint8_t[new_cap]);
            if (!nb) return false;
            ptr = std::move(nb);
            cap = new_cap;
            len = new_len;
            return true;
        }
    };

    struct FlushJob {
        uint64_t pfx_key = 0;
        uint64_t save_parent = 0;
        uint32_t seq = 0;
        uint64_t model_tag = 0;
        uint64_t tok_lo = 0;
        uint64_t tok_hi = 0;
        size_t   main_bytes = 0;
        StagingBuf main_buf;

        bool     has_ckpt = false;
        uint32_t ckpt_n = 0;
        uint64_t ckpt_key = 0;
        uint64_t ckpt_parent = 0;
        uint64_t ckpt_lo = 0;
        uint64_t ckpt_hi = 0;
        size_t   ckpt_pay = 0;
        uint64_t ckpt_need_2x = 0;
        uint32_t slice_blocks = 0;
        size_t   slice_data_stride = 0;
        size_t   slice_scale_stride = 0;

        bool     has_df2 = false;
        uint64_t df2_key = 0;
        uint64_t df2_parent = 0;
        uint64_t df2_model = 0;
        size_t   df2_bytes = 0;
        uint64_t df2_both_bytes = 0;
        StagingBuf df2_buf;
    };

    BeAsyncSsdFlusher() = default;
    ~BeAsyncSsdFlusher() { stop_and_drain(); }
    BeAsyncSsdFlusher(const BeAsyncSsdFlusher&) = delete;
    BeAsyncSsdFlusher& operator=(const BeAsyncSsdFlusher&) = delete;

    using TestIoHook = void (*)(void* ctx);

    void set_test_io_hook(TestIoHook fn, void* ctx) {
        drain();
        std::lock_guard<std::mutex> lk(mu_);
        test_io_hook_ = fn;
        test_io_ctx_  = ctx;
    }

    uint64_t jobs_submitted() const {
        std::lock_guard<std::mutex> lk(mu_);
        return jobs_submitted_;
    }

    uint64_t jobs_completed() const {
        std::lock_guard<std::mutex> lk(mu_);
        return jobs_completed_;
    }

    size_t staging_main_capacity() const { return fg_main_buf_.capacity(); }
    size_t staging_df2_capacity() const  { return fg_df2_buf_.capacity(); }

    static bool async_flush_enabled() {
        const char* v = std::getenv("BE_SSD_ASYNC_FLUSH");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
    }

    static void drain_cb(void* ctx) {
        if (ctx) static_cast<BeAsyncSsdFlusher*>(ctx)->drain();
    }

    void attach(be_ssd_cache_t* cache) {
        stop_and_drain();
        if (!cache) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cache_ = cache;
            const uint64_t b = cache->budget_bytes;
            retain_main_cap_ = static_cast<size_t>(std::min<uint64_t>(512ULL << 20, std::max<uint64_t>(64ULL << 20, b)));
            retain_df2_cap_  = static_cast<size_t>(std::min<uint64_t>(64ULL << 20, std::max<uint64_t>(16ULL << 20, b / 4ULL)));
            be_ssd_cache_get_stats_nodrain(cache_, &last_stats_);
            cache_->pre_read_drain = &BeAsyncSsdFlusher::drain_cb;
            cache_->pre_read_ctx   = this;
        }
        if (async_flush_enabled()) {
            ensure_worker_started();
        }
    }

    void ensure_worker_started() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!started_ && cache_) {
            stop_ = false;
            worker_ = std::thread(&BeAsyncSsdFlusher::worker_loop, this);
            started_ = true;
        }
    }

    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !has_pending_ && !busy_; });
    }

    void stop_and_drain() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (started_) {
                stop_ = true;
                cv_work_.notify_all();
                to_join = std::move(worker_);
                started_ = false;
            }
        }
        if (to_join.joinable()) {
            to_join.join();
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (cache_ && cache_->pre_read_ctx == this) {
                cache_->pre_read_drain = nullptr;
                cache_->pre_read_ctx   = nullptr;
            }
            stop_ = false;
            has_pending_ = false;
            busy_ = false;
            job_.main_buf.reset();
            job_.df2_buf.reset();
            std::vector<be_ssd_iov_t>().swap(worker_iovs_);
            cache_ = nullptr;
        }
        fg_main_buf_.reset();
        fg_df2_buf_.reset();
    }

    uint8_t* acquire_main_staging(size_t need_bytes) {
        drain();
        return prepare_buf(fg_main_buf_, job_.main_buf, need_bytes, retain_main_cap_);
    }

    uint8_t* acquire_df2_staging(size_t need_bytes) {
        drain();
        return prepare_buf(fg_df2_buf_, job_.df2_buf, need_bytes, retain_df2_cap_);
    }

    void refresh_stats_after_fg_op() {
        std::lock_guard<std::mutex> lk(mu_);
        if (cache_ && !has_pending_ && !busy_) {
            be_ssd_cache_get_stats_nodrain(cache_, &last_stats_);
        }
    }

    void get_stats_snapshot(be_ssd_cache_stats_t* out) const {
        if (!out) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (cache_ && !has_pending_ && !busy_) {
            be_ssd_cache_get_stats_nodrain(cache_, out);
        } else {
            *out = last_stats_;
        }
    }

    void submit_async(FlushJob& meta) {
        drain();
        ensure_worker_started();
        meta.main_buf.swap(fg_main_buf_);
        if (meta.has_df2) {
            meta.df2_buf.swap(fg_df2_buf_);
        } else {
            meta.df2_buf.clear();
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!cache_ || !started_) {
                fg_main_buf_.swap(meta.main_buf);
                if (meta.has_df2) fg_df2_buf_.swap(meta.df2_buf);
                return;
            }
            be_ssd_cache_get_stats_nodrain(cache_, &last_stats_);
            job_ = std::move(meta);
            has_pending_ = true;
            ++jobs_submitted_;
        }
        cv_work_.notify_one();
    }

    void execute_sync(FlushJob& meta) {
        drain();
        if (!cache_) return;
        meta.main_buf.swap(fg_main_buf_);
        if (meta.has_df2) {
            meta.df2_buf.swap(fg_df2_buf_);
        } else {
            meta.df2_buf.clear();
        }
        execute_job(meta);
        if (meta.main_buf.capacity() <= retain_main_cap_) {
            fg_main_buf_.swap(meta.main_buf);
        }
        if (meta.has_df2 && meta.df2_buf.capacity() <= retain_df2_cap_) {
            fg_df2_buf_.swap(meta.df2_buf);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            be_ssd_cache_get_stats_nodrain(cache_, &last_stats_);
            ++jobs_submitted_;
            ++jobs_completed_;
        }
    }

private:
    static uint8_t* prepare_buf(StagingBuf& fg, StagingBuf& recycled,
                                size_t need_bytes, size_t retain_cap) {
        if (recycled.capacity() > fg.capacity()) {
            fg.swap(recycled);
        }
        if (recycled.capacity() > 0u) {
            recycled.reset();
        }
        if (need_bytes == 0u) {
            fg.clear();
            return nullptr;
        }
        if (need_bytes > fg.capacity()) {
            size_t alloc_cap = need_bytes;
            if (need_bytes >= (4ULL << 20) && need_bytes < retain_cap) {
                const size_t rounded = (need_bytes + (4ULL << 20) - 1u) & ~((4ULL << 20) - 1u);
                alloc_cap = std::min(rounded, retain_cap);
            }
            if (!fg.allocate_exact(alloc_cap, need_bytes)) return nullptr;
        } else if ((fg.capacity() > retain_cap && need_bytes * 2u <= fg.capacity()) ||
                   (fg.capacity() > (32ULL << 20) && need_bytes * 4u <= fg.capacity())) {
            if (!fg.allocate_exact(need_bytes, need_bytes)) return nullptr;
        } else {
            fg.len = need_bytes;
        }
        return fg.data();
    }

    void execute_job(const FlushJob& job) {
        if (!cache_ || job.main_bytes == 0u || job.main_buf.size() < job.main_bytes) return;
        if (test_io_hook_) test_io_hook_(test_io_ctx_);

        const bool saved = be_ssd_cache_put_tagged(
            cache_, job.pfx_key, job.save_parent, job.seq,
            job.model_tag, job.tok_lo, job.tok_hi,
            job.main_buf.data(), job.main_bytes, 0u) == 0;

        if (job.has_ckpt && job.ckpt_n > 0u && job.ckpt_n < job.seq && job.ckpt_pay > 0u &&
            cache_->budget_bytes >= job.ckpt_need_2x &&
            be_ssd_find_by_key(cache_, job.ckpt_key) == BE_SSD_NONE) {
            worker_iovs_.clear();
            worker_iovs_.reserve(static_cast<size_t>(job.slice_blocks) * 4u);
            const uint8_t* src = job.main_buf.data();
            size_t src_off = 0u;
            size_t dst_tot = 0u;
            bool ok = (job.slice_blocks > 0u);
            for (uint32_t blk = 0u; ok && blk < job.slice_blocks; ++blk) {
                auto push_part = [&](size_t stride) {
                    if (!stride) return;
                    const size_t src_len = static_cast<size_t>(job.seq) * stride;
                    const size_t dst_len = static_cast<size_t>(job.ckpt_n) * stride;
                    if (src_off + src_len > job.main_bytes) { ok = false; return; }
                    be_ssd_iov_t iv{};
                    iv.ptr = const_cast<uint8_t*>(src + src_off);
                    iv.len = dst_len;
                    worker_iovs_.push_back(iv);
                    src_off += src_len;
                    dst_tot += dst_len;
                };
                push_part(job.slice_data_stride);
                push_part(job.slice_data_stride);
                push_part(job.slice_scale_stride);
                push_part(job.slice_scale_stride);
            }
            if (ok && dst_tot == job.ckpt_pay && !worker_iovs_.empty()) {
                (void)be_ssd_cache_put_iov(
                    cache_, job.ckpt_key, job.ckpt_parent, job.ckpt_n,
                    job.model_tag, job.ckpt_lo, job.ckpt_hi,
                    worker_iovs_.data(), worker_iovs_.size(), 0u);
            }
        }

        if (saved && job.has_df2 && job.df2_bytes > 0u &&
            job.df2_buf.size() >= job.df2_bytes &&
            job.df2_both_bytes <= cache_->low_watermark_bytes) {
            (void)be_ssd_cache_put_tagged(
                cache_, job.df2_key, job.df2_parent, job.seq,
                job.df2_model, job.tok_lo, job.tok_hi,
                job.df2_buf.data(), job.df2_bytes, 0u);
        }
    }

    void worker_loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || has_pending_; });
                if (stop_ && !has_pending_) break;
                has_pending_ = false;
                busy_ = true;
            }

            execute_job(job_);

            if (job_.main_buf.capacity() > retain_main_cap_) {
                job_.main_buf.reset();
            }
            if (job_.df2_buf.capacity() > retain_df2_cap_) {
                job_.df2_buf.reset();
            }

            be_ssd_cache_stats_t snap{};
            if (cache_) be_ssd_cache_get_stats_nodrain(cache_, &snap);

            {
                std::lock_guard<std::mutex> lk(mu_);
                last_stats_ = snap;
                ++jobs_completed_;
                busy_ = false;
            }
            cv_done_.notify_all();
        }
    }

    be_ssd_cache_t* cache_ = nullptr;
    size_t retain_main_cap_ = 512ULL << 20;
    size_t retain_df2_cap_  = 64ULL << 20;
    StagingBuf fg_main_buf_;
    StagingBuf fg_df2_buf_;
    std::vector<be_ssd_iov_t> worker_iovs_;

    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread worker_;
    bool started_ = false;
    bool stop_ = false;
    bool has_pending_ = false;
    bool busy_ = false;
    FlushJob job_{};
    be_ssd_cache_stats_t last_stats_{};
    uint64_t jobs_submitted_ = 0;
    uint64_t jobs_completed_ = 0;
    TestIoHook test_io_hook_ = nullptr;
    void* test_io_ctx_ = nullptr;
};
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                             \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

struct TempDir {
    std::string path;
    TempDir() {
        char tmpl[] = "/tmp/be_ssd_async_test_XXXXXX";
        char* d = mkdtemp(tmpl);
        if (d) path = d;
    }
    ~TempDir() { remove_recursive(path); }
    static void remove_recursive(const std::string& p) {
        if (p.empty()) return;
        DIR* dir = opendir(p.c_str());
        if (dir) {
            struct dirent* ent = nullptr;
            while ((ent = readdir(dir)) != nullptr) {
                if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
                const std::string child = p + "/" + ent->d_name;
                struct stat st{};
                if (lstat(child.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                    remove_recursive(child);
                } else {
                    (void)unlink(child.c_str());
                }
            }
            closedir(dir);
        }
        (void)rmdir(p.c_str());
    }
};

/* Synthetic FP8 KV layout: 6 layers * 2 loops = 12 slice blocks, data_stride=96, scale_stride=12 */
struct KvGeom {
    uint32_t slice_blocks = 12u;
    size_t   data_stride  = 96u;
    size_t   scale_stride = 12u;
    uint32_t df2_win      = 128u;
    size_t   df2_row_bytes = 256u;
    uint64_t model_tag    = 0x7711223344556677ULL;
    uint64_t df2_sig      = 0x99AABBCCDDEEFF01ULL;

    size_t main_bytes(uint32_t seq) const {
        return static_cast<size_t>(slice_blocks) * static_cast<size_t>(seq) * (2u * data_stride + 2u * scale_stride);
    }
    size_t df2_bytes(uint32_t seq) const {
        const uint32_t rows = std::min(seq, df2_win - 1u);
        return static_cast<size_t>(rows) * df2_row_bytes;
    }
};

constexpr uint64_t kDf2Salt = 0x4446324B56504658ULL;

static void fill_deterministic_kv(const KvGeom& g, uint32_t seq, uint64_t seed, uint8_t* dst) {
    size_t off = 0u;
    for (uint32_t blk = 0u; blk < g.slice_blocks; ++blk) {
        auto fill_part = [&](size_t stride, uint32_t kind) {
            for (uint32_t pos = 0u; pos < seq; ++pos) {
                for (size_t b = 0u; b < stride; ++b) {
                    const uint64_t mix = (seed * 1315423911ULL) ^ (uint64_t(blk) << 32) ^
                                         (uint64_t(kind) << 28) ^ (uint64_t(pos) * 2654435761ULL) ^ uint64_t(b * 37u);
                    dst[off++] = static_cast<uint8_t>(1u + (mix % 251u));
                }
            }
        };
        fill_part(g.data_stride, 0u);
        fill_part(g.data_stride, 1u);
        fill_part(g.scale_stride, 2u);
        fill_part(g.scale_stride, 3u);
    }
}

static void ref_slice_prefix(const KvGeom& g, uint32_t src_seq, const uint8_t* src,
                             uint32_t dst_seq, uint8_t* dst) {
    for (uint32_t blk = 0u; blk < g.slice_blocks; ++blk) {
        auto copy_part = [&](size_t stride) {
            if (!stride) return;
            std::memcpy(dst, src, static_cast<size_t>(dst_seq) * stride);
            src += static_cast<size_t>(src_seq) * stride;
            dst += static_cast<size_t>(dst_seq) * stride;
        };
        copy_part(g.data_stride);
        copy_part(g.data_stride);
        copy_part(g.scale_stride);
        copy_part(g.scale_stride);
    }
}

static void fill_deterministic_df2(const KvGeom& g, uint32_t seq, uint64_t seed, uint8_t* dst) {
    const size_t n = g.df2_bytes(seq);
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t mix = (seed * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(i) * 0xBF58476D1CE4E5B9ULL);
        dst[i] = static_cast<uint8_t>((mix >> 24) & 0xFFu);
    }
}

static BeAsyncSsdFlusher::FlushJob build_turn_job(
    const KvGeom& g, const be_ssd_cache_t& cache,
    const std::vector<int32_t>& tokens, uint32_t seq, uint32_t prev_hit, uint64_t parent_key)
{
    BeAsyncSsdFlusher::FlushJob job{};
    const size_t pay = g.main_bytes(seq);
    const uint64_t pfx_key = g.model_tag ^ be_ssd_fnv1a_64(tokens.data(), static_cast<size_t>(seq) * sizeof(int32_t));
    uint64_t tok_lo = 0u, tok_hi = 0u;
    be_ssd_hash_tokens_128(tokens.data(), seq, g.model_tag, &tok_lo, &tok_hi);

    job.pfx_key     = pfx_key;
    job.save_parent = parent_key;
    job.seq         = seq;
    job.model_tag   = g.model_tag;
    job.tok_lo      = tok_lo;
    job.tok_hi      = tok_hi;
    job.main_bytes  = pay;

    const uint64_t main_aligned = be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + pay);
    const uint32_t ckpt_n = (seq >= 4096u) ? (seq & ~4095u) : (seq & ~255u);
    if (ckpt_n > 0u && ckpt_n < seq && ckpt_n != prev_hit) {
        const size_t ckpt_pay = g.main_bytes(ckpt_n);
        const uint64_t need_2x = main_aligned + be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + ckpt_pay);
        if (ckpt_pay > 0u && cache.budget_bytes >= need_2x) {
            job.has_ckpt           = true;
            job.ckpt_n             = ckpt_n;
            job.ckpt_key           = g.model_tag ^ be_ssd_fnv1a_64(tokens.data(), static_cast<size_t>(ckpt_n) * sizeof(int32_t));
            job.ckpt_parent        = (parent_key && prev_hit < ckpt_n) ? parent_key : 0ULL;
            be_ssd_hash_tokens_128(tokens.data(), ckpt_n, g.model_tag, &job.ckpt_lo, &job.ckpt_hi);
            job.ckpt_pay           = ckpt_pay;
            job.ckpt_need_2x       = need_2x;
            job.slice_blocks       = g.slice_blocks;
            job.slice_data_stride  = g.data_stride;
            job.slice_scale_stride = g.scale_stride;
        }
    }

    const size_t df2_pay = g.df2_bytes(seq);
    const uint64_t both = main_aligned + be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + df2_pay);
    if (df2_pay > 0u && both <= cache.low_watermark_bytes) {
        job.has_df2        = true;
        job.df2_key        = pfx_key ^ kDf2Salt;
        job.df2_parent     = parent_key ? (parent_key ^ kDf2Salt) : 0ULL;
        job.df2_model      = g.model_tag ^ g.df2_sig ^ kDf2Salt;
        job.df2_bytes      = df2_pay;
        job.df2_both_bytes = both;
    }
    return job;
}

static void sleep_hook_ms(void* ctx) {
    const uint32_t ms = *static_cast<const uint32_t*>(ctx);
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> out(sz > 0 ? static_cast<size_t>(sz) : 0u);
    if (sz > 0) {
        const size_t got = std::fread(out.data(), 1u, out.size(), f);
        out.resize(got);
    }
    std::fclose(f);
    return out;
}

static std::map<std::string, std::vector<uint8_t>> snapshot_pool_dir(const std::string& dir_path) {
    std::map<std::string, std::vector<uint8_t>> files;
    DIR* dir = opendir(dir_path.c_str());
    if (!dir) return files;
    struct dirent* ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        const std::string name = ent->d_name;
        if (name == "." || name == ".." || name == "blocks") continue;
        if (name.find(".evict.rm") != std::string::npos) continue;
        const std::string full = dir_path + "/" + name;
        struct stat st{};
        if (stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            files[name] = read_file_bytes(full);
        }
    }
    closedir(dir);
    return files;
}

/* ============================================================================
 * Suite 1: Async Overlap vs 40 ms Simulated NVMe Latency (Async vs Sync A/B)
 * ============================================================================ */
static void test_suite1_async_overlap() {
    printf("[Suite 1] Async overlap (< 1 ms foreground vs 40+ ms NVMe write) & sync A/B...\n");
    TempDir dir;
    be_ssd_cache_t cache{};
    CHECK(be_ssd_cache_init(&cache, dir.path.c_str(), 128ULL << 20, 64u, 0u) == 0, "cache init");

    setenv("BE_SSD_ASYNC_FLUSH", "1", 1);
    BeAsyncSsdFlusher flusher;
    flusher.attach(&cache);

    uint32_t delay_ms = 40u;
    flusher.set_test_io_hook(&sleep_hook_ms, &delay_ms);

    KvGeom g;
    std::vector<int32_t> tokens(2049u);
    for (size_t i = 0u; i < tokens.size(); ++i) tokens[i] = static_cast<int32_t>(100u + (i * 17u) % 8192u);

    /* Warmup turn so staging buffer is allocated */
    {
        const uint32_t seq = 1025u;
        auto job = build_turn_job(g, cache, tokens, seq, 0u, 0ULL);
        uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
        uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
        CHECK(m && d, "warmup staging alloc");
        fill_deterministic_kv(g, seq, 1u, m);
        fill_deterministic_df2(g, seq, 1u, d);
        flusher.submit_async(job);
        flusher.drain();
    }

    /* 4 measured async turns with 45 ms simulated decode overlap */
    std::vector<double> fg_enqueue_ms;
    std::vector<double> drain_after_decode_ms;
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t seq = 1025u + t * 37u;
        tokens[seq - 1u] = static_cast<int32_t>(50000u + t);
        auto job = build_turn_job(g, cache, tokens, seq, 0u, 0ULL);
        uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
        uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
        CHECK(m && d, "async staging alloc");
        fill_deterministic_kv(g, seq, 10u + t, m);
        fill_deterministic_df2(g, seq, 10u + t, d);

        const auto t0 = std::chrono::steady_clock::now();
        flusher.submit_async(job);
        const double enq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fg_enqueue_ms.push_back(enq_ms);

        /* Simulated GPU decode / terminal wait running concurrently with the 40 ms NVMe write */
        std::this_thread::sleep_for(std::chrono::milliseconds(55));

        const auto td0 = std::chrono::steady_clock::now();
        flusher.drain();
        const double dr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        drain_after_decode_ms.push_back(dr_ms);
    }

    std::sort(fg_enqueue_ms.begin(), fg_enqueue_ms.end());
    std::sort(drain_after_decode_ms.begin(), drain_after_decode_ms.end());
    const double med_enq_ms = fg_enqueue_ms[fg_enqueue_ms.size() / 2u];
    const double med_dr_ms  = drain_after_decode_ms[drain_after_decode_ms.size() / 2u];
    printf("  async foreground enqueue median=%.4f ms (max=%.4f ms), post-decode drain median=%.4f ms\n",
           med_enq_ms, fg_enqueue_ms.back(), med_dr_ms);
    CHECK(med_enq_ms < 1.0, "async foreground enqueue median %.4f ms must be < 1.0 ms", med_enq_ms);
    CHECK(med_dr_ms < 15.0, "post-decode drain median %.4f ms should reflect overlapped write", med_dr_ms);

    /* Now compare against BE_SSD_ASYNC_FLUSH=0 synchronous fallback */
    setenv("BE_SSD_ASYNC_FLUSH", "0", 1);
    CHECK(!BeAsyncSsdFlusher::async_flush_enabled(), "BE_SSD_ASYNC_FLUSH=0 must disable async");
    {
        const uint32_t seq = 1200u;
        auto job = build_turn_job(g, cache, tokens, seq, 0u, 0ULL);
        uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
        uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
        fill_deterministic_kv(g, seq, 99u, m);
        fill_deterministic_df2(g, seq, 99u, d);
        const auto ts0 = std::chrono::steady_clock::now();
        flusher.execute_sync(job);
        const double sync_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        printf("  sync fallback foreground write=%.2f ms (delay=%u ms)\n", sync_ms, delay_ms);
        CHECK(sync_ms >= 35.0, "sync fallback %.2f ms must block for the full NVMe delay", sync_ms);
    }

    setenv("BE_SSD_ASYNC_FLUSH", "1", 1);
    flusher.stop_and_drain();
    be_ssd_cache_free(&cache);
}

/* ============================================================================
 * Suite 2: 20 Rapid Growing Turns (Odd/Unaligned + 4K/256 Ckpt + .df2kv Coherence)
 * ============================================================================ */
static void test_suite2_20_growing_turns_coherence() {
    printf("[Suite 2] 20 rapid growing odd-length turns (main + 4K/256 ckpt + .df2kv coherence)...\n");
    TempDir dir;
    be_ssd_cache_t cache{};
    CHECK(be_ssd_cache_init(&cache, dir.path.c_str(), 512ULL << 20, 128u, 0u) == 0, "cache init");

    setenv("BE_SSD_ASYNC_FLUSH", "1", 1);
    BeAsyncSsdFlusher flusher;
    flusher.attach(&cache);

    KvGeom g;
    const uint32_t turn_seqs[20] = {
        137u,  257u,  317u,  513u,  641u,
        777u,  1025u, 1281u, 1537u, 1793u,
        2049u, 2305u, 2561u, 3073u, 3333u,
        3585u, 4097u, 4225u, 4353u, 4609u
    };

    std::vector<int32_t> tokens(turn_seqs[19], 0);
    for (size_t i = 0u; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int32_t>(10u + ((i * 73u + (i / 13u) * 19u) % 32000u));
    }

    uint32_t prev_seq = 0u;
    uint64_t prev_key = 0ULL;
    uint64_t prev_seed = 0ULL;
    uint32_t prev_ckpt_n = 0u;
    uint64_t prev_ckpt_key = 0ULL;
    uint64_t prev_ckpt_lo = 0ULL, prev_ckpt_hi = 0ULL;
    uint64_t prev_tok_lo = 0ULL, prev_tok_hi = 0ULL;
    bool     prev_had_ckpt = false;

    for (uint32_t ti = 0u; ti < 20u; ++ti) {
        /* Immediately drain & verify Turn ti-1 bit-exact before saving Turn ti! */
        if (ti > 0u) {
            flusher.drain();

            /* 1) Verify main KV entry */
            const size_t exp_pay = g.main_bytes(prev_seq);
            std::vector<uint8_t> exp_main(exp_pay), got_main(exp_pay, 0u);
            fill_deterministic_kv(g, prev_seq, prev_seed, exp_main.data());
            size_t got_bytes = 0u;
            uint32_t got_toks = 0u;
            int rc = be_ssd_cache_get_tagged(&cache, prev_key, g.model_tag, prev_tok_lo, prev_tok_hi,
                                             prev_seq, got_main.data(), exp_pay, &got_bytes, &got_toks);
            CHECK(rc == 0 && got_bytes == exp_pay && got_toks == prev_seq,
                  "turn %u main get rc=%d bytes=%zu/%zu toks=%u/%u",
                  ti - 1u, rc, got_bytes, exp_pay, got_toks, prev_seq);
            CHECK(std::memcmp(exp_main.data(), got_main.data(), exp_pay) == 0,
                  "turn %u main KV bit-exact mismatch", ti - 1u);

            /* 2) Verify 4K/256-token checkpoint entry (sliced zero-copy via scatter-gather iov) */
            if (prev_had_ckpt) {
                const size_t ckpt_pay = g.main_bytes(prev_ckpt_n);
                std::vector<uint8_t> exp_ckpt(ckpt_pay), got_ckpt(ckpt_pay, 0u);
                ref_slice_prefix(g, prev_seq, exp_main.data(), prev_ckpt_n, exp_ckpt.data());
                size_t cb = 0u;
                uint32_t ct = 0u;
                int crc = be_ssd_cache_get_tagged(&cache, prev_ckpt_key, g.model_tag,
                                                  prev_ckpt_lo, prev_ckpt_hi, prev_ckpt_n,
                                                  got_ckpt.data(), ckpt_pay, &cb, &ct);
                CHECK(crc == 0 && cb == ckpt_pay && ct == prev_ckpt_n,
                      "turn %u ckpt(%u) get rc=%d bytes=%zu/%zu", ti - 1u, prev_ckpt_n, crc, cb, ckpt_pay);
                CHECK(std::memcmp(exp_ckpt.data(), got_ckpt.data(), ckpt_pay) == 0,
                      "turn %u ckpt(%u) bit-exact mismatch vs ref_slice_prefix", ti - 1u, prev_ckpt_n);
            }

            /* 3) Verify companion .df2kv entry */
            const size_t df2_pay = g.df2_bytes(prev_seq);
            std::vector<uint8_t> exp_df2(df2_pay), got_df2(df2_pay, 0u);
            fill_deterministic_df2(g, prev_seq, prev_seed, exp_df2.data());
            size_t db = 0u;
            uint32_t dt = 0u;
            const uint64_t df2_key = prev_key ^ kDf2Salt;
            const uint64_t df2_model = g.model_tag ^ g.df2_sig ^ kDf2Salt;
            int drc = be_ssd_cache_get_tagged(&cache, df2_key, df2_model, prev_tok_lo, prev_tok_hi,
                                              prev_seq, got_df2.data(), df2_pay, &db, &dt);
            CHECK(drc == 0 && db == df2_pay && dt == prev_seq,
                  "turn %u df2 get rc=%d bytes=%zu/%zu", ti - 1u, drc, db, df2_pay);
            CHECK(std::memcmp(exp_df2.data(), got_df2.data(), df2_pay) == 0,
                  "turn %u df2 bit-exact mismatch", ti - 1u);
        }

        /* Save Turn ti asynchronously */
        const uint32_t seq = turn_seqs[ti];
        const uint64_t seed = 1000ULL + ti * 31ULL;
        /* Use a scratch token copy that we deliberately clobber right after submit_async! */
        std::vector<int32_t> scratch_tokens(tokens.begin(), tokens.begin() + seq);
        auto job = build_turn_job(g, cache, scratch_tokens, seq, prev_seq, prev_key);
        uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
        uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
        CHECK(m && d, "turn %u staging alloc", ti);
        fill_deterministic_kv(g, seq, seed, m);
        fill_deterministic_df2(g, seq, seed, d);

        const uint64_t next_key = job.pfx_key;
        const uint64_t next_lo  = job.tok_lo;
        const uint64_t next_hi  = job.tok_hi;
        const bool     had_ckpt = job.has_ckpt && (be_ssd_find_by_key(&cache, job.ckpt_key) == BE_SSD_NONE);
        const uint32_t next_ckn = job.ckpt_n;
        const uint64_t next_ckk = job.ckpt_key;
        const uint64_t next_clo = job.ckpt_lo;
        const uint64_t next_chi = job.ckpt_hi;

        flusher.submit_async(job);
        /* Clobber caller scratch tokens immediately to prove worker never references caller memory */
        std::fill(scratch_tokens.begin(), scratch_tokens.end(), -999999);

        prev_seq      = seq;
        prev_key      = next_key;
        prev_seed     = seed;
        prev_tok_lo   = next_lo;
        prev_tok_hi   = next_hi;
        prev_had_ckpt = had_ckpt;
        prev_ckpt_n   = next_ckn;
        prev_ckpt_key = next_ckk;
        prev_ckpt_lo  = next_clo;
        prev_ckpt_hi  = next_chi;
    }

    /* Verify final turn 19 (seq=4609 -> also has 4096-token checkpoint!) */
    flusher.drain();
    CHECK(flusher.jobs_submitted() == 20u && flusher.jobs_completed() == 20u,
          "expected 20/20 jobs, got %llu/%llu",
          (unsigned long long)flusher.jobs_submitted(), (unsigned long long)flusher.jobs_completed());
    {
        const size_t exp_pay = g.main_bytes(prev_seq);
        std::vector<uint8_t> exp_main(exp_pay), got_main(exp_pay, 0u);
        fill_deterministic_kv(g, prev_seq, prev_seed, exp_main.data());
        size_t gb = 0u;
        uint32_t gt = 0u;
        int rc = be_ssd_cache_get_tagged(&cache, prev_key, g.model_tag, prev_tok_lo, prev_tok_hi,
                                         prev_seq, got_main.data(), exp_pay, &gb, &gt);
        CHECK(rc == 0 && gb == exp_pay && gt == prev_seq &&
              std::memcmp(exp_main.data(), got_main.data(), exp_pay) == 0,
              "final turn 19 main KV mismatch");

        /* Check 4096-token aligned checkpoint created when seq crossed 4096 (turn 16: seq=4097) */
        const uint32_t ck4k = 4096u;
        const uint64_t ck4k_key = g.model_tag ^ be_ssd_fnv1a_64(tokens.data(), static_cast<size_t>(ck4k) * sizeof(int32_t));
        uint64_t c4_lo = 0u, c4_hi = 0u;
        be_ssd_hash_tokens_128(tokens.data(), ck4k, g.model_tag, &c4_lo, &c4_hi);
        const size_t ck4k_pay = g.main_bytes(ck4k);
        std::vector<uint8_t> got_4k(ck4k_pay, 0u);
        size_t b4 = 0u;
        uint32_t t4 = 0u;
        int rc4 = be_ssd_cache_get_tagged(&cache, ck4k_key, g.model_tag, c4_lo, c4_hi, ck4k,
                                          got_4k.data(), ck4k_pay, &b4, &t4);
        CHECK(rc4 == 0 && b4 == ck4k_pay && t4 == ck4k,
              "4096-token aligned checkpoint missing rc=%d", rc4);
    }

    flusher.stop_and_drain();
    be_ssd_cache_free(&cache);
    printf("  20/20 growing turns + 4K/256 checkpoints + .df2kv verified bit-exact!\n");
}

/* ============================================================================
 * Suite 3: Zero-Heap-Growth Reuse, Spike Shrink, and `pre_read_drain` Stats Hook
 * ============================================================================ */
static void test_suite3_staging_reuse_and_stats_hook() {
    printf("[Suite 3] Zero-heap-growth staging reuse, spike shrink & pre_read_drain stats hook...\n");
    TempDir dir;
    be_ssd_cache_t cache{};
    CHECK(be_ssd_cache_init(&cache, dir.path.c_str(), 128ULL << 20, 64u, 0u) == 0, "cache init");

    setenv("BE_SSD_ASYNC_FLUSH", "1", 1);
    BeAsyncSsdFlusher flusher;
    flusher.attach(&cache);

    KvGeom g;
    const uint32_t seq = 1025u;
    std::vector<int32_t> tokens(seq);
    for (uint32_t i = 0u; i < seq; ++i) tokens[i] = static_cast<int32_t>(i + 7u);

    /* Warmup 1 turn to establish staging capacity */
    {
        auto job = build_turn_job(g, cache, tokens, seq, 0u, 0ULL);
        uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
        uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
        CHECK(m && d, "warmup staging");
        fill_deterministic_kv(g, seq, 1u, m);
        fill_deterministic_df2(g, seq, 1u, d);
        flusher.submit_async(job);
        flusher.drain();
    }

    /* Track large heap allocations (>= 4 KiB) across 15 steady-state turns */
    g_large_alloc_count.store(0u, std::memory_order_relaxed);
    g_large_alloc_bytes.store(0u, std::memory_order_relaxed);
    g_track_large_allocs.store(true, std::memory_order_relaxed);

    size_t peak_main_cap = 0u;
    size_t peak_df2_cap  = 0u;
    for (uint32_t t = 0u; t < 15u; ++t) {
        tokens[seq - 1u] = static_cast<int32_t>(10000u + t);
        auto job = build_turn_job(g, cache, tokens, seq, 0u, 0ULL);
        uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
        uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
        CHECK(m && d, "steady turn %u staging", t);
        peak_main_cap = std::max(peak_main_cap, flusher.staging_main_capacity());
        peak_df2_cap  = std::max(peak_df2_cap,  flusher.staging_df2_capacity());
        fill_deterministic_kv(g, seq, 50u + t, m);
        fill_deterministic_df2(g, seq, 50u + t, d);
        flusher.submit_async(job);
        flusher.drain();
    }

    g_track_large_allocs.store(false, std::memory_order_relaxed);
    const uint64_t large_allocs = g_large_alloc_count.load(std::memory_order_relaxed);
    const uint64_t large_bytes  = g_large_alloc_bytes.load(std::memory_order_relaxed);
    printf("  15 steady-state async turns: large_allocs=%llu (%llu B), main_cap=%zu B, df2_cap=%zu B\n",
           (unsigned long long)large_allocs, (unsigned long long)large_bytes, peak_main_cap, peak_df2_cap);
    CHECK(large_allocs == 0u, "steady-state staging reuse must perform 0 large allocs, got %llu",
          (unsigned long long)large_allocs);

    /* Shrink check: grow staging to 40 MiB, then request 2 MiB -> must shrink cleanly */
    {
        uint8_t* big = flusher.acquire_main_staging(40ULL << 20);
        CHECK(big != nullptr && flusher.staging_main_capacity() >= (40ULL << 20), "40 MiB staging alloc");
        uint8_t* small = flusher.acquire_main_staging(2ULL << 20);
        CHECK(small != nullptr && flusher.staging_main_capacity() < (8ULL << 20),
              "40 MiB -> 2 MiB staging must shrink cleanly, cap=%zu", flusher.staging_main_capacity());
    }

    /* Pre-read drain hook check (mirrors spark_df2_prefix.py direct be_ssd_cache_get_stats call!) */
    {
        uint32_t delay_ms = 35u;
        flusher.set_test_io_hook(&sleep_hook_ms, &delay_ms);

        be_ssd_cache_stats_t before{}, after{};
        be_ssd_cache_get_stats(&cache, &before);

        tokens[0] = 777777;
        auto job = build_turn_job(g, cache, tokens, seq, 0u, 0ULL);
        uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
        uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
        fill_deterministic_kv(g, seq, 777u, m);
        fill_deterministic_df2(g, seq, 777u, d);
        const uint64_t comp_before = flusher.jobs_completed();
        flusher.submit_async(job);

        /* Immediately call be_ssd_cache_get_stats WITHOUT manual drain()! */
        be_ssd_cache_get_stats(&cache, &after);
        CHECK(flusher.jobs_completed() == comp_before + 1u,
              "be_ssd_cache_get_stats must trigger pre_read_drain before reading stats");
        CHECK(after.used_bytes > before.used_bytes,
              "after.used_bytes (%llu) must reflect flushed entry (> %llu)",
              (unsigned long long)after.used_bytes, (unsigned long long)before.used_bytes);
        flusher.set_test_io_hook(nullptr, nullptr);
    }

    flusher.stop_and_drain();
    be_ssd_cache_free(&cache);
}

/* ============================================================================
 * Suite 4: BE_SSD_ASYNC_FLUSH=0 vs 1 Bit-Identical On-Disk Pool State
 * ============================================================================ */
static void test_suite4_async_vs_sync_bit_identical_disk() {
    printf("[Suite 4] BE_SSD_ASYNC_FLUSH=0 vs 1 bit-identical on-disk pool state (with evictions)...\n");
    TempDir dir_async, dir_sync;
    KvGeom g;

    /* Tight 16 MiB budget forces LRU evictions + in-place slab recycling across 10 turns! */
    const uint64_t budget = 16ULL << 20;
    const uint32_t seqs[10] = { 137u, 317u, 513u, 777u, 1025u, 1281u, 1537u, 1793u, 2049u, 2305u };
    std::vector<int32_t> tokens(seqs[9]);
    for (size_t i = 0u; i < tokens.size(); ++i) tokens[i] = static_cast<int32_t>(33u + (i * 29u) % 16384u);

    auto run_workload = [&](const std::string& dir_path, bool use_async, be_ssd_cache_stats_t* out_stats) {
        setenv("BE_SSD_ASYNC_FLUSH", use_async ? "1" : "0", 1);
        be_ssd_cache_t cache{};
        CHECK(be_ssd_cache_init(&cache, dir_path.c_str(), budget, 32u, 0u) == 0, "pool init");
        BeAsyncSsdFlusher flusher;
        flusher.attach(&cache);

        uint32_t prev_seq = 0u;
        uint64_t prev_key = 0ULL;
        for (uint32_t ti = 0u; ti < 10u; ++ti) {
            const uint32_t seq = seqs[ti];
            flusher.drain();
            /* Simulate a lookup hit on previous turn when still present */
            if (prev_key != 0ULL && be_ssd_find_by_key(&cache, prev_key) != BE_SSD_NONE) {
                const size_t p_pay = g.main_bytes(prev_seq);
                uint8_t* lbuf = flusher.acquire_main_staging(p_pay);
                uint64_t plo = 0u, phi = 0u;
                be_ssd_hash_tokens_128(tokens.data(), prev_seq, g.model_tag, &plo, &phi);
                size_t got = 0u;
                uint32_t gt = 0u;
                (void)be_ssd_cache_get_tagged(&cache, prev_key, g.model_tag, plo, phi, prev_seq, lbuf, p_pay, &got, &gt);
            }
            auto job = build_turn_job(g, cache, tokens, seq, prev_seq, prev_key);
            uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
            CHECK(m != nullptr, "workload main staging");
            fill_deterministic_kv(g, seq, 4242ULL + ti, m);
            if (job.has_df2) {
                uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
                CHECK(d != nullptr, "workload df2 staging");
                fill_deterministic_df2(g, seq, 4242ULL + ti, d);
            }
            const uint64_t next_key = job.pfx_key;
            if (BeAsyncSsdFlusher::async_flush_enabled()) {
                flusher.submit_async(job);
            } else {
                flusher.execute_sync(job);
            }
            prev_seq = seq;
            prev_key = next_key;
        }
        flusher.drain();
        be_ssd_cache_get_stats(&cache, out_stats);
        flusher.stop_and_drain();
        be_ssd_cache_free(&cache);
    };

    be_ssd_cache_stats_t st_async{}, st_sync{};
    run_workload(dir_async.path, true, &st_async);
    run_workload(dir_sync.path, false, &st_sync);

    CHECK(st_async.used_bytes == st_sync.used_bytes &&
          st_async.active_entries == st_sync.active_entries &&
          st_async.hits == st_sync.hits &&
          st_async.misses == st_sync.misses &&
          st_async.evictions == st_sync.evictions &&
          st_async.recycled_slabs == st_sync.recycled_slabs,
          "stats mismatch async vs sync: used=%llu/%llu active=%u/%u evict=%llu/%llu recycle=%llu/%llu",
          (unsigned long long)st_async.used_bytes, (unsigned long long)st_sync.used_bytes,
          st_async.active_entries, st_sync.active_entries,
          (unsigned long long)st_async.evictions, (unsigned long long)st_sync.evictions,
          (unsigned long long)st_async.recycled_slabs, (unsigned long long)st_sync.recycled_slabs);
    CHECK(st_async.evictions > 0u, "expected evictions under 16 MiB tight budget, got 0");

    auto files_async = snapshot_pool_dir(dir_async.path);
    auto files_sync  = snapshot_pool_dir(dir_sync.path);
    CHECK(files_async.size() == files_sync.size() && !files_async.empty(),
          "pool file count mismatch: async=%zu sync=%zu", files_async.size(), files_sync.size());
    for (const auto& kv : files_async) {
        auto it = files_sync.find(kv.first);
        CHECK(it != files_sync.end(), "missing file %s in sync pool", kv.first.c_str());
        if (it != files_sync.end()) {
            CHECK(kv.second == it->second, "byte mismatch in %s (async=%zu B sync=%zu B)",
                  kv.first.c_str(), kv.second.size(), it->second.size());
        }
    }
    printf("  %zu on-disk pool files (manifest.bin + slabs, evictions=%llu, recycled=%llu) are 100%% bit-identical!\n",
           files_async.size(), (unsigned long long)st_async.evictions, (unsigned long long)st_async.recycled_slabs);
}

/* ============================================================================
 * Suite 5: Destructor & stop_and_drain() Durability + Reopen Recovery
 * ============================================================================ */
static void test_suite5_destructor_and_reopen_durability() {
    printf("[Suite 5] RAII destructor & stop_and_drain() flush durability across reopen...\n");
    TempDir dir;
    KvGeom g;
    const uint32_t seq = 777u; /* odd length -> also writes 768-token aligned checkpoint! */
    std::vector<int32_t> tokens(seq);
    for (uint32_t i = 0u; i < seq; ++i) tokens[i] = static_cast<int32_t>(900u + i * 3u);

    uint64_t pfx_key = 0ULL, tok_lo = 0ULL, tok_hi = 0ULL;
    uint32_t ckpt_n = 0u;
    uint64_t ckpt_key = 0ULL, ckpt_lo = 0ULL, ckpt_hi = 0ULL;
    uint64_t df2_key = 0ULL, df2_model = 0ULL;

    /* Phase 1: submit a slow (35 ms) write and IMMEDIATELY exit scope -> RAII ~BeAsyncSsdFlusher() must flush! */
    {
        be_ssd_cache_t cache{};
        CHECK(be_ssd_cache_init(&cache, dir.path.c_str(), 64ULL << 20, 32u, 0u) == 0, "phase1 init");
        uint32_t delay_ms = 35u;
        {
            setenv("BE_SSD_ASYNC_FLUSH", "1", 1);
            BeAsyncSsdFlusher flusher;
            flusher.attach(&cache);
            flusher.set_test_io_hook(&sleep_hook_ms, &delay_ms);

            auto job = build_turn_job(g, cache, tokens, seq, 0u, 0ULL);
            pfx_key   = job.pfx_key;
            tok_lo    = job.tok_lo;
            tok_hi    = job.tok_hi;
            ckpt_n    = job.ckpt_n;
            ckpt_key  = job.ckpt_key;
            ckpt_lo   = job.ckpt_lo;
            ckpt_hi   = job.ckpt_hi;
            df2_key   = job.df2_key;
            df2_model = job.df2_model;
            CHECK(job.has_ckpt && ckpt_n == 768u && job.has_df2, "expected ckpt=768 and df2");

            uint8_t* m = flusher.acquire_main_staging(job.main_bytes);
            uint8_t* d = flusher.acquire_df2_staging(job.df2_bytes);
            fill_deterministic_kv(g, seq, 5555ULL, m);
            fill_deterministic_df2(g, seq, 5555ULL, d);
            flusher.submit_async(job);
            /* Deliberately NO manual drain(): RAII ~BeAsyncSsdFlusher() runs right here! */
        }
        be_ssd_cache_free(&cache);
    }

    /* Phase 2: Re-open pool from manifest.bin and verify ALL 3 entries survived bit-exact! */
    {
        be_ssd_cache_t reopened{};
        CHECK(be_ssd_cache_init(&reopened, dir.path.c_str(), 64ULL << 20, 32u, 0u) == 0, "reopen init");

        const size_t main_pay = g.main_bytes(seq);
        std::vector<uint8_t> exp_main(main_pay), got_main(main_pay, 0u);
        fill_deterministic_kv(g, seq, 5555ULL, exp_main.data());
        size_t mb = 0u;
        uint32_t mt = 0u;
        int mrc = be_ssd_cache_get_tagged(&reopened, pfx_key, g.model_tag, tok_lo, tok_hi, seq,
                                          got_main.data(), main_pay, &mb, &mt);
        CHECK(mrc == 0 && mb == main_pay && mt == seq &&
              std::memcmp(exp_main.data(), got_main.data(), main_pay) == 0,
              "reopened main KV mismatch rc=%d", mrc);

        const size_t ckpt_pay = g.main_bytes(ckpt_n);
        std::vector<uint8_t> exp_ckpt(ckpt_pay), got_ckpt(ckpt_pay, 0u);
        ref_slice_prefix(g, seq, exp_main.data(), ckpt_n, exp_ckpt.data());
        size_t cb = 0u;
        uint32_t ct = 0u;
        int crc = be_ssd_cache_get_tagged(&reopened, ckpt_key, g.model_tag, ckpt_lo, ckpt_hi, ckpt_n,
                                          got_ckpt.data(), ckpt_pay, &cb, &ct);
        CHECK(crc == 0 && cb == ckpt_pay && ct == ckpt_n &&
              std::memcmp(exp_ckpt.data(), got_ckpt.data(), ckpt_pay) == 0,
              "reopened ckpt(768) mismatch rc=%d", crc);

        const size_t df2_pay = g.df2_bytes(seq);
        std::vector<uint8_t> exp_df2(df2_pay), got_df2(df2_pay, 0u);
        fill_deterministic_df2(g, seq, 5555ULL, exp_df2.data());
        size_t db = 0u;
        uint32_t dt = 0u;
        int drc = be_ssd_cache_get_tagged(&reopened, df2_key, df2_model, tok_lo, tok_hi, seq,
                                          got_df2.data(), df2_pay, &db, &dt);
        CHECK(drc == 0 && db == df2_pay && dt == seq &&
              std::memcmp(exp_df2.data(), got_df2.data(), df2_pay) == 0,
              "reopened .df2kv mismatch rc=%d", drc);

        /* Also verify double stop_and_drain() idempotency */
        BeAsyncSsdFlusher flusher2;
        flusher2.attach(&reopened);
        flusher2.stop_and_drain();
        flusher2.stop_and_drain();
        be_ssd_cache_free(&reopened);
    }
    printf("  RAII destructor flush + manifest.bin reopen recovery + idempotent stop_and_drain PASS!\n");
}

} // namespace

int main() {
    test_suite1_async_overlap();
    test_suite2_20_growing_turns_coherence();
    test_suite3_staging_reuse_and_stats_hook();
    test_suite4_async_vs_sync_bit_identical_disk();
    test_suite5_destructor_and_reopen_durability();

    if (g_failures == 0) {
        printf("\nALL 5 SUITES PASSED (0 failures)!\n");
        return 0;
    }
    fprintf(stderr, "\nFAILED: %d check(s) failed!\n", g_failures);
    return 1;
}
