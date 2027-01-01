/*
 * spark_weight_pool.cuh — RAII Single-Kind GPU Weight Pool with Seamless Fallback,
 *                         16-Thread Parallel Host Weight Pre-Touch, & Telemetry Summary.
 *
 * Wraps `BePageKindArena` when `BE_PAGE_KINDS=1` or `--fast-pages page-kinds` is active.
 * Memory sizing and page-kind probing are strictly advisory: if the probe stops early,
 * detects uniform channels, or an allocation exceeds remaining single-kind arena capacity,
 * `BeWeightPool::alloc_aligned` transparently falls back to `cudaMalloc` (or aligned host
 * allocation in host-only builds) and never refuses a model load.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_page_kinds.cuh"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace bloodengine::spark::page_kinds {

struct BeWeightPoolConfig {
    bool             use_page_kinds        = false;
    BePageKindConfig page_kinds_cfg{};
    uint32_t         pretouch_threads      = kDefaultMaxPretouchThreads;
    size_t           pretouch_stride_bytes = 4096u;

    static bool is_page_kinds_flag(const char* mode) {
        if (!mode || mode[0] == '\0') return false;
        std::string norm;
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(mode); *p != '\0'; ++p) {
            norm.push_back(static_cast<char>(std::tolower(*p)));
        }
        return (norm == "page-kinds" || norm == "page_kinds" || norm == "pagekinds");
    }

    static bool is_explicit_disable_flag(const char* mode) {
        if (!mode || mode[0] == '\0') return false;
        std::string norm;
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(mode); *p != '\0'; ++p) {
            norm.push_back(static_cast<char>(std::tolower(*p)));
        }
        return (norm == "off" || norm == "0" || norm == "false" || norm == "none");
    }

    /*
     * Build pool configuration from environment (`BE_PAGE_KINDS`, `BE_FAST_PAGES`) and
     * optional CLI `--fast-pages <mode>` flag. An explicit `--fast-pages page-kinds`
     * enables the arena; an explicit `--fast-pages off` disables it.
     */
    static BeWeightPoolConfig from_env_and_flag(const char* fast_pages_flag = nullptr) {
        BeWeightPoolConfig cfg{};
        cfg.page_kinds_cfg = BePageKindConfig::from_env();
        cfg.pretouch_threads = cfg.page_kinds_cfg.pretouch_threads;
        cfg.pretouch_stride_bytes = cfg.page_kinds_cfg.pretouch_stride_bytes;

        const char* env_fast_pages = std::getenv("BE_FAST_PAGES");
        bool enabled = cfg.page_kinds_cfg.enabled || is_page_kinds_flag(env_fast_pages);
        if (fast_pages_flag && fast_pages_flag[0] != '\0') {
            if (is_page_kinds_flag(fast_pages_flag)) {
                enabled = true;
            } else if (is_explicit_disable_flag(fast_pages_flag)) {
                enabled = false;
            }
        }
        cfg.use_page_kinds = enabled;
        cfg.page_kinds_cfg.enabled = enabled;
        return cfg;
    }
};

struct BeWeightPoolTelemetry {
    size_t          arena_capacity_bytes  = 0;
    size_t          arena_bytes           = 0;
    size_t          arena_used_bytes      = 0;
    size_t          fallback_bytes        = 0;
    size_t          total_allocated_bytes = 0;
    size_t          arena_alloc_count     = 0;
    size_t          fallback_alloc_count  = 0;
    double          same_kind_gbps        = 0.0;
    double          mixed_kind_gbps       = 0.0;
    double          probe_ms              = 0.0;
    bool            page_kinds_active     = false;
    bool            dual_rank_detected    = false;
    bool            cliff_stopped         = false;
    BePageKindStats page_kind_stats{};

    void format_summary(char* buf, size_t buf_len) const {
        if (!buf || buf_len == 0u) return;
        const double arena_mib    = static_cast<double>(arena_bytes) / (1024.0 * 1024.0);
        const double fallback_mib = static_cast<double>(fallback_bytes) / (1024.0 * 1024.0);
        std::snprintf(
            buf,
            buf_len,
            "weight_pool: page_kinds=%d dual_rank=%d arena=%.2f MiB (%zu allocs) "
            "fallback=%.2f MiB (%zu allocs) same_kind=%.2f GB/s mixed_kind=%.2f GB/s probe=%.2f ms",
            page_kinds_active ? 1 : 0,
            dual_rank_detected ? 1 : 0,
            arena_mib,
            arena_alloc_count,
            fallback_mib,
            fallback_alloc_count,
            same_kind_gbps,
            mixed_kind_gbps,
            probe_ms);
    }
};

/* Convenience 16-thread parallel host weight pre-touch helper. */
inline BePretouchResult be_weight_pool_pretouch(
    const void* base,
    size_t      bytes,
    size_t      stride_bytes = 4096u,
    uint32_t    max_threads  = kDefaultMaxPretouchThreads)
{
    return be_parallel_pretouch_pages(base, bytes, stride_bytes, max_threads);
}

class BeWeightPool {
public:
    BeWeightPool() = default;
    ~BeWeightPool() { free_all(); }

    BeWeightPool(const BeWeightPool&) = delete;
    BeWeightPool& operator=(const BeWeightPool&) = delete;

    BeWeightPool(BeWeightPool&& other) noexcept
        : cfg_(other.cfg_),
          arena_(std::move(other.arena_)),
          fallback_allocs_(std::move(other.fallback_allocs_)),
          pk_stats_(other.pk_stats_),
          arena_bytes_(other.arena_bytes_),
          fallback_bytes_(other.fallback_bytes_),
          arena_alloc_count_(other.arena_alloc_count_),
          fallback_alloc_count_(other.fallback_alloc_count_),
          page_kinds_active_(other.page_kinds_active_)
    {
        other.fallback_allocs_.clear();
        other.pk_stats_             = BePageKindStats{};
        other.arena_bytes_          = 0u;
        other.fallback_bytes_       = 0u;
        other.arena_alloc_count_    = 0u;
        other.fallback_alloc_count_ = 0u;
        other.page_kinds_active_    = false;
    }

    BeWeightPool& operator=(BeWeightPool&& other) noexcept {
        if (this != &other) {
            free_all();
            cfg_                  = other.cfg_;
            arena_                = std::move(other.arena_);
            fallback_allocs_      = std::move(other.fallback_allocs_);
            pk_stats_             = other.pk_stats_;
            arena_bytes_          = other.arena_bytes_;
            fallback_bytes_       = other.fallback_bytes_;
            arena_alloc_count_    = other.arena_alloc_count_;
            fallback_alloc_count_ = other.fallback_alloc_count_;
            page_kinds_active_    = other.page_kinds_active_;
            other.fallback_allocs_.clear();
            other.pk_stats_             = BePageKindStats{};
            other.arena_bytes_          = 0u;
            other.fallback_bytes_       = 0u;
            other.arena_alloc_count_    = 0u;
            other.fallback_alloc_count_ = 0u;
            other.page_kinds_active_    = false;
        }
        return *this;
    }

#if BE_PK_HAS_CUDA
    /*
     * Advisory initialization: probes and retains single-kind 2 MiB slabs when enabled.
     * Never refuses a model load; if probing is disabled or yields fewer slabs than needed,
     * `alloc_aligned` seamlessly falls back to `cudaMalloc`.
     */
    void init(
        size_t                    estimated_weight_bytes,
        const BeWeightPoolConfig& cfg    = BeWeightPoolConfig::from_env_and_flag(),
        cudaStream_t              stream = nullptr)
    {
        free_all();
        cfg_ = cfg;
        pk_stats_ = BePageKindStats{};
        page_kinds_active_ = false;

        if (!cfg_.use_page_kinds || estimated_weight_bytes == 0u) {
            return;
        }

        BePageKindConfig pk_cfg = cfg_.page_kinds_cfg;
        pk_cfg.enabled = true;
        const cudaError_t err = arena_.init_for_weight_bytes(
            estimated_weight_bytes, pk_cfg, &pk_stats_, stream);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            arena_.release();
            pk_stats_ = BePageKindStats{};
            page_kinds_active_ = false;
            return;
        }
        page_kinds_active_ = (arena_.slab_count() > 0u);
    }
#else
    /* Host-only advisory initialization (uses aligned host fallback automatically). */
    void init(
        size_t                    estimated_weight_bytes,
        const BeWeightPoolConfig& cfg = BeWeightPoolConfig::from_env_and_flag())
    {
        (void)estimated_weight_bytes;
        free_all();
        cfg_ = cfg;
        pk_stats_ = BePageKindStats{};
        page_kinds_active_ = false;
    }
#endif

    /*
     * Initialize with caller-supplied slabs (non-owning) for deterministic host testing or
     * external slab injection. Automatically falls back when slabs fill or an allocation
     * exceeds the largest contiguous extent.
     */
    void init_with_external_slabs(
        const std::vector<void*>& slabs,
        size_t                    slab_bytes      = kSlabBytes,
        BePageKind                kind            = BePageKind::KIND_A,
        double                    same_kind_gbps  = 0.0,
        double                    mixed_kind_gbps = 0.0)
    {
        free_all();
        cfg_.use_page_kinds = !slabs.empty();
        arena_.init_from_external_slabs(slabs, slab_bytes, kind);
        pk_stats_                    = arena_.stats();
        pk_stats_.same_kind_gbps     = same_kind_gbps;
        pk_stats_.mixed_kind_gbps    = mixed_kind_gbps;
        pk_stats_.dual_rank_detected = !slabs.empty() && (kind != BePageKind::AMBIGUOUS);
        page_kinds_active_           = (arena_.slab_count() > 0u);
    }

    /*
     * Allocate `bytes` aligned to `align` (default 256 B).
     * Serves from single-kind `BePageKindArena` first; transparently falls back to
     * `cudaMalloc` (or aligned `std::malloc` in host-only builds) whenever the arena is
     * inactive, exhausted, or lacks a large enough contiguous extent.
     */
    void* alloc_aligned(size_t bytes, size_t align = 256u) {
        if (bytes == 0u) return nullptr;
        if (align == 0u) align = 1u;

        if (page_kinds_active_) {
            if (void* p = arena_.alloc_aligned(bytes, align)) {
                arena_bytes_ += bytes;
                ++arena_alloc_count_;
                return p;
            }
        }

        return alloc_fallback_aligned(bytes, align);
    }

    /* Release all retained single-kind slabs and all fallback allocations cleanly. */
    void free_all() {
        arena_.release();
        for (void* raw : fallback_allocs_) {
            if (!raw) continue;
#if BE_PK_HAS_CUDA
            (void)cudaFree(raw);
#else
            std::free(raw);
#endif
        }
        fallback_allocs_.clear();
        pk_stats_             = BePageKindStats{};
        arena_bytes_          = 0u;
        fallback_bytes_       = 0u;
        arena_alloc_count_    = 0u;
        fallback_alloc_count_ = 0u;
        page_kinds_active_    = false;
    }

    /* 16-thread parallel host weight pre-touch helper for mmap'd weight regions. */
    BePretouchResult pretouch_host_weights(
        const void* base,
        size_t      bytes,
        size_t      stride_bytes = 0u,
        uint32_t    max_threads  = 0u) const
    {
        const size_t eff_stride = (stride_bytes > 0u)
            ? stride_bytes
            : ((cfg_.pretouch_stride_bytes > 0u) ? cfg_.pretouch_stride_bytes : 4096u);
        const uint32_t eff_threads = (max_threads > 0u)
            ? max_threads
            : ((cfg_.pretouch_threads > 0u) ? cfg_.pretouch_threads : kDefaultMaxPretouchThreads);
        return be_parallel_pretouch_pages(base, bytes, eff_stride, eff_threads);
    }

    bool page_kinds_active() const { return page_kinds_active_; }
    const BePageKindArena& arena() const { return arena_; }

    BeWeightPoolTelemetry telemetry() const {
        BeWeightPoolTelemetry t{};
        t.arena_capacity_bytes  = arena_.total_capacity_bytes();
        t.arena_bytes           = arena_bytes_;
        t.arena_used_bytes      = arena_.total_used_bytes();
        t.fallback_bytes        = fallback_bytes_;
        t.total_allocated_bytes = arena_bytes_ + fallback_bytes_;
        t.arena_alloc_count     = arena_alloc_count_;
        t.fallback_alloc_count  = fallback_alloc_count_;
        t.same_kind_gbps        = pk_stats_.same_kind_gbps;
        t.mixed_kind_gbps       = pk_stats_.mixed_kind_gbps;
        t.probe_ms              = pk_stats_.probe_ms;
        t.page_kinds_active     = page_kinds_active_;
        t.dual_rank_detected    = pk_stats_.dual_rank_detected;
        t.cliff_stopped         = pk_stats_.cliff_stopped;
        t.page_kind_stats       = pk_stats_;
        return t;
    }

private:
    void* alloc_fallback_aligned(size_t bytes, size_t align) {
        if (align == 0u) align = 1u;
        const size_t pad = (align > 1u) ? (align - 1u) : 0u;
        if (bytes > std::numeric_limits<size_t>::max() - pad) {
            return nullptr;
        }

        void* raw = nullptr;
        uintptr_t out_addr = 0u;

#if BE_PK_HAS_CUDA
        /* cudaMalloc guarantees >= 256 B alignment; only pad when align > 256 B */
        const size_t alloc_size = (align <= 256u) ? bytes : (bytes + pad);
        if (cudaMalloc(&raw, alloc_size) != cudaSuccess || !raw) {
            (void)cudaGetLastError();
            return nullptr;
        }
        out_addr = (align <= 256u)
            ? reinterpret_cast<uintptr_t>(raw)
            : detail::align_up_addr(reinterpret_cast<uintptr_t>(raw), align);
#else
        const size_t alloc_size = bytes + pad;
        raw = std::malloc(alloc_size);
        if (!raw) return nullptr;
        out_addr = detail::align_up_addr(reinterpret_cast<uintptr_t>(raw), align);
#endif

        fallback_allocs_.push_back(raw);
        fallback_bytes_ += bytes;
        ++fallback_alloc_count_;
        return reinterpret_cast<void*>(out_addr);
    }

    BeWeightPoolConfig cfg_{};
    BePageKindArena    arena_{};
    std::vector<void*> fallback_allocs_;
    BePageKindStats    pk_stats_{};
    size_t             arena_bytes_          = 0u;
    size_t             fallback_bytes_       = 0u;
    size_t             arena_alloc_count_    = 0u;
    size_t             fallback_alloc_count_ = 0u;
    bool               page_kinds_active_    = false;
};

} // namespace bloodengine::spark::page_kinds

namespace bloodengine::spark {
using page_kinds::BeWeightPool;
using page_kinds::BeWeightPoolConfig;
using page_kinds::BeWeightPoolTelemetry;
using page_kinds::be_weight_pool_pretouch;
} // namespace bloodengine::spark
