/*
 * spark_page_kinds.cuh — GB10 (sm_121a) Dual-Rank LPDDR5X Physical Page Sorting,
 *                        Compaction-Cliff Watchdog, Parallel Host Weight Pre-Touch,
 *                        & Advisory Display Carveout Helper for BloodEngine.
 *
 * Physical motivation:
 *   On NVIDIA Blackwell GB10 (DGX Spark LPDDR5X UMA), 2 MiB physical pages split
 *   approximately 50/50 across two distinct DRAM hardware ranks ("Kind A" vs "Kind B").
 *   Streaming decode weights exclusively from single-kind 2 MiB slabs avoids cross-rank
 *   channel contention and improves sustained decode bandwidth (~254-259 GB/s single-kind
 *   vs ~234 GB/s mixed-kind) across all models and quantization codecs without root access.
 *
 * Components:
 *   A. Cold Pairwise Interaction Probe (`k_pk_pair_probe_2m`, `k_pk_flush_l2`,
 *      `k_pk_touch_slabs`, `k_pk_stream_bw_2m`):
 *      - Allocates candidate 2 MiB slabs via `cudaMalloc` only (never host-registered memory).
 *      - Materializes physical pages and flushes L2 (64 MiB read buffer) before timing.
 *      - Measures warp-averaged `clock64()` latency while reading two 2 MiB slabs
 *        `(p_i, p_j)` concurrently using stride `511` 16-byte vectors (defeats HW
 *        stride prefetchers and avoids L2 set aliasing) across disjoint 1 MiB halves.
 *      - Streaming bandwidth benchmark kernel uses non-volatile
 *        `ld.global.nc.L1::no_allocate.v4.u32` (0 spills, 0 stack frame).
 *   B. Rank-1 SVD + Marchenko-Pastur Noise Gate + 2-Component EM (`BePageKindClassifier`):
 *      - Double-centers the M x N latency matrix and extracts leading singular triplet
 *        `(u, sigma_1, v)` via deterministic FP64 power iteration.
 *      - Applies the Marchenko-Pastur upper-edge random-matrix test: falls back cleanly
 *        as uniform-channel on non-dual-rank hardware (HBM3e, GDDR7, single-rank).
 *      - Runs deterministic homoscedastic 2-component 1D Gaussian EM with TwoHumps
 *        separation and valley exclusion (`KIND_A`, `KIND_B`, `AMBIGUOUS`).
 *      - Linux Kernel 7.0 / Driver 580 robustness rule: accepts classification whenever
 *        `max(count(KIND_A), count(KIND_B)) >= required_weight_slabs` regardless of
 *        elevated ambiguous slab ratios (> 2%).
 *      - `BePageKindArena` retains only required single-kind slabs, immediately releases
 *        unused probe slabs, coalesces virtually adjacent slabs, and serves `alloc_aligned`.
 *   C. Compaction-Cliff Watchdog (`TakeCliffWatch`):
 *      - Tracks per-slab allocation latency and total probe wall time; halts pool growth
 *        cleanly on single-slab spikes (> 250 ms) or budget overrun (> 12000 ms).
 *   D. Parallel Host Weight Pre-Touch (`be_parallel_pretouch_pages`):
 *      - Up to 16 threads faulting mmap'd host weight regions at 4 KiB / 2 MiB stride.
 *   E. Advisory Display Carveout Helper (`be_gb10_probe_mem_headroom`):
 *      - Queries `/proc/meminfo` (`MemAvailable`) and `cudaMemGetInfo` (advisory only;
 *        never refuses to load a model), with opt-in `BE_PAGE_KINDS=0/1` config & stats.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(BE_PAGE_KINDS_ENABLE_CUDA)
#include <cuda_runtime.h>
#define BE_PK_HAS_CUDA 1
#else
#define BE_PK_HAS_CUDA 0
#endif

namespace bloodengine::spark::page_kinds {

/* ============================================================================
 * Constants, Enums, Configuration & Telemetry Structs
 * ============================================================================ */

static constexpr size_t   kSlabBytes                = 2u * 1024u * 1024u;        /* 2 MiB physical slab */
static constexpr uint32_t kVecsPerSlab              = 131072u;                   /* 2 MiB / 16 B */
static constexpr uint32_t kVecsPerHalfSlab          = 65536u;                    /* 1 MiB / 16 B */
static constexpr uint32_t kHalfSlabMask             = 65535u;
static constexpr uint32_t kProbeStrideVecs          = 511u;                      /* 511 * 16 B = 8176 B */
static constexpr uint32_t kProbeSlotStrideVecs      = 8u;                        /* 1 cache line per slot */
static constexpr size_t   kL2FlushBytes             = 64u * 1024u * 1024u;       /* 64 MiB > GB10 24 MiB L2 */
static constexpr size_t   kDefaultDisplayCarveout   = 4ull * 1024ull * 1024ull * 1024ull; /* 4 GiB advisory */
static constexpr double   kDefaultMaxProbeMs        = 12000.0;
static constexpr double   kDefaultSingleSlabCliffMs = 250.0;
static constexpr uint32_t kDefaultMaxPretouchThreads = 16u;

enum class BePageKind : uint8_t {
    KIND_A    = 0,
    KIND_B    = 1,
    AMBIGUOUS = 2
};

struct BePageKindConfig {
    bool     enabled                 = false;   /* Opt-in via BE_PAGE_KINDS=1 */
    uint32_t num_anchors             = 32u;     /* Anchor slabs M for pairwise matrix */
    uint32_t probe_batch_targets     = 64u;     /* Nominal target window (sub-batched <= 32 for 0 CL collisions) */
    uint32_t probe_passes            = 2u;      /* Independent L2-cold passes averaged per pair */
    double   mp_safety               = 1.25;    /* Marchenko-Pastur upper-edge safety factor */
    double   posterior_threshold     = 0.90;    /* Min EM posterior to assign KIND_A / KIND_B */
    double   valley_margin           = 0.20;    /* Midpoint exclusion band fraction of (mu1 - mu0) */
    double   two_humps_min_sep       = 2.0;     /* Minimum Ashman's D / TwoHumps separation */
    uint32_t svd_max_iters           = 200u;    /* Power-iteration cap */
    uint32_t em_max_iters            = 100u;    /* 1D Gaussian EM iteration cap */
    double   max_probe_ms            = kDefaultMaxProbeMs;
    double   single_slab_cliff_ms    = kDefaultSingleSlabCliffMs;
    size_t   display_carveout_bytes  = kDefaultDisplayCarveout;
    uint32_t pretouch_threads        = kDefaultMaxPretouchThreads;
    size_t   pretouch_stride_bytes   = 4096u;
    bool     run_bw_check            = true;    /* Measure same-kind vs mixed-kind GB/s */
    uint32_t bw_bench_warmup         = 2u;      /* Discarded warmup launches before timing */
    uint32_t bw_bench_probes         = 5u;      /* Timed probes (>= 3); median reported */

    static bool parse_bool_env(const char* val, bool fallback) {
        if (!val || val[0] == '\0') return fallback;
        if (std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0 ||
            std::strcmp(val, "TRUE") == 0 || std::strcmp(val, "on") == 0 ||
            std::strcmp(val, "yes") == 0) {
            return true;
        }
        if (std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 ||
            std::strcmp(val, "FALSE") == 0 || std::strcmp(val, "off") == 0 ||
            std::strcmp(val, "no") == 0) {
            return false;
        }
        return fallback;
    }

    static double parse_double_env(const char* name, double fallback, double lo, double hi) {
        const char* val = std::getenv(name);
        if (!val || val[0] == '\0') return fallback;
        char* end = nullptr;
        const double parsed = std::strtod(val, &end);
        if (end == val || !std::isfinite(parsed)) return fallback;
        return std::min(hi, std::max(lo, parsed));
    }

    static BePageKindConfig from_env() {
        BePageKindConfig cfg{};
        cfg.enabled = parse_bool_env(std::getenv("BE_PAGE_KINDS"), false);
        cfg.max_probe_ms = parse_double_env("BE_PAGE_KINDS_MAX_MS", cfg.max_probe_ms, 500.0, 120000.0);
        cfg.single_slab_cliff_ms = parse_double_env(
            "BE_PAGE_KINDS_CLIFF_MS", cfg.single_slab_cliff_ms, 10.0, 10000.0);
        cfg.mp_safety = parse_double_env("BE_PAGE_KINDS_MP_SAFETY", cfg.mp_safety, 1.0, 5.0);
        const double carveout_mib = parse_double_env(
            "BE_PAGE_KINDS_CARVEOUT_MIB",
            static_cast<double>(cfg.display_carveout_bytes) / (1024.0 * 1024.0),
            0.0,
            65536.0);
        cfg.display_carveout_bytes = static_cast<size_t>(carveout_mib * 1024.0 * 1024.0);
        return cfg;
    }
};

struct BePageKindStats {
    size_t     kind_a_slabs       = 0;
    size_t     kind_b_slabs       = 0;
    size_t     ambig_slabs        = 0;
    double     mp_ratio           = 0.0;
    double     probe_ms           = 0.0;
    double     same_kind_gbps     = 0.0;
    double     mixed_kind_gbps    = 0.0;

    /* Extended diagnostics */
    size_t     total_probed_slabs = 0;
    size_t     retained_slabs     = 0;
    double     sigma_1            = 0.0;
    double     sigma_noise        = 0.0;
    double     two_humps_sep      = 0.0;
    double     kind_a_gbps        = 0.0;
    double     kind_b_gbps        = 0.0;
    BePageKind chosen_kind        = BePageKind::AMBIGUOUS;
    bool       dual_rank_detected = false;
    bool       cliff_stopped      = false;
};

/* ============================================================================
 * Component C: Compaction-Cliff Watchdog (`TakeCliffWatch`)
 * ============================================================================ */

class TakeCliffWatch {
public:
    static constexpr size_t kWindowSize = 16u;

    explicit TakeCliffWatch(
        double max_probe_ms         = kDefaultMaxProbeMs,
        double single_slab_cliff_ms = kDefaultSingleSlabCliffMs)
    {
        reset(max_probe_ms, single_slab_cliff_ms);
    }

    void reset(
        double max_probe_ms         = kDefaultMaxProbeMs,
        double single_slab_cliff_ms = kDefaultSingleSlabCliffMs)
    {
        max_probe_ms_         = (max_probe_ms > 0.0) ? max_probe_ms : kDefaultMaxProbeMs;
        single_slab_cliff_ms_ = (single_slab_cliff_ms > 0.0) ? single_slab_cliff_ms : kDefaultSingleSlabCliffMs;
        start_time_           = std::chrono::steady_clock::now();
        slab_start_           = start_time_;
        for (size_t i = 0; i < kWindowSize; ++i) ring_[i] = 0.0;
        ring_pos_             = 0;
        ring_count_           = 0;
        slabs_recorded_       = 0;
        cumulative_slab_ms_   = 0.0;
        max_slab_ms_          = 0.0;
        consecutive_slow_     = 0;
        cliff_triggered_      = false;
        budget_exceeded_      = false;
    }

    void begin_slab() {
        slab_start_ = std::chrono::steady_clock::now();
    }

    /* Record wall-clock duration since begin_slab() and return false if allocation should stop. */
    bool end_slab() {
        const auto now = std::chrono::steady_clock::now();
        const double slab_ms =
            std::chrono::duration<double, std::milli>(now - slab_start_).count();
        const double total_ms =
            std::chrono::duration<double, std::milli>(now - start_time_).count();
        return record_slab_ms(slab_ms, total_ms);
    }

    /* Deterministic overload for testing and custom timers. Returns true if safe to continue. */
    bool record_slab_ms(double slab_ms, double explicit_elapsed_ms = -1.0) {
        if (slab_ms < 0.0) slab_ms = 0.0;
        cumulative_slab_ms_ += slab_ms;
        if (slab_ms > max_slab_ms_) max_slab_ms_ = slab_ms;

        ring_[ring_pos_] = slab_ms;
        ring_pos_ = (ring_pos_ + 1u) % kWindowSize;
        if (ring_count_ < kWindowSize) ++ring_count_;
        ++slabs_recorded_;

        if (slab_ms > single_slab_cliff_ms_) {
            cliff_triggered_ = true;
        }

        /* Sustained moderate compaction stall guard: 4 consecutive slabs > 25% of hard cliff. */
        const double sustained_thresh = 0.25 * single_slab_cliff_ms_;
        if (slabs_recorded_ > 1u && slab_ms > sustained_thresh) {
            ++consecutive_slow_;
            if (consecutive_slow_ >= 4u) {
                cliff_triggered_ = true;
            }
        } else {
            consecutive_slow_ = 0u;
        }

        const double total_ms = (explicit_elapsed_ms >= 0.0)
            ? explicit_elapsed_ms
            : std::max(cumulative_slab_ms_, wall_elapsed_ms());
        if (total_ms > max_probe_ms_) {
            budget_exceeded_ = true;
        }

        return !should_stop();
    }

    bool   should_stop()     const { return cliff_triggered_ || budget_exceeded_; }
    bool   cliff_triggered() const { return cliff_triggered_; }
    bool   budget_exceeded() const { return budget_exceeded_; }
    size_t slabs_recorded()  const { return slabs_recorded_; }
    double max_slab_ms()     const { return max_slab_ms_; }
    double cumulative_ms()   const { return cumulative_slab_ms_; }

    double wall_elapsed_ms() const {
        const auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_time_).count();
    }

    double rolling_avg_ms() const {
        if (ring_count_ == 0u) return 0.0;
        double s = 0.0;
        for (size_t i = 0; i < ring_count_; ++i) s += ring_[i];
        return s / static_cast<double>(ring_count_);
    }

private:
    double max_probe_ms_         = kDefaultMaxProbeMs;
    double single_slab_cliff_ms_ = kDefaultSingleSlabCliffMs;
    std::chrono::steady_clock::time_point start_time_{};
    std::chrono::steady_clock::time_point slab_start_{};
    double   ring_[kWindowSize]{};
    size_t   ring_pos_           = 0;
    size_t   ring_count_         = 0;
    size_t   slabs_recorded_     = 0;
    double   cumulative_slab_ms_ = 0.0;
    double   max_slab_ms_        = 0.0;
    uint32_t consecutive_slow_   = 0;
    bool     cliff_triggered_    = false;
    bool     budget_exceeded_    = false;
};

/* ============================================================================
 * Component D: Parallel Host Weight Pre-Touch (`be_parallel_pretouch_pages`)
 * ============================================================================ */

struct BePretouchResult {
    size_t   bytes_touched = 0;
    size_t   pages_touched = 0;
    uint32_t threads_used  = 0;
    size_t   stride_bytes  = 0;
    double   elapsed_ms    = 0.0;
    uint64_t checksum_xor  = 0;
};

namespace detail {

struct alignas(128) PretouchWorkerSlot {
    uint64_t xor_acc = 0;
    size_t   pages   = 0;
};

inline void pretouch_worker_range(
    const uint8_t* base,
    size_t         page_begin,
    size_t         page_end,
    size_t         total_bytes,
    size_t         stride_bytes,
    PretouchWorkerSlot* out_slot)
{
    const volatile uint8_t* vp = base;
    uint64_t acc = 0;
    size_t count = 0;
    for (size_t p = page_begin; p < page_end; ++p) {
        const size_t off = p * stride_bytes;
        if (off >= total_bytes) break;
        const uint8_t b = vp[off];
        acc ^= (static_cast<uint64_t>(b) << ((p & 7u) * 8u));
        ++count;
    }
    out_slot->xor_acc = acc;
    out_slot->pages   = count;
}

inline double median_of_vector(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    if ((n & 1u) != 0u) return vals[n / 2u];
    return 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
}

inline size_t align_up_size(size_t value, size_t align) {
    if (align <= 1u) return value;
    const size_t rem = value % align;
    return (rem == 0u) ? value : (value + (align - rem));
}

inline uintptr_t align_up_addr(uintptr_t value, size_t align) {
    if (align <= 1u) return value;
    const uintptr_t a = static_cast<uintptr_t>(align);
    const uintptr_t rem = value % a;
    return (rem == 0u) ? value : (value + (a - rem));
}

} // namespace detail

inline BePretouchResult be_parallel_pretouch_pages(
    const void* base,
    size_t      bytes,
    size_t      stride_bytes = 4096u,
    uint32_t    max_threads  = kDefaultMaxPretouchThreads)
{
    BePretouchResult res{};
    if (!base || bytes == 0u) return res;
    if (stride_bytes == 0u) stride_bytes = 4096u;
    if (max_threads == 0u) max_threads = 1u;
    if (max_threads > kDefaultMaxPretouchThreads) max_threads = kDefaultMaxPretouchThreads;

    const size_t total_pages = (bytes + stride_bytes - 1u) / stride_bytes;
    uint32_t hw_threads = std::thread::hardware_concurrency();
    if (hw_threads == 0u) hw_threads = 4u;

    uint32_t num_threads = std::min(max_threads, hw_threads);
    if (total_pages < static_cast<size_t>(num_threads)) {
        num_threads = static_cast<uint32_t>(std::max<size_t>(1u, total_pages));
    }
    if (bytes < 256u * 1024u) {
        num_threads = 1u;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t* ptr = static_cast<const uint8_t*>(base);

    std::vector<detail::PretouchWorkerSlot> slots(num_threads);
    const size_t pages_per_thread = (total_pages + num_threads - 1u) / num_threads;

    if (num_threads == 1u) {
        detail::pretouch_worker_range(ptr, 0u, total_pages, bytes, stride_bytes, &slots[0]);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(num_threads - 1u);
        for (uint32_t t = 1u; t < num_threads; ++t) {
            const size_t p_beg = static_cast<size_t>(t) * pages_per_thread;
            const size_t p_end = std::min(total_pages, p_beg + pages_per_thread);
            workers.emplace_back(
                detail::pretouch_worker_range,
                ptr, p_beg, p_end, bytes, stride_bytes, &slots[t]);
        }
        const size_t p0_end = std::min(total_pages, pages_per_thread);
        detail::pretouch_worker_range(ptr, 0u, p0_end, bytes, stride_bytes, &slots[0]);
        for (auto& w : workers) w.join();
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.bytes_touched = bytes;
    res.stride_bytes  = stride_bytes;
    res.threads_used  = num_threads;
    res.elapsed_ms    = std::chrono::duration<double, std::milli>(t1 - t0).count();
    for (uint32_t t = 0u; t < num_threads; ++t) {
        res.pages_touched += slots[t].pages;
        res.checksum_xor  ^= slots[t].xor_acc;
    }
    return res;
}

/* ============================================================================
 * Component E: Safe Advisory GB10 Display Carveout Helper
 * ============================================================================ */

struct BeMemHeadroom {
    uint64_t mem_available_bytes         = 0;
    uint64_t mem_total_bytes             = 0;
    uint64_t cuda_free_bytes             = 0;
    uint64_t cuda_total_bytes            = 0;
    uint64_t display_carveout_bytes      = kDefaultDisplayCarveout;
    uint64_t advisory_probe_budget_bytes = 0;
    size_t   advisory_max_slabs          = 0;
    bool     meminfo_ok                  = false;
    bool     cuda_info_ok                = false;
    bool     headroom_warning            = false; /* Advisory only; never blocks loading */
};

inline bool be_parse_proc_meminfo_text(
    const std::string& text,
    uint64_t*          out_mem_available_bytes,
    uint64_t*          out_mem_total_bytes)
{
    uint64_t avail_kb = 0;
    uint64_t total_kb = 0;
    bool found_avail  = false;
    bool found_total  = false;

    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.compare(0, 13, "MemAvailable:") == 0) {
            const char* p = line.c_str() + 13;
            char* end = nullptr;
            const unsigned long long kb = std::strtoull(p, &end, 10);
            if (end != p) {
                avail_kb = static_cast<uint64_t>(kb);
                found_avail = true;
            }
        } else if (line.compare(0, 9, "MemTotal:") == 0) {
            const char* p = line.c_str() + 9;
            char* end = nullptr;
            const unsigned long long kb = std::strtoull(p, &end, 10);
            if (end != p) {
                total_kb = static_cast<uint64_t>(kb);
                found_total = true;
            }
        }
        if (found_avail && found_total) break;
    }

    if (out_mem_available_bytes && found_avail) *out_mem_available_bytes = avail_kb * 1024ull;
    if (out_mem_total_bytes && found_total)     *out_mem_total_bytes     = total_kb * 1024ull;
    return found_avail;
}

inline BeMemHeadroom be_gb10_probe_mem_headroom(
    size_t      display_carveout_bytes = kDefaultDisplayCarveout,
    const char* meminfo_path           = "/proc/meminfo")
{
    BeMemHeadroom h{};
    h.display_carveout_bytes = static_cast<uint64_t>(display_carveout_bytes);

    if (meminfo_path && meminfo_path[0] != '\0') {
        std::ifstream ifs(meminfo_path);
        if (ifs.good()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            h.meminfo_ok = be_parse_proc_meminfo_text(
                oss.str(), &h.mem_available_bytes, &h.mem_total_bytes);
        }
    }

#if BE_PK_HAS_CUDA
    {
        size_t free_b = 0;
        size_t total_b = 0;
        const cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
        if (err == cudaSuccess) {
            h.cuda_free_bytes  = static_cast<uint64_t>(free_b);
            h.cuda_total_bytes = static_cast<uint64_t>(total_b);
            h.cuda_info_ok     = true;
        } else {
            (void)cudaGetLastError();
        }
    }
#endif

    uint64_t effective_avail = 0;
    if (h.meminfo_ok && h.cuda_info_ok) {
        effective_avail = std::min(h.mem_available_bytes, h.cuda_free_bytes);
    } else if (h.cuda_info_ok) {
        effective_avail = h.cuda_free_bytes;
    } else if (h.meminfo_ok) {
        effective_avail = h.mem_available_bytes;
    }

    if (effective_avail > h.display_carveout_bytes) {
        h.advisory_probe_budget_bytes = effective_avail - h.display_carveout_bytes;
        h.advisory_max_slabs = static_cast<size_t>(h.advisory_probe_budget_bytes / kSlabBytes);
    } else {
        h.advisory_probe_budget_bytes = 0;
        h.advisory_max_slabs = 0;
        if (h.meminfo_ok || h.cuda_info_ok) {
            h.headroom_warning = true;
        }
    }
    return h;
}

/* ============================================================================
 * Component B: Rank-1 SVD + Marchenko-Pastur Noise Gate + 2-Component EM
 * ============================================================================ */

struct BePageKindClassification {
    bool                    dual_rank_detected = false;
    bool                    mp_passed          = false;
    bool                    two_humps_passed   = false;
    bool                    budget_satisfied   = false;
    double                  sigma_1            = 0.0;
    double                  sigma_noise        = 0.0;
    double                  mp_edge            = 0.0;
    double                  mp_ratio           = 0.0;
    double                  two_humps_sep      = 0.0;
    double                  mu_a               = 0.0;
    double                  mu_b               = 0.0;
    double                  var_shared         = 0.0;
    double                  pi_a               = 0.5;
    double                  pi_b               = 0.5;
    size_t                  kind_a_count       = 0;
    size_t                  kind_b_count       = 0;
    size_t                  ambig_count        = 0;
    BePageKind              dominant_kind      = BePageKind::AMBIGUOUS;
    std::vector<double>     anchor_u;          /* Length M: left singular vector */
    std::vector<double>     anchor_row_mean;   /* Length M: baseline row means for projection */
    double                  grand_mean         = 0.0;
    std::vector<double>     target_scores;     /* Length N: sqrt(N) * right singular vector */
    std::vector<BePageKind> labels;            /* Length N: per-target page kind */
};

class BePageKindClassifier {
public:
    /*
     * Classify an M x N row-major pairwise latency matrix `lat_mxn`.
     *   - Double-centers `L` to eliminate per-anchor / per-target additive offsets.
     *   - Extracts leading singular triplet `(u, sigma_1, v)` via deterministic FP64 power iter.
     *   - Tests `sigma_1 > mp_safety * sigma_noise * (sqrt(M) + sqrt(N))` (Marchenko-Pastur).
     *   - Fits homoscedastic 2-component 1D Gaussian EM ("TwoHumps") with valley margin.
     *   - Applies Kernel 7.0 / Driver 580 rule: accepts whenever
     *     `max(count(KIND_A), count(KIND_B)) >= required_weight_slabs`.
     */
    static BePageKindClassification classify(
        const double*           lat_mxn,
        size_t                  M,
        size_t                  N,
        size_t                  required_weight_slabs = 0,
        const BePageKindConfig& cfg                   = BePageKindConfig{})
    {
        BePageKindClassification out{};
        out.labels.assign(N, BePageKind::AMBIGUOUS);
        if (!lat_mxn || M < 4u || N < 4u) {
            out.ambig_count = N;
            return out;
        }

        /* 1. Validate finiteness & compute row/col/grand means */
        std::vector<double> row_mean(M, 0.0);
        std::vector<double> col_mean(N, 0.0);
        double grand = 0.0;
        for (size_t i = 0; i < M; ++i) {
            const double* row = lat_mxn + i * N;
            double rs = 0.0;
            for (size_t j = 0; j < N; ++j) {
                const double val = row[j];
                if (!std::isfinite(val)) {
                    out.ambig_count = N;
                    return out;
                }
                rs += val;
                col_mean[j] += val;
            }
            row_mean[i] = rs / static_cast<double>(N);
            grand += rs;
        }
        const double inv_m = 1.0 / static_cast<double>(M);
        for (size_t j = 0; j < N; ++j) col_mean[j] *= inv_m;
        grand /= static_cast<double>(M * N);

        out.anchor_row_mean = row_mean;
        out.grand_mean      = grand;

        /* 2. Double-center matrix C = H_M * L * H_N and compute ||C||_F^2 */
        std::vector<double> C(M * N, 0.0);
        double frob_sq = 0.0;
        size_t best_row = 0;
        double best_row_norm_sq = -1.0;

        for (size_t i = 0; i < M; ++i) {
            const double* src = lat_mxn + i * N;
            double*       dst = C.data() + i * N;
            const double  rm  = row_mean[i];
            double row_sq = 0.0;
            for (size_t j = 0; j < N; ++j) {
                const double c = src[j] - rm - col_mean[j] + grand;
                dst[j] = c;
                row_sq += c * c;
            }
            frob_sq += row_sq;
            if (row_sq > best_row_norm_sq) {
                best_row_norm_sq = row_sq;
                best_row = i;
            }
        }

        if (frob_sq <= 1e-30 || best_row_norm_sq <= 1e-30) {
            out.ambig_count = N;
            return out;
        }

        /* 3. Deterministic FP64 power iteration initialized from max-norm row of C */
        std::vector<double> v(N, 0.0);
        std::vector<double> u(M, 0.0);
        std::vector<double> v_next(N, 0.0);

        {
            const double inv_nrm = 1.0 / std::sqrt(best_row_norm_sq);
            const double* rptr = C.data() + best_row * N;
            for (size_t j = 0; j < N; ++j) v[j] = rptr[j] * inv_nrm;
        }

        double sigma_1 = 0.0;
        const uint32_t max_svd = (cfg.svd_max_iters > 0u) ? cfg.svd_max_iters : 200u;
        for (uint32_t iter = 0; iter < max_svd; ++iter) {
            /* u = C * v */
            double u_norm_sq = 0.0;
            for (size_t i = 0; i < M; ++i) {
                const double* row = C.data() + i * N;
                double dot = 0.0;
                for (size_t j = 0; j < N; ++j) dot += row[j] * v[j];
                u[i] = dot;
                u_norm_sq += dot * dot;
            }
            if (u_norm_sq <= 1e-30) {
                sigma_1 = 0.0;
                break;
            }
            const double inv_u = 1.0 / std::sqrt(u_norm_sq);
            for (size_t i = 0; i < M; ++i) u[i] *= inv_u;

            /* v_next = C^T * u */
            std::fill(v_next.begin(), v_next.end(), 0.0);
            for (size_t i = 0; i < M; ++i) {
                const double ui = u[i];
                const double* row = C.data() + i * N;
                for (size_t j = 0; j < N; ++j) v_next[j] += row[j] * ui;
            }
            double v_norm_sq = 0.0;
            for (size_t j = 0; j < N; ++j) v_norm_sq += v_next[j] * v_next[j];
            if (v_norm_sq <= 1e-30) {
                sigma_1 = 0.0;
                break;
            }
            sigma_1 = std::sqrt(v_norm_sq);
            const double inv_v = 1.0 / sigma_1;
            double align = 0.0;
            for (size_t j = 0; j < N; ++j) {
                v_next[j] *= inv_v;
                align += v[j] * v_next[j];
            }
            v.swap(v_next);
            if (std::fabs(align) > 1.0 - 1e-12) {
                break;
            }
        }

        if (sigma_1 <= 1e-30) {
            out.ambig_count = N;
            return out;
        }

        /* Canonical sign convention: largest-magnitude entry of v is positive */
        size_t max_abs_j = 0;
        double max_abs_v = -1.0;
        for (size_t j = 0; j < N; ++j) {
            const double av = std::fabs(v[j]);
            if (av > max_abs_v) {
                max_abs_v = av;
                max_abs_j = j;
            }
        }
        if (v[max_abs_j] < 0.0) {
            for (size_t i = 0; i < M; ++i) u[i] = -u[i];
            for (size_t j = 0; j < N; ++j) v[j] = -v[j];
        }

        out.sigma_1  = sigma_1;
        out.anchor_u = u;

        /* 4. Marchenko-Pastur random-matrix upper-edge test */
        const double res_sq = std::max(0.0, frob_sq - sigma_1 * sigma_1);
        const double dof = static_cast<double>(
            (M > 2u && N > 2u) ? ((M - 2u) * (N - 2u)) : 1u);
        const double sigma_noise = std::sqrt(res_sq / dof);
        const double mp_edge = sigma_noise * (std::sqrt(static_cast<double>(M)) +
                                              std::sqrt(static_cast<double>(N)));
        out.sigma_noise = sigma_noise;
        out.mp_edge     = mp_edge;

        if (mp_edge <= 1e-15 * sigma_1) {
            out.mp_ratio  = 1.0e6;
            out.mp_passed = true;
        } else {
            out.mp_ratio  = sigma_1 / mp_edge;
            out.mp_passed = (sigma_1 > cfg.mp_safety * mp_edge);
        }

        const double scale_n = std::sqrt(static_cast<double>(N));
        out.target_scores.resize(N);
        for (size_t j = 0; j < N; ++j) out.target_scores[j] = v[j] * scale_n;

        if (!out.mp_passed) {
            out.ambig_count = N;
            return out;
        }

        /* 5. Deterministic homoscedastic 2-component 1D Gaussian EM ("TwoHumps") */
        std::vector<double> sorted_x = out.target_scores;
        std::sort(sorted_x.begin(), sorted_x.end());

        double mu0 = sorted_x[N / 4u];
        double mu1 = sorted_x[(3u * N) / 4u];
        if (mu1 - mu0 <= 1e-9) {
            out.ambig_count = N;
            return out;
        }

        double mean_x = 0.0;
        for (size_t j = 0; j < N; ++j) mean_x += out.target_scores[j];
        mean_x /= static_cast<double>(N);

        double var_tot = 0.0;
        for (size_t j = 0; j < N; ++j) {
            const double d = out.target_scores[j] - mean_x;
            var_tot += d * d;
        }
        var_tot /= static_cast<double>(N);

        const double var_floor = std::max(1.0e-4 * var_tot, 1.0e-9);
        double var_c = std::max(0.25 * var_tot, var_floor);
        double pi0   = 0.5;
        double pi1   = 0.5;
        std::vector<double> r1(N, 0.5);

        const uint32_t max_em = (cfg.em_max_iters > 0u) ? cfg.em_max_iters : 100u;
        bool em_ok = true;
        for (uint32_t it = 0; it < max_em; ++it) {
            const double log_p0 = std::log(std::max(pi0, 1.0e-12));
            const double log_p1 = std::log(std::max(pi1, 1.0e-12));
            const double inv_2v = 0.5 / var_c;

            double n0 = 0.0;
            double n1 = 0.0;
            for (size_t j = 0; j < N; ++j) {
                const double xj  = out.target_scores[j];
                const double d0  = xj - mu0;
                const double d1  = xj - mu1;
                const double ll0 = log_p0 - d0 * d0 * inv_2v;
                const double ll1 = log_p1 - d1 * d1 * inv_2v;
                const double m   = (ll0 > ll1) ? ll0 : ll1;
                const double w0  = std::exp(ll0 - m);
                const double w1  = std::exp(ll1 - m);
                const double p   = w1 / (w0 + w1);
                r1[j] = p;
                n0 += (1.0 - p);
                n1 += p;
            }

            if (n0 < 1.0 || n1 < 1.0) {
                em_ok = false;
                break;
            }

            const double pi0_n = n0 / static_cast<double>(N);
            const double pi1_n = n1 / static_cast<double>(N);
            double sum0 = 0.0;
            double sum1 = 0.0;
            for (size_t j = 0; j < N; ++j) {
                const double xj = out.target_scores[j];
                sum0 += (1.0 - r1[j]) * xj;
                sum1 += r1[j] * xj;
            }
            double mu0_n = sum0 / n0;
            double mu1_n = sum1 / n1;

            double ss = 0.0;
            for (size_t j = 0; j < N; ++j) {
                const double xj = out.target_scores[j];
                const double d0 = xj - mu0_n;
                const double d1 = xj - mu1_n;
                ss += (1.0 - r1[j]) * d0 * d0 + r1[j] * d1 * d1;
            }
            const double var_n = std::max(ss / static_cast<double>(N), var_floor);

            const double delta = std::fabs(mu0_n - mu0) + std::fabs(mu1_n - mu1) +
                                 std::fabs(var_n - var_c);
            mu0   = mu0_n;
            mu1   = mu1_n;
            var_c = var_n;
            pi0   = pi0_n;
            pi1   = pi1_n;

            if (mu0 > mu1) {
                std::swap(mu0, mu1);
                std::swap(pi0, pi1);
                for (size_t j = 0; j < N; ++j) r1[j] = 1.0 - r1[j];
            }
            if (delta < 1.0e-10) break;
        }

        if (!em_ok || var_c <= 0.0) {
            out.ambig_count = N;
            return out;
        }

        /* Exact Ashman's D for equal-variance 2-Gaussian mixture: |mu1 - mu0| / sqrt(var_c) */
        out.mu_a             = mu0;
        out.mu_b             = mu1;
        out.var_shared       = var_c;
        out.pi_a             = pi0;
        out.pi_b             = pi1;
        out.two_humps_sep    = std::fabs(mu1 - mu0) / std::sqrt(var_c);
        out.two_humps_passed = (out.two_humps_sep >= cfg.two_humps_min_sep);

        const double mid       = 0.5 * (mu0 + mu1);
        const double half_band = cfg.valley_margin * std::fabs(mu1 - mu0);

        size_t count_a = 0;
        size_t count_b = 0;
        size_t count_u = 0;
        for (size_t j = 0; j < N; ++j) {
            const double xj = out.target_scores[j];
            const double p1 = r1[j];
            const double p0 = 1.0 - p1;
            if (std::fabs(xj - mid) < half_band) {
                out.labels[j] = BePageKind::AMBIGUOUS;
                ++count_u;
            } else if (p0 >= cfg.posterior_threshold) {
                out.labels[j] = BePageKind::KIND_A;
                ++count_a;
            } else if (p1 >= cfg.posterior_threshold) {
                out.labels[j] = BePageKind::KIND_B;
                ++count_b;
            } else {
                out.labels[j] = BePageKind::AMBIGUOUS;
                ++count_u;
            }
        }

        out.kind_a_count = count_a;
        out.kind_b_count = count_b;
        out.ambig_count  = count_u;

        /*
         * Kernel 7.0 / Driver 580 Robustness Rule:
         * Accept classification whenever max(count(KIND_A), count(KIND_B)) >= required_weight_slabs
         * rather than aborting merely because > 2% of probed slabs were ambiguous.
         */
        const size_t max_kind = std::max(count_a, count_b);
        out.budget_satisfied   = (max_kind >= required_weight_slabs) && (max_kind > 0u);
        out.dominant_kind      = (count_a >= count_b) ? BePageKind::KIND_A : BePageKind::KIND_B;
        out.dual_rank_detected = out.mp_passed && out.two_humps_passed && out.budget_satisfied;
        return out;
    }

    /* Project a single new target column (length M) onto an existing calibrated model. */
    static BePageKind classify_projected_column(
        const BePageKindClassification& model,
        const double*                   col_latencies_m,
        size_t                          M,
        const BePageKindConfig&         cfg = BePageKindConfig{},
        double*                         out_score = nullptr)
    {
        if (!model.dual_rank_detected || !col_latencies_m ||
            model.anchor_u.size() != M || model.anchor_row_mean.size() != M ||
            model.sigma_1 <= 1e-30 || model.var_shared <= 0.0 || model.labels.empty()) {
            return BePageKind::AMBIGUOUS;
        }
        double col_mean = 0.0;
        for (size_t i = 0; i < M; ++i) {
            if (!std::isfinite(col_latencies_m[i])) return BePageKind::AMBIGUOUS;
            col_mean += col_latencies_m[i];
        }
        col_mean /= static_cast<double>(M);

        double proj = 0.0;
        for (size_t i = 0; i < M; ++i) {
            const double centered = col_latencies_m[i] - model.anchor_row_mean[i] -
                                    col_mean + model.grand_mean;
            proj += centered * model.anchor_u[i];
        }
        const double scale_n = std::sqrt(static_cast<double>(model.labels.size()));
        const double score   = (proj / model.sigma_1) * scale_n;
        if (out_score) *out_score = score;

        const double mid       = 0.5 * (model.mu_a + model.mu_b);
        const double half_band = cfg.valley_margin * std::fabs(model.mu_b - model.mu_a);
        if (std::fabs(score - mid) < half_band) {
            return BePageKind::AMBIGUOUS;
        }
        const double inv_2v = 0.5 / model.var_shared;
        const double d0     = score - model.mu_a;
        const double d1     = score - model.mu_b;
        const double ll0    = std::log(std::max(model.pi_a, 1.0e-12)) - d0 * d0 * inv_2v;
        const double ll1    = std::log(std::max(model.pi_b, 1.0e-12)) - d1 * d1 * inv_2v;
        const double m      = (ll0 > ll1) ? ll0 : ll1;
        const double w0     = std::exp(ll0 - m);
        const double w1     = std::exp(ll1 - m);
        const double p1     = w1 / (w0 + w1);
        const double p0     = 1.0 - p1;
        if (p0 >= cfg.posterior_threshold) return BePageKind::KIND_A;
        if (p1 >= cfg.posterior_threshold) return BePageKind::KIND_B;
        return BePageKind::AMBIGUOUS;
    }
};

/* ============================================================================
 * Component A: CUDA Device Kernels (0 Spills, 0 Stack, Non-PDL, Zero FP16x2)
 * ============================================================================ */

#if BE_PK_HAS_CUDA

/* Non-volatile streaming L1::no_allocate 128-bit load (matches decode GEMV path). */
static __device__ __forceinline__ uint4 pk_load_u4_l1_noalloc(
    const uint4* __restrict__ base,
    uint32_t idx)
{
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

/* Materialize physical pages for all candidate 2 MiB slabs with deterministic non-zero data. */
static __global__ __launch_bounds__(256, 4) void k_pk_touch_slabs(
    uint4* const* __restrict__ slabs,
    uint32_t num_slabs,
    uint32_t blocks_per_slab)
{
    const uint32_t slab_idx = blockIdx.x / blocks_per_slab;
    const uint32_t sub_idx  = blockIdx.x % blocks_per_slab;
    if (slab_idx >= num_slabs) return;

    uint4* __restrict__ base = slabs[slab_idx];
    const uint32_t chunk = kVecsPerSlab / blocks_per_slab;
    const uint32_t beg   = sub_idx * chunk;
    const uint32_t end   = (sub_idx + 1u == blocks_per_slab) ? kVecsPerSlab : (beg + chunk);
    const uint32_t seed  = (slab_idx + 1u) * 0x9E3779B9u;

    for (uint32_t i = beg + threadIdx.x; i < end; i += 256u) {
        const uint32_t x = seed ^ (i * 0x85EBCA6Bu);
        uint4 v;
        v.x = x;
        v.y = x ^ 0xC2B2AE35u;
        v.z = x + 0x27D4EB2Fu;
        v.w = (x << 13u) | (x >> 19u);
        base[i] = v;
    }
}

/* Touch a flat device buffer (e.g. 64 MiB L2 flush buffer) to commit physical pages. */
static __global__ __launch_bounds__(256, 4) void k_pk_touch_flat(
    uint4* __restrict__ buf,
    uint32_t num_vecs)
{
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < num_vecs; i += stride) {
        const uint32_t x = (i + 1u) * 0x9E3779B9u;
        uint4 v;
        v.x = x;
        v.y = x ^ 0xA5A55A5Au;
        v.z = x + 0x3C6EF372u;
        v.w = ~x;
        buf[i] = v;
    }
}

/*
 * Evict GPU L2 cache by reading a 64 MiB buffer with normal L2-allocating loads.
 * Ensures all candidate 2 MiB slabs are strictly L2-cold prior to probing/timing.
 */
static __global__ __launch_bounds__(256, 4) void k_pk_flush_l2(
    const uint4* __restrict__ buf,
    uint32_t num_vecs,
    uint32_t* __restrict__ sink)
{
    __shared__ uint32_t s_warp[8];
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t wid    = tid >> 5u;
    const uint32_t stride = gridDim.x * 256u;

    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * 256u + tid; i < num_vecs; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        acc ^= __shfl_xor_sync(0xffffffffu, acc, m);
    }
    if (lane == 0u) s_warp[wid] = acc;
    __syncthreads();
    if (tid == 0u) {
        uint32_t b_acc = s_warp[0] ^ s_warp[1] ^ s_warp[2] ^ s_warp[3] ^
                         s_warp[4] ^ s_warp[5] ^ s_warp[6] ^ s_warp[7];
        sink[blockIdx.x & 63u] = b_acc;
    }
}

/*
 * Cold Pairwise Interaction Probe (`k_pk_pair_probe_2m`).
 *
 * Launch geometry: grid = 1 CTA, block = 128 threads (4 warps).
 * Running a single CTA serially over `(i, j)` guarantees zero cross-CTA DRAM queuing noise
 * while each pair simultaneously saturates the LPDDR5X controller with 128 cold cache-line
 * reads (64 to `p_i` + 64 to `p_j` per wave, 2 data-dependent waves = 32 KiB per pair).
 *
 * Collision-free cold addressing:
 *   - `p_i` reads from one 1 MiB half (65,536 uint4s) using slot `j & 31` (`stride = 8` uint4s)
 *     and vector stride `kProbeStrideVecs = 511` (8,176 B) across `k in [0..127]`.
 *   - `p_j` reads from the opposite 1 MiB half using slot `i & 31` and stride `511`.
 *   - For `num_anchors <= 32` and `num_targets <= 32` per batch, every cache line read across
 *     all pairs (including `p_i == p_j`) is 100% unique (0 L1/L2 reuse).
 *   - `half_flip` (0 or 1) swaps lower/upper 1 MiB halves between cold passes.
 */
static __global__ __launch_bounds__(128, 4) void k_pk_pair_probe_2m(
    const uint4* const* __restrict__ anchors,
    const uint4* const* __restrict__ targets,
    float* __restrict__ out_cycles,
    uint32_t* __restrict__ sink,
    uint32_t num_anchors,
    uint32_t num_targets,
    uint32_t out_stride,
    uint32_t half_flip)
{
    __shared__ uint64_t s_warp_cycles[4];
    const uint32_t tid     = threadIdx.x;
    const uint32_t wid     = tid >> 5u;      /* 0..3 */
    const uint32_t lane    = tid & 31u;      /* 0..31 */
    const uint32_t is_b    = lane >> 4u;     /* 0: anchor p_i, 1: target p_j */
    const uint32_t lane16  = lane & 15u;     /* 0..15 */
    const uint32_t k0      = wid * 16u + lane16;          /* 0..63 */
    const uint32_t k1      = 64u + wid * 16u + lane16;    /* 64..127 */
    const uint32_t k0_off  = k0 * kProbeStrideVecs;
    const uint32_t k1_off  = k1 * kProbeStrideVecs;
    const uint32_t base_a  = (half_flip & 1u) ? kVecsPerHalfSlab : 0u;
    const uint32_t base_b  = (half_flip & 1u) ? 0u : kVecsPerHalfSlab;

    uint32_t total_sink = 0u;

    for (uint32_t i = 0u; i < num_anchors; ++i) {
        const uint4* __restrict__ p_i = anchors[i];
        const uint32_t slot_i_off = (i & 31u) * kProbeSlotStrideVecs;

        for (uint32_t j = 0u; j < num_targets; ++j) {
            const uint4* __restrict__ p_j = targets[j];
            const uint32_t slot_j_off = (j & 31u) * kProbeSlotStrideVecs;

            const uint4* __restrict__ ptr = (is_b == 0u) ? p_i : p_j;
            const uint32_t half_base      = (is_b == 0u) ? base_a : base_b;
            const uint32_t slot_off       = (is_b == 0u) ? slot_j_off : slot_i_off;

            __syncthreads();

            uint64_t t0 = 0;
#if defined(__CUDA_ARCH__)
            asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
#else
            t0 = static_cast<uint64_t>(clock64());
#endif

            /* Wave 0: 64 cold cache lines from p_i + 64 cold cache lines from p_j */
            const uint32_t idx0 = half_base + ((slot_off + k0_off) & kHalfSlabMask);
            const uint4 v0 = pk_load_u4_l1_noalloc(ptr, idx0);
            uint32_t acc = v0.x ^ v0.y ^ v0.z ^ v0.w;

            /*
             * Wave 1: raw bit-0 XOR data dependency stays within the exact same 128 B
             * cache line (((idx ^ dep) >> 3) == (idx >> 3)) while preventing wave-1
             * issue before wave-0 DRAM data returns.
             */
            const uint32_t dep  = acc & 1u;
            const uint32_t idx1 = half_base + (((slot_off + k1_off) & kHalfSlabMask) ^ dep);
            const uint4 v1 = pk_load_u4_l1_noalloc(ptr, idx1);
            acc ^= v1.x ^ v1.y ^ v1.z ^ v1.w;

            /* Warp-wide ballot forces every lane's DRAM loads to retire before reading clock64. */
            const uint32_t ready = __ballot_sync(0xffffffffu, (acc ^ 0xA5A5A5A5u) != 0u);
            uint64_t t1 = 0;
#if defined(__CUDA_ARCH__)
            asm volatile(
                "{\n\t"
                "  .reg .u32 tmp;\n\t"
                "  .reg .pred p;\n\t"
                "  or.b32 tmp, %1, 1;\n\t"
                "  setp.ne.u32 p, tmp, 0;\n\t"
                "  @p mov.u64 %0, %%clock64;\n\t"
                "}\n\t"
                : "+l"(t1)
                : "r"(ready)
                : "memory");
#else
            t1 = static_cast<uint64_t>(clock64()) + static_cast<uint64_t>(ready & 0u);
#endif

            total_sink ^= acc;
            if (lane == 0u) {
                s_warp_cycles[wid] = (t1 >= t0) ? (t1 - t0) : 0ull;
            }
            __syncthreads();

            if (tid == 0u) {
                const uint64_t sum_cyc = s_warp_cycles[0] + s_warp_cycles[1] +
                                         s_warp_cycles[2] + s_warp_cycles[3];
                out_cycles[i * out_stride + j] = 0.25f * static_cast<float>(sum_cyc);
            }
        }
    }

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        total_sink ^= __shfl_xor_sync(0xffffffffu, total_sink, m);
    }
    if (lane == 0u) {
        sink[wid] = total_sink;
    }
}

/*
 * Streaming Read Bandwidth Benchmark Kernel (`k_pk_stream_bw_2m`).
 * Uses non-volatile `ld.global.nc.L1::no_allocate.v4.u32` (4x unrolled = 64 B/thread in flight)
 * to mirror LLM decode GEMV weight streaming across all SMs simultaneously.
 */
static __global__ __launch_bounds__(256, 4) void k_pk_stream_bw_2m(
    const uint4* const* __restrict__ slabs,
    uint32_t num_slabs,
    uint32_t blocks_per_slab,
    uint32_t* __restrict__ sink)
{
    __shared__ uint32_t s_warp[8];
    const uint32_t bid      = blockIdx.x;
    const uint32_t slab_idx = bid % num_slabs;
    const uint32_t sub_idx  = bid / num_slabs;
    if (sub_idx >= blocks_per_slab) return;

    const uint4* __restrict__ base = slabs[slab_idx];
    const uint32_t vecs_per_block  = kVecsPerSlab / blocks_per_slab;
    const uint32_t start           = sub_idx * vecs_per_block;
    const uint32_t end             = (sub_idx + 1u == blocks_per_slab)
                                         ? kVecsPerSlab
                                         : (start + vecs_per_block);

    uint32_t acc0 = 0u;
    uint32_t acc1 = 0u;
    uint32_t acc2 = 0u;
    uint32_t acc3 = 0u;
    uint32_t idx  = start + threadIdx.x;
    for (; idx + 768u < end; idx += 1024u) {
        const uint4 v0 = pk_load_u4_l1_noalloc(base, idx);
        const uint4 v1 = pk_load_u4_l1_noalloc(base, idx + 256u);
        const uint4 v2 = pk_load_u4_l1_noalloc(base, idx + 512u);
        const uint4 v3 = pk_load_u4_l1_noalloc(base, idx + 768u);
        acc0 ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
        acc1 ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
        acc2 ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
        acc3 ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
    }
    for (; idx < end; idx += 256u) {
        const uint4 v = pk_load_u4_l1_noalloc(base, idx);
        acc0 ^= v.x ^ v.y ^ v.z ^ v.w;
    }

    uint32_t acc = acc0 ^ acc1 ^ acc2 ^ acc3;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        acc ^= __shfl_xor_sync(0xffffffffu, acc, m);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    if (lane == 0u) s_warp[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0u) {
        sink[bid & 63u] = s_warp[0] ^ s_warp[1] ^ s_warp[2] ^ s_warp[3] ^
                          s_warp[4] ^ s_warp[5] ^ s_warp[6] ^ s_warp[7];
    }
}

namespace detail {

struct ScopedCudaPtr {
    void* ptr = nullptr;
    ScopedCudaPtr() = default;
    ~ScopedCudaPtr() {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }
    ScopedCudaPtr(const ScopedCudaPtr&) = delete;
    ScopedCudaPtr& operator=(const ScopedCudaPtr&) = delete;
};

struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;
    ScopedCudaEvent() = default;
    ~ScopedCudaEvent() {
        if (ev) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

inline double benchmark_slab_subset_gbps_once(
    const uint4* const* d_slab_ptrs,
    uint32_t            num_slabs,
    const uint4*        d_flush,
    uint32_t            flush_vecs,
    uint32_t*           d_sink,
    cudaEvent_t         ev_start,
    cudaEvent_t         ev_stop,
    cudaStream_t        stream)
{
    if (!d_slab_ptrs || num_slabs == 0u) return 0.0;
    if (d_flush && flush_vecs > 0u) {
        const uint32_t flush_blocks = 192u;
        k_pk_flush_l2<<<flush_blocks, 256u, 0, stream>>>(d_flush, flush_vecs, d_sink);
    }
    const uint32_t blocks_per_slab = 4u;
    const uint32_t grid_blocks     = num_slabs * blocks_per_slab;
    if (cudaEventRecord(ev_start, stream) != cudaSuccess) return 0.0;
    k_pk_stream_bw_2m<<<grid_blocks, 256u, 0, stream>>>(
        d_slab_ptrs, num_slabs, blocks_per_slab, d_sink);
    if (cudaEventRecord(ev_stop, stream) != cudaSuccess) return 0.0;
    if (cudaEventSynchronize(ev_stop) != cudaSuccess) return 0.0;

    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, ev_start, ev_stop) != cudaSuccess || ms <= 0.0f) {
        return 0.0;
    }
    const double total_bytes = static_cast<double>(num_slabs) * static_cast<double>(kSlabBytes);
    return (total_bytes / 1.0e9) / (static_cast<double>(ms) * 1.0e-3);
}

/*
 * Thermal-safe, clock-matched paired streaming benchmark over `>= 3` probes (warmup discarded).
 * Compares Kind A (same-kind), Kind B (same-kind), and interleaved A+B (mixed-kind) at the
 * exact same total slab count `k_bench`.
 */
inline void benchmark_kinds_paired_gbps(
    const std::vector<void*>& slabs_a,
    const std::vector<void*>& slabs_b,
    const uint4*              d_flush,
    uint32_t                  flush_vecs,
    uint32_t*                 d_sink,
    uint32_t                  warmup_iters,
    uint32_t                  probe_iters,
    cudaStream_t              stream,
    double*                   out_a_gbps,
    double*                   out_b_gbps,
    double*                   out_mixed_gbps)
{
    if (out_a_gbps)     *out_a_gbps     = 0.0;
    if (out_b_gbps)     *out_b_gbps     = 0.0;
    if (out_mixed_gbps) *out_mixed_gbps = 0.0;

    const size_t min_cnt = std::min(slabs_a.size(), slabs_b.size());
    size_t k_bench = std::min<size_t>(min_cnt, 64u);
    k_bench &= ~static_cast<size_t>(1u); /* even so mixed is exact 50/50 */
    if (k_bench < 2u) return;

    const uint32_t n_warmup = std::max<uint32_t>(1u, warmup_iters);
    const uint32_t n_probes = std::max<uint32_t>(3u, probe_iters);

    std::vector<const uint4*> h_a(k_bench);
    std::vector<const uint4*> h_b(k_bench);
    std::vector<const uint4*> h_m(k_bench);
    for (size_t i = 0; i < k_bench; ++i) {
        h_a[i] = static_cast<const uint4*>(slabs_a[i]);
        h_b[i] = static_cast<const uint4*>(slabs_b[i]);
        h_m[i] = ((i & 1u) == 0u)
                     ? static_cast<const uint4*>(slabs_a[i / 2u])
                     : static_cast<const uint4*>(slabs_b[i / 2u]);
    }

    ScopedCudaPtr d_a, d_b, d_m;
    const size_t ptr_bytes = k_bench * sizeof(const uint4*);
    if (cudaMalloc(&d_a.ptr, ptr_bytes) != cudaSuccess ||
        cudaMalloc(&d_b.ptr, ptr_bytes) != cudaSuccess ||
        cudaMalloc(&d_m.ptr, ptr_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (cudaMemcpyAsync(d_a.ptr, h_a.data(), ptr_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_b.ptr, h_b.data(), ptr_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_m.ptr, h_m.data(), ptr_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }

    ScopedCudaEvent ev_s, ev_e;
    if (cudaEventCreate(&ev_s.ev) != cudaSuccess || cudaEventCreate(&ev_e.ev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }

    const auto* pa = static_cast<const uint4* const*>(d_a.ptr);
    const auto* pb = static_cast<const uint4* const*>(d_b.ptr);
    const auto* pm = static_cast<const uint4* const*>(d_m.ptr);
    const uint32_t nb = static_cast<uint32_t>(k_bench);

    /* Discard warmup launches */
    for (uint32_t w = 0; w < n_warmup; ++w) {
        (void)benchmark_slab_subset_gbps_once(pa, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream);
        (void)benchmark_slab_subset_gbps_once(pb, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream);
        (void)benchmark_slab_subset_gbps_once(pm, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream);
    }

    /* Alternating forward/reverse probe order cancels slow thermal/clock drift */
    std::vector<double> samples_a;
    std::vector<double> samples_b;
    std::vector<double> samples_m;
    samples_a.reserve(n_probes);
    samples_b.reserve(n_probes);
    samples_m.reserve(n_probes);

    for (uint32_t p = 0; p < n_probes; ++p) {
        if ((p & 1u) == 0u) {
            samples_a.push_back(benchmark_slab_subset_gbps_once(pa, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream));
            samples_m.push_back(benchmark_slab_subset_gbps_once(pm, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream));
            samples_b.push_back(benchmark_slab_subset_gbps_once(pb, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream));
        } else {
            samples_b.push_back(benchmark_slab_subset_gbps_once(pb, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream));
            samples_m.push_back(benchmark_slab_subset_gbps_once(pm, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream));
            samples_a.push_back(benchmark_slab_subset_gbps_once(pa, nb, d_flush, flush_vecs, d_sink, ev_s.ev, ev_e.ev, stream));
        }
    }

    if (out_a_gbps)     *out_a_gbps     = median_of_vector(std::move(samples_a));
    if (out_b_gbps)     *out_b_gbps     = median_of_vector(std::move(samples_b));
    if (out_mixed_gbps) *out_mixed_gbps = median_of_vector(std::move(samples_m));
}

} // namespace detail

#endif /* BE_PK_HAS_CUDA */

/* ============================================================================
 * Contiguous-Offset Single-Kind Weight Slab Arena (`BePageKindArena`)
 * ============================================================================ */

class BePageKindArena {
public:
    struct Extent {
        void*  base     = nullptr;
        size_t capacity = 0;
        size_t used     = 0;
    };

    BePageKindArena() = default;
    ~BePageKindArena() { release(); }

    BePageKindArena(const BePageKindArena&) = delete;
    BePageKindArena& operator=(const BePageKindArena&) = delete;

    BePageKindArena(BePageKindArena&& other) noexcept
        : owned_slabs_(std::move(other.owned_slabs_)),
          fallback_allocs_(std::move(other.fallback_allocs_)),
          extents_(std::move(other.extents_)),
          slab_bytes_(other.slab_bytes_),
          owns_cuda_memory_(other.owns_cuda_memory_),
          active_extent_(other.active_extent_),
          total_capacity_(other.total_capacity_),
          total_used_(other.total_used_),
          fallback_bytes_(other.fallback_bytes_),
          stats_(other.stats_)
    {
        other.owned_slabs_.clear();
        other.fallback_allocs_.clear();
        other.extents_.clear();
        other.owns_cuda_memory_ = false;
        other.active_extent_    = 0;
        other.total_capacity_   = 0;
        other.total_used_       = 0;
        other.fallback_bytes_   = 0;
    }

    BePageKindArena& operator=(BePageKindArena&& other) noexcept {
        if (this != &other) {
            release();
            owned_slabs_      = std::move(other.owned_slabs_);
            fallback_allocs_  = std::move(other.fallback_allocs_);
            extents_          = std::move(other.extents_);
            slab_bytes_       = other.slab_bytes_;
            owns_cuda_memory_ = other.owns_cuda_memory_;
            active_extent_    = other.active_extent_;
            total_capacity_   = other.total_capacity_;
            total_used_       = other.total_used_;
            fallback_bytes_   = other.fallback_bytes_;
            stats_            = other.stats_;
            other.owned_slabs_.clear();
            other.fallback_allocs_.clear();
            other.extents_.clear();
            other.owns_cuda_memory_ = false;
            other.active_extent_    = 0;
            other.total_capacity_   = 0;
            other.total_used_       = 0;
            other.fallback_bytes_   = 0;
        }
        return *this;
    }

    /*
     * Initialize arena from an externally provided list of slabs (non-owning by default).
     * Useful for deterministic host testing and custom pool injection.
     */
    void init_from_external_slabs(
        const std::vector<void*>& slabs,
        size_t                    slab_bytes = kSlabBytes,
        BePageKind                kind       = BePageKind::KIND_A)
    {
        release();
        slab_bytes_       = (slab_bytes > 0u) ? slab_bytes : kSlabBytes;
        owns_cuda_memory_ = false;
        owned_slabs_      = slabs;
        stats_            = BePageKindStats{};
        stats_.retained_slabs = slabs.size();
        stats_.chosen_kind    = kind;
        rebuild_extents();
    }

#if BE_PK_HAS_CUDA
    /*
     * Full live GB10 probe, SVD + Marchenko-Pastur + EM classification, paired streaming
     * bandwidth verification, and immediate release of unused probe slabs.
     */
    cudaError_t init_from_gpu_probe(
        size_t                  required_weight_slabs,
        const BePageKindConfig& cfg,
        BePageKindStats*        out_stats = nullptr,
        cudaStream_t            stream    = nullptr)
    {
        release();
        const auto probe_t0 = std::chrono::steady_clock::now();

        BePageKindStats st{};
        TakeCliffWatch cliff(cfg.max_probe_ms, cfg.single_slab_cliff_ms);

        /* Advisory display carveout & memory headroom check (never refuses to load) */
        const BeMemHeadroom headroom = be_gb10_probe_mem_headroom(cfg.display_carveout_bytes);

        const size_t min_probe_slabs = std::max<size_t>(
            64u, static_cast<size_t>(std::max<uint32_t>(cfg.num_anchors, 8u)) * 2u);
        size_t desired_slabs = min_probe_slabs;
        if (required_weight_slabs > 0u) {
            /* Over-provision ~2.25x so single dominant kind covers required_weight_slabs */
            const size_t over = (required_weight_slabs * 9u + 3u) / 4u + 8u;
            desired_slabs = std::max(min_probe_slabs, over);
        }
        if (headroom.advisory_max_slabs > 0u && desired_slabs > headroom.advisory_max_slabs) {
            desired_slabs = std::max(required_weight_slabs, headroom.advisory_max_slabs);
        }

        /* 1. Allocate candidate 2 MiB slabs via cudaMalloc only (never host-registered memory) */
        std::vector<void*> candidates;
        candidates.reserve(desired_slabs);

        for (size_t s = 0; s < desired_slabs; ++s) {
            void* ptr = nullptr;
            cliff.begin_slab();
            const cudaError_t err = cudaMalloc(&ptr, kSlabBytes);
            if (err != cudaSuccess || !ptr) {
                (void)cudaGetLastError();
                break;
            }
            candidates.push_back(ptr);
            if (!cliff.end_slab()) {
                st.cliff_stopped = true;
                break;
            }
        }

        auto free_slab_list = [](const std::vector<void*>& list) {
            for (void* p : list) {
                if (p) (void)cudaFree(p);
            }
        };

        st.total_probed_slabs = candidates.size();
        if (candidates.size() < 8u) {
            const size_t keep = (required_weight_slabs > 0u)
                ? std::min(required_weight_slabs, candidates.size())
                : candidates.size();
            std::vector<void*> kept(candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(keep));
            std::vector<void*> drop(candidates.begin() + static_cast<ptrdiff_t>(keep), candidates.end());
            free_slab_list(drop);
            adopt_cuda_slabs(std::move(kept), st, probe_t0, out_stats);
            return cudaSuccess;
        }

        /* 2. Allocate temporary GPU helpers (all automatically freed by ScopedCudaPtr) */
        const uint32_t N = static_cast<uint32_t>(candidates.size());
        const uint32_t M = std::min<uint32_t>(
            std::max<uint32_t>(4u, cfg.num_anchors),
            std::min<uint32_t>(32u, N / 2u));
        const uint32_t batch_cap = 32u;

        detail::ScopedCudaPtr d_flush;
        size_t flush_bytes = kL2FlushBytes;
        if (cudaMalloc(&d_flush.ptr, flush_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            flush_bytes = kL2FlushBytes / 2u;
            if (cudaMalloc(&d_flush.ptr, flush_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                flush_bytes = 0u;
                d_flush.ptr = nullptr;
            }
        }
        const uint32_t flush_vecs = static_cast<uint32_t>(flush_bytes / sizeof(uint4));

        detail::ScopedCudaPtr d_all_slabs, d_anchors, d_targets, d_cycles, d_sink;
        if (cudaMalloc(&d_all_slabs.ptr, static_cast<size_t>(N) * sizeof(uint4*)) != cudaSuccess ||
            cudaMalloc(&d_anchors.ptr,   static_cast<size_t>(M) * sizeof(uint4*)) != cudaSuccess ||
            cudaMalloc(&d_targets.ptr,   static_cast<size_t>(batch_cap) * sizeof(uint4*)) != cudaSuccess ||
            cudaMalloc(&d_cycles.ptr,    static_cast<size_t>(M) * batch_cap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_sink.ptr,      64u * sizeof(uint32_t)) != cudaSuccess) {
            const cudaError_t err = cudaGetLastError();
            free_slab_list(candidates);
            return (err != cudaSuccess) ? err : cudaErrorMemoryAllocation;
        }

        std::vector<uint4*> h_all(N);
        for (uint32_t i = 0; i < N; ++i) h_all[i] = static_cast<uint4*>(candidates[i]);

        cudaError_t err = cudaMemcpyAsync(
            d_all_slabs.ptr, h_all.data(), static_cast<size_t>(N) * sizeof(uint4*),
            cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                d_anchors.ptr, h_all.data(), static_cast<size_t>(M) * sizeof(uint4*),
                cudaMemcpyHostToDevice, stream);
        }
        if (err != cudaSuccess) {
            free_slab_list(candidates);
            return err;
        }

        /* 3. Materialize physical DRAM pages for all candidate slabs and L2 flush buffer */
        k_pk_touch_slabs<<<N * 4u, 256u, 0, stream>>>(
            static_cast<uint4* const*>(d_all_slabs.ptr), N, 4u);
        if (d_flush.ptr && flush_vecs > 0u) {
            k_pk_touch_flat<<<192u, 256u, 0, stream>>>(
                static_cast<uint4*>(d_flush.ptr), flush_vecs);
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            free_slab_list(candidates);
            return err;
        }

        /* 4. Run cold pairwise interaction probe across M anchors x N targets */
        const uint32_t num_passes = std::max<uint32_t>(1u, cfg.probe_passes);
        std::vector<double>   L(static_cast<size_t>(M) * N, 0.0);
        std::vector<uint32_t> col_passes(N, 0u);
        std::vector<float>    h_batch(static_cast<size_t>(M) * batch_cap, 0.0f);

        for (uint32_t pass = 0u; pass < num_passes; ++pass) {
            bool aborted_pass = false;
            for (uint32_t t_base = 0u; t_base < N; t_base += batch_cap) {
                const uint32_t batch_n = std::min<uint32_t>(batch_cap, N - t_base);
                err = cudaMemcpyAsync(
                    d_targets.ptr,
                    h_all.data() + t_base,
                    static_cast<size_t>(batch_n) * sizeof(uint4*),
                    cudaMemcpyHostToDevice,
                    stream);
                if (err != cudaSuccess) {
                    free_slab_list(candidates);
                    return err;
                }

                if (d_flush.ptr && flush_vecs > 0u) {
                    k_pk_flush_l2<<<192u, 256u, 0, stream>>>(
                        static_cast<const uint4*>(d_flush.ptr),
                        flush_vecs,
                        static_cast<uint32_t*>(d_sink.ptr));
                }

                k_pk_pair_probe_2m<<<1u, 128u, 0, stream>>>(
                    static_cast<const uint4* const*>(d_anchors.ptr),
                    static_cast<const uint4* const*>(d_targets.ptr),
                    static_cast<float*>(d_cycles.ptr),
                    static_cast<uint32_t*>(d_sink.ptr),
                    M,
                    batch_n,
                    batch_n,
                    pass & 1u);

                err = cudaMemcpyAsync(
                    h_batch.data(),
                    d_cycles.ptr,
                    static_cast<size_t>(M) * batch_n * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream);
                if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
                if (err != cudaSuccess) {
                    free_slab_list(candidates);
                    return err;
                }

                for (uint32_t i = 0u; i < M; ++i) {
                    for (uint32_t j = 0u; j < batch_n; ++j) {
                        L[static_cast<size_t>(i) * N + (t_base + j)] +=
                            static_cast<double>(h_batch[static_cast<size_t>(i) * batch_n + j]);
                    }
                }
                for (uint32_t j = 0u; j < batch_n; ++j) {
                    col_passes[t_base + j] += 1u;
                }

                if (pass > 0u && cliff.wall_elapsed_ms() > cfg.max_probe_ms) {
                    st.cliff_stopped = true;
                    aborted_pass = true;
                    break;
                }
            }
            if (aborted_pass) break;
        }

        for (uint32_t j = 0u; j < N; ++j) {
            if (col_passes[j] > 1u) {
                const double inv_p = 1.0 / static_cast<double>(col_passes[j]);
                for (uint32_t i = 0u; i < M; ++i) {
                    L[static_cast<size_t>(i) * N + j] *= inv_p;
                }
            }
        }

        /* 5. Classify via Rank-1 SVD + Marchenko-Pastur + TwoHumps EM */
        const BePageKindClassification cls =
            BePageKindClassifier::classify(L.data(), M, N, required_weight_slabs, cfg);

        st.kind_a_slabs       = cls.kind_a_count;
        st.kind_b_slabs       = cls.kind_b_count;
        st.ambig_slabs        = cls.ambig_count;
        st.mp_ratio           = cls.mp_ratio;
        st.sigma_1            = cls.sigma_1;
        st.sigma_noise        = cls.sigma_noise;
        st.two_humps_sep      = cls.two_humps_sep;
        st.dual_rank_detected = cls.dual_rank_detected;

        std::vector<void*> slabs_a;
        std::vector<void*> slabs_b;
        std::vector<void*> slabs_ambig;
        slabs_a.reserve(cls.kind_a_count);
        slabs_b.reserve(cls.kind_b_count);
        slabs_ambig.reserve(cls.ambig_count);

        for (uint32_t j = 0u; j < N; ++j) {
            if (cls.labels[j] == BePageKind::KIND_A) {
                slabs_a.push_back(candidates[j]);
            } else if (cls.labels[j] == BePageKind::KIND_B) {
                slabs_b.push_back(candidates[j]);
            } else {
                slabs_ambig.push_back(candidates[j]);
            }
        }

        /* 6. Optional paired streaming BW benchmark + dominant/higher-BW kind selection */
        std::vector<void*> kept;
        if (cls.dual_rank_detected) {
            if (cfg.run_bw_check && slabs_a.size() >= 2u && slabs_b.size() >= 2u) {
                detail::benchmark_kinds_paired_gbps(
                    slabs_a,
                    slabs_b,
                    static_cast<const uint4*>(d_flush.ptr),
                    flush_vecs,
                    static_cast<uint32_t*>(d_sink.ptr),
                    cfg.bw_bench_warmup,
                    cfg.bw_bench_probes,
                    stream,
                    &st.kind_a_gbps,
                    &st.kind_b_gbps,
                    &st.mixed_kind_gbps);
            }

            const bool a_ok = (slabs_a.size() >= required_weight_slabs) && !slabs_a.empty();
            const bool b_ok = (slabs_b.size() >= required_weight_slabs) && !slabs_b.empty();
            BePageKind chosen = cls.dominant_kind;
            if (a_ok && !b_ok) {
                chosen = BePageKind::KIND_A;
            } else if (b_ok && !a_ok) {
                chosen = BePageKind::KIND_B;
            } else if (a_ok && b_ok && cfg.run_bw_check &&
                       st.kind_a_gbps > 0.0 && st.kind_b_gbps > 0.0 &&
                       std::fabs(st.kind_a_gbps - st.kind_b_gbps) > 0.5) {
                chosen = (st.kind_a_gbps >= st.kind_b_gbps)
                             ? BePageKind::KIND_A
                             : BePageKind::KIND_B;
            }

            st.chosen_kind = chosen;
            st.same_kind_gbps = (chosen == BePageKind::KIND_A) ? st.kind_a_gbps : st.kind_b_gbps;

            std::vector<void*>& primary   = (chosen == BePageKind::KIND_A) ? slabs_a : slabs_b;
            std::vector<void*>& secondary = (chosen == BePageKind::KIND_A) ? slabs_b : slabs_a;

            const size_t keep_n = (required_weight_slabs > 0u)
                ? std::min(required_weight_slabs, primary.size())
                : primary.size();
            kept.assign(primary.begin(), primary.begin() + static_cast<ptrdiff_t>(keep_n));

            /* Immediately release all unused probe slabs */
            for (size_t k = keep_n; k < primary.size(); ++k) {
                if (primary[k]) (void)cudaFree(primary[k]);
            }
            free_slab_list(secondary);
            free_slab_list(slabs_ambig);
        } else {
            /* Graceful uniform-channel fallback (zero error) */
            if (cfg.run_bw_check && candidates.size() >= 4u) {
                const size_t half = std::min<size_t>(candidates.size() / 2u, 64u);
                std::vector<void*> p0(candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(half));
                std::vector<void*> p1(candidates.begin() + static_cast<ptrdiff_t>(half),
                                      candidates.begin() + static_cast<ptrdiff_t>(half * 2u));
                double dummy_a = 0.0, dummy_b = 0.0;
                detail::benchmark_kinds_paired_gbps(
                    p0, p1,
                    static_cast<const uint4*>(d_flush.ptr),
                    flush_vecs,
                    static_cast<uint32_t*>(d_sink.ptr),
                    cfg.bw_bench_warmup,
                    cfg.bw_bench_probes,
                    stream,
                    &dummy_a, &dummy_b, &st.mixed_kind_gbps);
                st.same_kind_gbps = st.mixed_kind_gbps;
            }
            st.chosen_kind = BePageKind::AMBIGUOUS;
            const size_t keep_n = (required_weight_slabs > 0u)
                ? std::min(required_weight_slabs, candidates.size())
                : candidates.size();
            kept.assign(candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(keep_n));
            for (size_t k = keep_n; k < candidates.size(); ++k) {
                if (candidates[k]) (void)cudaFree(candidates[k]);
            }
        }

        adopt_cuda_slabs(std::move(kept), st, probe_t0, out_stats);
        return cudaSuccess;
    }

    cudaError_t init_for_weight_bytes(
        size_t                  required_weight_bytes,
        const BePageKindConfig& cfg,
        BePageKindStats*        out_stats = nullptr,
        cudaStream_t            stream    = nullptr)
    {
        const size_t slabs = (required_weight_bytes + kSlabBytes - 1u) / kSlabBytes;
        return init_from_gpu_probe(slabs, cfg, out_stats, stream);
    }

    /* Allocate from single-kind slabs, or track a clean cudaMalloc fallback if larger than any extent. */
    void* alloc_aligned_or_fallback(size_t size, size_t align = 256u) {
        if (void* p = alloc_aligned(size, align)) return p;
        if (size == 0u) return nullptr;
        void* fb = nullptr;
        if (cudaMalloc(&fb, size) != cudaSuccess || !fb) {
            (void)cudaGetLastError();
            return nullptr;
        }
        fallback_allocs_.push_back(fb);
        fallback_bytes_ += size;
        return fb;
    }
#endif /* BE_PK_HAS_CUDA */

    /*
     * Allocate `size` bytes aligned to `align` strictly from retained single-kind 2 MiB slabs.
     * Returns `nullptr` if no retained slab / coalesced extent has sufficient space.
     */
    void* alloc_aligned(size_t size, size_t align = 256u) {
        if (size == 0u || extents_.empty()) return nullptr;
        if (align == 0u) align = 1u;

        /* Fast path: try active extent first, then scan remaining extents */
        const size_t n = extents_.size();
        for (size_t step = 0; step < n; ++step) {
            const size_t idx = (active_extent_ + step) % n;
            Extent& ex = extents_[idx];
            const uintptr_t base_addr = reinterpret_cast<uintptr_t>(ex.base);
            const uintptr_t cur_addr  = base_addr + ex.used;
            const uintptr_t al_addr   = detail::align_up_addr(cur_addr, align);
            const size_t    new_used  = static_cast<size_t>(al_addr - base_addr) + size;
            if (new_used <= ex.capacity) {
                const size_t delta = new_used - ex.used;
                ex.used = new_used;
                total_used_ += delta;
                active_extent_ = idx;
                return reinterpret_cast<void*>(al_addr);
            }
        }
        return nullptr;
    }

    /* Reset bump cursors without releasing underlying slabs. */
    void reset() {
        for (auto& ex : extents_) ex.used = 0u;
        active_extent_ = 0u;
        total_used_    = 0u;
    }

    void release() {
#if BE_PK_HAS_CUDA
        if (owns_cuda_memory_) {
            for (void* p : owned_slabs_) {
                if (p) (void)cudaFree(p);
            }
        }
        for (void* p : fallback_allocs_) {
            if (p) (void)cudaFree(p);
        }
#endif
        owned_slabs_.clear();
        fallback_allocs_.clear();
        extents_.clear();
        owns_cuda_memory_ = false;
        active_extent_    = 0u;
        total_capacity_   = 0u;
        total_used_       = 0u;
        fallback_bytes_   = 0u;
    }

    size_t                 slab_count()               const { return owned_slabs_.size(); }
    size_t                 extent_count()             const { return extents_.size(); }
    size_t                 total_capacity_bytes()     const { return total_capacity_; }
    size_t                 total_used_bytes()         const { return total_used_; }
    size_t                 fallback_bytes()           const { return fallback_bytes_; }
    const BePageKindStats& stats()                    const { return stats_; }

    size_t largest_contiguous_bytes() const {
        size_t best = 0u;
        for (const auto& ex : extents_) {
            if (ex.capacity > best) best = ex.capacity;
        }
        return best;
    }

    void* slab_ptr(size_t index) const {
        return (index < owned_slabs_.size()) ? owned_slabs_[index] : nullptr;
    }

private:
    void rebuild_extents() {
        extents_.clear();
        active_extent_  = 0u;
        total_capacity_ = 0u;
        total_used_     = 0u;
        if (owned_slabs_.empty()) return;

        std::vector<uintptr_t> addrs;
        addrs.reserve(owned_slabs_.size());
        for (void* p : owned_slabs_) {
            if (p) addrs.push_back(reinterpret_cast<uintptr_t>(p));
        }
        if (addrs.empty()) return;
        std::sort(addrs.begin(), addrs.end());

        /* Coalesce virtually contiguous 2 MiB slabs into multi-MiB extents */
        Extent cur{};
        cur.base     = reinterpret_cast<void*>(addrs[0]);
        cur.capacity = slab_bytes_;
        cur.used     = 0u;
        for (size_t i = 1u; i < addrs.size(); ++i) {
            const uintptr_t expected = reinterpret_cast<uintptr_t>(cur.base) + cur.capacity;
            if (addrs[i] == expected) {
                cur.capacity += slab_bytes_;
            } else {
                total_capacity_ += cur.capacity;
                extents_.push_back(cur);
                cur.base     = reinterpret_cast<void*>(addrs[i]);
                cur.capacity = slab_bytes_;
                cur.used     = 0u;
            }
        }
        total_capacity_ += cur.capacity;
        extents_.push_back(cur);
    }

#if BE_PK_HAS_CUDA
    void adopt_cuda_slabs(
        std::vector<void*>&&                       kept,
        BePageKindStats&                           st,
        std::chrono::steady_clock::time_point      probe_t0,
        BePageKindStats*                           out_stats)
    {
        const auto probe_t1 = std::chrono::steady_clock::now();
        st.retained_slabs   = kept.size();
        st.probe_ms         = std::chrono::duration<double, std::milli>(probe_t1 - probe_t0).count();
        owned_slabs_        = std::move(kept);
        slab_bytes_         = kSlabBytes;
        owns_cuda_memory_   = true;
        stats_              = st;
        rebuild_extents();
        if (out_stats) *out_stats = stats_;
    }
#endif

    std::vector<void*> owned_slabs_;
    std::vector<void*> fallback_allocs_;
    std::vector<Extent> extents_;
    size_t          slab_bytes_       = kSlabBytes;
    bool            owns_cuda_memory_ = false;
    size_t          active_extent_    = 0u;
    size_t          total_capacity_   = 0u;
    size_t          total_used_       = 0u;
    size_t          fallback_bytes_   = 0u;
    BePageKindStats stats_{};
};

} // namespace bloodengine::spark::page_kinds
