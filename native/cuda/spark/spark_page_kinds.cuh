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
 *      - Launches concurrent multi-CTA streaming waves (half CTAs on `p_i`, half CTAs on `p_j`
 *        interleaved in lockstep) with 4x-unrolled non-volatile
 *        `ld.global.nc.L1::no_allocate.v4.u32` (0 spills, 0 stack frame) across disjoint
 *        1 MiB halves in a stratified randomized pair order (guaranteed L2-cold, immune to
 *        SM DVFS ramp via `%globaltimer` ns measurement).
 *      - Streaming bandwidth benchmark kernel uses non-volatile
 *        `ld.global.nc.L1::no_allocate.v4.u32` (0 spills, 0 stack frame).
 *   B. Robust Top-2 SVD + Marchenko-Pastur Noise Gate + Trimmed 2-Component EM
 *      (`BePageKindClassifier`):
 *      - Applies 2-pass median polish and MAD winsorization (`|x - med| > 4.5 * MAD` on
 *        entries and upper-tail row/col RMS norms) before double-centered SVD so extreme
 *        4 KiB-fragmented outlier slabs or preemption spikes cannot hijack singular vectors.
 *      - Extracts top-2 singular triplets `(u_1, sigma_1, v_1)` and `(u_2, sigma_2, v_2)`
 *        via deterministic FP64 power iteration with explicit Gram-Schmidt deflation.
 *      - Applies the Marchenko-Pastur upper-edge random-matrix test: falls back cleanly
 *        as uniform-channel on non-dual-rank hardware (HBM3e, GDDR7, single-rank).
 *      - Runs deterministic homoscedastic 2-component 1D Gaussian EM initialized at the
 *        20th/80th percentiles on trimmed inliers ("TwoHumps") and selects whichever valid
 *        singular mode yields higher robust Ashman's D separation.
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
static constexpr size_t   kL2FlushBytes             = 128u * 1024u * 1024u;      /* 128 MiB > 5x GB10 24 MiB L2 */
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
    uint32_t probe_batch_targets     = 64u;     /* Nominal target window */
    uint32_t probe_passes            = 3u;      /* Independent shuffled L2-cold passes (median if >= 3) */
    double   mp_safety               = 1.25;    /* Marchenko-Pastur upper-edge safety factor */
    double   mad_clip_factor         = 4.5;     /* MAD winsorization gate for outliers before SVD/EM */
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
    double     sigma_2            = 0.0;
    double     sigma_noise        = 0.0;
    double     sigma_noise_2      = 0.0;
    double     mp_ratio_1         = 0.0;
    double     mp_ratio_2         = 0.0;
    double     two_humps_sep      = 0.0;
    double     sep_1              = 0.0;
    double     sep_2              = 0.0;
    double     v_p10              = 0.0;
    double     v_p50              = 0.0;
    double     v_p90              = 0.0;
    uint32_t   selected_mode      = 0u;
    size_t     clipped_entries    = 0u;
    size_t     clipped_rows       = 0u;
    size_t     clipped_cols       = 0u;
    double     kind_a_gbps        = 0.0;
    double     kind_b_gbps        = 0.0;
    double     unsorted_gbps      = 0.0;
    double     slow_kind_gbps     = 0.0;
    size_t     fast_slab_count    = 0u;
    size_t     slow_slab_count    = 0u;
    double     fast_tlb_us        = 0.0;
    double     slow_tlb_us        = 0.0;
    BePageKind chosen_kind        = BePageKind::AMBIGUOUS;
    bool       dual_rank_detected = false;
    bool       page_sort_applied  = false;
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

inline double quantile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1u) return sorted[0];
    if (q <= 0.0) return sorted.front();
    if (q >= 1.0) return sorted.back();
    const double pos = q * static_cast<double>(sorted.size() - 1u);
    const size_t lo  = static_cast<size_t>(pos);
    const size_t hi  = std::min(sorted.size() - 1u, lo + 1u);
    const double t   = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

inline void median_and_mad(const std::vector<double>& vals, double* out_med, double* out_mad) {
    if (vals.empty()) {
        if (out_med) *out_med = 0.0;
        if (out_mad) *out_mad = 0.0;
        return;
    }
    std::vector<double> s = vals;
    std::sort(s.begin(), s.end());
    const size_t n = s.size();
    const double med = ((n & 1u) != 0u) ? s[n / 2u] : 0.5 * (s[n / 2u - 1u] + s[n / 2u]);
    std::vector<double> dev(n);
    for (size_t i = 0; i < n; ++i) dev[i] = std::fabs(vals[i] - med);
    std::sort(dev.begin(), dev.end());
    const double mad = ((n & 1u) != 0u) ? dev[n / 2u] : 0.5 * (dev[n / 2u - 1u] + dev[n / 2u]);
    if (out_med) *out_med = med;
    if (out_mad) *out_mad = mad;
}

inline uint64_t splitmix64_step(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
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
 * Component B: Robust Top-2 SVD + Marchenko-Pastur Noise Gate + Trimmed 2-Component EM
 * ============================================================================ */

struct BePageKindClassification {
    bool                    dual_rank_detected = false;
    bool                    mp_passed          = false;
    bool                    mp_passed_1        = false;
    bool                    mp_passed_2        = false;
    bool                    two_humps_passed   = false;
    bool                    budget_satisfied   = false;
    uint32_t                selected_mode      = 0u;     /* 0 = none, 1 = mode 1, 2 = mode 2 */
    double                  sigma_1            = 0.0;
    double                  sigma_2            = 0.0;
    double                  selected_sigma     = 0.0;
    double                  sigma_noise        = 0.0;
    double                  sigma_noise_2      = 0.0;
    double                  mp_edge            = 0.0;
    double                  mp_edge_2          = 0.0;
    double                  mp_ratio           = 0.0;
    double                  mp_ratio_1         = 0.0;
    double                  mp_ratio_2         = 0.0;
    double                  two_humps_sep      = 0.0;
    double                  sep_1              = 0.0;
    double                  sep_2              = 0.0;
    double                  v_p10              = 0.0;
    double                  v_p50              = 0.0;
    double                  v_p90              = 0.0;
    double                  mu_a               = 0.0;
    double                  mu_b               = 0.0;
    double                  var_shared         = 0.0;
    double                  pi_a               = 0.5;
    double                  pi_b               = 0.5;
    double                  entry_clip_cap     = 0.0;
    size_t                  clipped_entries    = 0u;
    size_t                  clipped_rows       = 0u;
    size_t                  clipped_cols       = 0u;
    size_t                  kind_a_count       = 0;
    size_t                  kind_b_count       = 0;
    size_t                  ambig_count        = 0;
    BePageKind              dominant_kind      = BePageKind::AMBIGUOUS;
    std::vector<double>     anchor_u;          /* Length M: selected mode left singular vector */
    std::vector<double>     anchor_row_mean;   /* Length M: robust row baseline for projection */
    double                  grand_mean         = 0.0;
    std::vector<double>     target_scores;     /* Length N: sqrt(N) * selected right singular vector */
    std::vector<BePageKind> labels;            /* Length N: per-target page kind */
};

class BePageKindClassifier {
private:
    struct ModeEval1D {
        bool                    em_ok            = false;
        bool                    two_humps_passed = false;
        bool                    budget_satisfied = false;
        double                  two_humps_sep    = 0.0;
        double                  mu_a             = 0.0;
        double                  mu_b             = 0.0;
        double                  var_shared       = 0.0;
        double                  pi_a             = 0.5;
        double                  pi_b             = 0.5;
        double                  v_p10            = 0.0;
        double                  v_p50            = 0.0;
        double                  v_p90            = 0.0;
        size_t                  kind_a_count     = 0u;
        size_t                  kind_b_count     = 0u;
        size_t                  ambig_count      = 0u;
        BePageKind              dominant_kind    = BePageKind::AMBIGUOUS;
        std::vector<double>     scores;
        std::vector<BePageKind> labels;
    };

    static bool extract_svd_triplet(
        const std::vector<double>& C,
        size_t                     M,
        size_t                     N,
        uint32_t                   max_iters,
        const std::vector<double>* orth_u,
        const std::vector<double>* orth_v,
        std::vector<double>*       out_u,
        double*                    out_sigma,
        std::vector<double>*       out_v)
    {
        out_u->assign(M, 0.0);
        out_v->assign(N, 0.0);
        *out_sigma = 0.0;

        /* Pick max-norm row of C (after optional orthogonalization against orth_v) */
        size_t best_row = 0u;
        double best_row_norm_sq = -1.0;
        std::vector<double> v(N, 0.0);

        for (size_t i = 0; i < M; ++i) {
            const double* row = C.data() + i * N;
            double sq = 0.0;
            if (orth_v && orth_v->size() == N) {
                double dot = 0.0;
                for (size_t j = 0; j < N; ++j) dot += row[j] * (*orth_v)[j];
                for (size_t j = 0; j < N; ++j) {
                    const double d = row[j] - dot * (*orth_v)[j];
                    sq += d * d;
                }
            } else {
                for (size_t j = 0; j < N; ++j) sq += row[j] * row[j];
            }
            if (sq > best_row_norm_sq) {
                best_row_norm_sq = sq;
                best_row = i;
            }
        }

        if (best_row_norm_sq <= 1e-30) {
            return false;
        }

        {
            const double* row = C.data() + best_row * N;
            double dot = 0.0;
            if (orth_v && orth_v->size() == N) {
                for (size_t j = 0; j < N; ++j) dot += row[j] * (*orth_v)[j];
            }
            double nrm_sq = 0.0;
            for (size_t j = 0; j < N; ++j) {
                const double val = (orth_v && orth_v->size() == N)
                                       ? (row[j] - dot * (*orth_v)[j])
                                       : row[j];
                v[j] = val;
                nrm_sq += val * val;
            }
            if (nrm_sq <= 1e-30) return false;
            const double inv_nrm = 1.0 / std::sqrt(nrm_sq);
            for (size_t j = 0; j < N; ++j) v[j] *= inv_nrm;
        }

        std::vector<double> u(M, 0.0);
        std::vector<double> v_next(N, 0.0);
        double sigma = 0.0;

        for (uint32_t iter = 0; iter < max_iters; ++iter) {
            /* u = C * v */
            for (size_t i = 0; i < M; ++i) {
                const double* row = C.data() + i * N;
                double dot = 0.0;
                for (size_t j = 0; j < N; ++j) dot += row[j] * v[j];
                u[i] = dot;
            }
            if (orth_u && orth_u->size() == M) {
                double proj = 0.0;
                for (size_t i = 0; i < M; ++i) proj += u[i] * (*orth_u)[i];
                for (size_t i = 0; i < M; ++i) u[i] -= proj * (*orth_u)[i];
            }
            double u_norm_sq = 0.0;
            for (size_t i = 0; i < M; ++i) u_norm_sq += u[i] * u[i];
            if (u_norm_sq <= 1e-30) {
                sigma = 0.0;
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
            if (orth_v && orth_v->size() == N) {
                double proj = 0.0;
                for (size_t j = 0; j < N; ++j) proj += v_next[j] * (*orth_v)[j];
                for (size_t j = 0; j < N; ++j) v_next[j] -= proj * (*orth_v)[j];
            }
            double v_norm_sq = 0.0;
            for (size_t j = 0; j < N; ++j) v_norm_sq += v_next[j] * v_next[j];
            if (v_norm_sq <= 1e-30) {
                sigma = 0.0;
                break;
            }
            sigma = std::sqrt(v_norm_sq);
            const double inv_v = 1.0 / sigma;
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

        if (sigma <= 1e-30) return false;

        /* Canonical sign convention: largest-magnitude entry of v is positive */
        size_t max_abs_j = 0u;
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

        *out_u     = std::move(u);
        *out_v     = std::move(v);
        *out_sigma = sigma;
        return true;
    }

    static ModeEval1D evaluate_mode_1d(
        const std::vector<double>& v,
        size_t                     required_weight_slabs,
        const BePageKindConfig&    cfg)
    {
        ModeEval1D ev{};
        const size_t N = v.size();
        ev.labels.assign(N, BePageKind::AMBIGUOUS);
        ev.ambig_count = N;
        if (N < 4u) return ev;

        const double scale_n = std::sqrt(static_cast<double>(N));
        ev.scores.resize(N);
        for (size_t j = 0; j < N; ++j) ev.scores[j] = v[j] * scale_n;

        std::vector<double> sorted_all = ev.scores;
        std::sort(sorted_all.begin(), sorted_all.end());
        ev.v_p10 = detail::quantile_sorted(sorted_all, 0.10);
        ev.v_p50 = detail::quantile_sorted(sorted_all, 0.50);
        ev.v_p90 = detail::quantile_sorted(sorted_all, 0.90);

        /* Identify trimmed inliers via MAD gate so heavy-tailed outlier slabs cannot collapse EM */
        double med_x = 0.0;
        double mad_x = 0.0;
        detail::median_and_mad(ev.scores, &med_x, &mad_x);
        const double mad_k   = (cfg.mad_clip_factor > 0.0) ? cfg.mad_clip_factor : 4.5;
        const double sigma_x = 1.482602218505602 * mad_x;
        const double gate_x  = mad_k * sigma_x;

        std::vector<uint8_t> is_inlier(N, 1u);
        std::vector<double>  inliers;
        inliers.reserve(N);
        for (size_t j = 0; j < N; ++j) {
            const bool keep = (gate_x <= 1e-12) || (std::fabs(ev.scores[j] - med_x) <= gate_x);
            is_inlier[j] = keep ? 1u : 0u;
            if (keep) inliers.push_back(ev.scores[j]);
        }
        if (inliers.size() < 4u) {
            inliers = ev.scores;
            std::fill(is_inlier.begin(), is_inlier.end(), 1u);
        }

        const size_t n_in = inliers.size();
        std::vector<double> sorted_in = inliers;
        std::sort(sorted_in.begin(), sorted_in.end());

        /* Initialize 1D EM at 20th/80th percentiles of trimmed distribution (never min/max) */
        double mu0 = detail::quantile_sorted(sorted_in, 0.20);
        double mu1 = detail::quantile_sorted(sorted_in, 0.80);
        if (mu1 - mu0 <= 1e-9) {
            return ev;
        }

        double mean_in = 0.0;
        for (double x : inliers) mean_in += x;
        mean_in /= static_cast<double>(n_in);

        double var_in = 0.0;
        for (double x : inliers) {
            const double d = x - mean_in;
            var_in += d * d;
        }
        var_in /= static_cast<double>(n_in);

        const double var_floor = std::max(1.0e-4 * var_in, 1.0e-9);
        double var_c = std::max(0.25 * var_in, var_floor);
        double pi0   = 0.5;
        double pi1   = 0.5;
        std::vector<double> r1_in(n_in, 0.5);

        const double min_cluster_n = std::max(1.0, 0.05 * static_cast<double>(n_in));
        const uint32_t max_em = (cfg.em_max_iters > 0u) ? cfg.em_max_iters : 100u;
        bool em_ok = true;

        for (uint32_t it = 0; it < max_em; ++it) {
            const double log_p0 = std::log(std::max(pi0, 1.0e-12));
            const double log_p1 = std::log(std::max(pi1, 1.0e-12));
            const double inv_2v = 0.5 / var_c;

            double n0 = 0.0;
            double n1 = 0.0;
            for (size_t k = 0; k < n_in; ++k) {
                const double xk  = inliers[k];
                const double d0  = xk - mu0;
                const double d1  = xk - mu1;
                const double ll0 = log_p0 - d0 * d0 * inv_2v;
                const double ll1 = log_p1 - d1 * d1 * inv_2v;
                const double m   = (ll0 > ll1) ? ll0 : ll1;
                const double w0  = std::exp(ll0 - m);
                const double w1  = std::exp(ll1 - m);
                const double p   = w1 / (w0 + w1);
                r1_in[k] = p;
                n0 += (1.0 - p);
                n1 += p;
            }

            if (n0 < min_cluster_n || n1 < min_cluster_n) {
                em_ok = false;
                break;
            }

            const double pi0_n = n0 / static_cast<double>(n_in);
            const double pi1_n = n1 / static_cast<double>(n_in);
            double sum0 = 0.0;
            double sum1 = 0.0;
            for (size_t k = 0; k < n_in; ++k) {
                const double xk = inliers[k];
                sum0 += (1.0 - r1_in[k]) * xk;
                sum1 += r1_in[k] * xk;
            }
            const double mu0_n = sum0 / n0;
            const double mu1_n = sum1 / n1;

            double ss = 0.0;
            for (size_t k = 0; k < n_in; ++k) {
                const double xk = inliers[k];
                const double d0 = xk - mu0_n;
                const double d1 = xk - mu1_n;
                ss += (1.0 - r1_in[k]) * d0 * d0 + r1_in[k] * d1 * d1;
            }
            const double var_n = std::max(ss / static_cast<double>(n_in), var_floor);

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
                for (size_t k = 0; k < n_in; ++k) r1_in[k] = 1.0 - r1_in[k];
            }
            if (delta < 1.0e-10) break;
        }

        if (!em_ok || var_c <= 0.0) {
            return ev;
        }

        /* Robust trimmed Ashman's D: |mu1 - mu0| / sqrt(var_c) */
        ev.em_ok            = true;
        ev.mu_a             = mu0;
        ev.mu_b             = mu1;
        ev.var_shared       = var_c;
        ev.pi_a             = pi0;
        ev.pi_b             = pi1;
        ev.two_humps_sep    = std::fabs(mu1 - mu0) / std::sqrt(var_c);
        ev.two_humps_passed = (ev.two_humps_sep >= cfg.two_humps_min_sep);

        const double mid       = 0.5 * (mu0 + mu1);
        const double half_band = cfg.valley_margin * std::fabs(mu1 - mu0);
        const double log_p0    = std::log(std::max(pi0, 1.0e-12));
        const double log_p1    = std::log(std::max(pi1, 1.0e-12));
        const double inv_2v    = 0.5 / var_c;

        size_t count_a = 0;
        size_t count_b = 0;
        size_t count_u = 0;
        for (size_t j = 0; j < N; ++j) {
            const double xj = ev.scores[j];
            if (!is_inlier[j] || std::fabs(xj - mid) < half_band) {
                ev.labels[j] = BePageKind::AMBIGUOUS;
                ++count_u;
                continue;
            }
            const double d0  = xj - mu0;
            const double d1  = xj - mu1;
            const double ll0 = log_p0 - d0 * d0 * inv_2v;
            const double ll1 = log_p1 - d1 * d1 * inv_2v;
            const double m   = (ll0 > ll1) ? ll0 : ll1;
            const double w0  = std::exp(ll0 - m);
            const double w1  = std::exp(ll1 - m);
            const double p1  = w1 / (w0 + w1);
            const double p0  = 1.0 - p1;
            if (p0 >= cfg.posterior_threshold) {
                ev.labels[j] = BePageKind::KIND_A;
                ++count_a;
            } else if (p1 >= cfg.posterior_threshold) {
                ev.labels[j] = BePageKind::KIND_B;
                ++count_b;
            } else {
                ev.labels[j] = BePageKind::AMBIGUOUS;
                ++count_u;
            }
        }

        ev.kind_a_count = count_a;
        ev.kind_b_count = count_b;
        ev.ambig_count  = count_u;
        const size_t max_kind = std::max(count_a, count_b);
        ev.budget_satisfied   = (max_kind >= required_weight_slabs) && (max_kind > 0u);
        ev.dominant_kind      = (count_a >= count_b) ? BePageKind::KIND_A : BePageKind::KIND_B;
        return ev;
    }

public:
    /*
     * Classify an M x N row-major pairwise latency matrix `lat_mxn`.
     *   - Performs 2-pass median polish to remove additive per-anchor / per-target offsets
     *     without contamination from extreme outlier slabs.
     *   - Winsorizes extreme outlier entries and upper-tail row/col RMS norms via MAD gate
     *     (`|x - med| > 4.5 * MAD`) prior to double-centered SVD.
     *   - Extracts top-2 singular triplets `(u_1, sigma_1, v_1)` and `(u_2, sigma_2, v_2)`
     *     via deterministic FP64 power iteration with Gram-Schmidt deflation.
     *   - Tests Marchenko-Pastur upper edge and trimmed 20th/80th-percentile EM ("TwoHumps")
     *     on both singular modes and picks the valid mode with higher Ashman's D separation.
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

        /* 1. Validate finiteness & copy raw matrix */
        std::vector<double> R(M * N, 0.0);
        for (size_t idx = 0; idx < M * N; ++idx) {
            if (!std::isfinite(lat_mxn[idx])) {
                out.ambig_count = N;
                return out;
            }
            R[idx] = lat_mxn[idx];
        }

        /* 2. 2-pass Tukey median polish to remove row/col additive offsets robustly */
        std::vector<double> row_off(M, 0.0);
        std::vector<double> col_off(N, 0.0);
        std::vector<double> scratch_row(N, 0.0);
        std::vector<double> scratch_col(M, 0.0);

        for (int polish = 0; polish < 2; ++polish) {
            for (size_t i = 0; i < M; ++i) {
                const double* src = R.data() + i * N;
                for (size_t j = 0; j < N; ++j) scratch_row[j] = src[j];
                const double rm = detail::median_of_vector(scratch_row);
                row_off[i] += rm;
                double* dst = R.data() + i * N;
                for (size_t j = 0; j < N; ++j) dst[j] -= rm;
            }
            for (size_t j = 0; j < N; ++j) {
                for (size_t i = 0; i < M; ++i) scratch_col[i] = R[i * N + j];
                const double cm = detail::median_of_vector(scratch_col);
                col_off[j] += cm;
                for (size_t i = 0; i < M; ++i) R[i * N + j] -= cm;
            }
        }

        /* 3. MAD Winsorization on residual entries and upper-tail row/col RMS norms */
        const double mad_k = (cfg.mad_clip_factor > 0.0) ? cfg.mad_clip_factor : 4.5;
        double med_r = 0.0;
        double mad_r = 0.0;
        detail::median_and_mad(R, &med_r, &mad_r);

        if (mad_r > 1e-12) {
            const double entry_cap = mad_k * mad_r;
            out.entry_clip_cap = entry_cap;
            const double lo_cap = med_r - entry_cap;
            const double hi_cap = med_r + entry_cap;
            for (size_t idx = 0; idx < M * N; ++idx) {
                if (R[idx] > hi_cap) {
                    R[idx] = hi_cap;
                    ++out.clipped_entries;
                } else if (R[idx] < lo_cap) {
                    R[idx] = lo_cap;
                    ++out.clipped_entries;
                }
            }
        }

        /* Upper-tail column RMS winsorization (prevents 4 KiB-fragmented target slabs hijacking SVD) */
        {
            std::vector<double> col_rms(N, 0.0);
            const double inv_m = 1.0 / static_cast<double>(M);
            for (size_t j = 0; j < N; ++j) {
                double sq = 0.0;
                for (size_t i = 0; i < M; ++i) {
                    const double val = R[i * N + j];
                    sq += val * val;
                }
                col_rms[j] = std::sqrt(sq * inv_m);
            }
            double med_c = 0.0;
            double mad_c = 0.0;
            detail::median_and_mad(col_rms, &med_c, &mad_c);
            const double scale_c = std::max(mad_c, 0.15 * med_c);
            if (scale_c > 1e-12) {
                const double hi_c = med_c + mad_k * scale_c;
                for (size_t j = 0; j < N; ++j) {
                    if (col_rms[j] > hi_c) {
                        const double f = hi_c / col_rms[j];
                        for (size_t i = 0; i < M; ++i) R[i * N + j] *= f;
                        ++out.clipped_cols;
                    }
                }
            }
        }

        /* Upper-tail row RMS winsorization (prevents 4 KiB-fragmented anchor slabs hijacking SVD) */
        {
            std::vector<double> row_rms(M, 0.0);
            const double inv_n = 1.0 / static_cast<double>(N);
            for (size_t i = 0; i < M; ++i) {
                const double* row = R.data() + i * N;
                double sq = 0.0;
                for (size_t j = 0; j < N; ++j) sq += row[j] * row[j];
                row_rms[i] = std::sqrt(sq * inv_n);
            }
            double med_row = 0.0;
            double mad_row = 0.0;
            detail::median_and_mad(row_rms, &med_row, &mad_row);
            const double scale_r = std::max(mad_row, 0.15 * med_row);
            if (scale_r > 1e-12) {
                const double hi_r = med_row + mad_k * scale_r;
                for (size_t i = 0; i < M; ++i) {
                    if (row_rms[i] > hi_r) {
                        const double f = hi_r / row_rms[i];
                        double* row = R.data() + i * N;
                        for (size_t j = 0; j < N; ++j) row[j] *= f;
                        ++out.clipped_rows;
                    }
                }
            }
        }

        /* 4. Exact double-centering of winsorized residual matrix C = H_M * R * H_N */
        std::vector<double> w_row_mean(M, 0.0);
        std::vector<double> w_col_mean(N, 0.0);
        double w_grand = 0.0;
        for (size_t i = 0; i < M; ++i) {
            const double* row = R.data() + i * N;
            double rs = 0.0;
            for (size_t j = 0; j < N; ++j) {
                rs += row[j];
                w_col_mean[j] += row[j];
            }
            w_row_mean[i] = rs / static_cast<double>(N);
            w_grand += rs;
        }
        const double inv_m = 1.0 / static_cast<double>(M);
        for (size_t j = 0; j < N; ++j) w_col_mean[j] *= inv_m;
        w_grand /= static_cast<double>(M * N);

        out.anchor_row_mean.resize(M);
        for (size_t i = 0; i < M; ++i) {
            out.anchor_row_mean[i] = row_off[i] + w_row_mean[i];
        }
        out.grand_mean = w_grand;

        std::vector<double> C(M * N, 0.0);
        double frob_sq = 0.0;
        for (size_t i = 0; i < M; ++i) {
            const double* src = R.data() + i * N;
            double*       dst = C.data() + i * N;
            const double  rm  = w_row_mean[i];
            for (size_t j = 0; j < N; ++j) {
                const double c = src[j] - rm - w_col_mean[j] + w_grand;
                dst[j] = c;
                frob_sq += c * c;
            }
        }

        if (frob_sq <= 1e-30) {
            out.ambig_count = N;
            return out;
        }

        /* 5. Extract top-2 singular triplets via deflated FP64 power iteration */
        const uint32_t max_svd = (cfg.svd_max_iters > 0u) ? cfg.svd_max_iters : 200u;
        std::vector<double> u1, v1, u2, v2;
        double sigma_1 = 0.0;
        double sigma_2 = 0.0;

        const bool ok1 = extract_svd_triplet(
            C, M, N, max_svd, nullptr, nullptr, &u1, &sigma_1, &v1);
        if (!ok1 || sigma_1 <= 1e-30) {
            out.ambig_count = N;
            return out;
        }

        std::vector<double> C2(M * N, 0.0);
        for (size_t i = 0; i < M; ++i) {
            const double s_ui = sigma_1 * u1[i];
            const double* src = C.data() + i * N;
            double*       dst = C2.data() + i * N;
            for (size_t j = 0; j < N; ++j) {
                dst[j] = src[j] - s_ui * v1[j];
            }
        }
        const bool ok2 = extract_svd_triplet(
            C2, M, N, max_svd, &u1, &v1, &u2, &sigma_2, &v2);

        out.sigma_1 = sigma_1;
        out.sigma_2 = ok2 ? sigma_2 : 0.0;

        /* 6. Marchenko-Pastur random-matrix upper-edge tests for Mode 1 and Mode 2 */
        const double mp_sqrt_sum = std::sqrt(static_cast<double>(M)) +
                                   std::sqrt(static_cast<double>(N));

        const double res_sq_1 = std::max(0.0, frob_sq - sigma_1 * sigma_1);
        const double dof_1 = static_cast<double>(
            (M > 2u && N > 2u) ? ((M - 2u) * (N - 2u)) : 1u);
        const double sigma_noise_1 = std::sqrt(res_sq_1 / dof_1);
        const double mp_edge_1     = sigma_noise_1 * mp_sqrt_sum;

        out.sigma_noise = sigma_noise_1;
        out.mp_edge     = mp_edge_1;
        if (mp_edge_1 <= 1e-15 * sigma_1) {
            out.mp_ratio_1  = 1.0e6;
            out.mp_passed_1 = true;
        } else {
            out.mp_ratio_1  = sigma_1 / mp_edge_1;
            out.mp_passed_1 = (sigma_1 > cfg.mp_safety * mp_edge_1);
        }

        if (ok2 && sigma_2 > 1e-30) {
            const double res_sq_2 = std::max(0.0, frob_sq - sigma_1 * sigma_1 - sigma_2 * sigma_2);
            const double dof_2 = static_cast<double>(
                (M > 3u && N > 3u) ? ((M - 3u) * (N - 3u)) : 1u);
            const double sigma_noise_2 = std::sqrt(res_sq_2 / dof_2);
            const double mp_edge_2     = sigma_noise_2 * mp_sqrt_sum;
            out.sigma_noise_2 = sigma_noise_2;
            out.mp_edge_2     = mp_edge_2;
            if (mp_edge_2 <= 1e-15 * sigma_2) {
                out.mp_ratio_2  = 1.0e6;
                out.mp_passed_2 = true;
            } else {
                out.mp_ratio_2  = sigma_2 / mp_edge_2;
                out.mp_passed_2 = (sigma_2 > cfg.mp_safety * mp_edge_2);
            }
        }

        /* 7. Evaluate trimmed 1D Gaussian EM on both Mode 1 and Mode 2 */
        const ModeEval1D ev1 = evaluate_mode_1d(v1, required_weight_slabs, cfg);
        const ModeEval1D ev2 = (ok2 && sigma_2 > 1e-30)
                                   ? evaluate_mode_1d(v2, required_weight_slabs, cfg)
                                   : ModeEval1D{};

        out.sep_1 = ev1.two_humps_sep;
        out.sep_2 = ev2.two_humps_sep;

        const bool valid_1 = out.mp_passed_1 && ev1.em_ok && ev1.two_humps_passed && ev1.budget_satisfied;
        const bool valid_2 = out.mp_passed_2 && ev2.em_ok && ev2.two_humps_passed && ev2.budget_satisfied;

        uint32_t chosen_mode = 0u;
        if (valid_1 && valid_2) {
            chosen_mode = (ev2.two_humps_sep > ev1.two_humps_sep) ? 2u : 1u;
        } else if (valid_1) {
            chosen_mode = 1u;
        } else if (valid_2) {
            chosen_mode = 2u;
        }

        /* Diagnostic display mode when neither mode passes all gates */
        uint32_t report_mode = chosen_mode;
        if (report_mode == 0u) {
            if (out.mp_passed_2 && (!out.mp_passed_1 || ev2.two_humps_sep > ev1.two_humps_sep)) {
                report_mode = 2u;
            } else {
                report_mode = 1u;
            }
        }

        const ModeEval1D& ev_rep = (report_mode == 2u) ? ev2 : ev1;
        out.selected_mode      = chosen_mode;
        out.selected_sigma     = (report_mode == 2u) ? sigma_2 : sigma_1;
        out.anchor_u           = (report_mode == 2u) ? u2 : u1;
        out.mp_ratio           = (report_mode == 2u) ? out.mp_ratio_2 : out.mp_ratio_1;
        out.mp_passed          = (report_mode == 2u) ? out.mp_passed_2 : out.mp_passed_1;
        out.v_p10              = ev_rep.v_p10;
        out.v_p50              = ev_rep.v_p50;
        out.v_p90              = ev_rep.v_p90;
        out.two_humps_sep      = ev_rep.two_humps_sep;
        out.two_humps_passed   = ev_rep.two_humps_passed;
        out.budget_satisfied   = ev_rep.budget_satisfied;
        out.mu_a               = ev_rep.mu_a;
        out.mu_b               = ev_rep.mu_b;
        out.var_shared         = ev_rep.var_shared;
        out.pi_a               = ev_rep.pi_a;
        out.pi_b               = ev_rep.pi_b;
        out.target_scores      = ev_rep.scores;

        if (chosen_mode != 0u) {
            out.kind_a_count       = ev_rep.kind_a_count;
            out.kind_b_count       = ev_rep.kind_b_count;
            out.ambig_count        = ev_rep.ambig_count;
            out.dominant_kind      = ev_rep.dominant_kind;
            out.labels             = ev_rep.labels;
            out.dual_rank_detected = true;
        } else {
            out.kind_a_count       = 0u;
            out.kind_b_count       = 0u;
            out.ambig_count        = N;
            out.dominant_kind      = BePageKind::AMBIGUOUS;
            out.labels.assign(N, BePageKind::AMBIGUOUS);
            out.dual_rank_detected = false;
        }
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
            model.selected_sigma <= 1e-30 || model.var_shared <= 0.0 || model.labels.empty()) {
            return BePageKind::AMBIGUOUS;
        }

        std::vector<double> r(M, 0.0);
        for (size_t i = 0; i < M; ++i) {
            if (!std::isfinite(col_latencies_m[i])) return BePageKind::AMBIGUOUS;
            r[i] = col_latencies_m[i] - model.anchor_row_mean[i];
        }

        /* Robust column centering + entrywise clip matching training winsorization */
        const double col_med = detail::median_of_vector(r);
        double col_mean = 0.0;
        for (size_t i = 0; i < M; ++i) {
            double c = r[i] - col_med;
            if (model.entry_clip_cap > 0.0) {
                if (c > model.entry_clip_cap) c = model.entry_clip_cap;
                else if (c < -model.entry_clip_cap) c = -model.entry_clip_cap;
            }
            r[i] = c;
            col_mean += c;
        }
        col_mean /= static_cast<double>(M);

        double proj = 0.0;
        for (size_t i = 0; i < M; ++i) {
            proj += (r[i] - col_mean) * model.anchor_u[i];
        }
        const double scale_n = std::sqrt(static_cast<double>(model.labels.size()));
        const double score   = (proj / model.selected_sigma) * scale_n;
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
 * Component A: CUDA Device Kernels (0 Spills, 0 Stack, Strict PDL, Zero FP16x2)
 * ============================================================================ */

#if BE_PK_HAS_CUDA

static __device__ __forceinline__ void pk_pdl_entry()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

static __device__ __forceinline__ void pk_pdl_tail()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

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

/* Cross-SM synchronized 64-bit nanosecond clock (immune to SM core clock DVFS drift). */
static __device__ __forceinline__ uint64_t pk_read_globaltimer()
{
#if defined(__CUDA_ARCH__)
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ uint64_t pk_read_globaltimer_dep(uint32_t dep)
{
#if defined(__CUDA_ARCH__)
    uint64_t t = 0;
    asm volatile(
        "{\n\t"
        "  .reg .u32 tmp;\n\t"
        "  .reg .pred p;\n\t"
        "  or.b32 tmp, %1, 1;\n\t"
        "  setp.ne.u32 p, tmp, 0;\n\t"
        "  @p mov.u64 %0, %%globaltimer;\n\t"
        "}\n\t"
        : "+l"(t)
        : "r"(dep)
        : "memory");
    return t;
#else
    return static_cast<uint64_t>(dep & 0u);
#endif
}

/* Materialize physical pages for all candidate 2 MiB slabs with deterministic non-zero data. */
static __global__ __launch_bounds__(256, 4) void k_pk_touch_slabs(
    uint4* const* __restrict__ slabs,
    uint32_t num_slabs,
    uint32_t blocks_per_slab)
{
    pk_pdl_entry();
    const uint32_t slab_idx = blockIdx.x / blocks_per_slab;
    const uint32_t sub_idx  = blockIdx.x % blocks_per_slab;
    if (slab_idx < num_slabs) {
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
    pk_pdl_tail();
}

/* Touch a flat device buffer (e.g. 64 MiB L2 flush buffer) to commit physical pages. */
static __global__ __launch_bounds__(256, 4) void k_pk_touch_flat(
    uint4* __restrict__ buf,
    uint32_t num_vecs)
{
    pk_pdl_entry();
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
    pk_pdl_tail();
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
    pk_pdl_entry();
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
    pk_pdl_tail();
}

/*
 * Per-Slab 4 KiB-Strided Dependent-Load TLB / Physical-Page Probe (`k_pk_probe_slabs_tlb_seq_2m`).
 *
 * Launches 1 CTA of 32 threads (lane 0 walks all 512 4 KiB pages of each 2 MiB slab with
 * coprime stride 137 mod 512 using a true data-dependent cache-line offset inside each 4 KiB
 * page). Runs strictly sequentially across slabs (~200 us/slab => ~32 ms for 160 slabs) with
 * zero cross-CTA interference to cleanly separate contiguous fast physical 2 MiB slabs from
 * fragmented/slower UMA slabs on Linux Kernel 7.0 / Driver 580+.
 */
static __global__ __launch_bounds__(32, 1) void k_pk_probe_slabs_tlb_seq_2m(
    const uint4* const* __restrict__ slabs,
    uint32_t num_slabs,
    unsigned long long* __restrict__ out_ns,
    uint32_t* __restrict__ sink)
{
    pk_pdl_entry();
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t total_acc = 0u;
        for (uint32_t s = 0u; s < num_slabs; ++s) {
            const uint4* __restrict__ base = slabs[s];
            uint32_t p = 0u;
            uint32_t acc = 0u;
            const uint64_t t0 = pk_read_globaltimer();
            #pragma unroll 1
            for (uint32_t step = 0u; step < 512u; ++step) {
                p = (p + 137u) & 511u;
                const uint32_t idx = (p << 8u) + (acc & 1u);
                const uint4 v = pk_load_u4_l1_noalloc(base, idx);
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
            const uint64_t t1 = pk_read_globaltimer_dep(acc);
            out_ns[s] = static_cast<unsigned long long>((t1 >= t0) ? (t1 - t0) : 0ull);
            total_acc ^= acc;
        }
        sink[0] = total_acc;
    }
    pk_pdl_tail();
}

/*
 * Cold Concurrent Dual-Slab Streaming Probe (`k_pk_pair_probe_2m`).
 *
 * Launch geometry: grid = even `num_ctas` (single-wave <= SM count, e.g. 32 CTAs on GB10),
 * block = 256 threads (8 warps).
 *   - Even CTAs (`blockIdx.x & 1 == 0`) stream 1 MiB from `p_i + base_a` while odd CTAs
 *     (`blockIdx.x & 1 == 1`) simultaneously stream 1 MiB from `p_j + base_b` in lockstep.
 *   - 4x-unrolled non-volatile `ld.global.nc.L1::no_allocate.v4.u32` (64 B/thread in flight,
 *     16 KiB/CTA, 512 KiB across 32 CTAs) saturates the LPDDR5X controller identically to
 *     decode GEMV so same-rank vs cross-rank channel/turnaround conflict yields high SNR.
 *   - Each CTA measures its exact wall-clock streaming span via `%globaltimer` (ns, immune
 *     to SM DVFS ramp) and accumulates into `out_ns_accum` (0 spills, 0 stack frame).
 */
static __global__ __launch_bounds__(256, 2) void k_pk_pair_probe_2m(
    const uint4* __restrict__ p_i,
    const uint4* __restrict__ p_j,
    uint32_t base_a,
    uint32_t base_b,
    uint32_t vecs_per_side,
    unsigned long long* __restrict__ out_ns_accum,
    uint32_t* __restrict__ sink)
{
    pk_pdl_entry();
    __shared__ uint64_t s_t0;
    __shared__ uint32_t s_warp[8];

    const uint32_t is_b      = blockIdx.x & 1u;
    const uint32_t half_bid  = blockIdx.x >> 1u;
    const uint32_t half_grid = gridDim.x >> 1u;
    if (half_grid > 0u && half_bid < half_grid) {
        const uint4* __restrict__ ptr = (is_b == 0u) ? (p_i + base_a) : (p_j + base_b);
        const uint32_t chunk = vecs_per_side / half_grid;
        const uint32_t start = half_bid * chunk;
        const uint32_t end   = (half_bid + 1u == half_grid) ? vecs_per_side : (start + chunk);

        __syncthreads();
        if (threadIdx.x == 0u) {
            s_t0 = pk_read_globaltimer();
        }
        __syncthreads();

        uint32_t acc0 = 0u;
        uint32_t acc1 = 0u;
        uint32_t acc2 = 0u;
        uint32_t acc3 = 0u;
        uint32_t idx  = start + threadIdx.x;
        for (; idx + 768u < end; idx += 1024u) {
            const uint4 v0 = pk_load_u4_l1_noalloc(ptr, idx);
            const uint4 v1 = pk_load_u4_l1_noalloc(ptr, idx + 256u);
            const uint4 v2 = pk_load_u4_l1_noalloc(ptr, idx + 512u);
            const uint4 v3 = pk_load_u4_l1_noalloc(ptr, idx + 768u);
            acc0 ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
            acc1 ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
            acc2 ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
            acc3 ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
        }
        for (; idx < end; idx += 256u) {
            const uint4 v = pk_load_u4_l1_noalloc(ptr, idx);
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
            const uint32_t b_acc = s_warp[0] ^ s_warp[1] ^ s_warp[2] ^ s_warp[3] ^
                                   s_warp[4] ^ s_warp[5] ^ s_warp[6] ^ s_warp[7];
            const uint64_t t1 = pk_read_globaltimer_dep(b_acc);
            const uint64_t dt = (t1 >= s_t0) ? (t1 - s_t0) : 0ull;
            if (out_ns_accum) {
                atomicAdd(out_ns_accum, static_cast<unsigned long long>(dt));
            }
            sink[blockIdx.x & 63u] = b_acc;
        }
    }
    pk_pdl_tail();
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
    pk_pdl_entry();
    __shared__ uint32_t s_warp[8];
    const uint32_t bid      = blockIdx.x;
    const uint32_t slab_idx = bid % num_slabs;
    const uint32_t sub_idx  = bid / num_slabs;
    if (sub_idx < blocks_per_slab) {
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
    pk_pdl_tail();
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
    uint4*              d_flush,
    uint32_t            flush_vecs,
    uint32_t*           d_sink,
    cudaEvent_t         ev_start,
    cudaEvent_t         ev_stop,
    cudaStream_t        stream)
{
    if (!d_slab_ptrs || num_slabs == 0u) return 0.0;
    if (d_flush && flush_vecs > 0u) {
        /* Write-then-clean-read 128 MiB (>5x L2) guarantees 100% L2 eviction with zero dirty writeback. */
        k_pk_touch_flat<<<256u, 256u, 0, stream>>>(d_flush, flush_vecs);
        k_pk_flush_l2<<<192u, 256u, 0, stream>>>(d_flush, flush_vecs, d_sink);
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
    uint4*                    d_flush,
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

        /* Provision >= 160 slabs (320 MiB) when headroom allows so Linux 7.0's initial
         * fragmented ~100-slab UMA region is bypassed and contiguous fast 2 MiB slabs are captured. */
        const size_t min_probe_slabs = std::max<size_t>(
            160u, static_cast<size_t>(std::max<uint32_t>(cfg.num_anchors, 8u)) * 2u);
        size_t desired_slabs = min_probe_slabs;
        if (required_weight_slabs > 0u) {
            const size_t over = (required_weight_slabs * 5u + 1u) / 2u + 16u;
            desired_slabs = std::max(min_probe_slabs, over);
        }
        if (headroom.advisory_max_slabs > 0u && desired_slabs > headroom.advisory_max_slabs) {
            desired_slabs = std::max(required_weight_slabs, headroom.advisory_max_slabs);
        }

        /* 0. Allocate & commit the 64 MiB L2 flush buffer FIRST so initial fragmented UMA
         * pages are absorbed before candidate 2 MiB weight slabs are allocated. */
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
        if (d_flush.ptr && flush_vecs > 0u) {
            k_pk_touch_flat<<<192u, 256u, 0, stream>>>(
                static_cast<uint4*>(d_flush.ptr), flush_vecs);
        }

        /* 1. Allocate & commit candidate 2 MiB slabs sequentially via cudaMalloc only
         * (never host-registered memory) so Linux 7.0 materializes contiguous 2 MiB physical pages. */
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
            k_pk_touch_flat<<<16u, 256u, 0, stream>>>(static_cast<uint4*>(ptr), kVecsPerSlab);
            candidates.push_back(ptr);
            if (!cliff.end_slab()) {
                st.cliff_stopped = true;
                break;
            }
        }
        (void)cudaStreamSynchronize(stream);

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
        const uint32_t N_all = static_cast<uint32_t>(candidates.size());
        const uint32_t N_svd = std::min<uint32_t>(
            N_all,
            std::max<uint32_t>(80u, static_cast<uint32_t>(required_weight_slabs * 2u + 16u)));
        const uint32_t M = std::min<uint32_t>(
            std::max<uint32_t>(4u, cfg.num_anchors),
            std::min<uint32_t>(32u, N_svd / 2u));

        /* Pick single-wave even CTA count so p_i and p_j saturate LPDDR5X simultaneously */
        int cur_dev  = 0;
        int sm_count = 32;
        if (cudaGetDevice(&cur_dev) == cudaSuccess) {
            int attr = 0;
            if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, cur_dev) == cudaSuccess &&
                attr >= 2) {
                sm_count = attr;
            }
        } else {
            (void)cudaGetLastError();
        }
        uint32_t probe_ctas = 2u;
        if (sm_count >= 32)      probe_ctas = 32u;
        else if (sm_count >= 16) probe_ctas = 16u;
        else if (sm_count >= 8)  probe_ctas = 8u;
        else                     probe_ctas = std::max<uint32_t>(2u, static_cast<uint32_t>(sm_count) & ~1u);

        const size_t total_pairs = static_cast<size_t>(M) * static_cast<size_t>(N_svd);
        detail::ScopedCudaPtr d_all_slabs, d_tlb_ns, d_ns, d_sink;
        if (cudaMalloc(&d_all_slabs.ptr, static_cast<size_t>(N_all) * sizeof(uint4*)) != cudaSuccess ||
            cudaMalloc(&d_tlb_ns.ptr,    static_cast<size_t>(N_all) * sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&d_ns.ptr,        total_pairs * sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&d_sink.ptr,      64u * sizeof(uint32_t)) != cudaSuccess) {
            const cudaError_t err = cudaGetLastError();
            free_slab_list(candidates);
            return (err != cudaSuccess) ? err : cudaErrorMemoryAllocation;
        }

        std::vector<uint4*> h_all(N_all);
        for (uint32_t i = 0; i < N_all; ++i) h_all[i] = static_cast<uint4*>(candidates[i]);

        cudaError_t err = cudaMemcpyAsync(
            d_all_slabs.ptr, h_all.data(), static_cast<size_t>(N_all) * sizeof(uint4*),
            cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            free_slab_list(candidates);
            return err;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            free_slab_list(candidates);
            return err;
        }

        /* 4. Stage 1: Cold per-slab 4 KiB-strided dependent-load TLB/page-walk probe (~32 ms/160 slabs) */
        std::vector<unsigned long long> h_tlb_p0(N_all, 0ull);
        std::vector<unsigned long long> h_tlb_p1(N_all, 0ull);
        for (uint32_t tp = 0u; tp < 2u; ++tp) {
            if (d_flush.ptr && flush_vecs > 0u) {
                k_pk_flush_l2<<<192u, 256u, 0, stream>>>(
                    static_cast<const uint4*>(d_flush.ptr), flush_vecs, static_cast<uint32_t*>(d_sink.ptr));
            }
            k_pk_probe_slabs_tlb_seq_2m<<<1u, 32u, 0, stream>>>(
                static_cast<const uint4* const*>(d_all_slabs.ptr), N_all,
                static_cast<unsigned long long*>(d_tlb_ns.ptr),
                static_cast<uint32_t*>(d_sink.ptr));
            auto& dst_vec = (tp == 0u) ? h_tlb_p0 : h_tlb_p1;
            err = cudaMemcpyAsync(
                dst_vec.data(), d_tlb_ns.ptr,
                static_cast<size_t>(N_all) * sizeof(unsigned long long),
                cudaMemcpyDeviceToHost, stream);
            if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) {
                free_slab_list(candidates);
                return err;
            }
        }

        std::vector<double> tlb_us(N_all, 0.0);
        std::vector<uint32_t> order_tlb(N_all, 0u);
        for (uint32_t i = 0u; i < N_all; ++i) {
            const unsigned long long best_ns = (h_tlb_p0[i] < h_tlb_p1[i]) ? h_tlb_p0[i] : h_tlb_p1[i];
            tlb_us[i]    = static_cast<double>(best_ns) * 1.0e-3;
            order_tlb[i] = i;
        }
        std::stable_sort(order_tlb.begin(), order_tlb.end(), [&](uint32_t a, uint32_t b) {
            return tlb_us[a] < tlb_us[b];
        });

        const size_t tlb_half = std::max<size_t>(1u, static_cast<size_t>(N_all) / 2u);
        st.fast_slab_count = tlb_half;
        st.slow_slab_count = static_cast<size_t>(N_all) - tlb_half;
        {
            const size_t stat_k = std::min<size_t>(32u, tlb_half);
            std::vector<double> f_lat, s_lat;
            f_lat.reserve(stat_k);
            s_lat.reserve(stat_k);
            for (size_t i = 0u; i < stat_k; ++i) {
                f_lat.push_back(tlb_us[order_tlb[i]]);
                s_lat.push_back(tlb_us[order_tlb[N_all - 1u - i]]);
            }
            st.fast_tlb_us = detail::median_of_vector(std::move(f_lat));
            st.slow_tlb_us = detail::median_of_vector(std::move(s_lat));
        }

        /* Build fast-sorted SVD subset (`N_svd` fastest slabs by TLB probe) so fragmented
         * slow slabs cannot corrupt dual-rank SVD while keeping probe wall-time compact. */
        std::vector<void*>  svd_cands(N_svd);
        std::vector<uint4*> h_svd(N_svd);
        for (uint32_t i = 0u; i < N_svd; ++i) {
            svd_cands[i] = candidates[order_tlb[i]];
            h_svd[i]     = static_cast<uint4*>(svd_cands[i]);
        }

        /* 5. Brief warmup + Stage 2: Stratified randomized L2-cold passes across M anchors x N_svd targets */
        {
            const uint32_t warm_pairs = std::min<uint32_t>(16u, N_svd);
            for (uint32_t w = 0u; w < warm_pairs; ++w) {
                k_pk_pair_probe_2m<<<probe_ctas, 256u, 0, stream>>>(
                    h_svd[w % M],
                    h_svd[(w * 3u + 1u) % N_svd],
                    0u,
                    kVecsPerHalfSlab,
                    kVecsPerHalfSlab,
                    nullptr,
                    static_cast<uint32_t*>(d_sink.ptr));
            }
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) {
                free_slab_list(candidates);
                return err;
            }
        }

        const uint32_t num_passes = std::max<uint32_t>(1u, cfg.probe_passes);
        std::vector<std::vector<double>> pass_mats;
        pass_mats.reserve(num_passes);
        std::vector<unsigned long long> h_ns(total_pairs, 0ull);
        std::vector<uint32_t> perm_i(M, 0u);
        std::vector<uint32_t> perm_j(N_svd, 0u);
        const double inv_ctas = 1.0 / static_cast<double>(probe_ctas);

        for (uint32_t pass = 0u; pass < num_passes; ++pass) {
            err = cudaMemsetAsync(
                d_ns.ptr, 0, total_pairs * sizeof(unsigned long long), stream);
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

            /* Deterministic Fisher-Yates shuffle eliminates thermal/batch-step correlation */
            uint64_t rng_state = 0xB100D121ull ^ (static_cast<uint64_t>(pass) * 0x9E3779B97F4A7C15ull);
            for (uint32_t i = 0u; i < M; ++i) perm_i[i] = i;
            for (uint32_t j = 0u; j < N_svd; ++j) perm_j[j] = j;
            for (uint32_t i = M; i > 1u; --i) {
                const uint32_t k = static_cast<uint32_t>(detail::splitmix64_step(&rng_state) % i);
                std::swap(perm_i[i - 1u], perm_i[k]);
            }
            for (uint32_t j = N_svd; j > 1u; --j) {
                const uint32_t k = static_cast<uint32_t>(detail::splitmix64_step(&rng_state) % j);
                std::swap(perm_j[j - 1u], perm_j[k]);
            }

            const uint32_t base_a = ((pass & 1u) != 0u) ? kVecsPerHalfSlab : 0u;
            const uint32_t base_b = ((pass & 1u) != 0u) ? 0u : kVecsPerHalfSlab;
            auto* d_ns_ptr = static_cast<unsigned long long*>(d_ns.ptr);

            for (uint32_t r = 0u; r < N_svd; ++r) {
                if (M < 16u && r > 0u && d_flush.ptr && flush_vecs > 0u) {
                    k_pk_flush_l2<<<192u, 256u, 0, stream>>>(
                        static_cast<const uint4*>(d_flush.ptr),
                        flush_vecs,
                        static_cast<uint32_t*>(d_sink.ptr));
                }
                for (uint32_t k = 0u; k < M; ++k) {
                    const uint32_t i = perm_i[k];
                    const uint32_t j = perm_j[(k + r) % N_svd];
                    k_pk_pair_probe_2m<<<probe_ctas, 256u, 0, stream>>>(
                        h_svd[i],
                        h_svd[j],
                        base_a,
                        base_b,
                        kVecsPerHalfSlab,
                        d_ns_ptr + (static_cast<size_t>(i) * N_svd + j),
                        static_cast<uint32_t*>(d_sink.ptr));
                }
            }

            err = cudaMemcpyAsync(
                h_ns.data(),
                d_ns.ptr,
                total_pairs * sizeof(unsigned long long),
                cudaMemcpyDeviceToHost,
                stream);
            if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) {
                free_slab_list(candidates);
                return err;
            }

            std::vector<double> mat(total_pairs, 0.0);
            for (size_t idx = 0u; idx < total_pairs; ++idx) {
                mat[idx] = static_cast<double>(h_ns[idx]) * inv_ctas;
            }
            pass_mats.push_back(std::move(mat));

            if (pass + 1u < num_passes && cliff.wall_elapsed_ms() > cfg.max_probe_ms) {
                st.cliff_stopped = true;
                break;
            }
        }

        /* Combine passes: direct (1), mean (2), or elementwise median (>= 3) */
        std::vector<double> L(total_pairs, 0.0);
        const size_t done_passes = pass_mats.size();
        if (done_passes == 1u) {
            L = std::move(pass_mats[0]);
        } else if (done_passes == 2u) {
            for (size_t idx = 0u; idx < total_pairs; ++idx) {
                L[idx] = 0.5 * (pass_mats[0][idx] + pass_mats[1][idx]);
            }
        } else if (done_passes >= 3u) {
            std::vector<double> tmp(done_passes, 0.0);
            for (size_t idx = 0u; idx < total_pairs; ++idx) {
                for (size_t p = 0u; p < done_passes; ++p) tmp[p] = pass_mats[p][idx];
                L[idx] = detail::median_of_vector(tmp);
            }
        }

        /* 6. Classify via Robust Top-2 SVD + Marchenko-Pastur + Trimmed TwoHumps EM */
        const BePageKindClassification cls =
            BePageKindClassifier::classify(L.data(), M, N_svd, required_weight_slabs, cfg);

        st.kind_a_slabs       = cls.kind_a_count;
        st.kind_b_slabs       = cls.kind_b_count;
        st.ambig_slabs        = cls.ambig_count;
        st.mp_ratio           = cls.mp_ratio;
        st.mp_ratio_1         = cls.mp_ratio_1;
        st.mp_ratio_2         = cls.mp_ratio_2;
        st.sigma_1            = cls.sigma_1;
        st.sigma_2            = cls.sigma_2;
        st.sigma_noise        = cls.sigma_noise;
        st.sigma_noise_2      = cls.sigma_noise_2;
        st.two_humps_sep      = cls.two_humps_sep;
        st.sep_1              = cls.sep_1;
        st.sep_2              = cls.sep_2;
        st.v_p10              = cls.v_p10;
        st.v_p50              = cls.v_p50;
        st.v_p90              = cls.v_p90;
        st.selected_mode      = cls.selected_mode;
        st.clipped_entries    = cls.clipped_entries;
        st.clipped_rows       = cls.clipped_rows;
        st.clipped_cols       = cls.clipped_cols;
        st.dual_rank_detected = cls.dual_rank_detected;

        std::vector<void*> slabs_a;
        std::vector<void*> slabs_b;
        slabs_a.reserve(cls.kind_a_count);
        slabs_b.reserve(cls.kind_b_count);
        for (uint32_t j = 0u; j < N_svd; ++j) {
            if (cls.labels[j] == BePageKind::KIND_A) {
                slabs_a.push_back(svd_cands[j]);
            } else if (cls.labels[j] == BePageKind::KIND_B) {
                slabs_b.push_back(svd_cands[j]);
            }
        }

        /* 7. Stage 3: Paired streaming BW verification (fast-sorted vs slow vs mixed vs unsorted) */
        std::vector<void*> tlb_fast_all(N_all);
        for (uint32_t i = 0u; i < N_all; ++i) tlb_fast_all[i] = candidates[order_tlb[i]];

        double fast_tlb_gbps  = 0.0;
        double slow_tlb_gbps  = 0.0;
        double mixed_tlb_gbps = 0.0;
        double unsorted_gbps  = 0.0;

        if (cfg.run_bw_check && N_all >= 4u) {
            /* Use 64 slabs (128 MiB > 5.3x GB10 24 MiB L2) when available so streaming BW
             * is strictly cold-DRAM (<= 273.1 GB/s) even when required_weight_slabs < 64. */
            const size_t k_pair = std::min<size_t>(
                64u, static_cast<size_t>(N_all) / 2u) & ~static_cast<size_t>(1u);
            if (k_pair >= 2u) {
                std::vector<void*> f_sub(tlb_fast_all.begin(), tlb_fast_all.begin() + static_cast<ptrdiff_t>(k_pair));
                std::vector<void*> s_sub(k_pair);
                for (size_t i = 0u; i < k_pair; ++i) s_sub[i] = tlb_fast_all[N_all - 1u - i];
                std::vector<void*> u_sub(candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(k_pair));

                detail::benchmark_kinds_paired_gbps(
                    f_sub, s_sub,
                    static_cast<uint4*>(d_flush.ptr), flush_vecs, static_cast<uint32_t*>(d_sink.ptr),
                    cfg.bw_bench_warmup, cfg.bw_bench_probes, stream,
                    &fast_tlb_gbps, &slow_tlb_gbps, &mixed_tlb_gbps);

                double fast_recheck = 0.0, dummy_mix = 0.0;
                detail::benchmark_kinds_paired_gbps(
                    f_sub, u_sub,
                    static_cast<uint4*>(d_flush.ptr), flush_vecs, static_cast<uint32_t*>(d_sink.ptr),
                    cfg.bw_bench_warmup, cfg.bw_bench_probes, stream,
                    &fast_recheck, &unsorted_gbps, &dummy_mix);
                if (fast_recheck > 0.0 && fast_tlb_gbps > 0.0) {
                    fast_tlb_gbps = 0.5 * (fast_tlb_gbps + fast_recheck);
                }
            }
        }
        st.unsorted_gbps  = unsorted_gbps;
        st.slow_kind_gbps = slow_tlb_gbps;

        double dual_best_gbps  = 0.0;
        double dual_mixed_gbps = 0.0;
        BePageKind dual_chosen = cls.dominant_kind;
        /* Only compare dual-rank BW at equal cold-DRAM slab count (>= 64 slabs = 128 MiB > 5.3x L2)
         * so small L2-resident subsets can never produce inflated BW readings! */
        const size_t min_cold_dual = std::max<size_t>(64u, required_weight_slabs);
        if (cls.dual_rank_detected) {
            if (cfg.run_bw_check && slabs_a.size() >= min_cold_dual && slabs_b.size() >= min_cold_dual) {
                detail::benchmark_kinds_paired_gbps(
                    slabs_a, slabs_b,
                    static_cast<uint4*>(d_flush.ptr), flush_vecs, static_cast<uint32_t*>(d_sink.ptr),
                    cfg.bw_bench_warmup, cfg.bw_bench_probes, stream,
                    &st.kind_a_gbps, &st.kind_b_gbps, &dual_mixed_gbps);
            }
            const bool a_ok = (slabs_a.size() >= required_weight_slabs) && !slabs_a.empty();
            const bool b_ok = (slabs_b.size() >= required_weight_slabs) && !slabs_b.empty();
            if (a_ok && !b_ok) {
                dual_chosen = BePageKind::KIND_A;
            } else if (b_ok && !a_ok) {
                dual_chosen = BePageKind::KIND_B;
            } else if (a_ok && b_ok && cfg.run_bw_check &&
                       st.kind_a_gbps > 0.0 && st.kind_b_gbps > 0.0 &&
                       std::fabs(st.kind_a_gbps - st.kind_b_gbps) > 0.5) {
                dual_chosen = (st.kind_a_gbps >= st.kind_b_gbps)
                                  ? BePageKind::KIND_A
                                  : BePageKind::KIND_B;
            }
            dual_best_gbps = (dual_chosen == BePageKind::KIND_A) ? st.kind_a_gbps : st.kind_b_gbps;
        }

        /* Select winning homogeneous fast slab pool & release every unused slab immediately */
        const bool tlb_gain = (fast_tlb_gbps > 0.0)
                           && ((unsorted_gbps > 0.0 && fast_tlb_gbps > unsorted_gbps + 1.0) ||
                               (slow_tlb_gbps > 0.0 && fast_tlb_gbps > slow_tlb_gbps + 1.0));
        const bool use_dual = cls.dual_rank_detected
                           && (dual_best_gbps > 0.0)
                           && (!tlb_gain || (dual_best_gbps > fast_tlb_gbps + 0.5));

        std::vector<void*> kept;
        if (use_dual) {
            std::vector<void*>& primary = (dual_chosen == BePageKind::KIND_A) ? slabs_a : slabs_b;
            const size_t keep_n = (required_weight_slabs > 0u)
                ? std::min(required_weight_slabs, primary.size())
                : primary.size();
            kept.assign(primary.begin(), primary.begin() + static_cast<ptrdiff_t>(keep_n));
            st.chosen_kind       = dual_chosen;
            st.same_kind_gbps    = (dual_best_gbps > 0.0) ? dual_best_gbps : fast_tlb_gbps;
            st.mixed_kind_gbps   = (dual_mixed_gbps > 0.0) ? dual_mixed_gbps : mixed_tlb_gbps;
            st.page_sort_applied = true;
        } else {
            const size_t keep_n = (required_weight_slabs > 0u)
                ? std::min(required_weight_slabs, tlb_fast_all.size())
                : std::min(tlb_half, tlb_fast_all.size());
            kept.assign(tlb_fast_all.begin(), tlb_fast_all.begin() + static_cast<ptrdiff_t>(keep_n));
            st.chosen_kind       = tlb_gain ? BePageKind::KIND_A : BePageKind::AMBIGUOUS;
            st.same_kind_gbps    = fast_tlb_gbps;
            st.mixed_kind_gbps   = mixed_tlb_gbps;
            st.page_sort_applied = tlb_gain;
        }

        /* Release every candidate slab not in `kept` */
        std::vector<void*> kept_sorted = kept;
        std::sort(kept_sorted.begin(), kept_sorted.end());
        for (void* p : candidates) {
            if (p && !std::binary_search(kept_sorted.begin(), kept_sorted.end(), p)) {
                (void)cudaFree(p);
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
