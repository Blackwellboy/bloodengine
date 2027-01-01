/*
 * test_page_kinds.cu — Unit & Live GB10 (sm_121a) Verification Suite for
 *                      `native/cuda/spark/spark_page_kinds.cuh` and
 *                      `native/cuda/spark/spark_weight_pool.cuh`.
 *
 * Test coverage:
 *   1. Synthetic bimodal 32x64 matrix (Kind A/B + row/col drifts + Gaussian noise):
 *      verifies Robust SVD + Marchenko-Pastur PASS and >= 98% classification accuracy
 *      (including incremental column projection).
 *   2. Synthetic unimodal pure-noise 32x64 matrices (20 seeds):
 *      verifies Marchenko-Pastur cleanly REJECTS with 0 false positives.
 *   3. Synthetic Linux Kernel 7.0 / Driver 580 scenario (10% ambiguous slabs,
 *      sufficient certain slabs for budget): verifies classifier SUCCEEDS rather than
 *      falsely aborting on > 2% ambiguity, and rejects impossible slab budgets.
 *   4. Host utilities: `be_parallel_pretouch_pages` on a 32 MiB (+ odd tail) buffer,
 *      `TakeCliffWatch` compaction watchdog, `BePageKindArena` coalescing & odd-size
 *      `alloc_aligned`, and advisory `/proc/meminfo` + `BE_PAGE_KINDS` config parsing.
 *   5. Live CUDA hardware probe + streaming bandwidth benchmark (`same-kind` vs
 *      `mixed-kind` GB/s over >= 3 probes after warmup, median reported) + compact
 *      top-2 SVD physics diagnostics + live GPU `BePageKindArena::alloc_aligned` round-trip.
 *   6. Outlier-contaminated bimodal (10x outlier slabs + preemption spikes + 10% ambiguous),
 *      Mode-2 dual-rank hidden behind Mode-1 smooth drift, and single-outlier noise rejection.
 *   7. `BeWeightPool` RAII config, arena/fallback allocation & alignment invariants,
 *      16-thread `pretouch_host_weights`, telemetry summary, move semantics, and `free_all()`.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "../spark/spark_weight_pool.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace bloodengine::spark::page_kinds;

namespace {

static int g_failures = 0;

#define PK_CHECK(cond, ...)                                                                     \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);                       \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

/* Deterministic cross-platform PRNG + Box-Muller Gaussian (identical across clang/gcc/nvcc). */
struct DetRng {
    uint64_t state;
    bool     has_spare = false;
    double   spare     = 0.0;

    explicit DetRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }

    double uniform01() {
        /* Strictly in (0, 1) */
        const uint64_t u = next_u64() >> 11u;
        return (static_cast<double>(u) + 0.5) * (1.0 / 9007199254740992.0);
    }

    double normal(double mean = 0.0, double stddev = 1.0) {
        if (has_spare) {
            has_spare = false;
            return mean + stddev * spare;
        }
        const double u1 = uniform01();
        const double u2 = uniform01();
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.28318530717958647692 * u2;
        spare     = r * std::sin(th);
        has_spare = true;
        return mean + stddev * (r * std::cos(th));
    }
};

/* Compute best label accuracy allowing global Kind A <-> Kind B symmetry. */
static double bimodal_accuracy(
    const std::vector<BePageKind>& labels,
    const std::vector<int>&        truth)
{
    size_t match_direct  = 0;
    size_t match_flipped = 0;
    size_t total_pure    = 0;
    for (size_t j = 0; j < truth.size(); ++j) {
        if (truth[j] == 0) continue;
        ++total_pure;
        const bool is_pos = (truth[j] > 0);
        if ((labels[j] == BePageKind::KIND_A && !is_pos) ||
            (labels[j] == BePageKind::KIND_B && is_pos)) {
            ++match_direct;
        }
        if ((labels[j] == BePageKind::KIND_A && is_pos) ||
            (labels[j] == BePageKind::KIND_B && !is_pos)) {
            ++match_flipped;
        }
    }
    if (total_pure == 0u) return 0.0;
    return static_cast<double>(std::max(match_direct, match_flipped)) /
           static_cast<double>(total_pure);
}

/* ============================================================================
 * Test 1: Synthetic Bimodal 32x64 Matrix
 * ============================================================================ */
static void test_synthetic_bimodal_32x64() {
    std::printf("[Test 1] Synthetic bimodal 32x64 matrix (SVD + MP + EM)...\n");

    const size_t M = 32u;
    const size_t N = 64u;
    DetRng rng(0xB100D001ull);

    std::vector<int> y(M);
    std::vector<int> z(N);
    for (size_t i = 0; i < M; ++i) y[i] = (i % 2u == 0u) ? 1 : -1;
    for (size_t j = 0; j < N; ++j) z[j] = ((j * 7u + 3u) % 2u == 0u) ? 1 : -1;

    /* Include realistic additive per-anchor and per-target drifts that double-centering removes. */
    std::vector<double> drift_a(M);
    std::vector<double> drift_b(N);
    for (size_t i = 0; i < M; ++i) drift_a[i] = rng.normal(0.0, 12.0);
    for (size_t j = 0; j < N; ++j) drift_b[j] = rng.normal(0.0, 12.0);

    std::vector<double> L(M * N, 0.0);
    const double base_cycles = 1850.0;
    const double interaction = 18.0; /* +/- 18 cycles rank turnaround */
    const double noise_sd    = 9.0;  /* SNR = 2.0 per entry */
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            L[i * N + j] = base_cycles + drift_a[i] + drift_b[j] +
                           interaction * static_cast<double>(y[i] * z[j]) +
                           rng.normal(0.0, noise_sd);
        }
    }

    BePageKindConfig cfg{};
    const BePageKindClassification cls =
        BePageKindClassifier::classify(L.data(), M, N, 28u, cfg);

    const double acc = bimodal_accuracy(cls.labels, z);
    std::printf("  mp_ratio=%.3f two_humps_sep=%.2f kind_a=%zu kind_b=%zu ambig=%zu acc=%.2f%%\n",
                cls.mp_ratio, cls.two_humps_sep, cls.kind_a_count, cls.kind_b_count,
                cls.ambig_count, acc * 100.0);

    PK_CHECK(cls.mp_passed, "Expected Marchenko-Pastur gate PASS (mp_ratio=%.3f)", cls.mp_ratio);
    PK_CHECK(cls.two_humps_passed, "Expected TwoHumps PASS (sep=%.3f)", cls.two_humps_sep);
    PK_CHECK(cls.dual_rank_detected, "Expected dual_rank_detected == true");
    PK_CHECK(acc >= 0.98, "Expected >= 98%% accuracy on bimodal 32x64, got %.2f%%", acc * 100.0);

    /* Verify incremental column projection on 64 fresh unseen slabs */
    std::vector<int>        fresh_truth(64u);
    std::vector<BePageKind> fresh_pred(64u);
    for (size_t k = 0; k < 64u; ++k) {
        fresh_truth[k] = (k < 32u) ? 1 : -1;
        const double col_drift = rng.normal(0.0, 12.0);
        std::vector<double> col(M);
        for (size_t i = 0; i < M; ++i) {
            col[i] = base_cycles + drift_a[i] + col_drift +
                     interaction * static_cast<double>(y[i] * fresh_truth[k]) +
                     rng.normal(0.0, noise_sd);
        }
        fresh_pred[k] = BePageKindClassifier::classify_projected_column(cls, col.data(), M, cfg);
    }
    const double proj_acc = bimodal_accuracy(fresh_pred, fresh_truth);
    std::printf("  incremental projection accuracy (64 unseen slabs)=%.2f%%\n", proj_acc * 100.0);
    PK_CHECK(proj_acc >= 0.98, "Expected >= 98%% projection accuracy, got %.2f%%", proj_acc * 100.0);
}

/* ============================================================================
 * Test 2: Synthetic Unimodal Pure-Noise 32x64 Matrices
 * ============================================================================ */
static void test_synthetic_unimodal_noise_32x64() {
    std::printf("[Test 2] Synthetic unimodal pure-noise 32x64 matrices (20 seeds)...\n");

    const size_t M = 32u;
    const size_t N = 64u;
    const size_t num_seeds = 20u;
    BePageKindConfig cfg{};

    size_t false_positives = 0;
    double max_mp_ratio    = 0.0;

    for (size_t seed_idx = 0; seed_idx < num_seeds; ++seed_idx) {
        DetRng rng(0x5EED0000ull + seed_idx * 1337ull);
        std::vector<double> drift_a(M);
        std::vector<double> drift_b(N);
        for (size_t i = 0; i < M; ++i) drift_a[i] = rng.normal(0.0, 15.0);
        for (size_t j = 0; j < N; ++j) drift_b[j] = rng.normal(0.0, 15.0);

        std::vector<double> L(M * N, 0.0);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                L[i * N + j] = 1900.0 + drift_a[i] + drift_b[j] + rng.normal(0.0, 10.0);
            }
        }

        const BePageKindClassification cls =
            BePageKindClassifier::classify(L.data(), M, N, 0u, cfg);
        if (cls.mp_ratio > max_mp_ratio) max_mp_ratio = cls.mp_ratio;
        if (cls.dual_rank_detected || cls.mp_passed) {
            ++false_positives;
        }
    }

    std::printf("  pure-noise seeds=%zu false_positives=%zu max_mp_ratio=%.3f (threshold=%.2f)\n",
                num_seeds, false_positives, max_mp_ratio, cfg.mp_safety);
    PK_CHECK(false_positives == 0u,
             "Expected 0 false positives on pure noise, got %zu", false_positives);
}

/* ============================================================================
 * Test 3: Synthetic Linux Kernel 7.0 / Driver 580 Scenario (10% Ambiguous Slabs)
 * ============================================================================ */
static void test_synthetic_kernel70_ambiguous_budget() {
    std::printf("[Test 3] Synthetic Kernel-7.0 scenario (10%% ambiguous slabs + budget rule)...\n");

    const size_t M = 32u;
    const size_t N = 64u;
    DetRng rng(0x07005800ull);

    std::vector<int> y(M);
    for (size_t i = 0; i < M; ++i) y[i] = (i < M / 2u) ? 1 : -1;

    /* 7 ambiguous slabs (10.9% > 2%), 29 Kind A, 28 Kind B */
    std::vector<int> z(N, 0);
    for (size_t j = 0; j < 29u; ++j) z[j] = 1;
    for (size_t j = 29u; j < 57u; ++j) z[j] = -1;
    for (size_t j = 57u; j < N; ++j) z[j] = 0; /* mixed/fragmented slabs */

    std::vector<double> L(M * N, 0.0);
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            L[i * N + j] = 2000.0 + 16.0 * static_cast<double>(y[i] * z[j]) +
                           rng.normal(0.0, 6.0);
        }
    }

    BePageKindConfig cfg{};
    const size_t required_ok = 24u;
    const BePageKindClassification cls_ok =
        BePageKindClassifier::classify(L.data(), M, N, required_ok, cfg);

    const double pure_acc = bimodal_accuracy(cls_ok.labels, z);
    const double ambig_pct =
        100.0 * static_cast<double>(cls_ok.ambig_count) / static_cast<double>(N);

    std::printf("  budget=%zu -> detected=%d mp_ratio=%.3f sep=%.2f kind_a=%zu kind_b=%zu "
                "ambig=%zu (%.1f%%) pure_acc=%.2f%%\n",
                required_ok, cls_ok.dual_rank_detected ? 1 : 0, cls_ok.mp_ratio,
                cls_ok.two_humps_sep, cls_ok.kind_a_count, cls_ok.kind_b_count,
                cls_ok.ambig_count, ambig_pct, pure_acc * 100.0);

    PK_CHECK(cls_ok.ambig_count >= 6u,
             "Expected >= 6 ambiguous slabs (>2%%), got %zu", cls_ok.ambig_count);
    PK_CHECK(cls_ok.dual_rank_detected,
             "Kernel 7.0 rule: classifier MUST succeed despite %.1f%% ambiguous slabs", ambig_pct);
    PK_CHECK(std::max(cls_ok.kind_a_count, cls_ok.kind_b_count) >= required_ok,
             "Expected max(A, B) >= %zu", required_ok);
    PK_CHECK(pure_acc >= 0.98,
             "Expected >= 98%% accuracy on non-ambiguous slabs, got %.2f%%", pure_acc * 100.0);

    /* Impossible budget (> max(A, B)) must cleanly fail budget_satisfied */
    const BePageKindClassification cls_over =
        BePageKindClassifier::classify(L.data(), M, N, 40u, cfg);
    PK_CHECK(!cls_over.budget_satisfied, "Expected budget_satisfied == false for budget=40");
    PK_CHECK(!cls_over.dual_rank_detected, "Expected dual_rank_detected == false for budget=40");
}

/* ============================================================================
 * Test 4: Parallel Host Weight Pre-Touch + Watchdog + Arena + Headroom Helpers
 * ============================================================================ */
static void test_host_pretouch_watchdog_arena_headroom() {
    std::printf("[Test 4] Parallel host pre-touch (32 MiB) + Watchdog + Arena + Headroom...\n");

    /* 4a. be_parallel_pretouch_pages on 32 MiB buffer (4 KiB and 2 MiB strides) + odd tail */
    const size_t buf_bytes = 32u * 1024u * 1024u;
    std::vector<uint8_t> buf(buf_bytes + 137u, 0u);
    for (size_t p = 0; p * 4096u < buf.size(); ++p) {
        /* Non-periodic per-page pattern so XOR checksum is non-zero and order-verified */
        const uint64_t h = (p + 1ull) * 0x9E3779B97F4A7C15ull;
        buf[p * 4096u] = static_cast<uint8_t>((h >> 24u) ^ (h >> 48u));
    }
    buf[buf_bytes] = 0x5Au;

    const BePretouchResult pt_4k_mt =
        be_parallel_pretouch_pages(buf.data(), buf_bytes, 4096u, 16u);
    const BePretouchResult pt_4k_st =
        be_parallel_pretouch_pages(buf.data(), buf_bytes, 4096u, 1u);
    const BePretouchResult pt_2m_mt =
        be_parallel_pretouch_pages(buf.data(), buf_bytes, kSlabBytes, 16u);
    const BePretouchResult pt_odd =
        be_parallel_pretouch_pages(buf.data(), buf_bytes + 137u, 4096u, 8u);

    std::printf("  pretouch 32 MiB (4 KiB): pages=%zu threads=%u elapsed=%.3f ms xor=0x%llx\n",
                pt_4k_mt.pages_touched, pt_4k_mt.threads_used, pt_4k_mt.elapsed_ms,
                static_cast<unsigned long long>(pt_4k_mt.checksum_xor));
    std::printf("  pretouch 32 MiB (2 MiB): pages=%zu threads=%u elapsed=%.3f ms\n",
                pt_2m_mt.pages_touched, pt_2m_mt.threads_used, pt_2m_mt.elapsed_ms);

    PK_CHECK(pt_4k_mt.bytes_touched == buf_bytes, "Expected 32 MiB touched");
    PK_CHECK(pt_4k_mt.pages_touched == 8192u,
             "Expected exact 8192 4 KiB pages for 32 MiB, got %zu", pt_4k_mt.pages_touched);
    PK_CHECK(pt_4k_st.pages_touched == pt_4k_mt.pages_touched,
             "MT vs ST page touch count mismatch: %zu vs %zu",
             pt_4k_mt.pages_touched, pt_4k_st.pages_touched);
    PK_CHECK(pt_4k_mt.checksum_xor != 0ull && pt_4k_mt.checksum_xor == pt_4k_st.checksum_xor,
             "MT vs ST checksum mismatch: 0x%llx vs 0x%llx",
             static_cast<unsigned long long>(pt_4k_mt.checksum_xor),
             static_cast<unsigned long long>(pt_4k_st.checksum_xor));
    PK_CHECK(pt_2m_mt.pages_touched == 16u,
             "Expected exact 16 2 MiB pages for 32 MiB, got %zu", pt_2m_mt.pages_touched);
    PK_CHECK(pt_odd.pages_touched == 8193u,
             "Expected 8193 pages for 32 MiB + 137 B odd tail, got %zu", pt_odd.pages_touched);

    /* 4b. TakeCliffWatch compaction watchdog */
    {
        TakeCliffWatch watch(12000.0, 250.0);
        for (int i = 0; i < 64; ++i) {
            PK_CHECK(watch.record_slab_ms(2.5, static_cast<double>(i + 1) * 2.5),
                     "Normal slab %d should not trigger watchdog", i);
        }
        PK_CHECK(!watch.should_stop(), "Normal allocations must not trip watchdog");
        PK_CHECK(!watch.record_slab_ms(280.0, 500.0),
                 "Single slab > 250 ms MUST trigger compaction cliff");
        PK_CHECK(watch.cliff_triggered(), "Expected cliff_triggered == true");
    }
    {
        TakeCliffWatch watch(12000.0, 250.0);
        PK_CHECK(watch.record_slab_ms(10.0, 11999.0), "Under budget should continue");
        PK_CHECK(!watch.record_slab_ms(10.0, 12005.0), "Over 12000 ms budget MUST stop");
        PK_CHECK(watch.budget_exceeded(), "Expected budget_exceeded == true");
    }

    /* 4c. BePageKindArena extent coalescing + odd-size alloc_aligned */
    {
        const size_t mock_slab = 64u * 1024u; /* 64 KiB mock slabs for fast host test */
        std::vector<uint8_t> backing(mock_slab * 6u, 0u);
        /* Provide 3 contiguous slabs [0, 1, 2] + gap at [3] + 1 isolated slab [4] */
        std::vector<void*> slabs = {
            backing.data() + mock_slab * 2u, /* deliberately unsorted input */
            backing.data() + mock_slab * 4u,
            backing.data() + mock_slab * 0u,
            backing.data() + mock_slab * 1u
        };
        BePageKindArena arena;
        arena.init_from_external_slabs(slabs, mock_slab, BePageKind::KIND_A);
        PK_CHECK(arena.slab_count() == 4u, "Expected 4 slabs");
        PK_CHECK(arena.extent_count() == 2u,
                 "Expected 2 coalesced extents (3 contiguous + 1 isolated), got %zu",
                 arena.extent_count());
        PK_CHECK(arena.largest_contiguous_bytes() == mock_slab * 3u,
                 "Expected largest contiguous extent = 3 slabs");

        /* Multi-slab contiguous allocation (> 1 slab, <= 3 slabs) */
        void* big = arena.alloc_aligned(mock_slab * 2u + 137u, 256u);
        PK_CHECK(big != nullptr, "Expected multi-slab contiguous allocation to succeed");
        PK_CHECK((reinterpret_cast<uintptr_t>(big) % 256u) == 0u, "Expected 256 B alignment");

        /* Odd sizes & alignments */
        const size_t odd_sizes[4]  = {137u, 317u, 1025u, 4097u};
        const size_t odd_aligns[4] = {16u, 64u, 256u, 4096u};
        for (int k = 0; k < 4; ++k) {
            void* p = arena.alloc_aligned(odd_sizes[k], odd_aligns[k]);
            PK_CHECK(p != nullptr, "Odd alloc %d (%zu B) failed", k, odd_sizes[k]);
            if (p) {
                PK_CHECK((reinterpret_cast<uintptr_t>(p) % odd_aligns[k]) == 0u,
                         "Alignment check failed for align=%zu", odd_aligns[k]);
            }
        }
        /* Oversized allocation (> largest contiguous extent) returns nullptr cleanly */
        PK_CHECK(arena.alloc_aligned(mock_slab * 4u, 256u) == nullptr,
                 "Expected oversized alloc to return nullptr");
        arena.reset();
        PK_CHECK(arena.total_used_bytes() == 0u, "Expected reset() to clear used bytes");
    }

    /* 4d. Advisory /proc/meminfo parser & BE_PAGE_KINDS config helper */
    {
        const std::string fake_meminfo =
            "MemTotal:       131072000 kB\n"
            "MemFree:         20000000 kB\n"
            "MemAvailable:   115343360 kB\n"
            "Buffers:           500000 kB\n";
        uint64_t avail_b = 0;
        uint64_t total_b = 0;
        const bool ok = be_parse_proc_meminfo_text(fake_meminfo, &avail_b, &total_b);
        PK_CHECK(ok, "Expected /proc/meminfo parse to succeed");
        PK_CHECK(avail_b == 115343360ull * 1024ull, "MemAvailable parse mismatch");
        PK_CHECK(total_b == 131072000ull * 1024ull, "MemTotal parse mismatch");

        PK_CHECK(BePageKindConfig::parse_bool_env("1", false) == true, "parse_bool_env('1')");
        PK_CHECK(BePageKindConfig::parse_bool_env("0", true) == false, "parse_bool_env('0')");
        PK_CHECK(BePageKindConfig::parse_bool_env(nullptr, false) == false, "parse_bool_env(null)");

        /* Safe call on host (gracefully handles missing /proc/meminfo on non-Linux hosts) */
        const BeMemHeadroom h = be_gb10_probe_mem_headroom();
        (void)h;
    }
}

/* ============================================================================
 * Test 5: Live CUDA GPU Probe + Streaming Bandwidth Benchmark
 * ============================================================================ */
static void test_live_gpu_probe_and_bandwidth() {
#if BE_PK_HAS_CUDA
    std::printf("[Test 5] Live CUDA GPU probe + streaming bandwidth benchmark...\n");

    int dev_count = 0;
    const cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
    if (dev_err != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        std::printf("  [SKIP] No live CUDA device available (%s)\n", cudaGetErrorString(dev_err));
        return;
    }

    cudaDeviceProp prop{};
    PK_CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "cudaGetDeviceProperties failed");
    std::printf("  device: %s (sm_%d%d, SMs=%d, totalGlobalMem=%.2f GiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    const BeMemHeadroom hr = be_gb10_probe_mem_headroom();
    std::printf("  headroom: meminfo_ok=%d MemAvail=%.2f GiB | cuda_ok=%d cudaFree=%.2f GiB "
                "| carveout=%.2f GiB | advisory_max_slabs=%zu\n",
                hr.meminfo_ok ? 1 : 0,
                static_cast<double>(hr.mem_available_bytes) / (1024.0 * 1024.0 * 1024.0),
                hr.cuda_info_ok ? 1 : 0,
                static_cast<double>(hr.cuda_free_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(hr.display_carveout_bytes) / (1024.0 * 1024.0 * 1024.0),
                hr.advisory_max_slabs);

    BePageKindConfig cfg = BePageKindConfig::from_env();
    cfg.enabled          = true;
    cfg.num_anchors      = 32u;
    cfg.probe_passes     = 3u;
    cfg.run_bw_check     = true;
    cfg.bw_bench_warmup  = 2u;
    cfg.bw_bench_probes  = 5u; /* >= 3 probes, median reported */

    const size_t required_weight_slabs = 32u; /* 64 MiB single-kind arena */
    BePageKindStats stats{};
    BePageKindArena arena;
    const cudaError_t err = arena.init_from_gpu_probe(required_weight_slabs, cfg, &stats);
    PK_CHECK(err == cudaSuccess, "init_from_gpu_probe failed: %s", cudaGetErrorString(err));

    const double delta_pct = (stats.mixed_kind_gbps > 0.0)
        ? 100.0 * (stats.same_kind_gbps - stats.mixed_kind_gbps) / stats.mixed_kind_gbps
        : 0.0;

    std::printf("  probe_ms=%.2f probed=%zu retained=%zu dual_rank=%d cliff_stopped=%d mode=%u\n",
                stats.probe_ms, stats.total_probed_slabs, stats.retained_slabs,
                stats.dual_rank_detected ? 1 : 0, stats.cliff_stopped ? 1 : 0,
                stats.selected_mode);
    std::printf("  kind_a=%zu kind_b=%zu ambig=%zu mp_ratio=%.3f two_humps_sep=%.2f\n",
                stats.kind_a_slabs, stats.kind_b_slabs, stats.ambig_slabs,
                stats.mp_ratio, stats.two_humps_sep);
    std::printf("  diag: sigma1=%.2f sigma2=%.2f mp_ratio1=%.3f mp_ratio2=%.3f "
                "v_p10=%.3f v_p50=%.3f v_p90=%.3f sep1=%.2f sep2=%.2f "
                "clipped=(e=%zu,r=%zu,c=%zu)\n",
                stats.sigma_1, stats.sigma_2, stats.mp_ratio_1, stats.mp_ratio_2,
                stats.v_p10, stats.v_p50, stats.v_p90, stats.sep_1, stats.sep_2,
                stats.clipped_entries, stats.clipped_rows, stats.clipped_cols);
    std::printf("  stream_bw (median of %u probes, %u warmup): "
                "kind_a=%.2f GB/s | kind_b=%.2f GB/s | same_kind=%.2f GB/s | "
                "mixed_kind=%.2f GB/s (delta=%+.2f%%)\n",
                cfg.bw_bench_probes, cfg.bw_bench_warmup,
                stats.kind_a_gbps, stats.kind_b_gbps,
                stats.same_kind_gbps, stats.mixed_kind_gbps, delta_pct);

    PK_CHECK(arena.slab_count() >= 1u, "Expected retained slabs >= 1");
    PK_CHECK(stats.probe_ms > 0.0, "Expected positive probe_ms");
    if (stats.total_probed_slabs >= 8u) {
        PK_CHECK(stats.mixed_kind_gbps > 0.0, "Expected positive mixed_kind_gbps");
        PK_CHECK(stats.same_kind_gbps > 0.0, "Expected positive same_kind_gbps");
    }

    /* Verify odd-sized allocations from retained GPU slabs via HtoD + DtoH round-trip */
    const size_t odd_sizes[4]  = {137u, 317u, 1025u, 4097u};
    const size_t odd_aligns[4] = {16u, 64u, 256u, 4096u};
    for (int k = 0; k < 4; ++k) {
        void* d_ptr = arena.alloc_aligned(odd_sizes[k], odd_aligns[k]);
        PK_CHECK(d_ptr != nullptr, "Live GPU alloc_aligned(%zu, %zu) returned null",
                 odd_sizes[k], odd_aligns[k]);
        if (!d_ptr) continue;
        PK_CHECK((reinterpret_cast<uintptr_t>(d_ptr) % odd_aligns[k]) == 0u,
                 "Live GPU pointer alignment violation");

        std::vector<uint8_t> h_in(odd_sizes[k]);
        std::vector<uint8_t> h_out(odd_sizes[k], 0u);
        for (size_t i = 0; i < odd_sizes[k]; ++i) {
            h_in[i] = static_cast<uint8_t>((i * 29u + static_cast<size_t>(k) * 7u + 3u) & 0xFFu);
        }
        PK_CHECK(cudaMemcpy(d_ptr, h_in.data(), odd_sizes[k], cudaMemcpyHostToDevice) == cudaSuccess,
                 "cudaMemcpy HtoD failed");
        PK_CHECK(cudaMemcpy(h_out.data(), d_ptr, odd_sizes[k], cudaMemcpyDeviceToHost) == cudaSuccess,
                 "cudaMemcpy DtoH failed");
        PK_CHECK(std::memcmp(h_in.data(), h_out.data(), odd_sizes[k]) == 0,
                 "GPU round-trip data mismatch for size=%zu", odd_sizes[k]);
    }
#else
    std::printf("[Test 5] [SKIP] Host-only build (compile with nvcc for live GPU probe & BW test).\n");
#endif
}

/* ============================================================================
 * Test 6: Outlier-Contaminated Bimodal + Mode-2 Dual-Rank Behind Mode-1 Drift
 * ============================================================================ */
static void test_outlier_and_mode2_robustness() {
    std::printf("[Test 6] Robust SVD + EM (10x outliers + 10%% ambig + Mode-2 behind drift)...\n");

    const size_t M = 32u;
    const size_t N = 64u;
    BePageKindConfig cfg{};

    /* 6a. Bimodal 32x64 contaminated by 2 extreme 10x outlier target slabs,
     *     1 extreme 10x outlier anchor slab, 4 massive preemption spikes, and 6 ambiguous slabs */
    {
        DetRng rng(0x00711E41ull);
        std::vector<int> y(M);
        for (size_t i = 0; i < M; ++i) y[i] = (i % 2u == 0u) ? 1 : -1;

        /* 28 Kind A, 28 Kind B, 6 ambiguous (~10%), 2 extreme 10x outliers (truth = 0 -> excluded) */
        std::vector<int> z(N, 0);
        for (size_t j = 0; j < 28u; ++j) z[j] = 1;
        for (size_t j = 28u; j < 56u; ++j) z[j] = -1;
        for (size_t j = 56u; j < N; ++j) z[j] = 0;

        std::vector<double> L(M * N, 0.0);
        for (size_t i = 0; i < M; ++i) {
            const double row_drift = rng.normal(0.0, 20.0);
            for (size_t j = 0; j < N; ++j) {
                L[i * N + j] = 8500.0 + row_drift +
                               18.0 * static_cast<double>(y[i] * z[j]) +
                               rng.normal(0.0, 6.0);
            }
        }
        /* Inject 2 extreme 10x outlier target slabs (cols 62, 63: 4 KiB-fragmented / orthogonal) */
        for (size_t i = 0; i < M; ++i) {
            const double orth = (i < M / 2u) ? 1.0 : -1.0;
            L[i * N + 62u] += 2200.0 + 180.0 * orth + rng.normal(0.0, 90.0);
            L[i * N + 63u] += 1800.0 - 200.0 * orth + rng.normal(0.0, 110.0);
        }
        /* Inject 1 extreme 10x outlier anchor row (row 0) */
        for (size_t j = 0; j < N; ++j) {
            L[0u * N + j] += 1500.0 + rng.normal(0.0, 140.0);
        }
        /* Inject 4 single-entry 50x OS preemption spikes */
        L[3u * N + 7u]   += 5200.0;
        L[11u * N + 21u] += 4800.0;
        L[19u * N + 39u] += 6100.0;
        L[27u * N + 50u] += 5500.0;

        const BePageKindClassification cls =
            BePageKindClassifier::classify(L.data(), M, N, 24u, cfg);
        const double pure_acc = bimodal_accuracy(cls.labels, z);

        std::printf("  6a (10x outliers + 10%% ambig): mode=%u detected=%d mp1=%.2f mp2=%.2f "
                    "sep1=%.2f sep2=%.2f clipped=(e=%zu,r=%zu,c=%zu) pure_acc=%.2f%%\n",
                    cls.selected_mode, cls.dual_rank_detected ? 1 : 0,
                    cls.mp_ratio_1, cls.mp_ratio_2, cls.sep_1, cls.sep_2,
                    cls.clipped_entries, cls.clipped_rows, cls.clipped_cols,
                    pure_acc * 100.0);

        PK_CHECK(cls.dual_rank_detected,
                 "Outlier-contaminated bimodal matrix MUST still detect dual-rank");
        PK_CHECK(cls.two_humps_sep >= cfg.two_humps_min_sep,
                 "Outliers must not collapse TwoHumps separation (got %.2f)", cls.two_humps_sep);
        PK_CHECK(cls.clipped_entries > 0u || cls.clipped_rows > 0u || cls.clipped_cols > 0u,
                 "Expected MAD winsorization to clip injected 10x outliers");
        PK_CHECK(pure_acc >= 0.98,
                 "Expected >= 98%% accuracy on clean slabs under 10x outlier attack, got %.2f%%",
                 pure_acc * 100.0);
    }

    /* 6b. Mode-2 dual-rank hidden behind a stronger Mode-1 smooth thermal/spatial drift */
    {
        DetRng rng(0x30DE0002ull);
        /* Build orthogonal linear ramp u_ramp (length M) and v_ramp (length N) */
        std::vector<double> u_ramp(M);
        std::vector<double> v_ramp(N);
        for (size_t i = 0; i < M; ++i) {
            u_ramp[i] = (static_cast<double>(i) - 0.5 * static_cast<double>(M - 1u)) /
                        (0.5 * static_cast<double>(M - 1u));
        }
        for (size_t j = 0; j < N; ++j) {
            v_ramp[j] = (static_cast<double>(j) - 0.5 * static_cast<double>(N - 1u)) /
                        (0.5 * static_cast<double>(N - 1u));
        }

        /* Alternating bimodal ranks (nearly orthogonal to smooth linear ramp) */
        std::vector<int> y(M);
        std::vector<int> z(N);
        for (size_t i = 0; i < M; ++i) y[i] = ((i & 1u) == 0u) ? 1 : -1;
        for (size_t j = 0; j < N; ++j) z[j] = ((j & 1u) == 0u) ? 1 : -1;

        std::vector<double> row_drift(M);
        for (size_t i = 0; i < M; ++i) row_drift[i] = rng.normal(0.0, 15.0);

        std::vector<double> L(M * N, 0.0);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                /* Mode 1 drift: amplitude 52 -> sigma_1 ~ 780; Mode 2 rank: amplitude 15 -> sigma_2 ~ 678 */
                L[i * N + j] = 8800.0 + row_drift[i] +
                               52.0 * u_ramp[i] * v_ramp[j] +
                               15.0 * static_cast<double>(y[i] * z[j]) +
                               rng.normal(0.0, 4.5);
            }
        }

        const BePageKindClassification cls =
            BePageKindClassifier::classify(L.data(), M, N, 24u, cfg);
        const double acc = bimodal_accuracy(cls.labels, z);

        std::printf("  6b (Mode-2 behind Mode-1 drift): mode=%u sigma1=%.1f sigma2=%.1f "
                    "mp1=%.2f mp2=%.2f sep1=%.2f sep2=%.2f acc=%.2f%%\n",
                    cls.selected_mode, cls.sigma_1, cls.sigma_2,
                    cls.mp_ratio_1, cls.mp_ratio_2, cls.sep_1, cls.sep_2,
                    acc * 100.0);

        PK_CHECK(cls.dual_rank_detected, "Expected Mode-2 dual-rank detection behind Mode-1 drift");
        PK_CHECK(cls.selected_mode == 2u,
                 "Expected selected_mode == 2 (higher Ashman's D than linear drift), got %u",
                 cls.selected_mode);
        PK_CHECK(cls.sigma_1 > cls.sigma_2, "Expected drift sigma_1 > rank sigma_2");
        PK_CHECK(cls.sep_2 > cls.sep_1, "Expected sep_2 > sep_1");
        PK_CHECK(acc >= 0.98, "Expected >= 98%% accuracy on Mode-2 dual-rank, got %.2f%%", acc * 100.0);

        /* Incremental projection onto unseen slabs also contaminated by Mode-1 drift */
        std::vector<int>        fresh_truth(64u);
        std::vector<BePageKind> fresh_pred(64u);
        for (size_t k = 0; k < 64u; ++k) {
            fresh_truth[k] = (k < 32u) ? 1 : -1;
            const double drift_scale = (static_cast<double>(k) - 31.5) / 31.5;
            std::vector<double> col(M);
            for (size_t i = 0; i < M; ++i) {
                col[i] = 8800.0 + row_drift[i] +
                         52.0 * u_ramp[i] * drift_scale +
                         15.0 * static_cast<double>(y[i] * fresh_truth[k]) +
                         rng.normal(0.0, 4.5);
            }
            fresh_pred[k] = BePageKindClassifier::classify_projected_column(cls, col.data(), M, cfg);
        }
        const double proj_acc = bimodal_accuracy(fresh_pred, fresh_truth);
        std::printf("  6b incremental Mode-2 projection accuracy=%.2f%%\n", proj_acc * 100.0);
        PK_CHECK(proj_acc >= 0.98,
                 "Expected >= 98%% Mode-2 incremental projection accuracy, got %.2f%%",
                 proj_acc * 100.0);
    }

    /* 6c. Pure Gaussian noise + single massive preemption spike must NOT false-positive */
    {
        DetRng rng(0x5B1CE000ull);
        std::vector<double> L(M * N, 0.0);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                L[i * N + j] = 8500.0 + rng.normal(0.0, 10.0);
            }
        }
        L[5u * N + 17u] += 8000.0; /* Single massive outlier glitch */

        const BePageKindClassification cls =
            BePageKindClassifier::classify(L.data(), M, N, 0u, cfg);
        std::printf("  6c (noise + 8000 spike): detected=%d mp1=%.3f sep1=%.2f clipped_e=%zu\n",
                    cls.dual_rank_detected ? 1 : 0, cls.mp_ratio_1, cls.sep_1, cls.clipped_entries);
        PK_CHECK(!cls.dual_rank_detected,
                 "Pure noise + single preemption spike MUST NOT trigger false dual-rank detection");
    }
}

/* ============================================================================
 * Test 7: BeWeightPool RAII Alloc, Alignment, Seamless Fallback & Telemetry
 * ============================================================================ */
static void test_weight_pool_invariants() {
    std::printf("[Test 7] BeWeightPool RAII alloc/fallback/pretouch/telemetry invariants...\n");

    /* 7a. Flag & env config parsing */
    {
        const BeWeightPoolConfig c_pk = BeWeightPoolConfig::from_env_and_flag("page-kinds");
        const BeWeightPoolConfig c_up = BeWeightPoolConfig::from_env_and_flag("PAGE_KINDS");
        const BeWeightPoolConfig c_off = BeWeightPoolConfig::from_env_and_flag("off");
        PK_CHECK(c_pk.use_page_kinds && c_pk.page_kinds_cfg.enabled,
                 "Expected --fast-pages page-kinds to enable pool");
        PK_CHECK(c_up.use_page_kinds, "Expected case-insensitive PAGE_KINDS flag to enable pool");
        PK_CHECK(!c_off.use_page_kinds && !c_off.page_kinds_cfg.enabled,
                 "Expected --fast-pages off to disable pool");
    }

    /* 7b. External slabs arena + automatic seamless fallback + telemetry + move + free_all */
    {
        const size_t mock_slab = 64u * 1024u;
        std::vector<uint8_t> backing(mock_slab * 6u, 0u);
        /* 3 contiguous slabs [0, 1, 2] (192 KiB) + gap [3] + 1 isolated slab [4] (64 KiB) */
        std::vector<void*> slabs = {
            backing.data() + mock_slab * 2u,
            backing.data() + mock_slab * 4u,
            backing.data() + mock_slab * 0u,
            backing.data() + mock_slab * 1u
        };

        bloodengine::spark::BeWeightPool pool;
        pool.init_with_external_slabs(slabs, mock_slab, BePageKind::KIND_A, 256.4, 233.1);
        PK_CHECK(pool.page_kinds_active(), "Expected page_kinds_active == true");

        /* Odd-sized aligned allocations served strictly from arena */
        const size_t odd_sizes[4]  = {137u, 317u, 1025u, 4097u};
        const size_t odd_aligns[4] = {16u, 64u, 256u, 4096u};
        size_t expected_arena = 0u;
        for (int k = 0; k < 4; ++k) {
            void* p = pool.alloc_aligned(odd_sizes[k], odd_aligns[k]);
            PK_CHECK(p != nullptr, "Arena alloc_aligned(%zu, %zu) failed", odd_sizes[k], odd_aligns[k]);
            if (p) {
                PK_CHECK((reinterpret_cast<uintptr_t>(p) % odd_aligns[k]) == 0u,
                         "Arena alignment check failed for align=%zu", odd_aligns[k]);
                std::memset(p, 0xA0 + k, odd_sizes[k]);
                PK_CHECK(static_cast<const uint8_t*>(p)[odd_sizes[k] - 1u] == static_cast<uint8_t>(0xA0 + k),
                         "Arena memory write/read verify failed");
            }
            expected_arena += odd_sizes[k];
        }

        BeWeightPoolTelemetry t1 = pool.telemetry();
        PK_CHECK(t1.arena_bytes == expected_arena,
                 "Expected arena_bytes=%zu, got %zu", expected_arena, t1.arena_bytes);
        PK_CHECK(t1.fallback_bytes == 0u, "Expected 0 fallback_bytes before overflow");
        PK_CHECK(t1.arena_alloc_count == 4u && t1.fallback_alloc_count == 0u,
                 "Expected 4 arena allocs and 0 fallback allocs");

        /* Oversized allocation (> largest contiguous extent = 192 KiB) must seamlessly fall back */
        const size_t big_bytes = 200u * 1024u + 137u;
        void* p_big = pool.alloc_aligned(big_bytes, 4096u);
        PK_CHECK(p_big != nullptr, "Oversized alloc MUST seamlessly fall back (never refuse)");
        if (p_big) {
            PK_CHECK((reinterpret_cast<uintptr_t>(p_big) % 4096u) == 0u,
                     "Fallback 4096 B alignment violation");
#ifdef __CUDACC__
            uint8_t tail_byte = 0u;
            PK_CHECK(cudaMemset(p_big, 0x5C, big_bytes) == cudaSuccess,
                     "Fallback cudaMemset failed");
            PK_CHECK(cudaMemcpy(&tail_byte, static_cast<const uint8_t*>(p_big) + big_bytes - 1u,
                                1u, cudaMemcpyDeviceToHost) == cudaSuccess && tail_byte == 0x5Cu,
                     "Fallback device buffer write/read verify failed");
#else
            std::memset(p_big, 0x5Cu, big_bytes);
            PK_CHECK(static_cast<const uint8_t*>(p_big)[big_bytes - 1u] == 0x5Cu,
                     "Fallback buffer write/read verify failed");
#endif
        }

        /* Exhaust remaining arena capacity and force additional spills into fallback */
        size_t extra_total = 0u;
        for (int s = 0; s < 6; ++s) {
            const size_t sz = 60u * 1024u + static_cast<size_t>(s) * 137u;
            void* p = pool.alloc_aligned(sz, 256u);
            PK_CHECK(p != nullptr, "Spill alloc %d failed", s);
            if (p) {
                PK_CHECK((reinterpret_cast<uintptr_t>(p) % 256u) == 0u, "Spill alignment failed");
#ifdef __CUDACC__
                const uintptr_t p_addr = reinterpret_cast<uintptr_t>(p);
                const uintptr_t b_lo   = reinterpret_cast<uintptr_t>(backing.data());
                const uintptr_t b_hi   = b_lo + backing.size();
                if (p_addr >= b_lo && p_addr < b_hi) {
                    std::memset(p, 0x33u, sz);
                } else {
                    PK_CHECK(cudaMemset(p, 0x33, sz) == cudaSuccess, "Spill cudaMemset failed");
                }
#else
                std::memset(p, 0x33u, sz);
#endif
            }
            extra_total += sz;
        }

        /* Verify move semantics transfer ownership cleanly without double-free */
        bloodengine::spark::BeWeightPool moved_pool(std::move(pool));
        PK_CHECK(!pool.page_kinds_active(), "Moved-from pool must be empty");
        PK_CHECK(pool.telemetry().total_allocated_bytes == 0u,
                 "Moved-from pool telemetry must be zeroed");

        const BeWeightPoolTelemetry t2 = moved_pool.telemetry();
        char summary[256];
        t2.format_summary(summary, sizeof(summary));
        std::printf("  %s\n", summary);

        PK_CHECK(t2.arena_bytes > expected_arena, "Expected additional arena usage before spill");
        PK_CHECK(t2.fallback_bytes >= big_bytes, "Expected fallback_bytes >= oversized alloc");
        PK_CHECK(t2.fallback_alloc_count >= 2u, "Expected multiple seamless fallback allocs");
        PK_CHECK(t2.arena_bytes + t2.fallback_bytes == t2.total_allocated_bytes,
                 "Telemetry sum invariant failed");
        PK_CHECK(t2.total_allocated_bytes == expected_arena + big_bytes + extra_total,
                 "Expected exact total allocated bytes");
        PK_CHECK(std::fabs(t2.same_kind_gbps - 256.4) < 1e-6 &&
                 std::fabs(t2.mixed_kind_gbps - 233.1) < 1e-6,
                 "Expected preserved telemetry BW readings");
        PK_CHECK(t2.dual_rank_detected, "Expected dual_rank_detected == true in telemetry");

        /* 16-thread host weight pre-touch helper */
        std::vector<uint8_t> mmap_sim(4u * 1024u * 1024u + 317u, 0u);
        for (size_t p = 0; p * 4096u < mmap_sim.size(); ++p) {
            mmap_sim[p * 4096u] = static_cast<uint8_t>((p * 37u + 11u) & 0xFFu);
        }
        const BePretouchResult pt = moved_pool.pretouch_host_weights(mmap_sim.data(), mmap_sim.size());
        PK_CHECK(pt.pages_touched == 1025u,
                 "Expected 1025 pages touched for 4 MiB + 317 B, got %zu", pt.pages_touched);
        PK_CHECK(pt.checksum_xor != 0ull, "Expected non-zero pretouch XOR checksum");

        moved_pool.free_all();
        const BeWeightPoolTelemetry t3 = moved_pool.telemetry();
        PK_CHECK(!moved_pool.page_kinds_active(), "Expected inactive pool after free_all()");
        PK_CHECK(t3.arena_bytes == 0u && t3.fallback_bytes == 0u && t3.total_allocated_bytes == 0u,
                 "Expected zeroed telemetry after free_all()");
    }

    /* 7c. Disabled / advisory-only mode: never refuses a load */
    {
        BeWeightPoolConfig cfg{};
        cfg.use_page_kinds = false;
        bloodengine::spark::BeWeightPool pool;
        pool.init(16u * 1024u * 1024u, cfg);
        PK_CHECK(!pool.page_kinds_active(), "Disabled mode must not activate page-kinds arena");

        void* p = pool.alloc_aligned(4097u, 4096u);
        PK_CHECK(p != nullptr, "Disabled pool MUST still allocate via fallback");
        if (p) {
            PK_CHECK((reinterpret_cast<uintptr_t>(p) % 4096u) == 0u,
                     "Disabled fallback alignment check failed");
        }
        const BeWeightPoolTelemetry t = pool.telemetry();
        PK_CHECK(t.arena_bytes == 0u && t.fallback_bytes == 4097u && t.fallback_alloc_count == 1u,
                 "Disabled pool telemetry mismatch");
        pool.free_all();
    }
}

} // namespace

int main() {
    std::printf("=== BloodEngine GB10 Page Kinds Verification Suite ===\n");
    test_synthetic_bimodal_32x64();
    test_synthetic_unimodal_noise_32x64();
    test_synthetic_kernel70_ambiguous_budget();
    test_host_pretouch_watchdog_arena_headroom();
    test_live_gpu_probe_and_bandwidth();
    test_outlier_and_mode2_robustness();
    test_weight_pool_invariants();

    if (g_failures == 0) {
        std::printf("=== ALL TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED (%d check failures) ===\n", g_failures);
    return 1;
}
