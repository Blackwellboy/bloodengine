/*
 * test_page_kinds.cu — Unit & Live GB10 (sm_121a) Verification Suite for
 *                      `native/cuda/spark/spark_page_kinds.cuh`.
 *
 * Test coverage:
 *   1. Synthetic bimodal 32x64 matrix (Kind A/B + row/col drifts + Gaussian noise):
 *      verifies Rank-1 SVD + Marchenko-Pastur PASS and >= 98% classification accuracy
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
 *      `mixed-kind` GB/s over >= 3 probes after warmup, median reported) + live GPU
 *      `BePageKindArena::alloc_aligned` HtoD/DtoH round-trip verification.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "../spark/spark_page_kinds.cuh"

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
    cfg.probe_passes     = 2u;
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

    std::printf("  probe_ms=%.2f probed=%zu retained=%zu dual_rank=%d cliff_stopped=%d\n",
                stats.probe_ms, stats.total_probed_slabs, stats.retained_slabs,
                stats.dual_rank_detected ? 1 : 0, stats.cliff_stopped ? 1 : 0);
    std::printf("  kind_a=%zu kind_b=%zu ambig=%zu mp_ratio=%.3f two_humps_sep=%.2f\n",
                stats.kind_a_slabs, stats.kind_b_slabs, stats.ambig_slabs,
                stats.mp_ratio, stats.two_humps_sep);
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

} // namespace

int main() {
    std::printf("=== BloodEngine GB10 Page Kinds Verification Suite ===\n");
    test_synthetic_bimodal_32x64();
    test_synthetic_unimodal_noise_32x64();
    test_synthetic_kernel70_ambiguous_budget();
    test_host_pretouch_watchdog_arena_headroom();
    test_live_gpu_probe_and_bandwidth();

    if (g_failures == 0) {
        std::printf("=== ALL TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED (%d check failures) ===\n", g_failures);
    return 1;
}
