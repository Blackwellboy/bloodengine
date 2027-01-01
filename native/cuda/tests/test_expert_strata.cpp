/*
 * test_expert_strata.cpp — Standalone C++17 Verification Suite for BloodEngine Strata
 *                          3-Tier SSD Expert Offloading (`be_expert_strata.h`).
 *
 * Exercises:
 *   1. Odd/unaligned shapes (L=13, E=137, top_k=7, ragged 4096..65536 B across all 10 codecs,
 *      contiguous & multi-tensor extents at odd file offsets, bit-exact payload checks).
 *   2. GB10 UMA zero-RAM-explosion contract (ram_bytes == 0, peak hot + staging <= budget across
 *      10,000 simulated MoE steps, plus discrete-GPU opt-in RAM warm tier verification).
 *   3. W-TinyLFU scan resistance (24 hot working-set experts + 113 one-off cold flood -> >= 90%
 *      hot hit rate vs Naive LRU thrashing to 0%, plus working-set phase shift adaptation).
 *   4. GDSF cost-aware variable-size eviction + pinned-layer / pinned-expert immunity.
 *   5. LookaheadRouter async prefetch hit rate & bit-exact payload verification across L+1 and
 *      L+1..L+2 windows + Markov transition prefetching (with clean temp file cleanup on exit).
 *   6. Advisory memory planner never refuses tiny budgets (64 KiB / 4 KiB / 0 B -> streaming min).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include "be_expert_strata.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

#define STRATA_CHECK(cond, fmt, ...)                                                      \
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

struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed) noexcept : state(seed ? seed : 0xCAFEBABE12345678ULL) {}
    uint64_t next() noexcept {
        uint64_t x = state;
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        state = x;
        return x;
    }
    uint32_t next_u32(uint32_t bound) noexcept {
        return bound ? static_cast<uint32_t>(next() % bound) : 0u;
    }
};

/* Deterministic reference payload generator for any (layer, expert, extent, byte_offset). */
static void fill_pattern(
    uint8_t* dst, uint32_t len, uint32_t layer_idx, uint32_t expert_idx, uint32_t ext_idx
) noexcept {
    const uint64_t base = (static_cast<uint64_t>(layer_idx) << 40u) ^
                          (static_cast<uint64_t>(expert_idx) << 16u) ^
                          (static_cast<uint64_t>(ext_idx) * 0x9E3779B9ULL);
    uint32_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = splitmix64_val(base + i);
        memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < len) {
        const uint64_t v = splitmix64_val(base + i);
        memcpy(dst + i, &v, len - i);
    }
}

static bool verify_expert_payload(
    const BeStrataExpertDesc& desc, const uint8_t* actual_ptr
) noexcept {
    if (!actual_ptr || desc.extent_count == 0u) return false;
    std::vector<uint8_t> expected(desc.total_bytes, 0u);
    for (uint16_t k = 0u; k < desc.extent_count; ++k) {
        const BeStrataDiskExtent& ext = desc.extents[k];
        fill_pattern(expected.data() + ext.slot_offset,
                     static_cast<uint32_t>(ext.byte_length),
                     desc.layer_idx, desc.expert_idx, static_cast<uint32_t>(k));
    }
    return memcmp(actual_ptr, expected.data(), desc.total_bytes) == 0;
}

/* RAII temporary binary shard fixture guaranteeing clean file & directory deletion on exit. */
struct TempShardFixture {
    std::string                     dir_path;
    std::vector<std::string>        shard_paths;
    std::vector<BeStrataExpertDesc> descs;
    uint32_t                        num_layers        = 0u;
    uint32_t                        experts_per_layer = 0u;
    uint32_t                        max_expert_bytes  = 0u;
    uint64_t                        total_bytes       = 0u;

    ~TempShardFixture() { cleanup(); }

    void cleanup() noexcept {
        for (const auto& p : shard_paths) {
            (void)::unlink(p.c_str());
        }
        shard_paths.clear();
        if (!dir_path.empty()) {
            (void)::rmdir(dir_path.c_str());
            dir_path.clear();
        }
    }

    bool build_ragged_model(
        const char* tag,
        uint32_t    layers,
        uint32_t    experts_per_l,
        uint32_t    num_shards = 2u,
        bool        force_custom_sizes = false
    ) {
        cleanup();
        num_layers        = layers;
        experts_per_layer = experts_per_l;
        max_expert_bytes  = 0u;
        total_bytes       = 0u;

        char dpath[256];
        snprintf(dpath, sizeof(dpath), "/tmp/be_strata_%s_%d", tag, static_cast<int>(::getpid()));
        dir_path = dpath;
        (void)::mkdir(dir_path.c_str(), 0755);

        std::vector<std::vector<uint8_t>> shard_blobs(num_shards);
        /* Seed odd non-aligned header prefixes in each shard file (137 B, 317 B, 1025 B...). */
        static constexpr uint32_t kOddPrefixes[4] = { 137u, 317u, 1025u, 4097u };
        for (uint32_t s = 0u; s < num_shards; ++s) {
            shard_blobs[s].assign(kOddPrefixes[s % 4u], static_cast<uint8_t>(0xA5u ^ s));
        }

        const size_t total_exp = static_cast<size_t>(layers) * experts_per_l;
        descs.clear();
        descs.resize(total_exp);

        static constexpr uint32_t kRaggedSizes[10] = {
            4096u, 4111u, 8192u, 12345u, 16384u, 24577u, 32768u, 45056u, 57343u, 65536u
        };

        for (uint32_t l = 0u; l < layers; ++l) {
            for (uint32_t e = 0u; e < experts_per_l; ++e) {
                const uint32_t flat = l * experts_per_l + e;
                const uint32_t shard_idx = flat % num_shards;
                const BeStrataCodec primary_codec =
                    static_cast<BeStrataCodec>(flat % static_cast<uint32_t>(BeStrataCodec::COUNT));

                uint32_t target_sz = kRaggedSizes[(l * 7u + e * 3u) % 10u];
                if (force_custom_sizes) {
                    /* Used for GDSF test: even experts small 4 KiB high cost, odd experts large 64 KiB low cost. */
                    target_sz = ((e & 1u) == 0u) ? 4096u : 65536u;
                }

                BeStrataExpertDesc desc{};
                desc.layer_idx  = l;
                desc.expert_idx = e;
                desc.codec      = primary_codec;
                if (force_custom_sizes) {
                    desc.load_cost_us = ((e & 1u) == 0u) ? 120.0f : 45.0f;
                }

                auto& blob = shard_blobs[shard_idx];
                /* Exercise multi-tensor ragged extents (gate/up/down/scales/signs/scale2) on ~1/3
                 * of experts and single contiguous blobs on the rest! */
                if (!force_custom_sizes && (flat % 3u == 0u)) {
                    const uint32_t w_gate  = (target_sz * 30u) / 100u;
                    const uint32_t w_up    = (target_sz * 30u) / 100u;
                    const uint32_t w_down  = (target_sz * 30u) / 100u;
                    const uint32_t s_scale = (target_sz * 6u) / 100u;
                    const uint32_t s_sign  = (target_sz * 2u) / 100u;
                    const uint32_t s_sc2   = target_sz - (w_gate + w_up + w_down + s_scale + s_sign);

                    const BeStrataTensorRole roles[6] = {
                        BeStrataTensorRole::GATE_WEIGHT,
                        BeStrataTensorRole::UP_WEIGHT,
                        BeStrataTensorRole::DOWN_WEIGHT,
                        BeStrataTensorRole::GATE_SCALES,
                        BeStrataTensorRole::SIGNS,
                        BeStrataTensorRole::SCALE2
                    };
                    const uint32_t lens[6] = { w_gate, w_up, w_down, s_scale, s_sign, s_sc2 };
                    /* Mix codecs across tensors (e.g. NVFP4 weights + BF16 scales/scale2). */
                    const BeStrataCodec ext_codecs[6] = {
                        primary_codec,
                        primary_codec,
                        (primary_codec == BeStrataCodec::NVFP4) ? BeStrataCodec::MXFP8 : primary_codec,
                        BeStrataCodec::BF16,
                        BeStrataCodec::AFFINE,
                        BeStrataCodec::BF16
                    };

                    for (uint32_t k = 0u; k < 6u; ++k) {
                        if (lens[k] == 0u) continue;
                        /* Insert small odd inter-tensor gap (19 bytes) to stress unaligned offsets! */
                        blob.insert(blob.end(), 19u, static_cast<uint8_t>(0x5Au));
                        const uint64_t off = blob.size();
                        blob.resize(blob.size() + lens[k]);
                        fill_pattern(blob.data() + off, lens[k], l, e, k);
                        if (!desc.add_extent(shard_idx, off, lens[k], roles[k], ext_codecs[k], 4u, 1u)) {
                            return false;
                        }
                    }
                } else {
                    /* Insert odd 13-byte gap between consecutive experts to stress unaligned offsets. */
                    blob.insert(blob.end(), 13u, static_cast<uint8_t>(0x3Cu));
                    const uint64_t off = blob.size();
                    blob.resize(blob.size() + target_sz);
                    fill_pattern(blob.data() + off, target_sz, l, e, 0u);
                    if (!desc.add_extent(shard_idx, off, target_sz,
                                         BeStrataTensorRole::CONTIGUOUS_BLOB, primary_codec, 0u, 1u)) {
                        return false;
                    }
                }

                descs[flat] = desc;
                if (desc.total_bytes > max_expert_bytes) max_expert_bytes = desc.total_bytes;
                total_bytes += desc.total_bytes;
            }
        }

        shard_paths.resize(num_shards);
        for (uint32_t s = 0u; s < num_shards; ++s) {
            char spath[320];
            snprintf(spath, sizeof(spath), "%s/experts_shard_%u.bin", dir_path.c_str(), s);
            shard_paths[s] = spath;
            FILE* f = fopen(spath, "wb");
            if (!f) return false;
            const size_t wr = fwrite(shard_blobs[s].data(), 1u, shard_blobs[s].size(), f);
            fclose(f);
            if (wr != shard_blobs[s].size()) return false;
        }
        return true;
    }

    bool register_all(BeStrataStore& store) const {
        for (const auto& sp : shard_paths) {
            if (store.register_shard_file(sp.c_str()) < 0) return false;
        }
        for (const auto& d : descs) {
            if (!store.register_expert(d)) return false;
        }
        return true;
    }
};

/* Reference Naive LRU baseline for Test 3 scan-resistance comparison. */
struct NaiveLruSim {
    uint32_t capacity = 1u;
    std::list<uint64_t> lru;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> idx;

    explicit NaiveLruSim(uint32_t cap) : capacity(cap ? cap : 1u) {}

    bool access(uint64_t key) {
        auto it = idx.find(key);
        if (it != idx.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return true;
        }
        if (lru.size() >= capacity) {
            const uint64_t old = lru.back();
            lru.pop_back();
            idx.erase(old);
        }
        lru.push_front(key);
        idx[key] = lru.begin();
        return false;
    }
};

/* ============================================================================
 * TEST 1: Odd/Unaligned Shapes (L=13, E=137, top_k=7) & All 10 Codecs
 * ============================================================================ */
static void test_1_odd_shapes_all_10_codecs() {
    printf("[Test 1] Odd/unaligned shapes (L=13, E=137, top_k=7) & all 10 codecs...\n");

    /* Verify all 10 codecs are valid & distinct names. */
    STRATA_CHECK(static_cast<uint32_t>(BeStrataCodec::COUNT) == 10u, "expected 10 codecs");
    for (uint8_t c = 0u; c < static_cast<uint8_t>(BeStrataCodec::COUNT); ++c) {
        const BeStrataCodec codec = static_cast<BeStrataCodec>(c);
        STRATA_CHECK(be_strata_codec_valid(codec), "codec %u invalid", static_cast<unsigned>(c));
        const char* nm = be_strata_codec_name(codec);
        STRATA_CHECK(nm && strcmp(nm, "UNKNOWN") != 0, "codec %u missing name", static_cast<unsigned>(c));
    }

    TempShardFixture fix;
    STRATA_CHECK(fix.build_ragged_model("t1", 13u, 137u, 3u), "failed to build ragged shard fixture");

    BeStrataBudgetRequest req{};
    req.host_arch          = BeStrataHostArch::GB10_UMA;
    req.num_layers         = 13u;
    req.experts_per_layer  = 137u;
    req.top_k              = 7u;
    req.total_expert_bytes = fix.total_bytes;
    req.max_expert_bytes   = fix.max_expert_bytes;
    req.vram_budget_bytes  = 4ULL << 20; /* 4 MiB -> ~55 hot + 8 prefetch + 1 bounce */

    BeStrataStore store;
    STRATA_CHECK(store.init(req) == 0, "store.init failed");
    STRATA_CHECK(fix.register_all(store), "register_all failed");

    /* Attach a simulated device slot table mirror and verify zero-drift sync! */
    std::vector<int32_t> dev_mirror(13u * 137u, -99);
    store.attach_device_slot_table(dev_mirror.data());
    STRATA_CHECK(dev_mirror[0] == BE_STRATA_SLOT_MISS, "device mirror initial sync failed");

    uint32_t codec_verified[10] = {};
    uint32_t multi_tensor_verified = 0u;
    uint32_t contiguous_verified   = 0u;
    uint32_t min_sz_seen = UINT32_MAX;
    uint32_t max_sz_seen = 0u;

    /* Walk every layer 0..12 with top_k=7 covering all 10 codecs and both contiguous & multi-tensor! */
    for (uint32_t l = 0u; l < 13u; ++l) {
        uint32_t batch[7];
        for (uint32_t k = 0u; k < 7u; ++k) {
            batch[k] = (l * 11u + k * 19u) % 137u;
        }
        int32_t slots[7] = {};
        const uint8_t* ptrs[7] = {};
        STRATA_CHECK(store.materialize_batch(l, batch, 7u, slots, ptrs) == 0,
                     "materialize_batch failed at layer %u", l);

        for (uint32_t k = 0u; k < 7u; ++k) {
            const uint32_t eid = batch[k];
            const BeStrataExpertDesc& desc = fix.descs[l * 137u + eid];
            STRATA_CHECK(ptrs[k] != nullptr, "null ptr at L=%u E=%u", l, eid);
            STRATA_CHECK(verify_expert_payload(desc, ptrs[k]),
                         "payload mismatch at L=%u E=%u codec=%s extents=%u bytes=%u",
                         l, eid, be_strata_codec_name(desc.codec),
                         static_cast<unsigned>(desc.extent_count), desc.total_bytes);
            if (slots[k] >= 0) {
                STRATA_CHECK(store.host_slot_table()[l * 137u + eid] == slots[k], "h_slot_table mismatch");
                STRATA_CHECK(dev_mirror[l * 137u + eid] == slots[k], "d_slot_table mismatch");
            }
            codec_verified[static_cast<uint8_t>(desc.codec)]++;
            if (desc.extent_count > 1u) ++multi_tensor_verified;
            else ++contiguous_verified;
            if (desc.total_bytes < min_sz_seen) min_sz_seen = desc.total_bytes;
            if (desc.total_bytes > max_sz_seen) max_sz_seen = desc.total_bytes;
        }
    }

    for (uint32_t c = 0u; c < 10u; ++c) {
        STRATA_CHECK(codec_verified[c] > 0u, "codec %u (%s) not exercised",
                     c, be_strata_codec_name(static_cast<BeStrataCodec>(c)));
    }
    STRATA_CHECK(multi_tensor_verified > 0u && contiguous_verified > 0u,
                 "expected both multi-tensor (%u) and contiguous (%u) experts",
                 multi_tensor_verified, contiguous_verified);
    STRATA_CHECK(min_sz_seen >= 4096u && max_sz_seen <= 65536u && min_sz_seen < max_sz_seen,
                 "expected ragged byte range 4096..65536, got %u..%u", min_sz_seen, max_sz_seen);

    /* Verify O(K) lock-free resolve_batch matches h_slot_table exactly. */
    uint32_t probe_ids[7] = { 0u, 19u, 38u, 57u, 76u, 95u, 136u };
    int32_t  res_slots[7] = {};
    uint32_t res_misses[7] = {};
    const uint32_t n_miss = store.resolve_batch(0u, probe_ids, 7u, res_slots, res_misses);
    uint32_t expected_miss = 0u;
    for (uint32_t k = 0u; k < 7u; ++k) {
        const int32_t hval = store.host_slot_table()[probe_ids[k]];
        STRATA_CHECK(res_slots[k] == hval, "resolve_batch slot mismatch at k=%u", k);
        if (hval < 0) ++expected_miss;
    }
    STRATA_CHECK(n_miss == expected_miss, "resolve_batch miss count mismatch (%u vs %u)", n_miss, expected_miss);

    printf("  PASS: all 10 codecs verified bit-exact (multi_tensor=%u, contiguous=%u, size=%u..%u B)\n",
           multi_tensor_verified, contiguous_verified, min_sz_seen, max_sz_seen);
}

/* ============================================================================
 * TEST 2: GB10 UMA Zero-RAM-Explosion Contract (10,000 MoE Steps)
 * ============================================================================ */
static void test_2_gb10_uma_zero_ram_explosion() {
    printf("[Test 2] GB10 UMA zero-RAM-explosion contract (10,000 MoE steps)...\n");

    TempShardFixture fix;
    STRATA_CHECK(fix.build_ragged_model("t2", 13u, 137u, 2u), "failed to build fixture");

    const uint64_t kBudgetBytes = 4ULL << 20; /* 4 MiB hard ceiling */
    BeStrataBudgetRequest req{};
    req.host_arch          = BeStrataHostArch::GB10_UMA;
    req.num_layers         = 13u;
    req.experts_per_layer  = 137u;
    req.top_k              = 7u;
    req.total_expert_bytes = fix.total_bytes;
    req.max_expert_bytes   = fix.max_expert_bytes;
    req.vram_budget_bytes  = kBudgetBytes;
    /* Deliberately pass opt-in RAM on UMA with allow_ram_on_uma=false to prove UMA overrides to 0! */
    req.opt_in_ram_bytes   = 32ULL << 20;
    req.allow_ram_on_uma   = false;

    const BeStrataBudgetPlan plan = be_strata_plan_budget(req);
    STRATA_CHECK(plan.ram_slots == 0u && plan.ram_bytes_planned == 0u,
                 "GB10 UMA must enforce ram_bytes == 0, got %llu B (%u slots)",
                 static_cast<unsigned long long>(plan.ram_bytes_planned), plan.ram_slots);
    STRATA_CHECK(plan.advisory_warning, "expected advisory warning when opt_in_ram_bytes ignored on UMA");
    STRATA_CHECK(plan.vram_bytes_planned + plan.staging_bytes_planned <= kBudgetBytes,
                 "planned vram+staging (%llu) exceeded budget (%llu)",
                 static_cast<unsigned long long>(plan.vram_bytes_planned + plan.staging_bytes_planned),
                 static_cast<unsigned long long>(kBudgetBytes));

    BeStrataStore store;
    STRATA_CHECK(store.init_with_plan(plan, 13u, 137u, false) == 0, "store init failed");
    STRATA_CHECK(fix.register_all(store), "register_all failed");

    XorShift64 rng(0xB100DE0012345678ULL);
    uint32_t spot_checked = 0u;
    for (uint32_t step = 0u; step < 10000u; ++step) {
        const uint32_t l = step % 13u;
        uint32_t batch[7];
        for (uint32_t k = 0u; k < 7u; ++k) {
            /* Zipfian hot bias (70% hot working set of 4 experts/layer, 30% cold tail). */
            if (rng.next_u32(100u) < 70u) {
                batch[k] = (l * 3u + rng.next_u32(4u)) % 137u;
            } else {
                batch[k] = rng.next_u32(137u);
            }
        }
        int32_t slots[7] = {};
        const uint8_t* ptrs[7] = {};
        const int rc = store.materialize_batch(l, batch, 7u, slots, ptrs);
        STRATA_CHECK(rc == 0, "materialize_batch failed at step %u (rc=%d)", step, rc);

        if ((step % 500u) == 0u) {
            for (uint32_t k = 0u; k < 7u; ++k) {
                const BeStrataExpertDesc& desc = fix.descs[l * 137u + batch[k]];
                STRATA_CHECK(verify_expert_payload(desc, ptrs[k]),
                             "payload corruption at step %u L=%u E=%u", step, l, batch[k]);
                ++spot_checked;
            }
            const BeStrataStats& st = store.stats();
            STRATA_CHECK(st.peak_ram_bytes == 0u && st.current_ram_bytes == 0u,
                         "GB10 UMA RAM exploded at step %u: peak_ram=%llu",
                         step, static_cast<unsigned long long>(st.peak_ram_bytes));
            STRATA_CHECK(st.peak_vram_bytes + st.peak_staging_bytes <= kBudgetBytes,
                         "peak vram+staging (%llu) exceeded budget (%llu) at step %u",
                         static_cast<unsigned long long>(st.peak_vram_bytes + st.peak_staging_bytes),
                         static_cast<unsigned long long>(kBudgetBytes), step);
        }
    }

    const BeStrataStats& fin = store.stats();
    STRATA_CHECK(fin.peak_ram_bytes == 0u, "final peak_ram_bytes != 0");
    STRATA_CHECK(fin.peak_vram_bytes + fin.peak_staging_bytes <= kBudgetBytes,
                 "final peak vram+staging exceeded budget");
    STRATA_CHECK(fin.lookups == 70000u, "expected 70,000 lookups, got %llu",
                 static_cast<unsigned long long>(fin.lookups));
    STRATA_CHECK(fin.hit_rate() > 0.50, "expected strong Zipfian hit rate > 50%%, got %.2f%%",
                 fin.hit_rate() * 100.0);

    /* Positive test: discrete-VRAM host opt-in RAM warm tier (--expert-ram-mb). */
    BeStrataBudgetRequest dreq = req;
    dreq.host_arch         = BeStrataHostArch::DISCRETE_GPU;
    dreq.vram_budget_bytes = 2ULL << 20; /* 2 MiB VRAM */
    dreq.opt_in_ram_bytes  = 8ULL << 20; /* 8 MiB warm RAM tier */
    const BeStrataBudgetPlan dplan = be_strata_plan_budget(dreq);
    STRATA_CHECK(dplan.ram_slots > 0u && dplan.ram_bytes_planned <= dreq.opt_in_ram_bytes,
                 "discrete GPU opt-in RAM tier failed to plan");
    BeStrataStore dstore;
    STRATA_CHECK(dstore.init_with_plan(dplan, 13u, 137u, false) == 0, "discrete store init failed");
    STRATA_CHECK(fix.register_all(dstore), "discrete register_all failed");
    for (uint32_t round = 0u; round < 6u; ++round) {
        for (uint32_t e = 0u; e < 64u; e += 4u) {
            uint32_t b[4] = { e, e + 1u, e + 2u, e + 3u };
            int32_t sl[4] = {};
            const uint8_t* pt[4] = {};
            STRATA_CHECK(dstore.materialize_batch(0u, b, 4u, sl, pt) == 0, "discrete batch failed");
            for (uint32_t k = 0u; k < 4u; ++k) {
                STRATA_CHECK(verify_expert_payload(fix.descs[b[k]], pt[k]),
                             "discrete RAM-tier payload mismatch");
            }
        }
    }
    STRATA_CHECK(dstore.stats().ram_hits > 0u, "expected discrete-GPU warm RAM tier hits > 0");

    printf("  PASS: 10,000 steps (%llu lookups, %.1f%% hit rate, peak_ram=0 B, peak_vram+stg=%llu/%llu B, spot_ok=%u, discrete_ram_hits=%llu)\n",
           static_cast<unsigned long long>(fin.lookups), fin.hit_rate() * 100.0,
           static_cast<unsigned long long>(fin.peak_vram_bytes + fin.peak_staging_bytes),
           static_cast<unsigned long long>(kBudgetBytes), spot_checked,
           static_cast<unsigned long long>(dstore.stats().ram_hits));
}

/* ============================================================================
 * TEST 3: W-TinyLFU Scan Resistance (24 Hot + 113 Cold Flood vs Naive LRU)
 * ============================================================================ */
static void test_3_wtinylfu_scan_resistance() {
    printf("[Test 3] W-TinyLFU scan resistance (24 hot + 113 cold flood vs Naive LRU)...\n");

    const uint32_t kLayers   = 6u; /* L=0 hosts hot working set; L=0..5 host distinct 1-off cold floods */
    const uint32_t kExperts  = 137u;
    const uint32_t kHotCount = 24u;
    const uint32_t kColdCnt  = kExperts - kHotCount; /* 113 one-off cold experts per flood cycle */
    const uint32_t kHotSlots = 24u; /* Exact working-set capacity: zero slack! */

    TempShardFixture fix;
    STRATA_CHECK(fix.build_ragged_model("t3", kLayers, kExperts, 2u), "failed to build fixture");

    BeStrataBudgetPlan plan{};
    plan.streaming_mode        = true;
    plan.slot_stride_bytes     = be_strata_align_up_u32(fix.max_expert_bytes, BE_STRATA_PAGE_ALIGN);
    plan.hot_slots             = kHotSlots;
    plan.protected_slots       = 19u;
    plan.probation_slots       = 5u;
    plan.ram_slots             = 0u;
    plan.prefetch_slots        = 8u; /* Holds rejected transient scans without touching hot pool */
    plan.bounce_slots          = 1u;
    plan.vram_bytes_planned    = static_cast<uint64_t>(plan.hot_slots) * plan.slot_stride_bytes;
    plan.staging_bytes_planned = static_cast<uint64_t>(plan.prefetch_slots + 1u) * plan.slot_stride_bytes;
    plan.total_experts         = kLayers * kExperts;

    BeStrataStore store;
    STRATA_CHECK(store.init_with_plan(plan, kLayers, kExperts, false) == 0, "store init failed");
    STRATA_CHECK(fix.register_all(store), "register_all failed");

    NaiveLruSim naive_lru(kHotSlots);

    /* Warm up the 24 hot experts on layer 0 (3 rounds so all 24 enter VRAM & establish frequency). */
    for (uint32_t r = 0u; r < 3u; ++r) {
        for (uint32_t e = 0u; e < kHotCount; ++e) {
            int32_t sl = -1;
            const uint8_t* ptr = nullptr;
            STRATA_CHECK(store.materialize_batch(0u, &e, 1u, &sl, &ptr) == 0, "warmup failed");
            (void)naive_lru.access(be_strata_make_key(0u, e));
        }
    }

    /* Repeatedly flood 113 genuine one-off cold experts per cycle (565 distinct cold experts across
     * layers 0..4!) and measure hot working-set residency vs Naive LRU thrashing! */
    uint64_t wtinylfu_hot_hits = 0u;
    uint64_t lru_hot_hits      = 0u;
    uint64_t total_hot_probes  = 0u;

    for (uint32_t cycle = 0u; cycle < 5u; ++cycle) {
        const uint32_t cold_layer = cycle;
        for (uint32_t c = 0u; c < kColdCnt; ++c) {
            const uint32_t cold_e = kHotCount + c;
            int32_t sl = -1;
            const uint8_t* ptr = nullptr;
            STRATA_CHECK(store.materialize_batch(cold_layer, &cold_e, 1u, &sl, &ptr) == 0, "cold flood failed");
            STRATA_CHECK(verify_expert_payload(fix.descs[cold_layer * kExperts + cold_e], ptr),
                         "scan-rejected transient cold expert payload mismatch (L=%u E=%u)",
                         cold_layer, cold_e);
            (void)naive_lru.access(be_strata_make_key(cold_layer, cold_e));
        }

        /* Probe all 24 hot experts: measure resident hit rate BEFORE materialize re-warms them! */
        for (uint32_t h = 0u; h < kHotCount; ++h) {
            int32_t pre_slot = -1;
            (void)store.resolve_batch(0u, &h, 1u, &pre_slot, static_cast<uint32_t*>(nullptr));
            if (pre_slot >= 0) ++wtinylfu_hot_hits;

            if (naive_lru.access(be_strata_make_key(0u, h))) ++lru_hot_hits;
            ++total_hot_probes;

            int32_t sl = -1;
            const uint8_t* ptr = nullptr;
            STRATA_CHECK(store.materialize_batch(0u, &h, 1u, &sl, &ptr) == 0, "hot probe failed");
            STRATA_CHECK(verify_expert_payload(fix.descs[h], ptr), "hot expert payload corrupted");
        }
        for (uint32_t h = 0u; h < kHotCount; ++h) {
            int32_t sl = -1;
            const uint8_t* ptr = nullptr;
            STRATA_CHECK(store.materialize_batch(0u, &h, 1u, &sl, &ptr) == 0, "hot refresh failed");
        }
    }

    const double wtinylfu_rate = static_cast<double>(wtinylfu_hot_hits) / static_cast<double>(total_hot_probes);
    const double lru_rate      = static_cast<double>(lru_hot_hits) / static_cast<double>(total_hot_probes);
    STRATA_CHECK(wtinylfu_rate >= 0.90,
                 "W-TinyLFU hot hit rate %.2f%% < 90.0%% required!", wtinylfu_rate * 100.0);
    STRATA_CHECK(lru_rate < 0.05,
                 "expected Naive LRU to thrash (< 5%%), got %.2f%%", lru_rate * 100.0);
    STRATA_CHECK(store.stats().rejections > 0u, "expected W-TinyLFU scan rejections > 0");

    /* Phase-shift test: switch permanently to a NEW working set (layer 5, experts 50..73) and
     * verify periodic CMS halving smoothly admits the new hot set to >= 90% residency! */
    for (uint32_t round = 0u; round < 35u; ++round) {
        for (uint32_t e = 50u; e < 74u; ++e) {
            int32_t sl = -1;
            const uint8_t* ptr = nullptr;
            STRATA_CHECK(store.materialize_batch(5u, &e, 1u, &sl, &ptr) == 0, "phase shift failed");
        }
    }
    uint32_t new_hot_resident = 0u;
    for (uint32_t e = 50u; e < 74u; ++e) {
        if (store.host_slot_table()[5u * kExperts + e] >= 0) ++new_hot_resident;
    }
    STRATA_CHECK(new_hot_resident >= 22u,
                 "phase shift failed to adapt: only %u/24 new hot experts resident", new_hot_resident);

    printf("  PASS: W-TinyLFU hot hit=%.1f%% vs Naive LRU=%.1f%% (rejections=%llu, phase_shift=%u/24)\n",
           wtinylfu_rate * 100.0, lru_rate * 100.0,
           static_cast<unsigned long long>(store.stats().rejections), new_hot_resident);
}

/* ============================================================================
 * TEST 4: GDSF Cost-Aware Variable-Size Eviction & Pinned-Layer Immunity
 * ============================================================================ */
static void test_4_gdsf_and_pinning() {
    printf("[Test 4] GDSF cost-aware variable-size eviction & pinned-layer immunity...\n");

    /* Part A: GDSF variable-size & cost-aware eviction (4 KiB high-cost vs 64 KiB low-cost). */
    TempShardFixture fix_a;
    STRATA_CHECK(fix_a.build_ragged_model("t4a", 1u, 32u, 1u, /*force_custom_sizes=*/true),
                 "failed to build GDSF fixture");
    /* Even experts (0,2,...,30): 4 KiB, load_cost_us = 120.0 -> density = 30.0 us/KiB
     * Odd experts  (1,3,...,31): 64 KiB, load_cost_us = 45.0 -> density = 0.703 us/KiB */

    BeStrataBudgetPlan plan_a{};
    plan_a.streaming_mode        = true;
    plan_a.slot_stride_bytes     = 65536u;
    plan_a.hot_slots             = 16u;
    plan_a.protected_slots       = 12u;
    plan_a.probation_slots       = 4u;
    plan_a.ram_slots             = 0u;
    plan_a.prefetch_slots        = 4u;
    plan_a.bounce_slots          = 1u;
    plan_a.vram_bytes_planned    = 16ULL * 65536ULL;
    plan_a.staging_bytes_planned = 5ULL * 65536ULL;
    plan_a.total_experts         = 32u;

    BeStrataStore store_a;
    STRATA_CHECK(store_a.init_with_plan(plan_a, 1u, 32u, false) == 0, "store_a init failed");
    STRATA_CHECK(fix_a.register_all(store_a), "store_a register_all failed");

    /* Fill all 16 slots first with the 16 HUGE cheap odd experts (1,3,...,31), accessed twice. */
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t e = 1u; e < 32u; e += 2u) {
            int32_t sl = -1;
            const uint8_t* ptr = nullptr;
            STRATA_CHECK(store_a.materialize_batch(0u, &e, 1u, &sl, &ptr) == 0, "gdsf big load failed");
        }
    }
    /* Now interleave equal-frequency accesses to all 16 SMALL high-cost even experts + 16 HUGE odd. */
    for (uint32_t round = 0u; round < 6u; ++round) {
        for (uint32_t e = 0u; e < 32u; ++e) {
            int32_t sl = -1;
            const uint8_t* ptr = nullptr;
            STRATA_CHECK(store_a.materialize_batch(0u, &e, 1u, &sl, &ptr) == 0, "gdsf mix failed");
        }
    }

    uint32_t small_resident = 0u;
    uint32_t large_resident = 0u;
    for (uint32_t e = 0u; e < 32u; ++e) {
        if (store_a.host_slot_table()[e] >= 0) {
            if ((e & 1u) == 0u) ++small_resident;
            else ++large_resident;
        }
    }
    STRATA_CHECK(small_resident >= 14u && small_resident > large_resident * 4u,
                 "GDSF failed to prefer small high-cost experts: small=%u/16, large=%u/16",
                 small_resident, large_resident);

    /* Part B: Pinned-layer (L0) & pinned-expert (L1, E5) immunity under heavy eviction flood. */
    TempShardFixture fix_b;
    STRATA_CHECK(fix_b.build_ragged_model("t4b", 6u, 8u, 2u), "failed to build pin fixture");

    BeStrataBudgetPlan plan_b{};
    plan_b.streaming_mode        = true;
    plan_b.slot_stride_bytes     = 65536u;
    plan_b.hot_slots             = 16u; /* 8 slots for pinned L0 + 1 slot for pinned (1,5) + 7 dynamic */
    plan_b.protected_slots       = 12u;
    plan_b.probation_slots       = 4u;
    plan_b.ram_slots             = 0u;
    plan_b.prefetch_slots        = 4u;
    plan_b.bounce_slots          = 1u;
    plan_b.vram_bytes_planned    = 16ULL * 65536ULL;
    plan_b.staging_bytes_planned = 5ULL * 65536ULL;
    plan_b.total_experts         = 48u;

    BeStrataStore store_b;
    STRATA_CHECK(store_b.init_with_plan(plan_b, 6u, 8u, false) == 0, "store_b init failed");
    STRATA_CHECK(fix_b.register_all(store_b), "store_b register_all failed");

    store_b.pin_layer(0u);
    store_b.pin_expert(1u, 5u);
    const uint32_t preloaded = store_b.preload_pinned();
    STRATA_CHECK(preloaded == 9u, "expected 9 pinned experts preloaded (8 in L0 + (1,5)), got %u", preloaded);

    /* Flood layers 1..5 heavily (500 rounds). */
    for (uint32_t r = 0u; r < 500u; ++r) {
        const uint32_t l = 1u + (r % 5u);
        uint32_t batch[4] = { (r * 3u) % 8u, (r * 3u + 1u) % 8u, (r * 3u + 2u) % 8u, (r * 3u + 3u) % 8u };
        int32_t sl[4] = {};
        const uint8_t* pt[4] = {};
        STRATA_CHECK(store_b.materialize_batch(l, batch, 4u, sl, pt) == 0, "flood batch failed");
    }

    /* Verify 100% of pinned L0 experts and (1,5) survived with 0 misses and bit-exact payloads! */
    uint32_t l0_ids[8] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
    int32_t  l0_slots[8] = {};
    uint32_t l0_misses[8] = {};
    const uint32_t l0_miss_cnt = store_b.resolve_batch(0u, l0_ids, 8u, l0_slots, l0_misses);
    STRATA_CHECK(l0_miss_cnt == 0u, "pinned layer 0 suffered %u evictions!", l0_miss_cnt);
    for (uint32_t e = 0u; e < 8u; ++e) {
        STRATA_CHECK(l0_slots[e] >= 0, "pinned L0 E%u missing", e);
        STRATA_CHECK(verify_expert_payload(fix_b.descs[e], store_b.slot_ptr(l0_slots[e])),
                     "pinned L0 E%u payload corrupted", e);
    }
    const int32_t pin_1_5_slot = store_b.host_slot_table()[1u * 8u + 5u];
    STRATA_CHECK(pin_1_5_slot >= 0, "pinned expert (1,5) was evicted!");
    STRATA_CHECK(verify_expert_payload(fix_b.descs[1u * 8u + 5u], store_b.slot_ptr(pin_1_5_slot)),
                 "pinned expert (1,5) payload corrupted");

    printf("  PASS: GDSF small_4K=%u/16 vs large_64K=%u/16; pinned L0 (8/8) + (1,5) 100%% immune\n",
           small_resident, large_resident);
}

/* ============================================================================
 * TEST 5: LookaheadRouter Async Prefetch Hit Rate & Bit-Exact Payloads
 * ============================================================================ */
static void test_5_lookahead_router_prefetch() {
    printf("[Test 5] LookaheadRouter async prefetch hit rate & bit-exact verification...\n");

    std::string temp_dir_to_verify_gone;
    {
        TempShardFixture fix;
        STRATA_CHECK(fix.build_ragged_model("t5", 13u, 137u, 3u), "failed to build fixture");
        temp_dir_to_verify_gone = fix.dir_path;

        BeStrataBudgetRequest req{};
        req.host_arch          = BeStrataHostArch::GB10_UMA;
        req.num_layers         = 13u;
        req.experts_per_layer  = 137u;
        req.top_k              = 7u;
        req.total_expert_bytes = fix.total_bytes;
        req.max_expert_bytes   = fix.max_expert_bytes;
        req.vram_budget_bytes  = 6ULL << 20; /* 6 MiB -> ~80 hot + 14 prefetch + 1 bounce */
        req.prefetch_slots     = 14u;        /* Room for L+1 (7) + L+2 (7) multi-layer window! */

        BeStrataStore store;
        STRATA_CHECK(store.init(req, /*enable_async_prefetch_worker=*/true) == 0, "store init failed");
        STRATA_CHECK(fix.register_all(store), "register_all failed");

        BeStrataLookaheadRouter router;
        router.init(&store, 13u, 137u, /*lookahead_window=*/2u);

        /* Deterministic routing schedule across all 13 layers (distinct cold experts per layer). */
        uint32_t route[13][7];
        for (uint32_t l = 0u; l < 13u; ++l) {
            for (uint32_t k = 0u; k < 7u; ++k) {
                route[l][k] = (l * 10u + k * 17u + 3u) % 137u;
            }
        }

        /* Pass 1: Explicit multi-layer LookaheadRouter (L+1 and L+2) overlapped with compute! */
        uint32_t zero_extra_io_layers = 0u;
        for (uint32_t l = 0u; l < 13u; ++l) {
            if (l > 0u) {
                /* Layer l arrives: collect_prefetches(l) promotes ready prefetches into VRAM! */
                const uint32_t promoted = router.collect(l);
                STRATA_CHECK(promoted > 0u, "layer %u expected promoted prefetches > 0", l);

                /* Verify resolve_batch sees 0 misses right after collect_prefetches(l)! */
                int32_t slots[7] = {};
                uint32_t misses[7] = {};
                const uint32_t n_miss = store.resolve_batch(l, route[l], 7u, slots, misses);
                STRATA_CHECK(n_miss == 0u, "layer %u had %u misses after collect_prefetches!", l, n_miss);

                /* Verify 0 extra disk reads during materialize_batch(l) AND bit-exact payloads! */
                const uint64_t reads_before = store.stats().ssd_reads_issued;
                const uint8_t* ptrs[7] = {};
                STRATA_CHECK(store.materialize_batch(l, route[l], 7u, slots, ptrs) == 0,
                             "materialize_batch L=%u failed", l);
                const uint64_t reads_after = store.stats().ssd_reads_issued;
                if (reads_after == reads_before) ++zero_extra_io_layers;
                STRATA_CHECK(reads_after == reads_before,
                             "layer %u triggered %llu extra disk reads after prefetch!",
                             l, static_cast<unsigned long long>(reads_after - reads_before));

                for (uint32_t k = 0u; k < 7u; ++k) {
                    const BeStrataExpertDesc& desc = fix.descs[l * 137u + route[l][k]];
                    STRATA_CHECK(verify_expert_payload(desc, ptrs[k]),
                                 "prefetched payload mismatch at L=%u E=%u", l, route[l][k]);
                }
            } else {
                int32_t slots[7] = {};
                const uint8_t* ptrs[7] = {};
                STRATA_CHECK(store.materialize_batch(0u, route[0], 7u, slots, ptrs) == 0,
                             "layer 0 materialize failed");
            }

            /* Record transitions for Markov test AND enqueue multi-layer lookahead window L+1..L+2! */
            router.observe_routing(l, route[l], 7u);
            if (l + 1u < 13u) {
                const uint32_t* win_ptrs[2] = {
                    route[l + 1u],
                    (l + 2u < 13u) ? route[l + 2u] : nullptr
                };
                const uint32_t win_cnts[2] = { 7u, (l + 2u < 13u) ? 7u : 0u };
                const uint32_t win_len = (l + 2u < 13u) ? 2u : 1u;
                (void)router.prefetch_window(l, win_ptrs, win_cnts, win_len);
            }
        }

        STRATA_CHECK(zero_extra_io_layers == 12u,
                     "expected all 12 prefetched layers to execute with 0 extra disk I/O, got %u/12",
                     zero_extra_io_layers);
        const BeStrataStats& st1 = store.stats();
        STRATA_CHECK(st1.prefetch_enqueued >= 80u, "expected >= 80 prefetches enqueued, got %llu",
                     static_cast<unsigned long long>(st1.prefetch_enqueued));
        STRATA_CHECK(st1.prefetch_hit_rate() >= 0.95,
                     "expected prefetch hit rate >= 95%%, got %.2f%%", st1.prefetch_hit_rate() * 100.0);

        /* Pass 2: Verify Markov transition lookahead works automatically on cold unseen route! */
        uint32_t markov_route[13][7];
        for (uint32_t l = 0u; l < 13u; ++l) {
            for (uint32_t k = 0u; k < 7u; ++k) {
                markov_route[l][k] = (l * 10u + k * 17u + 71u) % 137u;
            }
        }
        /* Train Markov table on 2 sweeps, then evict by resetting a fresh store? No, observe directly! */
        router.reset_sequence();
        for (uint32_t l = 0u; l < 13u; ++l) router.observe_routing(l, markov_route[l], 7u);
        router.reset_sequence();
        uint32_t markov_enqueued = 0u;
        for (uint32_t l = 0u; l + 1u < 13u; ++l) {
            markov_enqueued += router.prefetch_from_markov(l, markov_route[l], 7u, 7u);
            (void)router.collect(l + 1u);
            for (uint32_t k = 0u; k < 7u; ++k) {
                const int32_t sl = store.host_slot_table()[(l + 1u) * 137u + markov_route[l + 1u][k]];
                STRATA_CHECK(sl >= 0, "Markov prefetched expert L=%u E=%u not in VRAM!",
                             l + 1u, markov_route[l + 1u][k]);
                if (sl >= 0) {
                    STRATA_CHECK(verify_expert_payload(fix.descs[(l + 1u) * 137u + markov_route[l + 1u][k]],
                                                       store.slot_ptr(sl)),
                                 "Markov prefetched payload mismatch!");
                }
            }
        }
        STRATA_CHECK(markov_enqueued > 0u, "expected Markov lookahead to enqueue cold experts");

        printf("  PASS: prefetch_enq=%llu, prefetch_hits=%llu (%.1f%%), 0-IO layers=%u/12, markov_enq=%u\n",
               static_cast<unsigned long long>(store.stats().prefetch_enqueued),
               static_cast<unsigned long long>(store.stats().prefetch_hits),
               store.stats().prefetch_hit_rate() * 100.0,
               zero_extra_io_layers, markov_enqueued);
    }

    /* Confirm RAII temp shard fixture cleanly removed its temp directory on scope exit! */
    struct stat st_check;
    STRATA_CHECK(::stat(temp_dir_to_verify_gone.c_str(), &st_check) != 0,
                 "temp shard directory %s was not deleted cleanly on exit!",
                 temp_dir_to_verify_gone.c_str());
}

/* ============================================================================
 * TEST 6: Advisory Planner Never Refuses Tiny Budgets (64 KiB / 4 KiB / 0 B)
 * ============================================================================ */
static void test_6_advisory_planner_tiny_budgets() {
    printf("[Test 6] Advisory planner never refuses tiny budgets (64 KiB / 4 KiB / 0 B)...\n");

    const uint64_t tiny_budgets[3] = { 65536ULL, 4096ULL, 0ULL };
    for (uint32_t i = 0u; i < 3u; ++i) {
        BeStrataBudgetRequest req{};
        req.host_arch          = BeStrataHostArch::GB10_UMA;
        req.num_layers         = 13u;
        req.experts_per_layer  = 137u;
        req.top_k              = 7u;
        req.max_expert_bytes   = 65536u;
        req.total_expert_bytes = 13ULL * 137ULL * 32768ULL;
        req.vram_budget_bytes  = tiny_budgets[i];

        const BeStrataBudgetPlan plan = be_strata_plan_budget(req);
        STRATA_CHECK(plan.advisory_warning, "expected advisory warning for tiny budget %llu",
                     static_cast<unsigned long long>(tiny_budgets[i]));
        STRATA_CHECK(plan.streaming_mode && plan.strict_minimal_mode,
                     "expected minimal streaming mode for budget %llu",
                     static_cast<unsigned long long>(tiny_budgets[i]));
        STRATA_CHECK(plan.hot_slots == 7u, "expected streaming minimum hot_slots=7, got %u", plan.hot_slots);
        STRATA_CHECK(plan.prefetch_slots >= 1u, "expected >= 1 prefetch/staging slot");
        STRATA_CHECK(plan.ram_slots == 0u && plan.ram_bytes_planned == 0u,
                     "expected 0 RAM tier bytes on GB10 UMA");
        STRATA_CHECK(plan.advisory_note[0] != '\0', "expected non-empty advisory note");
    }

    /* Actually initialize and run a live store under the tiny 64 KiB advisory plan! */
    TempShardFixture fix;
    STRATA_CHECK(fix.build_ragged_model("t6", 4u, 29u, 1u), "failed to build tiny-budget fixture");

    BeStrataBudgetRequest live_req{};
    live_req.host_arch          = BeStrataHostArch::GB10_UMA;
    live_req.num_layers         = 4u;
    live_req.experts_per_layer  = 29u;
    live_req.top_k              = 7u;
    live_req.max_expert_bytes   = fix.max_expert_bytes;
    live_req.total_expert_bytes = fix.total_bytes;
    live_req.vram_budget_bytes  = 65536ULL; /* 64 KiB! */

    BeStrataStore store;
    STRATA_CHECK(store.init(live_req, false) == 0, "tiny-budget store.init must succeed (advisory only!)");
    STRATA_CHECK(fix.register_all(store), "tiny-budget register_all failed");

    for (uint32_t l = 0u; l < 4u; ++l) {
        uint32_t batch[7];
        for (uint32_t k = 0u; k < 7u; ++k) batch[k] = (l * 7u + k * 3u) % 29u;
        int32_t slots[7] = {};
        const uint8_t* ptrs[7] = {};
        STRATA_CHECK(store.materialize_batch(l, batch, 7u, slots, ptrs) == 0,
                     "tiny-budget streaming materialize_batch failed at L=%u", l);
        for (uint32_t k = 0u; k < 7u; ++k) {
            const BeStrataExpertDesc& desc = fix.descs[l * 29u + batch[k]];
            STRATA_CHECK(verify_expert_payload(desc, ptrs[k]),
                         "tiny-budget payload mismatch at L=%u E=%u", l, batch[k]);
        }
    }

    printf("  PASS: tiny budgets (64 KiB / 4 KiB / 0 B) cleanly run minimal streaming (%u hot slots, note: \"%s\")\n",
           store.plan().hot_slots, store.plan().advisory_note);
}

} /* anonymous namespace */

int main() {
    printf("=== BloodEngine Wave 12C Strata 3-Tier Expert Offloading Test Suite ===\n");
    test_1_odd_shapes_all_10_codecs();
    test_2_gb10_uma_zero_ram_explosion();
    test_3_wtinylfu_scan_resistance();
    test_4_gdsf_and_pinning();
    test_5_lookahead_router_prefetch();
    test_6_advisory_planner_tiny_budgets();

    if (g_failures == 0) {
        printf("=== ALL 6 STRATA TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    fprintf(stderr, "=== STRATA TEST SUITE FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
}
