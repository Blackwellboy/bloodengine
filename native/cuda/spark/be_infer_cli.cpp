/*
 * be_infer_cli.cpp — Native GB10 Multi-Family Inference, Embedding, Vision, Batching, SpecDec,
 *                    SSD Prefix Cache & TP=2 ConnectX-7 RoCEv2 Validation CLI.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <vector>
#include "bloodengine_abi.h"
#include "spark_engine.h"
#include "spark_roce.h"
#include "spark_strata_pager.cuh"

static std::vector<int32_t> parse_ids_csv(const char* s) {
    std::vector<int32_t> out;
    if (!s || !s[0]) return out;
    const char* p = s;
    while (*p) {
        char* endp = nullptr;
        long v = strtol(p, &endp, 10);
        if (endp == p) break;
        out.push_back(static_cast<int32_t>(v));
        p = endp;
        if (*p == ',') ++p;
    }
    return out;
}

static bool parse_bool_flag(const char* v) {
    if (!v || !v[0]) return true;
    return !(strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "false") == 0 || strcmp(v, "no") == 0);
}

static void print_usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s --model <path> [--mode gen|embed|vision|batch]\n"
        "  Context & KV:      [--max-context N] [--kv-cache auto|fp8|int8|bf16|int4|tq4|fp4] [--weights auto|native|bf12] [--prefill-chunk N]\n"
        "  Generation:        [--ids 1,2,3] [--prompt-len N] [--gen|--max-tokens N] [--eos id|-1]\n"
        "  SpecDec (Rule-0):  [--spec auto|off|on|dflash2|dfly2|dspark|mtp|ngram] [--draft-dir path] [--draft-k N] [--spec-parity]\n"
        "  Batch & Cluster:   [--max-batch N] [--tp 1|2|3|4] [--dcp 1|2|4] [--rank R] [--peer ip] [--port 29520] [--roce-selftest]\n"
        "  SSD Prefix Cache:  [--prefix-cache-dir dir] [--prefix-cache-gb G | --prefix-cache-mb M] [--ssd-async on|off] [--prefix-file path] [--replay]\n"
        "  Expert Offloading: [--expert-offload auto|off|ram|ssd|nvme] [--expert-vram-mb N] [--expert-ram-mb N | --expert-ram-gb G] [--expert-ssd-dir dir] [--expert-lookahead on|off|1|2]\n"
        "  Engram / Vision:   [--engram auto|vram|ram|ssd|fp8|off] [--engram-dir dir] [--engram-cache-mb N | --engram-ram-mb N | --engram-ram-gb G] [--engram-vram|--engram-ssd] [--vision auto|on|off]\n"
        "  Hardware & Tests:  [--direct-io on|off] [--cuda-graph on|off] [--fast-pages auto|on|off] [--profile-ms] [--selftest-codecs] [--selftest-strata]\n",
        prog);
}

static int32_t run_strata_selftest(void) {
    using namespace bloodengine::spark::strata_gpu;

    constexpr uint32_t kL    = 5u;
    constexpr uint32_t kE    = 37u;
    constexpr uint32_t kTopK = 7u;
    constexpr uint32_t kN    = 317u;
    constexpr uint32_t kK    = 256u;
    constexpr uint32_t kShards = 2u;

    /* 1. Verify all 10 quant codec metadata descriptors on odd/unaligned shapes. */
    uint32_t valid_codecs = 0u;
    for (uint32_t ci = 0u; ci < static_cast<uint32_t>(SparkStrataQuantCodec::COUNT); ++ci) {
        const SparkStrataQuantCodec qc = static_cast<SparkStrataQuantCodec>(ci);
        if (!spark_codec_valid(qc)) break;
        const SparkStrataCodecInfo info = spark_codec_info(qc);
        if (!info.name || !info.name[0] || !be_strata_codec_valid(info.strata_codec)) break;
        const uint32_t sz_256 = spark_codec_estimate_proj_bytes(qc, kN, kK);
        const uint32_t sz_137 = spark_codec_estimate_proj_bytes(qc, kN, 137u);
        if (sz_256 == 0u || sz_137 == 0u || sz_256 < sz_137) break;
        ++valid_codecs;
    }

    struct TempDirGuard {
        std::string dir;
        std::vector<std::string> files;
        ~TempDirGuard() {
            for (const auto& f : files) (void)::unlink(f.c_str());
            if (!dir.empty()) (void)::rmdir(dir.c_str());
        }
    } guard;

    char dpath[256];
    snprintf(dpath, sizeof(dpath), "/tmp/be_cli_strata_st_%d", static_cast<int>(::getpid()));
    guard.dir = dpath;
    (void)::mkdir(guard.dir.c_str(), 0755);

    const SparkStrataExpertLayout base_lay =
        SparkStrataExpertLayout::make_verify_layout(SparkStrataQuantCodec::BF16, SparkStrataVerifyMode::INT4, kN, kK);

    const size_t total_exp = static_cast<size_t>(kL) * kE;
    std::vector<BeStrataExpertDesc> descs(total_exp);
    std::vector<SparkStrataExpertLayout> layouts(total_exp);
    std::vector<FILE*> fps(kShards, nullptr);
    std::vector<uint64_t> offsets(kShards, 0ULL);
    guard.files.resize(kShards);

    bool build_ok = (valid_codecs == static_cast<uint32_t>(SparkStrataQuantCodec::COUNT));
    for (uint32_t s = 0u; s < kShards && build_ok; ++s) {
        char spath[320];
        snprintf(spath, sizeof(spath), "%s/shard_%u.bin", guard.dir.c_str(), s);
        guard.files[s] = spath;
        fps[s] = fopen(spath, "wb");
        if (!fps[s]) build_ok = false;
    }

    auto next_u64 = [](uint64_t& st) noexcept -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    };

    std::vector<uint8_t> slab(base_lay.slab_bytes, 0u);
    uint32_t max_expert_bytes = 0u;
    uint64_t total_bytes = 0ULL;

    for (uint32_t l = 0u; l < kL && build_ok; ++l) {
        for (uint32_t e = 0u; e < kE && build_ok; ++e) {
            const uint32_t flat = l * kE + e;
            const uint32_t sh = flat % kShards;
            const SparkStrataQuantCodec qc =
                static_cast<SparkStrataQuantCodec>(flat % static_cast<uint32_t>(SparkStrataQuantCodec::COUNT));
            const SparkStrataExpertLayout lay =
                SparkStrataExpertLayout::make_verify_layout(qc, SparkStrataVerifyMode::INT4, kN, kK);

            memset(slab.data(), 0, lay.slab_bytes);
            uint64_t rng = 0x17C00001ULL ^ (static_cast<uint64_t>(l) << 32u) ^
                           (static_cast<uint64_t>(e) * 0x9E3779B97F4A7C15ULL);
            const uint32_t row_bytes = (lay.K + 1u) / 2u;
            for (uint32_t n = 0u; n < lay.N; ++n) {
                uint8_t* row = slab.data() + lay.weight_offset + static_cast<size_t>(n) * lay.weight_row_bytes;
                for (uint32_t b = 0u; b < row_bytes; ++b) {
                    row[b] = static_cast<uint8_t>((next_u64(rng) >> 32u) & 0xFFu);
                }
            }
            float* scales = reinterpret_cast<float*>(slab.data() + lay.scale_offset);
            for (uint32_t n = 0u; n < lay.N; ++n) {
                for (uint32_t g = 0u; g < lay.scale_stride_elems; ++g) {
                    scales[static_cast<size_t>(n) * lay.scale_stride_elems + g] =
                        0.02f + 0.003f * static_cast<float>((n + g * 5u + e) % 29u);
                }
            }

            if (fwrite(slab.data(), 1u, lay.slab_bytes, fps[sh]) != lay.slab_bytes) {
                build_ok = false;
                break;
            }
            const BeStrataExpertDesc desc = BeStrataExpertDesc::make_contiguous(
                l, e, spark_codec_to_strata_codec(qc), sh, offsets[sh], lay.slab_bytes);
            offsets[sh] += lay.slab_bytes;
            descs[flat] = desc;
            layouts[flat] = lay;
            if (desc.total_bytes > max_expert_bytes) max_expert_bytes = desc.total_bytes;
            total_bytes += desc.total_bytes;
        }
    }
    for (uint32_t s = 0u; s < kShards; ++s) {
        if (fps[s]) fclose(fps[s]);
    }
    if (!build_ok) {
        printf("STRATA_SELFTEST FAIL reason=fixture_build codecs=%u\n", valid_codecs);
        return BE_ERR_IO_FAILED;
    }

    auto register_all = [&](SparkStrataGpuPool& pool) -> bool {
        for (const auto& sp : guard.files) {
            if (pool.register_shard_file(sp.c_str()) < 0) return false;
        }
        for (size_t i = 0u; i < descs.size(); ++i) {
            if (!pool.register_expert(descs[i], layouts[i])) return false;
        }
        return true;
    };

    /* 2. All-VRAM reference pool vs Constrained Strata NVMe pool (strict GB10 UMA: ram_tier == 0 B). */
    SparkStrataGpuConfig ref_cfg{};
    ref_cfg.num_layers            = kL;
    ref_cfg.experts_per_layer     = kE;
    ref_cfg.top_k                 = kTopK;
    ref_cfg.max_batch_tokens      = 5u;
    ref_cfg.max_expert_bytes      = max_expert_bytes;
    ref_cfg.total_expert_bytes    = total_bytes;
    ref_cfg.vram_budget_bytes     = total_bytes + (4ULL << 20);
    ref_cfg.is_uma                = true;
    ref_cfg.global_shared_pool    = true;
    ref_cfg.enable_async_prefetch = false;

    SparkStrataGpuPool ref_pool;
    if (ref_pool.init(ref_cfg) != 0 || !register_all(ref_pool) ||
        ref_pool.preload_all_resident(nullptr) != kL * kE) {
        printf("STRATA_SELFTEST FAIL reason=ref_pool_init\n");
        return BE_ERR_INTERNAL;
    }

    SparkStrataGpuConfig str_cfg{};
    str_cfg.num_layers            = kL;
    str_cfg.experts_per_layer     = kE;
    str_cfg.top_k                 = kTopK;
    str_cfg.max_batch_tokens      = 5u;
    str_cfg.max_expert_bytes      = max_expert_bytes;
    str_cfg.total_expert_bytes    = total_bytes;
    str_cfg.vram_budget_bytes     = 40ULL * static_cast<uint64_t>(max_expert_bytes);
    str_cfg.is_uma                = true;
    str_cfg.global_shared_pool    = true;
    str_cfg.enable_async_prefetch = true;

    SparkStrataGpuPool strata_pool;
    if (strata_pool.init(str_cfg) != 0 || !register_all(strata_pool)) {
        printf("STRATA_SELFTEST FAIL reason=strata_pool_init\n");
        return BE_ERR_INTERNAL;
    }

    /* 3. Execute M={1, 5} across all layers with deterministic L+1/L+2 hints & verify 0-ULP parity
     *    and exact read_amp == 1.0000 (0 wasted staging reads, ram_tier == 0 B on UMA). */
    const uint32_t test_Ms[2] = {1u, 5u};
    uint64_t rng_x = 0x17C0BEEFULL;
    uint64_t total_floats = 0ULL;
    uint64_t bit_diffs = 0ULL;

    for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t M = test_Ms[mi];
        std::vector<float> h_x(static_cast<size_t>(M) * kK);
        for (size_t i = 0u; i < h_x.size(); ++i) {
            const double u = (static_cast<double>(next_u64(rng_x) >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
            h_x[i] = static_cast<float>(2.0 * u - 1.0);
        }
        std::vector<float> h_w(static_cast<size_t>(M) * kTopK, 1.0f / static_cast<float>(kTopK));
        std::vector<std::vector<uint32_t>> routes(kL, std::vector<uint32_t>(static_cast<size_t>(M) * kTopK));
        for (uint32_t l = 0u; l < kL; ++l) {
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < kTopK; ++k) {
                    routes[l][static_cast<size_t>(m) * kTopK + k] = (l * 13u + m * 7u + k * 17u + mi * 3u) % kE;
                }
            }
        }

        strata_pool.reset_sequence();
        std::vector<float> out_ref(static_cast<size_t>(M) * kTopK * kN, 0.0f);
        std::vector<float> out_str(static_cast<size_t>(M) * kTopK * kN, 0.0f);
        for (uint32_t l = 0u; l < kL; ++l) {
            const int rc_ref = ref_pool.execute_layer_gemv_verify(
                l, routes[l].data(), h_x.data(), h_w.data(), out_ref.data(),
                M, kTopK, kN, kK, base_lay.verify_mode,
                base_lay.weight_offset, base_lay.weight_row_bytes,
                base_lay.scale_offset, base_lay.scale_stride_elems, nullptr);
            const uint32_t* l1_h = (M == 1u && l + 1u < kL) ? routes[l + 1u].data() : nullptr;
            const uint32_t  l1_c = (M == 1u && l + 1u < kL) ? kTopK : 0u;
            const uint32_t* l2_h = (M == 1u && l + 2u < kL) ? routes[l + 2u].data() : nullptr;
            const uint32_t  l2_c = (M == 1u && l + 2u < kL) ? kTopK : 0u;
            const int rc_str = strata_pool.execute_layer_gemv_verify(
                l, routes[l].data(), h_x.data(), h_w.data(), out_str.data(),
                M, kTopK, kN, kK, base_lay.verify_mode,
                base_lay.weight_offset, base_lay.weight_row_bytes,
                base_lay.scale_offset, base_lay.scale_stride_elems,
                nullptr, l1_h, l1_c, l2_h, l2_c);
            if (rc_ref != 0 || rc_str != 0) {
                printf("STRATA_SELFTEST FAIL reason=gemv_exec rc_ref=%d rc_str=%d\n", rc_ref, rc_str);
                return BE_ERR_DISPATCH_FAILED;
            }
            for (size_t i = 0u; i < out_ref.size(); ++i) {
                uint32_t ba = 0u, bb = 0u;
                memcpy(&ba, &out_ref[i], sizeof(uint32_t));
                memcpy(&bb, &out_str[i], sizeof(uint32_t));
                if (ba != bb) ++bit_diffs;
            }
            total_floats += out_ref.size();
        }
    }

    /* 4. Prefill histogram warmup -> 0 cold misses on decode token 0. */
    SparkStrataGpuPool warm_pool;
    SparkStrataWarmupResult warm{};
    uint64_t tok0_misses = 0ULL;
    const bool warm_init_ok = (warm_pool.init(str_cfg) == 0 && register_all(warm_pool));
    if (warm_init_ok) {
        std::vector<uint32_t> hist(total_exp, 0u);
        for (uint32_t l = 0u; l < kL; ++l) {
            for (uint32_t e = 0u; e < kTopK; ++e) {
                hist[static_cast<size_t>(l) * kE + e] = 64u - e * 4u;
            }
        }
        warm = warm_pool.warm_from_prefill(hist, nullptr);
        warm_pool.reset_sequence();
        for (uint32_t l = 0u; l < kL; ++l) {
            uint32_t ids0[kTopK];
            for (uint32_t k = 0u; k < kTopK; ++k) ids0[k] = k;
            const SparkStrataResolveResult r0 = warm_pool.resolve_layer_batch(l, ids0, 1u, kTopK, nullptr);
            if (r0.status != 0) {
                printf("STRATA_SELFTEST FAIL reason=tok0_resolve rc=%d\n", r0.status);
                return BE_ERR_DISPATCH_FAILED;
            }
            tok0_misses += r0.nvme_misses;
        }
    }

    /* 5. Advisory 0 B tiny-budget resilience check (never refuses load; clamps to top_k slots, 0-ULP). */
    SparkStrataGpuConfig tiny_cfg = str_cfg;
    tiny_cfg.vram_budget_bytes = 0ULL;
    tiny_cfg.enable_async_prefetch = false;
    SparkStrataGpuPool tiny_pool;
    const bool tiny_init_ok = (tiny_pool.init(tiny_cfg) == 0 && register_all(tiny_pool));
    uint64_t tiny_diffs = 0ULL;
    if (tiny_init_ok) {
        std::vector<float> h_x(static_cast<size_t>(kK), 0.25f);
        std::vector<float> h_w(kTopK, 1.0f / static_cast<float>(kTopK));
        std::vector<uint32_t> tk(kTopK);
        for (uint32_t k = 0u; k < kTopK; ++k) tk[k] = (k * 5u + 1u) % kE;
        std::vector<float> out_ref(static_cast<size_t>(kTopK) * kN, 0.0f);
        std::vector<float> out_tiny(static_cast<size_t>(kTopK) * kN, 0.0f);
        if (ref_pool.execute_layer_gemv_verify(
                0u, tk.data(), h_x.data(), h_w.data(), out_ref.data(),
                1u, kTopK, kN, kK, base_lay.verify_mode,
                base_lay.weight_offset, base_lay.weight_row_bytes,
                base_lay.scale_offset, base_lay.scale_stride_elems, nullptr) != 0 ||
            tiny_pool.execute_layer_gemv_verify(
                0u, tk.data(), h_x.data(), h_w.data(), out_tiny.data(),
                1u, kTopK, kN, kK, base_lay.verify_mode,
                base_lay.weight_offset, base_lay.weight_row_bytes,
                base_lay.scale_offset, base_lay.scale_stride_elems, nullptr) != 0) {
            tiny_diffs = 1ULL;
        } else {
            for (size_t i = 0u; i < out_ref.size(); ++i) {
                uint32_t ba = 0u, bb = 0u;
                memcpy(&ba, &out_ref[i], sizeof(uint32_t));
                memcpy(&bb, &out_tiny[i], sizeof(uint32_t));
                if (ba != bb) ++tiny_diffs;
            }
        }
    }

    const SparkStrataGpuTelemetry& tel = strata_pool.telemetry();
    const bool pass =
        (valid_codecs == 10u) &&
        (!tel.all_resident_vram) &&
        (tel.ram_tier_bytes == 0ULL) &&
        (tel.nvme_read_bytes > 0ULL) &&
        (fabs(tel.read_amp - 1.0) < 1e-9) &&
        (tel.page_cache_delta_mb <= 0.01) &&
        warm_init_ok &&
        (warm.warmed_slots >= kL * kTopK) &&
        (tok0_misses == 0ULL) &&
        (bit_diffs == 0ULL) &&
        tiny_init_ok &&
        tiny_pool.telemetry().advisory_clamped &&
        (tiny_pool.telemetry().num_vram_slots == kTopK) &&
        (tiny_pool.telemetry().ram_tier_bytes == 0ULL) &&
        (tiny_diffs == 0ULL);

    printf("STRATA_SELFTEST %s codecs=%u L=%u E=%u top_k=%u N=%u K=%u vram_slots=%u "
           "ram_tier=%llu B read_amp=%.4f page_cache_delta=%.2fMB nvme_read=%.2fMiB "
           "warmed=%u tok0_misses=%llu prefetch_hits=%llu l2_enq=%llu "
           "floats=%llu bit_diffs=%llu ulp=%llu tiny_slots=%u\n",
           pass ? "PASS" : "FAIL",
           valid_codecs, kL, kE, kTopK, kN, kK, tel.num_vram_slots,
           static_cast<unsigned long long>(tel.ram_tier_bytes),
           tel.read_amp, tel.page_cache_delta_mb,
           static_cast<double>(tel.nvme_read_bytes) / (1024.0 * 1024.0),
           warm.warmed_slots,
           static_cast<unsigned long long>(tok0_misses),
           static_cast<unsigned long long>(tel.prefetch_hits),
           static_cast<unsigned long long>(tel.l2_prefetches_enq),
           static_cast<unsigned long long>(total_floats),
           static_cast<unsigned long long>(bit_diffs + tiny_diffs),
           static_cast<unsigned long long>(bit_diffs + tiny_diffs),
           tiny_init_ok ? tiny_pool.telemetry().num_vram_slots : 0u);
    return pass ? BE_OK : BE_ERR_INTERNAL;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }
    be_engine_opts_t opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(be_engine_opts_t));
    opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.kv_mode = BE_KV_FP8_DEFAULT;
    opts.weight_mode = BE_WEIGHT_NATIVE;
    opts.max_seq_len = 2048;
    opts.max_batch_size = 1;
    opts.use_cuda_graph = 1;
    opts.use_direct_io = 1;
    opts.tp_world_size = 1;
    opts.tp_rank = 0;
    opts.roce_port = 29520;

    std::string mode = "gen";
    std::string ids_str = "1,15043,29892,920,526,366,29973";
    uint32_t prompt_len_synth = 0;
    uint32_t gen_n = 32;
    int32_t eos_id = BE_EOS_FROM_CONFIG;
    uint32_t spec_on = 0;
    uint32_t spec_parity = 0;
    uint32_t replay_test = 0;
    std::string ssd_prefix;
    std::string engram_bench_path;
    uint32_t engram_vram = 0;
    uint32_t selftest_codecs = 0;
    uint32_t selftest_strata = 0;
    uint32_t roce_selftest = 0;
    uint32_t kv_int4_requested = 0;
    uint32_t batch_b = 4;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        }
        else if (a == "--model") opts.model_path = next();
        else if (a == "--mode") mode = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--prompt-len") prompt_len_synth = static_cast<uint32_t>(atoi(next()));
        else if (a == "--gen" || a == "--max-tokens") gen_n = static_cast<uint32_t>(atoi(next()));
        else if (a == "--eos") {
            eos_id = atoi(next());
            if (eos_id < 0) eos_id = -1;
        }
        else if (a == "--kv-cache" || a == "--kv") {
            std::string k = next();
            if (k == "bf16") {
                opts.kv_mode = BE_KV_BF16;
                kv_int4_requested = 0u;
            } else if (k == "int4" || k == "q4") {
                opts.kv_mode = BE_KV_TQ4;
                kv_int4_requested = 1u;
                setenv("BE_MLA_KV_INT4", "1", 0);
            } else if (k == "tq4" || k == "fp4") {
                opts.kv_mode = BE_KV_TQ4;
                kv_int4_requested = 0u;
            } else {
                opts.kv_mode = BE_KV_FP8_DEFAULT; /* auto / fp8 / int8 -> CUDA default FP8 E4M3 */
                kv_int4_requested = 0u;
            }
        }
        else if (a == "--weights") {
            std::string w = next();
            if (w == "bf12") opts.weight_mode = BE_WEIGHT_BF12;
            else opts.weight_mode = BE_WEIGHT_NATIVE;
        }
        else if (a == "--bf12") opts.weight_mode = BE_WEIGHT_BF12;
        else if (a == "--cuda-graph" || a == "--graph") opts.use_cuda_graph = parse_bool_flag(next()) ? 1u : 0u;
        else if (a == "--direct-io" || a == "--dio") opts.use_direct_io = parse_bool_flag(next()) ? 1u : 0u;
        else if (a == "--fast-pages") {
            std::string fp = next();
            setenv("BE_FAST_PAGES", (fp == "0" || fp == "off" || fp == "false") ? "0" : "1", 1);
        }
        else if (a == "--prefill-chunk") {
            std::string pc = next();
            if (pc != "auto") setenv("BE_PREFILL_CHUNK", pc.c_str(), 1);
        }
        else if (a == "--spec") {
            std::string sp = next();
            spec_on = (sp == "0" || sp == "off" || sp == "false" || sp == "none") ? 0u : 1u;
        }
        else if (a == "--spec-parity") spec_parity = 1;
        else if (a == "--draft-dir") opts.draft_path = next();
        else if (a == "--draft-k") opts.draft_k = static_cast<uint32_t>(atoi(next()));
        else if (a == "--engram") {
            std::string em = next();
            if (em == "vram") engram_vram = 1u;
            else if (em == "ssd" || em == "fp8") engram_vram = 0u;
            setenv("BE_ENGRAM_MODE", em.c_str(), 1);
        }
        else if (a == "--engram-dir") opts.engram_dir = next();
        else if (a == "--engram-cache-mb" || a == "--engram-ram-mb") {
            std::string mb = next();
            if (mb != "auto" && !mb.empty()) setenv("BE_ENGRAM_FP8_CACHE_MB", mb.c_str(), 1);
        }
        else if (a == "--engram-ram-gb") {
            std::string gb_s = next();
            if (gb_s != "auto" && !gb_s.empty()) {
                setenv("BE_ENGRAM_RAM_GB", gb_s.c_str(), 1);
                double gb = atof(gb_s.c_str());
                if (gb >= 0.0) {
                    char mb_buf[32];
                    snprintf(mb_buf, sizeof(mb_buf), "%u", static_cast<unsigned>(gb * 1024.0));
                    setenv("BE_ENGRAM_FP8_CACHE_MB", mb_buf, 0);
                }
            }
        }
        else if (a == "--engram-vram") {
            engram_vram = 1u;
            setenv("BE_ENGRAM_MODE", "vram", 1);
        }
        else if (a == "--engram-ssd") {
            engram_vram = 0u;
            setenv("BE_ENGRAM_MODE", "ssd", 1);
        }
        else if (a == "--engram-in-ram") {
            setenv("BE_ENGRAM_MODE", "ram", 1);
            setenv("BE_ENGRAM_IN_RAM", "1", 1);
        }
        else if (a == "--ple") setenv("BE_PLE_MODE", next(), 1);
        else if (a == "--ple-vram") setenv("BE_PLE_MODE", "vram", 1);
        else if (a == "--fabric") setenv("BE_FABRIC", next(), 1);
        else if (a == "--expert-offload") {
            std::string eo = next();
            if (eo == "nvme" || eo == "strata_ssd") eo = "ssd";
            setenv("BE_EXPERT_OFFLOAD", eo.c_str(), 1);
        }
        else if (a == "--expert-offload-pct") setenv("BE_EXPERT_OFFLOAD_PCT", next(), 1);
        else if (a == "--expert-vram-mb") {
            std::string mb = next();
            if (mb != "auto" && !mb.empty()) setenv("BE_EXPERT_VRAM_MB", mb.c_str(), 1);
        }
        else if (a == "--expert-vram-gb") {
            std::string gb_s = next();
            if (gb_s != "auto" && !gb_s.empty()) {
                double gb = atof(gb_s.c_str());
                if (gb > 0.0) {
                    char mb_buf[32];
                    snprintf(mb_buf, sizeof(mb_buf), "%u", static_cast<unsigned>(gb * 1024.0));
                    setenv("BE_EXPERT_VRAM_MB", mb_buf, 1);
                }
            }
        }
        else if (a == "--expert-ram-mb") {
            std::string mb = next();
            if (mb != "auto" && !mb.empty()) setenv("BE_EXPERT_RAM_MB", mb.c_str(), 1);
        }
        else if (a == "--expert-ram-gb") {
            std::string gb_s = next();
            if (gb_s != "auto" && !gb_s.empty()) {
                setenv("BE_EXPERT_RAM_GB", gb_s.c_str(), 1);
                double gb = atof(gb_s.c_str());
                if (gb >= 0.0) {
                    char mb_buf[32];
                    snprintf(mb_buf, sizeof(mb_buf), "%u", static_cast<unsigned>(gb * 1024.0));
                    setenv("BE_EXPERT_RAM_MB", mb_buf, 0);
                }
            }
        }
        else if (a == "--expert-ssd-dir") setenv("BE_EXPERT_SSD_DIR", next(), 1);
        else if (a == "--expert-lookahead") {
            std::string la = next();
            if (la == "0" || la == "off" || la == "false" || la == "no") {
                setenv("BE_EXPERT_LOOKAHEAD", "0", 1);
            } else if (la == "2") {
                setenv("BE_EXPERT_LOOKAHEAD", "2", 1);
            } else {
                setenv("BE_EXPERT_LOOKAHEAD", "1", 1);
            }
        }
        else if (a == "--profile-ms") opts.profile_ms = 1;
        else if (a == "--replay") replay_test = 1;
        else if (a == "--prefix-file" || a == "--ssd-prefix") ssd_prefix = next();
        else if (a == "--prefix-cache-dir" || a == "--ssd-cache-dir") opts.ssd_cache_dir = next();
        else if (a == "--prefix-cache-mb" || a == "--ssd-cache-mb") opts.ssd_cache_mb = static_cast<uint32_t>(atoi(next()));
        else if (a == "--prefix-cache-gb") {
            double gb = atof(next());
            if (gb > 0.0) opts.ssd_cache_mb = static_cast<uint32_t>(gb * 1024.0);
        }
        else if (a == "--prefix-cache") {
            std::string pm = next();
            if (pm == "off") { opts.ssd_cache_dir = nullptr; ssd_prefix.clear(); }
        }
        else if (a == "--ssd-async") {
            setenv("BE_SSD_ASYNC_FLUSH", parse_bool_flag(next()) ? "1" : "0", 1);
        }
        else if (a == "--max-batch" || a == "--batch" || a == "--max-conc") {
            batch_b = static_cast<uint32_t>(atoi(next()));
            if (batch_b < 1u) batch_b = 1u;
            opts.max_batch_size = batch_b;
        }
        else if (a == "--max-context" || a == "--max-seq") opts.max_seq_len = static_cast<uint32_t>(atoi(next()));
        else if (a == "--tp") opts.tp_world_size = static_cast<uint32_t>(atoi(next()));
        else if (a == "--dcp") setenv("BE_DCP_SIZE", next(), 1);
        else if (a == "--rank") opts.tp_rank = static_cast<uint32_t>(atoi(next()));
        else if (a == "--port") opts.roce_port = static_cast<uint32_t>(atoi(next()));
        else if (a == "--peer") opts.roce_peer_host = next();
        else if (a == "--vision") {
            if (i + 1 < argc && argv[i + 1][0] != '-') opts.load_vision = parse_bool_flag(next()) ? 1u : 0u;
            else opts.load_vision = 1u;
        }
        else if (a == "--selftest-codecs") selftest_codecs = 1;
        else if (a == "--selftest-strata") selftest_strata = 1;
        else if (a == "--roce-selftest") roce_selftest = 1;
        else if (a == "--engram-bench") engram_bench_path = next();
    }
    if (prompt_len_synth > 0 && opts.max_seq_len < prompt_len_synth + gen_n + 64u) {
        opts.max_seq_len = prompt_len_synth + gen_n + 64u;
    }

    int selftest_fail = 0;
    if (roce_selftest) {
        be_roce_config_t rcfg{};
        rcfg.rank = opts.tp_rank;
        rcfg.world_size = (opts.tp_world_size >= 2u) ? opts.tp_world_size : 2u;
        rcfg.mtu_bytes = 4096u;
        rcfg.enable_inline_rdma = 1u;
        rcfg.bootstrap_port = opts.roce_port ? opts.roce_port : 29520u;
        rcfg.peer_host = opts.roce_peer_host;
        rcfg.max_msg_bytes = 32ULL << 20;
        be_roce_stats_t rstats{};
        be_roce_bench_point_t rpts[8]{};
        uint32_t npts = 0u;
        int32_t rrc = be_roce_selftest_cluster(&rcfg, &rstats, rpts, 8u, &npts);
        printf("ROCE_SELFTEST rc=%d rank=%u/%u rails=%u mtu=%u inline=%uB small_ar_us=%.2f large_bus_gbps=%.2f mxfp8_rs_gbps=%.2f max_ulp=%.6g status=%s\n",
               rrc, rcfg.rank, rcfg.world_size, rstats.active_rails, rstats.negotiated_mtu, rstats.max_inline_bytes,
               rstats.small_ar_us, rstats.large_ar_gbps, rstats.mxfp8_rs_gbps, rstats.max_ulp_err,
               (rrc == BE_OK && rstats.max_ulp_err == 0.0) ? "PASS" : "FAIL");
        for (uint32_t pi = 0; pi < npts; ++pi) {
            printf("  ROCE_PT bytes=%zu ar_us=%.2f alg_gbps=%.2f bus_gbps=%.2f wire_gbps=%.2f fused_bf16_us=%.2f fused_fp8_us=%.2f ulp=%.6g\n",
                   rpts[pi].payload_bytes, rpts[pi].ar_lat_us, rpts[pi].ar_alg_gbps, rpts[pi].ar_bus_gbps,
                   rpts[pi].ar_ring_wire_gbps, rpts[pi].fused_rmsnorm_us, rpts[pi].fused_fp8_us, rpts[pi].max_ulp_err);
        }
        if (rrc != BE_OK) selftest_fail = 1;
        if (!opts.model_path && !selftest_codecs && !selftest_strata && engram_bench_path.empty()) return selftest_fail;
    }

    if (selftest_codecs) {
        int32_t st_rc = be_engine_selftest_codecs();
        if (st_rc != BE_OK) selftest_fail = 1;
        if (!opts.model_path && !selftest_strata && engram_bench_path.empty()) return selftest_fail;
    }
    if (selftest_strata) {
        int32_t sp_rc = run_strata_selftest();
        if (sp_rc != BE_OK) selftest_fail = 1;
        if (!opts.model_path && engram_bench_path.empty()) return selftest_fail;
    }
    if (!engram_bench_path.empty()) {
        int32_t eb_rc = be_engine_engram_bench(engram_bench_path.c_str(), engram_vram);
        if (eb_rc != BE_OK) selftest_fail = 1;
        if (!opts.model_path) return selftest_fail;
    }

    if (mode == "vision") opts.load_vision = 1;
    if (mode == "batch") opts.max_batch_size = batch_b;
    if (spec_parity) {
        const char* at = getenv("BE_ATTN_TILES");
        if (!at || !at[0]) setenv("BE_ATTN_TILES", "0", 1);
    }
    be_engine_t* eng = nullptr;
    be_engine_info_t info{};
    int32_t rc = be_engine_load(&opts, &eng, &info);
    if (rc != BE_OK) {
        fprintf(stderr, "be_engine_load failed rc=%d\n", rc);
        return 1;
    }
    const char* kv_str = (opts.kv_mode == BE_KV_FP8_DEFAULT)
        ? "FP8_E4M3"
        : (opts.kv_mode == BE_KV_BF16 ? "BF16" : (kv_int4_requested ? "INT4" : "TQ4"));
    printf("LOADED arch=%s quant=%s L=%u H=%u I=%u Q/KV=%u/%u HD=%u V=%u E=%u/%u vis=%u tp=%u kv=%s wt=%.2fGB kv=%.1fMB load=%.1fms page_cache_delta=%.2fMB\n",
           info.arch_name, info.quant_summary, info.num_layers, info.hidden_size, info.intermediate_size,
           info.num_q_heads, info.num_kv_heads, info.head_dim, info.vocab_size, info.num_experts, info.top_k,
           info.has_vision, info.tp_world_size, kv_str,
           (double)info.weight_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)info.kv_bytes / (1024.0 * 1024.0),
           info.load_ms, info.page_cache_delta_mb);

    std::vector<int32_t> ids = parse_ids_csv(ids_str.c_str());
    if (prompt_len_synth > 0) {
        std::vector<int32_t> seed = ids;
        if (seed.empty()) seed = { 100, 1024, 2048, 4096 };
        const uint32_t vmax = (info.vocab_size > 2048u) ? (info.vocab_size / 2u) : (info.vocab_size > 16u ? info.vocab_size - 8u : 16u);
        ids.resize(prompt_len_synth);
        for (uint32_t i = 0; i < prompt_len_synth; ++i) {
            if (i < seed.size() && static_cast<uint32_t>(seed[i]) < info.vocab_size) {
                ids[i] = seed[i];
            } else {
                /* Deterministic multi-clause token stream with natural N-gram repeats */
                uint32_t phrase_pos = i % 64u;
                uint32_t clause_id  = (i / 64u) % 7u;
                uint32_t h = (phrase_pos * 2654435761u) ^ (clause_id * 40503u) ^ 0x9E37u;
                ids[i] = static_cast<int32_t>(64u + (h % (vmax > 128u ? (vmax - 128u) : 8u)));
            }
        }
    }

    if (mode == "embed") {
        std::vector<float> emb(info.hidden_size);
        uint32_t dim = 0; double ms = 0.0;
        rc = be_engine_embed(eng, ids.data(), static_cast<uint32_t>(ids.size()), emb.data(), &dim, &ms);
        if (rc != BE_OK) { fprintf(stderr, "embed failed rc=%d\n", rc); be_engine_free(eng); return 1; }
        printf("EMBED dim=%u ms=%.3f first8=", dim, ms);
        for (uint32_t i = 0; i < 8 && i < dim; ++i) printf("%s%.6f", i ? "," : "", emb[i]);
        printf("\n");
    } else if (mode == "vision") {
        uint32_t np = 16;
        uint32_t vdim = 0; double ms = 0.0;
        std::vector<float> pin(np * 4096), pout(np * 4096);
        for (size_t i = 0; i < pin.size(); ++i) pin[i] = sinf((float)i * 0.07f) * 0.25f;
        rc = be_engine_vision_forward(eng, pin.data(), np, pout.data(), &vdim, &ms);
        if (rc != BE_OK) { fprintf(stderr, "vision failed rc=%d\n", rc); be_engine_free(eng); return 1; }
        double l2 = 0.0;
        for (uint32_t i = 0; i < np * vdim; ++i) l2 += (double)pout[i] * (double)pout[i];
        printf("VISION patches=%u dim=%u layers=%u ms=%.2f l2=%.4f first4=%.5f,%.5f,%.5f,%.5f\n",
               np, vdim, info.has_vision, ms, sqrt(l2), pout[0], pout[1], pout[2], pout[3]);
    } else if (mode == "batch") {
        std::vector<int32_t> firsts(gen_n ? batch_b : 0u);
        double agg = 0.0;
        rc = be_engine_bench_batch(eng, batch_b, ids.data(), static_cast<uint32_t>(ids.size()), gen_n, firsts.empty() ? nullptr : firsts.data(), &agg);
        if (rc != BE_OK) { fprintf(stderr, "batch failed rc=%d\n", rc); be_engine_free(eng); return 1; }
        printf("BATCH B=%u steps=%u agg_tok_s=%.2f per_stream=%.2f first_toks=", batch_b, gen_n, agg, agg / batch_b);
        for (size_t b = 0; b < firsts.size(); ++b) printf("%s%d", b ? "," : "", firsts[b]);
        printf("\n");
    } else {
        std::vector<int32_t> out(gen_n + 16);
        uint32_t out_n = 0;
        be_gen_stats_t gs{};
        rc = be_engine_generate(eng, ids.data(), static_cast<uint32_t>(ids.size()), gen_n, eos_id,
                                spec_on, ssd_prefix.empty() ? nullptr : ssd_prefix.c_str(),
                                out.data(), &out_n, &gs);
        if (rc != BE_OK) { fprintf(stderr, "generate failed rc=%d\n", rc); be_engine_free(eng); return 1; }
        printf("GEN rank=%u prompt=%u hit=%u gen=%u ttft=%.2fms pf=%.1f tok/s dec=%.2f tok/s spec=%u/%u ssd_save=%.2fms ssd_load=%.2fms ssd_evict=%llu ssd_recycle=%llu ssd_used=%.2fMB\n",
               opts.tp_rank, gs.prompt_tokens, gs.prefix_hit_tokens, gs.generated_tokens,
               gs.ttft_ms, gs.prefill_tok_s, gs.decode_tok_s,
               gs.spec_accepted_tokens, gs.spec_draft_tokens, gs.ssd_save_ms, gs.ssd_load_ms,
               (unsigned long long)gs.ssd_evictions, (unsigned long long)gs.ssd_recycled_slabs, gs.ssd_used_mb);
        printf("TOKENS=");
        for (uint32_t i = 0; i < out_n; ++i) printf("%s%d", i ? "," : "", out[i]);
        printf("\n");

        if (replay_test) {
            std::vector<int32_t> out2(gen_n + 16);
            uint32_t out_n2 = 0;
            be_gen_stats_t gs2{};
            rc = be_engine_generate(eng, ids.data(), static_cast<uint32_t>(ids.size()), gen_n, eos_id,
                                    spec_on, ssd_prefix.empty() ? nullptr : ssd_prefix.c_str(),
                                    out2.data(), &out_n2, &gs2);
            if (rc != BE_OK) { fprintf(stderr, "replay generate failed rc=%d\n", rc); be_engine_free(eng); return 1; }
            int32_t first_diff = -1;
            uint32_t cmp_n = (out_n < out_n2) ? out_n : out_n2;
            for (uint32_t i = 0; i < cmp_n; ++i) {
                if (out[i] != out2[i]) { first_diff = static_cast<int32_t>(i); break; }
            }
            if (first_diff < 0 && out_n != out_n2) first_diff = static_cast<int32_t>(cmp_n);
            printf("REPLAY prompt=%u hit=%u gen=%u ttft=%.3fms dec=%.2f tok/s parity=%s diff=%d\n",
                   gs2.prompt_tokens, gs2.prefix_hit_tokens, gs2.generated_tokens,
                   gs2.ttft_ms, gs2.decode_tok_s, (first_diff < 0) ? "PASS" : "FAIL", first_diff);
        }

        if (spec_parity) {
            const uint32_t alt_spec = spec_on ? 0u : 1u;
            std::vector<int32_t> out_alt(gen_n + 16);
            uint32_t out_alt_n = 0;
            be_gen_stats_t gs_alt{};
            rc = be_engine_generate(eng, ids.data(), static_cast<uint32_t>(ids.size()), gen_n, eos_id,
                                    alt_spec, nullptr,
                                    out_alt.data(), &out_alt_n, &gs_alt);
            if (rc != BE_OK) { fprintf(stderr, "spec_parity generate failed rc=%d\n", rc); be_engine_free(eng); return 1; }
            int32_t first_diff = -1;
            uint32_t cmp_n = (out_n < out_alt_n) ? out_n : out_alt_n;
            for (uint32_t i = 0; i < cmp_n; ++i) {
                if (out[i] != out_alt[i]) { first_diff = static_cast<int32_t>(i); break; }
            }
            if (first_diff < 0 && out_n != out_alt_n) first_diff = static_cast<int32_t>(cmp_n);
            const double ar_dps   = spec_on ? gs_alt.decode_tok_s : gs.decode_tok_s;
            const double spec_dps = spec_on ? gs.decode_tok_s     : gs_alt.decode_tok_s;
            const uint32_t acc    = spec_on ? gs.spec_accepted_tokens : gs_alt.spec_accepted_tokens;
            const uint32_t drf    = spec_on ? gs.spec_draft_tokens    : gs_alt.spec_draft_tokens;
            printf("SPEC_PARITY prompt=%u gen=%u ar_dec=%.2f tok/s spec_dec=%.2f tok/s speedup=%.2fx spec=%u/%u parity=%s diff=%d\n",
                   gs.prompt_tokens, cmp_n, ar_dps, spec_dps,
                   (ar_dps > 0.0) ? (spec_dps / ar_dps) : 0.0,
                   acc, drf, (first_diff < 0) ? "PASS" : "FAIL", first_diff);
            if (first_diff >= 0) { be_engine_free(eng); return 1; }
        }
    }

    be_engine_free(eng);
    return 0;
}
