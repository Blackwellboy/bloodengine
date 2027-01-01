/*
 * be_infer_cli.cpp — Native GB10 Multi-Family Inference, Embedding, Vision, Batching, SpecDec,
 *                    SSD Prefix Cache & TP=2 ConnectX-7 RoCEv2 Validation CLI.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#include "bloodengine_abi.h"
#include "spark_engine.h"
#include "spark_roce.h"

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

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s --model <path> [--mode gen|embed|vision|batch]\n"
            "  Context & KV:      [--max-context N] [--kv-cache auto|fp8|bf16|tq4] [--weights auto|native|bf12] [--prefill-chunk N]\n"
            "  Generation:        [--ids 1,2,3] [--prompt-len N] [--gen|--max-tokens N] [--eos id|-1]\n"
            "  SpecDec (Rule-0):  [--spec auto|off|on|dflash2|dfly2|dspark|mtp|ngram] [--draft-dir path] [--draft-k N] [--spec-parity]\n"
            "  Batch & Cluster:   [--max-batch N] [--tp 1|2|3|4] [--dcp 1|2|4] [--rank R] [--peer ip] [--port 29520] [--roce-selftest]\n"
            "  SSD Prefix Cache:  [--prefix-cache-dir dir] [--prefix-cache-gb G | --prefix-cache-mb M] [--prefix-file path] [--replay]\n"
            "  Expert Offloading: [--expert-offload auto|off|ram|ssd] [--expert-ram-gb G] [--expert-ssd-dir dir]\n"
            "  Engram / Vision:   [--engram auto|vram|ram|ssd|off] [--engram-dir dir] [--vision auto|on|off]\n"
            "  Hardware Controls: [--direct-io on|off] [--cuda-graph on|off] [--fast-pages auto|on|off] [--profile-ms]\n",
            argv[0]);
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
    uint32_t roce_selftest = 0;
    uint32_t batch_b = 4;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") opts.model_path = next();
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
            if (k == "bf16") opts.kv_mode = BE_KV_BF16;
            else if (k == "tq4") opts.kv_mode = BE_KV_TQ4;
            else opts.kv_mode = BE_KV_FP8_DEFAULT; /* auto / fp8 -> CUDA default FP8 E4M3 */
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
            setenv("BE_ENGRAM_MODE", em.c_str(), 1);
        }
        else if (a == "--engram-dir") opts.engram_dir = next();
        else if (a == "--engram-ram-gb") setenv("BE_ENGRAM_RAM_GB", next(), 1);
        else if (a == "--ple") setenv("BE_PLE_MODE", next(), 1);
        else if (a == "--ple-vram") setenv("BE_PLE_MODE", "vram", 1);
        else if (a == "--fabric") setenv("BE_FABRIC", next(), 1);
        else if (a == "--expert-offload") setenv("BE_EXPERT_OFFLOAD", next(), 1);
        else if (a == "--expert-ram-gb") setenv("BE_EXPERT_RAM_GB", next(), 1);
        else if (a == "--expert-ssd-dir") setenv("BE_EXPERT_SSD_DIR", next(), 1);
        else if (a == "--expert-lookahead") setenv("BE_EXPERT_LOOKAHEAD", next(), 1);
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
        else if (a == "--roce-selftest") roce_selftest = 1;
        else if (a == "--engram-bench") engram_bench_path = next();
        else if (a == "--engram-vram") engram_vram = 1;
    }
    if (prompt_len_synth > 0 && opts.max_seq_len < prompt_len_synth + gen_n + 64u) {
        opts.max_seq_len = prompt_len_synth + gen_n + 64u;
    }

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
        if (!opts.model_path && !selftest_codecs && engram_bench_path.empty()) return (rrc == BE_OK) ? 0 : 1;
    }

    if (selftest_codecs) {
        int32_t st_rc = be_engine_selftest_codecs();
        if (!opts.model_path && engram_bench_path.empty()) return (st_rc == BE_OK) ? 0 : 1;
    }
    if (!engram_bench_path.empty()) {
        int32_t eb_rc = be_engine_engram_bench(engram_bench_path.c_str(), engram_vram);
        if (!opts.model_path) return (eb_rc == BE_OK) ? 0 : 1;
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
    const char* kv_str = (opts.kv_mode == BE_KV_FP8_DEFAULT) ? "FP8_E4M3" : (opts.kv_mode == BE_KV_BF16 ? "BF16" : "TQ4");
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
