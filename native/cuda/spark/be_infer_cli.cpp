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

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --model <path> [--mode gen|embed|vision|batch] [--ids 1,2,3] [--gen 32] [--kv fp8|bf16|tq4] [--bf12] [--graph 0|1] [--dio 0|1] [--spec 0|1] [--ssd-prefix path] [--batch 8] [--tp 2 --rank 0|1 --port 29520 --peer ip]\n", argv[0]);
        return 2;
    }
    be_engine_opts_t opts{};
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
    uint32_t gen_n = 32;
    int32_t eos_id = -1;
    uint32_t spec_on = 0;
    std::string ssd_prefix;
    std::string engram_bench_path;
    uint32_t engram_vram = 0;
    uint32_t selftest_codecs = 0;
    uint32_t batch_b = 4;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") opts.model_path = next();
        else if (a == "--mode") mode = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--gen") gen_n = static_cast<uint32_t>(atoi(next()));
        else if (a == "--eos") eos_id = atoi(next());
        else if (a == "--kv") {
            std::string k = next();
            if (k == "bf16") opts.kv_mode = BE_KV_BF16;
            else if (k == "tq4") opts.kv_mode = BE_KV_TQ4;
            else opts.kv_mode = BE_KV_FP8_DEFAULT;
        }
        else if (a == "--bf12") opts.weight_mode = BE_WEIGHT_BF12;
        else if (a == "--graph") opts.use_cuda_graph = static_cast<uint32_t>(atoi(next()));
        else if (a == "--dio") opts.use_direct_io = static_cast<uint32_t>(atoi(next()));
        else if (a == "--spec") spec_on = static_cast<uint32_t>(atoi(next()));
        else if (a == "--ssd-prefix") ssd_prefix = next();
        else if (a == "--ssd-cache-dir") opts.ssd_cache_dir = next();
        else if (a == "--ssd-cache-mb") opts.ssd_cache_mb = static_cast<uint32_t>(atoi(next()));
        else if (a == "--batch") { batch_b = static_cast<uint32_t>(atoi(next())); opts.max_batch_size = batch_b; }
        else if (a == "--max-seq") opts.max_seq_len = static_cast<uint32_t>(atoi(next()));
        else if (a == "--tp") opts.tp_world_size = static_cast<uint32_t>(atoi(next()));
        else if (a == "--rank") opts.tp_rank = static_cast<uint32_t>(atoi(next()));
        else if (a == "--port") opts.roce_port = static_cast<uint32_t>(atoi(next()));
        else if (a == "--peer") opts.roce_peer_host = next();
        else if (a == "--vision") opts.load_vision = 1;
        else if (a == "--selftest-codecs") selftest_codecs = 1;
        else if (a == "--engram-bench") engram_bench_path = next();
        else if (a == "--engram-vram") engram_vram = 1;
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
        std::vector<int32_t> firsts(batch_b);
        double agg = 0.0;
        rc = be_engine_bench_batch(eng, batch_b, ids.data(), static_cast<uint32_t>(ids.size()), gen_n, firsts.data(), &agg);
        if (rc != BE_OK) { fprintf(stderr, "batch failed rc=%d\n", rc); be_engine_free(eng); return 1; }
        printf("BATCH B=%u steps=%u agg_tok_s=%.2f per_stream=%.2f first_toks=", batch_b, gen_n, agg, agg / batch_b);
        for (uint32_t b = 0; b < batch_b; ++b) printf("%s%d", b ? "," : "", firsts[b]);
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
    }

    be_engine_free(eng);
    return 0;
}
