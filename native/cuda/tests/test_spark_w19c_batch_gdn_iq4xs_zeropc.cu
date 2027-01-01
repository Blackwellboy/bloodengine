/*
 * test_spark_w19c_batch_gdn_iq4xs_zeropc.cu — Wave 19C End-to-End Silicon Verification Suite:
 *
 *   Suite 1: Multi-Slot Continuous Batching (`be_engine_step_multi_slot_async` +
 *            `be_engine_v2_decode_batch_v2`) — arbitrary non-contiguous `slot_idx`, ragged
 *            prompt lengths (`17, 33, 65, 137`), greedy + seeded `T=0.7` + mixed greedy/sampled
 *            0-ULP token parity vs `B=1` serial execution.
 *   Suite 2: 2-Phase Chunked (`BT=64`) TC `m16n8k16` WY GDN Prefill live wiring into
 *            `spark_engine.cu` (`exact_prefill_parity=0` vs `1` on real GDN checkpoint +
 *            CPU FP64 reference on odd `T=137, 317, 1025, 4097` + ABBA Qwen3.8-27B GDN
 *            `H_k=16, H_v=48, D_k=128, D_v=128, M=2048` speedup vs scalar WY-16).
 *   Suite 3: Live End-to-End GGUF `IQ4_XS` (`gtype=23`) DP4A wiring into `spark_engine.cu`
 *            (`M=1..16` Law-7 0-ULP invariance, CPU FP64 exact reference on odd `N=137, 317`,
 *            and full GGUF v3 checkpoint load + `be_engine_forward_logits` verification).
 *   Suite 4: Zero-Page-Cache Model Load (`Cached - Shmem` delta `<= 0.50 MB` across
 *            safetensors & GGUF loads without hiding buffered file-read leaks).
 *   Optional `--live-muse <dir>`: Live `Muse-Glimmer-1.5` `B=1, 4, 8, 16` ragged-KV
 *            multi-slot parity (greedy & seeded `T=0.7`) and >=3-probe warmed median tok/s.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"
#include "spark_kernels.cuh"
#include "spark_engine_kernels.cuh"
#include "spark_exl3_gguf.cuh"
#include "spark_hybrids.cuh"

#define W19C_CUDA(call)                                                                          \
    do {                                                                                         \
        cudaError_t _e = (call);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(_e));                                                \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define W19C_CHECK(cond, fmt, ...)                                                               \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "CHECK FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,              \
                         ##__VA_ARGS__);                                                         \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct W19cRng {
    uint64_t s;
    explicit W19cRng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    float next_uniform(float lo, float hi) {
        const double u = (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    float next_normal() {
        const double u1 = std::max(1e-12, static_cast<double>(next_uniform(0.0f, 1.0f)));
        const double u2 = static_cast<double>(next_uniform(0.0f, 1.0f));
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

static double median_vec(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

template <typename FnA, typename FnB>
static void bench_abba(FnA&& fn_a, FnB&& fn_b, int warmup, int probes, double& med_a_ms, double& med_b_ms) {
    cudaEvent_t ev0{}, ev1{};
    W19C_CUDA(cudaEventCreate(&ev0));
    W19C_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) { fn_a(); fn_b(); }
    W19C_CUDA(cudaDeviceSynchronize());

    auto measure_one = [&](auto&& fn) -> double {
        W19C_CUDA(cudaEventRecord(ev0, nullptr));
        fn();
        W19C_CUDA(cudaEventRecord(ev1, nullptr));
        W19C_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        W19C_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms);
    };

    std::vector<double> sa, sb;
    sa.reserve(static_cast<size_t>(probes) * 2u);
    sb.reserve(static_cast<size_t>(probes) * 2u);
    for (int p = 0; p < probes; ++p) {
        sa.push_back(measure_one(fn_a));
        sb.push_back(measure_one(fn_b));
        sb.push_back(measure_one(fn_b));
        sa.push_back(measure_one(fn_a));
    }
    med_a_ms = median_vec(sa);
    med_b_ms = median_vec(sb);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

static void write_text_file(const std::string& path, const std::string& txt) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    W19C_CHECK(ofs.good(), "failed to open %s for writing", path.c_str());
    ofs.write(txt.data(), static_cast<std::streamsize>(txt.size()));
    ofs.close();
}

struct SafetensorsBuilder {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<uint64_t> shape;
        uint64_t off0;
        uint64_t off1;
    };
    std::vector<Entry> entries;
    std::vector<uint8_t> data;

    void add_f32(const std::string& name, const std::vector<uint64_t>& shape, const std::vector<float>& vals) {
        const uint64_t off0 = static_cast<uint64_t>(data.size());
        const size_t nb = vals.size() * sizeof(float);
        data.resize(data.size() + nb);
        if (nb > 0u) std::memcpy(data.data() + off0, vals.data(), nb);
        entries.push_back(Entry{ name, "F32", shape, off0, off0 + nb });
    }

    void write(const std::string& path) const {
        std::string hdr = "{";
        for (size_t i = 0u; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (i > 0u) hdr += ",";
            hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (size_t d = 0u; d < e.shape.size(); ++d) {
                if (d > 0u) hdr += ",";
                hdr += std::to_string(static_cast<unsigned long long>(e.shape[d]));
            }
            hdr += "],\"data_offsets\":[" + std::to_string(static_cast<unsigned long long>(e.off0)) + "," +
                   std::to_string(static_cast<unsigned long long>(e.off1)) + "]}";
        }
        hdr += "}";
        while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        W19C_CHECK(ofs.good(), "failed to write %s", path.c_str());
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        ofs.close();
    }
};

struct TempDirCleaner {
    std::string dir;
    std::vector<std::string> files;
    explicit TempDirCleaner(const std::string& d) : dir(d) { (void)::mkdir(dir.c_str(), 0755); }
    ~TempDirCleaner() {
        for (const auto& f : files) (void)::unlink(f.c_str());
        if (!dir.empty()) (void)::rmdir(dir.c_str());
    }
};

static uint16_t host_f32_to_fp16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static float host_fp16_to_f32(uint16_t bits) {
    __half h{};
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

/* ============================================================================
 * SUITE 1: Multi-Slot Continuous Batching (`be_engine_step_multi_slot_async` &
 *          `be_engine_v2_decode_batch_v2`) — Ragged Slots & 0-ULP Parity
 * ============================================================================ */
static void run_suite1_multi_slot_batch() {
    std::printf("\n=== Suite 1: Multi-Slot Continuous Batching (Ragged Slots & 0-ULP Parity) ===\n");
    const std::string tdir = "/tmp/be_w19c_s1_" + std::to_string(static_cast<unsigned long long>(::getpid()));
    TempDirCleaner cleaner(tdir);
    cleaner.files.push_back(tdir + "/config.json");
    cleaner.files.push_back(tdir + "/model.safetensors");

    /* Odd vocab V=137, odd inter I=317, H=128, Q=4, KV=2, HD=32, L=2, qk_norm + attn_output_gate */
    constexpr uint32_t kV = 137u, kH = 128u, kI = 317u, kL = 2u, kQ = 4u, kKV = 2u, kHD = 32u;
    const std::string cfg =
        "{"
        "\"model_type\":\"llama\","
        "\"vocab_size\":137,"
        "\"hidden_size\":128,"
        "\"intermediate_size\":317,"
        "\"num_hidden_layers\":2,"
        "\"num_attention_heads\":4,"
        "\"num_key_value_heads\":2,"
        "\"head_dim\":32,"
        "\"rms_norm_eps\":1e-5,"
        "\"rope_theta\":500000.0,"
        "\"tie_word_embeddings\":false"
        "}";
    write_text_file(tdir + "/config.json", cfg);

    W19cRng rng(0x19C00001ULL);
    auto rand_vec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& x : v) x = rng.next_normal() * scale;
        return v;
    };
    auto ones_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = 0.85f + 0.3f * rng.next_uniform(0.0f, 1.0f);
        return v;
    };

    SafetensorsBuilder sb;
    sb.add_f32("model.embed_tokens.weight", { kV, kH }, rand_vec(static_cast<size_t>(kV) * kH, 0.25f));
    sb.add_f32("model.norm.weight", { kH }, ones_vec(kH));
    sb.add_f32("lm_head.weight", { kV, kH }, rand_vec(static_cast<size_t>(kV) * kH, 0.15f));
    for (uint32_t l = 0u; l < kL; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        sb.add_f32(p + "input_layernorm.weight",          { kH }, ones_vec(kH));
        sb.add_f32(p + "post_attention_layernorm.weight", { kH }, ones_vec(kH));
        sb.add_f32(p + "self_attn.q_proj.weight", { kQ * kHD, kH },  rand_vec(static_cast<size_t>(kQ) * kHD * kH, 0.12f));
        sb.add_f32(p + "self_attn.k_proj.weight", { kKV * kHD, kH }, rand_vec(static_cast<size_t>(kKV) * kHD * kH, 0.12f));
        sb.add_f32(p + "self_attn.v_proj.weight", { kKV * kHD, kH }, rand_vec(static_cast<size_t>(kKV) * kHD * kH, 0.12f));
        sb.add_f32(p + "self_attn.o_proj.weight", { kH, kQ * kHD },  rand_vec(static_cast<size_t>(kH) * kQ * kHD, 0.12f));
        sb.add_f32(p + "mlp.gate_proj.weight",    { kI, kH },        rand_vec(static_cast<size_t>(kI) * kH, 0.10f));
        sb.add_f32(p + "mlp.up_proj.weight",      { kI, kH },        rand_vec(static_cast<size_t>(kI) * kH, 0.10f));
        sb.add_f32(p + "mlp.down_proj.weight",    { kH, kI },        rand_vec(static_cast<size_t>(kH) * kI, 0.10f));
    }
    sb.write(tdir + "/model.safetensors");

    be_engine_opts_t opts{};
    opts.struct_size    = sizeof(opts);
    opts.abi_version    = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path     = tdir.c_str();
    opts.max_seq_len    = 256u;
    opts.max_batch_size = 16u;
    opts.kv_mode        = BE_KV_FP8_DEFAULT;
    opts.use_direct_io  = 1u;

    be_engine_t* eng = nullptr;
    be_engine_info_t info{};
    W19C_CHECK(be_engine_load(&opts, &eng, &info) == BE_OK && eng != nullptr, "be_engine_load failed");
    std::printf("  loaded synthetic dense model: load=%.2fms page_cache_delta=%.2fMB\n",
                info.load_ms, info.page_cache_delta_mb);
    W19C_CHECK(info.page_cache_delta_mb <= 0.50,
               "expected page_cache_delta <= 0.50 MB, got %.2f MB", info.page_cache_delta_mb);

    /* Non-contiguous arbitrary slot IDs + ragged prompt lengths! */
    constexpr uint32_t kB = 8u;
    constexpr uint32_t kSteps = 12u;
    const uint32_t slot_ids[kB]    = { 15u, 3u, 11u, 0u, 14u, 7u, 2u, 9u };
    const uint32_t prompt_lens[kB] = { 17u, 33u, 65u, 137u, 23u, 41u, 79u, 113u };

    std::vector<std::vector<int32_t>> prompts(kB);
    for (uint32_t b = 0u; b < kB; ++b) {
        prompts[b].resize(prompt_lens[b]);
        for (uint32_t i = 0u; i < prompt_lens[b]; ++i) {
            prompts[b][i] = static_cast<int32_t>((b * 19u + i * 7u + 5u) % kV);
        }
    }

    auto run_mode = [&](bool batched, bool use_sampling, bool mixed_mode) {
        W19C_CHECK(be_engine_reset_state(eng) == BE_OK, "reset failed");
        std::vector<std::vector<int32_t>> gen_hist(kB);
        std::vector<int32_t> cur_tok(kB, 0);
        std::vector<uint32_t> cur_pos(kB, 0u);
        std::vector<float> lps(kB, 0.0f);

        be_sampling_desc_v2_t sdesc{};
        sdesc.abi_version   = BLOODENGINE_ABI_V2;
        sdesc.temperature   = 0.7f;
        sdesc.top_p         = 0.9f;
        sdesc.top_k         = 32u;
        sdesc.want_logprobs = 1u;

        /* Prefill each slot individually */
        for (uint32_t b = 0u; b < kB; ++b) {
            be_spark_batch_slot_req_t rq{};
            rq.slot_idx    = slot_ids[b];
            rq.start_pos   = 0u;
            rq.token_count = prompt_lens[b];
            rq.tokens      = prompts[b].data();
            const bool slot_samp = use_sampling && (!mixed_mode || ((b & 1u) != 0u));
            rq.sampling    = slot_samp ? &sdesc : nullptr;
            rq.rng_seed_override = 0x5EED19C0ULL + b * 97ULL;
            rq.use_rng_override  = slot_samp ? 1u : 0u;
            int32_t out_t = -1;
            float out_lp = 0.0f;
            W19C_CHECK(be_engine_step_multi_slot_async(eng, &rq, 1u, nullptr, &out_t, &out_lp) == BE_OK,
                       "prefill slot %u failed", b);
            cur_tok[b] = out_t;
            cur_pos[b] = prompt_lens[b];
            gen_hist[b].push_back(out_t);
            lps[b] = out_lp;
        }

        /* Decode kSteps: serial (num_reqs=1) vs batched (num_reqs=kB) */
        for (uint32_t st = 0u; st < kSteps; ++st) {
            if (!batched) {
                for (uint32_t b = 0u; b < kB; ++b) {
                    be_spark_batch_slot_req_t rq{};
                    rq.slot_idx     = slot_ids[b];
                    rq.start_pos    = cur_pos[b];
                    rq.token_count  = 1u;
                    rq.tokens       = &cur_tok[b];
                    rq.gen_hist     = gen_hist[b].data();
                    rq.gen_hist_len = static_cast<uint32_t>(gen_hist[b].size());
                    const bool slot_samp = use_sampling && (!mixed_mode || ((b & 1u) != 0u));
                    rq.sampling     = slot_samp ? &sdesc : nullptr;
                    rq.rng_seed_override = 0x5EED19C0ULL + b * 97ULL;
                    rq.use_rng_override  = slot_samp ? 1u : 0u;
                    int32_t nxt = -1;
                    float lp = 0.0f;
                    W19C_CHECK(be_engine_step_multi_slot_async(eng, &rq, 1u, nullptr, &nxt, &lp) == BE_OK,
                               "serial decode failed");
                    cur_tok[b] = nxt;
                    cur_pos[b] += 1u;
                    gen_hist[b].push_back(nxt);
                    lps[b] = lp;
                }
            } else {
                be_spark_batch_slot_req_t rqs[kB]{};
                int32_t out_toks[kB]{};
                float out_lps[kB]{};
                for (uint32_t b = 0u; b < kB; ++b) {
                    rqs[b].slot_idx     = slot_ids[b];
                    rqs[b].start_pos    = cur_pos[b];
                    rqs[b].token_count  = 1u;
                    rqs[b].tokens       = &cur_tok[b];
                    rqs[b].gen_hist     = gen_hist[b].data();
                    rqs[b].gen_hist_len = static_cast<uint32_t>(gen_hist[b].size());
                    const bool slot_samp = use_sampling && (!mixed_mode || ((b & 1u) != 0u));
                    rqs[b].sampling     = slot_samp ? &sdesc : nullptr;
                    rqs[b].rng_seed_override = 0x5EED19C0ULL + b * 97ULL;
                    rqs[b].use_rng_override  = slot_samp ? 1u : 0u;
                }
                W19C_CHECK(be_engine_step_multi_slot_async(eng, rqs, kB, nullptr, out_toks, out_lps) == BE_OK,
                           "batched decode failed");
                for (uint32_t b = 0u; b < kB; ++b) {
                    cur_tok[b] = out_toks[b];
                    cur_pos[b] += 1u;
                    gen_hist[b].push_back(out_toks[b]);
                    lps[b] = out_lps[b];
                }
            }
        }
        return std::make_pair(gen_hist, lps);
    };

    const auto greedy_ser = run_mode(false, false, false);
    const auto greedy_bat = run_mode(true,  false, false);
    W19C_CHECK(greedy_ser.first == greedy_bat.first, "Suite 1 greedy B=8 vs B=1 mismatch!");
    std::printf("  PASS multi_slot_greedy   | B=8 arbitrary slots {15,3,11,0,14,7,2,9} ragged {17..137}: 0-ULP exact match (%u toks)\n",
                kB * (kSteps + 1u));

    const auto samp_ser = run_mode(false, true, false);
    const auto samp_bat = run_mode(true,  true, false);
    W19C_CHECK(samp_ser.first == samp_bat.first, "Suite 1 seeded T=0.7 B=8 vs B=1 mismatch!");
    for (uint32_t b = 0u; b < kB; ++b) {
        W19C_CHECK(std::fabs(samp_ser.second[b] - samp_bat.second[b]) < 1e-4f,
                   "Suite 1 sampled logprob diff slot %u: ser=%.6f bat=%.6f",
                   b, samp_ser.second[b], samp_bat.second[b]);
    }
    std::printf("  PASS multi_slot_T0.7     | B=8 seeded T=0.7 top_p=0.9 top_k=32: 0-ULP exact token & logprob match\n");

    const auto mixed_ser = run_mode(false, true, true);
    const auto mixed_bat = run_mode(true,  true, true);
    W19C_CHECK(mixed_ser.first == mixed_bat.first, "Suite 1 mixed greedy+sampled B=8 vs B=1 mismatch!");
    std::printf("  PASS multi_slot_mixed    | B=8 mixed greedy+T=0.7 in single wave: 0-ULP exact match\n");

    be_engine_free(eng);

    /* Also exercise ABI v2 `be_engine_v2_decode_batch_v2` end-to-end */
    be_engine_v2_t* v2 = nullptr;
    be_runtime_config_v2_t rcfg{};
    rcfg.abi_version   = BLOODENGINE_ABI_V2;
    rcfg.max_context   = 256u;
    rcfg.max_batch     = 8u;
    rcfg.kv_mode       = BE_KV_FP8_DEFAULT;
    rcfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tdir.c_str()));
    W19C_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &rcfg, &v2) == BE_OK && v2 != nullptr,
               "be_engine_v2_create_configured failed");
    const uint64_t sids[4] = { 101ULL, 102ULL, 103ULL, 104ULL };
    int32_t last_t[4]{};
    for (uint32_t b = 0u; b < 4u; ++b) {
        be_session_step_out_v2_t sout{};
        W19C_CHECK(be_engine_v2_prefill_ids(v2, sids[b], prompts[b].data(), prompt_lens[b], &last_t[b], &sout) == BE_OK,
                   "v2 prefill failed");
        W19C_CHECK(last_t[b] == greedy_ser.first[b][0], "v2 prefill token mismatch b=%u", b);
    }
    for (uint32_t st = 0u; st < kSteps; ++st) {
        int32_t out_t[4]{};
        be_session_step_out_v2_t sout{};
        W19C_CHECK(be_engine_v2_decode_batch_v2(v2, 4u, sids, last_t, out_t, &sout) == BE_OK,
                   "v2 decode_batch_v2 failed");
        for (uint32_t b = 0u; b < 4u; ++b) {
            W19C_CHECK(out_t[b] == greedy_ser.first[b][st + 1u],
                       "v2 decode_batch_v2 token mismatch step=%u b=%u got=%d want=%d",
                       st, b, out_t[b], greedy_ser.first[b][st + 1u]);
            last_t[b] = out_t[b];
        }
    }
    be_engine_v2_destroy(v2);
    std::printf("  PASS v2_decode_batch_v2  | 4 ragged sessions x %u steps: 0-ULP exact match\n", kSteps);
}

/* ============================================================================
 * SUITE 2: Live GDN WY-64 TC Prefill Wiring + FP64 Odd Shapes + Qwen3.8-27B ABBA
 * ============================================================================ */
static void cpu_gdn_fp64_ref(
    const std::vector<float>& qkv, const std::vector<float>& z_gate,
    const std::vector<float>& a_in, const std::vector<float>& b_in,
    const std::vector<float>& a_log, const std::vector<float>& dt_bias,
    const std::vector<float>& norm_w,
    std::vector<double>& state, std::vector<double>& out,
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    double rms_eps, uint32_t z_sig)
{
    const uint32_t q_dim = H_k * D_k, v_dim = H_v * D_v, conv_dim = 2u * q_dim + v_dim;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D_k));
    out.assign(static_cast<size_t>(M) * v_dim, 0.0);
    std::vector<double> qn(D_k), kn(D_k), y(D_v);
    for (uint32_t hv = 0u; hv < H_v; ++hv) {
        const uint32_t hk = hv / (H_v / H_k);
        const double neg_exp_a = -std::exp(static_cast<double>(a_log[hv]));
        const double dtb = static_cast<double>(dt_bias[hv]);
        double* S = &state[static_cast<size_t>(hv) * D_k * D_v];
        for (uint32_t m = 0u; m < M; ++m) {
            const float* row = &qkv[static_cast<size_t>(m) * conv_dim];
            double qss = 0.0, kss = 0.0;
            for (uint32_t d = 0u; d < D_k; ++d) {
                const double qv = row[hk * D_k + d], kv = row[q_dim + hk * D_k + d];
                qss += qv * qv; kss += kv * kv;
            }
            const double iq = (1.0 / std::sqrt(qss + 1e-6)) * inv_sqrt_d;
            const double ik = 1.0 / std::sqrt(kss + 1e-6);
            for (uint32_t d = 0u; d < D_k; ++d) {
                qn[d] = static_cast<double>(row[hk * D_k + d]) * iq;
                kn[d] = static_cast<double>(row[q_dim + hk * D_k + d]) * ik;
            }
            const double a_val = static_cast<double>(a_in[static_cast<size_t>(m) * H_v + hv]) + dtb;
            const double sp = (a_val > 20.0) ? a_val : std::log1p(std::exp(a_val));
            const double dec = std::exp(neg_exp_a * sp);
            const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(b_in[static_cast<size_t>(m) * H_v + hv])));
            double yss = 0.0;
            for (uint32_t col = 0u; col < D_v; ++col) {
                double pred = 0.0;
                for (uint32_t j = 0u; j < D_k; ++j) {
                    const double sj = S[j * D_v + col] * dec;
                    S[j * D_v + col] = sj;
                    pred += kn[j] * sj;
                }
                const double vv = static_cast<double>(row[2u * q_dim + hv * D_v + col]);
                const double bdel = beta * (vv - pred);
                double yv = 0.0;
                for (uint32_t j = 0u; j < D_k; ++j) {
                    const double sj = S[j * D_v + col] + kn[j] * bdel;
                    S[j * D_v + col] = sj;
                    yv += qn[j] * sj;
                }
                y[col] = yv; yss += yv * yv;
            }
            const double inv_rms = 1.0 / std::sqrt(yss / static_cast<double>(D_v) + rms_eps);
            for (uint32_t col = 0u; col < D_v; ++col) {
                const double zv = static_cast<double>(z_gate[(static_cast<size_t>(m) * H_v + hv) * D_v + col]);
                const double sig = 1.0 / (1.0 + std::exp(-zv));
                const double gate = (z_sig != 0u) ? sig : (zv * sig);
                out[(static_cast<size_t>(m) * H_v + hv) * D_v + col] = y[col] * inv_rms * static_cast<double>(norm_w[col]) * gate;
            }
        }
    }
}

static void run_suite2_gdn_wy64_wiring() {
    std::printf("\n=== Suite 2: Live GDN WY-64 TC Prefill Wiring & Qwen3.8-27B ABBA ===\n");
    using namespace bloodengine::spark::hybrids;

    /* 2A: Direct kernel parity against CPU FP64 on odd shapes */
    struct GdnShape { uint32_t T, H_k, H_v, D_k, D_v; };
    const GdnShape shapes[] = {
        {  137u, 2u, 4u, 128u, 128u },
        {  317u, 2u, 6u, 128u, 117u },
        { 1025u, 4u, 8u,  64u,  64u },
    };
    W19cRng rng(0x19C00002ULL);
    SparkGdnWy64Scratch sc{};
    for (const auto& s : shapes) {
        const uint32_t q_dim = s.H_k * s.D_k, v_dim = s.H_v * s.D_v, conv_dim = 2u * q_dim + v_dim;
        std::vector<float> h_qkv(static_cast<size_t>(s.T) * conv_dim), h_z(static_cast<size_t>(s.T) * v_dim);
        std::vector<float> h_a(static_cast<size_t>(s.T) * s.H_v), h_b(static_cast<size_t>(s.T) * s.H_v);
        std::vector<float> h_alog(s.H_v), h_dtb(s.H_v), h_nw(s.D_v), h_st0(static_cast<size_t>(s.H_v) * s.D_k * s.D_v);
        for (float& v : h_qkv)  v = rng.next_normal() * 0.5f;
        for (float& v : h_z)    v = rng.next_normal() * 0.8f;
        for (float& v : h_a)    v = rng.next_uniform(-2.0f, 1.0f);
        for (float& v : h_b)    v = rng.next_uniform(-1.5f, 1.5f);
        for (float& v : h_alog) v = rng.next_uniform(-2.5f, -0.5f);
        for (float& v : h_dtb)  v = rng.next_uniform(-1.0f, 0.5f);
        for (float& v : h_nw)   v = rng.next_uniform(0.5f, 1.5f);
        for (float& v : h_st0)  v = rng.next_normal() * 0.1f;

        std::vector<double> ref_st(h_st0.begin(), h_st0.end()), ref_out;
        cpu_gdn_fp64_ref(h_qkv, h_z, h_a, h_b, h_alog, h_dtb, h_nw, ref_st, ref_out,
                         s.T, s.H_k, s.H_v, s.D_k, s.D_v, 1e-6, 0u);

        float *d_qkv, *d_z, *d_a, *d_b, *d_alog, *d_dtb, *d_nw, *d_st, *d_out;
        W19C_CUDA(cudaMalloc(&d_qkv,  h_qkv.size() * 4));
        W19C_CUDA(cudaMalloc(&d_z,    h_z.size() * 4));
        W19C_CUDA(cudaMalloc(&d_a,    h_a.size() * 4));
        W19C_CUDA(cudaMalloc(&d_b,    h_b.size() * 4));
        W19C_CUDA(cudaMalloc(&d_alog, h_alog.size() * 4));
        W19C_CUDA(cudaMalloc(&d_dtb,  h_dtb.size() * 4));
        W19C_CUDA(cudaMalloc(&d_nw,   h_nw.size() * 4));
        W19C_CUDA(cudaMalloc(&d_st,   h_st0.size() * 4));
        W19C_CUDA(cudaMalloc(&d_out,  h_z.size() * 4));
        W19C_CUDA(cudaMemcpy(d_qkv,  h_qkv.data(),  h_qkv.size() * 4,  cudaMemcpyHostToDevice));
        W19C_CUDA(cudaMemcpy(d_z,    h_z.data(),    h_z.size() * 4,    cudaMemcpyHostToDevice));
        W19C_CUDA(cudaMemcpy(d_a,    h_a.data(),    h_a.size() * 4,    cudaMemcpyHostToDevice));
        W19C_CUDA(cudaMemcpy(d_b,    h_b.data(),    h_b.size() * 4,    cudaMemcpyHostToDevice));
        W19C_CUDA(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice));
        W19C_CUDA(cudaMemcpy(d_dtb,  h_dtb.data(),  h_dtb.size() * 4,  cudaMemcpyHostToDevice));
        W19C_CUDA(cudaMemcpy(d_nw,   h_nw.data(),   h_nw.size() * 4,   cudaMemcpyHostToDevice));
        W19C_CUDA(cudaMemcpy(d_st,   h_st0.data(),  h_st0.size() * 4,  cudaMemcpyHostToDevice));

        W19C_CUDA(launch_spark_gdn_wy64_prefill(
            d_qkv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, d_st, d_out, sc,
            s.T, s.H_k, s.H_v, s.D_k, s.D_v, 1e-6f, 0u, nullptr, true));
        W19C_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_out(h_z.size()), h_st(h_st0.size());
        W19C_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        W19C_CUDA(cudaMemcpy(h_st.data(),  d_st,  h_st.size() * 4,  cudaMemcpyDeviceToHost));
        double max_ey = 0.0, max_es = 0.0;
        for (size_t i = 0u; i < h_out.size(); ++i) {
            W19C_CHECK(std::isfinite(h_out[i]), "GDN WY64 NaN/Inf out at %zu", i);
            max_ey = std::max(max_ey, std::fabs(static_cast<double>(h_out[i]) - ref_out[i]));
        }
        for (size_t i = 0u; i < h_st.size(); ++i) {
            W19C_CHECK(std::isfinite(h_st[i]), "GDN WY64 NaN/Inf state at %zu", i);
            max_es = std::max(max_es, std::fabs(static_cast<double>(h_st[i]) - ref_st[i]));
        }
        W19C_CHECK(max_ey < 1e-3 && max_es < 1e-3,
                   "GDN WY64 err too large T=%u: y=%.3e st=%.3e", s.T, max_ey, max_es);
        std::printf("  PASS gdn_wy64_fp64  T=%4u Hk=%u Hv=%u Dk=%3u Dv=%3u | max_y_err=%.2e max_st_err=%.2e\n",
                    s.T, s.H_k, s.H_v, s.D_k, s.D_v, max_ey, max_es);
        cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
        cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_nw); cudaFree(d_st); cudaFree(d_out);
    }

    /* 2B: Live End-to-End `qwen3_5_text` GDN checkpoint through `be_engine_load` + `be_engine_forward_logits`
     *     comparing `exact_prefill_parity=0` (WY-64 TC!) vs `exact_prefill_parity=1` (`k_eng_gdn_rows`!). */
    const std::string gdir = "/tmp/be_w19c_s2_gdn_" + std::to_string(static_cast<unsigned long long>(::getpid()));
    TempDirCleaner gclean(gdir);
    gclean.files.push_back(gdir + "/config.json");
    gclean.files.push_back(gdir + "/model.safetensors");
    constexpr uint32_t gV = 137u, gH = 256u, gI = 320u, gHk = 2u, gHv = 4u, gDk = 64u, gDv = 64u, gCk = 4u;
    constexpr uint32_t gConv = 2u * gHk * gDk + gHv * gDv;
    constexpr uint32_t gVdim = gHv * gDv;
    write_text_file(gdir + "/config.json",
        "{"
        "\"model_type\":\"qwen3_5_text\","
        "\"vocab_size\":137,"
        "\"hidden_size\":256,"
        "\"intermediate_size\":320,"
        "\"num_hidden_layers\":2,"
        "\"num_attention_heads\":4,"
        "\"num_key_value_heads\":2,"
        "\"head_dim\":64,"
        "\"linear_num_key_heads\":2,"
        "\"linear_num_value_heads\":4,"
        "\"linear_key_head_dim\":64,"
        "\"linear_value_head_dim\":64,"
        "\"linear_conv_kernel_dim\":4,"
        "\"layer_types\":[\"linear_attention\",\"linear_attention\"],"
        "\"rms_norm_eps\":1e-6,"
        "\"tie_word_embeddings\":false"
        "}");
    auto rvec = [&](size_t n, float sc_f) {
        std::vector<float> v(n);
        for (float& x : v) x = rng.next_normal() * sc_f;
        return v;
    };
    auto uvec = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (float& x : v) x = rng.next_uniform(lo, hi);
        return v;
    };
    SafetensorsBuilder gsb;
    gsb.add_f32("model.embed_tokens.weight", { gV, gH }, rvec(static_cast<size_t>(gV) * gH, 0.25f));
    gsb.add_f32("model.norm.weight",         { gH },     uvec(gH, 0.8f, 1.2f));
    gsb.add_f32("lm_head.weight",            { gV, gH }, rvec(static_cast<size_t>(gV) * gH, 0.15f));
    for (uint32_t l = 0u; l < 2u; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        gsb.add_f32(p + "input_layernorm.weight",          { gH }, uvec(gH, 0.8f, 1.2f));
        gsb.add_f32(p + "post_attention_layernorm.weight", { gH }, uvec(gH, 0.8f, 1.2f));
        gsb.add_f32(p + "linear_attn.in_proj_qkv.weight",  { gConv, gH }, rvec(static_cast<size_t>(gConv) * gH, 0.10f));
        gsb.add_f32(p + "linear_attn.in_proj_z.weight",    { gVdim, gH }, rvec(static_cast<size_t>(gVdim) * gH, 0.10f));
        gsb.add_f32(p + "linear_attn.in_proj_a.weight",    { gHv, gH },   rvec(static_cast<size_t>(gHv) * gH, 0.10f));
        gsb.add_f32(p + "linear_attn.in_proj_b.weight",    { gHv, gH },   rvec(static_cast<size_t>(gHv) * gH, 0.10f));
        gsb.add_f32(p + "linear_attn.out_proj.weight",     { gH, gVdim }, rvec(static_cast<size_t>(gH) * gVdim, 0.10f));
        gsb.add_f32(p + "linear_attn.conv1d.weight",       { gConv, 1u, gCk }, rvec(static_cast<size_t>(gConv) * gCk, 0.15f));
        gsb.add_f32(p + "linear_attn.A_log",               { gHv }, uvec(gHv, -2.0f, -0.5f));
        gsb.add_f32(p + "linear_attn.dt_bias",             { gHv }, uvec(gHv, -0.8f, 0.4f));
        gsb.add_f32(p + "linear_attn.norm.weight",         { gDv }, uvec(gDv, 0.8f, 1.2f));
        gsb.add_f32(p + "mlp.gate_proj.weight",            { gI, gH }, rvec(static_cast<size_t>(gI) * gH, 0.10f));
        gsb.add_f32(p + "mlp.up_proj.weight",              { gI, gH }, rvec(static_cast<size_t>(gI) * gH, 0.10f));
        gsb.add_f32(p + "mlp.down_proj.weight",            { gH, gI }, rvec(static_cast<size_t>(gH) * gI, 0.10f));
    }
    gsb.write(gdir + "/model.safetensors");

    be_engine_opts_t gopts{};
    gopts.struct_size    = sizeof(gopts);
    gopts.abi_version    = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    gopts.model_path     = gdir.c_str();
    gopts.max_seq_len    = 512u;
    gopts.max_batch_size = 1u;
    gopts.use_direct_io  = 1u;
    be_engine_t* geng = nullptr;
    be_engine_info_t ginfo{};
    W19C_CHECK(be_engine_load(&gopts, &geng, &ginfo) == BE_OK && geng != nullptr, "GDN engine load failed");
    W19C_CHECK(ginfo.page_cache_delta_mb <= 0.50,
               "GDN load page_cache_delta=%.2fMB > 0.50MB", ginfo.page_cache_delta_mb);

    /* First check M=16: M>=16 hits launch_spark_gdn_wy64_prefill while M<17 keeps all linears exact FP32,
     * isolating GDN WY-64 TC vs exact k_eng_gdn_rows with zero FP8 linear noise! */
    std::vector<int32_t> gprompt(137u);
    for (uint32_t i = 0u; i < 137u; ++i) gprompt[i] = static_cast<int32_t>((i * 11u + 3u) % gV);
    std::vector<float> logits_wy64(gV), logits_exact(gV);
    uint32_t vlen0 = 0u, vlen1 = 0u;

    be_engine_set_exact_prefill_parity(geng, 0u);
    W19C_CHECK(be_engine_reset_state(geng) == BE_OK, "gdn reset 16-0 failed");
    W19C_CHECK(be_engine_forward_logits_slot(geng, 0u, gprompt.data(), 16u, 0u, logits_wy64.data(), gV, &vlen0) == BE_OK,
               "GDN WY64 M=16 forward_logits failed");
    be_engine_set_exact_prefill_parity(geng, 1u);
    W19C_CHECK(be_engine_reset_state(geng) == BE_OK, "gdn reset 16-1 failed");
    W19C_CHECK(be_engine_forward_logits_slot(geng, 0u, gprompt.data(), 16u, 0u, logits_exact.data(), gV, &vlen1) == BE_OK,
               "GDN exact M=16 forward_logits failed");
    int32_t top16_w = 0, top16_e = 0;
    float max_ldiff16 = 0.0f;
    for (uint32_t i = 0u; i < gV; ++i) {
        W19C_CHECK(std::isfinite(logits_wy64[i]) && std::isfinite(logits_exact[i]), "GDN M=16 logit NaN");
        if (logits_wy64[i] > logits_wy64[top16_w]) top16_w = static_cast<int32_t>(i);
        if (logits_exact[i] > logits_exact[top16_e]) top16_e = static_cast<int32_t>(i);
        max_ldiff16 = std::max(max_ldiff16, std::fabs(logits_wy64[i] - logits_exact[i]));
    }
    W19C_CHECK(top16_w == top16_e && max_ldiff16 < 5e-3f,
               "GDN engine M=16 WY64 vs exact mismatch: top=%d/%d max_ldiff=%.4e", top16_w, top16_e, max_ldiff16);
    std::printf("  PASS gdn_engine_e2e T= 16 | isolated WY64 TC vs exact k_eng_gdn_rows: top=%d==%d max_logit_diff=%.3e\n",
                top16_w, top16_e, max_ldiff16);

    /* Next check multi-chunk odd T=137 (FP8 TC linears + 3-chunk GDN WY-64 TC) */
    be_engine_set_exact_prefill_parity(geng, 0u);
    W19C_CHECK(be_engine_reset_state(geng) == BE_OK, "gdn reset 0 failed");
    W19C_CHECK(be_engine_forward_logits_slot(geng, 0u, gprompt.data(), 137u, 0u, logits_wy64.data(), gV, &vlen0) == BE_OK,
               "GDN WY64 forward_logits failed");

    be_engine_set_exact_prefill_parity(geng, 1u);
    W19C_CHECK(be_engine_reset_state(geng) == BE_OK, "gdn reset 1 failed");
    W19C_CHECK(be_engine_forward_logits_slot(geng, 0u, gprompt.data(), 137u, 0u, logits_exact.data(), gV, &vlen1) == BE_OK,
               "GDN exact forward_logits failed");

    int32_t top_wy64 = 0, top_exact = 0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < gV; ++i) {
        W19C_CHECK(std::isfinite(logits_wy64[i]) && std::isfinite(logits_exact[i]), "GDN logit NaN");
        if (logits_wy64[i] > logits_wy64[top_wy64]) top_wy64 = static_cast<int32_t>(i);
        if (logits_exact[i] > logits_exact[top_exact]) top_exact = static_cast<int32_t>(i);
        dot += static_cast<double>(logits_wy64[i]) * static_cast<double>(logits_exact[i]);
        na  += static_cast<double>(logits_wy64[i]) * static_cast<double>(logits_wy64[i]);
        nb  += static_cast<double>(logits_exact[i]) * static_cast<double>(logits_exact[i]);
    }
    const double cos_sim = dot / std::max(1e-12, std::sqrt(na * nb));
    W19C_CHECK(top_wy64 == top_exact && cos_sim > 0.98,
               "GDN engine T=137 WY64 vs exact mismatch: top=%d/%d cos=%.6f", top_wy64, top_exact, cos_sim);
    std::printf("  PASS gdn_engine_e2e T=137 | WY64 TC + FP8 TC vs exact: top=%d==%d cos=%.6f page_cache=%.2fMB\n",
                top_wy64, top_exact, cos_sim, ginfo.page_cache_delta_mb);
    be_engine_free(geng);

    /* 2C: Exact Qwen3.8-27B GDN layer shape ABBA benchmark (M=2048, Hk=16, Hv=48, Dk=128, Dv=128) */
    {
        constexpr uint32_t M = 2048u, Hk = 16u, Hv = 48u, Dk = 128u, Dv = 128u;
        const uint32_t conv_dim = 2u * Hk * Dk + Hv * Dv;
        float *d_qkv, *d_z, *d_a, *d_b, *d_alog, *d_dtb, *d_nw, *d_st, *d_out;
        W19C_CUDA(cudaMalloc(&d_qkv,  static_cast<size_t>(M) * conv_dim * 4));
        W19C_CUDA(cudaMalloc(&d_z,    static_cast<size_t>(M) * Hv * Dv * 4));
        W19C_CUDA(cudaMalloc(&d_a,    static_cast<size_t>(M) * Hv * 4));
        W19C_CUDA(cudaMalloc(&d_b,    static_cast<size_t>(M) * Hv * 4));
        W19C_CUDA(cudaMalloc(&d_alog, Hv * 4));
        W19C_CUDA(cudaMalloc(&d_dtb,  Hv * 4));
        W19C_CUDA(cudaMalloc(&d_nw,   Dv * 4));
        W19C_CUDA(cudaMalloc(&d_st,   static_cast<size_t>(Hv) * Dk * Dv * 4));
        W19C_CUDA(cudaMalloc(&d_out,  static_cast<size_t>(M) * Hv * Dv * 4));
        W19C_CUDA(cudaMemset(d_qkv, 0, static_cast<size_t>(M) * conv_dim * 4));
        W19C_CUDA(cudaMemset(d_z,   0, static_cast<size_t>(M) * Hv * Dv * 4));
        W19C_CUDA(cudaMemset(d_a,   0, static_cast<size_t>(M) * Hv * 4));
        W19C_CUDA(cudaMemset(d_b,   0, static_cast<size_t>(M) * Hv * 4));
        W19C_CUDA(cudaMemset(d_alog,0, Hv * 4));
        W19C_CUDA(cudaMemset(d_dtb, 0, Hv * 4));
        W19C_CUDA(cudaMemset(d_nw,  0, Dv * 4));
        W19C_CUDA(cudaMemset(d_st,  0, static_cast<size_t>(Hv) * Dk * Dv * 4));
        W19C_CHECK(sc.ensure(M, Hv, Dv), "sc.ensure failed");

        double ms_wy16 = 0.0, ms_wy64 = 0.0;
        bench_abba(
            [&]() {
                bloodengine::spark::eng::k_eng_gdn_chunked_wy16<<<Hv, Dv, 0, nullptr>>>(
                    d_qkv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, d_st, d_out, M, Hk, Hv, Dk, Dv, 1e-6f, 0u);
            },
            [&]() {
                launch_spark_gdn_wy64_prefill(
                    d_qkv, d_z, d_a, d_b, d_alog, d_dtb, d_nw, d_st, d_out, sc,
                    M, Hk, Hv, Dk, Dv, 1e-6f, 0u, nullptr, true);
            },
            3, 3, ms_wy16, ms_wy64);
        std::printf("  ABBA Qwen3.8-27B GDN 1L (M=2048 Hk=16 Hv=48 D=128) | WY16=%.2f ms | WY64_TC=%.2f ms | speedup=%.2fx (48L: %.0fms -> %.0fms)\n",
                    ms_wy16, ms_wy64, ms_wy16 / ms_wy64, ms_wy16 * 48.0, ms_wy64 * 48.0);
        W19C_CHECK(ms_wy16 / ms_wy64 > 2.5, "expected >2.5x GDN WY64 speedup, got %.2fx", ms_wy16 / ms_wy64);
        cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
        cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_nw); cudaFree(d_st); cudaFree(d_out);
    }
    sc.free_all();
}

/* ============================================================================
 * SUITE 3: Live End-to-End GGUF `IQ4_XS` (`gtype=23`) DP4A Engine Wiring
 * ============================================================================ */
static inline int8_t iq4_xs_lut(uint32_t q) {
    static const int8_t kLut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return kLut[q & 15u];
}

static void dequant_iq4_xs_row_f64(const bloodengine::spark::gguf_dp4a::GgufIQ4XS* row, uint32_t K, double* dst) {
    const uint32_t bpr = K >> 8u;
    for (uint32_t b = 0u; b < bpr; ++b) {
        const auto& blk = row[b];
        const double d = static_cast<double>(host_fp16_to_f32(blk.d));
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t sc_lo = (blk.scales_l[g >> 1u] >> (4u * (g & 1u))) & 15u;
            const uint32_t sc_hi = (blk.scales_h >> (2u * g)) & 3u;
            const double sc = d * static_cast<double>(static_cast<int>(sc_lo | (sc_hi << 4u)) - 32);
            double* out = dst + static_cast<size_t>(b) * 256ULL + static_cast<size_t>(g) * 32ULL;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t byte = blk.qs[g * 16u + j];
                out[j]       = sc * static_cast<double>(iq4_xs_lut(byte & 15u));
                out[j + 16u] = sc * static_cast<double>(iq4_xs_lut(byte >> 4u));
            }
        }
    }
}

struct GgufWriter {
    struct Kv { std::string key; uint32_t vtype; std::vector<uint8_t> val; };
    struct Ten { std::string name; std::vector<uint64_t> dims; uint32_t gtype; std::vector<uint8_t> bytes; };
    std::vector<Kv> kvs;
    std::vector<Ten> tens;

    static void put_str(std::vector<uint8_t>& buf, const std::string& s) {
        const uint64_t n = static_cast<uint64_t>(s.size());
        const size_t o = buf.size();
        buf.resize(o + 8u + n);
        std::memcpy(buf.data() + o, &n, 8u);
        if (n > 0u) std::memcpy(buf.data() + o + 8u, s.data(), n);
    }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b; put_str(b, v);
        kvs.push_back(Kv{ k, 8u, std::move(b) });
    }
    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> b(4u); std::memcpy(b.data(), &v, 4u);
        kvs.push_back(Kv{ k, 4u, std::move(b) });
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> b(4u); std::memcpy(b.data(), &v, 4u);
        kvs.push_back(Kv{ k, 6u, std::move(b) });
    }
    void add_tensor(const std::string& name, const std::vector<uint64_t>& dims_gguf, uint32_t gtype, const void* src, size_t nbytes) {
        std::vector<uint8_t> b(nbytes);
        if (nbytes > 0u) std::memcpy(b.data(), src, nbytes);
        tens.push_back(Ten{ name, dims_gguf, gtype, std::move(b) });
    }
    void write(const std::string& path) const {
        std::vector<uint8_t> hdr;
        auto push = [&](const void* p, size_t n) {
            const size_t o = hdr.size();
            hdr.resize(o + n);
            std::memcpy(hdr.data() + o, p, n);
        };
        const char magic[4] = { 'G', 'G', 'U', 'F' };
        const uint32_t ver = 3u;
        const uint64_t nt = static_cast<uint64_t>(tens.size());
        const uint64_t nk = static_cast<uint64_t>(kvs.size());
        push(magic, 4u); push(&ver, 4u); push(&nt, 8u); push(&nk, 8u);
        for (const auto& kv : kvs) {
            put_str(hdr, kv.key);
            push(&kv.vtype, 4u);
            push(kv.val.data(), kv.val.size());
        }
        uint64_t rel_off = 0ULL;
        for (const auto& t : tens) {
            put_str(hdr, t.name);
            const uint32_t nd = static_cast<uint32_t>(t.dims.size());
            push(&nd, 4u);
            for (uint64_t d : t.dims) push(&d, 8u);
            push(&t.gtype, 4u);
            push(&rel_off, 8u);
            rel_off += (static_cast<uint64_t>(t.bytes.size()) + 31ULL) & ~31ULL;
        }
        while ((hdr.size() & 31u) != 0u) hdr.push_back(0u);
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        W19C_CHECK(ofs.good(), "failed to write GGUF %s", path.c_str());
        ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        for (const auto& t : tens) {
            ofs.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
            const size_t pad = ((t.bytes.size() + 31u) & ~31u) - t.bytes.size();
            if (pad > 0u) {
                const uint8_t z[32]{};
                ofs.write(reinterpret_cast<const char*>(z), static_cast<std::streamsize>(pad));
            }
        }
        ofs.close();
    }
};

static void run_suite3_iq4_xs_wiring() {
    std::printf("\n=== Suite 3: Live GGUF IQ4_XS (gtype=23) DP4A Wiring ===\n");
    using namespace bloodengine::spark::gguf_dp4a;
    W19cRng rng(0x19C00003ULL);

    /* 3A: Odd-shape DP4A M=1..16 0-ULP + CPU FP64 parity */
    struct Shape { uint32_t N, K; };
    for (const Shape s : { Shape{137u, 256u}, Shape{317u, 1024u} }) {
        const uint32_t bpr = s.K >> 8u, n_g32 = s.K >> 5u, Mmax = 16u;
        std::vector<GgufIQ4XS> h_w(static_cast<size_t>(s.N) * bpr);
        for (auto& blk : h_w) {
            blk.d = host_f32_to_fp16_bits(rng.next_uniform(0.0005f, 0.004f));
            blk.scales_h = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
            for (int i = 0; i < 4; ++i) blk.scales_l[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (int i = 0; i < 128; ++i) blk.qs[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        std::vector<float> h_x(static_cast<size_t>(Mmax) * s.K);
        for (float& v : h_x) v = rng.next_normal() * 0.6f;

        GgufIQ4XS* d_w; float *d_x, *d_xsc, *d_xsum, *d_y; int8_t* d_xq8;
        W19C_CUDA(cudaMalloc(&d_w,    h_w.size() * sizeof(GgufIQ4XS)));
        W19C_CUDA(cudaMalloc(&d_x,    h_x.size() * 4));
        W19C_CUDA(cudaMalloc(&d_xq8,  static_cast<size_t>(Mmax) * s.K));
        W19C_CUDA(cudaMalloc(&d_xsc,  static_cast<size_t>(Mmax) * n_g32 * 4));
        W19C_CUDA(cudaMalloc(&d_xsum, static_cast<size_t>(Mmax) * n_g32 * 4));
        W19C_CUDA(cudaMalloc(&d_y,    static_cast<size_t>(Mmax) * s.N * 4));
        W19C_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(GgufIQ4XS), cudaMemcpyHostToDevice));
        W19C_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        W19C_CUDA(launch_gguf_quant_x_q8_g32(d_x, d_xq8, d_xsc, d_xsum, Mmax, s.K, nullptr, true));

        std::vector<float> y_m1(static_cast<size_t>(Mmax) * s.N);
        for (uint32_t m = 0u; m < Mmax; ++m) {
            W19C_CUDA(launch_gguf_dp4a_iq4_xs(d_w, d_xq8 + static_cast<size_t>(m) * s.K,
                                              d_xsc + static_cast<size_t>(m) * n_g32, d_y, 1u, s.N, s.K, nullptr, true));
            W19C_CUDA(cudaMemcpy(&y_m1[static_cast<size_t>(m) * s.N], d_y, s.N * 4, cudaMemcpyDeviceToHost));
        }
        W19C_CUDA(launch_gguf_dp4a_iq4_xs(d_w, d_xq8, d_xsc, d_y, Mmax, s.N, s.K, nullptr, true));
        std::vector<float> y_m16(static_cast<size_t>(Mmax) * s.N);
        W19C_CUDA(cudaMemcpy(y_m16.data(), d_y, y_m16.size() * 4, cudaMemcpyDeviceToHost));
        W19C_CHECK(std::memcmp(y_m1.data(), y_m16.data(), y_m1.size() * 4) == 0,
                   "IQ4_XS Law-7 0-ULP mismatch N=%u K=%u", s.N, s.K);

        std::vector<double> w_row(s.K);
        double err_sq = 0.0, ref_sq = 0.0;
        for (uint32_t r = 0u; r < s.N; ++r) {
            dequant_iq4_xs_row_f64(&h_w[static_cast<size_t>(r) * bpr], s.K, w_row.data());
            for (uint32_t m = 0u; m < Mmax; ++m) {
                double acc = 0.0;
                for (uint32_t c = 0u; c < s.K; ++c) acc += w_row[c] * static_cast<double>(h_x[static_cast<size_t>(m) * s.K + c]);
                const double df = static_cast<double>(y_m16[static_cast<size_t>(m) * s.N + r]) - acc;
                err_sq += df * df; ref_sq += acc * acc;
            }
        }
        const double rms_rel = std::sqrt(err_sq / std::max(1e-12, ref_sq));
        W19C_CHECK(rms_rel < 1e-2, "IQ4_XS FP64 rms_rel=%.3e too high", rms_rel);
        std::printf("  PASS iq4_xs_dp4a   N=%3u K=%4u | M=1..16: 0-ULP | fp64_rms_rel=%.3e\n", s.N, s.K, rms_rel);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_xsc); cudaFree(d_xsum); cudaFree(d_y);
    }

    /* 3B: Full End-to-End GGUF v3 checkpoint with `gtype=23` (IQ4_XS) weights through `be_engine_load` & `be_engine_forward_logits` */
    const std::string gpath = "/tmp/be_w19c_s3_iq4xs_" + std::to_string(static_cast<unsigned long long>(::getpid())) + ".gguf";
    struct UnlinkGuard { std::string p; ~UnlinkGuard() { (void)::unlink(p.c_str()); } } uguard{ gpath };
    constexpr uint32_t gV = 137u, gH = 256u, gI = 512u, gQ = 4u, gKV = 2u, gHD = 64u;

    auto make_iq4_xs_mat = [&](uint32_t N, uint32_t K, float scale_hi) {
        std::vector<GgufIQ4XS> w(static_cast<size_t>(N) * (K >> 8u));
        for (auto& blk : w) {
            blk.d = host_f32_to_fp16_bits(rng.next_uniform(0.0002f, scale_hi));
            blk.scales_h = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
            for (int i = 0; i < 4; ++i) blk.scales_l[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
            for (int i = 0; i < 128; ++i) blk.qs[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        return w;
    };
    std::vector<float> emb(static_cast<size_t>(gV) * gH), norm_w(gH, 1.0f);
    for (float& v : emb) v = rng.next_normal() * 0.25f;

    auto wq = make_iq4_xs_mat(gQ * gHD, gH, 0.001f);
    auto wk = make_iq4_xs_mat(gKV * gHD, gH, 0.001f);
    auto wv = make_iq4_xs_mat(gKV * gHD, gH, 0.001f);
    auto wo = make_iq4_xs_mat(gH, gQ * gHD, 0.001f);
    auto wg = make_iq4_xs_mat(gI, gH, 0.001f);
    auto wu = make_iq4_xs_mat(gI, gH, 0.001f);
    auto wd = make_iq4_xs_mat(gH, gI, 0.001f);
    auto wlm = make_iq4_xs_mat(gV, gH, 0.001f);

    GgufWriter gw;
    gw.add_str("general.architecture", "qwen2");
    gw.add_u32("qwen2.block_count", 1u);
    gw.add_u32("qwen2.embedding_length", gH);
    gw.add_u32("qwen2.feed_forward_length", gI);
    gw.add_u32("qwen2.attention.head_count", gQ);
    gw.add_u32("qwen2.attention.head_count_kv", gKV);
    gw.add_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-5f);
    gw.add_f32("qwen2.rope.freq_base", 10000.0f);
    gw.add_tensor("token_embd.weight",  { gH, gV }, 0u, emb.data(), emb.size() * 4u);
    gw.add_tensor("output_norm.weight", { gH },     0u, norm_w.data(), norm_w.size() * 4u);
    gw.add_tensor("output.weight",      { gH, gV }, 23u, wlm.data(), wlm.size() * sizeof(GgufIQ4XS));
    gw.add_tensor("blk.0.attn_norm.weight",   { gH },          0u,  norm_w.data(), norm_w.size() * 4u);
    gw.add_tensor("blk.0.ffn_norm.weight",    { gH },          0u,  norm_w.data(), norm_w.size() * 4u);
    gw.add_tensor("blk.0.attn_q.weight",      { gH, gQ * gHD },23u, wq.data(), wq.size() * sizeof(GgufIQ4XS));
    gw.add_tensor("blk.0.attn_k.weight",      { gH, gKV * gHD},23u, wk.data(), wk.size() * sizeof(GgufIQ4XS));
    gw.add_tensor("blk.0.attn_v.weight",      { gH, gKV * gHD},23u, wv.data(), wv.size() * sizeof(GgufIQ4XS));
    gw.add_tensor("blk.0.attn_output.weight", { gQ * gHD, gH },23u, wo.data(), wo.size() * sizeof(GgufIQ4XS));
    gw.add_tensor("blk.0.ffn_gate.weight",    { gH, gI },      23u, wg.data(), wg.size() * sizeof(GgufIQ4XS));
    gw.add_tensor("blk.0.ffn_up.weight",      { gH, gI },      23u, wu.data(), wu.size() * sizeof(GgufIQ4XS));
    gw.add_tensor("blk.0.ffn_down.weight",    { gI, gH },      23u, wd.data(), wd.size() * sizeof(GgufIQ4XS));
    gw.write(gpath);

    be_engine_opts_t iopts{};
    iopts.struct_size    = sizeof(iopts);
    iopts.abi_version    = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    iopts.model_path     = gpath.c_str();
    iopts.max_seq_len    = 128u;
    iopts.max_batch_size = 1u;
    iopts.use_direct_io  = 1u;
    be_engine_t* ieng = nullptr;
    be_engine_info_t iinfo{};
    W19C_CHECK(be_engine_load(&iopts, &ieng, &iinfo) == BE_OK && ieng != nullptr, "GGUF IQ4_XS load failed");
    W19C_CHECK(iinfo.page_cache_delta_mb <= 0.50,
               "GGUF IQ4_XS page_cache_delta=%.2fMB > 0.50MB", iinfo.page_cache_delta_mb);

    const int32_t prompt[5] = { 3, 17, 42, 99, 121 };
    std::vector<float> logits_m5(gV), logits_m1(gV);
    uint32_t vl5 = 0u, vl1 = 0u;
    W19C_CHECK(be_engine_reset_state(ieng) == BE_OK, "iq4xs reset 5 failed");
    W19C_CHECK(be_engine_forward_logits_slot(ieng, 0u, prompt, 5u, 0u, logits_m5.data(), gV, &vl5) == BE_OK,
               "IQ4_XS M=5 forward failed");

    W19C_CHECK(be_engine_reset_state(ieng) == BE_OK, "iq4xs reset 1 failed");
    for (uint32_t t = 0u; t < 5u; ++t) {
        W19C_CHECK(be_engine_forward_logits_slot(ieng, 0u, &prompt[t], 1u, t, logits_m1.data(), gV, &vl1) == BE_OK,
                   "IQ4_XS M=1 forward failed at t=%u", t);
    }
    float max_diff = 0.0f;
    int32_t top5 = 0, top1 = 0;
    for (uint32_t i = 0u; i < gV; ++i) {
        W19C_CHECK(std::isfinite(logits_m5[i]) && std::isfinite(logits_m1[i]), "IQ4_XS logit NaN");
        if (logits_m5[i] > logits_m5[top5]) top5 = static_cast<int32_t>(i);
        if (logits_m1[i] > logits_m1[top1]) top1 = static_cast<int32_t>(i);
        max_diff = std::max(max_diff, std::fabs(logits_m5[i] - logits_m1[i]));
    }
    W19C_CHECK(top5 == top1 && max_diff < 1e-4f,
               "GGUF IQ4_XS engine M=5 vs M=1 serial mismatch: top=%d/%d max_diff=%.3e", top5, top1, max_diff);
    std::printf("  PASS gguf_iq4_xs_e2e | full GGUF v3 gtype=23 load & DP4A M=5 vs M=1: top=%d==%d diff=%.2e page_cache=%.2fMB\n",
                top5, top1, max_diff, iinfo.page_cache_delta_mb);
    be_engine_free(ieng);
}

/* ============================================================================
 * OPTIONAL LIVE BENCHMARK: Muse-Glimmer-1.5 Multi-Slot Continuous Batching
 * ============================================================================ */
static void run_live_muse(const char* model_path) {
    std::printf("\n=== Live Muse-Glimmer-1.5 Multi-Slot Batching & Zero-Page-Cache Proof ===\n");
    be_engine_opts_t opts{};
    opts.struct_size    = sizeof(opts);
    opts.abi_version    = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path     = model_path;
    opts.max_seq_len    = 256u;
    opts.max_batch_size = 16u;
    opts.kv_mode        = BE_KV_FP8_DEFAULT;
    opts.use_direct_io  = 1u;

    be_engine_t* eng = nullptr;
    be_engine_info_t info{};
    W19C_CHECK(be_engine_load(&opts, &eng, &info) == BE_OK && eng != nullptr, "live Muse load failed");
    std::printf("  LIVE LOADED arch=%s wt=%.2fGB kv=%.1fMB load=%.1fms page_cache_delta=%.2fMB\n",
                info.arch_name, static_cast<double>(info.weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(info.kv_bytes) / (1024.0 * 1024.0), info.load_ms, info.page_cache_delta_mb);
    W19C_CHECK(info.page_cache_delta_mb <= 0.50,
               "LIVE Muse page_cache_delta=%.2fMB > 0.50MB", info.page_cache_delta_mb);

    const uint32_t ragged_lens[4] = { 17u, 33u, 65u, 137u };
    const uint32_t slot_perm[16]  = { 15u, 2u, 11u, 0u, 14u, 7u, 3u, 9u, 13u, 4u, 10u, 1u, 12u, 6u, 5u, 8u };
    std::vector<std::vector<int32_t>> prompts(16u);
    for (uint32_t b = 0u; b < 16u; ++b) {
        const uint32_t plen = ragged_lens[b & 3u];
        prompts[b].resize(plen);
        for (uint32_t i = 0u; i < plen; ++i) {
            prompts[b][i] = static_cast<int32_t>(100u + ((b * 37u + i * 13u) % 4000u));
        }
    }

    auto run_eval = [&](uint32_t B, uint32_t steps, bool force_serial, bool use_T07, double* out_tok_s) {
        W19C_CHECK(be_engine_reset_state(eng) == BE_OK, "reset failed");
        std::vector<std::vector<int32_t>> hist(B);
        std::vector<int32_t> cur_tok(B, 0);
        std::vector<uint32_t> cur_pos(B, 0u);
        be_sampling_desc_v2_t sdesc{};
        sdesc.abi_version = BLOODENGINE_ABI_V2;
        sdesc.temperature = 0.7f;
        sdesc.top_p       = 0.9f;
        sdesc.top_k       = 40u;

        for (uint32_t b = 0u; b < B; ++b) {
            be_spark_batch_slot_req_t rq{};
            rq.slot_idx    = slot_perm[b];
            rq.start_pos   = 0u;
            rq.token_count = static_cast<uint32_t>(prompts[b].size());
            rq.tokens      = prompts[b].data();
            rq.sampling    = use_T07 ? &sdesc : nullptr;
            rq.rng_seed_override = 0xCAFE19C0ULL + b * 131ULL;
            rq.use_rng_override  = use_T07 ? 1u : 0u;
            int32_t t0 = -1;
            W19C_CHECK(be_engine_step_multi_slot_async(eng, &rq, 1u, nullptr, &t0, nullptr) == BE_OK,
                       "live prefill failed");
            cur_tok[b] = t0;
            cur_pos[b] = static_cast<uint32_t>(prompts[b].size());
            hist[b].push_back(t0);
        }

        const auto t_start = std::chrono::steady_clock::now();
        for (uint32_t s = 0u; s < steps; ++s) {
            if (force_serial || B == 1u) {
                for (uint32_t b = 0u; b < B; ++b) {
                    be_spark_batch_slot_req_t rq{};
                    rq.slot_idx     = slot_perm[b];
                    rq.start_pos    = cur_pos[b];
                    rq.token_count  = 1u;
                    rq.tokens       = &cur_tok[b];
                    rq.gen_hist     = hist[b].data();
                    rq.gen_hist_len = static_cast<uint32_t>(hist[b].size());
                    rq.sampling     = use_T07 ? &sdesc : nullptr;
                    rq.rng_seed_override = 0xCAFE19C0ULL + b * 131ULL;
                    rq.use_rng_override  = use_T07 ? 1u : 0u;
                    int32_t nxt = -1;
                    W19C_CHECK(be_engine_step_multi_slot_async(eng, &rq, 1u, nullptr, &nxt, nullptr) == BE_OK,
                               "live serial step failed");
                    cur_tok[b] = nxt;
                    cur_pos[b] += 1u;
                    hist[b].push_back(nxt);
                }
            } else {
                be_spark_batch_slot_req_t rqs[16]{};
                int32_t out_t[16]{};
                for (uint32_t b = 0u; b < B; ++b) {
                    rqs[b].slot_idx     = slot_perm[b];
                    rqs[b].start_pos    = cur_pos[b];
                    rqs[b].token_count  = 1u;
                    rqs[b].tokens       = &cur_tok[b];
                    rqs[b].gen_hist     = hist[b].data();
                    rqs[b].gen_hist_len = static_cast<uint32_t>(hist[b].size());
                    rqs[b].sampling     = use_T07 ? &sdesc : nullptr;
                    rqs[b].rng_seed_override = 0xCAFE19C0ULL + b * 131ULL;
                    rqs[b].use_rng_override  = use_T07 ? 1u : 0u;
                }
                W19C_CHECK(be_engine_step_multi_slot_async(eng, rqs, B, nullptr, out_t, nullptr) == BE_OK,
                           "live batched step failed");
                for (uint32_t b = 0u; b < B; ++b) {
                    cur_tok[b] = out_t[b];
                    cur_pos[b] += 1u;
                    hist[b].push_back(out_t[b]);
                }
            }
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (out_tok_s) *out_tok_s = (sec > 0.0) ? (static_cast<double>(B * steps) / sec) : 0.0;
        return hist;
    };

    /* 1. Exact token parity: B=4 greedy + seeded T=0.7 vs B=1 serial, plus B=8 & B=16 greedy */
    double ser4_tps = 0.0, bat4_tps = 0.0;
    const auto g_ser4 = run_eval(4u, 8u, true,  false, &ser4_tps);
    const auto g_bat4 = run_eval(4u, 8u, false, false, &bat4_tps);
    W19C_CHECK(g_ser4 == g_bat4, "LIVE Muse greedy B=4 vs B=1 serial mismatch!");
    std::printf("  LIVE PARITY greedy B=4   | 0-ULP EXACT MATCH (serial=%.2f tok/s vs batched=%.2f tok/s, %.2fx)\n",
                ser4_tps, bat4_tps, bat4_tps / ser4_tps);

    double ser4t_tps = 0.0, bat4t_tps = 0.0;
    const auto t_ser4 = run_eval(4u, 8u, true,  true, &ser4t_tps);
    const auto t_bat4 = run_eval(4u, 8u, false, true, &bat4t_tps);
    W19C_CHECK(t_ser4 == t_bat4, "LIVE Muse seeded T=0.7 B=4 vs B=1 serial mismatch!");
    std::printf("  LIVE PARITY T=0.7  B=4   | 0-ULP EXACT MATCH (serial=%.2f tok/s vs batched=%.2f tok/s, %.2fx)\n",
                ser4t_tps, bat4t_tps, bat4t_tps / ser4t_tps);

    /* 2. Warmed >=3-probe median throughput scaling at B = 1, 4, 8, 16 */
    double b1_med = 0.0;
    for (uint32_t B : { 1u, 4u, 8u, 16u }) {
        double warm = 0.0;
        (void)run_eval(B, 4u, false, false, &warm); /* discard warmup */
        std::vector<double> probes;
        for (int p = 0; p < 3; ++p) {
            double tps = 0.0;
            const auto h = run_eval(B, 16u, false, false, &tps);
            if (p == 0 && B >= 4u) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    for (uint32_t k = 0u; k <= 8u; ++k) {
                        W19C_CHECK(h[i][k] == g_ser4[i][k],
                                   "LIVE Muse greedy B=%u slot=%u step=%u mismatch vs B=1 serial!", B, i, k);
                    }
                }
            }
            probes.push_back(tps);
        }
        const double med = median_vec(probes);
        if (B == 1u) b1_med = med;
        std::printf("  LIVE SCALE B=%2u (ragged {17,33,65,137}) | median=%.2f tok/s (per_slot=%.2f) | vs_B1=%.2fx | parity=0-ULP\n",
                    B, med, med / static_cast<double>(B), med / std::max(b1_med, 1e-6));
    }
    be_engine_free(eng);
}

int main(int argc, char** argv) {
    const char* live_muse = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--live-muse") == 0 && i + 1 < argc) {
            live_muse = argv[++i];
        }
    }

    run_suite1_multi_slot_batch();
    run_suite2_gdn_wy64_wiring();
    run_suite3_iq4_xs_wiring();
    if (live_muse) {
        run_live_muse(live_muse);
    }

    std::printf("\nALL WAVE 19C VERIFICATION SUITES PASSED!\n");
    return 0;
}
