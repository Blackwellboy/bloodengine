"""Save a live chat after one native draft burst, then resume in a fresh process."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


LING = r"""
    bool loaded = true, use_bf16_kv = false, second_bank = false;
    unsigned H_loc = 1, dim_loc = 1, dsp_kv_len = 0, last_tap_M = 0;
    float state = 0, before = 0;
    struct {
        bool is_mla = false, has_indexer = false;
        float *d_ssm_st, *d_ssm_snap, *d_q_conv_st, *d_k_conv_st, *d_v_conv_st;
        void *d_c_kv_bf16, *d_c_kv_fp8, *d_c_kv_scale, *d_k_pe_bf16;
        void *d_csa_k_blk, *d_csa_k_stage, *d_csa_kg_stage;
    } layers[1]{};

    template<class E, class T, class... A> bool load(E* e, T& store, A&&...) {
        std::vector<uint8_t> weight;
        if (!store.read_tensor_host("model.norm.weight", weight)) return false;
        e->info.hidden_size = e->info.head_dim = e->inter_loc = 32;
        e->info.num_kv_heads = e->info.num_q_heads = e->kv_heads_loc = e->q_heads_loc = 1;
        e->info.vocab_size = 137;
        layers[0].d_ssm_st = &state;
        return true;
    }
    void reset_state(...) { state = 0; }
    bool has_native_spec() const { return true; }
    bool save_recurrent_state(...) { before = state; return true; }
    bool restore_recurrent_state(...) { state = before; return true; }
    unsigned choose_spec_depth(unsigned budget, unsigned) { return std::min(3u, budget - 1); }
    static int step(int prev, int token) { return (3*prev + token + 7) % 137; }
    bool dspark_propose(void*, int tok, unsigned, unsigned k, std::vector<int>& draft) {
        int prev = int(state);
        for (unsigned j = 0; j < k; ++j) {
            int pred = step(prev, tok);
            if (int(j) == atoi(getenv("KEEP"))) pred = (pred+1) % 137;
            draft.push_back(pred);
            prev = tok = pred;
        }
        return true;
    }
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned, const int32_t*, bool logits, bool all = false) {
        for (unsigned i = 0; i < n; ++i) {
            state = step(int(state), ids[i]);
            if (all) e->d_argmax[i] = int(state);
        }
        if (logits) e->d_argmax[0] = int(state);
        return true;
    }
    void free_gpu() {}
    bool prepare_spec_rollback(...) { return true; }
    void dspark_commit_taps(...) {}
    void observe_spec(...) {}
"""


def enable_ling(source):
    start = source.index("struct Ling33Runtime {")
    source = source[:start] + """
namespace bloodengine::spark::ling33 {
constexpr unsigned kKdaHeadDim = 1, kCsaIdxDim = 1, kCsaBlockSize = 4;
}
struct Ling33Runtime {
""" + LING + source[source.index("\n};", start):]
    source = source.replace("#if defined(__CUDACC__)\n    bool cacheable", "#if 1\n    bool cacheable")
    for fn in ("static size_t spark_state_tail_bytes(", "static bool spark_copy_state_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(fn))
        start = source.index("if (e->frontier_kind == 1u", guard)
        ling = source.index("if (e->frontier_kind == 3u", start)
        other = source.index("} else if (e->frontier_kind == 4u", ling)
        end = source.rindex("}", other, source.index("#else", other))
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):start] + source[ling:other] + source[end:]
    return source


CHECK = r"""
    std::vector<int32_t> ids(137);
    for (unsigned j = 0; j < ids.size(); ++j) ids[j] = (7*j + 5) % 137;
    int32_t first, out[16];
    uint32_t n = 0, drafted = 0, accepted = 0;
    assert(be_engine_reset_state(e) == BE_OK);
    const char* file = getenv("FILE");
    if (argc == 2) {
        const unsigned prompt = ids.size();
        if (getenv("WHOLE")) {
            int32_t reply[8];
            be_gen_stats_t stats{};
            assert(be_engine_generate(e, ids.data(), prompt, 8, -1, 1, nullptr,
                                      reply, &n, &stats) == BE_OK && n == 8);
            assert(stats.spec_draft_tokens > stats.spec_accepted_tokens);
            first = reply[0];
            std::copy(reply+1, reply+n, out);
            --n;
        } else {
            assert(be_engine_prefill_greedy(e, ids.data(), prompt, 0, 1, &first, nullptr) == BE_OK);
            assert(be_engine_decode_step_greedy(e, first, prompt, 1, 4, out, &n, &drafted, &accepted) == BE_OK);
            assert(drafted == 3 && accepted == unsigned(atoi(getenv("KEEP"))) && n == accepted + 1);
        }
        // The last prediction is the next input, not a committed row.
        ids.push_back(first);
        ids.insert(ids.end(), out, out + n - 1);
        auto save = [&](unsigned size) {
            if (file) return be_engine_save_kv_ssd(e, file, size, nullptr);
            return be_engine_save_prefix_verified_slot(e, 0, ids.data(), size, 0, nullptr, nullptr, nullptr);
        };
        assert(save(prompt + n) == BE_OK);
        assert(save(prompt) != BE_OK);
        be_engine_drain_prefix_flusher(e);
        for (unsigned j = prompt; j < ids.size(); ++j) printf("%d ", ids[j]);
    } else {
        for (int j = 2; j < argc; ++j) ids.push_back(atoi(argv[j]));
        ids.push_back(31);
        if (!getenv("COLD")) {
            if (file) assert(be_engine_load_kv_ssd(e, file, &n, nullptr) == BE_OK);
            else assert(be_engine_match_and_restore_prefix_slot(e, 0, ids.data(), ids.size(),
                                                               nullptr, &n, nullptr, nullptr) == BE_OK);
            assert(n + 1 == ids.size());
        }
        assert(be_engine_prefill_greedy(e, ids.data()+n, ids.size()-n, n, 0, &first, nullptr) == BE_OK);
        for (unsigned i = 0; i < 8; ++i) {
            printf("%d ", first);
            assert(be_engine_decode_step_greedy(e, first, ids.size()+i, 0, 1, out, &n,
                                                nullptr, nullptr) == BE_OK && n == 1);
            first = out[0];
        }
    }
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(), instrument=enable_ling, setup="""
    opts.max_seq_len = 317;
    opts.use_cuda_graph = 0;
    opts.ssd_cache_dir = getenv("POOL");
    """)
    cfg, weights = dense()
    cfg["model_type"] = "bailing_moe_v3"
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)

    def run(*args, **env):
        p = subprocess.run([tmp / "loader", tmp, *args], env=dict(os.environ, **env),
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return p.stdout.split()

    for keep in (1, 0, 3):
        for key in ("FILE", "POOL"):
            cache = {key: tmp / f"{key}{keep}"}
            tokens = run(**cache, KEEP=str(keep))
            assert len(tokens) == keep + 1
            assert run(*tokens, **cache) == run(*tokens, COLD="1")
    path = tmp / "whole"
    tokens = run(FILE=path, KEEP="1", WHOLE="1")
    assert run(*tokens, FILE=path) == run(*tokens, COLD="1")
