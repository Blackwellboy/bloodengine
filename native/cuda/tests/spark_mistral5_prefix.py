"""Restart a tiny Mistral 5 linear-attention model from file and folder prefixes."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


RUNTIME = r"""
    bool loaded = true, has_last_h = false, use_bf16_kv = false;
    unsigned head_dim = 32, n_kv_heads = 1, dsa_head_dim = 128;
    struct {
        unsigned kind = 1, lin_conv_k = 4, lin_num_householder = 1;
        unsigned lin_hk_loc = 1, lin_dk = 16, lin_hv_loc = 2, lin_dv = 8;
        float *d_q_conv_st, *d_k_conv_st, *d_v_conv_st, *d_ssm_st;
        void *d_k_bf16, *d_v_bf16, *d_k_fp8, *d_v_fp8, *d_k_sc, *d_v_sc, *d_idx_k_fp8, *d_idx_k_sc;
    } nodes[1]{};
    std::vector<float> q, k, v, s;
    unsigned first_pos = UINT32_MAX;

    template<class E, class T, class C, class... A>
    bool load(E* e, T& store, C cfg, A&&...) {
        std::vector<uint8_t> weight;
        if (!store.read_tensor_host("model.norm.weight", weight)) return false;
        e->info.hidden_size = e->info.head_dim = e->inter_loc = 32;
        e->info.num_kv_heads = e->info.num_q_heads = e->kv_heads_loc = e->q_heads_loc = 1;
        e->info.vocab_size = 137;
        auto& nd = nodes[0];
        if constexpr (std::is_pointer_v<C>) {
            nd.lin_num_householder = cfg->get("gdp")->get_i64("num_householder", 1);
        }
        const unsigned km1 = nd.lin_conv_k - 1;
        q.resize(nd.lin_hk_loc * nd.lin_dk * km1);
        k.resize(q.size() * nd.lin_num_householder);
        v.resize(nd.lin_hv_loc * nd.lin_num_householder * nd.lin_dv * km1);
        s.resize(nd.lin_hv_loc * nd.lin_dk * nd.lin_dv);
        nd.d_q_conv_st = q.data();
        nd.d_k_conv_st = k.data();
        nd.d_v_conv_st = v.data();
        nd.d_ssm_st = s.data();
        return true;
    }
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned pos, const int32_t*, bool logits) {
        if (first_pos == UINT32_MAX) first_pos = pos;
        // Shift each channel's three input samples and consume the final
        // channel of each projection in the next recurrent update.
        auto shift = [](std::vector<float>& buf, int x) {
            const int last = int(buf.back());
            for (size_t j = 0; j < buf.size(); j += 3) {
                buf[j] = buf[j+1];
                buf[j+1] = buf[j+2];
                buf[j+2] = (x + j) % 97 + 1;
            }
            return last;
        };
        for (unsigned i = 0; i < n; ++i) {
            const int a = shift(q, ids[i]), b = shift(k, ids[i]+3), c = shift(v, ids[i]+7);
            s.back() = (3 * int(s.back()) + a + 2*b + 5*c + ids[i]) % 137;
        }
        if (logits) e->d_argmax[0] = int(s.back());
        return true;
    }
"""


def enable_mistral(source):
    source = source.replace("struct Mistral5Runtime {", """
namespace bloodengine::spark::mistral5_rt {
enum { M5_NODE_LINEAR_ATTN = 1, M5_NODE_SPARSE_ATTN = 2 };
}
struct Mistral5Runtime {""")
    start = source.index("bool loaded = false;", source.index("struct Mistral5Runtime {"))
    source = source[:start] + RUNTIME + source[source.index("template <class... A> void reset_state", start):]
    source = source.replace("#if defined(__CUDACC__)\n    bool cacheable", "#if 1\n    bool cacheable")
    for fn in ("static size_t spark_state_tail_bytes(", "static bool spark_copy_state_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(fn))
        start = source.index("if (e->frontier_kind == 1u", guard)
        m5 = source.index("if (e->frontier_kind == 7u", start)
        other = source.index("} else if (e->frontier_kind == 8u", m5)
        end = source.rindex("}", other, source.index("#else", other))
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):start] + source[m5:other] + source[end:]
    return source


CHECK = r"""
    std::vector<int32_t> ids(atoi(argv[2]));
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = (i*7+5) % 137;
    int32_t words[8];
    unsigned n = 0;
    be_gen_stats_t st{};
    assert(be_engine_generate(e, ids.data(), ids.size(), 8, -1, 0, getenv("FILE"),
                              words, &n, &st) == BE_OK && n == 8);
    assert(e->mistral5_rt->first_pos == st.prefix_hit_tokens);
    printf("%u", st.prefix_hit_tokens);
    for (auto token : words) printf(" %d", token);
    puts("");
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(), instrument=enable_mistral, setup="""
    opts.max_seq_len = 4608;
    opts.use_cuda_graph = 0;
    opts.ssd_cache_dir = getenv("POOL");
    """)
    cfg, weights = dense()
    cfg["model_type"] = "nemochonk"
    shard(tmp / "model.safetensors", weights)

    def run(length, **env):
        p = subprocess.run([tmp / "loader", tmp, str(length)],
                           env=dict(os.environ, **env),
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return list(map(int, p.stdout.split()))

    for count in (1, 3):
        cfg["gdp"] = {"num_householder": count}
        (tmp / "config.json").write_text(json.dumps(cfg))
        for saved in (39, 3, 4, 5, 137, 317, 1025, 2047, 2048, 2049, 4097):
            for key in ("FILE", "POOL"):
                cache = {key: tmp / f"{key}{count}-{saved}"}
                cold = run(saved + 1, **cache)
                assert cold[0] == 0
                hot = run(saved + 1, **cache)
                assert hot == [saved, *cold[1:]], (count, saved, key, cold, hot)
