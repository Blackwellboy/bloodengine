"""Run the Spark file and folder prefix paths with a small stateful Qwen4 stand-in."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


RUNTIME = r"""
    bool loaded = true;
    unsigned idx_block_size = 4, idx_hd = 1, Hkv_loc = 1, Hd = 32, hc_flat = 1;
    unsigned gdn_conv_dim = 1, gdn_conv_k = 2, gdn_hv = 1, gdn_dk = 1, gdn_dv = 1;
    unsigned first_pos, last_h4_pos = 0;
    bool has_prev_h4 = false;
    float state = 0, last = 0, *d_last_h4 = &last;
    struct { unsigned kv_len; bool engaged; } mtp{};
    struct {
        bool active = false;
        unsigned hist, conv_k, ngram_size;
        float* d_conv_st = nullptr;
        void sync_hist_from_gpu(...) {}
        void sync_hist_to_gpu(...) {}
    } ple{};
    struct Layer {
        bool is_qsa = false;
        unsigned idx_pooled_done = 0;
        float *d_gdn_ssm_st = nullptr, *d_gdn_conv_st = nullptr;
        float *d_idx_k_cache_f32 = nullptr, *d_idx_k_pool = nullptr;
        void *d_k_cache = nullptr, *d_v_cache = nullptr, *d_k_scale = nullptr, *d_v_scale = nullptr;
    } layers[2];
    std::vector<float> keys, pool;

    template<class E, class T, class C, class... A>
    bool load(E* e, T& store, C cfg, A&&...) {
        std::vector<uint8_t> weight;
        if (!store.read_tensor_host("model.norm.weight", weight)) return false;
        if constexpr (std::is_pointer_v<C>) {
            constexpr unsigned kQwen4IdxBlockSize = 4;
            const auto* c = cfg;
            // READ_INDEX_WIDTH
            if (!c->get_i64("indexer_block_size", 4)) assert(idx_block_size == kQwen4IdxBlockSize);
        }
        e->info.hidden_size = e->info.head_dim = e->inter_loc = 32;
        e->info.num_kv_heads = e->info.num_q_heads = e->kv_heads_loc = e->q_heads_loc = 1;
        e->info.vocab_size = 137;
        keys.resize(e->opts.max_seq_len);
        pool.resize(keys.size() / idx_block_size);
        layers[0].d_gdn_ssm_st = &state;
        layers[1].is_qsa = true;
        layers[1].d_idx_k_cache_f32 = keys.data();
        layers[1].d_idx_k_pool = pool.data();
        return true;
    }
    template<class... A> void reset_state(A&&...) {
        first_pos = UINT32_MAX;
        layers[1].idx_pooled_done = 0;
        state = last = 0;
        std::fill(keys.begin(), keys.end(), 0);
        std::fill(pool.begin(), pool.end(), 0);
    }
    template<class E> bool forward_rows(E* e, const int32_t* ids, const int32_t*, unsigned n,
                                       unsigned pos, const int32_t*, bool logits) {
        if (first_pos == UINT32_MAX) first_pos = pos;
        auto& done = layers[1].idx_pooled_done;
        done = std::min(done, pos / idx_block_size);
        for (unsigned i = 0; i < n; ++i) {
            const unsigned p = pos + i;
            keys[p] = ids[i] + 1;
            // Only completed blocks are pooled. Completing a split block
            // needs the raw keys from the saved part as well.
            if ((p + 1) % idx_block_size == 0) {
                float sum = 0;
                for (unsigned j = 0; j < idx_block_size; ++j) sum += keys[p - j];
                pool.at(done++) = sum;
            }
            state = (3 * int(state) + ids[i] + int(last)) % 137;
            last = (int(state) + (done ? int(pool[done - 1]) : 0)) % 137;
        }
        if (logits) e->d_argmax[0] = int(last);
        return true;
    }
"""


def enable_qwen4(source):
    # host_loader normally strips all native state tails. Keep the production
    # size and copy branches for Qwen4 and the production cache identity.
    start = source.index("template <class... A> bool load", source.index("struct Qwen4Runtime {"))
    # Exercise the loader's width handling before the first allocation divides by it.
    native = (Path(__file__).resolve().parents[1] / "spark/spark_frontier_qwen4.cuh").read_text()
    read_width = native[native.index('idx_block_size = static_cast<uint32_t>(c->get_i64("indexer_block_size"'):
                        native.index("const uint32_t idx_budget =")].strip()
    runtime = RUNTIME.replace("// READ_INDEX_WIDTH", read_width)
    source = source[:start] + runtime + source[source.index("    void free_gpu()", start):]
    source = source.replace("#if defined(__CUDACC__)\n    bool cacheable", "#if 1\n    bool cacheable")
    for func in ("static size_t spark_state_tail_bytes(", "static bool spark_copy_state_tail("):
        guard = source.index("#if defined(__CUDACC__)", source.index(func))
        other = source.index("} else if (e->frontier_kind == 2u", guard)
        end = source.rindex("}", other, source.index("#else", other))
        source = source[:guard] + "#if 1" + source[source.index("\n", guard):other] + source[end:]
    # Give a short file the previous cache identity. At one complete
    # block both layouts take the same space, so size checks cannot help.
    source = source.replace("const uint64_t identity[] =", "uint64_t identity[] =")
    key = "uint64_t model = be_ssd_fnv1a_64(identity,"
    return source.replace(key, 'if (getenv("OLD_TAG")) identity[0] = 3;\n    ' + key)


CHECK = r"""
    std::vector<int32_t> ids(atoi(argv[2]));
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = (i * 7 + 5) % 137;
    int32_t out[16];
    unsigned n = 0;
    be_gen_stats_t stats{};
    assert(e->prefix_model && e->qwen4_rt);
    if (getenv("DIRECT")) {
        const int result = be_engine_load_kv_ssd(e, getenv("FILE"), &n, nullptr);
        printf("%d %u\n", result, n);
        be_engine_free(e);
        return 0;
    }
    if (getenv("SAME_PROCESS")) {
        assert(be_engine_generate(e, ids.data(), 1251, 16, -1, 0, getenv("FILE"),
                                  out, &n, &stats) == BE_OK && !stats.prefix_hit_tokens);
    }
    assert(be_engine_generate(e, ids.data(), ids.size(), 16, -1, 0, getenv("FILE"),
                              out, &n, &stats) == BE_OK && n == 16);
    assert(e->qwen4_rt->first_pos == stats.prefix_hit_tokens);
    printf("%u", stats.prefix_hit_tokens);
    for (auto t : out) printf(" %d", t);
    puts("");
"""


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(), instrument=enable_qwen4, setup="""
    opts.max_seq_len = 4608;
    opts.use_cuda_graph = 0;
    opts.ssd_cache_dir = getenv("POOL");
    """)
    cfg, weights = dense(2)
    cfg["model_type"] = "qwen4_moe"
    shard(tmp / "model.safetensors", weights)

    def run(n, model=tmp, **paths):
        p = subprocess.run([tmp / "loader", model, str(n)], env=dict(os.environ, **paths),
                           text=True, capture_output=True)
        assert p.returncode == 0, (n, p.stderr)
        return list(map(int, p.stdout.split()))

    for configured in (4, 7, 0):
        width = configured or 4
        config = tmp / "config.json"
        config.write_text(json.dumps(dict(cfg, indexer_block_size=configured)))
        path = tmp / "chat"
        for saved in (39, width - 1, width, width + 1, 63, 64, 65, 137, 317, 1025, 1250,
                      2047, 2048, 2049, 4097):
            path.unlink(missing_ok=True)
            n = saved + 1
            assert run(n, FILE=path)[0] == 0 and path.exists()
            assert run(n, FILE=path, DIRECT="1") == [0, saved], (width, saved)
            for length in (n, n + 240):
                hit, *words = run(length, FILE=path)
                assert hit == saved, (width, saved, hit)
                assert words == run(length)[1:], (width, saved, length)

        other = tmp / "other"
        other.mkdir(exist_ok=True)
        (other / "config.json").write_bytes(config.read_bytes())
        shard(other / "model.safetensors", weights, value=0.5)
        good = path.read_bytes()
        assert run(4250, other, FILE=path) == run(4250, other)
        path.write_bytes(good[:-1])
        assert run(4250, FILE=path) == run(4250)

        path.unlink()
        assert run(width + 1, FILE=path, OLD_TAG="1")[0] == 0 and path.exists()
        assert run(317, FILE=path, DIRECT="1")[1] == 0 and path.exists()
        assert run(317, FILE=path) == run(317)
        path.unlink()
        assert run(1491, FILE=path, SAME_PROCESS="1") == [1250, *run(1491)[1:]]
        assert run(1251, POOL=tmp / "pool")[0] == 0
        assert run(1491, POOL=tmp / "pool") == [1250, *run(1491)[1:]]
