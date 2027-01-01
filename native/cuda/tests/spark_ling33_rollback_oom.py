"""CPU test for new-models-rollback-memory (Ling 3.3): OOM and copy failures in Ling33 rollback."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


def slice_ling33_rollback():
    spark = Path(__file__).resolve().parents[1] / "spark"
    l33 = (spark / "spark_frontier_ling33.cuh").read_text()

    # Exact ensure_step_snap + apply_step_snap from spark_frontier_ling33.cuh.
    s0 = l33.index("    bool ensure_step_snap() {")
    s1 = l33.index("    void destroy_dsp_graphs() {", s0)
    step_snap_block = l33[s0:s1]
    # State banks stay off here (spark_ling33_banks.py covers them): drop their one kernel launch.
    step_snap_block = re.sub(r"k_l33_kda_decode_vsplit<<<.*?;", ";", step_snap_block, flags=re.S)

    # Exact save_recurrent_state + restore_recurrent_state (and helpers when present).
    r0 = l33.index("    /* ========================================================================\n     * Optional Recurrent State Snapshot")
    r1 = l33.index("    /* ========================================================================\n     * Public Interface: reset_state()", r0)
    rec_snap_block = l33[r0:r1]
    return step_snap_block, rec_snap_block


STUBS = r"""
#undef cudaMalloc
#undef be_roce_agree_ctrl_64b
#undef be_roce_bcast_ctrl_64b

static bool g_arm_alloc = false;
static int g_alloc_idx = 0;
static int g_fail_alloc_mode = 0;  // 0=ok, 1=fail all allocs, >1=fail N-th alloc
static bool g_in_rec_copy = false;
static int g_copy_idx = 0;
static int g_fail_copy_n = 0;
static uint64_t g_verify_calls = 0;
static uint64_t g_null_copy_attempts = 0;

template <class T>
static cudaError_t l33_test_alloc(T** ptr, size_t bytes) {
    if (g_arm_alloc && bytes > 0 && g_fail_alloc_mode != 0) {
        ++g_alloc_idx;
        if (g_fail_alloc_mode == 1 || g_alloc_idx == g_fail_alloc_mode) {
            *ptr = nullptr;
            return cudaErrorMemoryAllocation;
        }
    }
    return allocate(ptr, bytes);
}
#define cudaMalloc l33_test_alloc

static int32_t peer_vote(const void* msg, int* same) {
    unsigned char peer[64];
    if (write(atoi(getenv("SEND")), msg, 64) != 64 ||
        read(atoi(getenv("RECV")), peer, 64) != 64) abort();
    *same = !memcmp(msg, peer, 64);
    return BE_OK;
}
#define be_roce_agree_ctrl_64b(comm,msg,same) peer_vote(msg,same)
#define be_roce_bcast_ctrl_64b(comm,msg) BE_OK
"""

SETUP = r"""
    opts.use_cuda_graph = 0;
    opts.max_seq_len = 128;
    opts.max_batch_size = 1;
    opts.draft_k = 2;
    opts.tp_world_size = atoi(getenv("TP"));
    opts.tp_rank = atoi(getenv("RANK"));
"""

CHECK = r"""
    e->frontier_kind = 3u;
    e->can_graph_decode = false;
    e->info.num_experts = 4u;
    e->ling33_rt = new Ling33Runtime();
    e->ling33_rt->init_toy();

    const uint32_t spec = static_cast<uint32_t>(atoi(getenv("SPEC")));
    g_fail_alloc_mode = atoi(getenv("FAIL_ALLOC"));
    g_fail_copy_n = atoi(getenv("FAIL_COPY_N"));

    int32_t prompt[4] = {1, 2, 3, 4};
    int32_t out[16] = {};
    uint32_t out_len = 0u;
    be_gen_stats_t st{};

    g_arm_alloc = true;
    g_alloc_idx = 0;
    g_copy_idx = 0;
    g_verify_calls = 0;
    g_null_copy_attempts = 0;
    int32_t grc = BE_OK;
    if (!atoi(getenv("STEPS"))) {
        grc = be_engine_generate(e, prompt, 4u, 4u, -1, spec, nullptr, out, &out_len, &st);
    } else { /* the way the chat server writes: one call for the prompt, one for each step */
        grc = be_engine_prefill_greedy(e, prompt, 4u, 0u, spec, out, nullptr);
        out_len = 1u;
        while (grc == BE_OK && out_len < 4u) {
            uint32_t n = 0u, drafted = 0u, accepted = 0u;
            grc = be_engine_decode_step_greedy(e, out[out_len - 1u], 3u + out_len, spec, 4u - out_len,
                                               out + out_len, &n, &drafted, &accepted);
            out_len += n;
            st.spec_draft_tokens += drafted;
            st.spec_accepted_tokens += accepted;
        }
    }
    g_arm_alloc = false;
    if (atoi(getenv("AGAIN"))) { /* the next prompt, with memory back: guesses again */
        g_fail_alloc_mode = 0;
        int32_t first = 0, more[3] = {};
        uint32_t n = 0u, drafted = 0u;
        assert(be_engine_prefill_greedy(e, prompt, 4u, 0u, spec, &first, nullptr) == BE_OK);
        assert(be_engine_decode_step_greedy(e, first, 4u, spec, 3u, more, &n, &drafted, nullptr) == BE_OK && n > 0u);
        printf("again %u\n", drafted);
    }

    const uint64_t sh = e->ling33_rt->state_hash();
    printf("%d %u %d,%d,%d,%d %u %u %llu %llu %016llx\n",
           grc, out_len, out[0], out[1], out[2], out[3],
           st.spec_draft_tokens, st.spec_accepted_tokens,
           static_cast<unsigned long long>(g_verify_calls),
           static_cast<unsigned long long>(g_null_copy_attempts),
           static_cast<unsigned long long>(sh));
"""


def make_extra():
    src = forward_source()
    src, n = re.subn(
        r"#define cudaMemcpyAsync\(.*",
        r"""
static cudaError_t l33_test_copy_async(void* dst, const void* src, size_t n) {
    if (g_in_rec_copy) {
        ++g_copy_idx;
        if (g_fail_copy_n > 0 && g_copy_idx == g_fail_copy_n) return cudaErrorInvalidValue;
    }
    if (n > 0 && (!dst || !src || reinterpret_cast<uintptr_t>(dst) < 65536u || reinterpret_cast<uintptr_t>(src) < 65536u)) {
        ++g_null_copy_attempts;
        return cudaErrorInvalidValue;
    }
    if (n > 0) memcpy(dst, src, n);
    return cudaSuccess;
}
#define cudaMemcpyAsync(a,b,n,k,s) l33_test_copy_async(a,b,n)
""",
        src,
    )
    assert n == 1
    src = src.replace(
        "#define run_lm_head_argmax(...) ((void)0)",
        r"""
static void l33_test_lm_head(be_engine* e, const float*, uint32_t W) {
    for (uint32_t m = 0u; m < W; ++m) {
        const float v = e->d_x[m * e->info.hidden_size];
        e->d_argmax[m] = (static_cast<int32_t>(std::fabs(v) * 17.0f) % 19) + 1;
    }
}
#define run_lm_head_argmax l33_test_lm_head
""",
    )
    return src


def instrument_ling33(source):
    step_snap_block, rec_snap_block = slice_ling33_rollback()

    rec_snap_block = re.sub(
        r"((?:void|bool) (?:save_recurrent_state|restore_recurrent_state)\([^)]*\) \{)",
        r"\1\n        struct ScopedRecCopy { ScopedRecCopy() { g_in_rec_copy = true; } ~ScopedRecCopy() { g_in_rec_copy = false; } } _src;",
        rec_snap_block,
    )

    ling33_struct = r"""
namespace bloodengine::spark::ling33 {
static constexpr uint32_t kKdaHeadDim = 4u;
static constexpr uint32_t kCsaBlockSize = 4u;
static constexpr uint32_t kCsaIdxDim = 4u;
}
namespace bloodengine::spark::ling33_rt {
static inline uint64_t l33_host_avail_bytes() {
    const char* s = std::getenv("TEST_L33_AVAIL_BYTES");
    return s ? static_cast<uint64_t>(std::strtoull(s, nullptr, 10)) : 0ULL;
}
}

static void l33_test_lm_head(be_engine* e, const float*, uint32_t W);
struct Ling33Runtime {
    static constexpr uint32_t kStepSnapMax = 15u;
    struct Layer {
        bool is_mla = false;
        bool has_indexer = false;
        float* d_q_conv_st = nullptr;
        float* d_k_conv_st = nullptr;
        float* d_v_conv_st = nullptr;
        float* d_ssm_st = nullptr;
        float* d_q_conv_snap = nullptr;
        float* d_k_conv_snap = nullptr;
        float* d_v_conv_snap = nullptr;
        float* d_ssm_snap = nullptr;
        float* d_csa_k_stage = nullptr;
        float* d_csa_kg_stage = nullptr;
        float* d_csa_k_snap = nullptr;
        float* d_csa_kg_snap = nullptr;
    };

    bool loaded = false;
    bool dspark_loaded = true;
    uint32_t dim_loc = 4u;
    uint32_t H_loc = 2u;
    std::vector<Layer> layers;

    uint8_t* d_rec_snap = nullptr;
    size_t rec_snap_bytes = 0u;
    uint8_t* d_step_snap = nullptr;
    size_t step_snap_bytes = 0u;
    uint32_t step_snap_cap = 0u;
    bool step_snap_tried = false;
    static constexpr uint32_t kL33MaxGraphM = 16u;
    uint32_t tp_ws = 1u;
    bool state_banks = false, second_bank = false, banks_checked = false, skip_draft = false;
    static bool want_state_banks() { return false; }
    bool step_snap_armed = false;
    bool step_snap_valid = false;
    bool step_snap_restored = false;
    uint32_t step_snap_pos = 0u;
    uint32_t step_snap_M = 0u;
    int32_t step_snap_ids[17]{};

    void init_toy() {
        using namespace bloodengine::spark::ling33;
        loaded = true;
        dspark_loaded = true;
        layers.resize(2);
        layers[0].is_mla = false;
        layers[0].d_q_conv_st = static_cast<float*>(calloc(3u * dim_loc, sizeof(float)));
        layers[0].d_k_conv_st = static_cast<float*>(calloc(3u * dim_loc, sizeof(float)));
        layers[0].d_v_conv_st = static_cast<float*>(calloc(3u * dim_loc, sizeof(float)));
        layers[0].d_ssm_st = static_cast<float*>(calloc(H_loc * kKdaHeadDim * kKdaHeadDim, sizeof(float)));
        layers[1].is_mla = true;
        layers[1].has_indexer = true;
        layers[1].d_csa_k_stage = static_cast<float*>(calloc(kCsaBlockSize * kCsaIdxDim, sizeof(float)));
        layers[1].d_csa_kg_stage = static_cast<float*>(calloc(kCsaBlockSize * kCsaIdxDim, sizeof(float)));
    }

    template <class... A> bool load(A&&...) { return false; }
    bool has_native_spec() const { return loaded && dspark_loaded; }
    uint32_t choose_spec_depth(uint32_t budget, uint32_t fixed_k) const {
        if (budget <= 1u) return 0u;
        const uint32_t lim = std::min<uint32_t>(budget - 1u, kStepSnapMax);
        return fixed_k > 0u ? std::min(fixed_k, lim) : std::min<uint32_t>(2u, lim);
    }
    void observe_spec(uint32_t, uint32_t) {}
    bool dspark_propose(be_engine*, int32_t, uint32_t, uint32_t K, std::vector<int32_t>& out) {
        out.clear();
        for (uint32_t j = 0u; j < K; ++j) out.push_back(20 + static_cast<int32_t>(j)); // Guaranteed rejected!
        return !out.empty();
    }
    void dspark_commit_taps(be_engine*, uint32_t, uint32_t) {}

    bool forward_rows(be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits, bool all_rows_argmax = false) {
        using namespace bloodengine::spark::ling33;
        if (!compute_logits && M > 1u) ++g_verify_calls;
        if (!compute_logits && step_snap_restored && step_snap_valid && d_step_snap && h_ids &&
            start_pos == step_snap_pos && M >= 1u && M < step_snap_M) {
            apply_step_snap(e, M - 1u);
            step_snap_valid = step_snap_restored = step_snap_armed = false;
            return true;
        }
        const bool rec_snap = (!compute_logits && M >= 2u && M <= step_snap_cap + 1u && d_step_snap != nullptr);
        const size_t conv_el = 3u * dim_loc;
        const size_t ssm_el = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim;
        const size_t stg_el = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim;
        for (uint32_t m = 0u; m < M; ++m) {
            const float ftok = static_cast<float>(d_ids[m] + 1);
            layers[0].d_q_conv_st[0] = layers[0].d_q_conv_st[0] * 0.75f + ftok;
            layers[0].d_k_conv_st[0] = layers[0].d_k_conv_st[0] * 0.875f + ftok * 0.5f;
            layers[0].d_v_conv_st[0] = layers[0].d_v_conv_st[0] * 0.625f + ftok * 0.25f;
            layers[0].d_ssm_st[0] = layers[0].d_ssm_st[0] * 0.9375f + layers[0].d_q_conv_st[0] * 0.25f + layers[0].d_k_conv_st[0] * 0.125f;
            layers[1].d_csa_k_stage[0] = layers[1].d_csa_k_stage[0] * 0.5f + ftok * 0.375f;
            layers[1].d_csa_kg_stage[0] = layers[1].d_csa_kg_stage[0] * 0.5f + layers[0].d_ssm_st[0] * 0.25f;
            e->d_x[m * e->info.hidden_size] = layers[0].d_ssm_st[0] + layers[1].d_csa_kg_stage[0];
            if (rec_snap && m + 1u < M) {
                memcpy(layers[0].d_q_conv_snap + m * conv_el, layers[0].d_q_conv_st, conv_el * sizeof(float));
                memcpy(layers[0].d_k_conv_snap + m * conv_el, layers[0].d_k_conv_st, conv_el * sizeof(float));
                memcpy(layers[0].d_v_conv_snap + m * conv_el, layers[0].d_v_conv_st, conv_el * sizeof(float));
                memcpy(layers[0].d_ssm_snap + m * ssm_el, layers[0].d_ssm_st, ssm_el * sizeof(float));
                memcpy(layers[1].d_csa_k_snap + m * stg_el, layers[1].d_csa_k_stage, stg_el * sizeof(float));
                memcpy(layers[1].d_csa_kg_snap + m * stg_el, layers[1].d_csa_kg_stage, stg_el * sizeof(float));
            }
        }
        if (rec_snap && step_snap_armed && h_ids) {
            step_snap_pos = start_pos;
            step_snap_M = M;
            for (uint32_t i = 0u; i < M; ++i) step_snap_ids[i] = h_ids[i];
            step_snap_valid = true;
            step_snap_restored = false;
            step_snap_armed = false;
        } else {
            step_snap_valid = step_snap_restored = step_snap_armed = false;
        }
        if (compute_logits) {
            const float v = e->d_x[(M - 1u) * e->info.hidden_size];
            e->d_argmax[0] = (static_cast<int32_t>(std::fabs(v) * 17.0f) % 19) + 1;
        }
        if (all_rows_argmax) l33_test_lm_head(e, nullptr, M);
        return true;
    }

    void reset_state(be_engine*) {
        using namespace bloodengine::spark::ling33;
        if (!loaded) return;
        memset(layers[0].d_q_conv_st, 0, 3u * dim_loc * sizeof(float));
        memset(layers[0].d_k_conv_st, 0, 3u * dim_loc * sizeof(float));
        memset(layers[0].d_v_conv_st, 0, 3u * dim_loc * sizeof(float));
        memset(layers[0].d_ssm_st, 0, H_loc * kKdaHeadDim * kKdaHeadDim * sizeof(float));
        memset(layers[1].d_csa_k_stage, 0, kCsaBlockSize * kCsaIdxDim * sizeof(float));
        memset(layers[1].d_csa_kg_stage, 0, kCsaBlockSize * kCsaIdxDim * sizeof(float));
        step_snap_armed = step_snap_valid = step_snap_restored = false;
    }

    void free_gpu() {
        free(d_step_snap); d_step_snap = nullptr;
        free(d_rec_snap); d_rec_snap = nullptr;
        for (auto& L : layers) {
            free(L.d_q_conv_st); free(L.d_k_conv_st); free(L.d_v_conv_st); free(L.d_ssm_st);
            free(L.d_csa_k_stage); free(L.d_csa_kg_stage);
        }
        layers.clear();
        loaded = false;
    }

    uint64_t state_hash() const {
        using namespace bloodengine::spark::ling33;
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void* p, size_t nb) {
            const auto* b = reinterpret_cast<const uint8_t*>(p);
            for (size_t i = 0; i < nb; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
        };
        mix(layers[0].d_q_conv_st, 3u * dim_loc * sizeof(float));
        mix(layers[0].d_k_conv_st, 3u * dim_loc * sizeof(float));
        mix(layers[0].d_v_conv_st, 3u * dim_loc * sizeof(float));
        mix(layers[0].d_ssm_st, H_loc * kKdaHeadDim * kKdaHeadDim * sizeof(float));
        mix(layers[1].d_csa_k_stage, kCsaBlockSize * kCsaIdxDim * sizeof(float));
        mix(layers[1].d_csa_kg_stage, kCsaBlockSize * kCsaIdxDim * sizeof(float));
        return h;
    }

""" + step_snap_block + "\n" + rec_snap_block + r"""
};
"""

    stub_start = source.index("struct Ling33Runtime {")
    stub_end = source.index("};", stub_start) + 2
    source = source[:stub_start] + "struct Ling33Runtime;" + source[stub_end:]

    load_pos = source.index('extern "C" int32_t be_engine_load(')
    pre_decls = r"""
static cudaError_t l33_test_copy_async(void* dst, const void* src, size_t n);
#define cudaMemcpyAsync(a,b,n,k,s) l33_test_copy_async(a,b,n)
"""
    post_undefs = "\n#undef cudaMemcpyAsync\n"
    source = source[:load_pos] + pre_decls + ling33_struct + post_undefs + source[load_pos:]
    return source


def make_model(path):
    path.mkdir(exist_ok=True)
    cfg, weights = dense(1)
    cfg["intermediate_size"] = 318
    for key in list(weights):
        if ".mlp." in key:
            weights[key] = [318 if d == 317 else d for d in weights[key]]
    (path / "config.json").write_text(json.dumps(cfg))
    shard(path / "model.safetensors", weights, value=0.25)


def test(tmp):
    build_loader(tmp, CHECK, extra=make_extra(), setup=SETUP, stubs=STUBS, instrument=instrument_ling33)
    mp = tmp / "m"
    make_model(mp)

    def run(*, spec=1, step_snap=0, fail_alloc=0, fail_copy=0, tp=1, rank=0):
        env = dict(
            os.environ, SPEC=str(spec), BE_DSPARK_STEP_SNAP=str(step_snap),
            FAIL_ALLOC=str(fail_alloc), FAIL_COPY_N=str(fail_copy),
            TP=str(tp), RANK=str(rank),
        )
        p = subprocess.run([tmp / "loader", mp], env=env, capture_output=True, text=True)
        assert p.returncode == 0, f"crashed rc={p.returncode}: {p.stderr}"
        return p.stdout.strip().splitlines()[-1].split(), p.stderr

    # 1. Baseline AR (--spec 0).
    ar, _ = run(spec=0)
    assert int(ar[0]) == 0 and int(ar[3]) == 0 and int(ar[5]) == 0, f"AR baseline failed: {ar}"

    # 2. Normal spec with d_rec_snap (BE_DSPARK_STEP_SNAP=0) and with step_snap (BE_DSPARK_STEP_SNAP=1).
    for ss in (0, 1):
        ok, err = run(spec=1, step_snap=ss)
        assert int(ok[0]) == 0 and int(ok[3]) > 0 and int(ok[5]) > 0, f"step_snap={ss} normal spec didn't run: {ok}"
        assert ok[1:3] == ar[1:3] and ok[7] == ar[7], f"step_snap={ss} normal spec rollback mismatch: {ok} vs {ar}"
        assert "warning:" not in err.lower(), f"unexpected warning: {err}"

    # 3. OOM on rollback memory (both step_snap=0 and step_snap=1): warn once, disable spec, match AR!
    for ss in (0, 1):
        oom, err = run(spec=1, step_snap=ss, fail_alloc=1)
        assert int(oom[0]) == 0, f"step_snap={ss} OOM returned error: {oom}"
        assert int(oom[3]) == 0 and int(oom[5]) == 0, f"step_snap={ss} OOM still ran speculation: {oom}"
        assert int(oom[6]) == 0, f"step_snap={ss} OOM had null copy attempts: {oom}"
        assert oom[1:3] == ar[1:3], f"step_snap={ss} OOM tokens diverged from AR: {oom} vs {ar}"
        assert oom[7] == ar[7], f"step_snap={ss} OOM state corrupted: {oom} vs {ar}"
        warns = [ln for ln in err.splitlines() if "disabling speculation" in ln.lower()]
        assert len(warns) == 1, f"step_snap={ss} OOM expected 1 warning, got {len(warns)}: {err!r}"

    # 3b. Partial step_snap_cap (< kStepSnapMax) + d_rec_snap OOM must ALSO disable speculation safely!
    #     Here avail leaves room for cap=1 (< kStepSnapMax=15), so prepare_spec_rollback requires d_rec_snap;
    #     fail_alloc=2 lets d_step_snap succeed (alloc #1) and fails d_rec_snap (alloc #2).
    env_partial = dict(
        os.environ, SPEC="1", BE_DSPARK_STEP_SNAP="1",
        FAIL_ALLOC="2", FAIL_COPY_N="0", TP="1", RANK="0",
        TEST_L33_AVAIL_BYTES=str((1536 << 20) + 1600),
    )
    pp = subprocess.run([tmp / "loader", mp], env=env_partial, capture_output=True, text=True)
    assert pp.returncode == 0, pp.stderr
    prow = pp.stdout.strip().splitlines()[-1].split()
    assert int(prow[0]) == 0 and int(prow[3]) == 0 and int(prow[5]) == 0, f"partial cap OOM ran spec: {prow}"
    assert prow[1:3] == ar[1:3] and prow[7] == ar[7], f"partial cap OOM diverged from AR: {prow} vs {ar}"

    # 4. Copy failure inside save_recurrent_state (1..6) and restore_recurrent_state (7..12) must fail cleanly.
    for copy_idx in (1, 4, 6, 7, 10, 12):
        bad, _ = run(spec=1, step_snap=0, fail_copy=copy_idx)
        assert int(bad[0]) != 0, f"Ling33 copy failure #{copy_idx} was silently ignored! out={bad}"

    # 5. TP=2 lockstep: rank 0 succeeds while rank 1 OOMs -> both disable speculation together!
    pipes = [os.pipe(), os.pipe()]
    procs = []
    for rank in range(2):
        recv, send = pipes[rank][0], pipes[1 - rank][1]
        env = dict(
            os.environ, SPEC="1", BE_DSPARK_STEP_SNAP="0",
            FAIL_ALLOC=str(1 if rank == 1 else 0), FAIL_COPY_N="0",
            TP="2", RANK=str(rank), RECV=str(recv), SEND=str(send),
        )
        procs.append(subprocess.Popen([tmp / "loader", mp], env=env, pass_fds=(recv, send),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    for pipe in pipes:
        for fd in pipe:
            os.close(fd)
    tp_out = []
    for proc in procs:
        so, se = proc.communicate(timeout=15)
        assert proc.returncode == 0, se
        tp_out.append((so.strip().splitlines()[-1].split(), se))
    for rank, (row, _) in enumerate(tp_out):
        assert int(row[0]) == 0 and int(row[3]) == 0 and int(row[5]) == 0, (
            f"TP=2 rank {rank} did not fall back in lockstep: {tp_out}"
        )
        assert row[1:3] == ar[1:3] and row[7] == ar[7], f"TP=2 rank {rank} diverged from AR: {row} vs {ar}"

    # The next prompt asks for the memory again.
    if os.environ["STEPS"] == "1":
        for fail in (0, 1):
            p = subprocess.run([tmp / "loader", mp], capture_output=True, text=True, env=dict(
                os.environ, SPEC="1", AGAIN="1", FAIL_ALLOC=str(fail), FAIL_COPY_N="0", TP="1", RANK="0"))
            assert p.returncode == 0, p.stderr
            assert int(re.search(r"again (\d+)", p.stdout).group(1)) > 0, f"no guesses after the memory came back: {p.stdout}"



for steps in "0", "1":
    os.environ["STEPS"] = steps
    os.environ["AGAIN"] = "0"
    with TemporaryDirectory() as directory:
        test(Path(directory))
