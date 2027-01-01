"""CPU test for rec-guard-oom-corrupt: OOM on RecurrentStateGuard snapshot and frontier verify roce_fault."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard

STUBS = r"""
#undef df2_commit_taps
#undef df2_propose
#undef cudaMalloc
#undef be_roce_agree_ctrl_64b
#undef cudaGraphExecDestroy
#undef cudaGraphDestroy
#define cudaGraphExecDestroy(x) ((void)0)
#define cudaGraphDestroy(x) cudaSuccess

// A small stand-in for CUDA graphs: capture records one forward step and the copies after it.
static bool g_capturing = false;
static be_engine* g_graph_engine = nullptr;
static struct { void* to; const void* from; size_t bytes; } g_graph_copy[8];
static int g_graph_copies = 0, g_graph_launches = 0;
static cudaError_t test_copy_async(void* to, const void* from, size_t bytes) {
    if (!g_capturing) { memcpy(to, from, bytes); return cudaSuccess; }
    if (g_graph_copies == 8) abort();
    g_graph_copy[g_graph_copies++] = {to, from, bytes};
    return cudaSuccess;
}
static cudaError_t test_begin_capture() {
    if (!getenv("GRAPH")) return cudaErrorNotSupported;
    g_capturing = true;
    g_graph_copies = 0;
    return cudaSuccess;
}
static cudaError_t test_end_capture(cudaGraph_t* graph) {
    g_capturing = false;
    *graph = reinterpret_cast<cudaGraph_t>(&g_graph_copy);
    return cudaSuccess;
}
static cudaError_t test_launch();

static bool g_fail_snap_alloc = false;
bool g_fault_on_verify_head = false;
static uint64_t g_get_tokens_after_fault = 0;
static uint64_t g_spec_verify_forwards = 0;
static int g_step_tok = 0;

template <class T>
static cudaError_t test_alloc(T** ptr, size_t bytes) {
    if (g_fail_snap_alloc && bytes > 0) {
        g_fail_snap_alloc = false;
        *ptr = nullptr;
        return cudaErrorMemoryAllocation;
    }
    return allocate(ptr, bytes);
}
#define cudaMalloc test_alloc

static int32_t peer_vote(const void* msg, int* same) {
    unsigned char peer[64];
    if (write(atoi(getenv("SEND")), msg, 64) != 64 ||
        read(atoi(getenv("RECV")), peer, 64) != 64) abort();
    *same = !memcmp(msg, peer, 64);
    return BE_OK;
}
#define be_roce_agree_ctrl_64b(comm,msg,same) peer_vote(msg,same)

static void mock_df2_commit_taps(be_engine*, uint32_t) {}
static void mock_df2_propose(be_engine*, int32_t anchor, uint32_t K, std::vector<int32_t>& out) {
    out.clear();
    for (uint32_t j = 0; j < K; ++j) out.push_back(((anchor + static_cast<int32_t>(j) + 1) % 20) + 1);
}
#define df2_commit_taps mock_df2_commit_taps
#define df2_propose mock_df2_propose
"""

SETUP = r"""
    opts.use_cuda_graph = getenv("GRAPH") != nullptr;
    opts.max_seq_len = 128;
    opts.max_batch_size = 1;
    opts.draft_k = 3;
    opts.tp_world_size = atoi(getenv("TP"));
    opts.tp_rank = atoi(getenv("RANK"));
"""

CHECK = r"""
    const char* mode = getenv("MODE");
    int32_t out[16] = {};
    uint32_t out_len = 0;
    be_gen_stats_t st{};

    if (!strcmp(mode, "frontier_fault")) {
        const uint32_t fk = static_cast<uint32_t>(atoi(getenv("FK")));
        e->frontier_kind = fk;
        if (fk == 2u) e->hy41_rt = new Hy41Runtime{};
        else if (fk == 3u) e->ling33_rt = new Ling33Runtime{};
        else if (fk == 6u) e->kimi31_rt = new Kimi31Runtime{};
        g_fault_on_verify_head = true;
        g_get_tokens_after_fault = 0;
        int32_t prompt[4] = {1, 2, 3, 4};
        const int32_t grc = be_engine_generate(e, prompt, 4u, 4u, -1, 1u, nullptr, out, &out_len, &st);
        printf("%d %u %llu\n", grc, out_len, static_cast<unsigned long long>(g_get_tokens_after_fault));
        be_engine_free(e);
        return 0;
    }

    const int use_df2 = atoi(getenv("USE_DF2"));
    const int fail_snap = atoi(getenv("FAIL_SNAP"));
    const uint32_t spec = static_cast<uint32_t>(atoi(getenv("SPEC")));
    if (use_df2) {
        e->df2.loaded = true;
        e->df2.block_size = 16;
        e->df2.sliding_window = 64;
        e->df2.vocab_size = e->info.vocab_size;
        e->df2.vocab_loc = e->info.vocab_size;
        e->df2.fc_k_loc = e->info.hidden_size;
        e->df2.d_taps = static_cast<float*>(calloc(16u * e->info.hidden_size, sizeof(float)));
        e->df2.tap_cap_rows = 16u;
        e->df2.active_base_vocab = e->info.vocab_size;
    }

    // Prompt ending in {1, 2} with prefill emitting 3 -> history ends in {1, 2, 3} -> triggers 3-gram draft {4, 5, 6}.
    int32_t prompt[9] = {1, 2, 3, 4, 5, 6, 7, 1, 2};
    g_step_tok = 2;
    g_spec_verify_forwards = 0;
    g_fail_snap_alloc = (fail_snap != 0);

    const int32_t grc = be_engine_generate(e, prompt, 9u, 4u, -1, spec, nullptr, out, &out_len, &st);

    // A second reply without speculation, which reuses the graph of the first.
    if (getenv("FOLLOW")) {
        g_step_tok = 2;
        g_graph_launches = 0;
        if (be_engine_generate(e, prompt, 9u, 4u, -1, 0u, nullptr, out, &out_len, &st) != BE_OK) return 3;
        if (!g_graph_launches) return 4;
    }

    // Fingerprint recurrent state bytes to verify OOM fallback never corrupts ShortConv/GDN state.
    uint64_t sh = 14695981039346656037ULL;
    auto mix = [&](const float* p, size_t n) {
        const auto* raw = reinterpret_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n * sizeof(float); ++i) { sh ^= raw[i]; sh *= 1099511628211ULL; }
    };
    for (const auto& L : e->layers) {
        if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u)
            mix(L.d_sc_state, static_cast<size_t>(e->info.hidden_size) * (L.sc_k - 1u));
        else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
            uint32_t cd = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
            if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) mix(L.d_gdn_conv_st, static_cast<size_t>(cd) * (L.gdn_conv_k - 1u));
            mix(L.d_gdn_ssm_st, static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv);
        }
    }

    if (use_df2) { free(e->df2.d_taps); e->df2.d_taps = nullptr; e->df2.loaded = false; }

    printf("%d %u %d,%d,%d,%d %u %u %llu %016llx\n",
           grc, out_len, out[0], out[1], out[2], out[3],
           st.spec_draft_tokens, st.spec_accepted_tokens,
           static_cast<unsigned long long>(g_spec_verify_forwards),
           static_cast<unsigned long long>(sh));
"""


def make_extra():
    src = forward_source()
    # Track run_lm_head_argmax: inject e->roce_fault on W > 1 in frontier_fault mode; else fill deterministic tokens.
    src = src.replace(
        "#define run_lm_head_argmax(...) ((void)0)",
        r"""
static void test_lm_head(be_engine* e, const float*, uint32_t W) {
    if (g_fault_on_verify_head && W > 1u) {
        e->roce_fault = true;
        for (uint32_t i = 0; i < W; ++i) e->d_argmax[i] = 19;
        return;
    }
    for (uint32_t i = 0; i < W; ++i) {
        e->d_argmax[i] = (g_step_tok % 4) + 1;
        if (W == 1u) ++g_step_tok;
    }
    if (W > 1u) ++g_step_tok;
}
#define run_lm_head_argmax test_lm_head
""",
    )
    # Track get_tokens calls made while e->roce_fault is already set!
    gt = "static bool get_tokens(be_engine* e, int32_t* tokens, uint32_t n) {"
    assert gt in src
    src = src.replace(
        gt,
        gt + "\n    if (e && e->roce_fault) ++g_get_tokens_after_fault;",
        1,
    )
    # In forward_causal_internal: mutate recurrent state deterministically per token and count W>1 verify forwards.
    fci = "static bool forward_causal_internal("
    pos = src.index(fci)
    brace = src.index("{", pos)
    src = src[:brace + 1] + r"""
    if (e->frontier_kind != 0u) {
        // Prefill on stub frontier returns next_tok=1; verify (compute_logits=false) just succeeds.
        if (compute_logits && e->d_argmax) e->d_argmax[0] = 1;
        return true;
    }
    if (!compute_logits && M > 1u) ++g_spec_verify_forwards;
    // Update recurrent state per token so unrolled-back speculative verification visibly diverges from AR!
    for (auto& L : e->layers) {
        if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u) {
            for (uint32_t m = 0; m < M; ++m) {
                L.d_sc_state[0] = L.d_sc_state[0] * 1.125f + static_cast<float>(d_ids[m] + 1);
            }
        } else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
            for (uint32_t m = 0; m < M; ++m) {
                L.d_gdn_ssm_st[0] = L.d_gdn_ssm_st[0] * 1.125f + static_cast<float>(d_ids[m] + 1);
            }
        }
    }
""" + src[brace + 1:]
    # Capture records the step, and a launch runs it with whatever token is in d_tok_in by then.
    step = src[src.index("    // Update recurrent state per token"):src.index("\n    }\n", src.index("L.d_gdn_ssm_st[0] * 1.125f")) + 7]
    src = src.replace(step, "    if (g_capturing) { g_graph_engine = e; return true; }\n" + step, 1)
    for name, new in (("cudaMemcpyAsync(a,b,n,k,s)", "test_copy_async(a,b,n)"),
                      ("cudaStreamBeginCapture(...)", "test_begin_capture()"),
                      ("cudaStreamEndCapture(s,g)", "test_end_capture(g)"),
                      ("cudaGraphInstantiate(...)", "cudaSuccess"),
                      ("cudaGraphLaunch(...)", "test_launch()")):
        src, n = re.subn(r"#define " + name.split("(")[0] + r"\(.*", lambda m: f"#define {name} {new}", src)
        assert n == 1, name
    src += """
static cudaError_t test_launch() {
    be_engine* e = g_graph_engine;
    const int32_t* d_ids = e->d_tok_in;
    const uint32_t M = 1u;
    ++g_graph_launches;
""" + step + """
    test_lm_head(e, nullptr, 1u);
    for (int i = 0; i < g_graph_copies; ++i) memcpy(g_graph_copy[i].to, g_graph_copy[i].from, g_graph_copy[i].bytes);
    return cudaSuccess;
}
"""
    # Fill N-gram verify argmax before get_tokens (since k_eng_argmax_rows_f32 was stripped).
    ng_gt = "if (!get_tokens(e, preds, W)) return failed_copy();"
    assert ng_gt in src
    src = src.replace(ng_gt, "test_lm_head(e, nullptr, W);\n                " + ng_gt, 1)
    return src


def instrument_frontier_stubs(source):
    # Enable native spec + draft proposal in Hy41Runtime, Ling33Runtime, and Kimi31Runtime stubs.
    for cls, prop in (
        ("Hy41Runtime", "dfly_propose"),
        ("Ling33Runtime", "dspark_propose"),
        ("Kimi31Runtime", "dflash_propose"),
    ):
        old_has = f"struct {cls} {{"
        idx = source.index(old_has)
        end = source.index("};", idx)
        block = source[idx:end]
        block = block.replace("bool has_native_spec() const { return false; }",
                              "bool has_native_spec() const { return true; }")
        if cls == "Ling33Runtime":
            block = "extern bool g_fault_on_verify_head;\n" + block.replace(
                "template <class... A> bool forward_rows(A&&...) { return false; }",
                "template <class E> bool forward_rows(E* e, const int32_t*, const int32_t*, uint32_t W, uint32_t, const int32_t*, bool, bool all_rows_argmax = false) "
                "{ if (all_rows_argmax && e && g_fault_on_verify_head && W > 1u) e->roce_fault = true; return true; }",
            )
        else:
            block = block.replace("template <class... A> bool forward_rows(A&&...) { return false; }",
                                  "template <class... A> bool forward_rows(A&&...) { return true; }")
        block = block.replace(
            f"template <class... A> bool {prop}(A&&...) {{ return false; }}",
            f"bool {prop}(be_engine*, int32_t, uint32_t, uint32_t, std::vector<int32_t>& out) {{ out = {{2, 3}}; return true; }}",
        )
        block = block.replace("uint32_t choose_spec_depth(uint32_t budget, uint32_t) const { return budget > 1u ? 1u : 0u; }",
                              "uint32_t choose_spec_depth(uint32_t budget, uint32_t) { return budget; }")
        source = source[:idx] + block + source[end:]
    return source


def make_model(path, kind):
    path.mkdir(exist_ok=True)
    cfg, weights = dense(2)
    cfg.update(
        num_attention_heads=2, head_dim=32, intermediate_size=318,
        layer_types=["full_attention", kind],
        linear_num_key_heads=1, linear_num_value_heads=1,
        linear_key_head_dim=32, linear_value_head_dim=32,
    )
    for key in list(weights):
        if ".self_attn." in key:
            weights[key] = [64, 32] if ".q_proj." in key else [32, 64] if ".o_proj." in key else [32, 32]
        elif ".mlp." in key:
            weights[key] = [318 if d == 317 else d for d in weights[key]]
    p = "model.layers.1."
    weights = {k: v for k, v in weights.items() if not k.startswith(p + "self_attn.")}
    if kind == "conv":
        weights.update({
            p + "conv.in_proj.weight": [96, 32],
            p + "conv.conv.weight": [32, 1, 3],
            p + "conv.out_proj.weight": [32, 32],
        })
    else:
        for key, dims in (
            ("in_proj_qkv.weight", [96, 32]), ("in_proj_z.weight", [32, 32]),
            ("in_proj_a.weight", [1, 32]), ("in_proj_b.weight", [1, 32]),
            ("out_proj.weight", [32, 32]), ("conv1d.weight", [96, 1, 4]),
            ("A_log", [1]), ("dt_bias", [1]), ("norm.weight", [32]),
        ):
            weights[p + "linear_attn." + key] = dims
    (path / "config.json").write_text(json.dumps(cfg))
    shard(path / "model.safetensors", weights, value=0.25)


def test(tmp):
    build_loader(tmp, CHECK, extra=make_extra(), setup=SETUP, stubs=STUBS, instrument=instrument_frontier_stubs)

    # Part 1: RecurrentStateGuard OOM must NEVER run speculation without rollback.
    for kind in ("conv", "linear_attention"):
        mp = tmp / kind
        make_model(mp, kind)

        def run(*, mode="rec", use_df2=0, spec=1, fail_snap=0, tp=1, rank=0, fk=0, graph=False):
            env = dict(
                os.environ, MODE=mode, USE_DF2=str(use_df2), SPEC=str(spec),
                FAIL_SNAP=str(fail_snap), TP=str(tp), RANK=str(rank), FK=str(fk),
            )
            if graph:
                env.update(GRAPH="1", FOLLOW="1")
            p = subprocess.run([tmp / "loader", mp], env=env, capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
            return p.stdout.strip().splitlines()[-1].split()

        # Baseline plain AR (--spec 0): exact reference tokens & recurrent state hash.
        ar = run(spec=0, fail_snap=0)
        assert int(ar[0]) == 0 and int(ar[3]) == 0, f"ar baseline failed: {ar}"

        for use_df2 in (0, 1):
            # Normal run (no OOM): speculation DOES run (drafts > 0) and rolls back cleanly.
            ok_spec = run(use_df2=use_df2, spec=1, fail_snap=0)
            assert int(ok_spec[0]) == 0 and int(ok_spec[3]) > 0, f"{kind} df2={use_df2} normal spec didn't run: {ok_spec}"

            # OOM on RecurrentStateGuard::init: must either disable speculation (exact AR state & 0 drafts/verify)
            # or return BE_ERR_ALLOC_FAILED (-4), and NEVER run unrolled-back speculation!
            oom = run(use_df2=use_df2, spec=1, fail_snap=1)
            rc = int(oom[0])
            if rc == 0:
                assert int(oom[3]) == 0 and int(oom[4]) == 0 and int(oom[5]) == 0, (
                    f"{kind} df2={use_df2} OOM ran unrolled-back speculation: {oom}"
                )
                assert oom[1] == ar[1] and oom[2] == ar[2], f"{kind} df2={use_df2} tokens diverged on OOM: {oom} vs {ar}"
                assert oom[6] == ar[6], f"{kind} df2={use_df2} recurrent state corrupted on OOM: {oom[6]} vs {ar[6]}"
            else:
                assert rc == -4 and int(oom[5]) == 0, f"{kind} df2={use_df2} unexpected OOM rc: {oom}"

            # The fallback may leave a decode graph behind. The next reply must feed each token back into it.
            after = run(use_df2=use_df2, spec=1, fail_snap=1, graph=True)
            assert after[1:3] == ar[1:3] and after[6] == ar[6], f"{kind} df2={use_df2} reply after OOM differs: {after} vs {ar}"

        # TP=2 lockstep: if rank 1 OOMs d_snap while rank 0 succeeds, both ranks must disable speculation together!
        pipes = [os.pipe(), os.pipe()]
        procs = []
        for rank in range(2):
            recv, send = pipes[rank][0], pipes[1 - rank][1]
            env = dict(
                os.environ, MODE="rec", USE_DF2="1", SPEC="1",
                FAIL_SNAP=str(1 if rank == 1 else 0), TP="2", RANK=str(rank), FK="0",
                RECV=str(recv), SEND=str(send),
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
            tp_out.append(so.strip().splitlines()[-1].split())
        for rank, row in enumerate(tp_out):
            assert int(row[0]) == 0 and int(row[3]) == 0 and int(row[5]) == 0, (
                f"{kind} TP=2 rank {rank} did not fall back in lockstep: {tp_out}"
            )
            assert row[6] == ar[6], f"{kind} TP=2 rank {rank} state mismatch: {row[6]} vs {ar[6]}"

    # Part 2: Frontier verify paths (hy41=2, ling33=3, kimi31=6) must check e->roce_fault
    #         right after run_lm_head_argmax and BEFORE get_tokens!
    mp0 = tmp / "conv"
    for fk, name in ((2, "hy41"), (3, "ling33"), (6, "kimi31")):
        env = dict(
            os.environ, MODE="frontier_fault", USE_DF2="0", SPEC="1",
            FAIL_SNAP="0", TP="1", RANK="0", FK=str(fk),
        )
        p = subprocess.run([tmp / "loader", mp0], env=env, capture_output=True, text=True)
        assert p.returncode == 0, f"{name}: {p.stderr}"
        rc, out_len, gt_after = map(int, p.stdout.strip().splitlines()[-1].split())
        assert rc == -7 and out_len == 0 and gt_after == 0, (
            f"{name} verify did not stop on roce_fault before get_tokens: rc={rc} out_len={out_len} gt_after={gt_after}"
        )


with TemporaryDirectory() as directory:
    test(Path(directory))
