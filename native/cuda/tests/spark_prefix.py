"""CPU file tests for the public snapshot API and both generation caches."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard

STUBS = r"""
// Swap the actual control messages between two CPU processes over local pipes.
static int32_t peer_vote(const void* msg, int* same) {
    if (getenv("FAIL_VOTE")) return BE_ERR_COMM_FAILED;
    unsigned char peer[64];
    if (write(atoi(getenv("SEND")), msg, 64) != 64 ||
        read(atoi(getenv("RECV")), peer, 64) != 64) abort();
    *same = !memcmp(msg, peer, 64);
    return BE_OK;
}
#undef be_roce_agree_ctrl_64b
#define be_roce_agree_ctrl_64b(comm,msg,same) peer_vote(msg,same)
"""

SETUP = r"""
    opts.use_cuda_graph = 0;
    opts.max_seq_len = 317;
    opts.max_batch_size = 2;
    opts.kv_mode = atoi(getenv("KV"));
    opts.tp_world_size = atoi(getenv("TP"));
    opts.tp_rank = atoi(getenv("RANK"));
    opts.ssd_cache_dir = getenv("POOL");
"""

CHECK = r"""
    const char* path = getenv("PREFIX");
    int32_t prompt[317] = {}, token;
    prompt[0] = atoi(getenv("FIRST"));
    const uint32_t length = atoi(getenv("LENGTH"));
    uint32_t n = 0;
    be_gen_stats_t stats{};
    auto& attn = e->layers[0];
    auto* k = static_cast<uint8_t*>(attn.d_k_cache);
    // Slot zero of each loop is separated by every batch slot, not by the saved length.
    size_t stride = size_t(opts.max_seq_len)*opts.max_batch_size*e->kv_heads_loc*e->info.head_dim;
    if (opts.kv_mode == BE_KV_BF16) stride *= 2;
    if (opts.kv_mode == BE_KV_TQ4) stride /= 2;
    if (getenv("SEED")) {
        k[0] = 71;
        if (e->num_loops > 1) {
            k[stride] = 92;
            static_cast<uint8_t*>(attn.d_v_cache)[stride+7] = 27;
            if (attn.d_v_scale) attn.d_v_scale[opts.max_seq_len*opts.max_batch_size] = 123;
        }
    }
    int status;
    if (getenv("RECURRENT")) {
        auto& rec = e->layers[1];
        float* state = rec.d_sc_state ? rec.d_sc_state : rec.d_gdn_ssm_st;
        state[0] = 42;
        status = be_engine_save_kv_ssd(e, path, length, nullptr);
        state[0] = 0;
        if (status == BE_OK) status = be_engine_load_kv_ssd(e, path, &n, nullptr);
        printf("%d %u %d %d\n", status, n, int(state[0]), int(rec.kind));
        be_engine_free(e);
        return 0;
    } else if (getenv("SAVE")) {
        status = be_engine_save_kv_ssd(e, path, length, nullptr);
    } else if (getenv("LOAD")) {
        status = be_engine_load_kv_ssd(e, path, &n, nullptr);
    } else {
        status = be_engine_generate(e, prompt, length, 1, -1, 0, path, &token, &n, &stats);
        n = stats.prefix_hit_tokens;
    }
    if (e->num_loops > 1 && k[stride] == 92) {
        assert(static_cast<uint8_t*>(attn.d_v_cache)[stride+7] == 27);
        if (attn.d_v_scale) assert(attn.d_v_scale[opts.max_seq_len*opts.max_batch_size] == 123);
    }
    printf("%d %u %u %u\n", status, n, k[0], e->num_loops > 1 ? k[stride] : 0);
"""


def model(path, kind="dense", value=0.25):
    path.mkdir(exist_ok=True)
    cfg, weights = dense(2)
    cfg.update(num_attention_heads=2, head_dim=32, intermediate_size=318, num_loops=2 if kind == "loop" else 1)
    for key in weights:
        if ".self_attn." in key:
            weights[key] = [64,32] if ".q_proj." in key else [32,64] if ".o_proj." in key else [32,32]
        elif ".mlp." in key:
            weights[key] = [318 if d == 317 else d for d in weights[key]]
    if kind in ("conv", "linear_attention"):
        cfg.update(layer_types=["full_attention", kind], linear_num_key_heads=1,
                   linear_num_value_heads=1, linear_key_head_dim=32, linear_value_head_dim=32)
        p = "model.layers.1."
        weights = {k: v for k, v in weights.items() if not k.startswith(p+"self_attn.")}
        if kind == "conv":
            weights.update({p+"conv.in_proj.weight": [96,32], p+"conv.conv.weight": [32,1,3],
                            p+"conv.out_proj.weight": [32,32]})
        else:
            for key, dims in (("in_proj_qkv.weight", [96,32]), ("in_proj_z.weight", [32,32]),
                              ("in_proj_a.weight", [1,32]), ("in_proj_b.weight", [1,32]),
                              ("out_proj.weight", [32,32]), ("conv1d.weight", [96,1,4]),
                              ("A_log", [1]), ("dt_bias", [1]), ("norm.weight", [32])):
                weights[p+"linear_attn."+key] = dims
    (path/"config.json").write_text(json.dumps(cfg))
    shard(path/"model.safetensors", weights, value=value)


def test(tmp):
    build_loader(tmp, CHECK, extra=forward_source(), setup=SETUP, stubs=STUBS)
    a, b = tmp/"a", tmp/"b"
    model(a)
    model(b, value=0.5)
    errors = []

    def run(src=a, *, kv=0, tp=1, rank=0, length=137, first=1, seed=False, api=None, pool=False):
        env = dict(os.environ, KV=str(kv), TP=str(tp), RANK=str(rank),
                   LENGTH=str(length), FIRST=str(first))
        if seed:
            env["SEED"] = "1"
        if api:
            env[api] = "1"
        env["POOL" if pool else "PREFIX"] = str(tmp/("pool" if pool else "prefix"))
        p = subprocess.run([tmp/"loader", src], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return tuple(map(int, p.stdout.strip().splitlines()[-1].split()))

    def check(label, got, expected):
        if got != expected:
            errors.append((label, got, expected))

    for pool in (False, True):
        for kv in range(3):
            opts = dict(kv=kv, pool=pool)
            check("cold", run(seed=True, **opts), (0,0,71,0))
            check("hit", run(**opts), (0,136,71,0))
            if not pool:
                check("extension", run(length=317, **opts), (0,136,71,0))
            check("other model", run(b, **opts), (0,0,0,0))
            check("changed prompt", run(first=2, **opts), (0,0,0,0))
        for kind in ("conv", "linear_attention", "loop"):
            path = tmp/kind
            model(path, kind)
            if not pool:
                (tmp/"prefix").unlink(missing_ok=True)
                if kind != "loop":
                    probe = run(path, api="RECURRENT")
                    if probe[0] == 0:
                        errors.append(("incomplete recurrent snapshot", probe))
            for kv in range(3 if kind == "loop" else 1):
                run(path, kv=kv, pool=pool, seed=True)
                expected = (0,136,71,92) if kind == "loop" else (0,0,0,0)
                check(kind, run(path, kv=kv, pool=pool), expected)

    file = tmp/"prefix"
    check("manual save", run(api="SAVE", seed=True), (0,0,71,0))
    check("manual hit", run(api="LOAD"), (0,137,71,0))
    check("unknown prompt", run(length=317), (0,0,0,0))
    run(api="SAVE", seed=True)
    with (a/"model.safetensors").open("r+b") as f:
        f.seek(-4, 2)
        f.write(struct.pack("<f", 0.75))
    check("changed weights", run(api="LOAD")[1:], (0,0,0))
    run(api="SAVE", seed=True, tp=2)
    check("own rank", run(api="LOAD", tp=2), (0,137,71,0))
    check("other rank", run(api="LOAD", tp=2, rank=1)[1:], (0,0,0))
    check("other split", run(api="LOAD")[1:], (0,0,0))
    # Per-rank local files, one shared prompt. A missing or shorter hit must
    # make both ranks start at zero before any forward collective is issued.
    def pair(pool=False, seed=False, length=137, fail=False):
        pipes = [os.pipe(), os.pipe()]
        procs = []
        for rank in range(2):
            recv, send = pipes[rank][0], pipes[1-rank][1]
            env = dict(os.environ, KV="0", TP="2", RANK=str(rank), LENGTH=str(length),
                       FIRST="1", RECV=str(recv), SEND=str(send))
            env["POOL" if pool else "PREFIX"] = str(tmp / (("dir" if pool else "file")+str(rank)))
            if seed:
                env["SEED"] = "1"
            if fail:
                env["FAIL_VOTE"] = "1"
            procs.append(subprocess.Popen([tmp/"loader", a], env=env, pass_fds=(recv,send),
                                          stdout=subprocess.PIPE, text=True))
        for pipe in pipes:
            for fd in pipe:
                os.close(fd)
        results = []
        for proc in procs:
            out, _ = proc.communicate(timeout=15)
            assert proc.returncode == 0
            status, hit, key, _ = map(int, out.strip().splitlines()[-1].split())
            results.append((status, hit, key))
        return results

    for pool in (True, False):
        check("cold pair", pair(pool, seed=True), [(0,0,71)]*2)
        check("matching pair", pair(pool), [(0,136,71)]*2)
    check("extended pair", pair(length=317), [(0,136,71)]*2)
    check("control failure", [r[0] for r in pair(fail=True)], [-7,-7])
    short = (tmp/"file0").read_bytes() if (tmp/"file0").exists() else None
    (tmp/"file1").unlink(missing_ok=True)
    check("one miss", [r[:2] for r in pair(length=317)], [(0,0)]*2)
    if short:
        (tmp/"file0").write_bytes(short)
        check("different boundaries", [r[:2] for r in pair(length=317)], [(0,0)]*2)
    assert not errors, errors

    # Malformed snapshots must fail before any device copy.
    run(api="SAVE", seed=True)
    good = file.read_bytes()
    for bad in (struct.pack("<I",0x42454B56)+good[4:], good[:4096], good[:-1], good[:12]+struct.pack("<I",318)+good[16:],
                good[:4096]+bytes([good[4096]^1])+good[4097:]):
        file.write_bytes(bad)
        rc, *out = run(api="LOAD")
        assert rc != 0 and out == [0,0,0]


with TemporaryDirectory() as directory:
    test(Path(directory))
