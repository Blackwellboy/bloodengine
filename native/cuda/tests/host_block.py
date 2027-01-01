"""Exercise one loaded dense block on CPU, observing row zero of each launch."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from contextlib import ExitStack

from host_loader import build_loader, forward_source


def checkpoint(tmp, cfg, weights):
    data, header = bytearray(), {}
    for name, rows in weights.items():
        start = len(data)
        shape = [len(rows)]
        if isinstance(rows[0], list):
            shape.append(len(rows[0]))
            rows = [x for row in rows for x in row]
        data.extend(struct.pack(f"<{len(rows)}f", *rows))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    (tmp / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)
    (tmp / "config.json").write_text(json.dumps(cfg))


def rms(x, w, eps):
    scale = math.sqrt(sum(v*v for v in x) / len(x) + eps)
    return [v * a / scale for v, a in zip(x, w)]


def linear(x, w):
    return [sum(a*b for a, b in zip(x, row)) for row in w]


# Run the real normalization and rotation bodies with a serial reduction.
# Use a fixed attention output to check the residuals independently of Q/K.
cpu = r"""
static dim3 blockIdx(0,0), threadIdx(0,0), blockDim(1);
#define __syncthreads() ((void)0)
#define BE_PDL_ENTRY() ((void)0)
#define BE_PDL_TAIL() ((void)0)
#define warp_reduce_sum(x) (x)
#define rsqrtf(x) (1.f / sqrtf(x))
#define be_sincosf_zerostack(x,s,c) sincosf(x,s,c)
static void project(const BeMatrix& w, const float* x, float* y) {
    assert(w.kind == MAT_F32);
    for (unsigned i = 0; i < w.N; ++i) {
        double v = w.d_bias ? w.d_bias[i] : 0;
        for (unsigned j = 0; j < w.K; ++j) v += static_cast<float*>(w.d_w)[i*w.K+j] * x[j];
        y[i] = v;
    }
}
// Two CPU processes exchange the first row using pipes.
static int join(float* x, unsigned n) {
    float other[256];
    assert(n <= 256 && write(atoi(getenv("SEND")), x, n*4) == n*4);
    assert(read(atoi(getenv("RECV")), other, n*4) == n*4);
    for (unsigned j = 0; j < n; ++j) x[j] += other[j];
    return BE_OK;
}
"""
kernels = (Path(__file__).resolve().parents[1] / "spark/spark_engine_kernels.cuh").read_text()
ops = ("k_eng_rmsnorm_rows", "k_eng_add_rmsnorm_rows", "k_eng_rope_rows")
for op in ops:
    start = kernels.index("void " + op + "(")
    cpu += kernels[start:kernels.index("\n}", start)+2] + "\n"

cpu += r"""
static int joined(float* d, float* x, const float* post, const float* pre,
                  float* out, unsigned h, float mult, float pe, float ne, unsigned offset) {
    join(d,h);
    if (post) k_eng_rmsnorm_rows(d,post,d,1,h,pe,offset);
    if (pre) k_eng_add_rmsnorm_rows(x,d,pre,out,1,h,mult,ne,offset);
    else for (unsigned i=0; i<h; ++i) x[i] += mult*d[i];
    return BE_OK;
}
#define k_eng_add_scaled_f32(x,d,m,n) do { for (unsigned i=0; i<H; ++i) (x)[i]+=(m)*(d)[i]; } while(0)
#define k_eng_mlp_act_f32(g,u,a,n,k,c) do { assert((k)==0); for (unsigned i=0; i<e->inter_loc; ++i) \
    (a)[i]=(g)[i]*(u)[i]/(1.f+expf(-(g)[i])); } while(0)
"""


def launch(match):
    name, args = match.group().split("<<<", 1)
    if name in ops + ("k_eng_add_scaled_f32", "k_eng_mlp_act_f32"):
        return name + args.split(">>>", 1)[1]
    if name == "k_eng_embed_dense":
        return "memcpy(e->d_x,e->embed_tokens.d_w,H*4);"
    if name in ("k_eng_sdpa_fp8", "k_spark_fp8_sdpa_ragged_batch"):
        return "for (unsigned i=0; i<e->q_heads_loc*HD; ++i) e->d_attn[i]=float(int(i%8)-3)/8;"
    return "(void)0;"


def build(tmp, extra="", trace=launch, inspect=""):
    source = forward_source(trace).replace("#define run_linear(...) ((void)0)",
                                          "#define run_linear(e,w,x,y,...) project(w,x,y)")
    pos = source.index("static bool roce_allreduce_hidden")
    source = source[:pos] + cpu + r"""
#undef be_roce_allreduce_f32_bf16wire_resnorm
#define be_roce_allreduce_f32_bf16wire_resnorm(c,d,x,p,w,o,f,s,m,b,h,r,pe,ne,u,a,t) joined(d,x,p,w,o,h,r,pe,ne,u)
#undef be_roce_allreduce_f32
#define be_roce_allreduce_f32(c,x,n,s) join(x,e->info.hidden_size)
""" + extra + source[pos:]
    build_loader(tmp, inspect + r"""
    int32_t ids[317] = {};
    auto show = [&] {
        for (auto x : {e->d_q, e->d_k, e->d_v, e->d_x})
            for (int i=0; i<32; ++i) printf("%.9g ",x[i]);
        puts("");
    };
    auto pass = [&](unsigned m, int pos, bool dynamic=false) {
        assert(forward_causal_internal(e,ids,m,pos,dynamic?&pos:nullptr,0,true));
        show();
    };
    pass(137,0);
    auto file = std::string(argv[1]) + "/prefix-" + std::to_string(opts.tp_rank);
    assert(be_engine_save_kv_ssd(e,file.c_str(),137,nullptr)==BE_OK);
    uint32_t n=0;
    assert(be_engine_load_kv_ssd(e,file.c_str(),&n,nullptr)==BE_OK && n==137);
    pass(1,n,true);
    pass(63,0);
    pass(74,63);
    for (unsigned m=1; m<=16; ++m) pass(m,137,true);
    assert(be_engine_bench_batch(e,3,ids,137,1,nullptr,nullptr)==BE_OK);
    show();
""", setup=r"""
    opts.tp_world_size=atoi(getenv("WORLD"));
    opts.tp_rank=atoi(getenv("RANK"));
    opts.max_batch_size=3;
    opts.max_seq_len=317;
""", extra=source)


def compare(tmp, reference, batch_pos=137):
    for world in (1, 2):
        a, b = os.pipe(), os.pipe()
        with ExitStack() as stack:
            procs = []
            for rank in range(world):
                recv, send = (a[0], b[1]) if rank else (b[0], a[1])
                env = dict(os.environ, RANK=str(rank), WORLD=str(world), SEND=str(send), RECV=str(recv))
                # Each rank can finish writing its rows while the other is still in a collective.
                out = stack.enter_context((tmp/str(rank)).open("w"))
                proc = subprocess.Popen([tmp/"loader", tmp], env=env, pass_fds=(send,recv), stdout=out)
                procs.append(stack.enter_context(proc))
            for fd in a+b:
                os.close(fd)
            try:
                for proc in procs:
                    proc.wait(timeout=30)
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        proc.kill()
        for rank, proc in enumerate(procs):
            lines = (tmp/str(rank)).read_text().splitlines()
            assert proc.returncode == 0 and len(lines) == 21, (world, rank, proc.returncode)
            for pos, line in zip([0,137,0,63]+[137]*16+[batch_pos], lines):
                want = reference(rank, world, pos)
                got = list(map(float, line.split()))
                assert len(got) == len(want)
                for i, (x, y) in enumerate(zip(got, want)):
                    assert math.isclose(x, y, rel_tol=2e-5, abs_tol=2e-6), (world, rank, pos, i, x, y)
