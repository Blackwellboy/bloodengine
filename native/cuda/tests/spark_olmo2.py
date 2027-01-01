"""OLMo 2 uses raw residual inputs and normalizes full Q and K rows before RoPE."""
import math
from ctypes import c_float
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from host_block import build, checkpoint, compare, kernels, launch, linear, rms

# Exercise both projection reductions and the smaller paired Q/K reduction.
# Exchange floats in place of BF16 wire rounding so the oracle checks the order.
extra = r"""
static float* wire;
#undef be_roce_allreduce_bf16
#define be_roce_allreduce_bf16(c,x,n,s) join(wire,n)
#undef be_roce_allreduce_f32
#define be_roce_allreduce_f32(c,x,n,s) join(x,n)
"""
paired = ("k_eng_qk_squares", "k_eng_qk_scale")
for op in paired:
    start = kernels.find("void " + op + "(")
    if start >= 0:
        extra += kernels[start:kernels.index("\n}", start)+2] + "\n"


def trace(match):
    name, args = match.group().split("<<<", 1)
    if name in paired:
        return ("{ for (blockIdx.y=0; blockIdx.y<2; ++blockIdx.y) for (blockIdx.x=0; blockIdx.x<M; ++blockIdx.x) " +
                name + args.split(">>>", 1)[1] + " blockIdx=dim3(0,0); }")
    if name == "k_eng_f32_to_bf16" and "(d_buf," in args:
        return "wire=d_buf;"
    return launch(match)


def check(tmp, kv, eps=None):
    cfg = dict(model_type="olmo2", vocab_size=137, hidden_size=128, num_hidden_layers=1,
               num_attention_heads=4, num_key_value_heads=kv, intermediate_size=74,
               tie_word_embeddings=True, rope_theta=500000)
    if eps:
        cfg["rms_norm_eps"] = eps
    eps = eps or 1e-5  # Transformers' default for OLMo 2
    rng = Random(17)

    def vec(n, offset=0):
        return [offset+rng.randrange(-8, 9)/64 for _ in range(n)]

    def mat(rows, cols=128):
        return [vec(cols) for _ in range(rows)]

    w = {"model.embed_tokens.weight": mat(137), "model.norm.weight": [1.]*128}
    p = "model.layers.0."
    attn = w[p+"post_attention_layernorm.weight"] = vec(128, 0.75)
    ffn = w[p+"post_feedforward_layernorm.weight"] = vec(128, 1.25)
    a = p+"self_attn."
    for name, n in (("q",128), ("k",kv*32), ("v",kv*32)):
        w[a+name+"_proj.weight"] = mat(n)
        if name != "v":
            w[a+name+"_norm.weight"] = vec(n, 1)
    out = w[a+"o_proj.weight"] = mat(128)
    gate = w[p+"mlp.gate_proj.weight"] = mat(74)
    up = w[p+"mlp.up_proj.weight"] = mat(74)
    down = w[p+"mlp.down_proj.weight"] = mat(128,74)

    def reference(rank, world, pos, token):
        x = w["model.embed_tokens.weight"][token]
        result = []
        for name in "qkv":
            row = linear(x, w[a+name+"_proj.weight"])
            if name != "v":
                row = rms(row, w[a+name+"_norm.weight"], eps)
            start = (rank*(len(row)//32)//world)*32
            v = row[start:start+32]
            if name != "v":
                for i in range(16):
                    # The stored inverse frequency and the angle are floats.
                    inv = c_float(500000**(-i/16)).value
                    angle = c_float(pos * inv).value
                    c, s = math.cos(angle), math.sin(angle)
                    v[i], v[i+16] = v[i]*c-v[i+16]*s, v[i]*s+v[i+16]*c
            result.extend(v)
        y = linear([(i%8-3)/8 for i in range(128)], out)
        x = [u+v for u,v in zip(x, rms(y, attn, eps))]
        z = [g*u/(1+math.exp(-g)) for g,u in zip(linear(x, gate), linear(x, up))]
        return result + [u+v for u,v in zip(x, rms(linear(z, down), ffn, eps))][:32]

    checkpoint(tmp, cfg, w)
    # Full-row Q/K models use the slot loop, whose last prompt has 135 tokens.
    compare(tmp, reference, batch_pos=135)


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build(tmp, extra=extra, trace=trace)
    for kv in (4, 2, 1):
        check(tmp, kv, 1e-6)
    check(tmp, 4)  # A config without the value
