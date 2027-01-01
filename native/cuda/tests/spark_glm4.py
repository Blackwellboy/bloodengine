"""GLM-4-0414 sandwich norms, interleaved partial RoPE, QKV biases and packed SwiGLU."""
import json
import math
from pathlib import Path
from random import Random
import struct
from tempfile import TemporaryDirectory

from host_block import build, checkpoint, compare, linear, rms

cfg = dict(model_type="glm4", vocab_size=137, hidden_size=32, num_hidden_layers=1, head_dim=32,
           num_attention_heads=4, num_key_value_heads=2, intermediate_size=74, attention_bias=True,
           tie_word_embeddings=True, rms_norm_eps=1e-5, rope_theta=10000, partial_rotary_factor=0.5)
rng = Random(41)
def vec(n):
    return [rng.randrange(-8, 9)/64 for _ in range(n)]


w = {"model.embed_tokens.weight": [vec(32) for _ in range(137)], "model.norm.weight": [1.]*32}
p = "model.layers.0."
for name, scale in (("input", 0.75), ("post_self_attn", 0.5), ("post_attention", 1.25), ("post_mlp", 1.5)):
    w[p+name+"_layernorm.weight"] = [v+scale for v in vec(32)]
a = p+"self_attn."
for name, n in (("q",128), ("k",64), ("v",64)):
    w[a+name+"_proj.weight"] = [vec(32) for _ in range(n)]
    w[a+name+"_proj.bias"] = vec(n)
w[a+"o_proj.weight"] = [vec(128) for _ in range(32)]
gu = w[p+"mlp.gate_up_proj.weight"] = [vec(32) for _ in range(148)]
down = w[p+"mlp.down_proj.weight"] = [vec(74) for _ in range(32)]


# Plain Q and K rows are reordered at load: even channels of the rotated half, then the odd ones.
reordered = True


def pack_q(path):
    """Store Q as int8 with one scale per row, as compressed-tensors does."""
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header, data = json.loads(raw[8:8+n]), raw[8+n:]
    name = a+"q_proj.weight"
    rows = [round(64*x) for row in w[name] for x in row]
    for key, dtype, shape, blob in ((name, "I8", [128,32], struct.pack(f"{len(rows)}b", *rows)),
                                    (name+"_scale", "F32", [128,1], struct.pack("<128f", *[1/64]*128))):
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data)+len(blob)])
        data += blob
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


int8 = r"""
static void project_any(const BeMatrix& w, const float* x, float* y, unsigned rows) {
    if (w.kind != MAT_JANG_AFFINE) return project(w, x, y, rows);
    assert(w.bits == 8);
    for (; rows--; x += w.K, y += w.N) for (unsigned i = 0; i < w.N; ++i) {
        float v = w.d_bias ? w.d_bias[i] : 0;
        for (unsigned j = 0; j < w.K; ++j)
            v += (reinterpret_cast<const uint8_t*>(w.d_w)[i*w.K+j] - 128) / 64.f * x[j];
        y[i] = v;
    }
}
#undef run_linear
#define run_linear(e,w,x,y,rows,...) project_any(w,x,y,rows)
"""


def reference(rank, world, pos, token):
    def norm(x, name):
        return rms(x, w[p+name+"_layernorm.weight"], 1e-5)
    x = w["model.embed_tokens.weight"][token]
    inp = norm(x, "input")
    result = []
    for name in "qkv":
        mat = w[a+name+"_proj.weight"]
        start = rank*len(mat)//world
        v = [t+b for t,b in zip(linear(inp, mat[start:start+32]), w[a+name+"_proj.bias"][start:])]
        if name != "v":
            for i in range(0, 16, 2):
                angle = pos / 10000**(i/16)
                c, s = math.cos(angle), math.sin(angle)
                v[i], v[i+1] = v[i]*c-v[i+1]*s, v[i]*s+v[i+1]*c
            if reordered:
                v[:16] = v[:16:2] + v[1:16:2]
        result.extend(v)
    attn = linear([(i%8-3)/8 for i in range(128)], w[a+"o_proj.weight"])
    x = [u+v for u,v in zip(x, norm(attn, "post_self_attn"))]
    z = linear(norm(x, "post_attention"), gu)
    out = linear([g*u/(1+math.exp(-g)) for g,u in zip(z, z[74:])], down)
    return result + [u+v for u,v in zip(x, norm(out, "post_mlp"))]


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build(tmp, int8)
    checkpoint(tmp, cfg, w)
    compare(tmp, reference)
    # Older configs can omit the default rotary fraction.
    del cfg["partial_rotary_factor"]
    checkpoint(tmp, cfg, w)
    compare(tmp, reference)
    # Packed rows can't move, so the rotation has to take adjacent channels for Q and K alike.
    pack_q(tmp/"model.safetensors")
    reordered = False
    compare(tmp, reference)
