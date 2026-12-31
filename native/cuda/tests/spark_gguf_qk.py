"""Compare Spark's loaded GGUF Q/K/V rows with a tiny safetensors model on CPU."""
import json
from math import prod
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader


# Bytes per 256 input values, including the block metadata. No dequantization.
PACKED = {2: 144, 3: 160, 6: 176, 7: 192, 8: 272, 9: 288, 10: 84, 11: 110,
          12: 144, 13: 176, 14: 210, 15: 292, 16: 66, 17: 74, 18: 98, 19: 50,
          20: 144, 21: 110, 22: 82, 23: 136, 29: 56, 34: 54, 35: 66, 39: 136,
          40: 144, 41: 36, 42: 72, 142: 68, 143: 56}


def string(s):
    return pack("<Q", len(s)) + s.encode()


def check(tmp, arch="llama", paired=True, paired_bias=True, kind=0, kv=2, h=256,
          inter=316, worlds=(1, 2, 4), bias=True):
    hd, q = 32, 8
    cfg = dict(model_type="llama", vocab_size=137, hidden_size=h, intermediate_size=inter,
               num_hidden_layers=1, num_attention_heads=q, num_key_value_heads=kv,
               head_dim=hd, tie_word_embeddings=True)
    (tmp / "config.json").write_text(json.dumps(cfg))
    fields = {"block_count": 1, "embedding_length": h, "feed_forward_length": inter,
              "attention.head_count": q, "attention.head_count_kv": kv, "attention.key_length": hd}
    meta = string("general.architecture") + pack("<I", 8) + string(arch)
    meta += b"".join(string(arch + "." + k) + pack("<II", 4, v) for k, v in fields.items())
    index, gg, st, data = {}, [], bytearray(), bytearray()

    def put(name, key, shape, dtype=0, rows=None, permute=False):
        original = b"".join(rows) if rows else bytes(prod(shape) * 4)
        if kind not in PACKED:
            index[name] = dict(shape=shape, dtype={0: "F32", 1: "F16", 30: "BF16"}[dtype],
                               data_offsets=[len(st), len(st) + len(original)])
            st.extend(original)
        gg.append(string(key) + pack("<I" + "Q"*len(shape) + "IQ", len(shape),
                                     *reversed(shape), dtype, len(data)))
        if permute:
            for base in range(0, len(rows), hd):
                for a, b in zip(rows[base:base+hd//2], rows[base+hd//2:base+hd]):
                    data.extend(a + b)
        else:
            data.extend(original)
        data.extend(bytes(-len(data) % 32))

    put("model.embed_tokens.weight", "token_embd.weight", [137, h])
    put("model.norm.weight", "output_norm.weight", [h])
    for name, key, shape in (("input_layernorm", "attn_norm", [h]),
                             ("post_attention_layernorm", "ffn_norm", [h]),
                             ("self_attn.o_proj", "attn_output", [h, q*hd]),
                             ("mlp.gate_proj", "ffn_gate", [inter, h]),
                             ("mlp.up_proj", "ffn_up", [inter, h]),
                             ("mlp.down_proj", "ffn_down", [h, inter])):
        put("model.layers.0." + name + ".weight", "blk.0." + key + ".weight", shape)
    expected = []
    for i, heads in enumerate((q, kv, kv)):
        n = heads * hd
        name = "model.layers.0.self_attn." + "qkv"[i] + "_proj"
        key = "blk.0.attn_" + "qkv"[i]
        values = [r - 128 + 32*i for r in range(n)]
        bias_type = 0 if kind in PACKED else kind
        scalars = [{0: pack("<f", x), 1: pack("<e", x), 30: pack("<f", x)[2:]}[bias_type]
                   for x in values]
        if kind in PACKED:
            rows = [bytes((x + c) % 256 for c in range(PACKED[kind])) for x in values]
        else:
            rows = [x * h for x in scalars]
        put(name + ".weight", key + ".weight", [n, h], kind, rows, paired and i < 2)
        if bias:
            put(name + ".bias", key + ".bias", [n], bias_type, scalars, paired and paired_bias and i < 2)
        expected.append((heads, rows, [pack("<f", x) for x in values] if bias else []))

    path = tmp / "tiny.gguf"
    header = pack("<4sIQQ", b"GGUF", 3, len(gg), len(fields)+1) + meta + b"".join(gg)
    path.write_bytes(header + bytes(-len(header) % 32) + data)
    if st:
        text = json.dumps(index).encode()
        text += b" " * (-len(text) % 8)
        (tmp / "model.safetensors").write_bytes(pack("<Q", len(text)) + text + st)

    for world in worlds:
        for rank in range(world):
            def read(model):
                return subprocess.check_output([tmp / "loader", model, str(world), str(rank)])
            ref = bytearray()
            for heads, rows, offsets in expected:
                parts = min(heads, world)
                size = hd * heads // parts
                start = rank * parts // world * size
                ref.extend(b"".join(rows[start:start+size] + offsets[start:start+size]))
            if st:
                assert read(tmp) == ref
            got = read(path)
            assert got == ref, (arch, kind, world, rank, "first different byte",
                                next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), "size"))


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, """
    auto& l = e->layers[0];
    for (auto* w : {&l.q_proj, &l.k_proj, &l.v_proj}) {
        fwrite(w->d_w, 1, w->bytes, stdout);
        if (w->d_bias) fwrite(w->d_bias, sizeof(float), w->N, stdout);
    }
    """, setup="""
    opts.tp_world_size = atoi(argv[2]);
    opts.tp_rank = atoi(argv[3]);
    opts.use_direct_io = opts.tp_rank == 0;
    """)
    check(tmp, bias=False)
    check(tmp)
    check(tmp, h=137, inter=317, worlds=(1,))
    check(tmp, kind=1, kv=4)
    check(tmp, kind=30)
    for kind in PACKED:
        check(tmp, kind=kind)
    for arch in ("granite", "granitemoe", "granite_swa", "mistral3", "smollm3", "nanbeige",
                 "arcee", "llama-embed", "deepseek", "chameleon", "deci", "llada", "cogvlm",
                 "eagle3", "granitehybrid", "nemotron_h", "nemotron_h_moe"):
        check(tmp, arch, worlds=(1,))
    for arch in ("minicpm", "olmo", "internlm2", "baichuan", "xverse", "bailingmoe", "arctic"):
        check(tmp, arch, paired_bias=False, worlds=(1,))
    for arch in ("qwen2", "qwen3", "gemma2", "phi3", "llama4", "apertus", "olmo2", "unknown"):
        check(tmp, arch, paired=False, worlds=(1,))
