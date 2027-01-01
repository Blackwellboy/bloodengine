"""Compressed-Tensors integer weights: scales per tensor, row or group, symmetric or not.

CPU only. Every weight the loader keeps is compared with (value - zero point) * scale,
worked out from the formulas below, on one Spark and on two and four.
"""
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader

H, INTER = 512, 64


def scale(n, g):
    return 1 + (n * 7 + g * 3) % 100


def value(n, k, bits):
    return (n * 3 + k * 11) % (1 << bits) - (1 << bits - 1)


def zero(n, g, bits):
    return (n * 5 + g) % (1 << bits) - (1 << bits - 1)


def pack(rows, bits):
    """Dense little-endian int32 packing of value + offset along each row."""
    out = []
    for row in rows:
        total = 0
        for i, v in enumerate(row):
            total |= v + (1 << bits - 1) << i * bits
        words = (len(row) * bits + 31) // 32
        out += struct.unpack(f"<{words}i", total.to_bytes(words * 4, "little"))
    return out


def tensors(n, k, bits, group, zp, packed, order=None):
    """group: 0 is one scale per row, -1 one for the tensor. zp: None, 'i8' or 'i32'."""
    cols = -(-k // group) if group > 0 else 1
    rows = 1 if group < 0 else n
    q = [[value(r, c, bits) for c in range(k)] for r in range(n)]
    out = {"weight_scale": ("F32", [1] if group < 0 else [n, cols],
                            [scale(r, g) for r in range(rows) for g in range(cols)])}
    if packed:
        out["weight_packed"] = ("I32", [n, k * bits // 32], pack(q, bits))
    else:
        out["weight"] = ("I8", [n, k], [v for row in q for v in row])
    if zp:
        z = [[zero(r, g, bits) for g in range(cols)] for r in range(rows)]
        if zp == "i32":
            turned = pack(list(zip(*z)), bits)
            words = (rows * bits + 31) // 32
            out["weight_zero_point"] = ("I32", [words, cols], [turned[g * words + w] for w in range(words) for g in range(cols)])
        else:
            out["weight_zero_point"] = ("I8", out["weight_scale"][1], [v for row in z for v in row])
    if order:
        out["weight_g_idx"] = ("I32", [k], order)
    return out


def model(tmp, *fmt, inter=0, **more):
    """inter: pack only down_proj, with rows of that many weights."""
    INTER = inter or globals()["INTER"]
    cfg = dict(model_type="llama", vocab_size=137, hidden_size=H, intermediate_size=INTER, num_hidden_layers=1,
               num_attention_heads=4, head_dim=H // 4, num_key_value_heads=4, tie_word_embeddings=True)
    (tmp / "config.json").write_text(json.dumps(cfg))
    header, data = {}, bytearray()

    def put(key, shape, dtype="F32", values=None):
        count = 1
        for d in shape:
            count *= d
        start = len(data)
        data.extend(struct.pack(f"<{count}" + dict(F32="f", I32="i", I8="b")[dtype], *(values or [1] * count)))
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

    put("model.embed_tokens.weight", [137, H])
    put("model.norm.weight", [H])
    p = "model.layers.0."
    for name in ("input_layernorm", "post_attention_layernorm"):
        put(p + name + ".weight", [H])
    for name in "qkv":
        put(p + f"self_attn.{name}_proj.weight", [H, H])
    put(p + "mlp.up_proj.weight", [INTER, H])
    names = (("mlp.gate_proj", INTER, H), ("self_attn.o_proj", H, H), ("mlp.down_proj", H, INTER))
    for name, n, k in names[:2] if inter else names[2:]:
        put(p + name + ".weight", [n, k])
    for name, n, k in names[2:] if inter else names[:2]:
        for key, (dtype, shape, values) in tensors(n, k, *fmt, **more).items():
            put(p + name + "." + key, shape, dtype, values)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    (tmp / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)


CHECK = r"""
static void check(const BeMatrix& w, uint32_t r0, uint32_t c0) {
    const int bits = atoi(getenv("BITS")), group = atoi(getenv("GROUP")), zp = atoi(getenv("ZP"));
    assert(w.kind == MAT_JANG_AFFINE && int(w.bits) == bits && w.wpr == w.K*w.bits/32 && w.K % w.gs == 0);
    assert(w.gs >= 16 && w.gs <= 128 && !(w.gs & (w.gs-1)));
    for (uint32_t r=0; r<w.N; ++r) for (uint32_t c=0; c<w.K; ++c) {
        const int n = r+r0, k = c+c0, g = group > 0 ? k/group : 0, sn = group < 0 ? 0 : n;
        const int off = 1 << (bits-1), all = 1 << bits;
        const int q = (n*3 + k*11) % all - off, z = zp ? (sn*5 + g) % all - off : 0, sc = 1 + (sn*7 + g*3) % 100;
        uint64_t pair = 0;
        const size_t bit = size_t(c)*bits, word = size_t(r)*w.wpr + bit/32;
        memcpy(&pair, static_cast<const uint32_t*>(w.d_w) + word, bit%32 + bits > 32 ? 8 : 4);
        const size_t i = (size_t(r)*w.K + c) / w.gs;
        assert(int((pair >> (bit%32)) & (all-1)) == q + off);
        assert(float(static_cast<__nv_bfloat16*>(w.d_s)[i]) == sc);
        const float bias = float(static_cast<__nv_bfloat16*>(w.d_b)[i]), want = -float(off+z)*sc;
        if (fabsf(bias-want) > fabsf(want)/256) {
            fprintf(stderr, "row %d column %d: bias %g, expected %g\n", n, k, bias, want);
            abort();
        }
    }
}
"""

INSPECT = r"""
    for (uint32_t ws : {1u,2u,4u}) for (uint32_t rank=0; rank<ws && (ws == 1u || !getenv("SHORT")); ++rank) {
        opts.tp_world_size = ws;
        opts.tp_rank = rank;
        opts.max_seq_len = 137;
        be_engine* local = nullptr;
        int status = be_engine_load(&opts, &local, nullptr);
        assert(status == BE_OK && local);
        const auto& L = local->layers[0];
        if (getenv("SHORT")) {
            check(L.down_proj, 0, 0);
            be_engine_free(local);
            continue;
        }
        check(L.gate_proj, rank*L.gate_proj.N, 0);
        check(L.o_proj, 0, rank*L.o_proj.K);
        be_engine_free(local);
    }
"""


def main():
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp, INSPECT, extra=CHECK)

        def run(*fmt, **more):
            model(tmp, *fmt, **more)
            env = dict(BITS=str(fmt[0]), GROUP=str(fmt[1]), ZP=str(int(fmt[2] is not None)))
            if more.get("inter"):
                env["SHORT"] = "1"
            return subprocess.run([tmp / "loader", tmp, "buffered"], env=env, capture_output=True, text=True)

        bad = []
        for packed, widths in ((True, (4, 8, 2, 3, 6)), (False, (8,))):
            for bits in widths:
                for group in (-1, 0, 32, 64, 128, 256) if bits in (4, 8) else (0, 32):
                    for zp in (None, "i8", "i32") if packed else (None, "i8"):
                        p = run(bits, group, zp, packed)
                        if p.returncode:
                            bad.append((bits, group, zp, packed, p.returncode, p.stderr[-160:]))
        # Rows that end in a short group.
        for k, group in ((240, 128), (176, 64), (4000, 128)):
            for bits in (4, 8):
                for zp in (None, "i8", "i32"):
                    p = run(bits, group, zp, True, inter=k)
                    if p.returncode:
                        bad.append((bits, group, zp, k, p.returncode, p.stderr[-160:]))
        # Groups of 32 with an order that changes nothing, one that wasn't used, and a real one.
        plain = [k // 32 for k in range(H)]
        for order, ok in ((plain, True), ([-1] * H, True), ([k % 16 for k in range(H)], False)):
            p = run(4, 32, None, True, order=order)  # 1: the load itself fails.
            if p.returncode != (0 if ok else 1) or (not ok and "reordered by activation" not in p.stderr):
                bad.append(("order", ok, p.returncode, p.stderr[-160:]))
        for line in bad:
            print(line)
        print(f"{len(bad)} wrong")
        assert not bad


if __name__ == "__main__":
    main()
