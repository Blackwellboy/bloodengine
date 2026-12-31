"""Check on the CPU that every Spark's part of a split output head holds the rows and scales of the whole one."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense

N, K = 256, 128
SIZES = dict(F32=4, F16=2, I32=4, U32=4)

DUMP = r"""
    const BeMatrix& h = e->lm_head;
    const size_t groups = h.gs ? h.K / h.gs : 0;
    size_t w = h.wpr * 4, s = groups * 2, b = s;
    if (h.kind == MAT_JANGT) { w = h.wpr * 4; s = 4; b = 6; }        // three outlier columns
    else if (h.kind == MAT_BLOCK_FP8) { w = h.K; s = 4; b = 0; }
    else if (h.kind == MAT_NF4) b = 0;
    else assert(h.kind == MAT_JANG_AFFINE);
    printf("%u\n", h.N);
    for (uint32_t r = 0; r < h.N; ++r) {
        for (auto part : {std::pair<const void*, size_t>{h.d_w, w}, {h.d_s, s}, {h.d_b, b}})
            for (size_t i = 0; i < part.second; ++i)
                printf("%02x", static_cast<const uint8_t*>(part.first)[r * part.second + i]);
        puts("");
    }
"""

random.seed(3)


def write(path, fmt):
    cfg, weights = dense()
    cfg.update(vocab_size=N, hidden_size=K, tie_word_embeddings=False, num_attention_heads=4, num_key_value_heads=4,
               intermediate_size=128)
    header, data = {}, bytearray()

    def put(name, shape, dtype="F32", raw=None):
        count = 1
        for d in shape:
            count *= d
        if raw is None:
            raw = (struct.pack(f"<{count}f", *(random.uniform(0.5, 2) for _ in range(count))) if dtype == "F32"
                   else random.randbytes(count * SIZES.get(dtype, 1)))
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)

    put("model.embed_tokens.weight", [N, K])
    for name in weights:
        if name != "model.embed_tokens.weight":
            put(name, [K] if "norm" in name else [128, K])
    p = "lm_head."
    if fmt == "jangt":
        put(p + "jt_packed", [N, K * 3 // 64 + 2], "U32")
        put(p + "jt_scale", [N])
        put(p + "jt_su", [K])
        put(p + "jt_ocol", [3], "I32", struct.pack("<3i", 0, 5, 9))
        put(p + "jt_wout", [N, 3], "F16", struct.pack(f"<{3 * N}e", *(random.random() for _ in range(3 * N))))
    elif fmt in ("ao8", "aoi"):
        put(p + "_weight_qdata", [N, K], "I8" if fmt == "aoi" else "F8_E4M3")
        put(p + "_weight_scale", [N, 1])
        if fmt == "aoi":
            put(p + "_weight_zero_point", [N], "I8")
    elif fmt == "nf4":
        put(p + "weight", [N * K // 2, 1], "U8")
        put(p + "weight.absmax", [N * K // 64])
        put(p + "weight.quant_map", [16])
    elif fmt in ("gptq", "awq"):
        put(p + "qweight", [K, N // 8] if fmt == "awq" else [K // 8, N], "I32")
        put(p + "qzeros", [2, N // 8], "I32")
        put(p + "scales", [2, N])
    else:
        put(p + "weight", [N, K], "I8")
        put(p + "weight_scale", [N, 1])
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)
    (path / "config.json").write_text(json.dumps(cfg))


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, DUMP, setup='opts.tp_world_size = atoi(getenv("RANKS")); opts.tp_rank = atoi(getenv("RANK"));')

    def rows(ranks, rank):
        result = subprocess.run([tmp / "loader", tmp], env=dict(os.environ, RANKS=str(ranks), RANK=str(rank)),
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        count, *lines = result.stdout.split()
        assert int(count) == len(lines) == N // ranks
        return lines

    wrong = []
    for fmt in ("jangt", "ao8", "aoi", "nf4", "gptq", "awq", "int8"):
        write(tmp, fmt)
        whole = rows(1, 0)
        assert len(set(whole)) == N
        for ranks in (2, 4):
            for rank in range(ranks):
                # The head is dealt out in blocks of 16 rows.
                if rows(ranks, rank) != [row for i, row in enumerate(whole) if i // 16 % ranks == rank]:
                    wrong.append((fmt, ranks, rank))
    assert not wrong, wrong
