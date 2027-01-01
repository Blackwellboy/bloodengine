"""Qwen4's NVFP4 files: packed weights under their original names, and experts stacked in one tensor."""
import json
import math
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, shard

spark = Path(__file__).resolve().parents[1] / "spark"
common = (spark / "spark_frontier_common.cuh").read_text()
moe = (spark / "spark_moe_3d.cuh").read_text()
qwen4 = (spark / "spark_qwen4.cuh").read_text()
loader = (spark / "spark_frontier_qwen4.cuh").read_text()


def cut(text, start, end):
    at = text.index(start)
    return text[at:text.index(end, at) + len(end)]


helper = "static bool load_moe3d_nvfp4_experts("
extra = (r"""
namespace bloodengine::spark::moe3d {
enum { MOE3D_NVFP4 = 4 };
struct Moe3DProj {
    uint32_t kind, E, N, K, bits, gs, wpr;
    const void *d_w, *d_s, *d_b;
    uint32_t row_offset, stride_n;
};
}
using bloodengine::spark::moe3d::Moe3DProj;
""" + cut(common, helper, "\n}\n")
    + cut(loader, "static inline bool q4_has_stacked_experts(", "\n}\n")
    + "#include <limits>\n" + cut(qwen4, "inline float host_fp8_e4m3_to_f32(", "\n}\n"))

INSPECT = r"""
    TensorStore ts;
    assert(ts.scan_safetensors_dir(argv[1]));
    uint64_t total = 0;
    auto same = [](const void* a, const void* b, size_t n) { assert(!memcmp(a, b, n)); };
    for (uint32_t x = 0; x < 3; ++x) {
        BeMatrix a{}, b{};
        const std::string tail = std::to_string(x) + ".gate_proj";
        assert(load_matrix(ts, "new.experts." + tail, 6, 64, 0, 0, 1, 0, a, total, false));
        assert(load_matrix(ts, "old.experts." + tail, 6, 64, 0, 0, 1, 0, b, total, false));
        assert(a.kind == MAT_FP4_MICRO && b.kind == MAT_FP4_MICRO && a.bits == 1 && b.bits == 1);
        assert(a.global_mult == 0.25f * (x + 1) && b.global_mult == a.global_mult);
        same(a.d_w, b.d_w, 6*32);
        same(a.d_s, b.d_s, 6*4);
    }
    // All experts, then one rank's experts, rows or columns.
    const uint32_t parts[][6] = {{0,3,0,6,0,64}, {1,2,0,6,0,64}, {0,3,3,3,0,64}, {0,3,0,6,32,32}};
    for (const auto& p : parts) {
        Moe3DProj a{}, b{};
        assert(load_moe3d_nvfp4_experts(ts, "new.experts", "gate_proj", p[0], p[1], 6, p[2], p[3], 64, p[4], p[5], a, total));
        assert(load_moe3d_nvfp4_experts(ts, "old.experts", "gate_proj", p[0], p[1], 6, p[2], p[3], 64, p[4], p[5], b, total));
        same(a.d_w, b.d_w, p[1]*p[3]*p[5]/2);
        same(a.d_s, b.d_s, p[1]*p[3]*p[5]/16);
        for (uint32_t x = 0; x < p[1]; ++x) {
            assert(static_cast<const float*>(a.d_b)[x] == 0.25f * (p[0] + x + 1));
            assert(static_cast<const float*>(b.d_b)[x] == 0.25f * (p[0] + x + 1));
        }
    }
    // A plain 8-bit float weight isn't NVFP4.
    Moe3DProj none{};
    assert(!load_moe3d_nvfp4_experts(ts, "plain.experts", "gate_proj", 0, 1, 6, 0, 6, 64, 0, 64, none, total));
    // The same names with INT4, INT8 or MXFP4 inside aren't NVFP4 either: load_matrix reads those.
    for (const char* kind : {"int4", "int8", "mxfp4"}) {
        const std::string top = std::string(kind) + ".experts";
        assert(!load_moe3d_nvfp4_experts(ts, top, "gate_proj", 0, 1, 6, 0, 6, 64, 0, 64, none, total));
        BeMatrix m{};
        assert(load_matrix(ts, top + ".0.gate_proj", 6, 64, 0, 0, 1, 0, m, total, false));
        assert(kind[0] == 'm' ? m.kind == MAT_FP4_MICRO && m.bits == 0 : m.kind == MAT_JANG_AFFINE);
    }
    // Packed NVFP4 whose scales are marked as plain bytes stays NVFP4.
    assert(load_moe3d_nvfp4_experts(ts, "bytes.experts", "gate_proj", 0, 1, 6, 0, 6, 64, 0, 64, none, total));
    // Stacked experts, with and without ".weight", but only dense and with the right shape.
    assert(q4_has_stacked_experts(ts, "stack.experts", 3, 6, 64) && q4_has_stacked_experts(ts, "bare.experts", 3, 6, 64));
    assert(!q4_has_stacked_experts(ts, "stack.experts", 3, 12, 64) && !q4_has_stacked_experts(ts, "new.experts", 3, 6, 64));
    // Gate rows, then up rows.
    for (uint32_t x = 0; x < 3; ++x) {
        BeMatrix gate{}, up{}, down{};
        assert(load_matrix(ts, "stack.experts.gate_up_proj", 6, 64, 0, 0, 1, 0, gate, total, false, x*12));
        assert(load_matrix(ts, "stack.experts.gate_up_proj", 6, 64, 0, 0, 1, 0, up, total, false, x*12+6));
        assert(load_matrix(ts, "stack.experts.down_proj", 64, 6, 0, 0, 1, 0, down, total, false, x*64));
        const float* g = static_cast<const float*>(gate.d_w);
        const float* u = static_cast<const float*>(up.d_w);
        const float* d = static_cast<const float*>(down.d_w);
        assert(g[0] == x*12*64 && g[6*64-1] == (x*12+6)*64-1);
        assert(u[0] == (x*12+6)*64 && u[6*64-1] == (x*12+12)*64-1);
        assert(d[0] == x*64*6 && d[64*6-1] == (x+1)*64*6-1);
    }
    for (int v = 0; v < 256; ++v) printf("%.9g\n", host_fp8_e4m3_to_f32(v));
"""


def write(path):
    header, data = {}, bytearray()

    def put(name, dtype, shape, raw):
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)

    for x in range(3):
        w = bytes((x*50 + i) % 251 for i in range(6*32))
        s = bytes((x*9 + i) % 119 + 1 for i in range(6*4))
        for top, name in (("new", ".weight"), ("old", ".weight_packed")):
            p = f"{top}.experts.{x}.gate_proj"
            put(p+name, "U8", [6, 32], w)
            put(p+".weight_scale", "F8_E4M3", [6, 4], s)
        put(f"new.experts.{x}.gate_proj.weight_scale_2", "F32", [], struct.pack("<f", 0.25*(x+1)))
        put(f"old.experts.{x}.gate_proj.weight_global_scale", "F32", [1], struct.pack("<f", 4/(x+1)))
    put("plain.experts.0.gate_proj.weight", "F8_E4M3", [6, 64], bytes(6*64))
    put("plain.experts.0.gate_proj.weight_scale", "F32", [1], struct.pack("<f", 1))
    for kind, dtype, wide, scales in (("int4", "I32", 8, 1), ("int8", "I32", 16, 1), ("mxfp4", "U8", 32, 2)):
        p = f"{kind}.experts.0.gate_proj"
        size = {"I32": 4, "U8": 1}[dtype]
        put(p+".weight_packed", dtype, [6, wide], bytes(6*wide*size))
        put(p+".weight_scale", "U8" if kind == "mxfp4" else "F32", [6, scales], bytes(6*scales*(1 if kind == "mxfp4" else 4)))
    put("bytes.experts.0.gate_proj.weight_packed", "U8", [6, 32], bytes(6*32))
    put("bytes.experts.0.gate_proj.weight_scale", "U8", [6, 4], bytes(6*4))
    put("bytes.experts.0.gate_proj.weight_global_scale", "F32", [1], struct.pack("<f", 4))
    for name, shape in (("gate_up_proj", [3, 12, 64]), ("down_proj", [3, 64, 6])):
        n = math.prod(shape)
        for full in f"stack.experts.{name}.weight", f"bare.experts.{name}":
            put(full, "F32", shape, struct.pack(f"<{n}f", *range(n)))
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


def fp8(v):
    e, m = v >> 3 & 15, v & 7
    x = math.ldexp(8+m, e-10) if e else math.ldexp(m, -9)
    return math.copysign(x, -1 if v & 128 else 1)


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    cfg, weights = dense()
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model-00001.safetensors", weights)
    write(tmp / "model-00002.safetensors")
    build_loader(tmp, INSPECT, extra=extra)
    out = subprocess.run([tmp / "loader", tmp], check=True, capture_output=True, text=True).stdout
    values = [float(v) for v in out.split()[-256:]]
    for v, got in enumerate(values):
        assert math.isnan(got) if v & 127 == 127 else got == fp8(v), (v, got)
