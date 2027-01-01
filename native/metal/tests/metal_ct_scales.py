"""Compressed-Tensors integer weights on the Mac loader, compared with the formulas of
spark_ct_scales.py. Runs on any machine: the loader's own code is compiled as C++ with
plain memory in place of Metal buffers."""
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "native/cuda/tests"))
from spark_ct_scales import scale, tensors, value, zero  # noqa: E402

N, K, SKIP = 48, 512, 5

source = (ROOT / "native/metal/metal_engine.mm").read_text()
packed = source[source.index("    /* Compressed-Tensors integer scales and zero points"):source.index("    /* 3. GPTQ-Int4 & AWQ-Int4")]
plain = source[source.index('    if (tw.dtype == "I8" && ts.count(pref + ".weight_scale"))'):source.index("    /* 3c. Compressed-Tensors MXFP8")]
body = packed + '    const auto& tw = ts.at(pref + ".weight");\n' + plain
body = re.sub(r"\[dev newBufferWithLength:(.*?) options:MTLResourceStorageModeShared\]", r"std::vector<uint8_t>(\1)", body)
body = re.sub(r"\[out\.(\w) contents\]", r"out.\1.data()", body)

PROGRAM = r"""
#include "be_ct_scales.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
struct TensorInfo { std::string file, dtype; std::vector<uint64_t> shape; uint64_t off = 0, len = 0; };
static bool g_mtl_refused = false;
struct Fds { bool read_at(const std::string& path, uint64_t off, void* dst, size_t len) {
    FILE* f = fopen(path.c_str(), "rb");
    bool ok = f && !fseek(f, long(off), SEEK_SET) && fread(dst, 1, len, f) == len;
    if (f) fclose(f);
    return ok;
} } g_mtl_fds;
struct Matrix { std::vector<uint8_t> w, s, b, b_eff; uint32_t kind = 0, wpr = 0, bits = 0, gs = 0; };
static float mtl_elem_to_f32(const uint8_t* raw, const std::string&, size_t i) { float v; memcpy(&v, raw + i*4, 4); return v; }
static uint16_t mtl_f32_to_bf16(float v) { uint32_t u; memcpy(&u, &v, 4); u += 0x7FFF + ((u >> 16) & 1); return u >> 16; }
static float wide(uint16_t b) { uint32_t u = uint32_t(b) << 16; float v; memcpy(&v, &u, 4); return v; }
template <class... A> std::vector<uint8_t> mtl_build_beff_bf16(A&&...) { return {}; }
static bool load(const std::map<std::string, TensorInfo>& ts, const std::string& pref, uint32_t N, uint32_t K,
                 uint32_t sub_r0, Matrix& out, uint64_t& tot) {
    const int dev = 0; (void)dev;
    auto attach_bias = [] {};
BODY
    return false;
}
int main(int argc, char** argv) {
    std::map<std::string, TensorInfo> ts;
    uint32_t bits = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]), skip = atoi(argv[4]);
    for (int i = 5; i < argc; i += 4) {
        TensorInfo t{argv[i+1], argv[i+2], {}, 0, strtoull(argv[i+3], nullptr, 10)};
        for (char* p = argv[i+3] + strcspn(argv[i+3], ","); *p; ) t.shape.push_back(strtoull(p + 1, &p, 10));
        ts["m" + std::string(argv[i])] = t;
    }
    Matrix m;
    uint64_t tot = 0;
    if (!load(ts, "m", N - skip, K, skip, m, tot)) return g_mtl_refused ? 3 : 5;
    if (m.bits != bits || !m.gs || m.gs > 128 || K % m.gs) return 4;
    for (uint32_t r = 0; r < N - skip; ++r) for (uint32_t k = 0; k < K; ++k) {
        uint64_t pair = 0;
        size_t bit = size_t(k)*bits, at = (size_t(r)*m.wpr + bit/32)*4, i = (size_t(r)*K + k)/m.gs;
        memcpy(&pair, m.w.data() + at, std::min<size_t>(8, m.w.size() - at));
        uint16_t s, b;
        memcpy(&s, m.s.data() + i*2, 2); memcpy(&b, m.b.data() + i*2, 2);
        printf("%g\n", ((pair >> (bit%32)) & ((1u << bits) - 1)) * wide(s) + wide(b));
    }
}
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "ct.cpp").write_text(PROGRAM.replace("BODY", body))
    subprocess.run(["c++", "-std=c++17", "-Wall", "-I" + str(ROOT / "native/common"), tmp / "ct.cpp", "-o", tmp / "ct"], check=True)

    def run(bits, group, zp, is_packed, order=None, K=K):
        args = [bits, N, K, SKIP]
        for key, (dtype, shape, values) in tensors(N, K, bits, group, zp, is_packed, order).items():
            raw = struct.pack(f"<{len(values)}" + dict(F32="f", I32="i", I8="b")[dtype], *values)
            (tmp / key).write_bytes(raw)
            args += ["." + key, tmp / key, dtype, ",".join(map(str, [len(raw), *shape]))]
        return subprocess.run([tmp / "ct", *map(str, args)], capture_output=True, text=True)

    bad, cases = [], []
    for is_packed, widths in ((True, (4, 8, 2, 3, 6)), (False, (8,))):
        for bits in widths:
            for group in (-1, 0, 32, 64, 128, 256) if bits in (4, 8) else (0, 32):
                cases += [(bits, group, zp, is_packed, K) for zp in ((None, "i8", "i32") if is_packed else (None, "i8"))]
    # Rows that end in a short group.
    cases += [(bits, group, zp, True, k) for k, group in ((240, 128), (176, 64), (4000, 128))
              for bits in (4, 8) for zp in (None, "i8", "i32")]
    for bits, group, zp, is_packed, k in cases:
        p = run(bits, group, zp, is_packed, K=k)
        got = [float(x) for x in p.stdout.split()]
        want = []
        for r in range(SKIP, N):
            sr = 0 if group < 0 else r
            for c in range(k):
                g = c // group if group > 0 else 0
                want.append((value(r, c, bits) - (zero(sr, g, bits) if zp else 0)) * scale(sr, g))
        # The bias is rounded to BF16, so allow 1/256 of it.
        far = [i for i, (a, b) in enumerate(zip(got, want)) if abs(a - b) > (1 << bits)]
        if p.returncode or len(got) != len(want) or far:
            bad.append((bits, group, zp, is_packed, k, p.returncode, len(far)))
    p = run(4, 32, None, True, [k % 16 for k in range(K)])
    if p.returncode != 3 or "reordered by activation" not in p.stderr:
        bad.append(("order", p.returncode, p.stderr))
    for line in bad:
        print(line)
    print(f"{len(bad)} wrong")
    assert not bad
