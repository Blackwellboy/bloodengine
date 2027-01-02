"""The pieces of a long reading pass: the engine's own loop header, run on a CPU.

Every row must be covered once and in order, no piece may be 16 rows or fewer unless the pass is, and every row of the
128-row window must come from the piece itself or from the 128-place ring the pieces before it filled."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1] / "spark"
src = (root / "spark_frontier_ds41.cuh").read_text()
start = src.index("for (uint32_t r0 = 0u, pass_rows = M")
head = src[start:src.index("const uint32_t m_pad128", start)]
tail = src[src.index("/* pieces of the pass */") - 40:src.index("/* pieces of the pass */")]
assert "r0 += M;" in tail
assert "attn_rows = (M > ds41_attn_piece_rows() && d_meta_eff == nullptr" in src
code = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
int main() {
    for (uint32_t M : {1u, 16u, 17u, 2047u, 2048u, 2049u, 2064u, 2065u, 4096u, 4112u, 4113u, 8192u})
    for (uint32_t eff_start_pos : {0u, 5u, 8192u}) {
        const uint32_t limit = 2048u, attn_rows = M > limit ? limit : M;
        std::vector<int64_t> ring(128, -1);
        for (uint32_t p = eff_start_pos > 128u ? eff_start_pos - 128u : 0u; p < eff_start_pos; ++p) ring[p & 127u] = p;
        uint32_t next = eff_start_pos; const uint32_t all = M, first = eff_start_pos;
        """ + head + r"""
            assert(eff_start_pos == next);
            assert(M > 16u || all <= 16u);
            assert(M <= limit + 16u);
            for (uint32_t m = 0u; m < M; ++m) {
                const int64_t q = eff_start_pos + m;
                for (int64_t k = std::max<int64_t>(0, q - 127); k <= q; ++k)
                    if (k < eff_start_pos) assert(ring[k & 127] == k);
            }
            for (uint32_t m = M > 128u ? M - 128u : 0u; m < M; ++m) ring[(eff_start_pos + m) & 127u] = eff_start_pos + m;
            next += M;
            r0 += M;
        }
        assert(next == first + all);
    }
    puts("DeepSeek attention pieces: all right");
}
"""
with TemporaryDirectory() as tmp:
    exe = Path(tmp) / "pieces"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-", "-o", exe],
                   input=code, text=True, check=True)
    subprocess.run([exe], check=True)
