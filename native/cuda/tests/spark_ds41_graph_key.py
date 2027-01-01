"""DeepSeek V4.1 records a step again when a growing chat needs more blocks for its key search.
Only the FP4 search is shared between blocks, so with BF16 keys the recorded step stays valid."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"
kernels = (spark / "spark_ds41.cuh").read_text()
runtime = (spark / "spark_frontier_ds41.cuh").read_text()


def cut(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


cpp = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <set>
namespace bloodengine::spark::ds41 {
constexpr int kIndexTopK = 512, kCandidateThreshold = 16384;
struct Ds41GraphStepMeta { int start_pos, kv_c_len[4], l20_use_cands; };
""" + cut(kernels, "inline int ds41_index_splits(", "/* Joins the num_splits") + r"""
}
struct Model {
    struct { void* d_ik_bf16 = nullptr; void* d_ik_fp4 = nullptr; } kv_pools[4];
    float* d_split_o = nullptr;
    uint32_t splitk_m_cap = 8;
""" + cut(runtime, "    static bool split_index_on()", "    bool ensure_splitk_scratch(") + r"""
};
int main() {
    float room;
    for (bool bf16 : {false, true}) {
        Model m;
        m.d_split_o = &room;
        for (auto& p : m.kv_pools) (bf16 ? p.d_ik_bf16 : p.d_ik_fp4) = &room;
        for (uint32_t M : {1u, 4u, 8u}) {
            std::set<uint32_t> below, above;
            for (int n = 1; n <= 300000; n += 97) {
                const bool cands = n > 16384;
                (cands ? above : below).insert(m.index_graph_key(M, {n, {n / 2, n / 2, n / 2, n}, cands}));
            }
            // The Layer-20 pre-filter is shared in both modes, so passing its threshold always records anew.
            for (auto k : above) assert(!below.count(k));
            if (bf16) assert(below.size() == 1 && above.size() == 1);
            else assert(below.size() > 1 && above.size() > 1);
        }
        assert(m.index_graph_key(16, {0, {9000, 9000, 9000, 18000}, 0}) == m.index_graph_key(16, {0, {9, 9, 9, 18}, 0}));
    }
}
"""
with TemporaryDirectory() as tmp:
    (Path(tmp) / "key.cpp").write_text(cpp)
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", f"{tmp}/key.cpp", "-o", f"{tmp}/key"], check=True)
    subprocess.run([f"{tmp}/key"], check=True)
