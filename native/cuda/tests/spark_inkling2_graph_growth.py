"""A longer Inkling-2 prompt must drop recorded steps before it frees their work buffers (CPU)."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"
source = (spark / "spark_frontier_inkling2.cuh").read_text()


def part(start, end):
    i = source.index(start)
    return source[i:source.index(end, i)]


graphs = part("    void destroy_graphs() {", "    bool ensure_scratch(")
scratch = part("    bool ensure_scratch(", "    bool load_mtp_drafter(")

CHECK = r"""
#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <set>
namespace bloodengine::spark::inkling2 { constexpr unsigned kInk2MaxResSrc = 4; }
using cudaGraph_t = int*;
using cudaGraphExec_t = std::set<void*>*;  // a recorded step: the buffers it reads
constexpr int cudaSuccess = 0;
std::set<cudaGraphExec_t> recorded;
int allocations_left = 1 << 30;
void cudaFree(void* p) {
    for (auto* g : recorded) assert(!g->count(p) && "a recorded step still uses this buffer");
    free(p);
}
template<class T> int cudaMalloc(T** p, size_t n) {
    *p = allocations_left-- > 0 ? static_cast<T*>(malloc(n)) : nullptr;
    return *p ? cudaSuccess : 2;
}
void cudaGraphExecDestroy(cudaGraphExec_t g) { recorded.erase(g); delete g; }
void cudaGraphDestroy(cudaGraph_t) {}

struct Runtime {
    static constexpr uint32_t kMaxGraphM = 16u, kMaxTaps = 4u;
    uint32_t scratch_m_cap = 0, dim = 8, H_q = 2, H_kv = 1, HD = 4, gate_rank = 2, qgrs_N = 3,
             d_rel = 2, sconv_k = 4, n_experts = 4;
    bool mtp_loaded = true;
    cudaGraph_t graphs[17][3]{}, mtp_graphs[8][2]{};
    cudaGraphExec_t graph_execs[17][3]{}, mtp_graph_execs[8][2]{};
    bool graph_ready[17][3]{}, mtp_graph_ready[8][2]{};
    uint32_t graph_hits[17][3]{}, mtp_graph_hits[8][2]{};
    const int32_t* graph_ids_ptr[17][3]{};
    float *d_blk[4]{}, *d_msg_src[4]{}, *d_partial{}, *d_cur{}, *d_prelude_part{}, *d_loop_ref{}, *d_xq{}, *d_xk{},
          *d_xv{}, *d_msg_q{}, *d_msg_k{}, *d_msg_v{}, *d_ctrl_cat{}, *d_ctrl_h{}, *d_ctrl_tmp{}, *d_ctrl_g{},
          *d_ctrl_f{}, *d_qgrs{}, *d_q_ready{}, *d_r_ready{}, *d_k_raw{}, *d_v_raw{}, *d_k_conv{}, *d_v_conv{},
          *d_dyn_k{}, *d_dyn_v{}, *d_attn_partial{}, *d_attn_o{}, *d_wo_out{}, *d_moe_logits{}, *d_moe_out{},
          *d_tap_buf{}, *d_mtp_ctx_x{}, *d_mtp_ctx_k{}, *d_mtp_ctx_v{};
""" + graphs + scratch + r"""
    void record() {
        graph_execs[1][2] = new std::set<void*>{d_partial, d_cur, d_moe_out};
        mtp_graph_execs[3][1] = new std::set<void*>{d_mtp_ctx_x, d_tap_buf};
        for (auto* g : {graph_execs[1][2], mtp_graph_execs[3][1]}) recorded.insert(g);
        graph_ready[1][2] = mtp_graph_ready[3][1] = true;
        graph_hits[1][2] = mtp_graph_hits[3][1] = 1;
    }
};

int main() {
    Runtime r;
    assert(r.ensure_scratch(1) && r.scratch_m_cap == 16);
    r.record();
    assert(r.ensure_scratch(16) && r.graph_ready[1][2] && r.mtp_graph_ready[3][1]);  // nothing grows
    assert(r.ensure_scratch(40) && r.scratch_m_cap == 40);
    assert(!r.graph_ready[1][2] && !r.graph_hits[1][2] && !r.mtp_graph_ready[3][1] && recorded.empty());
    r.record();
    assert(r.ensure_scratch(17) && r.graph_ready[1][2]);  // a shorter prompt keeps them

    // Out of memory halfway: the next shorter prompt must not run on buffers that are gone.
    allocations_left = 5;
    assert(!r.ensure_scratch(400));
    allocations_left = 1 << 30;
    assert(r.ensure_scratch(16) && r.d_partial && r.d_moe_out && r.d_mtp_ctx_v);
}
"""

with TemporaryDirectory() as directory:
    exe = Path(directory) / "growth"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Werror", "-fsanitize=address", "-fno-sanitize-recover=all",
                    "-x", "c++", "-", "-o", exe], input=CHECK, text=True, check=True)
    subprocess.run([exe], check=True, env={"ASAN_OPTIONS": "detect_leaks=0"})
