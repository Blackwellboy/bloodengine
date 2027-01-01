"""DeepSeek V4.1 fills every logit when a caller reads them (temperature, penalties, grammars, log probabilities).
Its two quick heads only find the best token and leave d_logits as it was."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"
engine = (spark / "spark_engine.cu").read_text()
runtime = (spark / "spark_frontier_ds41.cuh").read_text()

# Whoever turns the shared short list off is about to read the logits.
off = re.findall(r"e->cert_head_ready = false;\n( *e->need_all_logits = true;\n)?", engine)
back = re.findall(r"e->cert_head_ready = (?:saved_cert|short_list);\n( *e->need_all_logits = false;\n)?", engine)
assert len(off) == len(back) >= 5 and all(off) and all(back)


def cut(start, end):
    i = runtime.index(start)
    return runtime[i:runtime.index(end, i)]


cpp = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
struct __nv_bfloat16 { uint16_t v; };
struct dim3 { dim3(uint32_t) {} };
enum MatKind { MAT_BF16, MAT_JANG_AFFINE };
struct BeMatrix {
    MatKind kind = MAT_JANG_AFFINE;
    uint32_t N = 64, K = 1024, bits = 6, gs = 64, wpr = 192;
    float *d_bias = nullptr, *d_signs = nullptr;
    void *d_w = nullptr, *d_s = nullptr, *d_b = nullptr;
};
struct be_engine {
    bool tie_embeddings = false, lm_head_sharded_b16 = false, cert_head_ready = false;
    bool need_all_logits = false, exact_prefill_parity = false;
    float output_mult = 1.f;
    BeMatrix embed_tokens, lm_head;
    void* roce = nullptr;
    int stream = 0, cur_launches = 0;
    int32_t* d_argmax = nullptr;
    uint64_t* d_argmax_pairs = nullptr;
};
static int full_calls, quick_calls;
static void run_lm_head_argmax(be_engine*, const float*, uint32_t) { ++full_calls; }
template <class... A> bool check_roce_rc(A...) { return true; }
template <class... A> int be_roce_argmax_allgather_u64(A...) { return 0; }
namespace bloodengine::spark::ds41 {
template <int> void k_ds41_affine6_g64_lmhead_argmax_p1() {}
inline void k_ds41_lmhead_blk_reduce() {}
}
namespace bloodengine::spark::ds41_rt {
inline bool ds41_pdl_enabled() { return true; }
template <class... A> void ds41_rt_pdl(A...) { ++quick_calls; }
}
struct Head {
    bool on = false;
    bool ready() const { return on; }
    template <class... A> int run_argmax(A...) { ++quick_calls; return 0; }
};
struct Model {
    Head proxy2_head;
    uint32_t tp_rank = 0, tp_ws = 1;
    float* d_aff6_blk_v = nullptr;
    int32_t* d_aff6_blk_id = nullptr;
    size_t aff6_blk_cap = 1024;
    bool compute_logits = true;
    uint32_t key(be_engine* e) {
""" + cut("            const uint32_t lg_key = ", "            const Ds41GraphKey gkey{") + r"""
        return lg_key;
    }
""" + cut("    void run_lm_head_argmax(be_engine* e,", "    bool ensure_strata_host_top_ids(") + r"""
};
int main() {
    float x[1024]{};
    int32_t ids[1]{};
    for (bool proxy : {true, false}) for (uint32_t W : {1u, 8u, 16u}) {
        be_engine e;
        Model m;
        m.proxy2_head.on = proxy;
        m.d_aff6_blk_v = x;
        m.d_aff6_blk_id = ids;
        full_calls = quick_calls = 0;
        m.run_lm_head_argmax(&e, x, W);
        assert(full_calls == 0 && quick_calls > 0);
        const uint32_t quick_key = m.key(&e);
        e.need_all_logits = true;
        quick_calls = 0;
        m.run_lm_head_argmax(&e, x, W);
        assert(full_calls == 1 && quick_calls == 0);
        // A step recorded with a quick head must not be replayed for a caller that reads the logits.
        assert(m.key(&e) != quick_key);
    }
}
"""
with TemporaryDirectory() as tmp:
    (Path(tmp) / "head.cpp").write_text(cpp)
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", f"{tmp}/head.cpp", "-o", f"{tmp}/head"], check=True)
    subprocess.run([f"{tmp}/head"], check=True)
