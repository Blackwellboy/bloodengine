"""Recorded verify passes keep the address of the drafter's hidden-state buffer, so no reading piece may move it.
With several Sparks, one without memory for it makes all of them go on without the drafter."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

spark = Path(__file__).resolve().parents[1] / "spark"
draft = (spark / "spark_dflash2.cuh").read_text()
engine = (spark / "spark_engine.cu").read_text()
grow = draft[draft.index("    float* ensure_taps("):draft.index("    bool alloc_runtime()")]
load = engine[engine.index("            (void)df2_load(e, mpath, is_gguf, tot_bytes);"):]
after_load = load[load.index("error.name.c_str());\n            e->df2.destroy();\n        }\n"):load.index("#ifdef BE_HAS_CUBLASLT")]
after_load = after_load[after_load.index("        }\n") + len("        }\n"):after_load.rindex("    }")]

test = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
enum { cudaSuccess = 0, BE_OK = 0, BE_ERR_COMM_FAILED = -6 };
static size_t limit = ~size_t(0);
template <class T> int cudaMalloc(T** p, size_t n) {
    if (n > limit) return 1;
    *p = static_cast<T*>(std::malloc(n));
    return cudaSuccess;
}
void cudaFree(void* p) { std::free(p); }
struct Draft {
    bool loaded = true;
    std::vector<uint32_t> target_layer_ids{1};
    uint32_t fc_k_loc = 4, tap_cap_rows = 0;
    float* d_taps = nullptr;
    void destroy() { cudaFree(d_taps); d_taps = nullptr; tap_cap_rows = 0; loaded = false; }
""" + grow + r"""
};
struct Engine { Draft df2; uint32_t max_m; struct { uint32_t tp_world_size; } opts{1u}; void* roce = nullptr; };
// The other Spark answers with `peer_drafts` in place of this one's own state.
static bool peer_drafts = true, link_lost = false;
static int asked = 0;
static int be_roce_agree_ctrl_64b(void*, const uint8_t* msg, int* same) {
    ++asked;
    if (link_lost) return BE_ERR_COMM_FAILED;
    *same = (msg[16] != 0u) == peer_drafts;
    return BE_OK;
}
static int finish_load(Engine* e) {
""" + after_load + r"""
    return BE_OK;
}
int main() {
    for (uint32_t max_m : {256u, 2048u, 4096u, 8192u, 16384u}) {
        Engine e{{}, max_m};
        assert(e.df2.ensure_taps(2048u)); // as the drafter's own load does
        finish_load(&e);
        assert(e.df2.loaded);
        float* recorded = e.df2.ensure_taps(8u); // a verify pass is recorded with this address
        for (uint32_t rows : {1u, 2048u, 2049u, 3053u, max_m}) {
            if (rows <= max_m && e.df2.ensure_taps(rows) != recorded) {
                std::printf("max_m=%u: reading %u rows moved a recorded buffer\n", max_m, rows);
                return 1;
            }
        }
        e.df2.destroy();
    }
    Engine e{{}, 8192u};
    assert(e.df2.ensure_taps(2048u));
    limit = 4096u * 4u * sizeof(float); // no room for 8,192 rows: answer without the drafter
    finish_load(&e);
    assert(!e.df2.loaded && !e.df2.d_taps && asked == 0);
    // Two Sparks: {room here, drafter there}. Both must end the same way, and both must take part in the vote.
    for (bool room : {true, false}) {
        for (bool peer : {true, false}) {
            limit = ~size_t(0);
            Engine two{{}, 8192u, {2u}, &limit};
            assert(two.df2.ensure_taps(2048u));
            if (!room) limit = 4096u * 4u * sizeof(float);
            peer_drafts = peer;
            asked = 0;
            assert(finish_load(&two) == BE_OK);
            if (asked != 1 || two.df2.loaded != (room && peer)) {
                std::printf("room=%d, other Spark drafts=%d: this one drafts=%d\n", room, peer, two.df2.loaded);
                return 1;
            }
            if (two.df2.loaded) two.df2.destroy();
        }
    }
    limit = ~size_t(0);
    link_lost = true;
    Engine lost{{}, 4096u, {2u}, &limit};
    assert(lost.df2.ensure_taps(2048u) && finish_load(&lost) == BE_ERR_COMM_FAILED);
    lost.df2.destroy();
    std::puts("PASS the drafter's buffer stays where recorded passes expect it");
}
"""
with TemporaryDirectory() as d:
    exe = Path(d) / "check"
    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe], input=test, text=True, check=True)
    subprocess.run([exe], check=True)
