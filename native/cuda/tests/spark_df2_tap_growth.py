"""Recorded verify passes keep the address of the drafter's hidden-state buffer, so no reading piece may move it."""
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
#include <vector>
enum { cudaSuccess = 0 };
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
struct Engine { Draft df2; uint32_t max_m; };
static void finish_load(Engine* e) {
""" + after_load + r"""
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
    assert(!e.df2.loaded && !e.df2.d_taps);
    std::puts("PASS the drafter's buffer stays where recorded passes expect it");
}
"""
with TemporaryDirectory() as d:
    exe = Path(d) / "check"
    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe], input=test, text=True, check=True)
    subprocess.run([exe], check=True)
