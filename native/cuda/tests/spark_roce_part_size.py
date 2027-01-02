#!/usr/bin/env python3
"""CPU check that a Spark's part of a shared sum fits its buffer with 2, 3 and 4 Sparks (Mistral 5, Kimi K3.1).

The engine's own functions run with stand-ins for CUDA and the link. The stand-ins refuse a write past a buffer.
"""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SPARK = Path(__file__).resolve().parents[1] / "spark"


def cut(name: str, start: str, end: str) -> str:
    text = (SPARK / name).read_text()
    i = text.index(start)
    return text[i:text.index(end, i)]


m5 = cut("spark_frontier_mistral5.cuh", "    bool ensure_roce_staging(", "    /* Fused 1-launch PDL")
k31 = cut("spark_frontier_kimi31.cuh", "    bool k31_combine_rs4_mxfp8(", "    inline void k31_rt_linear(")
k31_alloc = cut("spark_frontier_kimi31.cuh", "        if (tp_ws >= 3u) {\n            const size_t shard_cap", "        {\n            const auto wp_cfg")
k31_chunk = cut("spark_frontier_kimi31.cuh", "static constexpr size_t kRoceRelayFreeChunk", "\n")

CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
using __nv_bfloat16 = uint16_t;
struct be_engine { void* roce; void* stream; uint32_t cur_launches = 0; };
struct dim3 { dim3(unsigned) {} };
enum { cudaSuccess = 0 };
static std::map<const char*, size_t> sizes;
static uint32_t g_ws;
static size_t g_parts;
template <class T> static int cudaMalloc(T** p, size_t n) { *p = static_cast<T*>(std::malloc(n)); sizes[reinterpret_cast<const char*>(*p)] = n; return 0; }
static void cudaFree(void* p) { sizes.erase(static_cast<const char*>(p)); std::free(p); }
static void fits(const void* p, size_t bytes, const char* what) {
    auto it = sizes.find(static_cast<const char*>(p));
    if (it != sizes.end() && it->second < bytes) {
        std::printf("FAIL %u Sparks: %s needs %zu bytes, the buffer has %zu\n", g_ws, what, bytes, it->second);
        std::exit(1);
    }
}
static int be_roce_reduce_scatter_mxfp8(void*, const void* in, void* out, size_t n, void*) {
    fits(in, n * 2u, "the whole"); fits(out, n / g_ws * 2u, "a part"); g_parts++; return 0;
}
static int gather(const void* in, void* out, size_t n) { fits(in, n * 2u, "a part"); fits(out, n * g_ws * 2u, "the whole"); return 0; }
static int be_roce_allgather_bf16_relayfree_4(void*, const void* in, void* out, size_t n, void*) { return gather(in, out, n); }
static int be_roce_allgather_bf16_triangle_3(void*, const void* in, void* out, size_t n, void*) { return gather(in, out, n); }
static int be_roce_allgather_fp8(void*, const void* in, void* out, size_t bytes, void*) { return gather(in, out, bytes / 2u); }
static bool check_roce_rc(be_engine*, int rc, const char*) { return rc == 0; }
static uint32_t frontier_pdl_enabled() { return 0u; }
static int k_eng_f32_to_bf16, k_eng_bf16_to_f32;
namespace bloodengine { namespace cuda_math { template <class... A> void be_launch_pdl(A...) {} }
namespace spark { namespace moe3d { static bool moe3d_stream_is_capturing(void*) { return false; } } } }

struct Mistral {
    uint32_t tp_ws = 1u;
    size_t roce_buf_cap = 0u;
    float* d_roce_shard_f32 = nullptr;
    __nv_bfloat16 *d_roce_shard_bf16 = nullptr, *d_roce_full_bf16 = nullptr;
@M5@};
@CHUNK@
struct Kimi {
    uint32_t tp_ws = 1u;
    float* d_roce_rs_f32 = nullptr;
    __nv_bfloat16 *d_roce_ag_loc_bf16 = nullptr, *d_roce_ag_full_bf16 = nullptr;
    void free_gpu() {}
    bool k31_allreduce_f32(be_engine*, float*, size_t, const char*) { return true; }
    bool load() {
@ALLOC@        return true;
    }
@K31@};

int main() {
    int link = 0;
    be_engine e{&link, nullptr};
    for (uint32_t ws : {2u, 3u, 4u}) {
        g_ws = ws;
        Mistral m; m.tp_ws = ws;
        Kimi k; k.tp_ws = ws;
        if (!k.load()) return 1;
        g_parts = 0u;
        for (size_t width : {4096u, 7168u, 12288u}) for (size_t rows : {64u, 96u, 192u, 2016u, 4096u}) {
            if (width * rows % (32u * ws)) continue;
            if (!m.m5_reduce_scatter_bf16_fp8_ag(&e, nullptr, width * rows, "mistral")) return 2;
            if (!k.k31_combine_rs4_mxfp8(&e, nullptr, width * rows, static_cast<uint32_t>(rows), "kimi")) return 3;
        }
        if (g_parts < 20u) return 4;
        std::printf("ok %u Sparks, %zu parts\n", ws, g_parts);
    }
}
"""
CPP = CPP.replace("@M5@", m5).replace("@K31@", k31).replace("@ALLOC@", k31_alloc).replace("@CHUNK@", k31_chunk)
with TemporaryDirectory() as tmp:
    src, exe = Path(tmp) / "part.cpp", Path(tmp) / "part"
    src.write_text(CPP)
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Werror", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
