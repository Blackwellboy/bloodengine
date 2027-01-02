"""TQ4 chat memory: what the cache writer packs, the reader for prompts gets back in BF16. Runs both kernels on the CPU."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

cuda = Path(__file__).resolve().parents[1]
kernels, maths = (cuda / "spark/spark_engine_kernels.cuh").read_text(), (cuda / "common/be_quant_math.cuh").read_text()


def part(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


FWHT = part(maths, "__device__ __forceinline__ float warp_fwht32(", "/* Block-128 normalized")
APPEND = part(kernels, "static __global__ __launch_bounds__(32, 4) void k_eng_kv_append_tq4(", "/* Unified Causal")
UNPACK = part(kernels, "static __global__ __launch_bounds__(256, 4) void k_eng_tq4_unpack_bf16(", "/* Unified Causal")

CPP = r"""
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#define __global__
#define __device__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define BE_PDL_ENTRY()
struct __nv_bfloat16 { uint16_t x; };
static float value(__nv_bfloat16 v) { uint32_t u = uint32_t(v.x) << 16; float f; memcpy(&f, &u, 4); return f; }
static __nv_bfloat16 __float2bfloat16_rn(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t h = u >> 16, r = u & 0xFFFFu;
    return {uint16_t(h + (r > 0x8000u || (r == 0x8000u && (h & 1u))))};
}
static int __float2int_rn(float f) { return int(std::nearbyintf(f)); }
struct Dim { unsigned x, y; };
static thread_local Dim blockIdx, threadIdx;
static std::barrier<> bar(32);
static uint32_t box[32];
template <class T> T __shfl_xor_sync(unsigned, T v, int d) {
    const unsigned t = threadIdx.x & 31;
    memcpy(&box[t], &v, 4); bar.arrive_and_wait();
    memcpy(&v, &box[t ^ d], 4); bar.arrive_and_wait();
    return v;
}
static float warp_reduce_max(float v) { for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, d)); return v; }
""" + FWHT + APPEND + UNPACK + r"""
template <class F> void warps(unsigned nx, unsigned ny, unsigned threads, F f) {
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < 32; ++t) pool.emplace_back([=] {
        for (unsigned y = 0; y < ny; ++y) for (unsigned x = 0; x < nx; ++x) for (unsigned w = 0; w < threads / 32; ++w) {
            blockIdx = {x, y}; threadIdx = {w * 32 + t, 0}; f();
        }
    });
    for (auto& t : pool) t.join();
}
int main() {
    for (uint32_t HD : {64u, 128u, 256u}) {
        const uint32_t KVH = 3, MAX = 29, SLOT = 1, M = 23, AT = 4, T0 = 7, gph = HD / 32;
        const size_t per = size_t(KVH) * HD, groups = size_t(MAX) * 2 * KVH * gph;
        std::vector<float> k(M * per), v(M * per), ks(groups), vs(groups);
        std::vector<uint32_t> kw(groups * 4), vw(groups * 4);
        srand(3);
        for (auto* a : {&k, &v}) for (auto& e : *a) e = (rand() / float(RAND_MAX) - 0.5f) * 4.0f;
        for (int i = 0; i < 32; ++i) k[9 * per + i] = 0.0f;   /* an empty group */
        warps(KVH * gph, M, 32, [&] { k_eng_kv_append_tq4(k.data(), v.data(), kw.data(), ks.data(), vw.data(), vs.data(), M, AT, nullptr, KVH, HD, MAX, SLOT); });
        const uint32_t n = AT + M - T0;
        std::vector<__nv_bfloat16> ko(MAX * per, {0x7FC0}), vo(MAX * per, {0x7FC0});
        warps(unsigned((n * per + 255) / 256), 1, 256, [&] { k_eng_tq4_unpack_bf16(kw.data(), ks.data(), vw.data(), vs.data(), ko.data(), vo.data(), T0, n, KVH, HD, MAX, SLOT); });
        for (int which = 0; which < 2; ++which) {
            const auto& in = which ? v : k; const auto& out = which ? vo : ko; const auto& sc = which ? vs : ks;
            double err = 0, all = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                const size_t pos = i / per;
                if (pos < T0 || pos >= AT + M) { assert(out[i].x == 0x7FC0); continue; }   /* nothing outside the range */
                const float want = in[i - AT * per], got = value(out[i]);
                /* 32 values half a step off at most, in a transform that keeps lengths, then BF16 rounding */
                assert(std::fabs(got - want) <= sc[(size_t(SLOT) * MAX * per + i) / 32] * 0.5f * 5.66f + std::fabs(want) * 0.01f + 1e-6f);
                err += (got - want) * (got - want); all += want * want;
            }
            err = std::sqrt(err / all);
            printf("heads of %u, %s: %.1f%% off\n", HD, which ? "V" : "K", err * 100);
            assert(err < 0.12);
        }
    }
    puts("TQ4 reading: all right");
}
"""

with TemporaryDirectory() as td:
    src, exe = Path(td, "t.cpp"), Path(td, "t")
    src.write_text(CPP)
    subprocess.run(["g++", "-O2", "-std=c++20", "-pthread", "-w", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
