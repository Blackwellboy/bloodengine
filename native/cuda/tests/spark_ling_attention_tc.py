"""Ling's three tensor-core attention kernels for prompts: run them on the CPU, with mma written out, against plain sums."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

text = (Path(__file__).resolve().parents[1] / "spark" / "spark_ling33.cuh").read_text()
i = text.index("constexpr uint32_t kL33TcRows")
CODE = text[i:text.index("__global__ __launch_bounds__(256, 2)\nvoid k_l33_mla_sdpa_csa_tc(", i)]

HEAD = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#define __global__ static
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __ldg(p) (*(p))
#define BE_PDL_ENTRY() ((void)0)
#define BE_PDL_TAIL() ((void)0)
struct uint2 { uint32_t x, y; }; struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; }; struct float4 { float x, y, z, w; };
static uint2 make_uint2(uint32_t a, uint32_t b) { return {a, b}; }
static uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
static float2 make_float2(float a, float b) { return {a, b}; }
static float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
struct __nv_bfloat16 { uint16_t x; };
static float __bfloat162float(__nv_bfloat16 v) { uint32_t u = uint32_t(v.x) << 16; float f; memcpy(&f, &u, 4); return f; }
static __nv_bfloat16 __float2bfloat16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t h = u >> 16, r = u & 0xFFFFu;
    return {uint16_t(h + (r > 0x8000u || (r == 0x8000u && (h & 1u))))};
}
static uint32_t l33_pack_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) { return a.x | uint32_t(b.x) << 16; }
static uint4 l33_ld_stream_u4(const void* p) { uint4 v; memcpy(&v, p, 16); return v; }
static float l33_sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }
constexpr uint32_t kMlaQkNope = 128, kMlaKvLora = 512, kMlaVDim = 128, kCsaIdxHeads = 32, kCsaIdxDim = 128;

struct Dim { unsigned x, y, z; };
static Dim blockIdx;
static thread_local Dim threadIdx;
static std::unique_ptr<std::barrier<>> warp_bar[4], block_bar;
static uint32_t box[128][6];
static void __syncthreads() { block_bar->arrive_and_wait(); }
static float __shfl_xor_sync(unsigned, float v, int d) {
    const unsigned t = threadIdx.x;
    memcpy(box[t], &v, 4); warp_bar[t / 32]->arrive_and_wait();
    memcpy(&v, box[t ^ d], 4); warp_bar[t / 32]->arrive_and_wait();
    return v;
}
/* mma.m16n8k16: a0..a3 and b0, b1 as the PTX manual lays the fragments out over the lanes. */
static void l33_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const unsigned t = threadIdx.x, w = t & ~31u, g = (t & 31) >> 2, c = (t & 3) * 2;
    const uint32_t v[6] = {a0, a1, a2, a3, b0, b1};
    memcpy(box[t], v, sizeof v); warp_bar[t / 32]->arrive_and_wait();
    auto half = [](uint32_t u, int hi) { return __bfloat162float({uint16_t(hi ? u >> 16 : u)}); };
    auto A = [&](int r, int k) { return half(box[w + (r & 7) * 4 + (k & 7) / 2][(r >> 3) + (k >> 3) * 2], k & 1); };
    auto B = [&](int k, int n) { return half(box[w + n * 4 + (k & 7) / 2][4 + (k >> 3)], k & 1); };
    float* d[4] = {&d0, &d1, &d2, &d3};
    for (int i = 0; i < 4; ++i) for (int k = 0; k < 16; ++k) *d[i] += A(g + (i >> 1) * 8, k) * B(k, c + (i & 1));
    warp_bar[t / 32]->arrive_and_wait();
}
template <class F> void run(Dim grid, F f) {
    for (auto& b : warp_bar) b = std::make_unique<std::barrier<>>(32);
    block_bar = std::make_unique<std::barrier<>>(128);
    std::barrier next(128);
    std::vector<std::thread> pool;
    for (int t = 0; t < 128; ++t) pool.emplace_back([&, t] {
        threadIdx.x = t;
        for (unsigned b = 0; b < grid.x * grid.y * grid.z; ++b) {
            next.arrive_and_wait();
            if (t == 0) blockIdx = {b % grid.x, b / grid.x % grid.y, b / grid.x / grid.y};
            next.arrive_and_wait();
            f();
        }
    });
    for (auto& t : pool) t.join();
}
"""

MAIN = r"""
static int bad = 0;
static void same(const char* what, float got, double want, double size) {
    if (!(std::fabs(got - want) <= 0.01 * size + 1e-6) && bad++ < 5) printf("%s: %g, should be %g\n", what, got, want);
}
static std::vector<float> rnd(size_t n) { std::vector<float> v(n); for (auto& x : v) x = rand() / float(RAND_MAX) * 2 - 1; return v; }

int main() {
    srand(5);
    const uint32_t M = 67, H = 2, S = 192; /* the last block has 3 rows */
    std::vector<__nv_bfloat16> w(H * 128 * 512);
    for (auto& x : w) x = __float2bfloat16(rand() / float(RAND_MAX) * 2 - 1);
    auto W = [&](uint32_t h, uint32_t a, uint32_t b) { return double(__bfloat162float(w[(h * 128 + a) * 512 + b])); };
    const float guard = 77.0f;

    auto q = rnd(M * H * S); std::vector<float> out(M * H * 512 + 8, guard);
    run({4, H, 2}, [&] { k_l33_mla_q_absorb_tc(q.data(), w.data(), out.data(), M, H, S); });
    for (uint32_t m = 0; m < M; ++m) for (uint32_t h = 0; h < H; ++h) for (uint32_t r = 0; r < 512; ++r) {
        double t = 0, z = 0;
        for (uint32_t d = 0; d < 128; ++d) { const double p = q[(m * H + h) * S + d] * W(h, d, r); t += p; z += p * p; }
        same("absorb", out[(m * H + h) * 512 + r], t, std::sqrt(z));
    }
    if (out[M * H * 512] != guard) { ++bad; printf("absorb wrote past the end\n"); }

    auto lat = rnd(M * H * 512), gate = rnd(M * H); std::vector<float> o(M * H * 128 + 8, guard);
    for (int with_gate = 0; with_gate < 2; ++with_gate) {
        run({H, 2, 1}, [&] { k_l33_mla_v_unembed_scalar_gate_tc(lat.data(), w.data(), with_gate ? gate.data() : nullptr, o.data(), M, H); });
        for (uint32_t m = 0; m < M; ++m) for (uint32_t h = 0; h < H; ++h) for (uint32_t d = 0; d < 128; ++d) {
            double t = 0, z = 0;
            for (uint32_t r = 0; r < 512; ++r) { const double p = lat[(m * H + h) * 512 + r] * W(h, d, r); t += p; z += p * p; }
            const double g = with_gate ? 1 / (1 + std::exp(-double(gate[m * H + h]))) : 1;
            same("unembed", o[(m * H + h) * 128 + d], t * g, std::sqrt(z));
        }
    }
    if (o[M * H * 128] != guard) { ++bad; printf("unembed wrote past the end\n"); }

    const uint32_t T = 5, N = 181, cap = 200; /* odd counts of tokens and of key blocks */
    auto qi = rnd(T * 32 * 128), iw = rnd(T * 32), kb = rnd(N * 128); std::vector<float> sc(T * cap, guard);
    run({2, 3, 1}, [&] { k_l33_csa_score_blocks_tc(qi.data(), iw.data(), kb.data(), sc.data(), T, N, cap); });
    for (uint32_t m = 0; m < T; ++m) for (uint32_t b = 0; b < cap; ++b) {
        if (b >= N) { if (sc[m * cap + b] != guard) { ++bad; printf("score wrote past the last block\n"); } continue; }
        double t = 0, z = 0;
        for (uint32_t h = 0; h < 32; ++h) {
            double dot = 0;
            for (uint32_t k = 0; k < 128; ++k) dot += double(qi[(m * 32 + h) * 128 + k]) * kb[b * 128 + k];
            t += std::max(dot, 0.0) * iw[m * 32 + h]; z += dot * dot;
        }
        same("score", sc[m * cap + b], t, std::sqrt(z));
    }
    printf(bad ? "%d wrong\n" : "Ling attention on the tensor cores: all sums right\n", bad);
    return bad != 0;
}
"""

with TemporaryDirectory() as tmp:
    cpp = Path(tmp) / "t.cpp"
    cpp.write_text(HEAD + CODE + MAIN)
    subprocess.run(["c++", "-std=c++20", "-O2", "-pthread", "-Wno-unknown-pragmas", "-Wno-format-security", "-Wno-format-extra-args",
                    str(cpp), "-o", tmp + "/t"], check=True)
    subprocess.run([tmp + "/t"], check=True)
