"""Run the tensor-core attention for 1 to 16 rows on CPU, against plain attention and against itself one row at a time."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

text = (Path(__file__).resolve().parents[1] / "spark" / "spark_fp8_int8_prefill.cuh").read_text()


def function(name):
    at = text.index(f"void {name}(")
    start = text.rindex("template" if name.startswith("k_tc") else "__global__", 0, at)
    return text[start:text.index("\n}\n", at) + 3]


source = r'''
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using std::min; using std::max;
#define __global__
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define __shared__ static
#define __ldg(p) (*(p))
struct uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
struct __nv_bfloat16 { uint16_t x; };
struct PfPdlGuard { PfPdlGuard() {} ~PfPdlGuard() {} };
struct Dim { unsigned x, y, z; } blockIdx, blockDim, threadIdx;

float bf(uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; memcpy(&f, &u, 4); return f; }
uint16_t to_bf(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t h = u >> 16, r = u & 0xFFFF;
    return uint16_t(h + (r > 0x8000 || (r == 0x8000 && (h & 1))));
}
uint32_t pf_pack_bf16_pair(float a, float b) { return to_bf(a) | uint32_t(to_bf(b)) << 16; }
/* The K/V test values are small whole numbers kept as signed bytes. */
float2 pf_e4m3x2_to_f32x2(uint32_t u) { return {float(int8_t(u)), float(int8_t(u >> 8))}; }

/* One block: every thread is a fiber, and a group operation waits for the whole warp or block. */
int T; ucontext_t home, fib[256]; std::vector<char> stacks(256 * 65536);
int cur, waiting[256]; int at_block, at_warp[8]; unsigned block_gen, warp_gen[8]; bool over[256];
void pause() { swapcontext(&fib[cur], &home); threadIdx.x = cur; }
void __syncthreads() {
    const unsigned g = block_gen;
    if (++at_block == T) { at_block = 0; ++block_gen; } else while (block_gen == g) pause();
}
void __syncwarp() {
    const int w = cur >> 5; const unsigned g = warp_gen[w];
    if (++at_warp[w] == 32) { at_warp[w] = 0; ++warp_gen[w]; } else while (warp_gen[w] == g) pause();
}
struct Msg { uint32_t a[4], b[2]; const uint16_t* p; float f; } box[256];
float __shfl_xor_sync(uint32_t, float v, int m) {
    box[cur].f = v; __syncwarp(); const float r = box[cur ^ m].f; __syncwarp(); return r;
}
/* ldmatrix.x4 .b16: lane 8 * i + r gives row r of the 8x8 matrix i. */
void ld(uint32_t (&b)[4], const void* p, bool trans) {
    box[cur].p = static_cast<const uint16_t*>(p); __syncwarp();
    const int w = cur & ~31, g = (cur & 31) >> 2, t = cur & 3;
    for (int i = 0; i < 4; ++i) {
        const uint16_t e0 = trans ? box[w + 8 * i + 2 * t].p[g] : box[w + 8 * i + g].p[2 * t];
        const uint16_t e1 = trans ? box[w + 8 * i + 2 * t + 1].p[g] : box[w + 8 * i + g].p[2 * t + 1];
        b[i] = e0 | uint32_t(e1) << 16;
    }
    __syncwarp();
}
void pf_ldmatrix_x4(uint32_t (&b)[4], const void* p) { ld(b, p, false); }
void pf_ldmatrix_x4_trans(uint32_t (&b)[4], const void* p) { ld(b, p, true); }
/* mma.m16n8k16 bf16: A 16x16, B 16x8 by columns, D 16x8 in FP32. */
void pf_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    memcpy(box[cur].a, a, 16); box[cur].b[0] = b0; box[cur].b[1] = b1; __syncwarp();
    const int w = cur & ~31, g = (cur & 31) >> 2, t = cur & 3;
    for (int hi = 0; hi < 2; ++hi) for (int c = 0; c < 2; ++c) {
        const int col = 2 * t + c;
        float s = 0;
        for (int k = 0; k < 16; ++k) {
            const uint32_t av = box[w + g * 4 + (k & 7) / 2].a[hi + (k >> 3) * 2];
            const uint32_t bv = box[w + col * 4 + (k & 7) / 2].b[k >> 3];
            s += bf(uint16_t(av >> 16 * (k & 1))) * bf(uint16_t(bv >> 16 * (k & 1)));
        }
        d[hi * 2 + c] += s;
    }
    __syncwarp();
}
__SWIZZLE__
__PART__
__MERGE__
template <class F> F* body;
void (*entry)();
void fiber() { entry(); over[cur] = true; swapcontext(&fib[cur], &home); }
template <class F> void launch(Dim grid, int threads, F f) {
    static F* now; now = &f; entry = [] { (*now)(); }; T = threads; blockDim = {unsigned(threads), 1, 1};
    for (unsigned z = 0; z < grid.z; ++z) for (unsigned y = 0; y < grid.y; ++y) for (unsigned x = 0; x < grid.x; ++x) {
        blockIdx = {x, y, z}; at_block = 0; memset(at_warp, 0, sizeof at_warp);
        for (int i = 0; i < T; ++i) {
            over[i] = false; getcontext(&fib[i]);
            fib[i].uc_stack.ss_sp = &stacks[size_t(i) * 65536]; fib[i].uc_stack.ss_size = 65536; fib[i].uc_link = nullptr;
            makecontext(&fib[i], fiber, 0);
        }
        for (int left = T; left;) for (int i = 0; i < T; ++i) if (!over[i]) {
            cur = i; threadIdx.x = i; swapcontext(&home, &fib[i]); left -= over[i];
        }
    }
}

int main() {
    constexpr uint32_t QH = 32, KH = 2, CAP = 640, SLOT = 1, SPLITS = 32;
    srand(7);
    auto rnd = [] { return rand() / float(RAND_MAX) * 2 - 1; };
    std::vector<uint8_t> k8(2 * CAP * KH * 128), v8(k8.size());
    std::vector<uint16_t> k16(k8.size()), v16(k8.size());
    std::vector<float> ks(2 * CAP * KH * 4), vs(ks.size());
    for (size_t i = 0; i < ks.size(); ++i) { ks[i] = 1.f / 64; vs[i] = 1.f / 32; }
    for (size_t i = 0; i < k8.size(); ++i) {
        k8[i] = uint8_t(int8_t(rnd() * 60)); v8[i] = uint8_t(int8_t(rnd() * 60));
        k16[i] = to_bf(int8_t(k8[i]) / 64.f); v16[i] = to_bf(int8_t(v8[i]) / 32.f);
    }
    int bad = 0;
    struct Case { uint32_t start, M, window; bool fp8, replay; float softcap; };
    const Case cases[] = {{0, 16, 0, true, false, 0}, {301, 7, 0, true, true, 0}, {511, 5, 0, false, false, 0},
                          {402, 16, 130, true, true, 0}, {127, 3, 0, true, false, 30}, {630, 10, 0, false, true, 0}};
    for (const Case& c : cases) {
        std::vector<float> q(16 * QH * 128), gate(q.size());
        for (float& x : q) x = rnd() * 2;
        for (float& x : gate) x = rnd() * 3;
        const float scale = 0.0883883f;
        auto run = [&](uint32_t start, uint32_t M, const float* qp, const float* gp) {
            std::vector<float> split(size_t(M) * QH * SPLITS * 130, NAN), out(size_t(M) * QH * 128);
            const int32_t live = int32_t(start);
            const int32_t* d = c.replay ? &live : nullptr;
            const uint32_t given = c.replay ? 0 : start; /* a replayed graph keeps an old start_pos */
            const Dim grid{SPLITS, KH * (QH / KH / 16), (M + 6) >> 2};
            if (c.fp8) launch(grid, 128, [&] { k_tc_sdpa_tiles_part_d128<true>(qp, k8.data(), ks.data(), v8.data(), vs.data(),
                split.data(), M, QH, KH, given, d, CAP, SLOT, scale, c.softcap, c.window, SPLITS); });
            else launch(grid, 128, [&] { k_tc_sdpa_tiles_part_d128<false>(qp, k16.data(), nullptr, v16.data(), nullptr,
                split.data(), M, QH, KH, given, d, CAP, SLOT, scale, c.softcap, c.window, SPLITS); });
            launch(Dim{(M * QH + 7) / 8, 1, 1}, 256, [&] { k_mega_sdpa_splitkv_merge(split.data(), gp, out.data(), M, QH, 128, SPLITS); });
            return out;
        };
        const std::vector<float> all = run(c.start, c.M, q.data(), gate.data());
        double worst = 0; int moved = 0;
        for (uint32_t m = 0; m < c.M; ++m) {
            const uint32_t pos = c.start + m, lo = c.window && pos + 1 > c.window ? pos + 1 - c.window : 0;
            const std::vector<float> one = run(pos, 1, &q[m * QH * 128], &gate[m * QH * 128]);
            moved += memcmp(one.data(), &all[m * QH * 128], one.size() * 4) != 0;
            for (uint32_t h = 0; h < QH; ++h) {
                const float* qp = &q[(m * QH + h) * 128];
                std::vector<double> s; double top = -1e30, sum = 0, o[128]{};
                auto at = [&](uint32_t p) { return ((size_t(SLOT) * CAP + p) * KH + h / 16) * 128; };
                for (uint32_t p = lo; p <= pos; ++p) {
                    double x = 0;
                    for (int i = 0; i < 128; ++i) x += qp[i] * int8_t(k8[at(p) + i]) / 64.;
                    x *= scale; if (c.softcap > 0) x = c.softcap * std::tanh(x / c.softcap);
                    s.push_back(x); top = std::max(top, x);
                }
                for (uint32_t p = lo; p <= pos; ++p) {
                    const double w = std::exp(s[p - lo] - top); sum += w;
                    for (int i = 0; i < 128; ++i) o[i] += w * int8_t(v8[at(p) + i]) / 32.;
                }
                for (int i = 0; i < 128; ++i) {
                    const size_t j = (m * QH + h) * 128 + i;
                    const double want = o[i] / sum / (1 + std::exp(-double(gate[j])));
                    const double diff = std::fabs(want - all[j]);
                    worst = diff <= worst ? worst : diff; /* a NaN counts */
                }
            }
        }
        const bool ok = worst < 0.02 && !moved;
        printf("start %3u rows %2u window %3u fp8 %d replay %d softcap %2.0f: largest difference %.5f, rows that change with the width %d%s\n",
               c.start, c.M, c.window, c.fp8, c.replay, c.softcap, worst, moved, ok ? "" : "  WRONG");
        bad += !ok;
    }
    return bad;
}
'''
swizzle_at = text.rindex("static", 0, text.index("pf_swz128(uint32_t"))
swizzle = text[swizzle_at:text.index("\n}\n", swizzle_at) + 3] if "\n}\n" in text[swizzle_at:swizzle_at + 400] else text[swizzle_at:text.index("\n", swizzle_at)]
source = (source.replace("__SWIZZLE__", swizzle.replace("__device__", "").replace("__forceinline__", "inline"))
          .replace("__PART__", function("k_tc_sdpa_tiles_part_d128"))
          .replace("__MERGE__", function("k_mega_sdpa_splitkv_merge"))
          .replace("template <class F> F* body; \n", ""))
with TemporaryDirectory() as d:
    path = Path(d) / "tiles.cpp"
    path.write_text(source)
    subprocess.run(["g++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-Wno-unknown-pragmas", str(path), "-o", d + "/tiles"], check=True)
    subprocess.run([d + "/tiles"], check=True, timeout=600)
