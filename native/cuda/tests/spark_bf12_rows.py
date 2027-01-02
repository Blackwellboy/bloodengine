"""The BF12 kernels for one to four rows, run lane by lane on a CPU, against exact FP64 products on odd shapes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

source = (Path(__file__).resolve().parents[1] / "spark/spark_engine_kernels.cuh").read_text()


def body(name, template=""):
    start = source.index(" " + name + "(")
    start = source.rindex(template or "static", 0, start)
    return source[start:source.index("\n}\n", start) + 3]


kernels = "\n".join([
    body("pack_lossless_bf12_code"), body("unpack_lossless_bf12_f32"), body("k_eng_pack_lossless_bf12"),
    body("k_eng_gemv_lossless_bf12"), body("k_eng_gemm_lossless_bf12_rows", "template <uint32_t R>"),
])

test = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define BE_PDL_ENTRY()
#define BE_PDL_TAIL()
#define __ldg(p) (*(p))
struct __nv_bfloat16 { uint16_t bits; };
struct Dim { uint32_t x = 0, y = 0; };
static Dim threadIdx, blockIdx;
static float __uint_as_float(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
static uint32_t load_u32_l1_noalloc(const uint32_t* p, size_t i) { return p[i]; }
// The 32 lanes of a warp run one after another, lane 0 last: it sees the full sums, and it is the one that stores.
static float sums[4];
static uint32_t call;
static float warp_reduce_sum(float v) { return sums[call++] += v; }
// Packing runs twice; the second time every lane sees the row's largest exponent.
static uint32_t peak;
static uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int) { return peak = std::max(peak, v); }
""" + kernels + r"""
template <class F> static void run_row(uint32_t row, F kernel) {
    blockIdx.x = row / 4u;
    std::fill(sums, sums + 4, 0.0f);
    for (int lane = 31; lane >= 0; --lane) {
        threadIdx.x = (row % 4u) * 32u + static_cast<uint32_t>(lane);
        call = 0u;
        kernel();
    }
}

static std::mt19937 rng(20270102u);

template <uint32_t R> static int check(uint32_t N, uint32_t K) {
    std::uniform_real_distribution<float> draw(-2.0f, 2.0f);
    std::vector<__nv_bfloat16> w(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < w.size(); ++i) {
        float f = i % 29u == 0u ? 0.0f : std::ldexp(draw(rng), -static_cast<int>(rng() % 9u));
        if (std::fabs(f) < 1.0f / 1024.0f) f = 0.0f;  // within the 15 exponents a row keeps exactly
        uint32_t b;
        std::memcpy(&b, &f, 4);
        w[i].bits = static_cast<uint16_t>(b >> 16);
    }
    std::vector<uint32_t> packed(static_cast<size_t>(N) * (K / 8u) * 3u);
    std::vector<uint8_t> base(N);
    const uint32_t blocks = (N + 3u) / 4u;  // the grid, with rows past the end in the last block
    for (uint32_t row = 0; row < blocks * 4u; ++row) {
        peak = 0u;
        for (int twice = 0; twice < 2; ++twice)
            run_row(row, [&] { k_eng_pack_lossless_bf12(w.data(), packed.data(), base.data(), N, K); });
    }
    std::vector<float> x(static_cast<size_t>(R) * K);
    for (float& v : x) v = draw(rng);
    const float unset = 12345.0f;
    std::vector<float> y(static_cast<size_t>(R) * N + 8u, unset), one(y.size(), unset);
    for (uint32_t row = 0; row < blocks * 4u; ++row) {
        for (uint32_t m = 0; m < R; ++m) {
            blockIdx.y = m;
            run_row(row, [&] { k_eng_gemv_lossless_bf12(packed.data(), base.data(), x.data(), one.data(), R, N, K); });
        }
        blockIdx.y = 0u;
        if constexpr (R >= 2u)
            run_row(row, [&] { k_eng_gemm_lossless_bf12_rows<R>(packed.data(), base.data(), x.data(), y.data(), N, K); });
        else
            y = one;
    }
    for (uint32_t m = 0; m < R; ++m) {
        for (uint32_t row = 0; row < N; ++row) {
            double want = 0.0, size = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double p = static_cast<double>(__uint_as_float(static_cast<uint32_t>(w[static_cast<size_t>(row) * K + k].bits) << 16)) *
                                 static_cast<double>(x[static_cast<size_t>(m) * K + k]);
                want += p;
                size += std::fabs(p);
            }
            const float got = y[static_cast<size_t>(m) * N + row];
            if (!(std::fabs(static_cast<double>(got) - want) <= 1e-6 * size)) {
                std::printf("%u rows, N=%u K=%u: row %u, output %u is %.9g, exact %.9g\n", R, N, K, m, row, got, want);
                return 1;
            }
            if (std::memcmp(&got, &one[static_cast<size_t>(m) * N + row], 4) != 0) {
                std::printf("%u rows, N=%u K=%u: row %u, output %u differs from the same row alone\n", R, N, K, m, row);
                return 1;
            }
        }
    }
    for (size_t i = static_cast<size_t>(R) * N; i < y.size(); ++i) {
        if (y[i] != unset) { std::printf("%u rows, N=%u K=%u: wrote past the end\n", R, N, K); return 1; }
    }
    return 0;
}

int main() {
    for (uint32_t N : {1u, 64u, 137u, 317u}) {
        for (uint32_t K : {8u, 264u, 1032u}) {
            if (check<1>(N, K) || check<2>(N, K) || check<3>(N, K) || check<4>(N, K)) return 1;
        }
    }
    for (uint32_t N : {1025u, 4097u}) {
        if (check<2>(N, 264u) || check<3>(N, 264u) || check<4>(N, 264u)) return 1;
    }
    std::puts("PASS BF12 kernels for 1 to 4 rows: every output near FP64, each row as if it were alone");
}
"""
with TemporaryDirectory() as d:
    exe = Path(d) / "check"
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wno-unknown-pragmas", "-x", "c++", "-", "-o", exe], input=test, text=True, check=True)
    subprocess.run([exe], check=True)
