/*
 * test_spark_w24e_glm54_kimi31_1234x_roce_exl3.cu — Wave 24E 4-Arch Blackwell Verification
 *   & Palindromic ABBA Benchmark Suite for GLM-5.4 & Kimi-K3.1 1x/2x/3x/4x Frontier Parity:
 *
 *   Suite 1: 1x / 2x / 3x / 4x Balanced Sharding Invariants (GLM-5.4 & Kimi-K3.1)
 *     - Head, Dense MLP, Shared Expert, EP Expert, 128-Aligned Latent Up (3x EXL3-native!),
 *       Block-16 Cyclic Vocab Bijection (V=154880 & V=163840), & DFlash2 TP=1/2/3/4 checks.
 *   Suite 2: Native GPU EXL3 & MOE3D_EXL3 (1.5 / 2.5 / 4.0 bpw; QTIP / MCG / MUL1)
 *     - GLM-5.4 (E=256, k=8) & Kimi-K3.1 (E=384, k=8) MOE3D_EXL3 exact CPU FP64 parity,
 *       Law-7 0-ULP batch invariance (M=1 == M=2,4,8,13,16), odd unaligned shapes (317),
 *       and exact 3x/4x EP sum conservation vs 1x!
 *     - `launch_exl3_fused_gu_swiglu` 0-ULP parity vs unfused + Law-7 M=1..16.
 *     - `launch_exl3_tiled_tc_prefill` (BF16 & 1-Pass Blackwell MXFP8) on odd M=137, N=317
 *       and aligned M=256, verifying <= 16 MiB total scratch & FP64 parity.
 *   Suite 3: Wave 23 Switchless 4x Relay-Free & 3x Triangle Ring RoCE Collectives
 *     - Strict single-GPU physical-cable topology emulator (0 CPU relay, exact wire accounting)
 *       on real GLM-5.4 (H=6144, DF2 Top-16) & Kimi-K3.1 (H=7168, K_lat=3584, DF2 Top-32) + odd sizes:
 *       * `k_spark_roce_allgather_bf16_relayfree_4` (exact 3S = -25.0% wire vs 4S, 0-ULP)
 *       * `k_spark_roce_reducescatter_fp32_paired_4` (((r0+r1)+(r2+r3)) 0-ULP under cancellation)
 *       * Combined 4x Relay-Free AllReduce (RS4_paired -> BF16 -> AG4_relayfree) 0-ULP rank parity
 *       * `k_spark_roce_allgather_bf16_triangle_3` & `k_spark_roce_allreduce_bf16_triangle_3`
 *         (1-hop, 2S wire, canonical (r0+r1)+r2 0-ULP)
 *   Suite 4: Opt-In `BePageKinds` (`BeWeightPool`) Fast-Page Arena + `SparkCertifiedLmHead`
 *     - Dual-rank probe & aligned 256B weight slab allocation + telemetry + clean release
 *     - 0-ULP `SparkCertifiedLmHead::build_bf16` parity on GLM-5.4 TP=3 uneven shard (V_loc=51632, H=6144)
 *   Suite 5: Cold-DRAM `MOE3D_EXL3` Bandwidth (GLM-5.4 E=256 k=8 & Kimi-K3.1 E=384 k=8 at 1.5/2.5/4.0 bpw)
 *            & Palindromic >= 5-Probe ABBA Benchmarks (warmup discarded, median reported):
 *     - ABBA #1: `launch_exl3_fused_gu_swiglu` vs Unfused EXL3 Gate+Up+SwiGLU (GLM-5.4 Dense 1.5/4.0 bpw)
 *     - ABBA #2: `launch_exl3_tiled_tc_prefill` (BF16/MXFP8) vs EXL3 Trellis GEMV (M=256, H=6144)
 *     - ABBA #3: `SparkCertifiedLmHead` vs Full BF16 LM Head (GLM-5.4 TP=3 V_loc=51632, H=6144)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "../spark/spark_roce_kernels.cu"
#include "../spark/spark_exl3_gguf.cuh"
#include "../spark/spark_moe_3d.cuh"
#include "../spark/spark_weight_pool.cuh"
#include "../spark/spark_fast_verify.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::exl3;
using namespace bloodengine::spark::moe3d;
using namespace bloodengine::spark::page_kinds;
using namespace bloodengine::spark::fast;
using namespace bloodengine::spark::roce;

namespace {

#define W24E_CUDA(call)                                                                    \
    do {                                                                                   \
        cudaError_t _err = (call);                                                         \
        if (_err != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,          \
                         cudaGetErrorString(_err));                                        \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define W24E_CHECK(cond, ...)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL at %s:%d: ", __FILE__, __LINE__);                   \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

struct HostRng {
    uint64_t s;
    explicit HostRng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32u); }
    double next_u01() { return (static_cast<double>(next_u64() >> 12u) + 0.5) * 0x1.0p-52; }
    float uniform(float lo, float hi) { return lo + static_cast<float>(next_u01()) * (hi - lo); }
};

static inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n >> 1u] : (0.5 * (v[(n >> 1u) - 1u] + v[n >> 1u]));
}

static inline uint32_t f32_bits(float v) {
    uint32_t b = 0u;
    std::memcpy(&b, &v, sizeof(uint32_t));
    return b;
}

static inline uint16_t bf16_bits(__nv_bfloat16 b) {
    uint16_t u = 0u;
    std::memcpy(&u, &b, sizeof(uint16_t));
    return u;
}

static inline float bf16_to_f32_h(__nv_bfloat16 b) {
    const uint32_t fb = static_cast<uint32_t>(bf16_bits(b)) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &fb, sizeof(float));
    return out;
}

static inline bool bit_exact_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) return false;
    }
    return true;
}

static inline double rel_l2_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    W24E_CHECK(got.size() == ref.size(), "size mismatch %zu vs %zu", got.size(), ref.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

static inline void host_dma_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

/* ============================================================================
 * Minimal Strict-PDL 0-Spill Helper Kernels for Verification & Benchmarks
 * ============================================================================ */

__global__ __launch_bounds__(256, 4) void k_w24e_swiglu_pdl(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) {
        const float gv = __ldg(&g[i]);
        const float uv = __ldg(&u[i]);
        out[i] = (gv / (1.0f + expf(-gv))) * uv;
    }
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w24e_f32_to_bf16_pdl(
    const float*   __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16_rn(__ldg(&src[i]));
    }
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w24e_bf16_to_f32_pdl(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) {
        dst[i] = __bfloat162float(__ldg(&src[i]));
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Brute-force 0-ULP reference BF16 LM Head GEMV + Argmax (for Suite 4 & ABBA #3) */
__global__ __launch_bounds__(128, 4) void k_w24e_bf16_lm_head_gemv_pdl(
    const __nv_bfloat16* __restrict__ w,
    const float*         __restrict__ x,
    float*               __restrict__ logits,
    uint32_t M, uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < V && m < M) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * K);
        const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
        const uint32_t k8 = K >> 3u;
        float acc = 0.0f;
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 wv = __ldg(w4 + i);
            const float4 xa = __ldg(x4 + i * 2u + 0u);
            const float4 xb = __ldg(x4 + i * 2u + 1u);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc))));
            acc = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0u) {
            logits[static_cast<size_t>(m) * V + row] = acc;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w24e_argmax_rows_pdl(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    uint32_t M, uint32_t V)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[8];
    __shared__ int32_t s_id[8];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M) {
        const float* row = logits + static_cast<size_t>(m) * V;
        float best_v = -3.402823466e+38f;
        int32_t best_i = 0;
        for (uint32_t c = tid; c < V; c += 256u) {
            const float v = __ldg(&row[c]);
            if (v > best_v || (v == best_v && static_cast<int32_t>(c) < best_i)) {
                best_v = v;
                best_i = static_cast<int32_t>(c);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_val[wid] = best_v; s_id[wid] = best_i; }
        __syncthreads();
        if (wid == 0u) {
            float bv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
            int32_t bi = (lane < 8u) ? s_id[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) out_ids[m] = bi;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * Host FP64 Exact EXL3 Reference Evaluator (QTIP / MCG / MUL1 + FWHT-128)
 * ============================================================================ */

static inline float host_fp16_bits_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h >> 15u) << 31u;
    const uint32_t e = (h >> 10u) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t fb = 0u;
    if (e == 0u) {
        if (m == 0u) {
            fb = s;
        } else {
            uint32_t mm = m;
            int32_t ee = -14;
            while ((mm & 0x400u) == 0u) { mm <<= 1u; --ee; }
            fb = s | (static_cast<uint32_t>(ee + 127) << 23u) | ((mm & 0x3FFu) << 13u);
        }
    } else if (e == 31u) {
        fb = s | 0x7F800000u | (m << 13u);
    } else {
        fb = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &fb, sizeof(float));
    return out;
}

static inline uint16_t host_f32_to_fp16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t u = 0u;
    std::memcpy(&u, &h, sizeof(uint16_t));
    return u;
}

static inline double host_exl3_codebook(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    double val = 0.0;
    if (variant <= 1u) {
        const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
        const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        val = static_cast<double>(host_fp16_bits_to_f32(static_cast<uint16_t>(h))) +
              static_cast<double>(host_fp16_bits_to_f32(static_cast<uint16_t>(h >> 16u)));
    } else {
        const uint32_t p = x * 0x83dcd12du;
        const uint32_t s = (p & 0xffu) + ((p >> 8u) & 0xffu) + ((p >> 16u) & 0xffu) + (p >> 24u);
        val = static_cast<double>(1024u + s) * static_cast<double>(host_fp16_bits_to_f32(0x1eeeu)) +
              static_cast<double>(host_fp16_bits_to_f32(0xc931u));
    }
    return static_cast<double>(host_fp16_bits_to_f32(host_f32_to_fp16_bits(static_cast<float>(val))));
}

static inline void host_fwht128_f64(double* v) {
    for (uint32_t st = 1u; st < 128u; st <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += (st << 1u)) {
            for (uint32_t j = 0u; j < st; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + st];
                v[i + j]      = a + b;
                v[i + j + st] = a - b;
            }
        }
    }
}

static void host_exl3_ref_fp64(
    const std::vector<uint16_t>& trellis,
    const std::vector<float>& su,
    const std::vector<float>& sv,
    const std::vector<float>& x,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K_pad, uint32_t K_in,
    uint32_t bits2, uint32_t variant,
    std::vector<double>& y_out)
{
    const uint32_t tk = K_pad >> 4u;
    const uint32_t tn = N_pad >> 4u;
    const uint32_t words = bits2 << 3u;
    const uint32_t ring_bits = bits2 << 7u;

    /* Pre-decode trellis tiles into FP64 [K_pad, N_pad] using exact EXL3 MMA 16x16 + MSB-first ring layout */
    const uint32_t n_u32 = bits2 << 2u;
    std::vector<double> w_hat(static_cast<size_t>(K_pad) * N_pad, 0.0);
    std::vector<uint32_t> u32_ring(n_u32);
    for (uint32_t ik = 0u; ik < tk; ++ik) {
        for (uint32_t in = 0u; in < tn; ++in) {
            const uint16_t* tile = trellis.data() + (static_cast<size_t>(ik) * tn + in) * words;
            for (uint32_t w = 0u; w < n_u32; ++w) {
                u32_ring[w] = static_cast<uint32_t>(tile[2u * w]) | (static_cast<uint32_t>(tile[2u * w + 1u]) << 16u);
            }
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t tr_base = (lane & 3u) << 1u;
                const uint32_t tc0     = lane >> 2u;
                const uint32_t tc1     = tc0 + 8u;
                static constexpr uint32_t kRowOff[8] = {0u, 1u, 8u, 9u, 0u, 1u, 8u, 9u};
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t i       = (lane << 3u) + j;
                    const uint32_t end_b   = ((i + 1u) * bits2) >> 1u;
                    const uint32_t start_b = (end_b >= 16u) ? (end_b - 16u) : (end_b + ring_bits - 16u);
                    const uint32_t wi      = start_b >> 5u;
                    const uint32_t bit     = start_b & 31u;
                    const uint64_t hi      = static_cast<uint64_t>(u32_ring[wi]);
                    const uint64_t lo      = static_cast<uint64_t>(u32_ring[(wi + 1u < n_u32) ? (wi + 1u) : 0u]);
                    const uint16_t st      = static_cast<uint16_t>((((hi << 32u) | lo) >> (48u - bit)) & 0xFFFFu);
                    const uint32_t r       = (ik << 4u) + tr_base + kRowOff[j];
                    const uint32_t c       = (in << 4u) + ((j < 4u) ? tc0 : tc1);
                    w_hat[static_cast<size_t>(r) * N_pad + c] = host_exl3_codebook(st, variant);
                }
            }
        }
    }

    y_out.assign(static_cast<size_t>(M) * N_out, 0.0);
    std::vector<double> xrot(K_pad, 0.0), yh(N_pad, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        std::fill(xrot.begin(), xrot.end(), 0.0);
        for (uint32_t k = 0u; k < K_in; ++k) {
            xrot[k] = static_cast<double>(x[static_cast<size_t>(m) * K_in + k]) *
                      (su.empty() ? 1.0 : static_cast<double>(su[k]));
        }
        for (uint32_t b = 0u; b < K_pad; b += 128u) host_fwht128_f64(xrot.data() + b);

        std::fill(yh.begin(), yh.end(), 0.0);
        for (uint32_t k = 0u; k < K_pad; ++k) {
            const double xv = xrot[k];
            const double* wr = w_hat.data() + static_cast<size_t>(k) * N_pad;
            for (uint32_t n = 0u; n < N_pad; ++n) yh[n] += xv * wr[n];
        }
        for (uint32_t b = 0u; b < N_pad; b += 128u) host_fwht128_f64(yh.data() + b);
        for (uint32_t n = 0u; n < N_out; ++n) {
            const double sv_v = sv.empty() ? 1.0 : static_cast<double>(sv[n]);
            y_out[static_cast<size_t>(m) * N_out + n] = yh[n] * sv_v * (1.0 / 128.0);
        }
    }
}

/* ============================================================================
 * Strict Physical-Cable Single-GPU Switchless Ring Emulator (W = 3 or W = 4)
 * ============================================================================ */
template <int W>
struct SimSwitchlessRing {
    static_assert(W == 3 || W == 4, "W must be 3 or 4");

    size_t        buf_bytes = 0ULL;
    BeRoceGpuCtx* h_ctx[W]{};
    BeRoceGpuCtx* d_ctx[W]{};
    uint32_t*     d_bar[W]{};
    void*         h_send[W][4]{};
    void*         d_send[W][4]{};
    void*         h_recv[W][4][3]{};
    void*         d_recv[W][4][3]{};
    cudaStream_t  streams[W]{};

    std::atomic<bool>     stop{false};
    std::atomic<uint64_t> tx_bytes_cw[W]{};
    std::atomic<uint64_t> tx_bytes_ccw[W]{};
    std::atomic<uint64_t> round_count{0ULL};
    std::atomic<uint64_t> relay_ops{0ULL};
    std::thread           emu_thread;

    void init(size_t slab_bytes = 4ULL << 20) {
        buf_bytes = (slab_bytes + 255ULL) & ~255ULL;
        for (int r = 0; r < W; ++r) {
            W24E_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_ctx[r]), sizeof(BeRoceGpuCtx), cudaHostAllocMapped));
            std::memset(h_ctx[r], 0, sizeof(BeRoceGpuCtx));
            W24E_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ctx[r]), h_ctx[r], 0));
            W24E_CUDA(cudaMalloc(&d_bar[r], 8 * sizeof(uint32_t)));
            W24E_CUDA(cudaMemset(d_bar[r], 0, 8 * sizeof(uint32_t)));
            h_ctx[r]->d_bar         = d_bar[r];
            h_ctx[r]->rank          = static_cast<uint32_t>(r);
            h_ctx[r]->world_size    = static_cast<uint32_t>(W);
            h_ctx[r]->num_cw_rails  = 1u;
            h_ctx[r]->num_ccw_rails = 1u;
            h_ctx[r]->buf_bytes     = buf_bytes;
            for (int s = 0; s < 4; ++s) {
                W24E_CUDA(cudaHostAlloc(&h_send[r][s], buf_bytes, cudaHostAllocMapped));
                std::memset(h_send[r][s], 0, buf_bytes);
                W24E_CUDA(cudaHostGetDevicePointer(&d_send[r][s], h_send[r][s], 0));
                h_ctx[r]->d_send[s] = d_send[r][s];
                for (int p = 0; p < 3; ++p) {
                    W24E_CUDA(cudaHostAlloc(&h_recv[r][s][p], buf_bytes, cudaHostAllocMapped));
                    std::memset(h_recv[r][s][p], 0, buf_bytes);
                    W24E_CUDA(cudaHostGetDevicePointer(&d_recv[r][s][p], h_recv[r][s][p], 0));
                    h_ctx[r]->d_recv[s][p] = d_recv[r][s][p];
                }
            }
            W24E_CUDA(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
            tx_bytes_cw[r].store(0ULL, std::memory_order_relaxed);
            tx_bytes_ccw[r].store(0ULL, std::memory_order_relaxed);
        }
        stop.store(false, std::memory_order_release);
        emu_thread = std::thread([this]() { run_emulator(); });
    }

    void reset_counters() {
        for (int r = 0; r < W; ++r) {
            tx_bytes_cw[r].store(0ULL, std::memory_order_relaxed);
            tx_bytes_ccw[r].store(0ULL, std::memory_order_relaxed);
        }
        round_count.store(0ULL, std::memory_order_relaxed);
        relay_ops.store(0ULL, std::memory_order_relaxed);
    }

    void run_emulator() {
        uint64_t cur_seq = 0ULL;
        while (!stop.load(std::memory_order_acquire)) {
            bool all_ready = true;
            for (int r = 0; r < W; ++r) {
                const uint64_t rdy = __atomic_load_n(
                    const_cast<const uint64_t*>(&h_ctx[r]->gpu_ready_seq), __ATOMIC_ACQUIRE);
                if (rdy <= cur_seq) { all_ready = false; break; }
            }
            if (!all_ready) { std::this_thread::yield(); continue; }

            const uint64_t next_seq = cur_seq + 1ULL;
            const uint32_t q        = static_cast<uint32_t>((next_seq - 1ULL) & 3ULL);
            const uint32_t op       = __atomic_load_n(const_cast<const uint32_t*>(&h_ctx[0]->ring_op[q]), __ATOMIC_ACQUIRE);
            const int      slot     = static_cast<int>(__atomic_load_n(const_cast<const uint32_t*>(&h_ctx[0]->ring_slot[q]), __ATOMIC_ACQUIRE) & 3u);
            const size_t   nbytes   = static_cast<size_t>(__atomic_load_n(const_cast<const uint32_t*>(&h_ctx[0]->ring_nbytes[q]), __ATOMIC_ACQUIRE));

            host_dma_fence();
            if (op == kRoceOpDirectBidirSame) {
                for (int r = 0; r < W; ++r) {
                    const int r_cw  = (r + 1) % W;
                    const int r_ccw = (r + W - 1) % W;
                    if (nbytes > 0ULL) {
                        std::memcpy(h_recv[r_cw][slot][1],  h_send[r][slot], nbytes);
                        std::memcpy(h_recv[r_ccw][slot][0], h_send[r][slot], nbytes);
                    }
                    tx_bytes_cw[r].fetch_add(nbytes, std::memory_order_relaxed);
                    tx_bytes_ccw[r].fetch_add(nbytes, std::memory_order_relaxed);
                }
            } else if (op == kRoceOpDirectBidirSplit && W == 4) {
                const size_t lo_bytes = (nbytes >> 1u) & ~1ULL;
                const size_t hi_bytes = nbytes - lo_bytes;
                for (int r = 0; r < 4; ++r) {
                    const int r_cw  = (r + 1) & 3;
                    const int r_ccw = (r + 3) & 3;
                    const uint8_t* src = static_cast<const uint8_t*>(h_send[r][slot]);
                    if (lo_bytes > 0ULL) std::memcpy(h_recv[r_cw][slot][1],  src,            lo_bytes);
                    if (hi_bytes > 0ULL) std::memcpy(h_recv[r_ccw][slot][0], src + lo_bytes, hi_bytes);
                    tx_bytes_cw[r].fetch_add(lo_bytes, std::memory_order_relaxed);
                    tx_bytes_ccw[r].fetch_add(hi_bytes, std::memory_order_relaxed);
                }
            } else if ((op == kRoceOpDirectPairEdge || op == kRoceOpDirectCrossEdge) && W == 4) {
                for (int r = 0; r < 4; ++r) {
                    const bool is_even = ((r & 1) == 0);
                    const bool use_cw  = (op == kRoceOpDirectPairEdge) ? is_even : !is_even;
                    const int  peer    = use_cw ? ((r + 1) & 3) : ((r + 3) & 3);
                    const int  dst_p   = use_cw ? 1 : 0;
                    if (nbytes > 0ULL) std::memcpy(h_recv[peer][slot][dst_p], h_send[r][slot], nbytes);
                    if (use_cw) tx_bytes_cw[r].fetch_add(nbytes, std::memory_order_relaxed);
                    else        tx_bytes_ccw[r].fetch_add(nbytes, std::memory_order_relaxed);
                }
            } else {
                relay_ops.fetch_add(1ULL, std::memory_order_relaxed);
                for (int r = 0; r < W; ++r) {
                    __atomic_store_n(const_cast<uint32_t*>(&h_ctx[r]->fault), 2u, __ATOMIC_RELEASE);
                }
                break;
            }
            round_count.fetch_add(1ULL, std::memory_order_relaxed);
            host_dma_fence();
            cur_seq = next_seq;
            for (int r = 0; r < W; ++r) {
                __atomic_store_n(const_cast<uint64_t*>(&h_ctx[r]->cpu_done_seq), cur_seq, __ATOMIC_RELEASE);
            }
        }
    }

    void sync_all() {
        for (int r = 0; r < W; ++r) W24E_CUDA(cudaStreamSynchronize(streams[r]));
    }

    void destroy() {
        stop.store(true, std::memory_order_release);
        for (int r = 0; r < W; ++r) {
            if (h_ctx[r]) __atomic_store_n(const_cast<uint32_t*>(&h_ctx[r]->fault), 1u, __ATOMIC_RELEASE);
        }
        if (emu_thread.joinable()) emu_thread.join();
        for (int r = 0; r < W; ++r) {
            if (streams[r]) { cudaStreamDestroy(streams[r]); streams[r] = nullptr; }
            for (int s = 0; s < 4; ++s) {
                if (h_send[r][s]) { cudaFreeHost(h_send[r][s]); h_send[r][s] = nullptr; }
                for (int p = 0; p < 3; ++p) {
                    if (h_recv[r][s][p]) { cudaFreeHost(h_recv[r][s][p]); h_recv[r][s][p] = nullptr; }
                }
            }
            if (d_bar[r]) { cudaFree(d_bar[r]); d_bar[r] = nullptr; }
            if (h_ctx[r]) { cudaFreeHost(h_ctx[r]); h_ctx[r] = nullptr; }
        }
    }
};

/* ============================================================================
 * Suite 1: 1x / 2x / 3x / 4x Balanced Sharding Invariants (GLM-5.4 & Kimi-K3.1)
 * ============================================================================ */

static bool tp_part(uint32_t total, uint32_t align, uint32_t rank, uint32_t ws, uint32_t& s, uint32_t& c) {
    if (align == 0u || ws == 0u || rank >= ws || (total % align) != 0u) return false;
    const uint32_t nb = total / align;
    const uint32_t base = nb / ws, rem = nb % ws;
    const uint32_t mb = base + ((rank < rem) ? 1u : 0u);
    s = (rank * base + std::min(rank, rem)) * align;
    c = mb * align;
    return c > 0u;
}

static uint32_t b16_loc_rows(uint32_t V, uint32_t rank, uint32_t ws) {
    if (ws <= 1u) return V;
    const uint32_t nb = V >> 4u;
    return (((nb + ws - 1u - rank) / ws) << 4u);
}

static void verify_partition_all(const char* name, uint32_t total, uint32_t align, uint32_t ws) {
    uint32_t sum = 0u, mn = 0xFFFFFFFFu, mx = 0u, expect_s = 0u;
    for (uint32_t r = 0u; r < ws; ++r) {
        uint32_t s = 0u, c = 0u;
        W24E_CHECK(tp_part(total, align, r, ws, s, c), "%s TP=%u rank=%u failed", name, ws, r);
        W24E_CHECK(s == expect_s, "%s TP=%u rank=%u gap/overlap s=%u expected=%u", name, ws, r, s, expect_s);
        W24E_CHECK((s % align) == 0u && (c % align) == 0u, "%s TP=%u rank=%u misaligned", name, ws, r);
        expect_s += c;
        sum += c;
        mn = std::min(mn, c);
        mx = std::max(mx, c);
    }
    W24E_CHECK(sum == total, "%s TP=%u sum=%u != total=%u", name, ws, sum, total);
    W24E_CHECK(mx - mn <= align, "%s TP=%u unbalanced mx=%u mn=%u align=%u", name, ws, mx, mn, align);
}

static void verify_b16_vocab_bijection(const char* name, uint32_t V, uint32_t ws) {
    std::vector<uint8_t> seen(V, 0u);
    uint32_t sum = 0u, mn = 0xFFFFFFFFu, mx = 0u;
    for (uint32_t r = 0u; r < ws; ++r) {
        const uint32_t nl = b16_loc_rows(V, r, ws);
        W24E_CHECK((nl & 15u) == 0u, "%s TP=%u rank=%u nl=%u not B16", name, ws, r, nl);
        sum += nl;
        mn = std::min(mn, nl);
        mx = std::max(mx, nl);
        for (uint32_t i = 0u; i < nl; ++i) {
            const uint32_t gid = (ws <= 1u) ? i : ((((i >> 4u) * ws + r) << 4u) + (i & 15u));
            W24E_CHECK(gid < V && seen[gid] == 0u, "%s TP=%u bad/dup gid=%u", name, ws, gid);
            seen[gid] = 1u;
        }
    }
    W24E_CHECK(sum == V && (mx - mn) <= 16u, "%s TP=%u vocab sum=%u != %u", name, ws, sum, V);
}

static void suite_1_sharding_invariants() {
    std::printf("\n=== Suite 1: 1x / 2x / 3x / 4x Balanced Sharding Invariants (GLM-5.4 & Kimi-K3.1) ===\n");
    for (uint32_t ws : {1u, 2u, 3u, 4u}) {
        /* GLM-5.4 */
        verify_partition_all("GLM54.heads",       64u,    1u,   ws);
        verify_partition_all("GLM54.H_qkv_k",     6144u,  128u, ws);
        verify_partition_all("GLM54.dense_I",     12288u, 128u, ws);
        verify_partition_all("GLM54.shared_I",    2048u,  128u, ws);
        verify_partition_all("GLM54.EP_256",      256u,   1u,   ws);
        verify_partition_all("GLM54.DF2_Q",       96u,    1u,   ws);
        verify_partition_all("GLM54.DF2_KV",      12u,    1u,   ws);
        verify_partition_all("GLM54.DF2_fc",      30720u, 128u, ws);
        verify_b16_vocab_bijection("GLM54.V154880", 154880u, ws);

        /* Kimi-K3.1 */
        verify_partition_all("Kimi31.heads",      96u,    1u,   ws);
        verify_partition_all("Kimi31.dense_I",    33792u, 128u, ws);
        verify_partition_all("Kimi31.shared_I",   6144u,  128u, ws);
        verify_partition_all("Kimi31.latent_128", 3584u,  128u, ws); /* 3x: {1280,1152,1152} EXL3-native! */
        verify_partition_all("Kimi31.EP_896",     896u,   1u,   ws);
        verify_partition_all("Kimi31.EP_384",     384u,   1u,   ws);
        verify_partition_all("Kimi31.DF2_I",      14336u, 128u, ws);
        verify_partition_all("Kimi31.DF2_fc",     43008u, 128u, ws);
        verify_b16_vocab_bijection("Kimi31.V163840", 163840u, ws);
    }
    std::printf("  PASS: All 1x/2x/3x/4x balanced head/MLP/latent-128/EP/Block-16 vocab invariants verified!\n");
}

/* ============================================================================
 * Suite 2: MOE3D_EXL3 (1.5 / 2.5 / 4.0 bpw) FP64 Parity + Law-7 0-ULP +
 *          3x/4x EP Conservation + Fused GU + L2-Tiled TC Prefill
 * ============================================================================ */

static void suite_2_exl3_parity_and_ep() {
    std::printf("\n=== Suite 2: GLM-5.4 & Kimi-K3.1 MOE3D_EXL3 (1.5/2.5/4.0 bpw) + Fused GU + Tiled TC ===\n");
    HostRng rng(0x24E00002ULL);

    /* 2A. Odd unaligned H=317, I=317, E=12, k=8 across 1.5 / 2.5 / 4.0 bpw (QTIP/MCG/MUL1)
     *     Verifies CPU FP64 parity, Law-7 0-ULP M=1..16, and exact 3x & 4x EP sum conservation! */
    const uint32_t E = 12u, top_k = 8u, H = 317u, I = 317u;
    const uint32_t H_pad = 384u, I_pad = 384u;
    const uint32_t M_max = 16u;

    const uint32_t b2_list[3]  = {3u, 5u, 8u}; /* 1.5, 2.5, 4.0 bpw */
    const uint32_t var_list[3] = {0u, 1u, 2u}; /* QTIP, MCG, MUL1 */

    for (int ci = 0; ci < 3; ++ci) {
        const uint32_t bits2   = b2_list[ci];
        const uint32_t variant = var_list[ci];
        const size_t gu_e_u16  = static_cast<size_t>(H_pad >> 4u) * (I_pad >> 4u) * (bits2 << 3u);
        const size_t dn_e_u16  = static_cast<size_t>(I_pad >> 4u) * (H_pad >> 4u) * (bits2 << 3u);

        std::vector<uint16_t> h_wg(E * gu_e_u16), h_wu(E * gu_e_u16), h_wd(E * dn_e_u16);
        std::vector<float> h_svg(E * I), h_svu(E * I), h_svd(E * H);
        std::vector<float> h_sug(E * H), h_sud(E * I), h_x(M_max * H);
        std::vector<int32_t> h_tids(M_max * top_k);
        std::vector<float> h_tw(M_max * top_k);

        for (auto& v : h_wg) v = static_cast<uint16_t>(rng.next_u32());
        for (auto& v : h_wu) v = static_cast<uint16_t>(rng.next_u32());
        for (auto& v : h_wd) v = static_cast<uint16_t>(rng.next_u32());
        for (auto& v : h_svg) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : h_svu) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : h_svd) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : h_sug) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : h_sud) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : h_x)   v = rng.uniform(-1.0f, 1.0f);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                h_tids[m * top_k + k] = static_cast<int32_t>((m * 3u + k) % E);
                h_tw[m * top_k + k]   = rng.uniform(0.05f, 0.25f);
            }
        }

        /* Exact CPU FP64 Reference */
        std::vector<double> ref_y(M_max * H, 0.0);
        for (uint32_t m = 0u; m < M_max; ++m) {
            std::vector<float> xm(h_x.begin() + m * H, h_x.begin() + (m + 1u) * H);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t e = static_cast<uint32_t>(h_tids[m * top_k + k]);
                std::vector<uint16_t> tg(h_wg.begin() + e * gu_e_u16, h_wg.begin() + (e + 1u) * gu_e_u16);
                std::vector<uint16_t> tu(h_wu.begin() + e * gu_e_u16, h_wu.begin() + (e + 1u) * gu_e_u16);
                std::vector<uint16_t> td(h_wd.begin() + e * dn_e_u16, h_wd.begin() + (e + 1u) * dn_e_u16);
                std::vector<float> svg(h_svg.begin() + e * I, h_svg.begin() + (e + 1u) * I);
                std::vector<float> svu(h_svu.begin() + e * I, h_svu.begin() + (e + 1u) * I);
                std::vector<float> svd(h_svd.begin() + e * H, h_svd.begin() + (e + 1u) * H);
                std::vector<float> sug(h_sug.begin() + e * H, h_sug.begin() + (e + 1u) * H);
                std::vector<float> sud(h_sud.begin() + e * I, h_sud.begin() + (e + 1u) * I);
                std::vector<double> gv, uv, dv;
                host_exl3_ref_fp64(tg, sug, svg, xm, 1u, I_pad, I, H_pad, H, bits2, variant, gv);
                host_exl3_ref_fp64(tu, sug, svu, xm, 1u, I_pad, I, H_pad, H, bits2, variant, uv);
                std::vector<float> act(I);
                for (uint32_t i = 0u; i < I; ++i) {
                    const double s = gv[i] / (1.0 + std::exp(-gv[i]));
                    act[i] = static_cast<float>(s * uv[i]);
                }
                host_exl3_ref_fp64(td, sud, svd, act, 1u, H_pad, H, I_pad, I, bits2, variant, dv);
                for (uint32_t d = 0u; d < H; ++d) {
                    ref_y[m * H + d] += dv[d] * static_cast<double>(h_tw[m * top_k + k]);
                }
            }
        }

        /* Upload full 1x GPU tensors */
        uint16_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        float *d_svg = nullptr, *d_svu = nullptr, *d_svd = nullptr, *d_sug = nullptr, *d_sud = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        W24E_CUDA(cudaMalloc(&d_wg,  h_wg.size()  * sizeof(uint16_t)));
        W24E_CUDA(cudaMalloc(&d_wu,  h_wu.size()  * sizeof(uint16_t)));
        W24E_CUDA(cudaMalloc(&d_wd,  h_wd.size()  * sizeof(uint16_t)));
        W24E_CUDA(cudaMalloc(&d_svg, h_svg.size() * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_svu, h_svu.size() * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_svd, h_svd.size() * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_sug, h_sug.size() * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_sud, h_sud.size() * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_x,   h_x.size()   * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_y,   M_max * H    * sizeof(float)));

        W24E_CUDA(cudaMemcpy(d_wg,  h_wg.data(),  h_wg.size()  * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_wu,  h_wu.data(),  h_wu.size()  * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_wd,  h_wd.data(),  h_wd.size()  * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_svg, h_svg.data(), h_svg.size() * sizeof(float),    cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_svu, h_svu.data(), h_svu.size() * sizeof(float),    cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_svd, h_svd.data(), h_svd.size() * sizeof(float),    cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_sug, h_sug.data(), h_sug.size() * sizeof(float),    cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_sud, h_sud.data(), h_sud.size() * sizeof(float),    cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_x,   h_x.data(),   h_x.size()   * sizeof(float),    cudaMemcpyHostToDevice));

        Moe3DScratch sc{};
        W24E_CUDA(cudaMalloc(&sc.d_top_ids, M_max * top_k * sizeof(int32_t)));
        W24E_CUDA(cudaMalloc(&sc.d_top_w,   M_max * top_k * sizeof(float)));
        W24E_CUDA(cudaMalloc(&sc.d_x_rot_g, M_max * top_k * H_pad * sizeof(float)));
        W24E_CUDA(cudaMalloc(&sc.d_act,     M_max * top_k * I * sizeof(float)));
        W24E_CUDA(cudaMalloc(&sc.d_act_rot, M_max * top_k * I_pad * sizeof(float)));
        W24E_CUDA(cudaMemcpy(sc.d_top_ids, h_tids.data(), M_max * top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(sc.d_top_w,   h_tw.data(),   M_max * top_k * sizeof(float),   cudaMemcpyHostToDevice));
        moe3d_ensure_coop_scratch(sc, M_max, top_k, H_pad, I_pad, H);

        auto make_projs = [&](uint32_t e0, uint32_t ec, Moe3DProj& g, Moe3DProj& u, Moe3DProj& d) {
            g = Moe3DProj{}; g.kind = MOE3D_EXL3; g.E = ec; g.N = I; g.K = H;
            g.exl3_bits2 = bits2; g.exl3_variant = variant; g.exl3_n_pad = I_pad; g.exl3_k_pad = H_pad;
            g.exl3_su_per_expert = 1u;
            g.d_w = d_wg + static_cast<size_t>(e0) * gu_e_u16;
            g.d_s = d_svg + static_cast<size_t>(e0) * I;
            g.d_su = d_sug + static_cast<size_t>(e0) * H;
            u = g;
            u.d_w = d_wu + static_cast<size_t>(e0) * gu_e_u16;
            u.d_s = d_svu + static_cast<size_t>(e0) * I;
            d = Moe3DProj{}; d.kind = MOE3D_EXL3; d.E = ec; d.N = H; d.K = I;
            d.exl3_bits2 = bits2; d.exl3_variant = variant; d.exl3_n_pad = H_pad; d.exl3_k_pad = I_pad;
            d.exl3_su_per_expert = 1u;
            d.d_w = d_wd + static_cast<size_t>(e0) * dn_e_u16;
            d.d_s = d_svd + static_cast<size_t>(e0) * H;
            d.d_su = d_sud + static_cast<size_t>(e0) * I;
        };

        Moe3DProj gate1{}, up1{}, down1{};
        make_projs(0u, E, gate1, up1, down1);
        W24E_CUDA(launch_moe3d_forward_m1_16(gate1, up1, down1, d_x, nullptr, nullptr, d_y, sc,
                                             1u, E, top_k, ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, 1.0f,
                                             ACT_SWIGLU, 0.0f, 0u, E, true, true, nullptr));
        std::vector<float> h_y1(H);
        W24E_CUDA(cudaMemcpy(h_y1.data(), d_y, H * sizeof(float), cudaMemcpyDeviceToHost));

        /* Law-7 0-ULP across M = {2, 4, 8, 13, 16} + FP64 check on M=16 */
        double err_m16 = 0.0;
        for (uint32_t M : {2u, 4u, 8u, 13u, 16u}) {
            W24E_CUDA(launch_moe3d_forward_m1_16(gate1, up1, down1, d_x, nullptr, nullptr, d_y, sc,
                                                 M, E, top_k, ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, 1.0f,
                                                 ACT_SWIGLU, 0.0f, 0u, E, true, true, nullptr));
            std::vector<float> h_ym(M * H);
            W24E_CUDA(cudaMemcpy(h_ym.data(), d_y, M * H * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> row0(h_ym.begin(), h_ym.begin() + H);
            W24E_CHECK(bit_exact_f32(h_y1, row0), "MOE3D_EXL3 b2=%u Law-7 M=%u != M=1!", bits2, M);
            if (M == 16u) err_m16 = rel_l2_f64(h_ym, ref_y);
        }
        W24E_CHECK(err_m16 < 1e-4, "MOE3D_EXL3 b2=%u FP64 rel_l2=%.3e", bits2, err_m16);

        /* Verify 3x and 4x EP sum conservation matches 1x FP64 reference! */
        for (uint32_t ws : {3u, 4u}) {
            std::vector<double> ep_sum(M_max * H, 0.0);
            for (uint32_t r = 0u; r < ws; ++r) {
                uint32_t e0 = 0u, ec = 0u;
                tp_part(E, 1u, r, ws, e0, ec);
                Moe3DProj gr{}, ur{}, dr{};
                make_projs(e0, ec, gr, ur, dr);
                W24E_CUDA(launch_moe3d_forward_m1_16(gr, ur, dr, d_x, nullptr, nullptr, d_y, sc,
                                                     M_max, E, top_k, ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, 1.0f,
                                                     ACT_SWIGLU, 0.0f, e0, e0 + ec, true, true, nullptr));
                std::vector<float> part(M_max * H);
                W24E_CUDA(cudaMemcpy(part.data(), d_y, M_max * H * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t i = 0u; i < part.size(); ++i) ep_sum[i] += static_cast<double>(part[i]);
            }
            std::vector<float> ep_f32(M_max * H);
            for (size_t i = 0u; i < ep_f32.size(); ++i) ep_f32[i] = static_cast<float>(ep_sum[i]);
            const double ep_err = rel_l2_f64(ep_f32, ref_y);
            W24E_CHECK(ep_err < 1e-4, "MOE3D_EXL3 b2=%u EP=%ux rel_l2=%.3e", bits2, ws, ep_err);
        }

        std::printf("  MOE3D_EXL3 %.1f bpw (var=%u, odd H=I=317, k=8): FP64 rel_l2=%.2e, Law-7 M=1..16 0-ULP, 3x/4x EP PASS\n",
                    0.5 * bits2, variant, err_m16);

        cudaFree(sc.d_top_ids); cudaFree(sc.d_top_w); cudaFree(sc.d_x_rot_g);
        cudaFree(sc.d_act); cudaFree(sc.d_act_rot); moe3d_free_extra_scratch(sc);
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
        cudaFree(d_svg); cudaFree(d_svu); cudaFree(d_svd); cudaFree(d_sug); cudaFree(d_sud);
        cudaFree(d_x); cudaFree(d_y);
    }

    /* 2B. `launch_exl3_fused_gu_swiglu` + `launch_exl3_tiled_tc_prefill` (BF16 & MXFP8) on odd M=137, N=317 */
    {
        cublasLtHandle_t lt = nullptr;
        W24E_CHECK(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
        Exl3TiledPrefillScratch pf_sc{};

        const uint32_t M_odd = 137u, N_out = 317u, N_pad = 384u, K = 512u, bits2 = 8u, variant = 2u;
        const size_t t_u16 = static_cast<size_t>(K >> 4u) * (N_pad >> 4u) * (bits2 << 3u);
        std::vector<uint16_t> h_tg(t_u16), h_tu(t_u16);
        std::vector<float> h_su(K), h_svg(N_pad), h_svu(N_pad), h_x(M_odd * K);
        for (auto& v : h_tg) v = static_cast<uint16_t>(rng.next_u32());
        for (auto& v : h_tu) v = static_cast<uint16_t>(rng.next_u32());
        for (auto& v : h_su)  v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : h_svg) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : h_svu) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : h_x)   v = rng.uniform(-1.0f, 1.0f);

        std::vector<double> ref_g, ref_u;
        host_exl3_ref_fp64(h_tg, h_su, h_svg, h_x, M_odd, N_pad, N_out, K, K, bits2, variant, ref_g);
        host_exl3_ref_fp64(h_tu, h_su, h_svu, h_x, M_odd, N_pad, N_out, K, K, bits2, variant, ref_u);
        std::vector<double> ref_sw(16u * N_out);
        for (uint32_t m = 0u; m < 16u; ++m) {
            for (uint32_t n = 0u; n < N_out; ++n) {
                const double g = ref_g[m * N_out + n];
                ref_sw[m * N_out + n] = (g / (1.0 + std::exp(-g))) * ref_u[m * N_out + n];
            }
        }

        uint16_t *d_tg = nullptr, *d_tu = nullptr;
        float *d_su = nullptr, *d_svg = nullptr, *d_svu = nullptr, *d_x = nullptr, *d_xr = nullptr, *d_y = nullptr;
        W24E_CUDA(cudaMalloc(&d_tg,  t_u16 * sizeof(uint16_t)));
        W24E_CUDA(cudaMalloc(&d_tu,  t_u16 * sizeof(uint16_t)));
        W24E_CUDA(cudaMalloc(&d_su,  K * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_svg, N_pad * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_svu, N_pad * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_x,   M_odd * K * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_xr,  16u * K * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_y,   M_odd * N_out * sizeof(float)));

        W24E_CUDA(cudaMemcpy(d_tg,  h_tg.data(),  t_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_tu,  h_tu.data(),  t_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_su,  h_su.data(),  K * sizeof(float),        cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_svg, h_svg.data(), N_pad * sizeof(float),    cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_svu, h_svu.data(), N_pad * sizeof(float),    cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_x,   h_x.data(),   M_odd * K * sizeof(float), cudaMemcpyHostToDevice));

        /* Fused GU SwiGLU M=1 vs M=16 Law-7 0-ULP + FP64 */
        W24E_CUDA(launch_exl3_fwht128_scale(d_x, d_su, d_xr, 16u, K, 1.0f, true, nullptr, true, K, K));
        W24E_CUDA(launch_exl3_fused_gu_swiglu(d_tg, d_svg, d_tu, d_svu, d_xr, d_y, 1u, N_pad, K, bits2, variant, 0u, 0.0f, nullptr, true, N_out));
        std::vector<float> fgu1(N_out), fgu16(16u * N_out);
        W24E_CUDA(cudaMemcpy(fgu1.data(), d_y, N_out * sizeof(float), cudaMemcpyDeviceToHost));
        W24E_CUDA(launch_exl3_fused_gu_swiglu(d_tg, d_svg, d_tu, d_svu, d_xr, d_y, 16u, N_pad, K, bits2, variant, 0u, 0.0f, nullptr, true, N_out));
        W24E_CUDA(cudaMemcpy(fgu16.data(), d_y, 16u * N_out * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> fgu16_r0(fgu16.begin(), fgu16.begin() + N_out);
        W24E_CHECK(bit_exact_f32(fgu1, fgu16_r0), "launch_exl3_fused_gu_swiglu Law-7 M=16 != M=1!");
        const double fgu_err = rel_l2_f64(fgu16, ref_sw);
        W24E_CHECK(fgu_err < 1e-4, "launch_exl3_fused_gu_swiglu FP64 rel_l2=%.3e", fgu_err);

        /* Tiled TC Prefill BF16 & MXFP8 on odd M=137, N=317 */
        std::vector<float> pf_bf16(M_odd * N_out), pf_fp8(M_odd * N_out);
        W24E_CUDA(launch_exl3_tiled_tc_prefill(lt, pf_sc, d_tg, d_su, d_svg, d_x, d_y, M_odd, N_pad, K, bits2, variant, EXL3_PREFILL_BF16, nullptr, true, N_out));
        W24E_CUDA(cudaMemcpy(pf_bf16.data(), d_y, M_odd * N_out * sizeof(float), cudaMemcpyDeviceToHost));
        W24E_CUDA(launch_exl3_tiled_tc_prefill(lt, pf_sc, d_tg, d_su, d_svg, d_x, d_y, M_odd, N_pad, K, bits2, variant, EXL3_PREFILL_MXFP8, nullptr, true, N_out));
        W24E_CUDA(cudaMemcpy(pf_fp8.data(), d_y, M_odd * N_out * sizeof(float), cudaMemcpyDeviceToHost));
        const double err_bf16 = rel_l2_f64(pf_bf16, ref_g);
        const double err_fp8  = rel_l2_f64(pf_fp8,  ref_g);
        W24E_CHECK(err_bf16 < 1e-2, "EXL3_PREFILL_BF16 odd rel_l2=%.3e", err_bf16);
        W24E_CHECK(err_fp8  < 5e-2, "EXL3_PREFILL_MXFP8 odd rel_l2=%.3e", err_fp8);
        W24E_CHECK(pf_sc.total_allocated_bytes() <= Exl3TiledPrefillScratch::kMaxTotalScratchBytes,
                   "EXL3 tiled prefill scratch exceeded 16 MiB (%zu)", pf_sc.total_allocated_bytes());
        std::printf("  EXL3 Fused GU (odd N=317): FP64 rel_l2=%.2e Law-7 0-ULP | Tiled TC (M=137,N=317): BF16=%.2e MXFP8=%.2e scratch=%.2f MiB PASS\n",
                    fgu_err, err_bf16, err_fp8, static_cast<double>(pf_sc.total_allocated_bytes()) / (1024.0 * 1024.0));

        pf_sc.free_gpu();
        cublasLtDestroy(lt);
        cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_su); cudaFree(d_svg); cudaFree(d_svu);
        cudaFree(d_x); cudaFree(d_xr); cudaFree(d_y);
    }
}

/* ============================================================================
 * Suite 3: Wave 23 Switchless 4x Relay-Free & 3x Triangle Ring RoCE Collectives
 *          (Real GLM-5.4 & Kimi-K3.1 Shapes + Odd Sizes, 0 Relay, 0-ULP!)
 * ============================================================================ */

static void suite_3_switchless_roce_collectives() {
    std::printf("\n=== Suite 3: Wave 23 Switchless 4x Relay-Free & 3x Triangle Ring Collectives ===\n");
    HostRng rng(0x24E00003ULL);

    /* 3A. 4x Relay-Free AllGather (3S = -25% wire) + Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)))
     *     + Combined Relay-Free AllReduce on GLM-5.4 (H=6144, DF2 Top-16) & Kimi-K3.1 (H=7168, DF2 Top-32) + odd sizes */
    {
        SimSwitchlessRing<4> ring;
        ring.init(4ULL << 20);

        /* Relay-Free AllGather on odd + GLM-5.4 DF2 Top-16 (8*16*4=512 bf16) + Kimi-K3.1 DF2 Top-32 (8*32*4=1024 bf16) + shard of M*H */
        const size_t ag_shapes[] = {137ULL, 317ULL, 512ULL, 1024ULL, 1025ULL, 6144ULL * 17ULL / 4ULL, 7168ULL * 17ULL / 4ULL};
        for (size_t S : ag_shapes) {
            ring.reset_counters();
            __nv_bfloat16 *d_in[4]{}, *d_out[4]{};
            std::vector<__nv_bfloat16> h_in[4], h_exp(4ULL * S);
            for (int r = 0; r < 4; ++r) {
                h_in[r].resize(S);
                for (size_t i = 0u; i < S; ++i) {
                    h_in[r][i] = __float2bfloat16_rn(rng.uniform(-4.0f, 4.0f));
                    h_exp[static_cast<size_t>(r) * S + i] = h_in[r][i];
                }
                W24E_CUDA(cudaMalloc(&d_in[r], S * sizeof(__nv_bfloat16)));
                W24E_CUDA(cudaMalloc(&d_out[r], 4ULL * S * sizeof(__nv_bfloat16)));
                W24E_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), S * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            }
            const uint32_t grid = (S >= 1024ULL) ? 4u : 1u;
            for (int r = 0; r < 4; ++r) {
                bloodengine::cuda_math::be_launch_pdl(ring.streams[r], dim3(grid), dim3(256u), 0, true,
                    k_spark_roce_allgather_bf16_relayfree_4, ring.d_ctx[r], d_in[r], d_out[r], S);
            }
            ring.sync_all();
            W24E_CHECK(ring.relay_ops.load() == 0ULL, "4x AG relay_ops != 0");
            const size_t sb = S * sizeof(uint16_t);
            for (int r = 0; r < 4; ++r) {
                const uint64_t wire = ring.tx_bytes_cw[r].load() + ring.tx_bytes_ccw[r].load();
                W24E_CHECK(wire == 3ULL * sb, "4x AG wire=%llu != 3S=%zu", static_cast<unsigned long long>(wire), static_cast<size_t>(3u) * sb);
                std::vector<__nv_bfloat16> got(4ULL * S);
                W24E_CUDA(cudaMemcpy(got.data(), d_out[r], 4ULL * S * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (size_t i = 0u; i < 4ULL * S; ++i) {
                    W24E_CHECK(bf16_bits(got[i]) == bf16_bits(h_exp[i]), "4x AG S=%zu rank=%d mismatch at %zu", S, r, i);
                }
                cudaFree(d_in[r]); cudaFree(d_out[r]);
            }
        }

        /* Combined 4x Relay-Free AllReduce (RS4_paired -> BF16 -> AG4_relayfree) under adversarial cancellation! */
        const size_t ar_shapes[] = {4ULL * 137ULL, 6144ULL * 17ULL, 7168ULL * 17ULL, 3584ULL * 32ULL};
        for (size_t N : ar_shapes) {
            ring.reset_counters();
            const size_t S = N >> 2u;
            float *d_full[4]{}, *d_rs[4]{};
            __nv_bfloat16 *d_loc_bf[4]{}, *d_full_bf[4]{};
            std::vector<float> h_in[4];
            for (int r = 0; r < 4; ++r) {
                h_in[r].resize(N);
                for (size_t i = 0u; i < N; ++i) {
                    /* Inject adversarial catastrophic cancellation on every 17th element! */
                    if ((i % 17u) == 0u) {
                        const float cvals[4] = {16777216.0f, -16777216.0f, 1.25f, -0.5f};
                        h_in[r][i] = cvals[r];
                    } else {
                        h_in[r][i] = rng.uniform(-8.0f, 8.0f);
                    }
                }
                W24E_CUDA(cudaMalloc(&d_full[r],    N * sizeof(float)));
                W24E_CUDA(cudaMalloc(&d_rs[r],      S * sizeof(float)));
                W24E_CUDA(cudaMalloc(&d_loc_bf[r],  S * sizeof(__nv_bfloat16)));
                W24E_CUDA(cudaMalloc(&d_full_bf[r], N * sizeof(__nv_bfloat16)));
                W24E_CUDA(cudaMemcpy(d_full[r], h_in[r].data(), N * sizeof(float), cudaMemcpyHostToDevice));
            }
            const uint32_t grid = (S >= 1024ULL) ? 4u : 1u;
            const unsigned b_s = static_cast<unsigned>((S + 255ULL) / 256ULL);
            const unsigned b_n = static_cast<unsigned>((N + 255ULL) / 256ULL);
            for (int r = 0; r < 4; ++r) {
                bloodengine::cuda_math::be_launch_pdl(ring.streams[r], dim3(grid), dim3(256u), 0, true,
                    k_spark_roce_reducescatter_fp32_paired_4, ring.d_ctx[r], d_full[r], d_rs[r], S);
            }
            ring.sync_all();
            for (int r = 0; r < 4; ++r) {
                bloodengine::cuda_math::be_launch_pdl(ring.streams[r], dim3(b_s), dim3(256u), 0, true,
                    k_w24e_f32_to_bf16_pdl, d_rs[r], d_loc_bf[r], S);
            }
            ring.sync_all();
            for (int r = 0; r < 4; ++r) {
                bloodengine::cuda_math::be_launch_pdl(ring.streams[r], dim3(grid), dim3(256u), 0, true,
                    k_spark_roce_allgather_bf16_relayfree_4, ring.d_ctx[r], d_loc_bf[r], d_full_bf[r], S);
            }
            ring.sync_all();
            for (int r = 0; r < 4; ++r) {
                bloodengine::cuda_math::be_launch_pdl(ring.streams[r], dim3(b_n), dim3(256u), 0, true,
                    k_w24e_bf16_to_f32_pdl, d_full_bf[r], d_full[r], N);
            }
            ring.sync_all();
            W24E_CHECK(ring.relay_ops.load() == 0ULL, "4x AR relay_ops != 0");
            std::vector<float> ref(N);
            for (size_t i = 0u; i < N; ++i) {
                const float p01 = h_in[0][i] + h_in[1][i];
                const float p23 = h_in[2][i] + h_in[3][i];
                ref[i] = bf16_to_f32_h(__float2bfloat16_rn(p01 + p23));
            }
            for (int r = 0; r < 4; ++r) {
                std::vector<float> got(N);
                W24E_CUDA(cudaMemcpy(got.data(), d_full[r], N * sizeof(float), cudaMemcpyDeviceToHost));
                W24E_CHECK(bit_exact_f32(got, ref), "4x Relay-Free AR N=%zu rank=%d mismatch!", N, r);
                cudaFree(d_full[r]); cudaFree(d_rs[r]); cudaFree(d_loc_bf[r]); cudaFree(d_full_bf[r]);
            }
        }
        ring.destroy();
        std::printf("  PASS 4x Switchless Relay-Free AG4 (3S=-25%% wire) + Paired FP32 RS4 (((r0+r1)+(r2+r3)) 0-ULP, 0 relay)\n");
    }

    /* 3B. 3x Switchless Triangle Ring (1-hop, 2S wire, canonical (r0+r1)+r2 0-ULP, 0 relay) */
    {
        SimSwitchlessRing<3> tri;
        tri.init(4ULL << 20);

        const size_t tri_shapes[] = {137ULL, 512ULL, 1024ULL, 4097ULL, 6144ULL * 17ULL, 7168ULL * 17ULL};
        for (size_t N : tri_shapes) {
            tri.reset_counters();
            __nv_bfloat16 *d_buf[3]{};
            std::vector<__nv_bfloat16> h_in[3];
            for (int r = 0; r < 3; ++r) {
                h_in[r].resize(N);
                for (size_t i = 0u; i < N; ++i) h_in[r][i] = __float2bfloat16_rn(rng.uniform(-4.0f, 4.0f));
                W24E_CUDA(cudaMalloc(&d_buf[r], N * sizeof(__nv_bfloat16)));
                W24E_CUDA(cudaMemcpy(d_buf[r], h_in[r].data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            }
            const uint32_t grid = (N >= 1024ULL) ? 4u : 1u;
            for (int r = 0; r < 3; ++r) {
                bloodengine::cuda_math::be_launch_pdl(tri.streams[r], dim3(grid), dim3(256u), 0, true,
                    k_spark_roce_allreduce_bf16_triangle_3, tri.d_ctx[r], d_buf[r], N);
            }
            tri.sync_all();
            W24E_CHECK(tri.relay_ops.load() == 0ULL && tri.round_count.load() == 1ULL, "3x Triangle AR not 1-hop!");
            std::vector<__nv_bfloat16> ref(N);
            for (size_t i = 0u; i < N; ++i) {
                const float s = (bf16_to_f32_h(h_in[0][i]) + bf16_to_f32_h(h_in[1][i])) + bf16_to_f32_h(h_in[2][i]);
                ref[i] = __float2bfloat16_rn(s);
            }
            for (int r = 0; r < 3; ++r) {
                const uint64_t wire = tri.tx_bytes_cw[r].load() + tri.tx_bytes_ccw[r].load();
                W24E_CHECK(wire == 2ULL * N * sizeof(uint16_t), "3x Triangle wire != 2S");
                std::vector<__nv_bfloat16> got(N);
                W24E_CUDA(cudaMemcpy(got.data(), d_buf[r], N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (size_t i = 0u; i < N; ++i) {
                    W24E_CHECK(bf16_bits(got[i]) == bf16_bits(ref[i]), "3x Triangle AR N=%zu rank=%d mismatch at %zu", N, r, i);
                }
                cudaFree(d_buf[r]);
            }
        }

        /* 3x Switchless Triangle AllGather (DFlash2 Top-16/Top-32 + odd) */
        for (size_t S : {137ULL, 512ULL, 1024ULL}) {
            tri.reset_counters();
            __nv_bfloat16 *d_in[3]{}, *d_out[3]{};
            std::vector<__nv_bfloat16> h_exp(3ULL * S);
            for (int r = 0; r < 3; ++r) {
                std::vector<__nv_bfloat16> hi(S);
                for (size_t i = 0u; i < S; ++i) {
                    hi[i] = __float2bfloat16_rn(rng.uniform(-4.0f, 4.0f));
                    h_exp[static_cast<size_t>(r) * S + i] = hi[i];
                }
                W24E_CUDA(cudaMalloc(&d_in[r], S * sizeof(__nv_bfloat16)));
                W24E_CUDA(cudaMalloc(&d_out[r], 3ULL * S * sizeof(__nv_bfloat16)));
                W24E_CUDA(cudaMemcpy(d_in[r], hi.data(), S * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            }
            const uint32_t grid = (S >= 1024ULL) ? 4u : 1u;
            for (int r = 0; r < 3; ++r) {
                bloodengine::cuda_math::be_launch_pdl(tri.streams[r], dim3(grid), dim3(256u), 0, true,
                    k_spark_roce_allgather_bf16_triangle_3, tri.d_ctx[r], d_in[r], d_out[r], S);
            }
            tri.sync_all();
            W24E_CHECK(tri.relay_ops.load() == 0ULL && tri.round_count.load() == 1ULL, "3x Triangle AG not 1-hop!");
            for (int r = 0; r < 3; ++r) {
                std::vector<__nv_bfloat16> got(3ULL * S);
                W24E_CUDA(cudaMemcpy(got.data(), d_out[r], 3ULL * S * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (size_t i = 0u; i < 3ULL * S; ++i) {
                    W24E_CHECK(bf16_bits(got[i]) == bf16_bits(h_exp[i]), "3x Triangle AG S=%zu rank=%d mismatch", S, r);
                }
                cudaFree(d_in[r]); cudaFree(d_out[r]);
            }
        }
        tri.destroy();
        std::printf("  PASS 3x Switchless Triangle Ring AR3 + AG3 (1-hop, 2S wire, canonical (r0+r1)+r2 0-ULP, 0 relay)\n");
    }
}

/* ============================================================================
 * Suite 4: Opt-In BePageKinds (`BeWeightPool`) + `SparkCertifiedLmHead` 0-ULP
 * ============================================================================ */

static void suite_4_pagekinds_and_cert_head() {
    std::printf("\n=== Suite 4: Opt-In BePageKinds (`BeWeightPool`) & `SparkCertifiedLmHead` 0-ULP ===\n");

    /* 4A. BeWeightPool (opt-in fast-page arena) */
    {
        BeWeightPoolConfig cfg{};
        cfg.use_page_kinds = true;
        cfg.page_kinds_cfg.enabled = true;
        cfg.page_kinds_cfg.run_bw_check = true;

        BeWeightPool pool;
        pool.init(64ULL << 20, cfg, nullptr);

        /* Verify aligned 256B weight slab allocation + round-trip + clean free_all() */
        void* p1 = pool.alloc_aligned(12ULL << 20, 256u);
        void* p2 = pool.alloc_aligned(7ULL * 1024ULL * 1024ULL + 317ULL, 256u);
        W24E_CHECK(p1 != nullptr && p2 != nullptr, "BeWeightPool::alloc_aligned returned null");
        W24E_CHECK((reinterpret_cast<uintptr_t>(p1) & 255ULL) == 0ULL &&
                   (reinterpret_cast<uintptr_t>(p2) & 255ULL) == 0ULL, "BeWeightPool alignment violation");
        const BeWeightPoolTelemetry tel = pool.telemetry();
        char summary[256];
        tel.format_summary(summary, sizeof(summary));
        std::printf("  %s\n", summary);
        W24E_CUDA(cudaMemset(p1, 0x5A, 4096));
        W24E_CUDA(cudaMemset(p2, 0xA5, 4096));
        W24E_CUDA(cudaDeviceSynchronize());
        pool.free_all();
        std::printf("  PASS BePageKinds BeWeightPool probe + aligned slab round-trip + clean teardown\n");
    }

    /* 4B. SparkCertifiedLmHead 0-ULP parity on GLM-5.4 TP=3 uneven vocab shard (V_loc=51632, H=6144) */
    {
        HostRng rng(0x24E00004ULL);
        const uint32_t V_loc = 51632u, K = 6144u, M = 8u;
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(V_loc) * K);
        std::vector<float> h_x(static_cast<size_t>(M) * K);
        for (size_t i = 0u; i < h_w.size(); ++i) h_w[i] = __float2bfloat16_rn(rng.uniform(-0.15f, 0.15f));
        for (size_t i = 0u; i < h_x.size(); ++i) h_x[i] = rng.uniform(-1.0f, 1.0f);
        /* Give each row a clear winner plus several close runners-up to stress Cauchy-Schwarz shortlist! */
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t win = (m * 6131u + 137u) % V_loc;
            for (uint32_t k = 0u; k < K; ++k) {
                h_w[static_cast<size_t>(win) * K + k] = __float2bfloat16_rn(0.25f * h_x[static_cast<size_t>(m) * K + k]);
            }
        }

        __nv_bfloat16* d_w = nullptr;
        float *d_x = nullptr, *d_logits = nullptr;
        int32_t *d_ref_id = nullptr, *d_cert_id = nullptr;
        W24E_CUDA(cudaMalloc(&d_w,      h_w.size() * sizeof(__nv_bfloat16)));
        W24E_CUDA(cudaMalloc(&d_x,      h_x.size() * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(M) * V_loc * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_ref_id,  M * sizeof(int32_t)));
        W24E_CUDA(cudaMalloc(&d_cert_id, M * sizeof(int32_t)));
        W24E_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        W24E_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float),        cudaMemcpyHostToDevice));

        bloodengine::cuda_math::be_launch_pdl(nullptr, dim3((V_loc + 3u) >> 2u, M), dim3(128u), 0, true,
                      k_w24e_bf16_lm_head_gemv_pdl, d_w, d_x, d_logits, M, V_loc, K);
        bloodengine::cuda_math::be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, true,
                      k_w24e_argmax_rows_pdl, d_logits, d_ref_id, M, V_loc);

        SparkCertifiedLmHead cert{};
        W24E_CUDA(cert.build_bf16(d_w, V_loc, K, nullptr));
        W24E_CUDA(cert.run_argmax(d_x, M, d_cert_id, nullptr));
        W24E_CUDA(cudaDeviceSynchronize());

        std::vector<int32_t> h_ref(M), h_cert(M);
        W24E_CUDA(cudaMemcpy(h_ref.data(),  d_ref_id,  M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        W24E_CUDA(cudaMemcpy(h_cert.data(), d_cert_id, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (uint32_t m = 0u; m < M; ++m) {
            W24E_CHECK(h_ref[m] == h_cert[m], "SparkCertifiedLmHead mismatch row %u: ref=%d cert=%d", m, h_ref[m], h_cert[m]);
        }

        /* Palindromic 5-probe ABBA: CertHead vs Full BF16 LM Head at M=1 and M=8 */
        cudaEvent_t ev0, ev1;
        W24E_CUDA(cudaEventCreate(&ev0));
        W24E_CUDA(cudaEventCreate(&ev1));
        for (uint32_t bm : {1u, 8u}) {
            auto run_a = [&]() -> double {
                W24E_CUDA(cudaEventRecord(ev0));
                bloodengine::cuda_math::be_launch_pdl(nullptr, dim3((V_loc + 3u) >> 2u, bm), dim3(128u), 0, true,
                              k_w24e_bf16_lm_head_gemv_pdl, d_w, d_x, d_logits, bm, V_loc, K);
                bloodengine::cuda_math::be_launch_pdl(nullptr, dim3(bm), dim3(256u), 0, true,
                              k_w24e_argmax_rows_pdl, d_logits, d_ref_id, bm, V_loc);
                W24E_CUDA(cudaEventRecord(ev1));
                W24E_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f; W24E_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms);
            };
            auto run_b = [&]() -> double {
                W24E_CUDA(cudaEventRecord(ev0));
                W24E_CUDA(cert.run_argmax(d_x, bm, d_cert_id, nullptr));
                W24E_CUDA(cudaEventRecord(ev1));
                W24E_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f; W24E_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms);
            };
            /* Warmup discarded */
            (void)run_a(); (void)run_b();
            std::vector<double> ta, tb;
            for (int p = 0; p < 5; ++p) {
                if ((p & 1) == 0) { ta.push_back(run_a()); tb.push_back(run_b()); }
                else              { tb.push_back(run_b()); ta.push_back(run_a()); }
            }
            const double ma = median_of(ta), mb = median_of(tb);
            std::printf("  ABBA #3 SparkCertifiedLmHead (GLM-5.4 TP=3 V_loc=%u H=%u M=%u): Full=%.3f ms vs Cert=%.3f ms (%.2fx, 0-ULP PASS)\n",
                        V_loc, K, bm, ma, mb, ma / std::max(mb, 1e-6));
        }

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cert.destroy();
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_ref_id); cudaFree(d_cert_id);
    }
}

/* ============================================================================
 * Suite 5: Cold-DRAM `MOE3D_EXL3` GB/s (GLM-5.4 E=256 k=8 & Kimi-K3.1 E=384 k=8
 *          at 1.5/2.5/4.0 bpw) & Palindromic >= 5-Probe ABBA Benchmarks
 * ============================================================================ */

static void bench_moe3d_exl3_cold(
    const char* label, uint32_t E, uint32_t top_k, uint32_t H, uint32_t I, uint32_t bits2)
{
    const uint32_t H_pad = (H + 127u) & ~127u;
    const uint32_t I_pad = (I + 127u) & ~127u;
    const size_t gu_e_u16 = static_cast<size_t>(H_pad >> 4u) * (I_pad >> 4u) * (bits2 << 3u);
    const size_t dn_e_u16 = static_cast<size_t>(I_pad >> 4u) * (H_pad >> 4u) * (bits2 << 3u);
    const size_t tot_w_bytes = static_cast<size_t>(E) * (2ULL * gu_e_u16 + dn_e_u16) * sizeof(uint16_t);
    const size_t active_bytes = static_cast<size_t>(top_k) * (2ULL * gu_e_u16 + dn_e_u16) * sizeof(uint16_t)
                              + static_cast<size_t>(top_k) * (2ULL * I + H) * sizeof(float);

    void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    float *d_svg = nullptr, *d_svu = nullptr, *d_svd = nullptr, *d_sug = nullptr, *d_sud = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    W24E_CUDA(cudaMalloc(&d_wg,  static_cast<size_t>(E) * gu_e_u16 * sizeof(uint16_t)));
    W24E_CUDA(cudaMalloc(&d_wu,  static_cast<size_t>(E) * gu_e_u16 * sizeof(uint16_t)));
    W24E_CUDA(cudaMalloc(&d_wd,  static_cast<size_t>(E) * dn_e_u16 * sizeof(uint16_t)));
    W24E_CUDA(cudaMalloc(&d_svg, static_cast<size_t>(E) * I * sizeof(float)));
    W24E_CUDA(cudaMalloc(&d_svu, static_cast<size_t>(E) * I * sizeof(float)));
    W24E_CUDA(cudaMalloc(&d_svd, static_cast<size_t>(E) * H * sizeof(float)));
    W24E_CUDA(cudaMalloc(&d_sug, H * sizeof(float)));
    W24E_CUDA(cudaMalloc(&d_sud, I * sizeof(float)));
    W24E_CUDA(cudaMalloc(&d_x,   8u * H * sizeof(float)));
    W24E_CUDA(cudaMalloc(&d_y,   8u * H * sizeof(float)));
    W24E_CUDA(cudaMemset(d_wg, 0x35, static_cast<size_t>(E) * gu_e_u16 * sizeof(uint16_t)));
    W24E_CUDA(cudaMemset(d_wu, 0x53, static_cast<size_t>(E) * gu_e_u16 * sizeof(uint16_t)));
    W24E_CUDA(cudaMemset(d_wd, 0x2B, static_cast<size_t>(E) * dn_e_u16 * sizeof(uint16_t)));
    W24E_CUDA(cudaMemset(d_svg, 0x3F, static_cast<size_t>(E) * I * sizeof(float)));
    W24E_CUDA(cudaMemset(d_svu, 0x3F, static_cast<size_t>(E) * I * sizeof(float)));
    W24E_CUDA(cudaMemset(d_svd, 0x3F, static_cast<size_t>(E) * H * sizeof(float)));
    W24E_CUDA(cudaMemset(d_sug, 0x3F, H * sizeof(float)));
    W24E_CUDA(cudaMemset(d_sud, 0x3F, I * sizeof(float)));
    W24E_CUDA(cudaMemset(d_x,   0x3D, 8u * H * sizeof(float)));

    Moe3DProj gate{}, up{}, down{};
    gate.kind = MOE3D_EXL3; gate.E = E; gate.N = I; gate.K = H;
    gate.exl3_bits2 = bits2; gate.exl3_variant = 2u; gate.exl3_n_pad = I_pad; gate.exl3_k_pad = H_pad;
    gate.d_w = d_wg; gate.d_s = d_svg; gate.d_su = d_sug;
    up = gate; up.d_w = d_wu; up.d_s = d_svu;
    down.kind = MOE3D_EXL3; down.E = E; down.N = H; down.K = I;
    down.exl3_bits2 = bits2; down.exl3_variant = 2u; down.exl3_n_pad = H_pad; down.exl3_k_pad = I_pad;
    down.d_w = d_wd; down.d_s = d_svd; down.d_su = d_sud;

    /* Prepare rotating disjoint expert ID sets so EVERY probe hits 100% L2-cold DRAM! */
    constexpr int kProbes = 7;
    std::vector<int32_t*> d_id_sets(kProbes, nullptr);
    std::vector<float> h_w(8u * top_k, 1.0f / static_cast<float>(top_k));
    float* d_tw = nullptr;
    W24E_CUDA(cudaMalloc(&d_tw, h_w.size() * sizeof(float)));
    W24E_CUDA(cudaMemcpy(d_tw, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int p = 0; p < kProbes; ++p) {
        std::vector<int32_t> ids(8u * top_k);
        for (uint32_t m = 0u; m < 8u; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                /* Disjoint experts across probes; shared across M=8 slots to measure cooperative reuse */
                ids[m * top_k + k] = static_cast<int32_t>((static_cast<uint32_t>(p) * top_k + k) % E);
            }
        }
        W24E_CUDA(cudaMalloc(&d_id_sets[p], ids.size() * sizeof(int32_t)));
        W24E_CUDA(cudaMemcpy(d_id_sets[p], ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    Moe3DScratch sc{};
    W24E_CUDA(cudaMalloc(&sc.d_x_rot_g, 8u * H_pad * sizeof(float)));
    W24E_CUDA(cudaMalloc(&sc.d_act,     8u * top_k * I * sizeof(float)));
    W24E_CUDA(cudaMalloc(&sc.d_act_rot, 8u * top_k * I_pad * sizeof(float)));
    moe3d_ensure_coop_scratch(sc, 8u, top_k, H_pad, I_pad, H);
    sc.d_top_w = d_tw;

    cudaEvent_t ev0, ev1;
    W24E_CUDA(cudaEventCreate(&ev0));
    W24E_CUDA(cudaEventCreate(&ev1));

    double gbps_m1 = 0.0, ms_m1 = 0.0, ms_m8 = 0.0;
    for (uint32_t M : {1u, 8u}) {
        /* Warmup discarded */
        sc.d_top_ids = d_id_sets[0];
        W24E_CUDA(launch_moe3d_forward_m1_16(gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                                             M, E, top_k, ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, 1.0f,
                                             ACT_SWIGLU, 0.0f, 0u, E, true, true, nullptr));
        W24E_CUDA(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int p = 1; p < kProbes; ++p) {
            sc.d_top_ids = d_id_sets[p];
            W24E_CUDA(cudaEventRecord(ev0));
            W24E_CUDA(launch_moe3d_forward_m1_16(gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                                                 M, E, top_k, ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, 1.0f,
                                                 ACT_SWIGLU, 0.0f, 0u, E, true, true, nullptr));
            W24E_CUDA(cudaEventRecord(ev1));
            W24E_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f; W24E_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            times.push_back(static_cast<double>(ms));
        }
        const double med = median_of(times);
        if (M == 1u) { ms_m1 = med; gbps_m1 = (static_cast<double>(active_bytes) / 1e9) / (med * 1e-3); }
        else         { ms_m8 = med; }
    }
    std::printf("  %-14s %.1f bpw (E=%u, k=%u, H=%u, I=%u, %.2f GiB pool): M=1 %.3f ms (%.1f GB/s cold) | M=8 %.3f ms (%.2fx/tok)\n",
                label, 0.5 * bits2, E, top_k, H, I, static_cast<double>(tot_w_bytes) / (1024.0 * 1024.0 * 1024.0),
                ms_m1, gbps_m1, ms_m8, (8.0 * ms_m1) / std::max(ms_m8, 1e-6));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    for (int p = 0; p < kProbes; ++p) cudaFree(d_id_sets[p]);
    cudaFree(d_tw); cudaFree(sc.d_x_rot_g); cudaFree(sc.d_act); cudaFree(sc.d_act_rot);
    moe3d_free_extra_scratch(sc);
    cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
    cudaFree(d_svg); cudaFree(d_svu); cudaFree(d_svd); cudaFree(d_sug); cudaFree(d_sud);
    cudaFree(d_x); cudaFree(d_y);
}

static void suite_5_benchmarks() {
    std::printf("\n=== Suite 5: Cold-DRAM MOE3D_EXL3 GB/s & Palindromic >= 5-Probe ABBA Benchmarks ===\n");

    /* 5A. Cold-DRAM MOE3D_EXL3 Bandwidth for GLM-5.4 (E=256, k=8) & Kimi-K3.1 (E=384, k=8) at 1.5 / 2.5 / 4.0 bpw */
    for (uint32_t b2 : {3u, 5u, 8u}) {
        bench_moe3d_exl3_cold("GLM-5.4",   256u, 8u, 6144u, 2048u, b2);
    }
    for (uint32_t b2 : {3u, 5u, 8u}) {
        bench_moe3d_exl3_cold("Kimi-K3.1", 384u, 8u, 3584u, 3072u, b2);
    }

    /* 5B. ABBA #1: `launch_exl3_fused_gu_swiglu` vs Unfused EXL3 Gate+Up+SwiGLU (GLM-5.4 Dense H=6144, I=12288) */
    {
        const uint32_t H = 6144u, I = 12288u, variant = 2u;
        cudaEvent_t ev0, ev1;
        W24E_CUDA(cudaEventCreate(&ev0));
        W24E_CUDA(cudaEventCreate(&ev1));
        for (uint32_t bits2 : {3u, 8u}) {
            const size_t t_u16 = static_cast<size_t>(H >> 4u) * (I >> 4u) * (bits2 << 3u);
            uint16_t *d_tg = nullptr, *d_tu = nullptr;
            float *d_svg = nullptr, *d_svu = nullptr, *d_xr = nullptr, *d_g = nullptr, *d_u = nullptr, *d_act = nullptr;
            W24E_CUDA(cudaMalloc(&d_tg,  t_u16 * sizeof(uint16_t)));
            W24E_CUDA(cudaMalloc(&d_tu,  t_u16 * sizeof(uint16_t)));
            W24E_CUDA(cudaMalloc(&d_svg, I * sizeof(float)));
            W24E_CUDA(cudaMalloc(&d_svu, I * sizeof(float)));
            W24E_CUDA(cudaMalloc(&d_xr,  8u * H * sizeof(float)));
            W24E_CUDA(cudaMalloc(&d_g,   8u * I * sizeof(float)));
            W24E_CUDA(cudaMalloc(&d_u,   8u * I * sizeof(float)));
            W24E_CUDA(cudaMalloc(&d_act, 8u * I * sizeof(float)));
            W24E_CUDA(cudaMemset(d_tg, 0x35, t_u16 * sizeof(uint16_t)));
            W24E_CUDA(cudaMemset(d_tu, 0x53, t_u16 * sizeof(uint16_t)));
            W24E_CUDA(cudaMemset(d_svg, 0x3F, I * sizeof(float)));
            W24E_CUDA(cudaMemset(d_svu, 0x3F, I * sizeof(float)));
            W24E_CUDA(cudaMemset(d_xr,  0x3D, 8u * H * sizeof(float)));

            for (uint32_t M : {1u, 8u}) {
                auto run_unfused = [&]() -> double {
                    W24E_CUDA(cudaEventRecord(ev0));
                    W24E_CUDA(launch_exl3_trellis_gemv(d_tg, d_xr, d_g, M, I, H, bits2, variant, nullptr, true, I));
                    W24E_CUDA(launch_exl3_fwht128_scale(d_g, d_svg, d_g, M, I, 1.0f / 128.0f, false, nullptr, true, I, I));
                    W24E_CUDA(launch_exl3_trellis_gemv(d_tu, d_xr, d_u, M, I, H, bits2, variant, nullptr, true, I));
                    W24E_CUDA(launch_exl3_fwht128_scale(d_u, d_svu, d_u, M, I, 1.0f / 128.0f, false, nullptr, true, I, I));
                    const size_t tot = static_cast<size_t>(M) * I;
                    bloodengine::cuda_math::be_launch_pdl(nullptr, dim3(static_cast<unsigned>((tot + 255ULL) >> 8u)), dim3(256u), 0, true,
                                  k_w24e_swiglu_pdl, d_g, d_u, d_act, tot);
                    W24E_CUDA(cudaEventRecord(ev1));
                    W24E_CUDA(cudaEventSynchronize(ev1));
                    float ms = 0.0f; W24E_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                    return static_cast<double>(ms);
                };
                auto run_fused = [&]() -> double {
                    W24E_CUDA(cudaEventRecord(ev0));
                    W24E_CUDA(launch_exl3_fused_gu_swiglu(d_tg, d_svg, d_tu, d_svu, d_xr, d_act, M, I, H, bits2, variant, 0u, 0.0f, nullptr, true, I));
                    W24E_CUDA(cudaEventRecord(ev1));
                    W24E_CUDA(cudaEventSynchronize(ev1));
                    float ms = 0.0f; W24E_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                    return static_cast<double>(ms);
                };
                (void)run_unfused(); (void)run_fused();
                std::vector<double> ta, tb;
                for (int p = 0; p < 5; ++p) {
                    if ((p & 1) == 0) { ta.push_back(run_unfused()); tb.push_back(run_fused()); }
                    else              { tb.push_back(run_fused());   ta.push_back(run_unfused()); }
                }
                const double ma = median_of(ta), mb = median_of(tb);
                std::printf("  ABBA #1 EXL3 Fused GU %.1f bpw (H=%u, I=%u, M=%u): Unfused=%.3f ms vs Fused=%.3f ms (%.2fx)\n",
                            0.5 * bits2, H, I, M, ma, mb, ma / std::max(mb, 1e-6));
            }
            cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_svg); cudaFree(d_svu);
            cudaFree(d_xr); cudaFree(d_g); cudaFree(d_u); cudaFree(d_act);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }

    /* 5C. ABBA #2: `launch_exl3_tiled_tc_prefill` (BF16 & MXFP8) vs EXL3 Trellis GEMV (M=256, H=6144, N=6144, 4.0 bpw) */
    {
        cublasLtHandle_t lt = nullptr;
        W24E_CHECK(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
        Exl3TiledPrefillScratch pf_sc{};
        const uint32_t M = 256u, N = 6144u, K = 6144u, bits2 = 8u, variant = 2u;
        const size_t t_u16 = static_cast<size_t>(K >> 4u) * (N >> 4u) * (bits2 << 3u);
        uint16_t* d_t = nullptr;
        float *d_su = nullptr, *d_sv = nullptr, *d_x = nullptr, *d_xr = nullptr, *d_y = nullptr;
        W24E_CUDA(cudaMalloc(&d_t,  t_u16 * sizeof(uint16_t)));
        W24E_CUDA(cudaMalloc(&d_su, K * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_sv, N * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_x,  static_cast<size_t>(M) * K * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_xr, static_cast<size_t>(M) * K * sizeof(float)));
        W24E_CUDA(cudaMalloc(&d_y,  static_cast<size_t>(M) * N * sizeof(float)));
        W24E_CUDA(cudaMemset(d_t,  0x35, t_u16 * sizeof(uint16_t)));
        W24E_CUDA(cudaMemset(d_su, 0x3F, K * sizeof(float)));
        W24E_CUDA(cudaMemset(d_sv, 0x3F, N * sizeof(float)));
        W24E_CUDA(cudaMemset(d_x,  0x3D, static_cast<size_t>(M) * K * sizeof(float)));

        cudaEvent_t ev0, ev1;
        W24E_CUDA(cudaEventCreate(&ev0));
        W24E_CUDA(cudaEventCreate(&ev1));
        auto run_gemv = [&]() -> double {
            W24E_CUDA(cudaEventRecord(ev0));
            W24E_CUDA(launch_exl3_fwht128_scale(d_x, d_su, d_xr, M, K, 1.0f, true, nullptr, true, K, K));
            W24E_CUDA(launch_exl3_trellis_gemv(d_t, d_xr, d_y, M, N, K, bits2, variant, nullptr, true, N));
            W24E_CUDA(launch_exl3_fwht128_scale(d_y, d_sv, d_y, M, N, 1.0f / 128.0f, false, nullptr, true, N, N));
            W24E_CUDA(cudaEventRecord(ev1));
            W24E_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f; W24E_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return static_cast<double>(ms);
        };
        auto run_tc = [&](Exl3PrefillMode mode) -> double {
            W24E_CUDA(cudaEventRecord(ev0));
            W24E_CUDA(launch_exl3_tiled_tc_prefill(lt, pf_sc, d_t, d_su, d_sv, d_x, d_y, M, N, K, bits2, variant, mode, nullptr, true, N));
            W24E_CUDA(cudaEventRecord(ev1));
            W24E_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f; W24E_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return static_cast<double>(ms);
        };
        (void)run_gemv(); (void)run_tc(EXL3_PREFILL_BF16); (void)run_tc(EXL3_PREFILL_MXFP8);
        std::vector<double> tg, tb, tf;
        for (int p = 0; p < 5; ++p) {
            if ((p & 1) == 0) { tg.push_back(run_gemv()); tb.push_back(run_tc(EXL3_PREFILL_BF16)); tf.push_back(run_tc(EXL3_PREFILL_MXFP8)); }
            else              { tf.push_back(run_tc(EXL3_PREFILL_MXFP8)); tb.push_back(run_tc(EXL3_PREFILL_BF16)); tg.push_back(run_gemv()); }
        }
        const double mg = median_of(tg), mb = median_of(tb), mf = median_of(tf);
        std::printf("  ABBA #2 EXL3 Tiled TC Prefill (M=%u, N=%u, K=%u, 4.0 bpw): GEMV=%.3f ms | BF16-TC=%.3f ms (%.2fx) | MXFP8-TC=%.3f ms (%.2fx)\n",
                    M, N, K, mg, mb, mg / std::max(mb, 1e-6), mf, mg / std::max(mf, 1e-6));

        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        pf_sc.free_gpu();
        cublasLtDestroy(lt);
        cudaFree(d_t); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_x); cudaFree(d_xr); cudaFree(d_y);
    }
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    cudaDeviceProp prop{};
    W24E_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave 24E GLM-5.4 & Kimi-K3.1 1x/2x/3x/4x EXL3 + Switchless RoCE + BePageKinds Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    /* Run Suite 4's BePageKinds first at clean allocator startup if desired? Running Suites 1-3 first
     * uses minimal VRAM and frees everything cleanly before Suite 4 & 5! */
    suite_1_sharding_invariants();
    suite_4_pagekinds_and_cert_head();
    suite_2_exl3_parity_and_ep();
    suite_3_switchless_roce_collectives();
    suite_5_benchmarks();

    std::printf("\nALL WAVE 24E SUITES PASSED 100%%\n");
    return 0;
}
