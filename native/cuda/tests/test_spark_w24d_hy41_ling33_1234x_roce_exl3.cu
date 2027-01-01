/*
 * test_spark_w24d_hy41_ling33_1234x_roce_exl3.cu — Wave 24D Standalone 4-Arch Blackwell
 *   Verification & Palindromic ABBA Benchmark Suite for Hy4.1-Flash & Ling-3.3-Flash:
 *
 *   1. Hy4.1 (E=512, k=16, ACT_PRESILU_CLAMP10) & Ling-3.3 (E=256, k=8, ACT_SWIGLU &
 *      ACT_POSTSILU_CLAMP10) Native Stacked 3D EXL3 MoE (`MOE3D_EXL3`, 1.5/2.5/4.0 bpw):
 *        - Exact CPU FP64 reference parity on odd/unaligned H=317, I=317 & sharded EP slices
 *        - Literal 0-ULP Law-7 batch invariance across M=1 == M=4 == M=8 == M=16
 *        - GPU-native EXL3 grouped MoE prefill (M=137 odd, zero CPU dequant, <= 16 MiB scratch)
 *        - >= 3-probe cold-DRAM streaming GB/s on Hy4.1 (H=1536, I=1536, k=16) &
 *          Ling-3.3 (H=4096, I=1280, k=8) shapes
 *   2. Dense/Shared `MAT_EXL3` Fused Gate+Up+Act (`launch_exl3_fused_gu_swiglu`) +
 *      Zero-VRAM-Expansion L2-Tiled TC Prefill (`launch_exl3_tiled_tc_prefill`):
 *        - Exact CPU FP64 parity + Law-7 0-ULP M=1..16 + fused down-FWHT (`d_su_down`)
 *        - >= 3-probe palindromic ABBA benchmark (fused 1-launch vs unfused 5-launch) on
 *          Hy4.1 (13824x1536) & Ling-3.3 (10240x4096) shapes
 *   3. 1x/2x/3x/4x Balanced Sharding Invariants for Hy4.1 & Ling-3.3:
 *        - DSA/SWA/DFly/KDA/MLA heads, dense/MoE/shared intermediates, experts, and
 *          Block-16 cyclic vocab bijection (zero dropped or duplicated rows/experts)
 *   4. Wave 23 Switchless RoCE Collectives on Hy4.1 (1536/3072) & Ling-3.3 (4096) + Odd Shapes:
 *        - 3x Triangle Ring (`k_spark_roce_allgather_bf16_triangle_3` &
 *          `k_spark_roce_allreduce_bf16_triangle_3`): 1-hop, exact 2S wire, 0 relay,
 *          canonical (r0+r1)+r2 0-ULP including adversarial cancellation
 *        - 4x Relay-Free (`k_spark_roce_allgather_bf16_relayfree_4` &
 *          `k_spark_roce_reducescatter_fp32_paired_4`): exact 3S wire (-25% vs 4S), 0 relay,
 *          canonical ((r0+r1)+(r2+r3)) 0-ULP including adversarial cancellation
 *   5. Live GB10 `BeWeightPool` / `BePageKinds` Dual-Rank Arena Verification:
 *        - Single-kind slab probing, advisory fallback on oversized allocs, odd aligned sizes,
 *          telemetry summary, clean teardown, & >= 3-probe palindromic ABBA bandwidth check
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include "../spark/spark_roce_kernels.cu"
#include "../spark/spark_exl3_gguf.cuh"
#include "../spark/spark_moe_3d.cuh"
#include "../spark/spark_weight_pool.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

namespace {

namespace roce_ns = bloodengine::spark::roce;
namespace exl3_ns = bloodengine::spark::exl3;
namespace moe_ns  = bloodengine::spark::moe3d;
namespace pk_ns   = bloodengine::spark::page_kinds;

static int g_failures = 0;

#define W24D_CHECK(cond, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);                       \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define W24D_CUDA(call)                                                                         \
    do {                                                                                        \
        const cudaError_t _e = (call);                                                          \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "  [CUDA FAIL] %s:%d: %s (%d)\n",                              \
                         __FILE__, __LINE__, cudaGetErrorString(_e), static_cast<int>(_e));     \
            ++g_failures;                                                                       \
        }                                                                                       \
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
    float uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

static void fill_rand_u16(std::vector<uint16_t>& v, HostRng& rng) {
    for (auto& x : v) x = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);
}

static void fill_rand_f32(std::vector<float>& v, HostRng& rng, float lo, float hi) {
    for (auto& x : v) x = rng.uniform(lo, hi);
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(uint32_t));
    return u;
}

static uint16_t bf16_bits(__nv_bfloat16 b) {
    uint16_t u = 0u;
    std::memcpy(&u, &b, sizeof(uint16_t));
    return u;
}

static float bf16_to_f32(__nv_bfloat16 b) {
    const uint32_t fb = static_cast<uint32_t>(bf16_bits(b)) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &fb, sizeof(float));
    return f;
}

static bool bit_exact_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) return false;
    }
    return true;
}

static double rel_l2_err(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 1e-30) ? std::sqrt(num / den) : std::sqrt(num);
}

static float host_fp16_to_f32(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, sizeof(uint16_t));
    return __half2float(hh);
}

static uint16_t host_f32_to_fp16(float f) {
    __half hh = __float2half_rn(f);
    uint16_t u = 0u;
    std::memcpy(&u, &hh, sizeof(uint16_t));
    return u;
}

/* Exact host EXL3 codebook decoder matching device across all 65,536 states */
static float host_exl3_codebook(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant == 2u) {
        const uint32_t p = x * 0x83dcd12du;
        const uint32_t s = (p & 0xFFu) + ((p >> 8u) & 0xFFu) +
                           ((p >> 16u) & 0xFFu) + ((p >> 24u) & 0xFFu);
        const float v = static_cast<float>(8388608u + s) * 0.00676727294921875f - 56771.453125f;
        return host_fp16_to_f32(host_f32_to_fp16(v));
    }
    const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
    const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    const float f0 = host_fp16_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
    const float f1 = host_fp16_to_f32(static_cast<uint16_t>(h >> 16u));
    return host_fp16_to_f32(host_f32_to_fp16(f0 + f1));
}

static void host_fwht128_f64(double* v) {
    for (uint32_t len = 1u; len < 128u; len <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

static void host_exl3_decode_tile16(
    const uint16_t* tile_u16, uint32_t bits2, uint32_t variant, double out_w[16][16])
{
    const uint32_t n_u32     = bits2 << 2u;
    const uint32_t ring_bits = bits2 << 7u;
    std::vector<uint32_t> ring(n_u32 + 1u, 0u);
    for (uint32_t i = 0u; i < n_u32; ++i) {
        ring[i] = static_cast<uint32_t>(tile_u16[2u * i]) |
                  (static_cast<uint32_t>(tile_u16[2u * i + 1u]) << 16u);
    }
    ring[n_u32] = ring[0];
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t tc0  = lane >> 2u;
        const uint32_t koff = (lane & 3u) << 1u;
        const uint32_t ib   = lane << 3u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t end   = ((ib + j + 1u) * bits2) >> 1u;
            const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
            const uint32_t wi    = start >> 5u;
            const uint32_t bit   = start & 31u;
            const uint64_t comb  = (static_cast<uint64_t>(ring[wi]) << 32u) |
                                   static_cast<uint64_t>(ring[wi + 1u]);
            const uint16_t st    = static_cast<uint16_t>((comb >> (48u - bit)) & 0xFFFFu);
            const double val     = static_cast<double>(host_exl3_codebook(st, variant));
            const uint32_t tc    = tc0 + ((j >= 4u) ? 8u : 0u);
            const uint32_t kloc  = koff + ((j & 2u) ? 8u : 0u) + (j & 1u);
            out_w[kloc][tc]      = val;
        }
    }
}

static void host_exl3_ref_fp64(
    const std::vector<uint16_t>& trellis,
    const std::vector<float>&    su,
    const std::vector<float>&    sv,
    const std::vector<float>&    x_in,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K_pad, uint32_t K_in,
    uint32_t bits2, uint32_t variant,
    std::vector<double>& y_out)
{
    const uint32_t tk    = K_pad >> 4u;
    const uint32_t tn    = N_pad >> 4u;
    const uint32_t words = bits2 << 3u;
    std::vector<double> x_rot(static_cast<size_t>(M) * K_pad, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K_in; ++k) {
            const double s_in = su.empty() ? 1.0 : static_cast<double>(su[k]);
            x_rot[static_cast<size_t>(m) * K_pad + k] =
                static_cast<double>(x_in[static_cast<size_t>(m) * K_in + k]) * s_in;
        }
        for (uint32_t b = 0u; b < K_pad; b += 128u) {
            host_fwht128_f64(&x_rot[static_cast<size_t>(m) * K_pad + b]);
        }
    }
    std::vector<double> y_pre(static_cast<size_t>(M) * N_pad, 0.0);
    for (uint32_t tki = 0u; tki < tk; ++tki) {
        for (uint32_t tni = 0u; tni < tn; ++tni) {
            double wt[16][16];
            const size_t off = (static_cast<size_t>(tki) * tn + tni) * words;
            host_exl3_decode_tile16(&trellis[off], bits2, variant, wt);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t c = 0u; c < 16u; ++c) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        acc += wt[k][c] * x_rot[static_cast<size_t>(m) * K_pad + (tki << 4u) + k];
                    }
                    y_pre[static_cast<size_t>(m) * N_pad + (tni << 4u) + c] += acc;
                }
            }
        }
    }
    y_out.assign(static_cast<size_t>(M) * N_out, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t b = 0u; b < N_pad; b += 128u) {
            host_fwht128_f64(&y_pre[static_cast<size_t>(m) * N_pad + b]);
        }
        for (uint32_t n = 0u; n < N_out; ++n) {
            const double sc = sv.empty() ? 1.0 : static_cast<double>(sv[n]);
            y_out[static_cast<size_t>(m) * N_out + n] =
                y_pre[static_cast<size_t>(m) * N_pad + n] * sc * (1.0 / 128.0);
        }
    }
}

static double host_eval_act_f64(double g, double u, uint32_t act_kind, double clamp_lim) {
    auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
    if (act_kind == 3u) {
        /* ACT_POSTSILU_CLAMP10 (Ling-3.3 L64..71): min(silu(g), lim) * clamp(u, -lim, lim) */
        double s = silu(g);
        if (clamp_lim > 0.0) {
            s = std::min(s, clamp_lim);
            u = std::max(-clamp_lim, std::min(clamp_lim, u));
        }
        return s * u;
    }
    if (act_kind == 2u || clamp_lim > 0.0) {
        /* ACT_PRESILU_CLAMP10 (Hy4.1): silu(min(g, lim)) * clamp(u, -lim, lim) */
        if (clamp_lim > 0.0) {
            g = std::min(g, clamp_lim);
            u = std::max(-clamp_lim, std::min(clamp_lim, u));
        }
    }
    return silu(g) * u;
}

static inline void host_dma_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

/* ============================================================================
 * Strict Single-Exit PDL Helper Kernels (0 Stack, 0 Spills)
 * ============================================================================ */
__global__ __launch_bounds__(256, 4) void k_w24d_unfused_act_pdl(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float*       __restrict__ out,
    uint32_t n,
    uint32_t act_kind,
    float    clamp_lim)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        float uv = u[i];
        float y = 0.0f;
        if (act_kind == 3u) {
            float s = gv / (1.0f + expf(-gv));
            if (clamp_lim > 0.0f) {
                s  = fminf(s, clamp_lim);
                uv = fminf(fmaxf(uv, -clamp_lim), clamp_lim);
            }
            y = s * uv;
        } else {
            if ((act_kind == 2u || clamp_lim > 0.0f) && clamp_lim > 0.0f) {
                gv = fminf(gv, clamp_lim);
                uv = fminf(fmaxf(uv, -clamp_lim), clamp_lim);
            }
            y = (gv / (1.0f + expf(-gv))) * uv;
        }
        out[i] = y;
    }
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w24d_gather_rows_f32_pdl(
    const float*   __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    float*         __restrict__ dst,
    uint32_t m_e,
    uint32_t cols)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r < m_e && c < cols) {
        const uint32_t t = static_cast<uint32_t>(tok_idx[r]);
        dst[static_cast<size_t>(r) * cols + c] = src[static_cast<size_t>(t) * cols + c];
    }
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w24d_scatter_add_weighted_f32_pdl(
    const float*   __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    const float*   __restrict__ weights,
    float*         __restrict__ dst,
    uint32_t m_e,
    uint32_t cols)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r < m_e && c < cols) {
        const uint32_t t = static_cast<uint32_t>(tok_idx[r]);
        dst[static_cast<size_t>(t) * cols + c] +=
            src[static_cast<size_t>(r) * cols + c] * weights[r];
    }
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w24d_stream_read_f32_pdl(
    const uint4* __restrict__ buf,
    float*       __restrict__ sink,
    size_t       n_vec4)
{
    BE_PDL_ENTRY();
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    uint32_t acc = 0u;
    for (; idx < n_vec4; idx += stride) {
        const uint4 v = buf[idx];
        acc ^= (v.x + v.y) ^ (v.z + v.w);
    }
    if (acc == 0xDEADBEEFu && threadIdx.x == 0u && blockIdx.x == 0u) {
        sink[0] = static_cast<float>(acc);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * Strict Switchless Ring / Triangle Single-GPU Emulator (Zero Cross-Host I/O!)
 * ============================================================================ */
template <int W>
struct SimSwitchlessRing {
    static_assert(W == 3 || W == 4, "SimSwitchlessRing supports W=3 or W=4");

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
            W24D_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_ctx[r]), sizeof(BeRoceGpuCtx), cudaHostAllocMapped));
            std::memset(h_ctx[r], 0, sizeof(BeRoceGpuCtx));
            W24D_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ctx[r]), h_ctx[r], 0));
            W24D_CUDA(cudaMalloc(&d_bar[r], 8 * sizeof(uint32_t)));
            W24D_CUDA(cudaMemset(d_bar[r], 0, 8 * sizeof(uint32_t)));
            h_ctx[r]->d_bar         = d_bar[r];
            h_ctx[r]->rank          = static_cast<uint32_t>(r);
            h_ctx[r]->world_size    = static_cast<uint32_t>(W);
            h_ctx[r]->num_cw_rails  = 1u;
            h_ctx[r]->num_ccw_rails = 1u;
            h_ctx[r]->buf_bytes     = buf_bytes;
            for (int s = 0; s < 4; ++s) {
                W24D_CUDA(cudaHostAlloc(&h_send[r][s], buf_bytes, cudaHostAllocMapped));
                std::memset(h_send[r][s], 0, buf_bytes);
                W24D_CUDA(cudaHostGetDevicePointer(&d_send[r][s], h_send[r][s], 0));
                h_ctx[r]->d_send[s] = d_send[r][s];
                for (int p = 0; p < 3; ++p) {
                    W24D_CUDA(cudaHostAlloc(&h_recv[r][s][p], buf_bytes, cudaHostAllocMapped));
                    std::memset(h_recv[r][s][p], 0, buf_bytes);
                    W24D_CUDA(cudaHostGetDevicePointer(&d_recv[r][s][p], h_recv[r][s][p], 0));
                    h_ctx[r]->d_recv[s][p] = d_recv[r][s][p];
                }
            }
            W24D_CUDA(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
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
                if (rdy <= cur_seq) {
                    all_ready = false;
                    break;
                }
            }
            if (!all_ready) {
                std::this_thread::yield();
                continue;
            }

            const uint64_t next_seq = cur_seq + 1ULL;
            const uint32_t q        = static_cast<uint32_t>((next_seq - 1ULL) & 3ULL);
            const uint32_t op       = __atomic_load_n(const_cast<const uint32_t*>(&h_ctx[0]->ring_op[q]), __ATOMIC_ACQUIRE);
            const int      slot     = static_cast<int>(__atomic_load_n(const_cast<const uint32_t*>(&h_ctx[0]->ring_slot[q]), __ATOMIC_ACQUIRE) & 3u);
            const size_t   nbytes   = static_cast<size_t>(__atomic_load_n(const_cast<const uint32_t*>(&h_ctx[0]->ring_nbytes[q]), __ATOMIC_ACQUIRE));

            host_dma_fence();

            if (op == roce_ns::kRoceOpDirectBidirSame) {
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
            } else if (op == roce_ns::kRoceOpDirectBidirSplit && W == 4) {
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
            } else if ((op == roce_ns::kRoceOpDirectPairEdge || op == roce_ns::kRoceOpDirectCrossEdge) && W == 4) {
                for (int r = 0; r < 4; ++r) {
                    const bool is_even = ((r & 1) == 0);
                    const bool use_cw  = (op == roce_ns::kRoceOpDirectPairEdge) ? is_even : !is_even;
                    const int  peer    = use_cw ? ((r + 1) & 3) : ((r + 3) & 3);
                    const int  dst_p   = use_cw ? 1 : 0;
                    if (nbytes > 0ULL) {
                        std::memcpy(h_recv[peer][slot][dst_p], h_send[r][slot], nbytes);
                    }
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
        for (int r = 0; r < W; ++r) {
            W24D_CUDA(cudaStreamSynchronize(streams[r]));
        }
    }

    void destroy() {
        stop.store(true, std::memory_order_release);
        for (int r = 0; r < W; ++r) {
            if (h_ctx[r]) {
                __atomic_store_n(const_cast<uint32_t*>(&h_ctx[r]->fault), 1u, __ATOMIC_RELEASE);
            }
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
 * SUITE 1: Hy4.1 & Ling-3.3 `MOE3D_EXL3` Parity, Law-7 0-ULP, Odd Grouped
 *          Prefill (M=137), & Cold-DRAM GB/s
 * ============================================================================ */
static void test_suite_1_hy41_ling33_moe3d_exl3() {
    std::printf("\n[Suite 1] Hy4.1 (E=512,k=16) & Ling-3.3 (E=256,k=8) MOE3D_EXL3 (1.5/2.5/4.0 bpw)...\n");
    HostRng rng(0x24D10001ULL);

    struct MoeCase {
        const char*          name;
        uint32_t             E_full;
        uint32_t             ep_start;
        uint32_t             ep_end;
        uint32_t             top_k;
        uint32_t             H;
        uint32_t             I;
        uint32_t             bits2;
        uint32_t             variant;
        moe_ns::Moe3DActKind act;
        float                clamp_lim;
    };

    const MoeCase cases[] = {
        {"Hy4.1  1.5bpw odd(H=317,I=317,EP3x)", 12u, 4u, 8u, 4u, 317u, 317u, 3u, 2u, moe_ns::ACT_PRESILU_CLAMP10,  10.0f},
        {"Hy4.1  2.5bpw odd(H=317,I=317,EP4x)", 12u, 3u, 6u, 4u, 317u, 317u, 5u, 1u, moe_ns::ACT_PRESILU_CLAMP10,  10.0f},
        {"Hy4.1  4.0bpw odd(H=317,I=317,EP1x)",  8u, 0u, 8u, 4u, 317u, 317u, 8u, 0u, moe_ns::ACT_PRESILU_CLAMP10,  10.0f},
        {"Ling33 1.5bpw odd(H=317,I=317,L4..63)", 12u, 4u, 8u, 4u, 317u, 317u, 3u, 2u, moe_ns::ACT_SWIGLU,           0.0f},
        {"Ling33 2.5bpw odd(H=317,I=317,L64..71)",12u, 0u, 4u, 4u, 317u, 317u, 5u, 0u, moe_ns::ACT_POSTSILU_CLAMP10, 10.0f},
        {"Ling33 4.0bpw odd(H=317,I=317,L64..71)", 8u, 2u, 6u, 4u, 317u, 317u, 8u, 2u, moe_ns::ACT_POSTSILU_CLAMP10, 10.0f},
    };

    const uint32_t M_max = 16u;
    for (const auto& tc : cases) {
        const uint32_t E_loc = tc.ep_end - tc.ep_start;
        const uint32_t H_pad = (tc.H + 127u) & ~127u;
        const uint32_t I_pad = (tc.I + 127u) & ~127u;
        const size_t gu_e_u16 = static_cast<size_t>(H_pad >> 4u) * (I_pad >> 4u) * (tc.bits2 << 3u);
        const size_t dn_e_u16 = static_cast<size_t>(I_pad >> 4u) * (H_pad >> 4u) * (tc.bits2 << 3u);

        std::vector<uint16_t> h_wg(E_loc * gu_e_u16), h_wu(E_loc * gu_e_u16), h_wd(E_loc * dn_e_u16);
        std::vector<float> h_svg(E_loc * tc.I), h_svu(E_loc * tc.I), h_svd(E_loc * tc.H);
        std::vector<float> h_sug(tc.H), h_sud(E_loc * tc.I), h_x(M_max * tc.H);
        std::vector<int32_t> h_tids(M_max * tc.top_k);
        std::vector<float> h_tw(M_max * tc.top_k);

        fill_rand_u16(h_wg, rng); fill_rand_u16(h_wu, rng); fill_rand_u16(h_wd, rng);
        fill_rand_f32(h_svg, rng, -1.0f, 1.0f); fill_rand_f32(h_svu, rng, -1.0f, 1.0f);
        fill_rand_f32(h_svd, rng, -1.0f, 1.0f); fill_rand_f32(h_sug, rng, -1.0f, 1.0f);
        fill_rand_f32(h_sud, rng, -1.0f, 1.0f); fill_rand_f32(h_x, rng, -1.0f, 1.0f);
        for (uint32_t m = 0u; m < M_max; ++m) {
            for (uint32_t k = 0u; k < tc.top_k; ++k) {
                h_tids[m * tc.top_k + k] = static_cast<int32_t>((m * 3u + k * 2u) % tc.E_full);
                h_tw[m * tc.top_k + k]   = rng.uniform(0.1f, 0.7f);
            }
        }

        /* Exact CPU FP64 reference */
        std::vector<double> ref_y(M_max * tc.H, 0.0);
        for (uint32_t m = 0u; m < M_max; ++m) {
            std::vector<float> xm(h_x.begin() + m * tc.H, h_x.begin() + (m + 1u) * tc.H);
            for (uint32_t k = 0u; k < tc.top_k; ++k) {
                const int32_t gid = h_tids[m * tc.top_k + k];
                if (gid < static_cast<int32_t>(tc.ep_start) || gid >= static_cast<int32_t>(tc.ep_end)) continue;
                const uint32_t le = static_cast<uint32_t>(gid) - tc.ep_start;
                std::vector<uint16_t> tg(h_wg.begin() + le * gu_e_u16, h_wg.begin() + (le + 1u) * gu_e_u16);
                std::vector<uint16_t> tu(h_wu.begin() + le * gu_e_u16, h_wu.begin() + (le + 1u) * gu_e_u16);
                std::vector<uint16_t> td(h_wd.begin() + le * dn_e_u16, h_wd.begin() + (le + 1u) * dn_e_u16);
                std::vector<float> svg(h_svg.begin() + le * tc.I, h_svg.begin() + (le + 1u) * tc.I);
                std::vector<float> svu(h_svu.begin() + le * tc.I, h_svu.begin() + (le + 1u) * tc.I);
                std::vector<float> svd(h_svd.begin() + le * tc.H, h_svd.begin() + (le + 1u) * tc.H);
                std::vector<float> sud(h_sud.begin() + le * tc.I, h_sud.begin() + (le + 1u) * tc.I);
                std::vector<double> gv, uv, dv;
                host_exl3_ref_fp64(tg, h_sug, svg, xm, 1u, I_pad, tc.I, H_pad, tc.H, tc.bits2, tc.variant, gv);
                host_exl3_ref_fp64(tu, h_sug, svu, xm, 1u, I_pad, tc.I, H_pad, tc.H, tc.bits2, tc.variant, uv);
                std::vector<float> act(tc.I);
                for (uint32_t i = 0u; i < tc.I; ++i) {
                    act[i] = static_cast<float>(host_eval_act_f64(gv[i], uv[i], static_cast<uint32_t>(tc.act), tc.clamp_lim));
                }
                host_exl3_ref_fp64(td, sud, svd, act, 1u, H_pad, tc.H, I_pad, tc.I, tc.bits2, tc.variant, dv);
                for (uint32_t d = 0u; d < tc.H; ++d) {
                    ref_y[m * tc.H + d] += dv[d] * static_cast<double>(h_tw[m * tc.top_k + k]);
                }
            }
        }

        moe_ns::Moe3DProj gate{}, up{}, down{};
        gate.kind = moe_ns::MOE3D_EXL3; gate.E = E_loc; gate.N = tc.I; gate.K = tc.H;
        gate.exl3_bits2 = tc.bits2; gate.exl3_variant = tc.variant;
        gate.exl3_n_pad = I_pad; gate.exl3_k_pad = H_pad;
        up = gate;
        down.kind = moe_ns::MOE3D_EXL3; down.E = E_loc; down.N = tc.H; down.K = tc.I;
        down.exl3_bits2 = tc.bits2; down.exl3_variant = tc.variant;
        down.exl3_n_pad = H_pad; down.exl3_k_pad = I_pad;
        down.exl3_su_per_expert = 1u;

        void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        float *d_svg = nullptr, *d_svu = nullptr, *d_svd = nullptr, *d_sug = nullptr, *d_sud = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        W24D_CUDA(cudaMalloc(&d_wg, E_loc * gu_e_u16 * sizeof(uint16_t)));
        W24D_CUDA(cudaMalloc(&d_wu, E_loc * gu_e_u16 * sizeof(uint16_t)));
        W24D_CUDA(cudaMalloc(&d_wd, E_loc * dn_e_u16 * sizeof(uint16_t)));
        W24D_CUDA(cudaMalloc(&d_svg, E_loc * tc.I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_svu, E_loc * tc.I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_svd, E_loc * tc.H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_sug, tc.H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_sud, E_loc * tc.I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_x, M_max * tc.H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_y, M_max * tc.H * sizeof(float)));

        W24D_CUDA(cudaMemcpy(d_wg, h_wg.data(), E_loc * gu_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_wu, h_wu.data(), E_loc * gu_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_wd, h_wd.data(), E_loc * dn_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_svg, h_svg.data(), E_loc * tc.I * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_svu, h_svu.data(), E_loc * tc.I * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_svd, h_svd.data(), E_loc * tc.H * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_sug, h_sug.data(), tc.H * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_sud, h_sud.data(), E_loc * tc.I * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_x, h_x.data(), M_max * tc.H * sizeof(float), cudaMemcpyHostToDevice));
        gate.d_w = d_wg; gate.d_s = d_svg; gate.d_su = d_sug;
        up.d_w   = d_wu; up.d_s   = d_svu; up.d_su   = d_sug;
        down.d_w = d_wd; down.d_s = d_svd; down.d_su = d_sud;

        moe_ns::Moe3DScratch sc{};
        W24D_CUDA(cudaMalloc(&sc.d_top_ids, M_max * tc.top_k * sizeof(int32_t)));
        W24D_CUDA(cudaMalloc(&sc.d_top_w,   M_max * tc.top_k * sizeof(float)));
        W24D_CUDA(cudaMalloc(&sc.d_x_rot_g, M_max * H_pad * sizeof(float)));
        W24D_CUDA(cudaMalloc(&sc.d_act,     M_max * tc.top_k * tc.I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&sc.d_act_rot, M_max * tc.top_k * I_pad * sizeof(float)));
        W24D_CUDA(cudaMemcpy(sc.d_top_ids, h_tids.data(), M_max * tc.top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(sc.d_top_w,   h_tw.data(),   M_max * tc.top_k * sizeof(float),   cudaMemcpyHostToDevice));
        moe_ns::moe3d_ensure_coop_scratch(sc, M_max, tc.top_k, H_pad, I_pad, tc.H);

        W24D_CUDA(moe_ns::launch_moe3d_forward_m1_16(
            gate, up, down, d_x, nullptr, nullptr, d_y, sc,
            1u, tc.E_full, tc.top_k, moe_ns::ROUTE_SOFTMAX_TOPK, 1u, 1u, 1.0f,
            tc.act, tc.clamp_lim, tc.ep_start, tc.ep_end, true, true, nullptr));
        std::vector<float> h_y1(tc.H);
        W24D_CUDA(cudaMemcpy(h_y1.data(), d_y, tc.H * sizeof(float), cudaMemcpyDeviceToHost));

        for (uint32_t M : {2u, 4u, 7u, 8u, 16u}) {
            W24D_CUDA(moe_ns::launch_moe3d_forward_m1_16(
                gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                M, tc.E_full, tc.top_k, moe_ns::ROUTE_SOFTMAX_TOPK, 1u, 1u, 1.0f,
                tc.act, tc.clamp_lim, tc.ep_start, tc.ep_end, true, true, nullptr));
            std::vector<float> h_ym(M * tc.H);
            W24D_CUDA(cudaMemcpy(h_ym.data(), d_y, M * tc.H * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> row0(h_ym.begin(), h_ym.begin() + tc.H);
            W24D_CHECK(bit_exact_f32(h_y1, row0), "%s Law-7 0-ULP M=%u mismatch", tc.name, M);
            if (M == 16u) {
                const double err = rel_l2_err(h_ym, ref_y);
                W24D_CHECK(err < 1e-4, "%s FP64 rel_l2=%.3e", tc.name, err);
                std::printf("  [PASS] %-40s | FP64 rel_l2=%.3e | Law-7 M=1..16: 0-ULP\n", tc.name, err);
            }
        }

        moe_ns::moe3d_free_extra_scratch(sc);
        cudaFree(sc.d_top_ids); cudaFree(sc.d_top_w); cudaFree(sc.d_x_rot_g);
        cudaFree(sc.d_act); cudaFree(sc.d_act_rot);
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
        cudaFree(d_svg); cudaFree(d_svu); cudaFree(d_svd);
        cudaFree(d_sug); cudaFree(d_sud); cudaFree(d_x); cudaFree(d_y);
    }

    /* GPU-native EXL3 grouped MoE prefill (odd M=137, zero CPU dequant, <= 16 MiB scratch) */
    {
        cublasLtHandle_t lt = nullptr;
        W24D_CHECK(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
        exl3_ns::Exl3TiledPrefillScratch psc{};

        const uint32_t M = 137u, E = 6u, top_k = 2u, H = 256u, I = 384u, I_pad = 384u, bits2 = 5u, variant = 2u;
        const size_t gu_e_u16 = static_cast<size_t>(H >> 4u) * (I_pad >> 4u) * (bits2 << 3u);
        const size_t dn_e_u16 = static_cast<size_t>(I_pad >> 4u) * (H >> 4u) * (bits2 << 3u);

        std::vector<uint16_t> h_wg(E * gu_e_u16), h_wu(E * gu_e_u16), h_wd(E * dn_e_u16);
        std::vector<float> h_svg(E * I), h_svu(E * I), h_svd(E * H), h_sug(H), h_sud(E * I), h_x(M * H);
        std::vector<int32_t> h_tids(M * top_k);
        std::vector<float> h_tw(M * top_k);
        fill_rand_u16(h_wg, rng); fill_rand_u16(h_wu, rng); fill_rand_u16(h_wd, rng);
        fill_rand_f32(h_svg, rng, -0.8f, 0.8f); fill_rand_f32(h_svu, rng, -0.8f, 0.8f);
        fill_rand_f32(h_svd, rng, -0.8f, 0.8f); fill_rand_f32(h_sug, rng, -1.0f, 1.0f);
        fill_rand_f32(h_sud, rng, -1.0f, 1.0f); fill_rand_f32(h_x, rng, -0.8f, 0.8f);
        for (uint32_t m = 0u; m < M; ++m) {
            h_tids[m * 2u]      = static_cast<int32_t>(m % E);
            h_tids[m * 2u + 1u] = static_cast<int32_t>((m + 2u) % E);
            h_tw[m * 2u]        = 0.6f;
            h_tw[m * 2u + 1u]   = 0.4f;
        }

        /* Exact FP64 reference */
        std::vector<double> ref_y(M * H, 0.0);
        for (uint32_t e = 0u; e < E; ++e) {
            std::vector<int32_t> etoks;
            std::vector<float> ewts;
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    if (h_tids[m * top_k + k] == static_cast<int32_t>(e)) {
                        etoks.push_back(static_cast<int32_t>(m));
                        ewts.push_back(h_tw[m * top_k + k]);
                    }
                }
            }
            const uint32_t me = static_cast<uint32_t>(etoks.size());
            if (me == 0u) continue;
            std::vector<float> xe(me * H);
            for (uint32_t r = 0u; r < me; ++r) {
                std::memcpy(&xe[r * H], &h_x[static_cast<size_t>(etoks[r]) * H], H * sizeof(float));
            }
            std::vector<uint16_t> tg(h_wg.begin() + e * gu_e_u16, h_wg.begin() + (e + 1u) * gu_e_u16);
            std::vector<uint16_t> tu(h_wu.begin() + e * gu_e_u16, h_wu.begin() + (e + 1u) * gu_e_u16);
            std::vector<uint16_t> td(h_wd.begin() + e * dn_e_u16, h_wd.begin() + (e + 1u) * dn_e_u16);
            std::vector<float> svg(h_svg.begin() + e * I, h_svg.begin() + (e + 1u) * I);
            std::vector<float> svu(h_svu.begin() + e * I, h_svu.begin() + (e + 1u) * I);
            std::vector<float> svd(h_svd.begin() + e * H, h_svd.begin() + (e + 1u) * H);
            std::vector<float> sud(h_sud.begin() + e * I, h_sud.begin() + (e + 1u) * I);
            std::vector<double> gv, uv, dv;
            host_exl3_ref_fp64(tg, h_sug, svg, xe, me, I_pad, I, H, H, bits2, variant, gv);
            host_exl3_ref_fp64(tu, h_sug, svu, xe, me, I_pad, I, H, H, bits2, variant, uv);
            std::vector<float> act(me * I);
            for (size_t i = 0; i < act.size(); ++i) {
                act[i] = static_cast<float>(host_eval_act_f64(gv[i], uv[i], 2u, 10.0));
            }
            host_exl3_ref_fp64(td, sud, svd, act, me, H, H, I_pad, I, bits2, variant, dv);
            for (uint32_t r = 0u; r < me; ++r) {
                const uint32_t t = static_cast<uint32_t>(etoks[r]);
                for (uint32_t d = 0u; d < H; ++d) {
                    ref_y[t * H + d] += dv[r * H + d] * static_cast<double>(ewts[r]);
                }
            }
        }

        uint16_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        float *d_svg = nullptr, *d_svu = nullptr, *d_svd = nullptr, *d_sug = nullptr, *d_sud = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_ex = nullptr, *d_eg = nullptr, *d_eu = nullptr, *d_ey = nullptr, *d_ew = nullptr;
        int32_t* d_et = nullptr;
        W24D_CUDA(cudaMalloc(&d_wg, E * gu_e_u16 * sizeof(uint16_t)));
        W24D_CUDA(cudaMalloc(&d_wu, E * gu_e_u16 * sizeof(uint16_t)));
        W24D_CUDA(cudaMalloc(&d_wd, E * dn_e_u16 * sizeof(uint16_t)));
        W24D_CUDA(cudaMalloc(&d_svg, E * I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_svu, E * I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_svd, E * H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_sug, H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_sud, E * I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_x, M * H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_y, M * H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_ex, M * H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_eg, M * I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_eu, M * I * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_ey, M * H * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_et, M * sizeof(int32_t)));
        W24D_CUDA(cudaMalloc(&d_ew, M * sizeof(float)));
        W24D_CUDA(cudaMemcpy(d_wg, h_wg.data(), E * gu_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_wu, h_wu.data(), E * gu_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_wd, h_wd.data(), E * dn_e_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_svg, h_svg.data(), E * I * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_svu, h_svu.data(), E * I * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_svd, h_svd.data(), E * H * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_sug, h_sug.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_sud, h_sud.data(), E * I * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_x, h_x.data(), M * H * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemset(d_y, 0, M * H * sizeof(float)));

        for (uint32_t e = 0u; e < E; ++e) {
            std::vector<int32_t> etoks;
            std::vector<float> ewts;
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    if (h_tids[m * top_k + k] == static_cast<int32_t>(e)) {
                        etoks.push_back(static_cast<int32_t>(m));
                        ewts.push_back(h_tw[m * top_k + k]);
                    }
                }
            }
            const uint32_t me = static_cast<uint32_t>(etoks.size());
            if (me == 0u) continue;
            W24D_CUDA(cudaMemcpy(d_et, etoks.data(), me * sizeof(int32_t), cudaMemcpyHostToDevice));
            W24D_CUDA(cudaMemcpy(d_ew, ewts.data(), me * sizeof(float), cudaMemcpyHostToDevice));
            W24D_CUDA(exl3_ns::be_launch_pdl(nullptr, dim3((H + 255u) >> 8u, me), dim3(256u), 0, true,
                                             k_w24d_gather_rows_f32_pdl, d_x, d_et, d_ex, me, H));
            W24D_CUDA(exl3_ns::launch_exl3_tiled_tc_prefill(
                lt, psc, d_wg + e * gu_e_u16, d_sug, d_svg + e * I, d_ex, d_eg,
                me, I_pad, H, bits2, variant, exl3_ns::EXL3_PREFILL_BF16, nullptr, true, I));
            W24D_CUDA(exl3_ns::launch_exl3_tiled_tc_prefill(
                lt, psc, d_wu + e * gu_e_u16, d_sug, d_svu + e * I, d_ex, d_eu,
                me, I_pad, H, bits2, variant, exl3_ns::EXL3_PREFILL_BF16, nullptr, true, I));
            W24D_CUDA(exl3_ns::be_launch_pdl(nullptr, dim3((me * I + 255u) >> 8u), dim3(256u), 0, true,
                                             k_w24d_unfused_act_pdl, d_eg, d_eu, d_eg, me * I, 2u, 10.0f));
            W24D_CUDA(exl3_ns::launch_exl3_tiled_tc_prefill(
                lt, psc, d_wd + e * dn_e_u16, d_sud + e * I, d_svd + e * H, d_eg, d_ey,
                me, H, I_pad, bits2, variant, exl3_ns::EXL3_PREFILL_BF16, nullptr, true, H));
            W24D_CUDA(exl3_ns::be_launch_pdl(nullptr, dim3((H + 255u) >> 8u, me), dim3(256u), 0, true,
                                             k_w24d_scatter_add_weighted_f32_pdl, d_ey, d_et, d_ew, d_y, me, H));
        }

        std::vector<float> got_y(M * H);
        W24D_CUDA(cudaMemcpy(got_y.data(), d_y, M * H * sizeof(float), cudaMemcpyDeviceToHost));
        const double err_pf = rel_l2_err(got_y, ref_y);
        W24D_CHECK(err_pf < 2.0e-2, "GPU EXL3 grouped MoE prefill M=137 rel_l2=%.4f", err_pf);
        W24D_CHECK(psc.total_allocated_bytes() <= (16ULL << 20), "Prefill scratch exceeded 16 MiB");
        std::printf("  [PASS] GPU-native EXL3 Grouped MoE Prefill (M=137, H=256, I=384, 2.5bpw): FP64 rel_l2=%.4f, scratch=%.2f MiB\n",
                    err_pf, psc.total_allocated_bytes() / 1048576.0);

        psc.free_gpu();
        cublasLtDestroy(lt);
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_svg); cudaFree(d_svu);
        cudaFree(d_svd); cudaFree(d_sug); cudaFree(d_sud); cudaFree(d_x); cudaFree(d_y);
        cudaFree(d_ex); cudaFree(d_eg); cudaFree(d_eu); cudaFree(d_ey); cudaFree(d_et); cudaFree(d_ew);
    }

    /* Cold-DRAM Streaming GB/s for Hy4.1 (H=1536, I=1536, k=16) & Ling-3.3 (H=4096, I=1280, k=8) */
    struct ColdBenchSpec {
        const char* name;
        uint32_t    H;
        uint32_t    I;
        uint32_t    top_k;
        uint32_t    E_pool;
        moe_ns::Moe3DActKind act;
        float       clamp_lim;
    };
    const ColdBenchSpec bench_specs[] = {
        {"Hy4.1  (H=1536,I=1536,k=16)", 1536u, 1536u, 16u, 64u, moe_ns::ACT_PRESILU_CLAMP10,  10.0f},
        {"Ling33 (H=4096,I=1280,k=8) ", 4096u, 1280u,  8u, 32u, moe_ns::ACT_POSTSILU_CLAMP10, 10.0f},
    };
    cudaEvent_t ev0, ev1;
    W24D_CUDA(cudaEventCreate(&ev0)); W24D_CUDA(cudaEventCreate(&ev1));
    for (const auto& sp : bench_specs) {
        const uint32_t rounds = sp.E_pool / sp.top_k;
        for (uint32_t bits2 : {3u, 5u, 8u}) {
            const size_t e_u16 = static_cast<size_t>(sp.H >> 4u) * (sp.I >> 4u) * (bits2 << 3u);
            const size_t e_bytes = e_u16 * sizeof(uint16_t);
            moe_ns::Moe3DProj gate{}, up{}, down{};
            gate.kind = moe_ns::MOE3D_EXL3; gate.E = sp.E_pool; gate.N = sp.I; gate.K = sp.H;
            gate.exl3_bits2 = bits2; gate.exl3_variant = 2u; gate.exl3_n_pad = sp.I; gate.exl3_k_pad = sp.H;
            up = gate;
            down.kind = moe_ns::MOE3D_EXL3; down.E = sp.E_pool; down.N = sp.H; down.K = sp.I;
            down.exl3_bits2 = bits2; down.exl3_variant = 2u; down.exl3_n_pad = sp.H; down.exl3_k_pad = sp.I;

            void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
            void *d_sg = nullptr, *d_su_s = nullptr, *d_sd = nullptr;
            float *d_sug = nullptr, *d_sud = nullptr;
            W24D_CUDA(cudaMalloc(&d_wg, static_cast<size_t>(sp.E_pool) * e_bytes));
            W24D_CUDA(cudaMalloc(&d_wu, static_cast<size_t>(sp.E_pool) * e_bytes));
            W24D_CUDA(cudaMalloc(&d_wd, static_cast<size_t>(sp.E_pool) * e_bytes));
            W24D_CUDA(cudaMalloc(&d_sg, static_cast<size_t>(sp.E_pool) * sp.I * sizeof(float)));
            W24D_CUDA(cudaMalloc(&d_su_s, static_cast<size_t>(sp.E_pool) * sp.I * sizeof(float)));
            W24D_CUDA(cudaMalloc(&d_sd, static_cast<size_t>(sp.E_pool) * sp.H * sizeof(float)));
            W24D_CUDA(cudaMalloc(&d_sug, sp.H * sizeof(float)));
            W24D_CUDA(cudaMalloc(&d_sud, sp.I * sizeof(float)));
            W24D_CUDA(cudaMemset(d_wg, 0x2A, static_cast<size_t>(sp.E_pool) * e_bytes));
            W24D_CUDA(cudaMemset(d_wu, 0x3B, static_cast<size_t>(sp.E_pool) * e_bytes));
            W24D_CUDA(cudaMemset(d_wd, 0x4C, static_cast<size_t>(sp.E_pool) * e_bytes));
            W24D_CUDA(cudaMemset(d_sg, 0, static_cast<size_t>(sp.E_pool) * sp.I * sizeof(float)));
            W24D_CUDA(cudaMemset(d_su_s, 0, static_cast<size_t>(sp.E_pool) * sp.I * sizeof(float)));
            W24D_CUDA(cudaMemset(d_sd, 0, static_cast<size_t>(sp.E_pool) * sp.H * sizeof(float)));
            W24D_CUDA(cudaMemset(d_sug, 0, sp.H * sizeof(float)));
            W24D_CUDA(cudaMemset(d_sud, 0, sp.I * sizeof(float)));
            gate.d_w = d_wg; gate.d_s = d_sg;   gate.d_su = d_sug;
            up.d_w   = d_wu; up.d_s   = d_su_s; up.d_su   = d_sug;
            down.d_w = d_wd; down.d_s = d_sd;   down.d_su = d_sud;

            float *d_x = nullptr, *d_y = nullptr;
            W24D_CUDA(cudaMalloc(&d_x, sp.H * sizeof(float)));
            W24D_CUDA(cudaMalloc(&d_y, sp.H * sizeof(float)));
            W24D_CUDA(cudaMemset(d_x, 0, sp.H * sizeof(float)));

            std::vector<int32_t*> d_tids_r(rounds, nullptr);
            float* d_tw = nullptr;
            W24D_CUDA(cudaMalloc(&d_tw, sp.top_k * sizeof(float)));
            std::vector<float> h_tw(sp.top_k, 1.0f / static_cast<float>(sp.top_k));
            W24D_CUDA(cudaMemcpy(d_tw, h_tw.data(), sp.top_k * sizeof(float), cudaMemcpyHostToDevice));
            for (uint32_t r = 0u; r < rounds; ++r) {
                std::vector<int32_t> h_id(sp.top_k);
                for (uint32_t k = 0u; k < sp.top_k; ++k) h_id[k] = static_cast<int32_t>(r * sp.top_k + k);
                W24D_CUDA(cudaMalloc(&d_tids_r[r], sp.top_k * sizeof(int32_t)));
                W24D_CUDA(cudaMemcpy(d_tids_r[r], h_id.data(), sp.top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
            }

            moe_ns::Moe3DScratch sc{};
            sc.d_top_w = d_tw;
            W24D_CUDA(cudaMalloc(&sc.d_x_rot_g, sp.H * sizeof(float)));
            W24D_CUDA(cudaMalloc(&sc.d_act,     sp.top_k * sp.I * sizeof(float)));
            W24D_CUDA(cudaMalloc(&sc.d_act_rot, sp.top_k * sp.I * sizeof(float)));
            moe_ns::moe3d_ensure_coop_scratch(sc, 1u, sp.top_k, sp.H, sp.I, sp.H);

            const uint32_t iters = 3u; /* 3 full pool sweeps (>100 MiB cold DRAM per sweep) */
            auto run_sweep = [&]() -> double {
                W24D_CUDA(cudaEventRecord(ev0));
                for (uint32_t it = 0u; it < iters; ++it) {
                    for (uint32_t r = 0u; r < rounds; ++r) {
                        sc.d_top_ids = d_tids_r[r];
                        W24D_CUDA(moe_ns::launch_moe3d_forward_m1_16(
                            gate, up, down, d_x, nullptr, nullptr, d_y, sc,
                            1u, sp.E_pool, sp.top_k, moe_ns::ROUTE_SOFTMAX_TOPK, 1u, 1u, 1.0f,
                            sp.act, sp.clamp_lim, 0u, sp.E_pool, true, true, nullptr));
                    }
                }
                W24D_CUDA(cudaEventRecord(ev1));
                W24D_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                W24D_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                const double total_bytes = static_cast<double>(iters) * sp.E_pool * 3.0 * e_bytes;
                return (total_bytes / 1.0e9) / (static_cast<double>(ms) * 1.0e-3);
            };

            /* Warmup discarded, then 5 probes -> median reported */
            (void)run_sweep();
            std::vector<double> gbps;
            for (int p = 0; p < 5; ++p) gbps.push_back(run_sweep());
            const double med_gbps = median_of(gbps);
            std::printf("  [BENCH] MOE3D_EXL3 %s %.1f bpw M=1 cold-DRAM: %.2f GB/s (median of 5)\n",
                        sp.name, 0.5 * bits2, med_gbps);
            W24D_CHECK(med_gbps > 120.0, "MOE3D_EXL3 %s %.1f bpw cold GB/s too low: %.2f", sp.name, 0.5 * bits2, med_gbps);

            moe_ns::moe3d_free_extra_scratch(sc);
            cudaFree(sc.d_x_rot_g); cudaFree(sc.d_act); cudaFree(sc.d_act_rot);
            for (auto* p : d_tids_r) cudaFree(p);
            cudaFree(d_tw); cudaFree(d_x); cudaFree(d_y);
            cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
            cudaFree(d_sg); cudaFree(d_su_s); cudaFree(d_sd);
            cudaFree(d_sug); cudaFree(d_sud);
        }
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

/* ============================================================================
 * SUITE 2: Dense/Shared EXL3 Fused Gate+Up+Act & Tiled TC Prefill + ABBA
 * ============================================================================ */
static void test_suite_2_exl3_fused_gu_and_abba() {
    std::printf("\n[Suite 2] Dense/Shared MAT_EXL3 Fused Gate+Up+Act + Palindromic ABBA...\n");
    HostRng rng(0x24D20002ULL);

    /* 2a. Exact FP64 parity + Law-7 0-ULP M=1..16 across all 3 activations & odd N=317 */
    for (uint32_t act_kind : {0u, 2u, 3u}) {
        const uint32_t bits2 = (act_kind == 0u) ? 3u : ((act_kind == 2u) ? 5u : 8u);
        const uint32_t variant = (act_kind == 2u) ? 0u : 2u;
        const float clamp_lim = (act_kind == 0u) ? 0.0f : 10.0f;
        const uint32_t N_pad = 384u, N_out = 317u, K = 512u, M_max = 16u;
        const size_t n_u16 = static_cast<size_t>(K >> 4u) * (N_pad >> 4u) * (bits2 << 3u);

        std::vector<uint16_t> h_tg(n_u16), h_tu(n_u16);
        std::vector<float> h_su(K), h_svg(N_out), h_svu(N_out), h_sud(N_out), h_x(M_max * K);
        fill_rand_u16(h_tg, rng); fill_rand_u16(h_tu, rng);
        fill_rand_f32(h_su, rng, -1.0f, 1.0f); fill_rand_f32(h_svg, rng, -1.0f, 1.0f);
        fill_rand_f32(h_svu, rng, -1.0f, 1.0f); fill_rand_f32(h_sud, rng, -1.0f, 1.0f);
        fill_rand_f32(h_x, rng, -1.0f, 1.0f);

        std::vector<double> g_ref, u_ref;
        host_exl3_ref_fp64(h_tg, h_su, h_svg, h_x, 1u, N_pad, N_out, K, K, bits2, variant, g_ref);
        host_exl3_ref_fp64(h_tu, h_su, h_svu, h_x, 1u, N_pad, N_out, K, K, bits2, variant, u_ref);
        std::vector<double> act_ref(N_out);
        for (uint32_t i = 0u; i < N_out; ++i) {
            act_ref[i] = host_eval_act_f64(g_ref[i], u_ref[i], act_kind, clamp_lim);
        }

        uint16_t *d_tg = nullptr, *d_tu = nullptr;
        float *d_su = nullptr, *d_svg = nullptr, *d_svu = nullptr, *d_sud = nullptr;
        float *d_x = nullptr, *d_xrot = nullptr, *d_out = nullptr, *d_rot = nullptr;
        W24D_CUDA(cudaMalloc(&d_tg, n_u16 * sizeof(uint16_t)));
        W24D_CUDA(cudaMalloc(&d_tu, n_u16 * sizeof(uint16_t)));
        W24D_CUDA(cudaMalloc(&d_su, K * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_svg, N_out * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_svu, N_out * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_sud, N_out * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_x, M_max * K * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_xrot, M_max * K * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_out, M_max * N_out * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_rot, M_max * N_pad * sizeof(float)));
        W24D_CUDA(cudaMemcpy(d_tg, h_tg.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_tu, h_tu.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_su, h_su.data(), K * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_svg, h_svg.data(), N_out * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_svu, h_svu.data(), N_out * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_sud, h_sud.data(), N_out * sizeof(float), cudaMemcpyHostToDevice));
        W24D_CUDA(cudaMemcpy(d_x, h_x.data(), M_max * K * sizeof(float), cudaMemcpyHostToDevice));

        W24D_CUDA(exl3_ns::launch_exl3_fwht128_scale(d_x, d_su, d_xrot, M_max, K, 1.0f, true, nullptr, true));
        W24D_CUDA(exl3_ns::launch_exl3_fused_gu_swiglu(
            d_tg, d_svg, d_tu, d_svu, d_xrot, d_out, 1u, N_pad, K, bits2, variant,
            act_kind, clamp_lim, nullptr, true, N_out, d_sud, d_rot, true));
        std::vector<float> h_o1(N_out), h_r1(N_pad);
        W24D_CUDA(cudaMemcpy(h_o1.data(), d_out, N_out * sizeof(float), cudaMemcpyDeviceToHost));
        W24D_CUDA(cudaMemcpy(h_r1.data(), d_rot, N_pad * sizeof(float), cudaMemcpyDeviceToHost));
        const double l2 = rel_l2_err(h_o1, act_ref);
        W24D_CHECK(l2 < 1e-5, "Fused EXL3 GU act=%u rel_l2=%.3e", act_kind, l2);

        for (uint32_t M : {4u, 8u, 16u}) {
            W24D_CUDA(exl3_ns::launch_exl3_fused_gu_swiglu(
                d_tg, d_svg, d_tu, d_svu, d_xrot, d_out, M, N_pad, K, bits2, variant,
                act_kind, clamp_lim, nullptr, true, N_out, d_sud, d_rot, true));
            std::vector<float> h_om(N_out), h_rm(N_pad);
            W24D_CUDA(cudaMemcpy(h_om.data(), d_out, N_out * sizeof(float), cudaMemcpyDeviceToHost));
            W24D_CUDA(cudaMemcpy(h_rm.data(), d_rot, N_pad * sizeof(float), cudaMemcpyDeviceToHost));
            W24D_CHECK(bit_exact_f32(h_o1, h_om), "Fused EXL3 GU act=%u Law-7 M=%u out mismatch", act_kind, M);
            W24D_CHECK(bit_exact_f32(h_r1, h_rm), "Fused EXL3 GU act=%u Law-7 M=%u rot mismatch", act_kind, M);
        }
        std::printf("  [PASS] Fused EXL3 GU %.1f bpw act=%u odd(N=317,K=512) | FP64 rel_l2=%.3e | Law-7 M=1..16 + down-FWHT: 0-ULP\n",
                    0.5 * bits2, act_kind, l2);

        cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_su); cudaFree(d_svg);
        cudaFree(d_svu); cudaFree(d_sud); cudaFree(d_x); cudaFree(d_xrot);
        cudaFree(d_out); cudaFree(d_rot);
    }

    /* 2b. Palindromic >= 3-probe ABBA Benchmark: Fused 1-Launch vs Unfused 5-Launch
     *     on real Hy4.1 dense (13824x1536) and Ling-3.3 dense (10240x4096) shapes */
    struct DenseAbba {
        const char* name;
        uint32_t    N;
        uint32_t    K;
        uint32_t    bits2;
        uint32_t    act_kind;
        float       clamp_lim;
    };
    const DenseAbba abbas[] = {
        {"Hy4.1  dense (13824x1536) 2.5bpw", 13824u, 1536u, 5u, 2u, 10.0f},
        {"Ling33 dense (10240x4096) 2.5bpw", 10240u, 4096u, 5u, 0u,  0.0f},
        {"Ling33 dense (10240x4096) 4.0bpw", 10240u, 4096u, 8u, 3u, 10.0f},
    };
    cudaEvent_t ev0, ev1;
    W24D_CUDA(cudaEventCreate(&ev0)); W24D_CUDA(cudaEventCreate(&ev1));
    for (const auto& ab : abbas) {
        const size_t one_bytes  = static_cast<size_t>(ab.K >> 4u) * (ab.N >> 4u) * (ab.bits2 << 3u) * sizeof(uint16_t);
        const size_t pair_bytes = 2u * one_bytes;
        const uint32_t slots    = std::max<uint32_t>(2u, static_cast<uint32_t>((96ULL << 20) / pair_bytes) + 1u);
        uint16_t* d_pool = nullptr;
        float *d_xr = nullptr, *d_sv = nullptr, *d_out = nullptr, *d_gp = nullptr, *d_up = nullptr, *d_g = nullptr, *d_u = nullptr;
        W24D_CUDA(cudaMalloc(&d_pool, static_cast<size_t>(slots) * pair_bytes));
        W24D_CUDA(cudaMemset(d_pool, 0x3C, static_cast<size_t>(slots) * pair_bytes));
        W24D_CUDA(cudaMalloc(&d_xr,  8u * ab.K * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_sv,  ab.N * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_out, 8u * ab.N * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_gp,  8u * ab.N * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_up,  8u * ab.N * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_g,   8u * ab.N * sizeof(float)));
        W24D_CUDA(cudaMalloc(&d_u,   8u * ab.N * sizeof(float)));
        W24D_CUDA(cudaMemset(d_xr, 0, 8u * ab.K * sizeof(float)));
        W24D_CUDA(cudaMemset(d_sv, 0, ab.N * sizeof(float)));
        const size_t stride_u16 = pair_bytes / sizeof(uint16_t);
        const size_t half_u16   = one_bytes  / sizeof(uint16_t);

        const uint32_t M = 1u;
        auto run_unfused = [&]() -> double {
            W24D_CUDA(cudaEventRecord(ev0));
            for (uint32_t s = 0u; s < slots; ++s) {
                const uint16_t* pg = d_pool + s * stride_u16;
                const uint16_t* pu = pg + half_u16;
                W24D_CUDA(exl3_ns::launch_exl3_trellis_gemv(pg, d_xr, d_gp, M, ab.N, ab.K, ab.bits2, 2u, nullptr, true));
                W24D_CUDA(exl3_ns::launch_exl3_trellis_gemv(pu, d_xr, d_up, M, ab.N, ab.K, ab.bits2, 2u, nullptr, true));
                W24D_CUDA(exl3_ns::launch_exl3_fwht128_scale(d_gp, d_sv, d_g, M, ab.N, 1.0f / 128.0f, false, nullptr, true));
                W24D_CUDA(exl3_ns::launch_exl3_fwht128_scale(d_up, d_sv, d_u, M, ab.N, 1.0f / 128.0f, false, nullptr, true));
                W24D_CUDA(exl3_ns::be_launch_pdl(nullptr, dim3((M * ab.N + 255u) >> 8u), dim3(256u), 0, true,
                                                 k_w24d_unfused_act_pdl, d_g, d_u, d_out, M * ab.N, ab.act_kind, ab.clamp_lim));
            }
            W24D_CUDA(cudaEventRecord(ev1));
            W24D_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            W24D_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return static_cast<double>(ms) * 1000.0 / static_cast<double>(slots);
        };
        auto run_fused = [&]() -> double {
            W24D_CUDA(cudaEventRecord(ev0));
            for (uint32_t s = 0u; s < slots; ++s) {
                const uint16_t* pg = d_pool + s * stride_u16;
                const uint16_t* pu = pg + half_u16;
                W24D_CUDA(exl3_ns::launch_exl3_fused_gu_swiglu(
                    pg, d_sv, pu, d_sv, d_xr, d_out, M, ab.N, ab.K, ab.bits2, 2u,
                    ab.act_kind, ab.clamp_lim, nullptr, true));
            }
            W24D_CUDA(cudaEventRecord(ev1));
            W24D_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            W24D_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return static_cast<double>(ms) * 1000.0 / static_cast<double>(slots);
        };

        /* Warmup discarded, then 3x palindromic ABBA (6 probes each) */
        (void)run_unfused(); (void)run_fused();
        std::vector<double> us_a, us_b;
        for (int r = 0; r < 3; ++r) {
            us_a.push_back(run_unfused());
            us_b.push_back(run_fused());
            us_b.push_back(run_fused());
            us_a.push_back(run_unfused());
        }
        const double med_a = median_of(us_a);
        const double med_b = median_of(us_b);
        const double gbps_b = (static_cast<double>(pair_bytes) / 1.0e9) / (med_b * 1.0e-6);
        std::printf("  [ABBA]  %-34s M=1: unfused=%.1f us vs fused=%.1f us (%.2fx, %.2f GB/s)\n",
                    ab.name, med_a, med_b, med_a / med_b, gbps_b);
        W24D_CHECK(med_b < med_a, "ABBA %s fused expected faster than unfused", ab.name);

        cudaFree(d_pool); cudaFree(d_xr); cudaFree(d_sv); cudaFree(d_out);
        cudaFree(d_gp); cudaFree(d_up); cudaFree(d_g); cudaFree(d_u);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

/* ============================================================================
 * SUITE 3: 1x/2x/3x/4x Balanced Sharding Invariants for Hy4.1 & Ling-3.3
 * ============================================================================ */
static void tp_partition_exact(uint32_t total, uint32_t tp_rank, uint32_t tp_ws,
                               uint32_t& start, uint32_t& count, uint32_t unit = 1u) {
    const uint32_t blocks = total / unit;
    const uint32_t base   = blocks / tp_ws;
    const uint32_t rem    = blocks % tp_ws;
    const uint32_t b_cnt  = base + (tp_rank < rem ? 1u : 0u);
    const uint32_t b_off  = tp_rank * base + std::min(tp_rank, rem);
    start = b_off * unit;
    count = b_cnt * unit;
}

static uint32_t b16_local_rows_exact(uint32_t full_rows, uint32_t tp_rank, uint32_t tp_ws) {
    if (tp_ws <= 1u || (full_rows & 15u) != 0u) return full_rows;
    const uint32_t nblk = full_rows >> 4u;
    return ((nblk / tp_ws) + (tp_rank < (nblk % tp_ws) ? 1u : 0u)) << 4u;
}

static void verify_partition_cover(const char* label, uint32_t total, uint32_t tp_ws, uint32_t unit) {
    W24D_CHECK((total % unit) == 0u, "%s total=%u not divisible by unit=%u", label, total, unit);
    uint32_t cursor = 0u;
    uint32_t min_c = UINT32_MAX, max_c = 0u;
    for (uint32_t r = 0u; r < tp_ws; ++r) {
        uint32_t s = 0u, c = 0u;
        tp_partition_exact(total, r, tp_ws, s, c, unit);
        W24D_CHECK(s == cursor, "%s TP=%u rank=%u gap/overlap: start=%u expected=%u", label, tp_ws, r, s, cursor);
        W24D_CHECK((c % unit) == 0u, "%s TP=%u rank=%u count=%u not aligned to %u", label, tp_ws, r, c, unit);
        cursor += c;
        min_c = std::min(min_c, c);
        max_c = std::max(max_c, c);
    }
    W24D_CHECK(cursor == total, "%s TP=%u sum=%u != total=%u", label, tp_ws, cursor, total);
    W24D_CHECK((max_c - min_c) <= unit, "%s TP=%u imbalanced: min=%u max=%u unit=%u", label, tp_ws, min_c, max_c, unit);
}

static void verify_b16_vocab_bijection(const char* label, uint32_t vocab, uint32_t tp_ws) {
    std::vector<uint32_t> rank_rows(tp_ws, 0u);
    uint32_t sum_rows = 0u;
    for (uint32_t r = 0u; r < tp_ws; ++r) {
        rank_rows[r] = b16_local_rows_exact(vocab, r, tp_ws);
        sum_rows += rank_rows[r];
    }
    W24D_CHECK(sum_rows == vocab, "%s TP=%u vocab sum=%u != %u", label, tp_ws, sum_rows, vocab);
    std::vector<uint8_t> seen(vocab, 0u);
    for (uint32_t r = 0u; r < tp_ws; ++r) {
        const uint32_t nblk_loc = rank_rows[r] >> 4u;
        for (uint32_t lb = 0u; lb < nblk_loc; ++lb) {
            const uint32_t gb = lb * tp_ws + r;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint32_t tok = (gb << 4u) + j;
                W24D_CHECK(tok < vocab, "%s TP=%u out-of-range tok=%u", label, tp_ws, tok);
                W24D_CHECK(seen[tok] == 0u, "%s TP=%u duplicate tok=%u", label, tp_ws, tok);
                seen[tok] = 1u;
            }
        }
    }
    for (uint32_t t = 0u; t < vocab; ++t) {
        W24D_CHECK(seen[t] == 1u, "%s TP=%u dropped tok=%u", label, tp_ws, t);
    }
}

static void test_suite_3_1234x_sharding_invariants() {
    std::printf("\n[Suite 3] 1x/2x/3x/4x Balanced Sharding Invariants (Hy4.1 & Ling-3.3)...\n");
    for (uint32_t tp : {1u, 2u, 3u, 4u}) {
        /* Hy4.1-Flash exact model dimensions */
        verify_partition_cover("Hy41.DSA_H",      32u, tp, 1u);
        verify_partition_cover("Hy41.SWA_H",      64u, tp, 1u);
        verify_partition_cover("Hy41.DFly_H",     32u, tp, 1u);
        verify_partition_cover("Hy41.dense_I", 13824u, tp, 128u);
        verify_partition_cover("Hy41.moe_I",    1536u, tp, 128u);
        verify_partition_cover("Hy41.shared_I", 1536u, tp, 128u);
        verify_partition_cover("Hy41.dfly_I",   9216u, tp, 128u);
        verify_partition_cover("Hy41.E512",      512u, tp, 1u);
        verify_b16_vocab_bijection("Hy41.V120832", 120832u, tp);

        /* Ling-3.3-Flash exact model dimensions */
        verify_partition_cover("L33.MLA_H",       64u, tp, 1u);
        verify_partition_cover("L33.KDA_H",       64u, tp, 1u);
        verify_partition_cover("L33.dense_I",  10240u, tp, 128u);
        verify_partition_cover("L33.shared_I",  2560u, tp, 128u);
        verify_partition_cover("L33.E256",       256u, tp, 1u);
        verify_partition_cover("L33.E512",       512u, tp, 1u);
        verify_partition_cover("L33.DSpark128",  128u, tp, 1u);
        verify_b16_vocab_bijection("L33.V157184", 157184u, tp);

        std::printf("  [PASS] TP=%ux: Hy4.1 (32/64H, 13824/1536I, 512E, 120832V) & "
                    "Ling-3.3 (64H, 10240I, 256/512E, 128E DSpark, 157184V) exact 0-drop/0-dup cover\n", tp);
    }

    /* Explicit 3x spot-check matching runtime formulas */
    uint32_t s = 0u, c = 0u;
    tp_partition_exact(32u, 2u, 3u, s, c, 1u);
    W24D_CHECK(s == 22u && c == 10u, "Hy41 3x DSA rank2 expected [22, +10), got [%u, +%u)", s, c);
    tp_partition_exact(64u, 2u, 3u, s, c, 1u);
    W24D_CHECK(s == 43u && c == 21u, "L33 3x KDA/MLA rank2 expected [43, +21), got [%u, +%u)", s, c);
    tp_partition_exact(256u, 0u, 3u, s, c, 1u);
    W24D_CHECK(s == 0u && c == 86u, "L33 3x E256 rank0 expected [0, +86), got [%u, +%u)", s, c);
    W24D_CHECK(b16_local_rows_exact(120832u, 0u, 3u) == 40288u &&
               b16_local_rows_exact(120832u, 2u, 3u) == 40272u, "Hy41 3x B16 vocab split mismatch");
    W24D_CHECK(b16_local_rows_exact(157184u, 0u, 3u) == 52400u &&
               b16_local_rows_exact(157184u, 2u, 3u) == 52384u, "L33 3x B16 vocab split mismatch");
}

/* ============================================================================
 * SUITE 4: Wave 23 Switchless RoCE 3x Triangle & 4x Relay-Free on Hy4.1/L33
 * ============================================================================ */
static void test_suite_4_roce_3x_triangle_and_4x_relayfree() {
    std::printf("\n[Suite 4] Wave 23 Switchless RoCE 3x Triangle & 4x Relay-Free (Hy4.1/Ling-3.3 + Odd)...\n");
    const size_t shapes[] = {137ULL, 317ULL, 1025ULL, 1536ULL, 3072ULL, 4096ULL};

    /* 4a. 3x Switchless Triangle Ring (1-hop, exact 2S wire, canonical (r0+r1)+r2 0-ULP) */
    {
        SimSwitchlessRing<3> tri;
        tri.init(4ULL << 20);
        for (size_t S : shapes) {
            const size_t S_bytes = S * sizeof(uint16_t);
            const uint32_t grid = (S >= 1024ULL) ? 4u : 1u;

            /* Triangle 3x AllGather */
            tri.reset_counters();
            __nv_bfloat16 *d_in[3]{}, *d_out[3]{};
            std::vector<__nv_bfloat16> h_in[3], h_got[3];
            for (int r = 0; r < 3; ++r) {
                h_in[r].resize(S);
                h_got[r].resize(3ULL * S);
                for (size_t i = 0; i < S; ++i) {
                    h_in[r][i] = bloodengine::cuda_math::f32_to_bf16_rn_exact(
                        std::sin(static_cast<float>(i) * 0.19f + static_cast<float>(r) * 1.7f) * 9.0f + r * 20.0f);
                }
                W24D_CUDA(cudaMalloc(&d_in[r],  S_bytes));
                W24D_CUDA(cudaMalloc(&d_out[r], 3ULL * S_bytes));
                W24D_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), S_bytes, cudaMemcpyHostToDevice));
            }
            for (int r = 0; r < 3; ++r) {
                W24D_CUDA(roce_ns::be_launch_pdl(
                    tri.streams[r], dim3(grid), dim3(256u), 0, true,
                    roce_ns::k_spark_roce_allgather_bf16_triangle_3,
                    tri.d_ctx[r], d_in[r], d_out[r], S));
            }
            tri.sync_all();
            W24D_CHECK(tri.relay_ops.load() == 0ULL && tri.round_count.load() == 1ULL, "Tri3 AG relay/round mismatch");
            for (int r = 0; r < 3; ++r) {
                const uint64_t tot_b = tri.tx_bytes_cw[r].load() + tri.tx_bytes_ccw[r].load();
                W24D_CHECK(tot_b == 2ULL * S_bytes, "Tri3 AG S=%zu wire=%llu != 2S=%llu", S,
                           static_cast<unsigned long long>(tot_b), static_cast<unsigned long long>(2ULL * S_bytes));
                W24D_CUDA(cudaMemcpy(h_got[r].data(), d_out[r], 3ULL * S_bytes, cudaMemcpyDeviceToHost));
                for (int src = 0; src < 3; ++src) {
                    for (size_t i = 0; i < S; ++i) {
                        W24D_CHECK(bf16_bits(h_got[r][src * S + i]) == bf16_bits(h_in[src][i]),
                                   "Tri3 AG mismatch S=%zu r=%d src=%d i=%zu", S, r, src, i);
                    }
                }
            }

            /* Triangle 3x AllReduce (canonical (r0+r1)+r2 0-ULP with adversarial cancellation) */
            tri.reset_counters();
            for (int r = 0; r < 3; ++r) {
                for (size_t i = 0; i < S; ++i) {
                    float v = 0.0f;
                    if (i < 16ULL) {
                        if (r == 0)      v =  1024.0f;
                        else if (r == 1) v = -1024.0f;
                        else             v =  static_cast<float>(i + 1ULL) * 0.25f;
                    } else {
                        v = std::cos(static_cast<float>(i) * 0.21f + static_cast<float>(r) * 1.13f) * 6.0f;
                    }
                    h_in[r][i] = bloodengine::cuda_math::f32_to_bf16_rn_exact(v);
                }
                W24D_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), S_bytes, cudaMemcpyHostToDevice));
            }
            for (int r = 0; r < 3; ++r) {
                W24D_CUDA(roce_ns::be_launch_pdl(
                    tri.streams[r], dim3(grid), dim3(256u), 0, true,
                    roce_ns::k_spark_roce_allreduce_bf16_triangle_3,
                    tri.d_ctx[r], d_in[r], S));
            }
            tri.sync_all();
            W24D_CHECK(tri.relay_ops.load() == 0ULL && tri.round_count.load() == 1ULL, "Tri3 AR relay/round mismatch");
            for (int r = 0; r < 3; ++r) {
                const uint64_t tot_b = tri.tx_bytes_cw[r].load() + tri.tx_bytes_ccw[r].load();
                W24D_CHECK(tot_b == 2ULL * S_bytes, "Tri3 AR S=%zu wire=%llu != 2S=%llu", S,
                           static_cast<unsigned long long>(tot_b), static_cast<unsigned long long>(2ULL * S_bytes));
                W24D_CUDA(cudaMemcpy(h_got[r].data(), d_in[r], S_bytes, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < S; ++i) {
                    volatile float s01 = bf16_to_f32(h_in[0][i]) + bf16_to_f32(h_in[1][i]);
                    volatile float s012 = s01 + bf16_to_f32(h_in[2][i]);
                    const uint16_t ref_b = bf16_bits(bloodengine::cuda_math::f32_to_bf16_rn_exact(s012));
                    W24D_CHECK(bf16_bits(h_got[r][i]) == ref_b, "Tri3 AR S=%zu r=%d i=%zu mismatch", S, r, i);
                }
                cudaFree(d_in[r]); cudaFree(d_out[r]);
            }
            std::printf("  [PASS] 3x Triangle Ring S=%-4zu | AG & AR 0-ULP (r0+r1)+r2 | 1-hop 2S=%zuB, 0 CPU relay\n",
                        S, static_cast<size_t>(2u) * S_bytes);
        }
        tri.destroy();
    }

    /* 4b. 4x Switchless Relay-Free AllGather (3S = -25%) & Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)) 0-ULP) */
    {
        SimSwitchlessRing<4> ring;
        ring.init(4ULL << 20);
        for (size_t S : shapes) {
            const uint32_t grid = (S >= 1024ULL) ? 4u : 1u;

            /* 4x Relay-Free BF16 AllGather */
            ring.reset_counters();
            const size_t S_bf16_b = S * sizeof(uint16_t);
            __nv_bfloat16 *d_ag_in[4]{}, *d_ag_out[4]{};
            std::vector<__nv_bfloat16> h_ag_in[4], h_ag_got[4];
            for (int r = 0; r < 4; ++r) {
                h_ag_in[r].resize(S);
                h_ag_got[r].resize(4ULL * S);
                for (size_t i = 0; i < S; ++i) {
                    h_ag_in[r][i] = bloodengine::cuda_math::f32_to_bf16_rn_exact(
                        std::sin(static_cast<float>(i) * 0.17f + r * 1.93f) * 7.5f + r * 50.0f);
                }
                W24D_CUDA(cudaMalloc(&d_ag_in[r],  S_bf16_b));
                W24D_CUDA(cudaMalloc(&d_ag_out[r], 4ULL * S_bf16_b));
                W24D_CUDA(cudaMemcpy(d_ag_in[r], h_ag_in[r].data(), S_bf16_b, cudaMemcpyHostToDevice));
            }
            for (int r = 0; r < 4; ++r) {
                W24D_CUDA(roce_ns::be_launch_pdl(
                    ring.streams[r], dim3(grid), dim3(256u), 0, true,
                    roce_ns::k_spark_roce_allgather_bf16_relayfree_4,
                    ring.d_ctx[r], d_ag_in[r], d_ag_out[r], S));
            }
            ring.sync_all();
            W24D_CHECK(ring.relay_ops.load() == 0ULL && ring.round_count.load() == 2ULL, "RF4 AG relay/round mismatch");
            for (int r = 0; r < 4; ++r) {
                const uint64_t tot_b = ring.tx_bytes_cw[r].load() + ring.tx_bytes_ccw[r].load();
                W24D_CHECK(tot_b == 3ULL * S_bf16_b, "RF4 AG S=%zu wire=%llu != 3S=%llu", S,
                           static_cast<unsigned long long>(tot_b), static_cast<unsigned long long>(3ULL * S_bf16_b));
                W24D_CUDA(cudaMemcpy(h_ag_got[r].data(), d_ag_out[r], 4ULL * S_bf16_b, cudaMemcpyDeviceToHost));
                for (int src = 0; src < 4; ++src) {
                    for (size_t i = 0; i < S; ++i) {
                        W24D_CHECK(bf16_bits(h_ag_got[r][src * S + i]) == bf16_bits(h_ag_in[src][i]),
                                   "RF4 AG mismatch S=%zu r=%d src=%d i=%zu", S, r, src, i);
                    }
                }
                cudaFree(d_ag_in[r]); cudaFree(d_ag_out[r]);
            }

            /* 4x Paired FP32 ReduceScatter */
            ring.reset_counters();
            const size_t S_f32_b = S * sizeof(float);
            float *d_rs_in[4]{}, *d_rs_out[4]{};
            std::vector<float> h_rs_in[4], h_rs_got[4];
            for (int r = 0; r < 4; ++r) {
                h_rs_in[r].resize(4ULL * S);
                h_rs_got[r].resize(S);
                for (int sh = 0; sh < 4; ++sh) {
                    for (size_t i = 0; i < S; ++i) {
                        float v = 0.0f;
                        if (i < 16ULL) {
                            const float eps = static_cast<float>(i + 1ULL) * 1.25e-2f;
                            if (r == 0)      v =  1.0e6f;
                            else if (r == 1) v =  eps;
                            else if (r == 2) v = -1.0e6f;
                            else             v =  3.0f * eps;
                        } else {
                            v = std::sin(static_cast<float>(i) * 0.23f + sh * 0.71f + r * 2.17f) * 13.5f;
                        }
                        h_rs_in[r][static_cast<size_t>(sh) * S + i] = v;
                    }
                }
                W24D_CUDA(cudaMalloc(&d_rs_in[r],  4ULL * S_f32_b));
                W24D_CUDA(cudaMalloc(&d_rs_out[r], S_f32_b));
                W24D_CUDA(cudaMemcpy(d_rs_in[r], h_rs_in[r].data(), 4ULL * S_f32_b, cudaMemcpyHostToDevice));
            }
            for (int r = 0; r < 4; ++r) {
                W24D_CUDA(roce_ns::be_launch_pdl(
                    ring.streams[r], dim3(grid), dim3(256u), 0, true,
                    roce_ns::k_spark_roce_reducescatter_fp32_paired_4,
                    ring.d_ctx[r], d_rs_in[r], d_rs_out[r], S));
            }
            ring.sync_all();
            W24D_CHECK(ring.relay_ops.load() == 0ULL && ring.round_count.load() == 2ULL, "Paired4 RS relay/round mismatch");
            for (int r = 0; r < 4; ++r) {
                const uint64_t tot_b = ring.tx_bytes_cw[r].load() + ring.tx_bytes_ccw[r].load();
                W24D_CHECK(tot_b == 3ULL * S_f32_b, "Paired4 RS S=%zu wire=%llu != 3S=%llu", S,
                           static_cast<unsigned long long>(tot_b), static_cast<unsigned long long>(3ULL * S_f32_b));
                W24D_CUDA(cudaMemcpy(h_rs_got[r].data(), d_rs_out[r], S_f32_b, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < S; ++i) {
                    const size_t idx = static_cast<size_t>(r) * S + i;
                    volatile float p01 = h_rs_in[0][idx] + h_rs_in[1][idx];
                    volatile float p23 = h_rs_in[2][idx] + h_rs_in[3][idx];
                    volatile float ref = p01 + p23;
                    W24D_CHECK(f32_bits(h_rs_got[r][i]) == f32_bits(ref),
                               "Paired4 RS S=%zu r=%d i=%zu mismatch", S, r, i);
                }
                cudaFree(d_rs_in[r]); cudaFree(d_rs_out[r]);
            }
            std::printf("  [PASS] 4x Relay-Free S=%-4zu | AG 3S (-25.0%%) & RS ((r0+r1)+(r2+r3)) 0-ULP | 0 CPU relay\n", S);
        }
        ring.destroy();
    }
}

/* ============================================================================
 * SUITE 5: Live GB10 `BeWeightPool` / `BePageKinds` Dual-Rank Fast-Page Arena
 * ============================================================================ */
static void test_suite_5_weight_pool_page_kinds() {
    std::printf("\n[Suite 5] Live GB10 BeWeightPool / BePageKinds Dual-Rank Arena & ABBA...\n");
    pk_ns::BeWeightPoolConfig cfg = pk_ns::BeWeightPoolConfig::from_env_and_flag("page-kinds");
    cfg.use_page_kinds = true;
    cfg.page_kinds_cfg.enabled = true;

    const size_t target_bytes = 64ULL << 20;
    pk_ns::BeWeightPool pool;
    pool.init(target_bytes, cfg, nullptr);

    const auto t0 = pool.telemetry();
    char summary[384];
    t0.format_summary(summary, sizeof(summary));
    std::printf("  Init %s\n", summary);

    /* Allocate odd & aligned decode weight slabs + oversized fallback (advisory: never refuses!) */
    void* p_odd1 = pool.alloc_aligned(137u * 256u, 256u);
    void* p_odd2 = pool.alloc_aligned(317u * 512u, 256u);
    void* p_slab = pool.alloc_aligned(4ULL << 20,  256u);
    void* p_big  = pool.alloc_aligned(96ULL << 20, 256u); /* Exceeds arena -> seamless cudaMalloc fallback */
    W24D_CHECK(p_odd1 != nullptr && (reinterpret_cast<uintptr_t>(p_odd1) & 255u) == 0u, "p_odd1 align fail");
    W24D_CHECK(p_odd2 != nullptr && (reinterpret_cast<uintptr_t>(p_odd2) & 255u) == 0u, "p_odd2 align fail");
    W24D_CHECK(p_slab != nullptr && (reinterpret_cast<uintptr_t>(p_slab) & 255u) == 0u, "p_slab align fail");
    W24D_CHECK(p_big  != nullptr, "Advisory fallback failed for oversized 96 MiB allocation");

    const auto t1 = pool.telemetry();
    t1.format_summary(summary, sizeof(summary));
    std::printf("  Post-alloc %s (largest_contig=%.2f MiB)\n",
                summary, static_cast<double>(pool.arena().largest_contiguous_bytes()) / 1048576.0);
    W24D_CHECK(t1.fallback_alloc_count >= 1u, "Expected oversized alloc to use seamless fallback");

    /* Slab-safe 2 MiB-chunked memset + cross-slab GPU VA read verification + cold-DRAM ABBA */
    const size_t bench_bytes = std::min<size_t>(16ULL << 20,
                                                pool.arena().largest_contiguous_bytes() & ~(pk_ns::kSlabBytes - 1ULL));
    if (bench_bytes >= (4ULL << 20)) {
        void* d_fast = pool.alloc_aligned(bench_bytes, 256u);
        void* d_std  = nullptr;
        void* d_l2   = nullptr;
        float* d_sink = nullptr;
        const size_t l2_flush_bytes = 48ULL << 20;
        W24D_CUDA(cudaMalloc(&d_std, bench_bytes));
        W24D_CUDA(cudaMalloc(&d_l2,  l2_flush_bytes));
        W24D_CUDA(cudaMalloc(&d_sink, sizeof(float)));
        /* Chunk cudaMemset at 2 MiB slab boundaries (coalesced multi-slab extents) */
        for (size_t off = 0u; off < bench_bytes; ) {
            const uintptr_t cur = reinterpret_cast<uintptr_t>(d_fast) + off;
            const size_t to_end = pk_ns::kSlabBytes - static_cast<size_t>(cur & (pk_ns::kSlabBytes - 1ULL));
            const size_t chunk  = std::min(bench_bytes - off, to_end);
            W24D_CUDA(cudaMemset(reinterpret_cast<uint8_t*>(d_fast) + off, 0x5A, chunk));
            off += chunk;
        }
        W24D_CUDA(cudaMemset(d_std, 0x5A, bench_bytes));
        W24D_CUDA(cudaMemset(d_l2,  0x33, l2_flush_bytes));
        const size_t n_vec4   = bench_bytes / sizeof(uint4);
        const size_t l2_vec4  = l2_flush_bytes / sizeof(uint4);

        cudaEvent_t ev0, ev1;
        W24D_CUDA(cudaEventCreate(&ev0)); W24D_CUDA(cudaEventCreate(&ev1));
        auto measure_gbps = [&](const void* ptr) -> double {
            /* Flush 24 MiB GB10 L2 cache before timing so measurement reflects cold LPDDR5X DRAM */
            W24D_CUDA(exl3_ns::be_launch_pdl(nullptr, dim3(192u), dim3(256u), 0, true,
                                             k_w24d_stream_read_f32_pdl,
                                             reinterpret_cast<const uint4*>(d_l2), d_sink, l2_vec4));
            W24D_CUDA(cudaDeviceSynchronize());
            W24D_CUDA(cudaEventRecord(ev0));
            W24D_CUDA(exl3_ns::be_launch_pdl(nullptr, dim3(192u), dim3(256u), 0, true,
                                             k_w24d_stream_read_f32_pdl,
                                             reinterpret_cast<const uint4*>(ptr), d_sink, n_vec4));
            W24D_CUDA(cudaEventRecord(ev1));
            W24D_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            W24D_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return (static_cast<double>(bench_bytes) / 1.0e9) / (static_cast<double>(ms) * 1.0e-3);
        };
        (void)measure_gbps(d_std); (void)measure_gbps(d_fast);
        std::vector<double> std_g, fast_g;
        for (int r = 0; r < 3; ++r) {
            std_g.push_back(measure_gbps(d_std));
            fast_g.push_back(measure_gbps(d_fast));
            fast_g.push_back(measure_gbps(d_fast));
            std_g.push_back(measure_gbps(d_std));
        }
        const double med_std = median_of(std_g);
        const double med_fast = median_of(fast_g);
        std::printf("  [ABBA]  BePageKinds %.0f MiB cold-DRAM cross-slab stream: std=%.2f GB/s vs fast=%.2f GB/s (%+.2f%%)\n",
                    bench_bytes / 1048576.0, med_std, med_fast,
                    100.0 * (med_fast - med_std) / std::max(1e-9, med_std));
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_std); cudaFree(d_l2); cudaFree(d_sink);
    }

    pool.free_all();
    W24D_CHECK(pool.telemetry().total_allocated_bytes == 0u, "BeWeightPool free_all did not reset stats");
    std::printf("  [PASS] BeWeightPool advisory allocation, fallback, & clean teardown verified\n");
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    W24D_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("======================================================================\n");
    std::printf("BloodEngine Wave 24D Verification & Benchmark Suite\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, %.1f GiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("======================================================================\n");

    test_suite_1_hy41_ling33_moe3d_exl3();
    test_suite_2_exl3_fused_gu_and_abba();
    test_suite_3_1234x_sharding_invariants();
    test_suite_4_roce_3x_triangle_and_4x_relayfree();
    test_suite_5_weight_pool_page_kinds();

    std::printf("\n======================================================================\n");
    if (g_failures == 0) {
        std::printf("ALL WAVE 24D SUITES PASSED (0 failures)\n");
        std::printf("======================================================================\n");
        return 0;
    }
    std::fprintf(stderr, "WAVE 24D SUITE FAILED (%d failures)\n", g_failures);
    return 1;
}
