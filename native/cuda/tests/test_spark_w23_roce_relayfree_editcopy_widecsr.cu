/*
 * test_spark_w23_roce_relayfree_editcopy_widecsr.cu — Standalone 4-Arch Blackwell Verification
 *   & Palindromic ABBA Benchmark Suite for Wave 23:
 *     1. Switchless 4x Relay-Free BF16 AllGather (`k_spark_roce_allgather_bf16_relayfree_4`):
 *          - 3S wire vs 4S (-25.0% exact wire savings), 0 CPU relay, 0-ULP across odd sizes
 *          - Fail-closed lost-link fault latch verification (`ctx->fault` + `g_roce_fault`)
 *     2. Order-Invariant Paired FP32 ReduceScatter (`k_spark_roce_reducescatter_fp32_paired_4`):
 *          - Exact `((r0+r1)+(r2+r3))` 0-ULP bit-identical across all 4 ranks (adversarial cancellation!)
 *          - 3S optimal wire, 0 CPU relay, odd & aligned shapes
 *     3. 3x Switchless Triangle Ring (`k_spark_roce_allgather_bf16_triangle_3` &
 *        `k_spark_roce_allreduce_bf16_triangle_3`):
 *          - 1-hop full-duplex 2S wire, 0 relay, canonical `(r0+r1)+r2` 0-ULP
 *     4. Zero-Alloc `BeEditCopyDrafter` (`K <= 191`) + `BePreThinkCkptTable` + `BeTailDenseCkptRing`:
 *          - Code rewrite, deletion, insertion, identifier rename, gutter strip, JSON escape,
 *            automatic neural bypass, 100% lossless greedy parity vs M=1 AR, thinking-strip immunity
 *     5. Lazy Per-Pass Staged SWA-128 Transaction Buffer (`BeStagedSwa128`):
 *          - 0-ULP parity vs sequential M=1 AR & CPU FP64 across M={1,64,128,137,192} & odd D=137
 *          - Zero-corruption rollback & partial-accept verification for n_acc={0, 1, 73, 191}
 *     6. Atomic-Free 2-Stage Deterministic `WIDE_CSR` MoE Grouping (`M <= 1024`, `E <= 512`, `k <= 16`):
 *          - Strictly ascending token_row, 100% bit-identical determinism across repeated runs
 *     7. Palindromic ABBA Benchmark (>= 5 probes, warmup discarded, median reported):
 *          - `WIDE_CSR` vs Baseline Atomic CSR at M={64, 192, 512, 1024}, E={256, 512}, k={8, 10}
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "../spark/spark_roce_kernels.cu"
#include "../spark/spark_edit_copy.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::roce;
using namespace bloodengine::spark::edit_copy;

namespace {

#define BE_W23_CUDA(call)                                                                  \
    do {                                                                                   \
        cudaError_t _err = (call);                                                         \
        if (_err != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,          \
                         cudaGetErrorString(_err));                                        \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define BE_W23_CHECK(cond, ...)                                                            \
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
    float next_f32(float lo, float hi) { return lo + static_cast<float>(next_u01()) * (hi - lo); }
};

static inline float bf16_to_f32_host(__nv_bfloat16 b) {
    uint16_t bits = 0u;
    std::memcpy(&bits, &b, sizeof(uint16_t));
    const uint32_t fb = static_cast<uint32_t>(bits) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &fb, sizeof(float));
    return out;
}

static inline uint16_t bf16_bits_host(__nv_bfloat16 b) {
    uint16_t bits = 0u;
    std::memcpy(&bits, &b, sizeof(uint16_t));
    return bits;
}

static inline uint32_t f32_bits_host(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(uint32_t));
    return bits;
}

static inline void host_dma_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

/* ============================================================================
 * Strict Switchless Ring / Triangle Single-GPU Emulator (Zero Cross-Host I/O!)
 *   - Allocates W BeRoceGpuCtx contexts + mapped UMA slabs + non-blocking streams
 *   - Enforces physical cable topology strictly: ONLY direct 1-hop edges allowed!
 *   - Counts exact wire bytes transmitted per rank and per direction (CW vs CCW)
 *   - Verifies ZERO CPU relay hops on every collective!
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
            BE_W23_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_ctx[r]), sizeof(BeRoceGpuCtx), cudaHostAllocMapped));
            std::memset(h_ctx[r], 0, sizeof(BeRoceGpuCtx));
            BE_W23_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ctx[r]), h_ctx[r], 0));
            BE_W23_CUDA(cudaMalloc(&d_bar[r], 8 * sizeof(uint32_t)));
            BE_W23_CUDA(cudaMemset(d_bar[r], 0, 8 * sizeof(uint32_t)));
            h_ctx[r]->d_bar         = d_bar[r];
            h_ctx[r]->rank          = static_cast<uint32_t>(r);
            h_ctx[r]->world_size    = static_cast<uint32_t>(W);
            h_ctx[r]->num_cw_rails  = 1u;
            h_ctx[r]->num_ccw_rails = 1u;
            h_ctx[r]->buf_bytes     = buf_bytes;
            for (int s = 0; s < 4; ++s) {
                BE_W23_CUDA(cudaHostAlloc(&h_send[r][s], buf_bytes, cudaHostAllocMapped));
                std::memset(h_send[r][s], 0, buf_bytes);
                BE_W23_CUDA(cudaHostGetDevicePointer(&d_send[r][s], h_send[r][s], 0));
                h_ctx[r]->d_send[s] = d_send[r][s];
                for (int p = 0; p < 3; ++p) {
                    BE_W23_CUDA(cudaHostAlloc(&h_recv[r][s][p], buf_bytes, cudaHostAllocMapped));
                    std::memset(h_recv[r][s][p], 0, buf_bytes);
                    BE_W23_CUDA(cudaHostGetDevicePointer(&d_recv[r][s][p], h_recv[r][s][p], 0));
                    h_ctx[r]->d_recv[s][p] = d_recv[r][s][p];
                }
            }
            BE_W23_CUDA(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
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

            if (op == kRoceOpDirectBidirSame) {
                /* Direct 1-hop full-duplex neighbor exchange: CW cable + CCW cable (0 CPU relay) */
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
                /* Direct 1-hop half-split exchange: [0..lo) -> CW, [lo..nbytes) -> CCW (0 CPU relay) */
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
                /* Direct 1-hop pair-edge (0<->1, 2<->3) or cross-edge (0<->3, 1<->2) (0 CPU relay) */
                for (int r = 0; r < 4; ++r) {
                    const bool is_even = ((r & 1) == 0);
                    const bool use_cw  = (op == kRoceOpDirectPairEdge) ? is_even : !is_even;
                    const int  peer    = use_cw ? ((r + 1) & 3) : ((r + 3) & 3);
                    const int  dst_p   = use_cw ? 1 : 0;
                    if (nbytes > 0ULL) {
                        std::memcpy(h_recv[peer][slot][dst_p], h_send[r][slot], nbytes);
                    }
                    if (use_cw) tx_bytes_cw[r].fetch_add(nbytes, std::memory_order_relaxed);
                    else        tx_bytes_ccw[r].fetch_add(nbytes, std::memory_order_relaxed);
                }
            } else {
                /* Unexpected non-direct op -> count as relay error and fault! */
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
            BE_W23_CUDA(cudaStreamSynchronize(streams[r]));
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
 * Baseline Atomic CSR Reference Kernels (Strict Single-Exit PDL, 0 Spills)
 * Used ONLY for palindromic ABBA comparison against `WIDE_CSR`!
 * ============================================================================ */
__global__ __launch_bounds__(256, 4) void k_baseline_atomic_csr_hist_pdl(
    const int32_t* __restrict__ d_top_ids,
    uint32_t*      __restrict__ d_counts,
    uint32_t total_pairs,
    uint32_t E)
{
    BE_PDL_ENTRY();
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    if (tid < total_pairs) {
        const int32_t e = d_top_ids[tid];
        if (e >= 0 && static_cast<uint32_t>(e) < E) {
            atomicAdd(&d_counts[e], 1u);
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(512, 2) void k_baseline_atomic_csr_prefix_pdl(
    const uint32_t* __restrict__ d_counts,
    uint32_t*       __restrict__ d_offsets,
    uint32_t*       __restrict__ d_cursors,
    uint32_t E)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_wt[16];
    __shared__ uint32_t s_wb[16];
    __shared__ uint32_t s_tot;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t cnt  = (tid < E) ? d_counts[tid] : 0u;

    uint32_t inc = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= static_cast<uint32_t>(off)) inc += prev;
    }
    if (lane == 31u) s_wt[wid] = inc;
    __syncthreads();

    if (wid == 0u) {
        const uint32_t v = (lane < 16u) ? s_wt[lane] : 0u;
        uint32_t winc = v;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, winc, off);
            if (lane >= static_cast<uint32_t>(off)) winc += prev;
        }
        if (lane < 16u) s_wb[lane] = winc - v;
        if (lane == 15u) s_tot = winc;
    }
    __syncthreads();

    if (tid < E) {
        const uint32_t ex = s_wb[wid] + (inc - cnt);
        d_offsets[tid] = ex;
        d_cursors[tid] = ex;
    }
    if (tid == 0u) d_offsets[E] = s_tot;
    __syncthreads();
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_baseline_atomic_csr_scatter_pdl(
    const int32_t* __restrict__ d_top_ids,
    const float*   __restrict__ d_top_weights,
    uint32_t*      __restrict__ d_cursors,
    int32_t*       __restrict__ d_csr_rows,
    int32_t*       __restrict__ d_csr_slots,
    float*         __restrict__ d_csr_weights,
    uint32_t M,
    uint32_t E,
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t tid   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = M * top_k;
    if (tid < total) {
        const int32_t e = d_top_ids[tid];
        if (e >= 0 && static_cast<uint32_t>(e) < E) {
            const uint32_t row  = tid / top_k;
            const uint32_t slot = tid - row * top_k;
            const uint32_t pos  = atomicAdd(&d_cursors[e], 1u);
            d_csr_rows[pos]  = static_cast<int32_t>(row);
            d_csr_slots[pos] = static_cast<int32_t>(slot);
            if (d_top_weights && d_csr_weights) {
                d_csr_weights[pos] = d_top_weights[tid];
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* ============================================================================
 * Test 1: Switchless 4x Relay-Free BF16 AllGather (3S = -25% wire, 0-ULP!)
 * ============================================================================ */
static void test_1_roce_4x_relayfree_allgather() {
    std::printf("=== Test 1: Switchless 4x Relay-Free BF16 AllGather (3S vs 4S = -25.0%% Wire) ===\n");
    SimSwitchlessRing<4> ring;
    ring.init(4ULL << 20);

    const size_t shapes[] = {1ULL, 137ULL, 317ULL, 1025ULL, 4097ULL, 65536ULL};
    for (size_t S_elems : shapes) {
        ring.reset_counters();
        const size_t S_bytes = S_elems * sizeof(uint16_t);
        __nv_bfloat16* d_in[4]{};
        __nv_bfloat16* d_out[4]{};
        std::vector<__nv_bfloat16> h_in[4];
        std::vector<__nv_bfloat16> h_got[4];

        for (int r = 0; r < 4; ++r) {
            h_in[r].resize(S_elems);
            h_got[r].resize(4ULL * S_elems);
            for (size_t i = 0; i < S_elems; ++i) {
                const float v = std::sin(static_cast<float>(i) * 0.17f + static_cast<float>(r) * 1.93f) * 7.5f +
                                static_cast<float>(r * 100);
                h_in[r][i] = f32_to_bf16_rn_exact(v);
            }
            BE_W23_CUDA(cudaMalloc(&d_in[r],  S_bytes));
            BE_W23_CUDA(cudaMalloc(&d_out[r], 4ULL * S_bytes));
            BE_W23_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), S_bytes, cudaMemcpyHostToDevice));
            BE_W23_CUDA(cudaMemset(d_out[r], 0x55, 4ULL * S_bytes));
        }

        /* Exercise both single-CTA (small odd) and multi-CTA (4 CTAs/rank = 16 CTAs total on 48 SMs!) */
        const uint32_t grid = (S_elems >= 1024ULL) ? 4u : 1u;
        for (int r = 0; r < 4; ++r) {
            BE_W23_CUDA(be_launch_pdl(
                ring.streams[r], dim3(grid), dim3(256), 0, true,
                k_spark_roce_allgather_bf16_relayfree_4,
                ring.d_ctx[r], d_in[r], d_out[r], S_elems));
        }
        ring.sync_all();

        BE_W23_CHECK(ring.relay_ops.load() == 0ULL, "Relay-free 4x AllGather triggered CPU relay!");
        BE_W23_CHECK(ring.round_count.load() == 2ULL, "Expected 2 direct rounds, got %llu",
                     static_cast<unsigned long long>(ring.round_count.load()));

        for (int r = 0; r < 4; ++r) {
            const uint64_t cw_b  = ring.tx_bytes_cw[r].load();
            const uint64_t ccw_b = ring.tx_bytes_ccw[r].load();
            const uint64_t tot_b = cw_b + ccw_b;
            const uint64_t exp_b = 3ULL * S_bytes;
            BE_W23_CHECK(tot_b == exp_b, "Rank %d wire bytes=%llu != 3S=%llu (cw=%llu ccw=%llu)",
                         r, static_cast<unsigned long long>(tot_b), static_cast<unsigned long long>(exp_b),
                         static_cast<unsigned long long>(cw_b), static_cast<unsigned long long>(ccw_b));

            BE_W23_CUDA(cudaMemcpy(h_got[r].data(), d_out[r], 4ULL * S_bytes, cudaMemcpyDeviceToHost));
            for (int src_r = 0; src_r < 4; ++src_r) {
                for (size_t i = 0; i < S_elems; ++i) {
                    const uint16_t got = bf16_bits_host(h_got[r][static_cast<size_t>(src_r) * S_elems + i]);
                    const uint16_t ref = bf16_bits_host(h_in[src_r][i]);
                    BE_W23_CHECK(got == ref,
                        "RelayFree4 AG mismatch S=%zu rank=%d src=%d idx=%zu: got=0x%04x ref=0x%04x",
                        S_elems, r, src_r, i, got, ref);
                }
            }
            BE_W23_CUDA(cudaFree(d_in[r]));
            BE_W23_CUDA(cudaFree(d_out[r]));
        }

        const double wire_save_pct = 100.0 * (1.0 - (3.0 / 4.0));
        std::printf("  [PASS] RelayFree4 BF16 AG S=%-5zu (grid=%u) | 0-ULP all 4 ranks | "
                    "wire=%lluB vs 4S=%lluB (-%.1f%% exact, 0 CPU relay)\n",
                    S_elems, grid,
                    static_cast<unsigned long long>(3ULL * S_bytes),
                    static_cast<unsigned long long>(4ULL * S_bytes),
                    wire_save_pct);
    }

    /* Fail-closed fault-injection check: pre-faulted context exits immediately & sets g_roce_fault */
    {
        uint32_t zero_flt = 0u;
        BE_W23_CUDA(cudaMemcpyToSymbol(g_roce_fault, &zero_flt, sizeof(uint32_t)));
        __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
        BE_W23_CUDA(cudaMalloc(&d_in,  137 * sizeof(uint16_t)));
        BE_W23_CUDA(cudaMalloc(&d_out, 4 * 137 * sizeof(uint16_t)));
        __atomic_store_n(const_cast<uint32_t*>(&ring.h_ctx[0]->fault), 1u, __ATOMIC_RELEASE);
        BE_W23_CUDA(be_launch_pdl(
            ring.streams[0], dim3(1), dim3(256), 0, true,
            k_spark_roce_allgather_bf16_relayfree_4,
            ring.d_ctx[0], d_in, d_out, size_t(137)));
        BE_W23_CUDA(cudaStreamSynchronize(ring.streams[0]));
        uint32_t lat_flt = 0u;
        BE_W23_CUDA(cudaMemcpyFromSymbol(&lat_flt, g_roce_fault, sizeof(uint32_t)));
        BE_W23_CHECK(lat_flt != 0u, "Fail-closed fault latch g_roce_fault was not set!");
        BE_W23_CUDA(cudaFree(d_in));
        BE_W23_CUDA(cudaFree(d_out));
        std::printf("  [PASS] RelayFree4 Fail-Closed Fault Injection | immediate exit, g_roce_fault=%u\n", lat_flt);
    }

    ring.destroy();
}

/* ============================================================================
 * Test 2: Order-Invariant Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)), 0-ULP!)
 * ============================================================================ */
static void test_2_roce_4x_paired_reducescatter_fp32() {
    std::printf("=== Test 2: Order-Invariant Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)), 0-ULP) ===\n");
    SimSwitchlessRing<4> ring;
    ring.init(4ULL << 20);

    const size_t shapes[] = {1ULL, 137ULL, 317ULL, 1025ULL, 4097ULL, 65536ULL};
    for (size_t S_elems : shapes) {
        ring.reset_counters();
        const size_t S_bytes = S_elems * sizeof(float);
        float* d_in[4]{};
        float* d_out[4]{};
        std::vector<float> h_in[4];
        std::vector<float> h_got[4];

        for (int r = 0; r < 4; ++r) {
            h_in[r].resize(4ULL * S_elems);
            h_got[r].resize(S_elems);
            for (int sh = 0; sh < 4; ++sh) {
                for (size_t i = 0; i < S_elems; ++i) {
                    /* First 32 elements use adversarial catastrophic cancellation replicated across all
                     * 4 shards (1e6 + 1e-2 - 1e6 + 3e-2) so EVERY rank computes identical elements and
                     * ANY reassociation (e.g. (r0+r2)+(r1+r3)) produces a DIFFERENT FP32 bit pattern! */
                    float v = 0.0f;
                    if (i < 32ULL && i < S_elems) {
                        const float sign = ((i & 1ULL) == 0ULL) ? 1.0f : -1.0f;
                        const float eps  = static_cast<float>(i + 1ULL) * 1.25e-2f;
                        if (r == 0)      v =  sign * 1.0e6f;
                        else if (r == 1) v =  eps;
                        else if (r == 2) v = -sign * 1.0e6f;
                        else             v =  3.0f * eps;
                    } else {
                        v = std::sin(static_cast<float>(i) * 0.23f + static_cast<float>(sh) * 0.71f +
                                     static_cast<float>(r) * 2.17f) * 13.5f;
                    }
                    h_in[r][static_cast<size_t>(sh) * S_elems + i] = v;
                }
            }
            BE_W23_CUDA(cudaMalloc(&d_in[r],  4ULL * S_bytes));
            BE_W23_CUDA(cudaMalloc(&d_out[r], S_bytes));
            BE_W23_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), 4ULL * S_bytes, cudaMemcpyHostToDevice));
            BE_W23_CUDA(cudaMemset(d_out[r], 0, S_bytes));
        }

        const uint32_t grid = (S_elems >= 1024ULL) ? 4u : 1u;
        for (int r = 0; r < 4; ++r) {
            BE_W23_CUDA(be_launch_pdl(
                ring.streams[r], dim3(grid), dim3(256), 0, true,
                k_spark_roce_reducescatter_fp32_paired_4,
                ring.d_ctx[r], d_in[r], d_out[r], S_elems));
        }
        ring.sync_all();

        BE_W23_CHECK(ring.relay_ops.load() == 0ULL, "Paired4 FP32 RS triggered CPU relay!");
        BE_W23_CHECK(ring.round_count.load() == 2ULL, "Expected 2 direct rounds!");

        for (int r = 0; r < 4; ++r) {
            const uint64_t tot_b = ring.tx_bytes_cw[r].load() + ring.tx_bytes_ccw[r].load();
            BE_W23_CHECK(tot_b == 3ULL * S_bytes, "Rank %d RS wire=%llu != 3S=%llu",
                         r, static_cast<unsigned long long>(tot_b),
                         static_cast<unsigned long long>(3ULL * S_bytes));
            BE_W23_CUDA(cudaMemcpy(h_got[r].data(), d_out[r], S_bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < S_elems; ++i) {
                const size_t idx = static_cast<size_t>(r) * S_elems + i;
                volatile float p01 = h_in[0][idx] + h_in[1][idx];
                volatile float p23 = h_in[2][idx] + h_in[3][idx];
                volatile float ref = p01 + p23;
                const uint32_t got_b = f32_bits_host(h_got[r][i]);
                const uint32_t ref_b = f32_bits_host(ref);
                BE_W23_CHECK(got_b == ref_b,
                    "Paired4 FP32 RS mismatch S=%zu rank=%d idx=%zu: got=%.9g(0x%08x) ref=%.9g(0x%08x)",
                    S_elems, r, i, h_got[r][i], got_b, static_cast<float>(ref), ref_b);
            }
        }
        /* Cross-rank bit-identity check on replicated adversarial cancellation prefix [0..min(32,S)) */
        const size_t adv_n = std::min<size_t>(32ULL, S_elems);
        for (size_t i = 0; i < adv_n; ++i) {
            const uint32_t b0 = f32_bits_host(h_got[0][i]);
            for (int r = 1; r < 4; ++r) {
                const uint32_t br = f32_bits_host(h_got[r][i]);
                BE_W23_CHECK(br == b0,
                    "Cross-rank cancellation divergence S=%zu idx=%zu: r0=0x%08x r%d=0x%08x",
                    S_elems, i, b0, r, br);
            }
        }
        for (int r = 0; r < 4; ++r) {
            BE_W23_CUDA(cudaFree(d_in[r]));
            BE_W23_CUDA(cudaFree(d_out[r]));
        }
        std::printf("  [PASS] Paired4 FP32 RS S=%-5zu (grid=%u) | 0-ULP ((r0+r1)+(r2+r3)) all 4 ranks | "
                    "adversarial 1e6+1e-2-1e6 bit-exact | wire=%lluB (3S, 0 relay)\n",
                    S_elems, grid, static_cast<unsigned long long>(3ULL * S_bytes));
    }
    ring.destroy();
}

/* ============================================================================
 * Test 3: 3x Switchless Triangle Ring (1-Hop 2S AllGather & (r0+r1)+r2 AllReduce)
 * ============================================================================ */
static void test_3_roce_3x_triangle_ring() {
    std::printf("=== Test 3: 3x Switchless Triangle Ring (1-Hop 2S AllGather & (r0+r1)+r2 AllReduce) ===\n");
    SimSwitchlessRing<3> tri;
    tri.init(4ULL << 20);

    const size_t shapes[] = {1ULL, 137ULL, 317ULL, 1025ULL, 4097ULL, 65536ULL};
    for (size_t S_elems : shapes) {
        const size_t S_bytes = S_elems * sizeof(uint16_t);
        const uint32_t grid  = (S_elems >= 1024ULL) ? 4u : 1u;

        /* 3a. 1-Hop Triangle AllGather */
        tri.reset_counters();
        __nv_bfloat16* d_in[3]{};
        __nv_bfloat16* d_out[3]{};
        std::vector<__nv_bfloat16> h_in[3], h_got[3];
        for (int r = 0; r < 3; ++r) {
            h_in[r].resize(S_elems);
            h_got[r].resize(3ULL * S_elems);
            for (size_t i = 0; i < S_elems; ++i) {
                h_in[r][i] = f32_to_bf16_rn_exact(std::cos(static_cast<float>(i) * 0.13f + r * 2.3f) * 5.0f + r * 33.0f);
            }
            BE_W23_CUDA(cudaMalloc(&d_in[r],  S_bytes));
            BE_W23_CUDA(cudaMalloc(&d_out[r], 3ULL * S_bytes));
            BE_W23_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), S_bytes, cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < 3; ++r) {
            BE_W23_CUDA(be_launch_pdl(
                tri.streams[r], dim3(grid), dim3(256), 0, true,
                k_spark_roce_allgather_bf16_triangle_3,
                tri.d_ctx[r], d_in[r], d_out[r], S_elems));
        }
        tri.sync_all();
        BE_W23_CHECK(tri.relay_ops.load() == 0ULL && tri.round_count.load() == 1ULL,
                     "Triangle3 AG must complete in 1 direct hop with 0 relay!");
        for (int r = 0; r < 3; ++r) {
            BE_W23_CHECK(tri.tx_bytes_cw[r].load() + tri.tx_bytes_ccw[r].load() == 2ULL * S_bytes,
                         "Triangle3 AG wire != 2S!");
            BE_W23_CUDA(cudaMemcpy(h_got[r].data(), d_out[r], 3ULL * S_bytes, cudaMemcpyDeviceToHost));
            for (int src = 0; src < 3; ++src) {
                for (size_t i = 0; i < S_elems; ++i) {
                    BE_W23_CHECK(bf16_bits_host(h_got[r][static_cast<size_t>(src) * S_elems + i]) ==
                                 bf16_bits_host(h_in[src][i]),
                                 "Triangle3 AG mismatch S=%zu r=%d src=%d i=%zu", S_elems, r, src, i);
                }
            }
        }

        /* 3b. 1-Hop Triangle AllReduce ((r0+r1)+r2, 0-ULP with adversarial BF16 cancellation!) */
        tri.reset_counters();
        for (int r = 0; r < 3; ++r) {
            for (size_t i = 0; i < S_elems; ++i) {
                float v = 0.0f;
                if (i < 16ULL) {
                    if (r == 0)      v =  1.0e5f;
                    else if (r == 1) v =  0.5f * static_cast<float>(i + 1ULL);
                    else             v = -1.0e5f;
                } else {
                    v = std::sin(static_cast<float>(i) * 0.19f + static_cast<float>(r) * 1.37f) * 9.25f;
                }
                h_in[r][i] = f32_to_bf16_rn_exact(v);
            }
            BE_W23_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), S_bytes, cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < 3; ++r) {
            BE_W23_CUDA(be_launch_pdl(
                tri.streams[r], dim3(grid), dim3(256), 0, true,
                k_spark_roce_allreduce_bf16_triangle_3,
                tri.d_ctx[r], d_in[r], S_elems));
        }
        tri.sync_all();
        BE_W23_CHECK(tri.relay_ops.load() == 0ULL && tri.round_count.load() == 1ULL,
                     "Triangle3 AR must complete in 1 direct hop with 0 relay!");
        for (int r = 0; r < 3; ++r) {
            BE_W23_CHECK(tri.tx_bytes_cw[r].load() + tri.tx_bytes_ccw[r].load() == 2ULL * S_bytes,
                         "Triangle3 AR wire != 2S!");
            BE_W23_CUDA(cudaMemcpy(h_got[r].data(), d_in[r], S_bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < S_elems; ++i) {
                volatile float s01 = bf16_to_f32_host(h_in[0][i]) + bf16_to_f32_host(h_in[1][i]);
                volatile float s   = s01 + bf16_to_f32_host(h_in[2][i]);
                const uint16_t ref = f32_to_bf16_bits_rn(s);
                const uint16_t got = bf16_bits_host(h_got[r][i]);
                BE_W23_CHECK(got == ref,
                    "Triangle3 AR mismatch S=%zu r=%d i=%zu: got=0x%04x ref=0x%04x", S_elems, r, i, got, ref);
            }
            BE_W23_CUDA(cudaFree(d_in[r]));
            BE_W23_CUDA(cudaFree(d_out[r]));
        }
        std::printf("  [PASS] Triangle3 BF16 AG+AR S=%-5zu (grid=%u) | 0-ULP (r0+r1)+r2 | 1-hop 2S=%lluB (0 relay)\n",
                    S_elems, grid, static_cast<unsigned long long>(2ULL * S_bytes));
    }
    tri.destroy();
}

/* ============================================================================
 * Test 4: Zero-Alloc BeEditCopyDrafter (K<=191) + PreThinkCkpt + TailDenseCkpt
 * ============================================================================ */
static void run_lossless_editcopy_sim(
    BeEditCopyDrafter& drafter,
    const std::vector<int32_t>& prompt,
    const std::vector<int32_t>& target_stream,
    const char* label,
    uint32_t min_expected_max_k,
    double min_accept_ratio)
{
    drafter.reset();
    drafter.ingest_prompt(prompt.data(), static_cast<uint32_t>(prompt.size()));

    std::vector<int32_t> emitted;
    emitted.reserve(target_stream.size());
    int32_t draft_buf[kEditCopyMaxK];
    uint32_t steps = 0u;
    size_t pos = 0u;

    /* Seed first 8 tokens autoregressively, then run EditCopy speculation loop */
    while (pos < target_stream.size()) {
        ++steps;
        uint32_t k = 0u;
        float conf = 0.0f;
        const bool proposed = drafter.propose(draft_buf, kEditCopyMaxK, &k, &conf);
        if (!proposed || k == 0u) {
            /* Automatic neural-bypass: 1 target AR token, 0 wasted verify passes */
            const int32_t tok = target_stream[pos++];
            emitted.push_back(tok);
            drafter.commit_feedback(0u, tok, true);
        } else {
            /* Lossless target verification against target_stream */
            uint32_t acc = 0u;
            while (acc < k && (pos + acc) < target_stream.size() && draft_buf[acc] == target_stream[pos + acc]) {
                emitted.push_back(draft_buf[acc]);
                ++acc;
            }
            pos += acc;
            if (pos < target_stream.size()) {
                const int32_t bonus = target_stream[pos++];
                emitted.push_back(bonus);
                drafter.commit_feedback(acc, bonus, true);
            } else {
                drafter.commit_feedback(acc, 0, false);
            }
        }
    }

    BE_W23_CHECK(emitted == target_stream, "EditCopy lossless violation in %s!", label);
    const double acc_ratio = (drafter.stats.total_proposed > 0ULL)
        ? (static_cast<double>(drafter.stats.total_accepted) / static_cast<double>(drafter.stats.total_proposed))
        : 0.0;
    const double tok_per_step = static_cast<double>(target_stream.size()) / static_cast<double>(steps);
    BE_W23_CHECK(drafter.stats.max_k_proposed >= min_expected_max_k,
                 "%s max_k_proposed=%u < %u", label, drafter.stats.max_k_proposed, min_expected_max_k);
    BE_W23_CHECK(acc_ratio >= min_accept_ratio,
                 "%s accept_ratio=%.3f < %.3f", label, acc_ratio, min_accept_ratio);

    std::printf("  [PASS] EditCopy %-18s | 0-ULP lossless | tok/step=%5.1f | max_K=%3u | acc=%.1f%% | bypass=%llu\n",
                label, tok_per_step, drafter.stats.max_k_proposed, acc_ratio * 100.0,
                static_cast<unsigned long long>(drafter.stats.bypass_calls));
}

static void test_4_editcopy_and_ckpts() {
    std::printf("=== Test 4: Zero-Alloc BeEditCopyDrafter (K<=191) + PreThink & TailDense Ckpts ===\n");
    static_assert(std::is_trivially_destructible<BeEditCopyDrafter>::value,
                  "BeEditCopyDrafter must be zero-heap-alloc trivially destructible POD!");
    static_assert(std::is_trivially_destructible<BePreThinkCkptTable>::value,
                  "BePreThinkCkptTable must be zero-heap-alloc trivially destructible!");
    static_assert(std::is_trivially_destructible<BeTailDenseCkptRing>::value,
                  "BeTailDenseCkptRing must be zero-heap-alloc trivially destructible!");

    auto drafter = std::make_unique<BeEditCopyDrafter>();

    /* Build synthetic 700-token source file */
    std::vector<int32_t> src(700);
    for (size_t i = 0; i < src.size(); ++i) src[i] = 1000 + static_cast<int32_t>(i);

    /* 4a. Verbatim long-span rewrite -> hits K=191! */
    run_lossless_editcopy_sim(*drafter, src, src, "Verbatim(K=191)", 191u, 0.95);

    /* 4b. Deletion (35 tokens deleted at offset 180) + Insertion (16 new tokens at offset 420) */
    {
        std::vector<int32_t> edited;
        for (size_t i = 0; i < 180; ++i) edited.push_back(src[i]);
        for (size_t i = 215; i < 420; ++i) edited.push_back(src[i]);
        for (int32_t ins = 90000; ins < 90016; ++ins) edited.push_back(ins);
        for (size_t i = 420; i < src.size(); ++i) edited.push_back(src[i]);
        run_lossless_editcopy_sim(*drafter, src, edited, "Del+Ins-Cursor", 128u, 0.65);
        BE_W23_CHECK(drafter->stats.deletion_recoveries >= 1ULL, "Expected deletion cursor recovery!");
    }

    /* 4c. Identifier rename (token 1050 repeated every 40 tokens -> renamed to 77777) */
    {
        std::vector<int32_t> r_src(500);
        std::vector<int32_t> r_dst(500);
        for (size_t i = 0; i < 500; ++i) {
            const int32_t t = ((i % 40u) == 20u) ? 5555 : (2000 + static_cast<int32_t>(i));
            r_src[i] = t;
            r_dst[i] = (t == 5555) ? 77777 : t;
        }
        run_lossless_editcopy_sim(*drafter, r_src, r_dst, "IdentRename", 64u, 0.80);
        BE_W23_CHECK(drafter->stats.rename_substs >= 5ULL, "Expected auto-learned rename substitutions!");
    }

    /* 4d. Line-number gutter stripping ("NL DIGITS COLON SPACE code...") */
    {
        constexpr int32_t kNL = 10, kSP = 32, kCOL = 58, kD0 = 48, kD9 = 57;
        BeEditCopyGutterConfig gcfg{};
        gcfg.enabled = true; gcfg.newline_tok = kNL; gcfg.space_tok = kSP;
        gcfg.colon_tok = kCOL; gcfg.digit_tok_min = kD0; gcfg.digit_tok_max = kD9;
        drafter->configure_gutter(gcfg);

        std::vector<int32_t> g_src, g_dst;
        for (int line = 0; line < 24; ++line) {
            g_src.push_back(kNL);
            g_src.push_back(kD0 + (line / 10));
            g_src.push_back(kD0 + (line % 10));
            g_src.push_back(kCOL);
            g_src.push_back(kSP);
            g_dst.push_back(kNL);
            for (int w = 0; w < 18; ++w) {
                const int32_t tok = 3000 + line * 20 + w;
                g_src.push_back(tok);
                g_dst.push_back(tok);
            }
        }
        run_lossless_editcopy_sim(*drafter, g_src, g_dst, "GutterStrip", 128u, 0.90);
        BE_W23_CHECK(drafter->stats.gutter_skips >= 10ULL, "Expected gutter skips!");
        drafter->configure_gutter(BeEditCopyGutterConfig{});
    }

    /* 4e. JSON escape translation (raw code -> JSON tool-call string argument) */
    {
        constexpr int32_t kNL = 10, kEscNL = 810, kQT = 34, kEscQT = 834, kBS = 92, kEscBS = 892;
        BeEditCopyJsonConfig jcfg{};
        jcfg.enabled = true;
        jcfg.raw_newline = kNL; jcfg.esc_newline = kEscNL;
        jcfg.raw_quote = kQT;   jcfg.esc_quote = kEscQT;
        jcfg.raw_backslash = kBS; jcfg.esc_backslash = kEscBS;
        drafter->configure_json_escape(jcfg);

        std::vector<int32_t> j_src, j_dst;
        for (int i = 0; i < 400; ++i) {
            int32_t t = 4000 + i;
            if (i % 19 == 7)  t = kNL;
            if (i % 23 == 11) t = kQT;
            if (i % 37 == 5)  t = kBS;
            j_src.push_back(t);
            j_dst.push_back(jcfg.to_escaped(t));
        }
        run_lossless_editcopy_sim(*drafter, j_src, j_dst, "JsonEscapeRewrite", 128u, 0.90);
        BE_W23_CHECK(drafter->stats.json_escapes >= 15ULL, "Expected JSON escape translations!");
        drafter->configure_json_escape(BeEditCopyJsonConfig{});
    }

    /* 4f. Novel unseen text -> automatic neural-bypass with 0 wasted proposals! */
    {
        std::vector<int32_t> novel(120);
        for (size_t i = 0; i < novel.size(); ++i) novel[i] = 80000 + static_cast<int32_t>(i);
        run_lossless_editcopy_sim(*drafter, src, novel, "NeuralBypass", 0u, 0.0);
        BE_W23_CHECK(drafter->stats.total_proposed == 0ULL && drafter->stats.bypass_calls == novel.size(),
                     "Novel text should bypass 100%% with 0 wasted verify passes!");
    }

    /* 4g. PreThinkCkpt thinking-strip immunity & TailDenseCkptRing 4K-delta eviction */
    {
        BePreThinkCkptTable pt{};
        pt.reset();
        std::vector<int32_t> turn1(512);
        for (size_t i = 0; i < turn1.size(); ++i) turn1[i] = 500 + static_cast<int32_t>(i);
        const uint32_t slot = pt.save_pre_think(turn1.data(), 320u, 320u, 7u);
        pt.close_think(slot, 450u);

        /* Next turn strips <think>...</think> (tokens [320..450)) and appends user follow-up! */
        std::vector<int32_t> turn2(turn1.begin(), turn1.begin() + 320);
        for (int i = 0; i < 64; ++i) turn2.push_back(99000 + i);
        const int32_t hit = pt.find_deepest_match(turn2.data(), static_cast<uint32_t>(turn2.size()));
        BE_W23_CHECK(hit == static_cast<int32_t>(slot), "PreThinkCkpt failed thinking-strip match!");
        BE_W23_CHECK(pt.entries[hit].saved_pos == 320u && pt.entries[hit].swa_ring_head == (320u & 127u) &&
                     pt.entries[hit].stripped_tokens_saved == 320u,
                     "PreThinkCkpt metadata mismatch!");

        BeTailDenseCkptRing td{};
        td.reset(512u, 256u);
        std::vector<int32_t> seq(2048);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = 700 + static_cast<int32_t>(i);
        /* Record 1 protected PreThink checkpoint + 80 tail-dense 4K-delta checkpoints (forces eviction!) */
        td.record(seq.data(), 256u, 4096ULL, 4096u, kCkptFlagPreThink);
        for (uint32_t step = 1u; step <= 80u; ++step) {
            const uint32_t pos = 300u + step * 20u;
            td.record(seq.data(), pos, static_cast<uint64_t>(step) * 8192ULL, 137u, kCkptFlagTailDense | kCkptFlagToolCallWait);
        }
        /* PreThink checkpoint must survive eviction AND latest tail-dense checkpoint must hit! */
        const int32_t pt_hit   = td.find_longest_prefix(seq.data(), 260u);
        const int32_t tail_hit = td.find_longest_prefix(seq.data(), 1900u);
        BE_W23_CHECK(pt_hit >= 0 && td.entries[pt_hit].token_pos == 256u, "Protected PreThink evicted!");
        BE_W23_CHECK(tail_hit >= 0 && td.entries[tail_hit].token_pos == 1900u &&
                     (td.entries[tail_hit].delta_bytes % 4096u) == 0u,
                     "TailDense 4K-delta checkpoint mismatch!");
        std::printf("  [PASS] PreThinkCkpt (strip_saved=%u) + TailDenseCkptRing (4K-aligned, PreThink preserved)\n",
                    pt.entries[hit].stripped_tokens_saved);
    }
}

/* ============================================================================
 * Test 5: Lazy Per-Pass Staged SWA-128 Transaction Buffer (0-ULP + Rollback!)
 * ============================================================================ */
static void test_5_staged_swa128() {
    std::printf("=== Test 5: Lazy Per-Pass Staged SWA-128 (0-ULP M=1..192 + Rollback Safety) ===\n");
    HostRng rng(0x2357A128ULL);

    const uint32_t start_pos = 200u; /* > 128 so ring has wrapped around! */
    const uint32_t n_q = 8u, n_kv = 2u;
    const uint32_t dims[]   = {64u, 128u, 137u}; /* aligned + odd head_dim! */
    const uint32_t m_vals[] = {1u, 64u, 128u, 137u, 192u};

    for (uint32_t D : dims) {
        const uint32_t total_len = start_pos + 192u;
        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(total_len) * n_q * D);
        std::vector<__nv_bfloat16> h_k(static_cast<size_t>(total_len) * n_kv * D);
        std::vector<__nv_bfloat16> h_v(static_cast<size_t>(total_len) * n_kv * D);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = f32_to_bf16_rn_exact(rng.next_f32(-1.2f, 1.2f));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = f32_to_bf16_rn_exact(rng.next_f32(-1.2f, 1.2f));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = f32_to_bf16_rn_exact(rng.next_f32(-1.5f, 1.5f));

        /* Build initial committed ring for positions [0 .. start_pos - 1] (last 128 live) */
        const size_t ring_elems = static_cast<size_t>(n_kv) * kSwa128Window * D;
        std::vector<__nv_bfloat16> h_init_rk(ring_elems), h_init_rv(ring_elems);
        for (uint32_t pos = start_pos - kSwa128Window; pos < start_pos; ++pos) {
            const uint32_t slot = pos & (kSwa128Window - 1u);
            for (uint32_t h = 0u; h < n_kv; ++h) {
                std::memcpy(&h_init_rk[(static_cast<size_t>(h) * kSwa128Window + slot) * D],
                            &h_k[(static_cast<size_t>(pos) * n_kv + h) * D], D * sizeof(__nv_bfloat16));
                std::memcpy(&h_init_rv[(static_cast<size_t>(h) * kSwa128Window + slot) * D],
                            &h_v[(static_cast<size_t>(pos) * n_kv + h) * D], D * sizeof(__nv_bfloat16));
            }
        }

        /* Compute sequential M=1 GPU reference across [start_pos .. start_pos + 191] */
        BeStagedSwa128 ar_swa{};
        BE_W23_CUDA(ar_swa.init(n_kv, D, kSwa128MaxStageM));
        BE_W23_CUDA(cudaMemcpy(ar_swa.d_ring_k, h_init_rk.data(), ring_elems * 2ULL, cudaMemcpyHostToDevice));
        BE_W23_CUDA(cudaMemcpy(ar_swa.d_ring_v, h_init_rv.data(), ring_elems * 2ULL, cudaMemcpyHostToDevice));
        ar_swa.committed_pos = start_pos;

        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ob = nullptr;
        float* d_of = nullptr;
        BE_W23_CUDA(cudaMalloc(&d_q,  192ULL * n_q * D * 2ULL));
        BE_W23_CUDA(cudaMalloc(&d_k,  192ULL * n_kv * D * 2ULL));
        BE_W23_CUDA(cudaMalloc(&d_v,  192ULL * n_kv * D * 2ULL));
        BE_W23_CUDA(cudaMalloc(&d_ob, 192ULL * n_q * D * 2ULL));
        BE_W23_CUDA(cudaMalloc(&d_of, 192ULL * n_q * D * sizeof(float)));

        std::vector<__nv_bfloat16> ar_out_bf16(192ULL * n_q * D);
        std::vector<float>         ar_out_f32(192ULL * n_q * D);
        for (uint32_t step = 0u; step < 192u; ++step) {
            const uint32_t pos = start_pos + step;
            BE_W23_CUDA(cudaMemcpy(d_q, &h_q[static_cast<size_t>(pos) * n_q * D],  n_q * D * 2ULL,  cudaMemcpyHostToDevice));
            BE_W23_CUDA(cudaMemcpy(d_k, &h_k[static_cast<size_t>(pos) * n_kv * D], n_kv * D * 2ULL, cudaMemcpyHostToDevice));
            BE_W23_CUDA(cudaMemcpy(d_v, &h_v[static_cast<size_t>(pos) * n_kv * D], n_kv * D * 2ULL, cudaMemcpyHostToDevice));
            BE_W23_CUDA(ar_swa.stage_kv(d_k, d_v, 1u));
            BE_W23_CUDA(ar_swa.run_sdpa(d_q, d_ob, d_of, 1u, n_q));
            BE_W23_CUDA(ar_swa.commit(1u, 1u));
            BE_W23_CUDA(cudaMemcpy(&ar_out_bf16[static_cast<size_t>(step) * n_q * D], d_ob, n_q * D * 2ULL, cudaMemcpyDeviceToHost));
            BE_W23_CUDA(cudaMemcpy(&ar_out_f32[static_cast<size_t>(step) * n_q * D],  d_of, n_q * D * sizeof(float), cudaMemcpyDeviceToHost));
        }
        BE_W23_CUDA(cudaDeviceSynchronize());
        ar_swa.destroy();

        /* Exact CPU FP64 check on M=192 sample queries (0, 63, 127, 136, 191) */
        const double inv_sd = 1.0 / std::sqrt(static_cast<double>(D));
        const uint32_t fp64_chk[] = {0u, 63u, 127u, 136u, 191u};
        double worst_f64_err = 0.0;
        for (uint32_t step : fp64_chk) {
            const uint32_t q_pos = start_pos + step;
            const uint32_t k0    = q_pos - 127u;
            for (uint32_t qh = 0u; qh < n_q; ++qh) {
                const uint32_t kvh = qh / (n_q / n_kv);
                double sc[128];
                double mx = -1e300;
                for (uint32_t ki = 0u; ki < 128u; ++ki) {
                    const uint32_t kp = k0 + ki;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        dot += static_cast<double>(bf16_to_f32_host(h_q[(static_cast<size_t>(q_pos) * n_q + qh) * D + d])) *
                               static_cast<double>(bf16_to_f32_host(h_k[(static_cast<size_t>(kp) * n_kv + kvh) * D + d]));
                    }
                    sc[ki] = dot * inv_sd;
                    if (sc[ki] > mx) mx = sc[ki];
                }
                double sm = 0.0;
                double pr[128];
                for (uint32_t ki = 0u; ki < 128u; ++ki) { pr[ki] = std::exp(sc[ki] - mx); sm += pr[ki]; }
                for (uint32_t ki = 0u; ki < 128u; ++ki) pr[ki] /= sm;
                for (uint32_t d = 0u; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t ki = 0u; ki < 128u; ++ki) {
                        const uint32_t kp = k0 + ki;
                        acc += pr[ki] * static_cast<double>(bf16_to_f32_host(h_v[(static_cast<size_t>(kp) * n_kv + kvh) * D + d]));
                    }
                    const double err = std::fabs(static_cast<double>(ar_out_f32[(static_cast<size_t>(step) * n_q + qh) * D + d]) - acc);
                    if (err > worst_f64_err) worst_f64_err = err;
                }
            }
        }
        BE_W23_CHECK(worst_f64_err < 1e-4, "Staged SWA-128 vs CPU FP64 err=%.3e >= 1e-4", worst_f64_err);

        /* Batched Staged SWA-128 verification for M in {1, 64, 128, 137, 192} -> 0-ULP vs AR! */
        BeStagedSwa128 swa{};
        BE_W23_CUDA(swa.init(n_kv, D, kSwa128MaxStageM));
        BE_W23_CHECK(swa.d_stage_k == nullptr && swa.d_stage_v == nullptr, "Staging must be lazily allocated!");

        for (uint32_t M : m_vals) {
            BE_W23_CUDA(cudaMemcpy(swa.d_ring_k, h_init_rk.data(), ring_elems * 2ULL, cudaMemcpyHostToDevice));
            BE_W23_CUDA(cudaMemcpy(swa.d_ring_v, h_init_rv.data(), ring_elems * 2ULL, cudaMemcpyHostToDevice));
            swa.committed_pos = start_pos;

            BE_W23_CUDA(cudaMemcpy(d_q, &h_q[static_cast<size_t>(start_pos) * n_q * D],  static_cast<size_t>(M) * n_q * D * 2ULL,  cudaMemcpyHostToDevice));
            BE_W23_CUDA(cudaMemcpy(d_k, &h_k[static_cast<size_t>(start_pos) * n_kv * D], static_cast<size_t>(M) * n_kv * D * 2ULL, cudaMemcpyHostToDevice));
            BE_W23_CUDA(cudaMemcpy(d_v, &h_v[static_cast<size_t>(start_pos) * n_kv * D], static_cast<size_t>(M) * n_kv * D * 2ULL, cudaMemcpyHostToDevice));

            BE_W23_CUDA(swa.stage_kv(d_k, d_v, M));
            BE_W23_CUDA(swa.run_sdpa(d_q, d_ob, d_of, M, n_q));
            BE_W23_CUDA(cudaDeviceSynchronize());

            /* Verify committed ring is 100% UNTOUCHED before commit! */
            std::vector<__nv_bfloat16> chk_rk(ring_elems), chk_rv(ring_elems);
            BE_W23_CUDA(cudaMemcpy(chk_rk.data(), swa.d_ring_k, ring_elems * 2ULL, cudaMemcpyDeviceToHost));
            BE_W23_CUDA(cudaMemcpy(chk_rv.data(), swa.d_ring_v, ring_elems * 2ULL, cudaMemcpyDeviceToHost));
            BE_W23_CHECK(std::memcmp(chk_rk.data(), h_init_rk.data(), ring_elems * 2ULL) == 0 &&
                         std::memcmp(chk_rv.data(), h_init_rv.data(), ring_elems * 2ULL) == 0,
                         "Committed SWA-128 ring mutated before commit (D=%u M=%u)!", D, M);

            /* Verify 0-ULP bit-for-bit equality (BOTH BF16 & FP32) vs sequential M=1 AR! */
            std::vector<__nv_bfloat16> got_b(static_cast<size_t>(M) * n_q * D);
            std::vector<float>         got_f(static_cast<size_t>(M) * n_q * D);
            BE_W23_CUDA(cudaMemcpy(got_b.data(), d_ob, got_b.size() * 2ULL, cudaMemcpyDeviceToHost));
            BE_W23_CUDA(cudaMemcpy(got_f.data(), d_of, got_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < got_b.size(); ++i) {
                BE_W23_CHECK(bf16_bits_host(got_b[i]) == bf16_bits_host(ar_out_bf16[i]),
                             "Staged SWA-128 BF16 mismatch vs M=1 AR (D=%u M=%u idx=%zu)", D, M, i);
                BE_W23_CHECK(f32_bits_host(got_f[i]) == f32_bits_host(ar_out_f32[i]),
                             "Staged SWA-128 FP32 mismatch vs M=1 AR (D=%u M=%u idx=%zu)", D, M, i);
            }
        }

        /* Partial-accept & rollback verification for n_acc in {0, 1, 73, 191} (from M=192 staged pass!) */
        const uint32_t acc_cases[] = {0u, 1u, 73u, 191u};
        for (uint32_t n_acc : acc_cases) {
            BE_W23_CUDA(cudaMemcpy(swa.d_ring_k, h_init_rk.data(), ring_elems * 2ULL, cudaMemcpyHostToDevice));
            BE_W23_CUDA(cudaMemcpy(swa.d_ring_v, h_init_rv.data(), ring_elems * 2ULL, cudaMemcpyHostToDevice));
            swa.committed_pos = start_pos;

            BE_W23_CUDA(swa.stage_kv(d_k, d_v, 192u));
            BE_W23_CUDA(swa.commit(n_acc, 192u));
            BE_W23_CUDA(cudaDeviceSynchronize());
            BE_W23_CHECK(swa.committed_pos == start_pos + n_acc, "committed_pos mismatch!");

            std::vector<__nv_bfloat16> got_rk(ring_elems), got_rv(ring_elems);
            BE_W23_CUDA(cudaMemcpy(got_rk.data(), swa.d_ring_k, ring_elems * 2ULL, cudaMemcpyDeviceToHost));
            BE_W23_CUDA(cudaMemcpy(got_rv.data(), swa.d_ring_v, ring_elems * 2ULL, cudaMemcpyDeviceToHost));

            /* Every slot in the 128-slot ring MUST hold exact token in [new_pos - 128 .. new_pos - 1] */
            const uint32_t new_pos = start_pos + n_acc;
            for (uint32_t pos = new_pos - kSwa128Window; pos < new_pos; ++pos) {
                const uint32_t slot = pos & (kSwa128Window - 1u);
                for (uint32_t h = 0u; h < n_kv; ++h) {
                    const size_t ring_off = (static_cast<size_t>(h) * kSwa128Window + slot) * D;
                    const size_t src_off  = (static_cast<size_t>(pos) * n_kv + h) * D;
                    BE_W23_CHECK(std::memcmp(&got_rk[ring_off], &h_k[src_off], D * 2ULL) == 0 &&
                                 std::memcmp(&got_rv[ring_off], &h_v[src_off], D * 2ULL) == 0,
                                 "SWA-128 commit corruption (D=%u n_acc=%u pos=%u slot=%u h=%u)!",
                                 D, n_acc, pos, slot, h);
                }
            }
        }

        swa.destroy();
        BE_W23_CUDA(cudaFree(d_q));
        BE_W23_CUDA(cudaFree(d_k));
        BE_W23_CUDA(cudaFree(d_v));
        BE_W23_CUDA(cudaFree(d_ob));
        BE_W23_CUDA(cudaFree(d_of));
        std::printf("  [PASS] StagedSwa128 D=%-3u | M={1,64,128,137,192} 0-ULP vs M=1 AR | "
                    "vs FP64 max_err=%.2e | commit/rollback n_acc={0,1,73,191} 0-corruption\n",
                    D, worst_f64_err);
    }
}

/* ============================================================================
 * Test 6 & 7: WIDE_CSR (M<=1024) Exhaustive Verification + Palindromic ABBA Bench
 * ============================================================================ */
static void make_routing_fixture(
    std::vector<int32_t>& ids,
    std::vector<float>&   weights,
    uint32_t M, uint32_t E, uint32_t top_k,
    uint64_t seed, bool hot_zipf_skew, bool inject_masked_rows = false)
{
    HostRng rng(seed);
    ids.assign(static_cast<size_t>(M) * top_k, -1);
    weights.assign(static_cast<size_t>(M) * top_k, 0.0f);
    std::vector<uint8_t> used(E, 0u);
    const uint32_t hot_e = std::max<uint32_t>(top_k + 2u, E / 16u);

    for (uint32_t m = 0u; m < M; ++m) {
        std::fill(used.begin(), used.end(), 0u);
        if (inject_masked_rows && (m % 29u == 13u)) {
            continue; /* leave row masked (-1) to verify sentinel handling */
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e = 0u;
            for (int tries = 0; tries < 64; ++tries) {
                if (hot_zipf_skew && (rng.next_u32() % 100u) < 75u) {
                    e = rng.next_u32() % std::min(hot_e, E);
                } else {
                    e = rng.next_u32() % E;
                }
                if (!used[e]) break;
            }
            while (used[e]) e = (e + 1u) % E;
            used[e] = 1u;
            ids[static_cast<size_t>(m) * top_k + k]     = static_cast<int32_t>(e);
            weights[static_cast<size_t>(m) * top_k + k] = rng.next_f32(0.05f, 1.0f);
        }
    }
}

static void test_6_wide_csr_1024_correctness() {
    std::printf("=== Test 6: Atomic-Free 2-Stage Deterministic WIDE_CSR (M<=1024, E<=512, k<=16) ===\n");
    BeWideCsr1024Workspace ws{};
    BE_W23_CUDA(ws.init());

    struct Shape { uint32_t M, E, k; bool skew; bool masked; };
    const Shape cases[] = {
        {1u,    137u,  6u, false, false},
        {63u,   256u,  8u, false, false},
        {64u,   256u,  8u, true,  false},
        {137u,  317u,  7u, true,  true},
        {192u,  256u,  8u, true,  false},
        {317u,  512u, 10u, false, true},
        {512u,  512u, 10u, true,  false},
        {1024u, 256u,  8u, true,  false},
        {1024u, 512u, 10u, true,  false},
        {1024u, 512u, 16u, true,  false},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Shape& sc = cases[ci];
        std::vector<int32_t> h_ids;
        std::vector<float>   h_w;
        make_routing_fixture(h_ids, h_w, sc.M, sc.E, sc.k, 0x23C50000ULL + ci * 97ULL, sc.skew, sc.masked);

        /* Exact CPU reference (strictly ascending token_row within every expert) */
        std::vector<std::vector<uint32_t>> ref_rows(sc.E), ref_slots(sc.E);
        std::vector<std::vector<float>>    ref_w(sc.E);
        uint32_t total_valid = 0u;
        for (uint32_t m = 0u; m < sc.M; ++m) {
            for (uint32_t k = 0u; k < sc.k; ++k) {
                const int32_t e = h_ids[static_cast<size_t>(m) * sc.k + k];
                if (e >= 0 && static_cast<uint32_t>(e) < sc.E) {
                    ref_rows[e].push_back(m);
                    ref_slots[e].push_back(k);
                    ref_w[e].push_back(h_w[static_cast<size_t>(m) * sc.k + k]);
                    ++total_valid;
                }
            }
        }
        std::vector<uint32_t> ref_off(sc.E + 1u, 0u);
        std::vector<int32_t>  ref_r_flat, ref_s_flat;
        std::vector<float>    ref_w_flat;
        ref_r_flat.reserve(total_valid);
        ref_s_flat.reserve(total_valid);
        ref_w_flat.reserve(total_valid);
        for (uint32_t e = 0u; e < sc.E; ++e) {
            ref_off[e] = static_cast<uint32_t>(ref_r_flat.size());
            for (size_t j = 0; j < ref_rows[e].size(); ++j) {
                ref_r_flat.push_back(static_cast<int32_t>(ref_rows[e][j]));
                ref_s_flat.push_back(static_cast<int32_t>(ref_slots[e][j]));
                ref_w_flat.push_back(ref_w[e][j]);
            }
        }
        ref_off[sc.E] = total_valid;

        const size_t max_pairs = static_cast<size_t>(sc.M) * sc.k;
        int32_t  *d_ids = nullptr, *d_rows = nullptr, *d_slots = nullptr;
        float    *d_w   = nullptr, *d_out_w = nullptr;
        uint32_t *d_off = nullptr;
        BE_W23_CUDA(cudaMalloc(&d_ids,   max_pairs * sizeof(int32_t)));
        BE_W23_CUDA(cudaMalloc(&d_w,     max_pairs * sizeof(float)));
        BE_W23_CUDA(cudaMalloc(&d_off,   (sc.E + 1u) * sizeof(uint32_t)));
        BE_W23_CUDA(cudaMalloc(&d_rows,  max_pairs * sizeof(int32_t)));
        BE_W23_CUDA(cudaMalloc(&d_slots, max_pairs * sizeof(int32_t)));
        BE_W23_CUDA(cudaMalloc(&d_out_w, max_pairs * sizeof(float)));
        BE_W23_CUDA(cudaMemcpy(d_ids, h_ids.data(), max_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        BE_W23_CUDA(cudaMemcpy(d_w,   h_w.data(),   max_pairs * sizeof(float),   cudaMemcpyHostToDevice));

        std::vector<uint32_t> got_off(sc.E + 1u);
        std::vector<int32_t>  got_rows(total_valid), got_slots(total_valid);
        std::vector<float>    got_w(total_valid);

        /* Run 10 consecutive iterations -> verify 100% bit-identical ascending determinism every run! */
        for (int rep = 0; rep < 10; ++rep) {
            BE_W23_CUDA(cudaMemset(d_rows,  0xFF, max_pairs * sizeof(int32_t)));
            BE_W23_CUDA(cudaMemset(d_slots, 0xFF, max_pairs * sizeof(int32_t)));
            BE_W23_CUDA(ws.launch(d_ids, d_w, d_off, d_rows, d_slots, d_out_w, sc.M, sc.E, sc.k));
            BE_W23_CUDA(cudaDeviceSynchronize());
            BE_W23_CUDA(cudaMemcpy(got_off.data(),   d_off,   (sc.E + 1u) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            BE_W23_CUDA(cudaMemcpy(got_rows.data(),  d_rows,  total_valid * sizeof(int32_t),  cudaMemcpyDeviceToHost));
            BE_W23_CUDA(cudaMemcpy(got_slots.data(), d_slots, total_valid * sizeof(int32_t),  cudaMemcpyDeviceToHost));
            BE_W23_CUDA(cudaMemcpy(got_w.data(),     d_out_w, total_valid * sizeof(float),    cudaMemcpyDeviceToHost));

            BE_W23_CHECK(got_off == ref_off, "WIDE_CSR offsets mismatch (M=%u E=%u k=%u rep=%d)!", sc.M, sc.E, sc.k, rep);
            BE_W23_CHECK(got_rows == ref_r_flat, "WIDE_CSR rows non-deterministic/unsorted (M=%u E=%u k=%u rep=%d)!", sc.M, sc.E, sc.k, rep);
            BE_W23_CHECK(got_slots == ref_s_flat, "WIDE_CSR slots mismatch (M=%u E=%u k=%u rep=%d)!", sc.M, sc.E, sc.k, rep);
            for (uint32_t i = 0u; i < total_valid; ++i) {
                BE_W23_CHECK(f32_bits_host(got_w[i]) == f32_bits_host(ref_w_flat[i]),
                             "WIDE_CSR weight bits mismatch at %u!", i);
            }
        }

        BE_W23_CUDA(cudaFree(d_ids));
        BE_W23_CUDA(cudaFree(d_w));
        BE_W23_CUDA(cudaFree(d_off));
        BE_W23_CUDA(cudaFree(d_rows));
        BE_W23_CUDA(cudaFree(d_slots));
        BE_W23_CUDA(cudaFree(d_out_w));

        std::printf("  [PASS] WIDE_CSR M=%-4u E=%-3u k=%-2u (%s%s) | 10/10 runs 100%% bit-identical ascending (%u pairs)\n",
                    sc.M, sc.E, sc.k, sc.skew ? "Zipf" : "Unif", sc.masked ? "+mask" : "", total_valid);
    }
    ws.destroy();
}

static void test_7_wide_csr_palindromic_abba_bench() {
    std::printf("=== Test 7: Palindromic ABBA Benchmark (7 Probes, Warmup Discarded): WIDE_CSR vs Atomic CSR ===\n");
    BeWideCsr1024Workspace ws{};
    BE_W23_CUDA(ws.init());

    cudaStream_t stream = nullptr;
    BE_W23_CUDA(cudaStreamCreate(&stream));
    cudaEvent_t ev0{}, ev1{};
    BE_W23_CUDA(cudaEventCreate(&ev0));
    BE_W23_CUDA(cudaEventCreate(&ev1));

    struct BenchShape { uint32_t M, E, k; bool skew; };
    const BenchShape shapes[] = {
        {64u,   256u,  8u, true},
        {192u,  256u,  8u, true},
        {512u,  256u,  8u, true},
        {1024u, 256u,  8u, true},
        {64u,   512u, 10u, true},
        {192u,  512u, 10u, true},
        {512u,  512u, 10u, true},
        {1024u, 512u, 10u, true},
    };

    constexpr int kWarmupIters = 20;
    constexpr int kBatchIters  = 100;
    constexpr int kProbes      = 7; /* >= 5 palindromic ABBA probes */

    for (const BenchShape& bs : shapes) {
        std::vector<int32_t> h_ids;
        std::vector<float>   h_w;
        make_routing_fixture(h_ids, h_w, bs.M, bs.E, bs.k, 0xABBA0000ULL + bs.M * 17ULL + bs.E, bs.skew, false);

        const size_t total = static_cast<size_t>(bs.M) * bs.k;
        int32_t  *d_ids = nullptr, *d_rows = nullptr, *d_slots = nullptr;
        float    *d_w = nullptr, *d_out_w = nullptr;
        uint32_t *d_off = nullptr, *d_cnt = nullptr, *d_cur = nullptr;
        BE_W23_CUDA(cudaMalloc(&d_ids,   total * sizeof(int32_t)));
        BE_W23_CUDA(cudaMalloc(&d_w,     total * sizeof(float)));
        BE_W23_CUDA(cudaMalloc(&d_off,   (bs.E + 1u) * sizeof(uint32_t)));
        BE_W23_CUDA(cudaMalloc(&d_cnt,   bs.E * sizeof(uint32_t)));
        BE_W23_CUDA(cudaMalloc(&d_cur,   bs.E * sizeof(uint32_t)));
        BE_W23_CUDA(cudaMalloc(&d_rows,  total * sizeof(int32_t)));
        BE_W23_CUDA(cudaMalloc(&d_slots, total * sizeof(int32_t)));
        BE_W23_CUDA(cudaMalloc(&d_out_w, total * sizeof(float)));
        BE_W23_CUDA(cudaMemcpy(d_ids, h_ids.data(), total * sizeof(int32_t), cudaMemcpyHostToDevice));
        BE_W23_CUDA(cudaMemcpy(d_w,   h_w.data(),   total * sizeof(float),   cudaMemcpyHostToDevice));

        const uint32_t pair_blks = static_cast<uint32_t>((total + 255ULL) >> 8u);

        auto run_wide = [&]() {
            BE_W23_CUDA(ws.launch(d_ids, d_w, d_off, d_rows, d_slots, d_out_w, bs.M, bs.E, bs.k, stream, true));
        };
        auto run_atomic = [&]() {
            BE_W23_CUDA(cudaMemsetAsync(d_cnt, 0, bs.E * sizeof(uint32_t), stream));
            BE_W23_CUDA(be_launch_pdl(stream, dim3(pair_blks), dim3(256), 0, true,
                k_baseline_atomic_csr_hist_pdl, d_ids, d_cnt, static_cast<uint32_t>(total), bs.E));
            BE_W23_CUDA(be_launch_pdl(stream, dim3(1), dim3(512), 0, true,
                k_baseline_atomic_csr_prefix_pdl, d_cnt, d_off, d_cur, bs.E));
            BE_W23_CUDA(be_launch_pdl(stream, dim3(pair_blks), dim3(256), 0, true,
                k_baseline_atomic_csr_scatter_pdl, d_ids, d_w, d_cur, d_rows, d_slots, d_out_w, bs.M, bs.E, bs.k));
        };

        /* Discard warmup */
        for (int i = 0; i < kWarmupIters; ++i) { run_wide(); run_atomic(); }
        BE_W23_CUDA(cudaStreamSynchronize(stream));

        auto time_batch_us = [&](auto&& fn) -> double {
            BE_W23_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kBatchIters; ++i) fn();
            BE_W23_CUDA(cudaEventRecord(ev1, stream));
            BE_W23_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            BE_W23_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return (static_cast<double>(ms) * 1000.0) / static_cast<double>(kBatchIters);
        };

        /* Palindromic ABBA probes */
        std::vector<double> wide_us, atom_us;
        wide_us.reserve(kProbes * 2);
        atom_us.reserve(kProbes * 2);
        for (int p = 0; p < kProbes; ++p) {
            wide_us.push_back(time_batch_us(run_wide));   /* A */
            atom_us.push_back(time_batch_us(run_atomic)); /* B */
            atom_us.push_back(time_batch_us(run_atomic)); /* B */
            wide_us.push_back(time_batch_us(run_wide));   /* A */
        }
        std::sort(wide_us.begin(), wide_us.end());
        std::sort(atom_us.begin(), atom_us.end());
        const double med_w = wide_us[wide_us.size() / 2];
        const double med_a = atom_us[atom_us.size() / 2];
        const double spd   = med_a / med_w;

        std::printf("  [ABBA] M=%-4u E=%-3u k=%-2u | WIDE_CSR=%6.2f us | AtomicCSR=%6.2f us | "
                    "speedup=%.2fx | deterministic=YES\n",
                    bs.M, bs.E, bs.k, med_w, med_a, spd);

        BE_W23_CUDA(cudaFree(d_ids));
        BE_W23_CUDA(cudaFree(d_w));
        BE_W23_CUDA(cudaFree(d_off));
        BE_W23_CUDA(cudaFree(d_cnt));
        BE_W23_CUDA(cudaFree(d_cur));
        BE_W23_CUDA(cudaFree(d_rows));
        BE_W23_CUDA(cudaFree(d_slots));
        BE_W23_CUDA(cudaFree(d_out_w));
    }

    BE_W23_CUDA(cudaEventDestroy(ev0));
    BE_W23_CUDA(cudaEventDestroy(ev1));
    BE_W23_CUDA(cudaStreamDestroy(stream));
    ws.destroy();
}

} /* namespace */

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    BE_W23_CUDA(cudaGetDevice(&dev));
    BE_W23_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("Wave 23 Verification Suite on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_1_roce_4x_relayfree_allgather();
    test_2_roce_4x_paired_reducescatter_fp32();
    test_3_roce_3x_triangle_ring();
    test_4_editcopy_and_ckpts();
    test_5_staged_swa128();
    test_6_wide_csr_1024_correctness();
    test_7_wide_csr_palindromic_abba_bench();

    std::printf("ALL WAVE 23 TESTS PASSED (0-ULP, 0-CORRUPTION, 0-RELAY, DETERMINISTIC WIDE_CSR)!\n");
    return 0;
}
