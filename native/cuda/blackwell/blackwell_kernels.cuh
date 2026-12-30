/*
 * blackwell_kernels.cuh — High-SM-count Blackwell Datacenter & Workstation kernel suite.
 *
 * Targets:
 *   - DGX Station GB300 & B300 / HGX B300 (sm_103a, 160 SMs, 7.1-8.0 TB/s HBM3e, tcgen05/TMEM)
 *   - B200 (sm_100a, 148 SMs, 8.0 TB/s HBM3e, tcgen05/TMEM)
 *   - RTX PRO 6000 Blackwell (sm_120a, 188 SMs, 1,792 GB/s discrete GDDR7)
 *
 * Architectural laws enforced across all kernels:
 *   1. Zero-copy M_PAD=8 (`alloc_rows = max(rows, 8)`) eliminates 326 pad/unpad launches/token.
 *   2. Programmatic Dependent Launch (`BE_PDL_ENTRY()`) on every decode kernel overlaps block
 *      scheduling across dependent stream/graph edges with bit-identical results on or off.
 *   3. End-to-end 2-kernel 128-bit streaming BF16 & 4-bit Affine mega-fused bottleneck mHC
 *      (`hc_down_bot` + `hc_up_mix`) with register-resident `rank=256, hc=4` fast path.
 *   4. Zero-sync BF16 Routed MoE Path A (`routes <= 1024`, `B=1..128`, `E <= 2048`) via single-CTA
 *      zero-atomic `tile_cap=8` planner + 128-bit `L1::no_allocate` streaming expert GEMVs +
 *      deterministic fixed-slot combine, paired with Path B (`cublasGemmGroupedBatchedEx`).
 *   5. Full-SM-saturating lock-free `<= 32`-register, 0-spill multi-CTA fused BF16 Router GEMV +
 *      self-resetting `atom.acq_rel.gpu` counter + warp-parallel Top-K (+ optional shared gate).
 *   6. 8-warp 256-key-block single-stream & multi-lane batched gated QSA/SDPA (`hd=64/128/256`,
 *      `FP8 E4M3`, `Q8_0 INT8`, `BF16` KV) with deterministic warp 0..7 LSE merge so `q_len=1` is
 *      0-ULP bit-identical to `q_len=2..=16` AND matches multi-lane QSA across the 2048 boundary.
 *   7. Strict Graph-Invariant & Row-Invariant 0-ULP `AR (M=1) == Native MTP (M=2..=16)`: never
 *      gate an `M=1..=16` kernel's arithmetic path on whether CUDA Graph capture is active.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "be_quant_math.cuh"

namespace bloodengine::blackwell {

using namespace bloodengine::cuda_math;

/* Compile-time guard identifying datacenter Blackwell (sm_100a / sm_103a) with tcgen05 TMEM */
__device__ __forceinline__ constexpr bool has_tcgen05_tmem() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200)
    return true;
#else
    return false;
#endif
}

__device__ __forceinline__ float bw_quiet_nan() {
    return __uint_as_float(0x7fc00000u);
}

__device__ __forceinline__ float bw_warp_sum_rn(float v) {
    #pragma unroll
    for (uint32_t m = 16u; m != 0u; m >>= 1u) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, static_cast<int>(m)));
    }
    return v;
}

__device__ __forceinline__ float bw_dot_bf16x8_u4(uint4 qx, uint4 qw, float acc) {
    acc = fmaf(__uint_as_float(qx.x << 16),         __uint_as_float(qw.x << 16),         acc);
    acc = fmaf(__uint_as_float(qx.x & 0xffff0000u), __uint_as_float(qw.x & 0xffff0000u), acc);
    acc = fmaf(__uint_as_float(qx.y << 16),         __uint_as_float(qw.y << 16),         acc);
    acc = fmaf(__uint_as_float(qx.y & 0xffff0000u), __uint_as_float(qw.y & 0xffff0000u), acc);
    acc = fmaf(__uint_as_float(qx.z << 16),         __uint_as_float(qw.z << 16),         acc);
    acc = fmaf(__uint_as_float(qx.z & 0xffff0000u), __uint_as_float(qw.z & 0xffff0000u), acc);
    acc = fmaf(__uint_as_float(qx.w << 16),         __uint_as_float(qw.w << 16),         acc);
    acc = fmaf(__uint_as_float(qx.w & 0xffff0000u), __uint_as_float(qw.w & 0xffff0000u), acc);
    return acc;
}

__device__ __forceinline__ uint32_t bw_atom_acq_rel_add_u32(uint32_t* ptr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

/* ============================================================================
 * 1. RMSNorm, Zero-Copy M_PAD=8 Pad/Unpad & 5-Way Horizontal Projection Split
 * ============================================================================ */
struct RmsNormDesc {
    const float* x;
    const float* w;
    float* out;
    uint32_t n;
    float eps;
};

__global__ __launch_bounds__(256, 4) void k_blackwell_rmsnorm_f32(
    const __grid_constant__ RmsNormDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float smem[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    float ss = 0.0f;
    for (uint32_t i = tid; i < d.n; i += blockDim.x) {
        float v = d.x[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0u) smem[warp] = ss;
    __syncthreads();

    if (warp == 0u) {
        float val = (lane < (blockDim.x >> 5u)) ? smem[lane] : 0.0f;
        float total = warp_reduce_sum(val);
        if (lane == 0u) smem[0] = rsqrtf(total / static_cast<float>(d.n) + d.eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (uint32_t i = tid; i < d.n; i += blockDim.x) {
        d.out[i] = d.x[i] * inv_rms * d.w[i];
    }
}

__host__ __device__ __forceinline__ uint32_t blackwell_mpad8_alloc_rows(uint32_t rows) {
    return (rows < 8u) ? 8u : ((rows + 7u) & ~7u);
}

__global__ __launch_bounds__(256, 4) void k_blackwell_pad_rows_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ x_pad,
    uint32_t m,
    uint32_t k)
{
    BE_PDL_ENTRY();
    const uint32_t g8_per_row = k >> 3u;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= 8u * g8_per_row) return;
    const uint32_t row = gid / g8_per_row;
    const uint32_t col8 = (gid - row * g8_per_row) << 3u;
    const size_t off = static_cast<size_t>(row) * k + col8;
    if (row < m) {
        const __nv_bfloat16* src = x + off;
        __nv_bfloat16* dst = x_pad + off;
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15ull) == 0ull) {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[j] = src[j];
        }
    } else {
        __nv_bfloat16* dst = x_pad + off;
        if ((reinterpret_cast<uintptr_t>(dst) & 15ull) == 0ull) {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[j] = __float2bfloat16_rn(0.0f);
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_blackwell_unpad_rows_bf16(
    const __nv_bfloat16* __restrict__ y_pad,
    __nv_bfloat16* __restrict__ out,
    uint32_t m,
    uint32_t n)
{
    BE_PDL_ENTRY();
    const uint32_t total_g8 = (m * n) >> 3u;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_g8) return;
    const size_t off = static_cast<size_t>(gid) << 3u;
    if (((reinterpret_cast<uintptr_t>(y_pad + off) | reinterpret_cast<uintptr_t>(out + off)) & 15ull) == 0ull) {
        *reinterpret_cast<uint4*>(out + off) = *reinterpret_cast<const uint4*>(y_pad + off);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) out[off + j] = y_pad[off + j];
    }
}

struct BlackwellSplitRowsDesc {
    const __nv_bfloat16* src;
    __nv_bfloat16* dst[5];
    uint32_t rows;
    uint32_t total_g8;
    uint32_t num_dsts;
    uint32_t off_g8[5];
    uint32_t wid_g8[5];
};

__global__ __launch_bounds__(256, 4) void k_blackwell_split_rows_bf16_g8(
    const __grid_constant__ BlackwellSplitRowsDesc d)
{
    BE_PDL_ENTRY();
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(d.rows) * d.total_g8;
    if (tid >= total) return;
    const uint32_t row = static_cast<uint32_t>(tid / d.total_g8);
    const uint32_t g = static_cast<uint32_t>(tid - static_cast<uint64_t>(row) * d.total_g8);
    const uint4 v = reinterpret_cast<const uint4*>(d.src)[tid];

    #pragma unroll
    for (uint32_t s = 0u; s < 5u; ++s) {
        if (s < d.num_dsts && g >= d.off_g8[s] && g < d.off_g8[s] + d.wid_g8[s]) {
            uint32_t local_g = g - d.off_g8[s];
            reinterpret_cast<uint4*>(d.dst[s])[static_cast<uint64_t>(row) * d.wid_g8[s] + local_g] = v;
            return;
        }
    }
}

/* ============================================================================
 * 2. Load-Time Lossless Weight Materialization (H32 / H128 Hadamard, Affine,
 *    and Expert Gate+Up Bank Stacking into 16B-Aligned BF16 for tcgen05)
 * ============================================================================ */
__global__ __launch_bounds__(256, 4) void k_blackwell_hadamard_h32_bf16_inplace(
    __nv_bfloat16* __restrict__ w,
    uint64_t total_blocks32)
{
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    if (warp_id >= total_blocks32) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t idx = warp_id * 32ull + lane;
    float v = warp_fwht32(bf16_to_f32_exact(w[idx]), lane);
    w[idx] = f32_to_bf16_rn_exact(v);
}

__global__ __launch_bounds__(256, 4) void k_blackwell_hadamard_h128_bf16_inplace(
    __nv_bfloat16* __restrict__ w,
    uint64_t total_blocks128)
{
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    if (warp_id >= total_blocks128) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t i0 = warp_id * 128ull + static_cast<uint64_t>(lane) * 4ull;
    float v0 = bf16_to_f32_exact(w[i0 + 0u]);
    float v1 = bf16_to_f32_exact(w[i0 + 1u]);
    float v2 = bf16_to_f32_exact(w[i0 + 2u]);
    float v3 = bf16_to_f32_exact(w[i0 + 3u]);
    warp_fwht128(v0, v1, v2, v3, lane);
    w[i0 + 0u] = f32_to_bf16_rn_exact(v0);
    w[i0 + 1u] = f32_to_bf16_rn_exact(v1);
    w[i0 + 2u] = f32_to_bf16_rn_exact(v2);
    w[i0 + 3u] = f32_to_bf16_rn_exact(v3);
}

struct BlackwellAffineDequantDesc {
    const uint32_t* w;
    const __nv_bfloat16* scales;
    const __nv_bfloat16* biases;
    __nv_bfloat16* out;
    uint32_t n;
    uint32_t k;
    uint32_t bits;
    uint32_t group_size;
    uint32_t w_row_words;
    uint32_t sb_row_stride;
};

__global__ __launch_bounds__(256, 4) void k_blackwell_dequant_affine_bf16(
    const __grid_constant__ BlackwellAffineDequantDesc d)
{
    const uint32_t g8_per_row = d.k >> 3u;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= static_cast<uint64_t>(d.n) * g8_per_row) return;
    const uint32_t row = static_cast<uint32_t>(gid / g8_per_row);
    const uint32_t g8 = static_cast<uint32_t>(gid - static_cast<uint64_t>(row) * g8_per_row);
    const uint32_t* rw = d.w + static_cast<size_t>(row) * d.w_row_words;
    const uint32_t mask = (1u << d.bits) - 1u;
    const uint32_t grp = (g8 << 3u) / d.group_size;
    const size_t sb_idx = static_cast<size_t>(row) * d.sb_row_stride + grp;
    const float sc = bf16_to_f32_exact(d.scales[sb_idx]);
    const float bi = bf16_to_f32_exact(d.biases[sb_idx]);

    float vals[8];
    const uint32_t bit0 = g8 * 8u * d.bits;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t bit = bit0 + j * d.bits;
        const uint32_t wi = bit >> 5u;
        const uint32_t sh = bit & 31u;
        uint32_t raw = __ldg(&rw[wi]) >> sh;
        if (sh + d.bits > 32u) raw |= __ldg(&rw[wi + 1u]) << (32u - sh);
        vals[j] = fmaf(sc, static_cast<float>(raw & mask), bi);
    }
    __nv_bfloat16* dst = d.out + static_cast<size_t>(row) * d.k + (static_cast<size_t>(g8) << 3u);
    if ((reinterpret_cast<uintptr_t>(dst) & 15ull) == 0ull) {
        *reinterpret_cast<uint4*>(dst) = pack_bf16x8_u4(vals);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) dst[j] = f32_to_bf16_rn_exact(vals[j]);
    }
}

__global__ __launch_bounds__(256, 4) void k_blackwell_stack_expert_gate_up_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    uint32_t experts,
    uint32_t inter,
    uint32_t k)
{
    const uint64_t g8_half = static_cast<uint64_t>(inter) * (k >> 3u);
    const uint64_t total_g8 = static_cast<uint64_t>(experts) * 2ull * g8_half;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g8) return;
    const uint64_t e = gid / (2ull * g8_half);
    const uint64_t rem = gid - e * (2ull * g8_half);
    const bool is_up = rem >= g8_half;
    const uint64_t lg8 = is_up ? (rem - g8_half) : rem;
    const __nv_bfloat16* src = (is_up ? up : gate) + ((e * g8_half + lg8) << 3u);
    __nv_bfloat16* dst = out + (gid << 3u);
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15ull) == 0ull) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) dst[j] = src[j];
    }
}

/* ============================================================================
 * 3. Zero-Sync BF16 Routed MoE Path A (routes <= 1024, B=1..128, E <= 2048,
 *    0-ULP M=1 == M=2..=128) & Path B (cublasGemmGroupedBatchedEx helpers)
 * ============================================================================ */
static constexpr uint32_t kBlackwellMoeMaxExperts = 2048u;
static constexpr uint32_t kBlackwellMoeMaxRoutes  = 1024u;

struct BlackwellMoePlanHeader {
    uint32_t num_tiles;
    uint32_t invalid_routes;
    uint32_t tile_cap;
    uint32_t pad0;
};

struct BlackwellMoePlanTile8 {
    uint16_t expert;
    uint16_t count;
    uint16_t slots[8];
    uint16_t tokens[8];
};

__global__ __launch_bounds__(256, 2) void k_blackwell_moe_plan8(
    const int32_t* __restrict__ ids,
    BlackwellMoePlanHeader* __restrict__ header,
    BlackwellMoePlanTile8* __restrict__ tiles_out,
    uint32_t routes,
    uint32_t experts,
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_cnt[kBlackwellMoeMaxExperts];
    __shared__ uint16_t s_off[kBlackwellMoeMaxExperts];
    __shared__ uint16_t s_tbase[kBlackwellMoeMaxExperts];
    __shared__ uint16_t s_sorted_slots[kBlackwellMoeMaxRoutes];
    __shared__ uint16_t s_toks[kBlackwellMoeMaxRoutes];
    __shared__ uint16_t s_route_e[kBlackwellMoeMaxRoutes];
    __shared__ uint16_t s_rank_in_e[kBlackwellMoeMaxRoutes];
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_warp_tiles[8];
    __shared__ uint32_t s_warp_bad[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    for (uint32_t e = tid; e < experts; e += 256u) s_cnt[e] = 0u;
    __syncthreads();

    uint32_t total_bad = 0u;
    for (uint32_t base_r = 0u; base_r < routes; base_r += 256u) {
        const uint32_t r = base_r + tid;
        const bool active = r < routes;
        const int32_t raw = active ? ids[r] : 0;
        const bool bad = active && (raw < 0 || static_cast<uint32_t>(raw) >= experts);
        const bool ok = active && !bad;
        const uint32_t my_e = ok ? static_cast<uint32_t>(raw) : 0u;
        if (active) s_toks[r] = static_cast<uint16_t>(r / top_k);

        const uint32_t wbad = __ballot_sync(0xffffffffu, bad);
        if (lane == 0u) s_warp_bad[warp] = wbad;
        __syncthreads();

        const unsigned w_act = __ballot_sync(0xffffffffu, ok);
        const unsigned peers = ok ? __match_any_sync(w_act, static_cast<int>(my_e)) : 0u;
        const uint32_t rank_in_warp = ok ? static_cast<uint32_t>(__popc(peers & ((1u << lane) - 1u))) : 0u;
        const uint32_t count_in_warp = ok ? static_cast<uint32_t>(__popc(peers)) : 0u;
        const uint32_t leader = ok ? static_cast<uint32_t>(__ffs(peers) - 1) : 0u;
        uint32_t base_in_e = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (warp == w && ok && lane == leader) {
                base_in_e = static_cast<uint32_t>(s_cnt[my_e]);
                s_cnt[my_e] = static_cast<uint16_t>(base_in_e + count_in_warp);
            }
            __syncthreads();
        }
        if (ok) {
            base_in_e = __shfl_sync(w_act, base_in_e, static_cast<int>(leader));
            s_route_e[r] = static_cast<uint16_t>(my_e);
            s_rank_in_e[r] = static_cast<uint16_t>(base_in_e + rank_in_warp);
        }

        uint32_t chunk_bad = 0u, bad_before_warp = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t bc = static_cast<uint32_t>(__popc(s_warp_bad[w]));
            if (w < warp) bad_before_warp += bc;
            chunk_bad += bc;
        }
        if (bad) {
            uint32_t my_bad_rank = total_bad + bad_before_warp + static_cast<uint32_t>(__popc(wbad & ((1u << lane) - 1u)));
            s_route_e[r] = 0xffffu;
            s_rank_in_e[r] = static_cast<uint16_t>(my_bad_rank);
        }
        total_bad += chunk_bad;
        __syncthreads();
    }

    uint32_t running_route = 0u, running_tile = 0u;
    for (uint32_t base_e = 0u; base_e < experts; base_e += 256u) {
        const uint32_t e = base_e + tid;
        const uint32_t c = (e < experts) ? static_cast<uint32_t>(s_cnt[e]) : 0u;
        const uint32_t nt = (c + 7u) >> 3u;
        uint32_t inc_c = c, inc_t = nt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up_c = __shfl_up_sync(0xffffffffu, inc_c, off);
            uint32_t up_t = __shfl_up_sync(0xffffffffu, inc_t, off);
            if (lane >= static_cast<uint32_t>(off)) { inc_c += up_c; inc_t += up_t; }
        }
        if (lane == 31u) { s_warp_cnt[warp] = inc_c; s_warp_tiles[warp] = inc_t; }
        __syncthreads();

        uint32_t w_pref_c = 0u, w_pref_t = 0u, chunk_c = 0u, chunk_t = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t wc = s_warp_cnt[w], wt = s_warp_tiles[w];
            if (w < warp) { w_pref_c += wc; w_pref_t += wt; }
            chunk_c += wc; chunk_t += wt;
        }
        if (e < experts) {
            s_off[e] = static_cast<uint16_t>(running_route + w_pref_c + inc_c - c);
            s_tbase[e] = static_cast<uint16_t>(running_tile + w_pref_t + inc_t - nt);
        }
        running_route += chunk_c;
        running_tile += chunk_t;
        __syncthreads();
    }

    for (uint32_t r = tid; r < routes; r += 256u) {
        const uint16_t e = s_route_e[r];
        const uint32_t rank = static_cast<uint32_t>(s_rank_in_e[r]);
        if (e == 0xffffu) s_sorted_slots[running_route + rank] = static_cast<uint16_t>(r);
        else s_sorted_slots[static_cast<uint32_t>(s_off[e]) + rank] = static_cast<uint16_t>(r);
    }
    __syncthreads();

    for (uint32_t e = tid; e < experts; e += 256u) {
        const uint32_t c = static_cast<uint32_t>(s_cnt[e]);
        if (c == 0u) continue;
        const uint32_t rbase = static_cast<uint32_t>(s_off[e]);
        const uint32_t tbase = static_cast<uint32_t>(s_tbase[e]);
        const uint32_t nt = (c + 7u) >> 3u;
        for (uint32_t t = 0u; t < nt; ++t) {
            BlackwellMoePlanTile8 tile;
            tile.expert = static_cast<uint16_t>(e);
            const uint32_t start = t * 8u;
            const uint32_t cnt = (c - start < 8u) ? (c - start) : 8u;
            tile.count = static_cast<uint16_t>(cnt);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint16_t slot = (j < cnt) ? s_sorted_slots[rbase + start + j] : 0u;
                tile.slots[j] = slot;
                tile.tokens[j] = (j < cnt) ? s_toks[slot] : 0u;
            }
            tiles_out[tbase + t] = tile;
        }
    }

    const uint32_t bad_tiles = (total_bad + 7u) >> 3u;
    if (tid < bad_tiles) {
        BlackwellMoePlanTile8 tile;
        tile.expert = 0xffffu;
        const uint32_t start = tid * 8u;
        const uint32_t cnt = (total_bad - start < 8u) ? (total_bad - start) : 8u;
        tile.count = static_cast<uint16_t>(cnt);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint16_t slot = (j < cnt) ? s_sorted_slots[running_route + start + j] : 0u;
            tile.slots[j] = slot;
            tile.tokens[j] = (j < cnt) ? s_toks[slot] : 0u;
        }
        tiles_out[running_tile + tid] = tile;
    }

    if (tid == 0u) {
        header->num_tiles = running_tile + bad_tiles;
        header->invalid_routes = total_bad;
        header->tile_cap = 8u;
        header->pad0 = 0u;
    }
}

template <int C>
__device__ __forceinline__ void bw_moe_gate_up_tile_run(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_row,
    const __nv_bfloat16* __restrict__ up_row,
    __nv_bfloat16* __restrict__ mid_out,
    const BlackwellMoePlanTile8& tile,
    uint32_t row,
    uint32_t hidden,
    uint32_t inter,
    uint32_t lane)
{
    const uint32_t count = static_cast<uint32_t>(tile.count);
    uint32_t toks[C], slots[C];
    float acc_g[C], acc_u[C];
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        toks[j]  = (static_cast<uint32_t>(j) < count) ? static_cast<uint32_t>(tile.tokens[j]) : static_cast<uint32_t>(tile.tokens[0]);
        slots[j] = (static_cast<uint32_t>(j) < count) ? static_cast<uint32_t>(tile.slots[j])  : 0u;
        acc_g[j] = 0.0f;
        acc_u[j] = 0.0f;
    }
    const uint32_t g8_total = hidden >> 3u;
    const uint4* gw4 = reinterpret_cast<const uint4*>(gate_row);
    const uint4* uw4 = reinterpret_cast<const uint4*>(up_row);
    for (uint32_t g8 = lane; g8 < g8_total; g8 += 32u) {
        const uint4 qw_g = load_u4_l1_noalloc(gw4, g8);
        const uint4 qw_u = load_u4_l1_noalloc(uw4, g8);
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            const uint4 qx = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(toks[j]) * hidden) + g8);
            acc_g[j] = bw_dot_bf16x8_u4(qx, qw_g, acc_g[j]);
            acc_u[j] = bw_dot_bf16x8_u4(qx, qw_u, acc_u[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        const float g = bw_warp_sum_rn(acc_g[j]);
        const float u = bw_warp_sum_rn(acc_u[j]);
        if (lane == 0u && static_cast<uint32_t>(j) < count) {
            float act = (g / (1.0f + expf(-g))) * u;
            mid_out[static_cast<size_t>(slots[j]) * inter + row] = f32_to_bf16_rn_exact(act);
        }
    }
}

__global__ __launch_bounds__(128, 4) void k_blackwell_bf16_moe_gate_up_silu_plan(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_up_w, /* [experts, 2*inter, hidden] */
    const BlackwellMoePlanHeader* __restrict__ header,
    const BlackwellMoePlanTile8* __restrict__ tiles,
    __nv_bfloat16* __restrict__ mid_out,         /* [routes, inter] */
    uint32_t hidden,
    uint32_t inter)
{
    BE_PDL_ENTRY();
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= header->num_tiles) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= inter) return;

    const BlackwellMoePlanTile8 tile = tiles[tile_idx];
    const uint32_t count = static_cast<uint32_t>(tile.count);
    if (tile.expert == 0xffffu) {
        if (lane == 0u) {
            __nv_bfloat16 qn = f32_to_bf16_rn_exact(bw_quiet_nan());
            for (uint32_t j = 0u; j < count; ++j) {
                mid_out[static_cast<size_t>(tile.slots[j]) * inter + row] = qn;
            }
        }
        return;
    }
    const size_t e_base = static_cast<size_t>(tile.expert) * (2ull * inter) * hidden;
    const __nv_bfloat16* gate_row = gate_up_w + e_base + static_cast<size_t>(row) * hidden;
    const __nv_bfloat16* up_row   = gate_up_w + e_base + static_cast<size_t>(inter + row) * hidden;

    if (count == 1u)      bw_moe_gate_up_tile_run<1>(x, gate_row, up_row, mid_out, tile, row, hidden, inter, lane);
    else if (count == 2u) bw_moe_gate_up_tile_run<2>(x, gate_row, up_row, mid_out, tile, row, hidden, inter, lane);
    else if (count == 3u) bw_moe_gate_up_tile_run<3>(x, gate_row, up_row, mid_out, tile, row, hidden, inter, lane);
    else if (count == 4u) bw_moe_gate_up_tile_run<4>(x, gate_row, up_row, mid_out, tile, row, hidden, inter, lane);
    else                  bw_moe_gate_up_tile_run<8>(x, gate_row, up_row, mid_out, tile, row, hidden, inter, lane);
}

template <int C>
__device__ __forceinline__ void bw_moe_down_tile_run2(
    const __nv_bfloat16* __restrict__ mid,
    const __nv_bfloat16* __restrict__ down_row0,
    const __nv_bfloat16* __restrict__ down_row1,
    bool has_col1,
    float* __restrict__ tmp_out,
    const BlackwellMoePlanTile8& tile,
    uint32_t col0,
    uint32_t hidden,
    uint32_t inter,
    uint32_t lane)
{
    const uint32_t count = static_cast<uint32_t>(tile.count);
    uint32_t slots[C];
    float acc0[C], acc1[C];
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        slots[j] = (static_cast<uint32_t>(j) < count) ? static_cast<uint32_t>(tile.slots[j]) : static_cast<uint32_t>(tile.slots[0]);
        acc0[j] = 0.0f;
        acc1[j] = 0.0f;
    }
    const uint32_t g8_total = inter >> 3u;
    const uint4* dw0 = reinterpret_cast<const uint4*>(down_row0);
    const uint4* dw1 = reinterpret_cast<const uint4*>(down_row1);
    for (uint32_t g8 = lane; g8 < g8_total; g8 += 32u) {
        const uint4 qw0 = load_u4_l1_noalloc(dw0, g8);
        const uint4 qw1 = has_col1 ? load_u4_l1_noalloc(dw1, g8) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            const uint4 qm = __ldg(reinterpret_cast<const uint4*>(mid + static_cast<size_t>(slots[j]) * inter) + g8);
            acc0[j] = bw_dot_bf16x8_u4(qm, qw0, acc0[j]);
            if (has_col1) acc1[j] = bw_dot_bf16x8_u4(qm, qw1, acc1[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        const float s0 = bw_warp_sum_rn(acc0[j]);
        const float s1 = has_col1 ? bw_warp_sum_rn(acc1[j]) : 0.0f;
        if (lane == 0u && static_cast<uint32_t>(j) < count) {
            tmp_out[static_cast<size_t>(slots[j]) * hidden + col0] = s0;
            if (has_col1) tmp_out[static_cast<size_t>(slots[j]) * hidden + col0 + 1u] = s1;
        }
    }
}

__global__ __launch_bounds__(128, 4) void k_blackwell_bf16_moe_down_plan(
    const __nv_bfloat16* __restrict__ mid,
    const __nv_bfloat16* __restrict__ down_w, /* [experts, hidden, inter] */
    const BlackwellMoePlanHeader* __restrict__ header,
    const BlackwellMoePlanTile8* __restrict__ tiles,
    float* __restrict__ tmp_out,              /* [routes, hidden] */
    uint32_t hidden,
    uint32_t inter)
{
    BE_PDL_ENTRY();
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= header->num_tiles) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= hidden) return;
    const bool has_col1 = (col0 + 1u) < hidden;

    const BlackwellMoePlanTile8 tile = tiles[tile_idx];
    const uint32_t count = static_cast<uint32_t>(tile.count);
    if (tile.expert == 0xffffu) {
        if (lane == 0u) {
            float qn = bw_quiet_nan();
            for (uint32_t j = 0u; j < count; ++j) {
                tmp_out[static_cast<size_t>(tile.slots[j]) * hidden + col0] = qn;
                if (has_col1) tmp_out[static_cast<size_t>(tile.slots[j]) * hidden + col0 + 1u] = qn;
            }
        }
        return;
    }
    const __nv_bfloat16* down_row0 = down_w + (static_cast<size_t>(tile.expert) * hidden + col0) * inter;
    const __nv_bfloat16* down_row1 = down_row0 + inter;

    if (count == 1u)      bw_moe_down_tile_run2<1>(mid, down_row0, down_row1, has_col1, tmp_out, tile, col0, hidden, inter, lane);
    else if (count == 2u) bw_moe_down_tile_run2<2>(mid, down_row0, down_row1, has_col1, tmp_out, tile, col0, hidden, inter, lane);
    else if (count == 3u) bw_moe_down_tile_run2<3>(mid, down_row0, down_row1, has_col1, tmp_out, tile, col0, hidden, inter, lane);
    else if (count == 4u) bw_moe_down_tile_run2<4>(mid, down_row0, down_row1, has_col1, tmp_out, tile, col0, hidden, inter, lane);
    else                  bw_moe_down_tile_run2<8>(mid, down_row0, down_row1, has_col1, tmp_out, tile, col0, hidden, inter, lane);
}

struct BlackwellMoeCombineDesc {
    const float* tmp_out;
    const float* router_weights;
    const __nv_bfloat16* shared;
    const __nv_bfloat16* shared_gate;
    __nv_bfloat16* out;
    uint32_t tokens;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t has_shared; /* 0=none, 1=add shared, 2=add sigmoid(shared_gate)*shared */
};

__global__ __launch_bounds__(256, 4) void k_blackwell_bf16_moe_combine(
    const __grid_constant__ BlackwellMoeCombineDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t col8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3u;
    const uint32_t tok = blockIdx.y;
    if (col8 >= d.hidden || tok >= d.tokens) return;
    const uint32_t rbase = tok * d.top_k;
    float sum[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const bool aligned = ((reinterpret_cast<uintptr_t>(d.tmp_out + col8) & 15ull) == 0ull) && ((d.hidden & 7u) == 0u);
    for (uint32_t s = 0u; s < d.top_k; ++s) {
        const float rw = d.router_weights[rbase + s];
        const float* tp = d.tmp_out + static_cast<size_t>(rbase + s) * d.hidden + col8;
        if (aligned) {
            const float4 a = *reinterpret_cast<const float4*>(tp);
            const float4 b = *reinterpret_cast<const float4*>(tp + 4u);
            sum[0] = fmaf(rw, a.x, sum[0]); sum[1] = fmaf(rw, a.y, sum[1]);
            sum[2] = fmaf(rw, a.z, sum[2]); sum[3] = fmaf(rw, a.w, sum[3]);
            sum[4] = fmaf(rw, b.x, sum[4]); sum[5] = fmaf(rw, b.y, sum[5]);
            sum[6] = fmaf(rw, b.z, sum[6]); sum[7] = fmaf(rw, b.w, sum[7]);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) sum[j] = fmaf(rw, tp[j], sum[j]);
        }
    }
    if (d.has_shared != 0u && d.shared) {
        const float g_scale = (d.has_shared == 2u && d.shared_gate)
            ? (1.0f / (1.0f + expf(-bf16_to_f32_exact(d.shared_gate[tok]))))
            : 1.0f;
        const __nv_bfloat16* sp = d.shared + static_cast<size_t>(tok) * d.hidden + col8;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) sum[j] += bf16_to_f32_exact(sp[j]) * g_scale;
    }
    __nv_bfloat16* dst = d.out + static_cast<size_t>(tok) * d.hidden + col8;
    if ((reinterpret_cast<uintptr_t>(dst) & 15ull) == 0ull) {
        *reinterpret_cast<uint4*>(dst) = pack_bf16x8_u4(sum);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) dst[j] = f32_to_bf16_rn_exact(sum[j]);
    }
}

/* Path B helpers for cublasGemmGroupedBatchedEx high-batch / prefill MoE */
__global__ __launch_bounds__(256, 4) void k_blackwell_moe_group_fast(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ lists,
    int32_t* __restrict__ route_starts,
    int32_t* __restrict__ route_to_sorted,
    uint32_t routes,
    uint32_t experts)
{
    __shared__ uint32_t s_cnt[1024];
    __shared__ uint32_t s_cur[1024];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < experts; e += 256u) s_cnt[e] = 0u;
    __syncthreads();

    for (uint32_t r = tid; r < routes; r += 256u) {
        int32_t id = ids[r];
        if (id >= 0 && static_cast<uint32_t>(id) < experts) atomicAdd(&s_cnt[static_cast<uint32_t>(id)], 1u);
    }
    __syncthreads();

    if (tid < 32u) {
        uint32_t carry = 0u;
        for (uint32_t base = 0u; base < experts; base += 32u) {
            uint32_t e = base + tid;
            uint32_t cnt = (e < experts) ? s_cnt[e] : 0u;
            uint32_t rv = cnt;
            #pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                uint32_t rup = __shfl_up_sync(0xffffffffu, rv, static_cast<int>(off));
                if (tid >= off) rv += rup;
            }
            if (e < experts) {
                uint32_t rs = carry + (rv - cnt);
                route_starts[e] = static_cast<int32_t>(rs);
                s_cur[e] = rs;
            }
            carry += __shfl_sync(0xffffffffu, rv, 31);
        }
        if (tid == 0u) route_starts[experts] = static_cast<int32_t>(carry);
    }
    __syncthreads();

    for (uint32_t r = tid; r < routes; r += 256u) {
        int32_t id = ids[r];
        if (id >= 0 && static_cast<uint32_t>(id) < experts) {
            uint32_t pos = atomicAdd(&s_cur[static_cast<uint32_t>(id)], 1u);
            lists[pos] = static_cast<int32_t>(r);
            route_to_sorted[r] = static_cast<int32_t>(pos);
        } else {
            route_to_sorted[r] = -1;
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_blackwell_moe_gather_bf16(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ route_starts,
    __nv_bfloat16* __restrict__ x_sorted,
    uint32_t experts,
    uint32_t hidden,
    uint32_t top_k)
{
    const uint32_t pos = blockIdx.x;
    const uint32_t valid = static_cast<uint32_t>(route_starts[experts]);
    if (pos >= valid) return;
    const uint32_t route = static_cast<uint32_t>(lists[pos]);
    const uint32_t tok = route / top_k;
    const __nv_bfloat16* src = x + static_cast<size_t>(tok) * hidden;
    __nv_bfloat16* dst = x_sorted + static_cast<size_t>(pos) * hidden;
    const uint32_t g8 = hidden >> 3u;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15ull) == 0ull) {
        for (uint32_t i = threadIdx.x; i < g8; i += blockDim.x) {
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        }
    } else {
        for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) dst[c] = src[c];
    }
}

__global__ __launch_bounds__(256, 4) void k_blackwell_bf16_silu_mul_split(
    const __nv_bfloat16* __restrict__ gu_sorted,
    __nv_bfloat16* __restrict__ mid_sorted,
    uint32_t valid_routes,
    uint32_t inter)
{
    BE_PDL_ENTRY();
    const uint32_t g8_per_row = inter >> 3u;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= static_cast<uint64_t>(valid_routes) * g8_per_row) return;
    const uint32_t row = static_cast<uint32_t>(gid / g8_per_row);
    const uint32_t col8 = static_cast<uint32_t>(gid - static_cast<uint64_t>(row) * g8_per_row) << 3u;
    const __nv_bfloat16* gp = gu_sorted + static_cast<size_t>(row) * (2ull * inter) + col8;
    const __nv_bfloat16* up = gp + inter;
    __nv_bfloat16* dst = mid_sorted + static_cast<size_t>(row) * inter + col8;
    float gv[8], uv[8], ov[8];
    if (((reinterpret_cast<uintptr_t>(gp) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(dst)) & 15ull) == 0ull) {
        unpack_bf16x8_u4(*reinterpret_cast<const uint4*>(gp), gv);
        unpack_bf16x8_u4(*reinterpret_cast<const uint4*>(up), uv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = (gv[j] / (1.0f + expf(-gv[j]))) * uv[j];
        *reinterpret_cast<uint4*>(dst) = pack_bf16x8_u4(ov);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float g = bf16_to_f32_exact(gp[j]);
            float u = bf16_to_f32_exact(up[j]);
            dst[j] = f32_to_bf16_rn_exact((g / (1.0f + expf(-g))) * u);
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_blackwell_moe_scatter_combine_bf16(
    const __nv_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ route_to_sorted,
    const float* __restrict__ router_weights,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t tokens,
    uint32_t hidden,
    uint32_t top_k,
    uint32_t has_shared)
{
    const uint32_t col8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3u;
    const uint32_t tok = blockIdx.y;
    if (col8 >= hidden || tok >= tokens) return;
    const uint32_t rbase = tok * top_k;
    float sum[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint32_t s = 0u; s < top_k; ++s) {
        const int32_t sp = route_to_sorted[rbase + s];
        const float rw = router_weights[rbase + s];
        if (sp >= 0) {
            const __nv_bfloat16* dp = down_sorted + static_cast<size_t>(sp) * hidden + col8;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) sum[j] = fmaf(rw, bf16_to_f32_exact(dp[j]), sum[j]);
        }
    }
    if (has_shared != 0u && shared) {
        const float g_scale = (has_shared == 2u && shared_gate)
            ? (1.0f / (1.0f + expf(-bf16_to_f32_exact(shared_gate[tok]))))
            : 1.0f;
        const __nv_bfloat16* sp = shared + static_cast<size_t>(tok) * hidden + col8;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) sum[j] += bf16_to_f32_exact(sp[j]) * g_scale;
    }
    __nv_bfloat16* dst = out + static_cast<size_t>(tok) * hidden + col8;
    if ((reinterpret_cast<uintptr_t>(dst) & 15ull) == 0ull) {
        *reinterpret_cast<uint4*>(dst) = pack_bf16x8_u4(sum);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) dst[j] = f32_to_bf16_rn_exact(sum[j]);
    }
}

/* ============================================================================
 * 4. Full-SM-Saturating Lock-Free <= 32-Reg, 0-Spill Multi-CTA Fused BF16
 *    Router GEMV + Self-Resetting Arrival Counter + Warp-Parallel Top-K
 *    Grid: [experts + has_shared_gate, tokens, 1], Block: [128, 1, 1]
 * ============================================================================ */
struct BlackwellFastRouterDesc {
    const __nv_bfloat16* x;             /* [tokens, hidden] */
    const __nv_bfloat16* w_router;      /* [experts, hidden] */
    const __nv_bfloat16* w_shared_gate; /* nullable [hidden] */
    const float* bias;                  /* nullable [experts] for Sigmoid+Bias */
    float* logits_scratch;              /* [tokens, 512] */
    uint32_t* counters;                 /* [tokens] zero-initialized, self-resetting */
    int32_t* out_ids;                   /* [tokens, top_k] */
    float* out_weights;                 /* [tokens, top_k] */
    __nv_bfloat16* out_shared_gate;     /* nullable [tokens] */
    uint32_t tokens;
    uint32_t hidden;
    uint32_t experts;                   /* <= 512 */
    uint32_t top_k;                     /* <= 32 */
    uint32_t score_fn;                  /* 0=Softmax, 1=Sigmoid(+Bias), 2=SoftmaxSelected, 3=SigmoidEps */
    uint32_t norm_topk;
    uint32_t has_shared_gate;
    float route_scale;
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200)
#define BE_BW_ROUTER_BOUNDS __launch_bounds__(128, 16)
#else
#define BE_BW_ROUTER_BOUNDS __launch_bounds__(128, 8)
#endif

__global__ BE_BW_ROUTER_BOUNDS void k_blackwell_bf16_router_topk_fast(
    const __grid_constant__ BlackwellFastRouterDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];
    __shared__ uint32_t s_is_last;
    __shared__ float s_scores[512];
    __shared__ int32_t s_pid[32];
    __shared__ float s_pw[32];

    const uint32_t bid = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (bid >= d.experts + d.has_shared_gate || tok >= d.tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool is_sg = (bid == d.experts);

    const uint4* xr4 = reinterpret_cast<const uint4*>(d.x + static_cast<size_t>(tok) * d.hidden);
    const uint4* wr4 = reinterpret_cast<const uint4*>(
        is_sg ? d.w_shared_gate : (d.w_router + static_cast<size_t>(bid) * d.hidden));
    const uint32_t g8_total = d.hidden >> 3u;

    float acc = 0.0f;
    for (uint32_t g8 = tid; g8 < g8_total; g8 += 128u) {
        const uint4 qx = __ldg(xr4 + g8);
        const uint4 qw = load_u4_l1_noalloc(wr4, g8);
        acc = bw_dot_bf16x8_u4(qx, qw, acc);
    }
    acc = bw_warp_sum_rn(acc);
    if (lane == 0u) s_wsum[warp] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float dot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        if (is_sg) {
            if (d.out_shared_gate) d.out_shared_gate[tok] = f32_to_bf16_rn_exact(dot);
            s_is_last = 0u;
        } else {
            __stcg(&d.logits_scratch[static_cast<size_t>(tok) * 512u + bid], dot);
            __threadfence();
            const uint32_t prev = bw_atom_acq_rel_add_u32(&d.counters[tok], 1u);
            const bool last = (prev + 1u == d.experts);
            if (last) atomicExch(&d.counters[tok], 0u);
            s_is_last = last ? 1u : 0u;
        }
    }
    __syncthreads();

    if (s_is_last == 0u || warp != 0u) return;
    __threadfence();

    const float* tok_logits = d.logits_scratch + static_cast<size_t>(tok) * 512u;
    for (uint32_t e = lane; e < d.experts; e += 32u) {
        s_scores[e] = __ldcg(tok_logits + e);
    }
    __syncwarp();

    if (d.score_fn == 0u) {
        float mx = -INFINITY;
        for (uint32_t e = lane; e < d.experts; e += 32u) mx = fmaxf(mx, s_scores[e]);
        mx = warp_reduce_max(mx);
        for (uint32_t e = lane; e < d.experts; e += 32u) s_scores[e] = expf(s_scores[e] - mx);
        __syncwarp();
        float total = 0.0f;
        if (lane == 0u) {
            for (uint32_t e = 0u; e < d.experts; ++e) total += s_scores[e];
        }
        total = __shfl_sync(0xffffffffu, total, 0);
        const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
        for (uint32_t e = lane; e < d.experts; e += 32u) s_scores[e] *= inv;
        __syncwarp();
    } else if (d.score_fn == 1u || d.score_fn == 3u) {
        for (uint32_t e = lane; e < d.experts; e += 32u) {
            float p = 1.0f / (1.0f + expf(-s_scores[e]));
            s_scores[e] = p + (d.bias ? d.bias[e] : 0.0f);
        }
        __syncwarp();
    }

    float last_v = 0.0f;
    int32_t last_i = -1;
    for (uint32_t r = 0u; r < d.top_k; ++r) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (uint32_t e = lane; e < d.experts; e += 32u) {
            const float v = s_scores[e];
            if (last_i >= 0 && !(v < last_v || (v == last_v && static_cast<int32_t>(e) > last_i))) continue;
            if (best_i < 0 || v > best_v) {
                best_v = v;
                best_i = static_cast<int32_t>(e);
            }
        }
        #pragma unroll
        for (uint32_t o = 16u; o != 0u; o >>= 1u) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, static_cast<int>(o));
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, static_cast<int>(o));
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_pid[r] = best_i;
            float prob = (best_i >= 0) ? best_v : 0.0f;
            if (best_i >= 0 && (d.score_fn == 1u || d.score_fn == 3u) && d.bias) {
                prob -= d.bias[best_i];
            }
            s_pw[r] = prob;
        }
        last_v = best_v;
        last_i = best_i;
    }
    __syncwarp();

    if (lane == 0u) {
        int32_t* row_ids = d.out_ids + static_cast<size_t>(tok) * d.top_k;
        float* row_w = d.out_weights + static_cast<size_t>(tok) * d.top_k;
        if (d.score_fn == 2u) {
            float first = s_pw[0];
            for (uint32_t r = 0u; r < d.top_k; ++r) s_pw[r] = expf(s_pw[r] - first);
        }
        float wsum = 0.0f;
        for (uint32_t r = 0u; r < d.top_k; ++r) wsum += s_pw[r];
        float scale = 1.0f;
        if (d.score_fn == 3u) scale = 1.0f / (wsum + 1e-20f);
        else if ((d.norm_topk != 0u || d.score_fn == 2u) && wsum > 0.0f) scale = 1.0f / wsum;
        for (uint32_t r = 0u; r < d.top_k; ++r) {
            row_ids[r] = s_pid[r];
            row_w[r] = (s_pw[r] * scale) * d.route_scale;
        }
    }
}

/* ============================================================================
 * 5. End-to-End 2-Kernel 128-Bit Streaming BF16 + 4-Bit Affine Mega-Fused
 *    Bottleneck mHC (Graph-Invariant & Row-Invariant 0-ULP M=1 == M=2..=16)
 * ============================================================================ */
struct BlackwellHcDownBotBf16Desc {
    const __nv_bfloat16* hn;       /* [rows, hc * dim] normalized multi-stream state */
    const __nv_bfloat16* w_down;   /* [rank, hc * dim] */
    const __nv_bfloat16* w_inj;    /* nullable [n_inj, hc * dim] */
    __nv_bfloat16* low_act;        /* [rows, rank] */
    __nv_bfloat16* next_inj;       /* nullable [rows, n_inj] */
    uint32_t rows;
    uint32_t k;                    /* hc * dim (multiple of 8) */
    uint32_t hc;
    uint32_t rank;
    uint32_t n_inj;
};

/* Grid: [rank + n_inj, rows, 1], Block: [256, 1, 1] (8 warps per output row) */
__global__ __launch_bounds__(256, 4) void k_blackwell_hc_down_bot_bf16(
    const __grid_constant__ BlackwellHcDownBotBf16Desc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t row = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (row >= d.rank + d.n_inj || r >= d.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool is_down = row < d.rank;
    const uint32_t local_row = is_down ? row : (row - d.rank);
    const uint4* wr4 = reinterpret_cast<const uint4*>((is_down ? d.w_down : d.w_inj) + static_cast<size_t>(local_row) * d.k);
    const uint4* xr4 = reinterpret_cast<const uint4*>(d.hn + static_cast<size_t>(r) * d.k);
    const uint32_t g8_total = d.k >> 3u;

    float acc = 0.0f;
    for (uint32_t g8 = tid; g8 < g8_total; g8 += 256u) {
        const uint4 qw = load_u4_l1_noalloc(wr4, g8);
        const uint4 qx = __ldg(xr4 + g8);
        acc = bw_dot_bf16x8_u4(qx, qw, acc);
    }
    acc = bw_warp_sum_rn(acc);
    if (lane == 0u) s_wsum[warp] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float dot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                          ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
        if (is_down) {
            const float lv = round_bf16_f32(dot);
            const float a  = round_bf16_f32(lv / static_cast<float>(d.hc));
            d.low_act[static_cast<size_t>(r) * d.rank + row] = f32_to_bf16_rn_exact(a / (1.0f + expf(-a)));
        } else if (d.next_inj) {
            d.next_inj[static_cast<size_t>(r) * d.n_inj + local_row] = f32_to_bf16_rn_exact(dot);
        }
    }
}

struct BlackwellHcUpMixBf16Desc {
    const __nv_bfloat16* low_act;  /* [rows, rank] */
    const __nv_bfloat16* hn;       /* [rows, hc, dim] */
    const __nv_bfloat16* w_up;     /* [hc, dim, rank] */
    __nv_bfloat16* out;            /* [rows, dim] */
    uint32_t rows;
    uint32_t dim;
    uint32_t hc;
    uint32_t rank;
};

/* Grid: [ceil(dim / 4), rows, 1], Block: [128, 1, 1] (4 warps, 1 warp per output channel c) */
__global__ __launch_bounds__(128, 4) void k_blackwell_hc_up_mix_bf16(
    const __grid_constant__ BlackwellHcUpMixBf16Desc d)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c = blockIdx.x * 4u + warp;
    const uint32_t r = blockIdx.y;
    if (c >= d.dim || r >= d.rows) return;

    const __nv_bfloat16* low_r = d.low_act + static_cast<size_t>(r) * d.rank;
    const size_t hn_base = static_cast<size_t>(r) * d.hc * d.dim + c;

    if (d.rank == 256u && d.hc == 4u) {
        /* Register-resident fast path: 32 lanes * 8 BF16 = 256 rank elements, 4 stream uint4
         * weight loads issued back-to-back, zero SMEM, zero barriers! */
        const uint4 qx = __ldg(reinterpret_cast<const uint4*>(low_r) + lane);
        const size_t stride_u4 = static_cast<size_t>(d.dim) * 32ull;
        const uint4* w0p = reinterpret_cast<const uint4*>(d.w_up + static_cast<size_t>(c) * 256ull) + lane;
        const uint4 q0 = load_u4_l1_noalloc(w0p, 0ull * stride_u4);
        const uint4 q1 = load_u4_l1_noalloc(w0p, 1ull * stride_u4);
        const uint4 q2 = load_u4_l1_noalloc(w0p, 2ull * stride_u4);
        const uint4 q3 = load_u4_l1_noalloc(w0p, 3ull * stride_u4);

        float a0 = bw_warp_sum_rn(bw_dot_bf16x8_u4(qx, q0, 0.0f));
        float a1 = bw_warp_sum_rn(bw_dot_bf16x8_u4(qx, q1, 0.0f));
        float a2 = bw_warp_sum_rn(bw_dot_bf16x8_u4(qx, q2, 0.0f));
        float a3 = bw_warp_sum_rn(bw_dot_bf16x8_u4(qx, q3, 0.0f));

        if (lane == 0u) {
            const float s0 = round_bf16_f32(1.0f / (1.0f + expf(-round_bf16_f32(a0))));
            const float s1 = round_bf16_f32(1.0f / (1.0f + expf(-round_bf16_f32(a1))));
            const float s2 = round_bf16_f32(1.0f / (1.0f + expf(-round_bf16_f32(a2))));
            const float s3 = round_bf16_f32(1.0f / (1.0f + expf(-round_bf16_f32(a3))));
            const float t0 = round_bf16_f32(bf16_to_f32_exact(d.hn[hn_base + 0ull * d.dim]) * s0);
            const float t1 = round_bf16_f32(bf16_to_f32_exact(d.hn[hn_base + 1ull * d.dim]) * s1);
            const float t2 = round_bf16_f32(bf16_to_f32_exact(d.hn[hn_base + 2ull * d.dim]) * s2);
            const float t3 = round_bf16_f32(bf16_to_f32_exact(d.hn[hn_base + 3ull * d.dim]) * s3);
            d.out[static_cast<size_t>(r) * d.dim + c] = f32_to_bf16_rn_exact((((t0 + t1) + t2) + t3) * 0.25f);
        }
        return;
    }

    const uint32_t g8_rank = d.rank >> 3u;
    float sum = 0.0f;
    for (uint32_t g = 0u; g < d.hc; ++g) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(d.w_up + (static_cast<size_t>(g) * d.dim + c) * d.rank);
        float acc = 0.0f;
        for (uint32_t g8 = lane; g8 < g8_rank; g8 += 32u) {
            const uint4 qx = __ldg(reinterpret_cast<const uint4*>(low_r) + g8);
            const uint4 qw = load_u4_l1_noalloc(wr4, g8);
            acc = bw_dot_bf16x8_u4(qx, qw, acc);
        }
        acc = bw_warp_sum_rn(acc);
        if (lane == 0u) {
            const float up_v = round_bf16_f32(acc);
            const float sig  = round_bf16_f32(1.0f / (1.0f + expf(-up_v)));
            const float hv   = bf16_to_f32_exact(d.hn[hn_base + static_cast<size_t>(g) * d.dim]);
            sum += round_bf16_f32(hv * sig);
        }
    }
    if (lane == 0u) {
        d.out[static_cast<size_t>(r) * d.dim + c] = f32_to_bf16_rn_exact(sum / static_cast<float>(d.hc));
    }
}

/* 4-Bit Factored Affine Mega-Fused mHC (for discrete 96 GB RTX PRO 6000 GDDR7 quantized execution) */
struct BlackwellHcDownBotAffine4Desc {
    const __nv_bfloat16* hn;       /* [rows, k] */
    const uint32_t* w_down_q4;     /* [rank, k/8] packed 4-bit nibbles */
    const __nv_bfloat16* s_down;   /* [rank, k/gs] */
    const __nv_bfloat16* b_down;   /* [rank, k/gs] */
    __nv_bfloat16* low_act;        /* [rows, rank] */
    uint32_t rows;
    uint32_t k;
    uint32_t hc;
    uint32_t rank;
    uint32_t gs;
};

__global__ __launch_bounds__(256, 4) void k_blackwell_hc_down_bot_affine4(
    const __grid_constant__ BlackwellHcDownBotAffine4Desc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t row = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (row >= d.rank || r >= d.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t words_per_row = d.k >> 3u;
    const uint32_t groups_per_row = d.k / d.gs;
    const uint32_t gs_shift = __ffs(d.gs) - 1;
    const uint32_t* wr = d.w_down_q4 + static_cast<size_t>(row) * words_per_row;
    const __nv_bfloat16* sr = d.s_down + static_cast<size_t>(row) * groups_per_row;
    const __nv_bfloat16* br = d.b_down + static_cast<size_t>(row) * groups_per_row;
    const uint4* xr4 = reinterpret_cast<const uint4*>(d.hn + static_cast<size_t>(r) * d.k);

    float acc = 0.0f;
    for (uint32_t g8 = tid; g8 < words_per_row; g8 += 256u) {
        const uint32_t packed = load_u32_l1_noalloc(wr, g8);
        const uint4 qx = __ldg(xr4 + g8);
        float xv[8];
        unpack_bf16x8_u4(qx, xv);
        const uint32_t grp = (g8 << 3u) >> gs_shift;
        const float sc = bf16_to_f32_exact(sr[grp]);
        const float bi = bf16_to_f32_exact(br[grp]);
        float qsum = 0.0f, xsum = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            qsum = fmaf(static_cast<float>((packed >> (j * 4u)) & 0xFu), xv[j], qsum);
            xsum += xv[j];
        }
        acc = fmaf(sc, qsum, fmaf(bi, xsum, acc));
    }
    acc = bw_warp_sum_rn(acc);
    if (lane == 0u) s_wsum[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float dot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                          ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
        const float lv = round_bf16_f32(dot);
        const float a  = round_bf16_f32(lv / static_cast<float>(d.hc));
        d.low_act[static_cast<size_t>(r) * d.rank + row] = f32_to_bf16_rn_exact(a / (1.0f + expf(-a)));
    }
}

/* Stream-residual 2-kernel mHC variant (pre-computed H_mix / H_res / H_post) */
struct BlackwellHcStreamDownDesc {
    const __nv_bfloat16* x_streams; /* [M, 4, H] */
    const float* h_mix;             /* [M, 4] */
    __nv_bfloat16* out_branch_in;   /* [M, H] */
    uint32_t M;
    uint32_t H;
};

__global__ __launch_bounds__(256, 4) void k_blackwell_hc_stream_down_bf16(
    const __grid_constant__ BlackwellHcStreamDownDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t h8 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t cols8 = d.H >> 3u;
    if (m >= d.M || h8 >= cols8) return;

    const size_t base8 = static_cast<size_t>(m) * (4u * cols8);
    const uint4* xs = reinterpret_cast<const uint4*>(d.x_streams);
    const uint4 s0 = load_u4_l1_noalloc(xs, base8 + 0u * cols8 + h8);
    const uint4 s1 = load_u4_l1_noalloc(xs, base8 + 1u * cols8 + h8);
    const uint4 s2 = load_u4_l1_noalloc(xs, base8 + 2u * cols8 + h8);
    const uint4 s3 = load_u4_l1_noalloc(xs, base8 + 3u * cols8 + h8);
    const float w0 = d.h_mix[m * 4u + 0u], w1 = d.h_mix[m * 4u + 1u];
    const float w2 = d.h_mix[m * 4u + 2u], w3 = d.h_mix[m * 4u + 3u];

    auto mix2 = [w0, w1, w2, w3](uint32_t a, uint32_t b, uint32_t c, uint32_t e) -> uint32_t {
        float lo = __uint_as_float(a << 16) * w0 + __uint_as_float(b << 16) * w1 +
                   __uint_as_float(c << 16) * w2 + __uint_as_float(e << 16) * w3;
        float hi = __uint_as_float(a & 0xFFFF0000u) * w0 + __uint_as_float(b & 0xFFFF0000u) * w1 +
                   __uint_as_float(c & 0xFFFF0000u) * w2 + __uint_as_float(e & 0xFFFF0000u) * w3;
        return static_cast<uint32_t>(f32_to_bf16_bits_rn(lo)) |
               (static_cast<uint32_t>(f32_to_bf16_bits_rn(hi)) << 16);
    };
    uint4 out;
    out.x = mix2(s0.x, s1.x, s2.x, s3.x);
    out.y = mix2(s0.y, s1.y, s2.y, s3.y);
    out.z = mix2(s0.z, s1.z, s2.z, s3.z);
    out.w = mix2(s0.w, s1.w, s2.w, s3.w);
    reinterpret_cast<uint4*>(d.out_branch_in)[static_cast<size_t>(m) * cols8 + h8] = out;
}

struct BlackwellHcStreamUpDesc {
    __nv_bfloat16* x_streams;
    const __nv_bfloat16* y_branch;
    const float* h_res;
    const float* h_post;
    uint32_t M;
    uint32_t H;
};

__global__ __launch_bounds__(256, 4) void k_blackwell_hc_stream_up_bf16(
    const __grid_constant__ BlackwellHcStreamUpDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t h8 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t cols8 = d.H >> 3u;
    if (m >= d.M || h8 >= cols8) return;

    const size_t base8 = static_cast<size_t>(m) * (4u * cols8);
    uint4* xs = reinterpret_cast<uint4*>(d.x_streams);
    const uint4 s[4] = {
        xs[base8 + 0u * cols8 + h8], xs[base8 + 1u * cols8 + h8],
        xs[base8 + 2u * cols8 + h8], xs[base8 + 3u * cols8 + h8]
    };
    const uint4 yv = reinterpret_cast<const uint4*>(d.y_branch)[static_cast<size_t>(m) * cols8 + h8];
    const float* hr = d.h_res + static_cast<size_t>(m) * 16u;
    const float* hp = d.h_post + static_cast<size_t>(m) * 4u;

    #pragma unroll
    for (int dst = 0; dst < 4; ++dst) {
        const float r0 = hr[dst * 4 + 0], r1 = hr[dst * 4 + 1], r2 = hr[dst * 4 + 2], r3 = hr[dst * 4 + 3];
        const float py = hp[dst];
        auto upd2 = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t e, uint32_t y2) -> uint32_t {
            float lo = __uint_as_float(a << 16) * r0 + __uint_as_float(b << 16) * r1 +
                       __uint_as_float(c << 16) * r2 + __uint_as_float(e << 16) * r3 +
                       __uint_as_float(y2 << 16) * py;
            float hi = __uint_as_float(a & 0xFFFF0000u) * r0 + __uint_as_float(b & 0xFFFF0000u) * r1 +
                       __uint_as_float(c & 0xFFFF0000u) * r2 + __uint_as_float(e & 0xFFFF0000u) * r3 +
                       __uint_as_float(y2 & 0xFFFF0000u) * py;
            return static_cast<uint32_t>(f32_to_bf16_bits_rn(lo)) |
                   (static_cast<uint32_t>(f32_to_bf16_bits_rn(hi)) << 16);
        };
        uint4 res;
        res.x = upd2(s[0].x, s[1].x, s[2].x, s[3].x, yv.x);
        res.y = upd2(s[0].y, s[1].y, s[2].y, s[3].y, yv.y);
        res.z = upd2(s[0].z, s[1].z, s[2].z, s[3].z, yv.z);
        res.w = upd2(s[0].w, s[1].w, s[2].w, s[3].w, yv.w);
        xs[base8 + static_cast<size_t>(dst) * cols8 + h8] = res;
    }
}

/* ============================================================================
 * 6. 8-Warp 256-Key-Block Single-Stream & Multi-Lane Batched Gated QSA/SDPA
 *    (hd = 64 / 128 / 256, FP8 E4M3 / Q8_0 INT8 / BF16 KV, 0-ULP q_len=1..=16
 *    AND 0-ULP parity across the 2048 Batched-QSA transition boundary!)
 * ============================================================================ */
enum BlackwellKvFormat : int {
    BW_KV_FP8_E4M3 = 0, /* CUDA default: uint8_t E4M3 data + float scale per 32-elem group */
    BW_KV_Q8_INT8  = 1, /* Q8_0 row: D signed int8 bytes + (D/32) little-endian F16 scales */
    BW_KV_BF16     = 2, /* Lossless BF16 */
};

struct BlackwellQsaLaneDesc {
    const void* k_cache;
    const void* v_cache;
    const float* k_scale; /* used when BW_KV_FP8_E4M3 */
    const float* v_scale; /* used when BW_KV_FP8_E4M3 */
    uint64_t k_head_stride;
    uint64_t k_seq_stride;
    uint64_t v_head_stride;
    uint64_t v_seq_stride;
    uint32_t kv_len;
    uint32_t write_pos;
    int32_t rope_pos;
    uint32_t pad0;
};

template <int KvFmt, int D>
__device__ __forceinline__ void bw_load_kv_vec(
    const void* cache_base,
    const float* fp8_scales,
    uint64_t head_off,
    uint64_t seq_off,
    uint64_t scale_base_grp,
    uint32_t lane,
    float (&dst)[D / 32])
{
    constexpr int ELEMS = D / 32;
    const uint32_t col0 = lane * static_cast<uint32_t>(ELEMS);
    if constexpr (KvFmt == BW_KV_FP8_E4M3) {
        const uint8_t* row = static_cast<const uint8_t*>(cache_base) + head_off + seq_off;
        const uint32_t grp = col0 >> 5u;
        const float sc = fp8_scales[scale_base_grp + grp];
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            dst[j] = fp8_e4m3_to_f32(row[col0 + static_cast<uint32_t>(j)]) * sc;
        }
    } else if constexpr (KvFmt == BW_KV_Q8_INT8) {
        const uint8_t* row = static_cast<const uint8_t*>(cache_base) + head_off + seq_off;
        const uint32_t grp = col0 >> 5u;
        uint16_t hbits = static_cast<uint16_t>(row[D + grp * 2u]) |
                         (static_cast<uint16_t>(row[D + grp * 2u + 1u]) << 8u);
        const float sc = __half2float(__ushort_as_half(hbits));
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            dst[j] = static_cast<float>(static_cast<int8_t>(row[col0 + static_cast<uint32_t>(j)])) * sc;
        }
    } else {
        const __nv_bfloat16* row = static_cast<const __nv_bfloat16*>(cache_base) + head_off + seq_off + col0;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            dst[j] = bf16_to_f32_exact(row[j]);
        }
    }
}

/* Unified 8-warp 256-key-block online LSE core shared by BOTH single-stream (q_len=1..=16) and
 * multi-lane batched QSA so the two paths are 0-ULP bit-identical across the 2048 transition! */
template <int KvFmt, int D>
__device__ __forceinline__ void bw_sdpa_256key_8warp_core(
    const __nv_bfloat16* q_head_ptr,
    const __nv_bfloat16* gate_head_ptr,
    const void* k_cache,
    const void* v_cache,
    const float* k_scale,
    const float* v_scale,
    uint64_t k_head_off,
    uint64_t k_seq_stride,
    uint64_t v_head_off,
    uint64_t v_seq_stride,
    uint32_t kv_h,
    uint32_t num_kv_heads,
    uint32_t kv_len,
    float scale,
    __nv_bfloat16* out_head_ptr)
{
    constexpr uint32_t KW = 8u;
    constexpr uint32_t KEYS_PER_WARP = 32u;
    constexpr int ELEMS = D / 32;

    __shared__ __align__(16) float sm_o[KW - 1u][D];
    __shared__ float sm_m[KW - 1u];
    __shared__ float sm_s[KW - 1u];

    const uint32_t lid = threadIdx.x;
    const uint32_t lane = lid & 31u;
    const uint32_t kw = lid >> 5u;
    const uint32_t col0 = lane * static_cast<uint32_t>(ELEMS);
    const uint32_t gph = static_cast<uint32_t>(D >> 5);

    float qv[ELEMS];
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) {
        qv[j] = __fmul_rn(bf16_to_f32_exact(q_head_ptr[col0 + static_cast<uint32_t>(j)]), scale);
    }

    float o_tot[ELEMS];
    float m_tot = -INFINITY;
    float sum_tot = 0.0f;
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) o_tot[j] = 0.0f;

    const uint32_t n_blks = (kv_len + 255u) >> 8u;
    for (uint32_t bi = 0u; bi < n_blks; ++bi) {
        const uint32_t chunk_beg = bi * 256u + kw * KEYS_PER_WARP;
        const uint32_t chunk_end = (chunk_beg + KEYS_PER_WARP < kv_len) ? (chunk_beg + KEYS_PER_WARP) : kv_len;

        float m = -INFINITY;
        float sum = 0.0f;
        float o[ELEMS];
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) o[j] = 0.0f;

        for (uint32_t t = chunk_beg; t < chunk_end; ++t) {
            const uint64_t s_grp = (static_cast<uint64_t>(t) * num_kv_heads + kv_h) * gph;
            float kv[ELEMS];
            bw_load_kv_vec<KvFmt, D>(k_cache, k_scale, k_head_off, static_cast<uint64_t>(t) * k_seq_stride, s_grp, lane, kv);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) dot = __fadd_rn(dot, __fmul_rn(qv[j], kv[j]));
            const float score = bw_warp_sum_rn(dot);
            const float m_next = (m > score) ? m : score;
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_next);
            const float weight = expf(score - m_next);
            m = m_next;
            sum = __fadd_rn(__fmul_rn(sum, alpha), weight);

            bw_load_kv_vec<KvFmt, D>(v_cache, v_scale, v_head_off, static_cast<uint64_t>(t) * v_seq_stride, s_grp, lane, kv);
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) {
                o[j] = __fadd_rn(__fmul_rn(o[j], alpha), __fmul_rn(weight, kv[j]));
            }
        }

        if (kw > 0u) {
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) sm_o[kw - 1u][col0 + static_cast<uint32_t>(j)] = o[j];
            if (lane == 0u) { sm_m[kw - 1u] = m; sm_s[kw - 1u] = sum; }
        }
        __syncthreads();

        if (kw == 0u) {
            #pragma unroll
            for (uint32_t w = 1u; w < KW; ++w) {
                const float wm = sm_m[w - 1u];
                const float ws = sm_s[w - 1u];
                if (ws != 0.0f) {
                    const float mn = (m > wm) ? m : wm;
                    const float sa = (m == -INFINITY) ? 0.0f : expf(m - mn);
                    const float sb = (wm == -INFINITY) ? 0.0f : expf(wm - mn);
                    m = mn;
                    sum = __fadd_rn(__fmul_rn(sum, sa), __fmul_rn(ws, sb));
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) {
                        const float wo = sm_o[w - 1u][col0 + static_cast<uint32_t>(j)];
                        o[j] = __fadd_rn(__fmul_rn(o[j], sa), __fmul_rn(wo, sb));
                    }
                }
            }
            if (sum != 0.0f) {
                if (sum_tot == 0.0f && m_tot == -INFINITY) {
                    m_tot = m;
                    sum_tot = sum;
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) o_tot[j] = o[j];
                } else {
                    const float mn = (m_tot > m) ? m_tot : m;
                    const float sa = expf(__fadd_rn(m_tot, -mn));
                    const float sb = expf(__fadd_rn(m, -mn));
                    m_tot = mn;
                    sum_tot = __fadd_rn(__fmul_rn(sum_tot, sa), __fmul_rn(sum, sb));
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) {
                        o_tot[j] = __fadd_rn(__fmul_rn(o_tot[j], sa), __fmul_rn(o[j], sb));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (kw == 0u) {
        const bool zero_sum = (sum_tot == 0.0f);
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            float vf = zero_sum ? bw_quiet_nan() : (o_tot[j] / sum_tot);
            __nv_bfloat16 ot = f32_to_bf16_rn_exact(vf);
            if (gate_head_ptr) {
                float g = bf16_to_f32_exact(gate_head_ptr[col0 + static_cast<uint32_t>(j)]);
                ot = f32_to_bf16_rn_exact(bf16_to_f32_exact(ot) / (1.0f + expf(-g)));
            }
            out_head_ptr[col0 + static_cast<uint32_t>(j)] = ot;
        }
    }
}

struct BlackwellSingleSdpa8wDesc {
    const __nv_bfloat16* q_rot;
    const __nv_bfloat16* gate_buf; /* nullable */
    const void* k_cache;
    const void* v_cache;
    const float* k_scale;          /* nullable unless FP8 */
    const float* v_scale;
    __nv_bfloat16* out;
    uint64_t k_head_stride;
    uint64_t k_seq_stride;
    uint64_t v_head_stride;
    uint64_t v_seq_stride;
    uint32_t q_len;
    uint32_t kv_base;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t gate_token_stride;
    uint32_t gate_head_stride;
    uint32_t gate_head_offset;
    float scale;
};

template <int KvFmt, int D>
__global__ __launch_bounds__(256, 2) void k_blackwell_single_sdpa_gated_8w(
    const __grid_constant__ BlackwellSingleSdpa8wDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t qi = blockIdx.y;
    if (qh >= d.q_heads || qi >= d.q_len) return;
    const uint32_t gqa = d.q_heads / d.kv_heads;
    const uint32_t kvh = qh / gqa;
    const uint32_t kv_len = d.kv_base + qi + 1u;

    const __nv_bfloat16* q_ptr = d.q_rot + (static_cast<size_t>(qi) * d.q_heads + qh) * D;
    const __nv_bfloat16* g_ptr = d.gate_buf
        ? (d.gate_buf + static_cast<size_t>(qi) * d.gate_token_stride + static_cast<size_t>(qh) * d.gate_head_stride + d.gate_head_offset)
        : nullptr;
    __nv_bfloat16* o_ptr = d.out + (static_cast<size_t>(qi) * d.q_heads + qh) * D;

    bw_sdpa_256key_8warp_core<KvFmt, D>(
        q_ptr, g_ptr, d.k_cache, d.v_cache, d.k_scale, d.v_scale,
        static_cast<uint64_t>(kvh) * d.k_head_stride, d.k_seq_stride,
        static_cast<uint64_t>(kvh) * d.v_head_stride, d.v_seq_stride,
        kvh, d.kv_heads, kv_len, d.scale, o_ptr);
}

struct BlackwellBatchSdpa8wDesc {
    const __nv_bfloat16* q_rot;
    const __nv_bfloat16* gate_buf; /* nullable */
    const BlackwellQsaLaneDesc* lanes;
    __nv_bfloat16* out;
    uint32_t batch;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t gate_token_stride;
    uint32_t gate_head_stride;
    uint32_t gate_head_offset;
    float scale;
};

template <int KvFmt, int D>
__global__ __launch_bounds__(256, 2) void k_blackwell_batch_sdpa_gated_8w(
    const __grid_constant__ BlackwellBatchSdpa8wDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t lane_idx = blockIdx.y;
    if (qh >= d.q_heads || lane_idx >= d.batch) return;
    const uint32_t gqa = d.q_heads / d.kv_heads;
    const uint32_t kvh = qh / gqa;
    const BlackwellQsaLaneDesc desc = d.lanes[lane_idx];

    const __nv_bfloat16* q_ptr = d.q_rot + (static_cast<size_t>(lane_idx) * d.q_heads + qh) * D;
    const __nv_bfloat16* g_ptr = d.gate_buf
        ? (d.gate_buf + static_cast<size_t>(lane_idx) * d.gate_token_stride + static_cast<size_t>(qh) * d.gate_head_stride + d.gate_head_offset)
        : nullptr;
    __nv_bfloat16* o_ptr = d.out + (static_cast<size_t>(lane_idx) * d.q_heads + qh) * D;

    bw_sdpa_256key_8warp_core<KvFmt, D>(
        q_ptr, g_ptr, desc.k_cache, desc.v_cache, desc.k_scale, desc.v_scale,
        static_cast<uint64_t>(kvh) * desc.k_head_stride, desc.k_seq_stride,
        static_cast<uint64_t>(kvh) * desc.v_head_stride, desc.v_seq_stride,
        kvh, d.kv_heads, desc.kv_len, d.scale, o_ptr);
}

/* 1-Launch Batched Multi-Lane Fused Q/K Per-Head RMSNorm + Zero-Stack RoPE + BF16/Q8 KV Write */
struct BlackwellBatchRopeKvDesc {
    const __nv_bfloat16* qg;
    const __nv_bfloat16* k_in;
    const __nv_bfloat16* v_in;
    const __nv_bfloat16* q_norm; /* nullable */
    const __nv_bfloat16* k_norm; /* nullable */
    const float* inv_freq;
    const BlackwellQsaLaneDesc* lanes;
    __nv_bfloat16* q_rot;
    uint32_t batch;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t q_token_stride;
    uint32_t q_head_stride;
    uint32_t traditional;
    float rope_scale;
    float eps;
};

__global__ __launch_bounds__(64, 8) void k_blackwell_batch_rope_kv_write_bf16(
    const __grid_constant__ BlackwellBatchRopeKvDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_warps[2];
    const uint32_t lane_idx = blockIdx.y;
    if (lane_idx >= d.batch) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t dim = d.head_dim;
    const BlackwellQsaLaneDesc desc = d.lanes[lane_idx];

    auto rms_inv = [&](const __nv_bfloat16* xr) -> float {
        float acc = 0.0f;
        for (uint32_t i = tid; i < dim; i += 64u) {
            float v = bf16_to_f32_exact(xr[i]);
            acc = fmaf(v, v, acc);
        }
        acc = warp_reduce_sum(acc);
        if ((tid & 31u) == 0u) s_warps[tid >> 5u] = acc;
        __syncthreads();
        return rsqrtf((s_warps[0] + s_warps[1]) / static_cast<float>(dim) + d.eps);
    };

    auto normed = [&](const __nv_bfloat16* xr, const __nv_bfloat16* nw, uint32_t i, float inv) -> float {
        if (!nw) return bf16_to_f32_exact(xr[i]);
        float n = round_bf16_f32(bf16_to_f32_exact(xr[i]) * inv);
        return round_bf16_f32(bf16_to_f32_exact(nw[i]) * n);
    };

    if (blockIdx.x < d.q_heads) {
        const uint32_t h = blockIdx.x;
        const __nv_bfloat16* xr = d.qg + static_cast<size_t>(lane_idx) * d.q_token_stride + static_cast<size_t>(h) * d.q_head_stride;
        __nv_bfloat16* orow = d.q_rot + (static_cast<size_t>(lane_idx) * d.q_heads + h) * dim;
        const float inv = d.q_norm ? rms_inv(xr) : 1.0f;
        const float pos = static_cast<float>(desc.rope_pos) * d.rope_scale;
        const uint32_t half_rot = d.rotary_dim >> 1u;
        for (uint32_t j = tid; j < half_rot; j += 64u) {
            const uint32_t i1 = d.traditional ? (2u * j) : j;
            const uint32_t i2 = d.traditional ? (2u * j + 1u) : (j + half_rot);
            const float x1 = normed(xr, d.q_norm, i1, inv);
            const float x2 = normed(xr, d.q_norm, i2, inv);
            float s, c;
            be_sincosf_zerostack(pos * d.inv_freq[j], &s, &c);
            orow[i1] = f32_to_bf16_rn_exact(fmaf(x1, c, -__fmul_rn(x2, s)));
            orow[i2] = f32_to_bf16_rn_exact(fmaf(x1, s,  __fmul_rn(x2, c)));
        }
        for (uint32_t i = d.rotary_dim + tid; i < dim; i += 64u) {
            orow[i] = f32_to_bf16_rn_exact(normed(xr, d.q_norm, i, inv));
        }
        return;
    }

    if (blockIdx.x < d.q_heads + d.kv_heads) {
        const uint32_t kh = blockIdx.x - d.q_heads;
        const __nv_bfloat16* xr = d.k_in + (static_cast<size_t>(lane_idx) * d.kv_heads + kh) * dim;
        const float inv = d.k_norm ? rms_inv(xr) : 1.0f;
        const float pos = static_cast<float>(desc.rope_pos) * d.rope_scale;
        const uint32_t half_rot = d.rotary_dim >> 1u;
        __nv_bfloat16* k_dst = const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(desc.k_cache)) +
                               static_cast<size_t>(kh) * desc.k_head_stride +
                               static_cast<size_t>(desc.write_pos) * desc.k_seq_stride;
        for (uint32_t j = tid; j < half_rot; j += 64u) {
            const uint32_t i1 = d.traditional ? (2u * j) : j;
            const uint32_t i2 = d.traditional ? (2u * j + 1u) : (j + half_rot);
            const float x1 = normed(xr, d.k_norm, i1, inv);
            const float x2 = normed(xr, d.k_norm, i2, inv);
            float s, c;
            be_sincosf_zerostack(pos * d.inv_freq[j], &s, &c);
            k_dst[i1] = f32_to_bf16_rn_exact(fmaf(x1, c, -__fmul_rn(x2, s)));
            k_dst[i2] = f32_to_bf16_rn_exact(fmaf(x1, s,  __fmul_rn(x2, c)));
        }
        for (uint32_t i = d.rotary_dim + tid; i < dim; i += 64u) {
            k_dst[i] = f32_to_bf16_rn_exact(normed(xr, d.k_norm, i, inv));
        }
        return;
    }

    const uint32_t vh = blockIdx.x - d.q_heads - d.kv_heads;
    if (vh >= d.kv_heads) return;
    const __nv_bfloat16* vr = d.v_in + (static_cast<size_t>(lane_idx) * d.kv_heads + vh) * dim;
    __nv_bfloat16* v_dst = const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(desc.v_cache)) +
                           static_cast<size_t>(vh) * desc.v_head_stride +
                           static_cast<size_t>(desc.write_pos) * desc.v_seq_stride;
    for (uint32_t i = tid; i < dim; i += 64u) v_dst[i] = vr[i];
}

/* Split-K Direct-FP8 E4M3 GQA SDPA Decode Stage 1 + Stage 2 LSE Reduce (160-188 SM long-context saturation) */
struct SplitKFp8SdpaDesc {
    const float* q;
    const uint8_t* k_fp8;
    const float* k_scale;
    const uint8_t* v_fp8;
    const float* v_scale;
    float* partial_o;
    float* partial_lse;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    uint32_t split_k;
    float inv_sqrt_d;
};

__global__ __launch_bounds__(32, 4) void k_blackwell_fp8_sdpa_splitk(
    const __grid_constant__ SplitKFp8SdpaDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads || sk >= d.split_k) return;

    const uint32_t chunk = (d.seq_len + d.split_k - 1u) / d.split_k;
    const uint32_t t_start = sk * chunk;
    const uint32_t t_end = (t_start + chunk < d.seq_len) ? (t_start + chunk) : d.seq_len;
    const uint32_t kvh = qh / (d.num_q_heads / d.num_kv_heads);
    const uint32_t gph = d.head_dim >> 5u;
    const float* qp = d.q + static_cast<size_t>(qh) * d.head_dim;

    float m_max = -INFINITY, l_sum = 0.0f;
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (uint32_t t = t_start; t < t_end; t++) {
        const size_t kv_head = static_cast<size_t>(t) * d.num_kv_heads + kvh;
        const size_t kv_base = kv_head * d.head_dim;
        const size_t s_base = kv_head * gph;
        float dot = 0.0f;
        for (uint32_t g = 0u; g < gph; g++) {
            float kv = fp8_e4m3_to_f32(d.k_fp8[kv_base + g * 32u + lane]) * d.k_scale[s_base + g];
            dot = fmaf(qp[g * 32u + lane], kv, dot);
        }
        const float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; g++) {
            if (g < gph) {
                float vv = fp8_e4m3_to_f32(d.v_fp8[kv_base + g * 32u + lane]) * d.v_scale[s_base + g];
                acc[g] = acc[g] * alpha + beta * vv;
            }
        }
        m_max = m_new;
    }

    const size_t slot = static_cast<size_t>(qh) * d.split_k + sk;
    float* po = d.partial_o + slot * d.head_dim;
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; g++) {
        if (g < gph) po[g * 32u + lane] = acc[g];
    }
    if (lane == 0u) {
        d.partial_lse[slot * 2u]      = m_max;
        d.partial_lse[slot * 2u + 1u] = l_sum;
    }
}

struct SplitKReduceDesc {
    const float* partial_o;
    const float* partial_lse;
    float* out;
    uint32_t num_q_heads;
    uint32_t head_dim;
    uint32_t split_k;
};

__global__ __launch_bounds__(32, 4) void k_blackwell_fp8_sdpa_reduce(
    const __grid_constant__ SplitKReduceDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads) return;

    const uint32_t gph = d.head_dim >> 5u;
    float m_global = -INFINITY;
    for (uint32_t sk = 0u; sk < d.split_k; sk++) {
        m_global = fmaxf(m_global, d.partial_lse[(static_cast<size_t>(qh) * d.split_k + sk) * 2u]);
    }
    float l_global = 0.0f;
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint32_t sk = 0u; sk < d.split_k; sk++) {
        const size_t slot = static_cast<size_t>(qh) * d.split_k + sk;
        const float m_s = d.partial_lse[slot * 2u];
        const float l_s = d.partial_lse[slot * 2u + 1u];
        if (l_s <= 0.0f || m_s == -INFINITY) continue;
        const float scale = expf(m_s - m_global);
        l_global += l_s * scale;
        const float* po = d.partial_o + slot * d.head_dim;
        for (uint32_t g = 0u; g < gph; g++) acc[g] = fmaf(po[g * 32u + lane], scale, acc[g]);
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float* op = d.out + static_cast<size_t>(qh) * d.head_dim;
    for (uint32_t g = 0u; g < gph; g++) op[g * 32u + lane] = acc[g] * inv_l;
}

/* F32 convenience single-warp fused FP8 SDPA + Sigmoid Gate */
struct BlackwellFusedSdpaGateDesc {
    const float* q;
    const float* gate;
    const uint8_t* k_fp8;
    const float* k_scale;
    const uint8_t* v_fp8;
    const float* v_scale;
    float* out;
    uint32_t q_len;
    uint32_t start_pos;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    float inv_sqrt_d;
};

__global__ __launch_bounds__(32, 4) void k_blackwell_fused_sdpa_gate(
    const __grid_constant__ BlackwellFusedSdpaGateDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t m  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads || m >= d.q_len) return;
    const uint32_t seq_len = d.start_pos + m + 1u;
    const uint32_t kvh = qh / (d.num_q_heads / d.num_kv_heads);
    const uint32_t gph = d.head_dim >> 5u;
    const size_t q_off = (static_cast<size_t>(m) * d.num_q_heads + qh) * d.head_dim;
    const float* qp = d.q + q_off;

    float qv[8], acc[8];
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; g++) {
        qv[g] = (g < gph) ? qp[g * 32u + lane] : 0.0f;
        acc[g] = 0.0f;
    }
    float m_max = -INFINITY, l_sum = 0.0f;
    for (uint32_t t = 0u; t < seq_len; t++) {
        const size_t kv_h = static_cast<size_t>(t) * d.num_kv_heads + kvh;
        const size_t kv_b = kv_h * d.head_dim;
        const size_t s_b  = kv_h * gph;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; g++) {
            if (g < gph) dot = fmaf(qv[g], fp8_e4m3_to_f32(d.k_fp8[kv_b + g * 32u + lane]) * d.k_scale[s_b + g], dot);
        }
        float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float beta  = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; g++) {
            if (g < gph) acc[g] = acc[g] * alpha + beta * (fp8_e4m3_to_f32(d.v_fp8[kv_b + g * 32u + lane]) * d.v_scale[s_b + g]);
        }
        m_max = m_new;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = d.out + q_off;
    const float* gp = d.gate ? (d.gate + q_off) : nullptr;
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; g++) {
        if (g < gph) {
            float v = acc[g] * inv_l;
            if (gp) v *= sigmoid_f32(gp[g * 32u + lane]);
            op[g * 32u + lane] = v;
        }
    }
}

/* ============================================================================
 * 7. 4-Warp BV=16 Chunked GDN (Gated Delta Net) Prefill & Recurrent Verify
 *    Grid: [ceil(dv / 16), num_v_heads, 1], Block: [128, 1, 1] (4 warps x 4 cols = BV=16)
 *    Each warp owns 4 value columns of S [dk, dv] in registers across all sequence chunks,
 *    eliminating global state read/write traffic inside the token loop!
 * ============================================================================ */
struct BlackwellGdnChunkedDesc {
    const float* q;       /* [seq_len, num_k_heads, dk] (L2-normalized or raw) */
    const float* k;       /* [seq_len, num_k_heads, dk] */
    const float* v;       /* [seq_len, num_v_heads, dv] */
    const float* g_decay; /* [seq_len, num_v_heads] log-decay <= 0 */
    const float* beta;    /* [seq_len, num_v_heads] update rate in (0, 1) */
    float* state;         /* [num_v_heads, dv, dk] updated in-place */
    float* out;           /* [seq_len, num_v_heads, dv] */
    uint32_t seq_len;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t dk;          /* <= 128, multiple of 32 */
    uint32_t dv;
    float q_scale;
};

__global__ __launch_bounds__(128, 4) void k_blackwell_gdn_chunked_bv16(
    const __grid_constant__ BlackwellGdnChunkedDesc d)
{
    BE_PDL_ENTRY();
    /* 16-token chunk staging in SMEM so all 4 warps share Q, K, g_decay, beta loads once! */
    __shared__ float sm_q[16][128];
    __shared__ float sm_k[16][128];
    __shared__ float sm_g[16];
    __shared__ float sm_b[16];

    const uint32_t bv_tile = blockIdx.x;
    const uint32_t vh = blockIdx.y;
    if (vh >= d.num_v_heads) return;
    const uint32_t kh = vh / (d.num_v_heads / d.num_k_heads);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t vcol_base = bv_tile * 16u + warp * 4u;
    const uint32_t kph = d.dk >> 5u; /* up to 4 floats/lane for dk <= 128 */

    /* Register-resident state slice: 4 value columns x up to 4 dk groups = 16 floats/thread (0 spills!) */
    float st[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t vc = vcol_base + static_cast<uint32_t>(c);
        const float* sp = d.state + (static_cast<size_t>(vh) * d.dv + vc) * d.dk;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            st[c][g] = (vc < d.dv && static_cast<uint32_t>(g) < kph) ? sp[g * 32 + lane] : 0.0f;
        }
    }

    for (uint32_t t0 = 0u; t0 < d.seq_len; t0 += 16u) {
        const uint32_t clen = (t0 + 16u <= d.seq_len) ? 16u : (d.seq_len - t0);
        /* Cooperative 128-thread prefetch of Q, K, g_decay, beta for the 16-token chunk */
        for (uint32_t idx = tid; idx < clen * d.dk; idx += 128u) {
            uint32_t tr = idx / d.dk;
            uint32_t kc = idx - tr * d.dk;
            size_t qk_off = (static_cast<size_t>(t0 + tr) * d.num_k_heads + kh) * d.dk + kc;
            sm_q[tr][kc] = d.q[qk_off] * d.q_scale;
            sm_k[tr][kc] = d.k[qk_off];
        }
        if (tid < clen) {
            size_t gb_off = static_cast<size_t>(t0 + tid) * d.num_v_heads + vh;
            sm_g[tid] = expf(d.g_decay[gb_off]);
            sm_b[tid] = d.beta[gb_off];
        }
        __syncthreads();

        for (uint32_t tr = 0u; tr < clen; ++tr) {
            float q_reg[4], k_reg[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                q_reg[g] = (static_cast<uint32_t>(g) < kph) ? sm_q[tr][g * 32 + lane] : 0.0f;
                k_reg[g] = (static_cast<uint32_t>(g) < kph) ? sm_k[tr][g * 32 + lane] : 0.0f;
            }
            const float decay = sm_g[tr];
            const float bt    = sm_b[tr];
            const size_t v_row_off = (static_cast<size_t>(t0 + tr) * d.num_v_heads + vh) * d.dv;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t vc = vcol_base + static_cast<uint32_t>(c);
                if (vc < d.dv) {
                    float sk = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        if (static_cast<uint32_t>(g) < kph) {
                            st[c][g] = __fmul_rn(st[c][g], decay);
                            sk = fmaf(st[c][g], k_reg[g], sk);
                        }
                    }
                    sk = bw_warp_sum_rn(sk);
                    const float v_val = (lane == 0u) ? d.v[v_row_off + vc] : 0.0f;
                    const float delta = __shfl_sync(0xffffffffu, (v_val - sk) * bt, 0);

                    float y_acc = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        if (static_cast<uint32_t>(g) < kph) {
                            st[c][g] = fmaf(delta, k_reg[g], st[c][g]);
                            y_acc = fmaf(st[c][g], q_reg[g], y_acc);
                        }
                    }
                    y_acc = bw_warp_sum_rn(y_acc);
                    if (lane == 0u) d.out[v_row_off + vc] = y_acc;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t vc = vcol_base + static_cast<uint32_t>(c);
        if (vc < d.dv) {
            float* sp = d.state + (static_cast<size_t>(vh) * d.dv + vc) * d.dk;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (static_cast<uint32_t>(g) < kph) sp[g * 32 + lane] = st[c][g];
            }
        }
    }
}

} // namespace bloodengine::blackwell
