/*
 * blackwell_kernels.cuh — High-SM-count Blackwell Datacenter & Workstation kernel suite.
 *
 * Targets:
 *   - DGX Station GB300 (sm_103a/sm_103f, 152 SMs, 7.16 TB/s HBM3e, tcgen05/TMEM) & HGX B300 (160 SMs)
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
#include <type_traits>
#include "be_quant_math.cuh"

#ifndef BE_PDL_TAIL
#define BE_PDL_TAIL() do {} while (0)
#endif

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

__device__ __forceinline__ float bw_max_prop_nan(float a, float b) {
    return (a != a || b != b) ? bw_quiet_nan() : (a > b ? a : b);
}

__device__ __forceinline__ void bw_sync128() {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
}

/* Non-volatile 128-bit streaming weight load: allows cicc/ptxas to hoist 4-8 loads in flight per warp */
__device__ __forceinline__ uint4 bw_ld_stream_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
#else
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint4 bw_load_bf16x8_tail_stream(const __nv_bfloat16* row, uint32_t k0, uint32_t k_len) {
    if (k0 + 8u <= k_len && ((reinterpret_cast<uintptr_t>(row + k0) & 15ull) == 0ull)) {
        return bw_ld_stream_u4(row + k0);
    }
    float vals[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (k0 + j < k_len) vals[j] = bf16_to_f32_exact(row[k0 + j]);
    }
    return pack_bf16x8_u4(vals);
}

__device__ __forceinline__ uint4 bw_load_bf16x8_tail_ldg(const __nv_bfloat16* row, uint32_t k0, uint32_t k_len) {
    if (k0 + 8u <= k_len && ((reinterpret_cast<uintptr_t>(row + k0) & 15ull) == 0ull)) {
        return __ldg(reinterpret_cast<const uint4*>(row + k0));
    }
    float vals[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (k0 + j < k_len) vals[j] = bf16_to_f32_exact(__ldg(row + k0 + j));
    }
    return pack_bf16x8_u4(vals);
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
    if (d.n == 0u) {
        BE_PDL_TAIL();
        return;
    }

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
    BE_PDL_TAIL();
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
    if (routes == 0u || routes > kBlackwellMoeMaxRoutes ||
        experts == 0u || experts > kBlackwellMoeMaxExperts || top_k == 0u) {
        if (tid == 0u && header) header->num_tiles = 0u;
        return;
    }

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

template <int C, bool SHARED = false>
__device__ __forceinline__ void bw_moe_gate_up_tile_run(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_row,
    const __nv_bfloat16* __restrict__ up_row,
    __nv_bfloat16* __restrict__ mid_out,
    const BlackwellMoePlanTile8* __restrict__ tp,
    uint32_t tok0,
    uint32_t count,
    uint32_t row,
    uint32_t hidden,
    uint32_t inter,
    uint32_t lane)
{
    uint32_t toks[C], slots[C];
    float acc_g[C], acc_u[C];
    if constexpr (SHARED) {
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            const uint32_t t = (static_cast<uint32_t>(j) < count) ? (tok0 + static_cast<uint32_t>(j)) : tok0;
            toks[j]  = t;
            slots[j] = t;
            acc_g[j] = 0.0f;
            acc_u[j] = 0.0f;
        }
    } else {
        const uint32_t t0 = static_cast<uint32_t>(__ldg(&tp->tokens[0]));
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            toks[j]  = (static_cast<uint32_t>(j) < count) ? static_cast<uint32_t>(__ldg(&tp->tokens[j])) : t0;
            slots[j] = (static_cast<uint32_t>(j) < count) ? static_cast<uint32_t>(__ldg(&tp->slots[j]))  : 0u;
            acc_g[j] = 0.0f;
            acc_u[j] = 0.0f;
        }
    }
    const bool fast_aligned = ((hidden & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gate_row) | reinterpret_cast<uintptr_t>(up_row)) & 15ull) == 0ull;
    if (fast_aligned) {
        const uint32_t g8_total = hidden >> 3u;
        const uint4* gw4 = reinterpret_cast<const uint4*>(gate_row);
        const uint4* uw4 = reinterpret_cast<const uint4*>(up_row);
        #pragma unroll 4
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
    } else {
        const uint32_t g8_ceil = (hidden + 7u) >> 3u;
        for (uint32_t g8 = lane; g8 < g8_ceil; g8 += 32u) {
            const uint32_t k0 = g8 << 3u;
            const uint4 qw_g = bw_load_bf16x8_tail_stream(gate_row, k0, hidden);
            const uint4 qw_u = bw_load_bf16x8_tail_stream(up_row, k0, hidden);
            #pragma unroll
            for (int j = 0; j < C; ++j) {
                const uint4 qx = bw_load_bf16x8_tail_ldg(x + static_cast<size_t>(toks[j]) * hidden, k0, hidden);
                acc_g[j] = bw_dot_bf16x8_u4(qx, qw_g, acc_g[j]);
                acc_u[j] = bw_dot_bf16x8_u4(qx, qw_u, acc_u[j]);
            }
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

__global__ __launch_bounds__(128, 2) void k_blackwell_bf16_moe_gate_up_silu_plan(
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

    const BlackwellMoePlanTile8* __restrict__ tp = tiles + tile_idx;
    const uint32_t count = static_cast<uint32_t>(__ldg(&tp->count));
    const uint16_t expert = __ldg(&tp->expert);
    if (expert == 0xffffu) {
        if (lane == 0u) {
            __nv_bfloat16 qn = f32_to_bf16_rn_exact(bw_quiet_nan());
            for (uint32_t j = 0u; j < count; ++j) {
                mid_out[static_cast<size_t>(__ldg(&tp->slots[j])) * inter + row] = qn;
            }
        }
        return;
    }
    const size_t e_base = static_cast<size_t>(expert) * (2ull * inter) * hidden;
    const __nv_bfloat16* gate_row = gate_up_w + e_base + static_cast<size_t>(row) * hidden;
    const __nv_bfloat16* up_row   = gate_up_w + e_base + static_cast<size_t>(inter + row) * hidden;

    if (count == 1u)      bw_moe_gate_up_tile_run<1, false>(x, gate_row, up_row, mid_out, tp, 0u, count, row, hidden, inter, lane);
    else if (count == 2u) bw_moe_gate_up_tile_run<2, false>(x, gate_row, up_row, mid_out, tp, 0u, count, row, hidden, inter, lane);
    else if (count == 3u) bw_moe_gate_up_tile_run<3, false>(x, gate_row, up_row, mid_out, tp, 0u, count, row, hidden, inter, lane);
    else if (count == 4u) bw_moe_gate_up_tile_run<4, false>(x, gate_row, up_row, mid_out, tp, 0u, count, row, hidden, inter, lane);
    else                  bw_moe_gate_up_tile_run<8, false>(x, gate_row, up_row, mid_out, tp, 0u, count, row, hidden, inter, lane);
}

struct BlackwellMoeGateUpSharedDesc {
    const __nv_bfloat16* x;
    const __nv_bfloat16* gate_up_w;
    const BlackwellMoePlanHeader* header;
    const BlackwellMoePlanTile8* tiles;
    __nv_bfloat16* mid_out;
    const __nv_bfloat16* sh_gate_up_w; /* nullable [2*sh_inter, hidden] */
    __nv_bfloat16* sh_mid_out;         /* nullable [tokens, sh_inter] */
    uint32_t hidden;
    uint32_t inter;
    uint32_t sh_inter;
    uint32_t sh_tile_base;
    uint32_t tokens;
    uint32_t has_shared;
};

__global__ __launch_bounds__(128, 2) void k_blackwell_bf16_moe_gate_up_silu_plan_shared(
    const __grid_constant__ BlackwellMoeGateUpSharedDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t tile_idx = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;

    if (d.has_shared != 0u && tile_idx >= d.sh_tile_base) {
        const uint32_t sh_tile = tile_idx - d.sh_tile_base;
        const uint32_t tok0 = sh_tile * 8u;
        if (tok0 >= d.tokens || row >= d.sh_inter) return;
        const uint32_t count = (d.tokens - tok0 < 8u) ? (d.tokens - tok0) : 8u;
        const __nv_bfloat16* gate_row = d.sh_gate_up_w + static_cast<size_t>(row) * d.hidden;
        const __nv_bfloat16* up_row   = d.sh_gate_up_w + static_cast<size_t>(d.sh_inter + row) * d.hidden;
        if (count == 1u)      bw_moe_gate_up_tile_run<1, true>(d.x, gate_row, up_row, d.sh_mid_out, nullptr, tok0, count, row, d.hidden, d.sh_inter, lane);
        else if (count == 2u) bw_moe_gate_up_tile_run<2, true>(d.x, gate_row, up_row, d.sh_mid_out, nullptr, tok0, count, row, d.hidden, d.sh_inter, lane);
        else if (count == 3u) bw_moe_gate_up_tile_run<3, true>(d.x, gate_row, up_row, d.sh_mid_out, nullptr, tok0, count, row, d.hidden, d.sh_inter, lane);
        else if (count == 4u) bw_moe_gate_up_tile_run<4, true>(d.x, gate_row, up_row, d.sh_mid_out, nullptr, tok0, count, row, d.hidden, d.sh_inter, lane);
        else                  bw_moe_gate_up_tile_run<8, true>(d.x, gate_row, up_row, d.sh_mid_out, nullptr, tok0, count, row, d.hidden, d.sh_inter, lane);
        return;
    }

    if (tile_idx >= d.header->num_tiles || row >= d.inter) return;
    const BlackwellMoePlanTile8* __restrict__ tp = d.tiles + tile_idx;
    const uint32_t count = static_cast<uint32_t>(__ldg(&tp->count));
    const uint16_t expert = __ldg(&tp->expert);
    if (expert == 0xffffu) {
        if (lane == 0u) {
            __nv_bfloat16 qn = f32_to_bf16_rn_exact(bw_quiet_nan());
            for (uint32_t j = 0u; j < count; ++j) {
                d.mid_out[static_cast<size_t>(__ldg(&tp->slots[j])) * d.inter + row] = qn;
            }
        }
        return;
    }
    const size_t e_base = static_cast<size_t>(expert) * (2ull * d.inter) * d.hidden;
    const __nv_bfloat16* gate_row = d.gate_up_w + e_base + static_cast<size_t>(row) * d.hidden;
    const __nv_bfloat16* up_row   = d.gate_up_w + e_base + static_cast<size_t>(d.inter + row) * d.hidden;

    if (count == 1u)      bw_moe_gate_up_tile_run<1, false>(d.x, gate_row, up_row, d.mid_out, tp, 0u, count, row, d.hidden, d.inter, lane);
    else if (count == 2u) bw_moe_gate_up_tile_run<2, false>(d.x, gate_row, up_row, d.mid_out, tp, 0u, count, row, d.hidden, d.inter, lane);
    else if (count == 3u) bw_moe_gate_up_tile_run<3, false>(d.x, gate_row, up_row, d.mid_out, tp, 0u, count, row, d.hidden, d.inter, lane);
    else if (count == 4u) bw_moe_gate_up_tile_run<4, false>(d.x, gate_row, up_row, d.mid_out, tp, 0u, count, row, d.hidden, d.inter, lane);
    else                  bw_moe_gate_up_tile_run<8, false>(d.x, gate_row, up_row, d.mid_out, tp, 0u, count, row, d.hidden, d.inter, lane);
}

__device__ __forceinline__ void bw_store_down_val(float* dst, float v) { *dst = v; }
__device__ __forceinline__ void bw_store_down_val(__nv_bfloat16* dst, float v) { *dst = f32_to_bf16_rn_exact(v); }

template <int C, bool SHARED = false, typename OutT = float>
__device__ __forceinline__ void bw_moe_down_tile_run2(
    const __nv_bfloat16* __restrict__ mid,
    const __nv_bfloat16* __restrict__ down_row0,
    const __nv_bfloat16* __restrict__ down_row1,
    bool has_col1,
    OutT* __restrict__ tmp_out,
    const BlackwellMoePlanTile8* __restrict__ tp,
    uint32_t tok0,
    uint32_t count,
    uint32_t col0,
    uint32_t hidden,
    uint32_t inter,
    uint32_t lane)
{
    uint32_t slots[C];
    float acc0[C], acc1[C];
    if constexpr (SHARED) {
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            slots[j] = (static_cast<uint32_t>(j) < count) ? (tok0 + static_cast<uint32_t>(j)) : tok0;
            acc0[j] = 0.0f;
            acc1[j] = 0.0f;
        }
    } else {
        const uint32_t s0 = static_cast<uint32_t>(__ldg(&tp->slots[0]));
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            slots[j] = (static_cast<uint32_t>(j) < count) ? static_cast<uint32_t>(__ldg(&tp->slots[j])) : s0;
            acc0[j] = 0.0f;
            acc1[j] = 0.0f;
        }
    }
    const bool fast_aligned = ((inter & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(mid) | reinterpret_cast<uintptr_t>(down_row0) |
          (has_col1 ? reinterpret_cast<uintptr_t>(down_row1) : 0ull)) & 15ull) == 0ull;
    if (fast_aligned) {
        const uint32_t g8_total = inter >> 3u;
        const uint4* dw0 = reinterpret_cast<const uint4*>(down_row0);
        const uint4* dw1 = reinterpret_cast<const uint4*>(down_row1);
        #pragma unroll 4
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
    } else {
        const uint32_t g8_ceil = (inter + 7u) >> 3u;
        for (uint32_t g8 = lane; g8 < g8_ceil; g8 += 32u) {
            const uint32_t k0 = g8 << 3u;
            const uint4 qw0 = bw_load_bf16x8_tail_stream(down_row0, k0, inter);
            const uint4 qw1 = has_col1 ? bw_load_bf16x8_tail_stream(down_row1, k0, inter) : make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int j = 0; j < C; ++j) {
                const uint4 qm = bw_load_bf16x8_tail_ldg(mid + static_cast<size_t>(slots[j]) * inter, k0, inter);
                acc0[j] = bw_dot_bf16x8_u4(qm, qw0, acc0[j]);
                if (has_col1) acc1[j] = bw_dot_bf16x8_u4(qm, qw1, acc1[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        const float s0 = bw_warp_sum_rn(acc0[j]);
        const float s1 = has_col1 ? bw_warp_sum_rn(acc1[j]) : 0.0f;
        if (lane == 0u && static_cast<uint32_t>(j) < count) {
            bw_store_down_val(&tmp_out[static_cast<size_t>(slots[j]) * hidden + col0], s0);
            if (has_col1) bw_store_down_val(&tmp_out[static_cast<size_t>(slots[j]) * hidden + col0 + 1u], s1);
        }
    }
}

__global__ __launch_bounds__(128, 2) void k_blackwell_bf16_moe_down_plan(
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

    const BlackwellMoePlanTile8* __restrict__ tp = tiles + tile_idx;
    const uint32_t count = static_cast<uint32_t>(__ldg(&tp->count));
    const uint16_t expert = __ldg(&tp->expert);
    if (expert == 0xffffu) {
        if (lane == 0u) {
            float qn = bw_quiet_nan();
            for (uint32_t j = 0u; j < count; ++j) {
                const uint32_t s = static_cast<uint32_t>(__ldg(&tp->slots[j]));
                tmp_out[static_cast<size_t>(s) * hidden + col0] = qn;
                if (has_col1) tmp_out[static_cast<size_t>(s) * hidden + col0 + 1u] = qn;
            }
        }
        return;
    }
    const __nv_bfloat16* down_row0 = down_w + (static_cast<size_t>(expert) * hidden + col0) * inter;
    const __nv_bfloat16* down_row1 = down_row0 + inter;

    if (count == 1u)      bw_moe_down_tile_run2<1, false, float>(mid, down_row0, down_row1, has_col1, tmp_out, tp, 0u, count, col0, hidden, inter, lane);
    else if (count == 2u) bw_moe_down_tile_run2<2, false, float>(mid, down_row0, down_row1, has_col1, tmp_out, tp, 0u, count, col0, hidden, inter, lane);
    else if (count == 3u) bw_moe_down_tile_run2<3, false, float>(mid, down_row0, down_row1, has_col1, tmp_out, tp, 0u, count, col0, hidden, inter, lane);
    else if (count == 4u) bw_moe_down_tile_run2<4, false, float>(mid, down_row0, down_row1, has_col1, tmp_out, tp, 0u, count, col0, hidden, inter, lane);
    else                  bw_moe_down_tile_run2<8, false, float>(mid, down_row0, down_row1, has_col1, tmp_out, tp, 0u, count, col0, hidden, inter, lane);
}

/* Wave S52 1-Launch Fused `moe_down_plan` + Per-8-Col Self-Resetting Arrival Counter +
 * Deterministic `s = 0..top_k-1` `__ldcg` Combine Epilogue (eliminates standalone combine launch!). */
struct BlackwellMoeDownCombineDesc {
    const __nv_bfloat16* mid;
    const __nv_bfloat16* down_w;
    const BlackwellMoePlanHeader* header;
    const BlackwellMoePlanTile8* tiles;
    float* tmp_out;
    const __nv_bfloat16* sh_mid;       /* nullable [tokens, sh_inter] when has_shared != 0 */
    const __nv_bfloat16* sh_down_w;    /* nullable [hidden, sh_inter] when has_shared != 0 */
    __nv_bfloat16* sh_out;             /* nullable [tokens, hidden] (computed in-launch or precomputed) */
    const float* router_weights;       /* [tokens, top_k] */
    const __nv_bfloat16* shared_gate;  /* nullable [tokens] */
    uint32_t* col_counters;            /* [ceil(hidden / 8)] zero-initialized, self-resetting */
    __nv_bfloat16* out;                /* [tokens, hidden] */
    uint32_t hidden;
    uint32_t inter;
    uint32_t experts;
    uint32_t has_shared;               /* 1 = compute shared down in-launch at tile_idx >= sh_tile_base */
    uint32_t sh_inter;
    uint32_t sh_tile_base;
    uint32_t tokens;
    uint32_t top_k;
    uint32_t combine_shared;           /* 0 = none, 1 = add sh_out, 2 = add sigmoid(shared_gate) * sh_out */
};

__global__ __launch_bounds__(128, 3) void k_blackwell_bf16_moe_down_combine_plan(
    const __grid_constant__ BlackwellMoeDownCombineDesc d)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_is_last;

    const uint32_t col8 = blockIdx.x * 8u;
    if (col8 >= d.hidden || d.tokens == 0u) return;
    const uint32_t tile_idx = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = col8 + warp * 2u;
    const bool has_col0 = (col0 < d.hidden);
    const bool has_col1 = (col0 + 1u) < d.hidden;

    const uint32_t n_routed_tiles = d.header->num_tiles;
    const uint32_t sh_tiles = (d.has_shared != 0u) ? ((d.tokens + 7u) >> 3u) : 0u;
    const uint32_t active_ctas = n_routed_tiles + sh_tiles;

    bool did_work = false;
    if (d.has_shared != 0u && tile_idx >= d.sh_tile_base) {
        const uint32_t sh_tile = tile_idx - d.sh_tile_base;
        const uint32_t tok0 = sh_tile * 8u;
        if (tok0 >= d.tokens) return;
        did_work = true;
        if (has_col0) {
            const uint32_t count = (d.tokens - tok0 < 8u) ? (d.tokens - tok0) : 8u;
            const __nv_bfloat16* down_row0 = d.sh_down_w + static_cast<size_t>(col0) * d.sh_inter;
            const __nv_bfloat16* down_row1 = down_row0 + d.sh_inter;
            if (count == 1u)      bw_moe_down_tile_run2<1, true, __nv_bfloat16>(d.sh_mid, down_row0, down_row1, has_col1, d.sh_out, nullptr, tok0, count, col0, d.hidden, d.sh_inter, lane);
            else if (count == 2u) bw_moe_down_tile_run2<2, true, __nv_bfloat16>(d.sh_mid, down_row0, down_row1, has_col1, d.sh_out, nullptr, tok0, count, col0, d.hidden, d.sh_inter, lane);
            else if (count == 3u) bw_moe_down_tile_run2<3, true, __nv_bfloat16>(d.sh_mid, down_row0, down_row1, has_col1, d.sh_out, nullptr, tok0, count, col0, d.hidden, d.sh_inter, lane);
            else if (count == 4u) bw_moe_down_tile_run2<4, true, __nv_bfloat16>(d.sh_mid, down_row0, down_row1, has_col1, d.sh_out, nullptr, tok0, count, col0, d.hidden, d.sh_inter, lane);
            else                  bw_moe_down_tile_run2<8, true, __nv_bfloat16>(d.sh_mid, down_row0, down_row1, has_col1, d.sh_out, nullptr, tok0, count, col0, d.hidden, d.sh_inter, lane);
        }
    } else if (tile_idx < n_routed_tiles) {
        did_work = true;
        if (has_col0) {
            const BlackwellMoePlanTile8* __restrict__ tp = d.tiles + tile_idx;
            const uint32_t count = static_cast<uint32_t>(__ldg(&tp->count));
            const uint16_t expert = __ldg(&tp->expert);
            if (expert == 0xffffu) {
                if (lane == 0u) {
                    const float qn = bw_quiet_nan();
                    for (uint32_t j = 0u; j < count; ++j) {
                        const uint32_t s = static_cast<uint32_t>(__ldg(&tp->slots[j]));
                        d.tmp_out[static_cast<size_t>(s) * d.hidden + col0] = qn;
                        if (has_col1) d.tmp_out[static_cast<size_t>(s) * d.hidden + col0 + 1u] = qn;
                    }
                }
            } else {
                const __nv_bfloat16* down_row0 = d.down_w + (static_cast<size_t>(expert) * d.hidden + col0) * d.inter;
                const __nv_bfloat16* down_row1 = down_row0 + d.inter;
                if (count == 1u)      bw_moe_down_tile_run2<1, false, float>(d.mid, down_row0, down_row1, has_col1, d.tmp_out, tp, 0u, count, col0, d.hidden, d.inter, lane);
                else if (count == 2u) bw_moe_down_tile_run2<2, false, float>(d.mid, down_row0, down_row1, has_col1, d.tmp_out, tp, 0u, count, col0, d.hidden, d.inter, lane);
                else if (count == 3u) bw_moe_down_tile_run2<3, false, float>(d.mid, down_row0, down_row1, has_col1, d.tmp_out, tp, 0u, count, col0, d.hidden, d.inter, lane);
                else if (count == 4u) bw_moe_down_tile_run2<4, false, float>(d.mid, down_row0, down_row1, has_col1, d.tmp_out, tp, 0u, count, col0, d.hidden, d.inter, lane);
                else                  bw_moe_down_tile_run2<8, false, float>(d.mid, down_row0, down_row1, has_col1, d.tmp_out, tp, 0u, count, col0, d.hidden, d.inter, lane);
            }
        }
    } else if (active_ctas == 0u && tile_idx == 0u) {
        s_is_last = 1u;
    } else {
        return;
    }

    if (did_work) {
        /* Every writing warp must fence its global tmp_out/sh_out stores BEFORE CTA barrier! */
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            if (active_ctas <= 1u) {
                s_is_last = 1u;
            } else {
                const uint32_t prev = bw_atom_acq_rel_add_u32(&d.col_counters[blockIdx.x], 1u);
                const bool last = (prev + 1u == active_ctas);
                if (last) atomicExch(&d.col_counters[blockIdx.x], 0u);
                s_is_last = last ? 1u : 0u;
            }
        }
    }
    __syncthreads();

    if (s_is_last == 0u) return;
    if (active_ctas > 1u) __threadfence();

    const uint32_t grp = tid >> 3u;
    const uint32_t j = tid & 7u;
    const uint32_t col = col8 + j;
    if (col >= d.hidden) return;

    for (uint32_t tok = grp; tok < d.tokens; tok += 16u) {
        const uint32_t rbase = tok * d.top_k;
        float sum = 0.0f;
        for (uint32_t s = 0u; s < d.top_k; ++s) {
            const float rw = d.router_weights[rbase + s];
            const float tv = __ldcg(&d.tmp_out[static_cast<size_t>(rbase + s) * d.hidden + col]);
            sum = fmaf(rw, tv, sum);
        }
        if (d.combine_shared != 0u && d.sh_out) {
            const float g_scale = (d.combine_shared == 2u && d.shared_gate)
                ? (1.0f / (1.0f + expf(-bf16_to_f32_exact(d.shared_gate[tok]))))
                : 1.0f;
            const uint16_t sbits = __ldcg(reinterpret_cast<const uint16_t*>(&d.sh_out[static_cast<size_t>(tok) * d.hidden + col]));
            sum = fmaf(__uint_as_float(static_cast<uint32_t>(sbits) << 16), g_scale, sum);
        }
        d.out[static_cast<size_t>(tok) * d.hidden + col] = f32_to_bf16_rn_exact(sum);
    }
    BE_PDL_TAIL();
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
        for (uint32_t j = 0u; j < 8u; ++j) sum[j] = fmaf(bf16_to_f32_exact(sp[j]), g_scale, sum[j]);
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
    if (experts == 0u || experts > 1024u) return;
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
        for (uint32_t j = 0u; j < 8u; ++j) sum[j] = fmaf(bf16_to_f32_exact(sp[j]), g_scale, sum[j]);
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
    if (d.experts == 0u || d.experts > 512u || d.top_k == 0u || d.top_k > 32u ||
        bid >= d.experts + d.has_shared_gate || tok >= d.tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool is_sg = (bid == d.experts);

    const __nv_bfloat16* xr = d.x + static_cast<size_t>(tok) * d.hidden;
    const __nv_bfloat16* wr = is_sg ? d.w_shared_gate : (d.w_router + static_cast<size_t>(bid) * d.hidden);
    const bool fast_aligned = ((d.hidden & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(wr)) & 15ull) == 0ull;

    float acc = 0.0f;
    if (fast_aligned) {
        const uint4* xr4 = reinterpret_cast<const uint4*>(xr);
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        const uint32_t g8_total = d.hidden >> 3u;
        #pragma unroll 4
        for (uint32_t g8 = tid; g8 < g8_total; g8 += 128u) {
            const uint4 qx = __ldg(xr4 + g8);
            const uint4 qw = load_u4_l1_noalloc(wr4, g8);
            acc = bw_dot_bf16x8_u4(qx, qw, acc);
        }
    } else {
        const uint32_t g8_ceil = (d.hidden + 7u) >> 3u;
        for (uint32_t g8 = tid; g8 < g8_ceil; g8 += 128u) {
            const uint32_t k0 = g8 << 3u;
            const uint4 qx = bw_load_bf16x8_tail_ldg(xr, k0, d.hidden);
            const uint4 qw = bw_load_bf16x8_tail_stream(wr, k0, d.hidden);
            acc = bw_dot_bf16x8_u4(qx, qw, acc);
        }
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

/* Wave S52 1-Wave (`<= 129` CTAs on 152-SM GB300) 256-Thread Zero-Reload Multi-Row (`M=1..=16`)
 * Fused BF16 Router GEMV + Top-K + Shared Gate + `tile_cap=8` MoE Route Planner (`plan8`),
 * featuring O(1) Warp-0 register-rank `M=1` fast path & `bar.sync 1, 128` 4-warp fallback planner. */
struct BlackwellRouterTopkSmem {
    float scores[512];
    int32_t pid[32];
    float pw[32];
};

struct BlackwellRouterPlan8Smem {
    uint16_t cnt[512];
    uint16_t off[512];
    uint16_t tbase[512];
    uint16_t sorted_slots[512];
    uint16_t toks[512];
    uint16_t route_e[512];
    uint16_t rank_in_e[512];
    uint32_t warp_cnt[4];
    uint32_t warp_tiles[4];
    uint32_t warp_bad[4];
};

union BlackwellRouterFusedSmem {
    BlackwellRouterTopkSmem topk[4];
    BlackwellRouterPlan8Smem plan;
};

struct BlackwellRouterPlan8Desc {
    const __nv_bfloat16* x;             /* [tokens, hidden] */
    const __nv_bfloat16* w_router;      /* [experts, hidden] */
    const __nv_bfloat16* w_shared_gate; /* nullable [hidden] */
    const float* bias;                  /* nullable [experts] */
    float* logits_scratch;              /* [tokens, 512] */
    uint32_t* counters;                 /* [1] zero-initialized, self-resetting */
    int32_t* out_ids;                   /* [tokens, top_k] */
    float* out_weights;                 /* [tokens, top_k] */
    __nv_bfloat16* out_shared_gate;     /* nullable [tokens] */
    BlackwellMoePlanHeader* plan_header;
    BlackwellMoePlanTile8* plan_tiles;
    uint32_t tokens;                    /* 1..=16 */
    uint32_t hidden;
    uint32_t experts;                   /* <= 512 */
    uint32_t top_k;                     /* <= 32 */
    uint32_t score_fn;                  /* 0=Softmax, 1=Sigmoid(+Bias), 2=SoftmaxSelected, 3=SigmoidEps, 4=SigmoidSelected */
    uint32_t norm_topk;
    uint32_t has_shared_gate;
    float route_scale;
};

template <int M>
__device__ __forceinline__ void bw_router_gemv_2rows_256(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wr,
    float* __restrict__ logits_scratch,
    __nv_bfloat16* __restrict__ sh_gate_out,
    float (&s_wsum)[2][16][4],
    uint32_t sg,
    uint32_t ltid,
    uint32_t lwarp,
    uint32_t lane,
    uint32_t row,
    bool row_ok,
    bool is_sg,
    uint32_t tokens,
    uint32_t hidden)
{
    float acc[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    if (row_ok) {
        const bool fast_aligned = ((hidden & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wr)) & 15ull) == 0ull;
        if (fast_aligned) {
            const uint32_t g8_total = hidden >> 3u;
            const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
            #pragma unroll 4
            for (uint32_t g8 = ltid; g8 < g8_total; g8 += 128u) {
                const uint4 qw = load_u4_l1_noalloc(wr4, g8);
                #pragma unroll
                for (int t = 0; t < M; ++t) {
                    if (static_cast<uint32_t>(t) < tokens) {
                        const uint4 qx = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * hidden) + g8);
                        acc[t] = bw_dot_bf16x8_u4(qx, qw, acc[t]);
                    }
                }
            }
        } else {
            const uint32_t g8_ceil = (hidden + 7u) >> 3u;
            for (uint32_t g8 = ltid; g8 < g8_ceil; g8 += 128u) {
                const uint32_t k0 = g8 << 3u;
                const uint4 qw = bw_load_bf16x8_tail_stream(wr, k0, hidden);
                #pragma unroll
                for (int t = 0; t < M; ++t) {
                    if (static_cast<uint32_t>(t) < tokens) {
                        const uint4 qx = bw_load_bf16x8_tail_ldg(x + static_cast<size_t>(t) * hidden, k0, hidden);
                        acc[t] = bw_dot_bf16x8_u4(qx, qw, acc[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            if (static_cast<uint32_t>(t) < tokens) {
                const float ws = bw_warp_sum_rn(acc[t]);
                if (lane == 0u) s_wsum[sg][t][lwarp] = ws;
            }
        }
    }
    __syncthreads();

    if (row_ok && ltid < tokens) {
        const float dot = (s_wsum[sg][ltid][0] + s_wsum[sg][ltid][1]) +
                          (s_wsum[sg][ltid][2] + s_wsum[sg][ltid][3]);
        if (is_sg) {
            if (sh_gate_out) sh_gate_out[ltid] = f32_to_bf16_rn_exact(dot);
        } else {
            __stcg(&logits_scratch[static_cast<size_t>(ltid) * 512u + row], dot);
        }
    }
    /* Every writing warp must fence its global stores BEFORE CTA barrier + atomic arrival! */
    __threadfence();
    __syncthreads();
}

/* Grid: [ceil((experts + has_shared_gate) / 2), 1, 1], Block: [256, 1, 1] */
__global__ __launch_bounds__(256, 1) void k_blackwell_bf16_router_topk_plan8(
    const __grid_constant__ BlackwellRouterPlan8Desc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[2][16][4];
    __shared__ uint32_t s_is_last;
    __shared__ uint32_t s_m1_any_bad;
    __shared__ BlackwellRouterFusedSmem sm;

    const uint32_t bid = blockIdx.x;
    const uint32_t n_rows = d.experts + d.has_shared_gate;
    const uint32_t r0 = bid * 2u;
    if (r0 >= n_rows || d.tokens == 0u || d.tokens > 16u || d.experts > 512u || d.top_k > 32u || (d.tokens * d.top_k) > 512u) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 7u;
    const uint32_t ltid = tid & 127u;
    const uint32_t lwarp = ltid >> 5u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row = r0 + sg;
    const bool row_ok = (row < n_rows);
    const bool is_sg = row_ok && (row == d.experts);
    const __nv_bfloat16* __restrict__ wr = !row_ok
        ? nullptr
        : (is_sg ? d.w_shared_gate : (d.w_router + static_cast<size_t>(row) * d.hidden));

    if (d.tokens == 1u)      bw_router_gemv_2rows_256<1>(d.x, wr, d.logits_scratch, d.out_shared_gate, s_wsum, sg, ltid, lwarp, lane, row, row_ok, is_sg, d.tokens, d.hidden);
    else if (d.tokens == 2u) bw_router_gemv_2rows_256<2>(d.x, wr, d.logits_scratch, d.out_shared_gate, s_wsum, sg, ltid, lwarp, lane, row, row_ok, is_sg, d.tokens, d.hidden);
    else if (d.tokens <= 4u) bw_router_gemv_2rows_256<4>(d.x, wr, d.logits_scratch, d.out_shared_gate, s_wsum, sg, ltid, lwarp, lane, row, row_ok, is_sg, d.tokens, d.hidden);
    else if (d.tokens <= 8u) bw_router_gemv_2rows_256<8>(d.x, wr, d.logits_scratch, d.out_shared_gate, s_wsum, sg, ltid, lwarp, lane, row, row_ok, is_sg, d.tokens, d.hidden);
    else                     bw_router_gemv_2rows_256<16>(d.x, wr, d.logits_scratch, d.out_shared_gate, s_wsum, sg, ltid, lwarp, lane, row, row_ok, is_sg, d.tokens, d.hidden);

    if (tid == 0u) {
        if (r0 < d.experts) {
            __threadfence();
            const uint32_t exp_ctas = (d.experts + 1u) >> 1u;
            const uint32_t prev = bw_atom_acq_rel_add_u32(&d.counters[0], 1u);
            const bool last = (prev + 1u == exp_ctas);
            if (last) atomicExch(&d.counters[0], 0u);
            s_is_last = last ? 1u : 0u;
        } else {
            s_is_last = 0u;
        }
    }
    __syncthreads();

    if (s_is_last == 0u) return;
    __threadfence();

    /* Warps 0..3 process tokens `tok = warp, warp + 4, ...` in parallel */
    if (warp < 4u) {
        BlackwellRouterTopkSmem& tk = sm.topk[warp];
        for (uint32_t tok = warp; tok < d.tokens; tok += 4u) {
            const float* __restrict__ tok_logits = d.logits_scratch + static_cast<size_t>(tok) * 512u;
            for (uint32_t e = lane; e < d.experts; e += 32u) {
                tk.scores[e] = __ldcg(tok_logits + e);
            }
            __syncwarp();

            if (d.score_fn == 0u) {
                float m = -INFINITY;
                for (uint32_t e = lane; e < d.experts; e += 32u) m = fmaxf(m, tk.scores[e]);
                m = warp_reduce_max(m);
                for (uint32_t e = lane; e < d.experts; e += 32u) tk.scores[e] = expf(tk.scores[e] - m);
                __syncwarp();
                float total = 0.0f;
                if (lane == 0u) {
                    #pragma unroll 8
                    for (uint32_t e = 0u; e < d.experts; ++e) total += tk.scores[e];
                }
                total = __shfl_sync(0xffffffffu, total, 0);
                const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
                for (uint32_t e = lane; e < d.experts; e += 32u) tk.scores[e] *= inv;
                __syncwarp();
            } else if (d.score_fn == 1u || d.score_fn == 3u) {
                for (uint32_t e = lane; e < d.experts; e += 32u) {
                    float p = 1.0f / (1.0f + expf(-tk.scores[e]));
                    tk.scores[e] = p + (d.bias ? d.bias[e] : 0.0f);
                }
                __syncwarp();
            }

            float last_v = 0.0f;
            int32_t last_i = -1;
            for (uint32_t r = 0u; r < d.top_k; ++r) {
                float best_v = -INFINITY;
                int32_t best_i = -1;
                for (uint32_t e = lane; e < d.experts; e += 32u) {
                    const float v = tk.scores[e];
                    if (v != v) continue;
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
                    tk.pid[r] = best_i;
                    float prob = (best_i >= 0) ? best_v : 0.0f;
                    if (best_i >= 0 && (d.score_fn == 1u || d.score_fn == 3u) && d.bias) {
                        prob -= d.bias[best_i];
                    }
                    tk.pw[r] = prob;
                }
                if (best_i < 0) {
                    if (lane == 0u) {
                        for (uint32_t s = r + 1u; s < d.top_k; ++s) {
                            tk.pid[s] = -1;
                            tk.pw[s] = 0.0f;
                        }
                    }
                    break;
                }
                last_v = best_v;
                last_i = best_i;
            }

            if (lane == 0u) {
                int32_t* row_ids = d.out_ids + static_cast<size_t>(tok) * d.top_k;
                float* row_w = d.out_weights + static_cast<size_t>(tok) * d.top_k;
                if (d.score_fn == 2u) {
                    const float first = tk.pw[0];
                    for (uint32_t r = 0u; r < d.top_k; ++r) tk.pw[r] = expf(tk.pw[r] - first);
                } else if (d.score_fn == 4u) {
                    for (uint32_t r = 0u; r < d.top_k; ++r) {
                        tk.pw[r] = (tk.pid[r] >= 0) ? (1.0f / (1.0f + expf(-tk.pw[r]))) : 0.0f;
                    }
                }
                float sum = 0.0f;
                for (uint32_t r = 0u; r < d.top_k; ++r) sum += tk.pw[r];
                float scale = 1.0f;
                if (d.score_fn == 3u) scale = 1.0f / (sum + 1e-20f);
                else if ((d.norm_topk != 0u || d.score_fn == 2u) && sum > 0.0f) scale = 1.0f / sum;
                for (uint32_t r = 0u; r < d.top_k; ++r) {
                    row_ids[r] = tk.pid[r];
                    row_w[r] = (tk.pw[r] * scale) * d.route_scale;
                }
            }
            __syncwarp();
        }
    }

    /* O(1) Warp-0 register-rank fast path for single-token decode (`tokens == 1 && top_k <= 32`) */
    if (d.tokens == 1u && d.top_k <= 32u) {
        __syncthreads();
        const int32_t my_id = (tid < d.top_k) ? sm.topk[0].pid[tid] : 0;
        const bool my_bad = (tid < d.top_k) && (my_id < 0 || static_cast<uint32_t>(my_id) >= d.experts);
        if (warp == 0u) {
            const uint32_t bad_mask = __ballot_sync(0xffffffffu, my_bad);
            if (lane == 0u) s_m1_any_bad = bad_mask;
            if (bad_mask == 0u) {
                uint32_t rank = 0u;
                for (uint32_t j = 0u; j < d.top_k; ++j) {
                    const int32_t other = __shfl_sync(0xffffffffu, my_id, static_cast<int>(j));
                    if (lane < d.top_k && other < my_id) rank += 1u;
                }
                if (lane < d.top_k) {
                    BlackwellMoePlanTile8 tile;
                    tile.expert = static_cast<uint16_t>(my_id);
                    tile.count = 1u;
                    tile.slots[0] = static_cast<uint16_t>(lane);
                    #pragma unroll
                    for (uint32_t j = 1u; j < 8u; ++j) tile.slots[j] = 0u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) tile.tokens[j] = 0u;
                    d.plan_tiles[rank] = tile;
                }
                if (lane == 0u) {
                    d.plan_header->num_tiles = d.top_k;
                    d.plan_header->invalid_routes = 0u;
                    d.plan_header->tile_cap = 8u;
                    d.plan_header->pad0 = 0u;
                }
            }
        }
        __syncthreads();
        if (s_m1_any_bad == 0u) return;
    } else {
        __syncthreads();
    }

    /* 4-warp (`tid < 128`, `bar.sync 1, 128`) deterministic `tile_cap=8` counting-sort planner */
    if (tid >= 128u) return;

    const uint32_t routes = d.tokens * d.top_k;
    for (uint32_t e = tid; e < d.experts; e += 128u) sm.plan.cnt[e] = 0u;
    bw_sync128();

    uint32_t total_bad = 0u;
    for (uint32_t base_r = 0u; base_r < routes; base_r += 128u) {
        const uint32_t r = base_r + tid;
        const bool active = r < routes;
        const int32_t raw = active ? d.out_ids[r] : 0;
        const bool bad = active && (raw < 0 || static_cast<uint32_t>(raw) >= d.experts);
        const bool ok = active && !bad;
        const uint32_t my_e = ok ? static_cast<uint32_t>(raw) : 0u;
        if (active) sm.plan.toks[r] = static_cast<uint16_t>(r / d.top_k);

        const uint32_t wbad = __ballot_sync(0xffffffffu, bad);
        if (lane == 0u) sm.plan.warp_bad[warp] = wbad;
        bw_sync128();

        const unsigned w_act = __ballot_sync(0xffffffffu, ok);
        const unsigned peers = ok ? __match_any_sync(w_act, static_cast<int>(my_e)) : 0u;
        const uint32_t rank_in_warp = ok ? static_cast<uint32_t>(__popc(peers & ((1u << lane) - 1u))) : 0u;
        const uint32_t count_in_warp = ok ? static_cast<uint32_t>(__popc(peers)) : 0u;
        const uint32_t leader = ok ? static_cast<uint32_t>(__ffs(peers) - 1) : 0u;
        uint32_t base_in_e = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (warp == w && ok && lane == leader) {
                base_in_e = static_cast<uint32_t>(sm.plan.cnt[my_e]);
                sm.plan.cnt[my_e] = static_cast<uint16_t>(base_in_e + count_in_warp);
            }
            bw_sync128();
        }
        if (ok) {
            base_in_e = __shfl_sync(w_act, base_in_e, static_cast<int>(leader));
            sm.plan.route_e[r] = static_cast<uint16_t>(my_e);
            sm.plan.rank_in_e[r] = static_cast<uint16_t>(base_in_e + rank_in_warp);
        }

        uint32_t chunk_bad = 0u, bad_before_warp = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const uint32_t bc = static_cast<uint32_t>(__popc(sm.plan.warp_bad[w]));
            if (w < warp) bad_before_warp += bc;
            chunk_bad += bc;
        }
        if (bad) {
            const uint32_t my_bad_rank = total_bad + bad_before_warp + static_cast<uint32_t>(__popc(wbad & ((1u << lane) - 1u)));
            sm.plan.route_e[r] = 0xffffu;
            sm.plan.rank_in_e[r] = static_cast<uint16_t>(my_bad_rank);
        }
        total_bad += chunk_bad;
        bw_sync128();
    }

    uint32_t running_route = 0u, running_tile = 0u;
    for (uint32_t base_e = 0u; base_e < d.experts; base_e += 128u) {
        const uint32_t e = base_e + tid;
        const uint32_t c = (e < d.experts) ? static_cast<uint32_t>(sm.plan.cnt[e]) : 0u;
        const uint32_t nt = (c + 7u) >> 3u;
        uint32_t inc_c = c, inc_t = nt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up_c = __shfl_up_sync(0xffffffffu, inc_c, off);
            const uint32_t up_t = __shfl_up_sync(0xffffffffu, inc_t, off);
            if (lane >= static_cast<uint32_t>(off)) { inc_c += up_c; inc_t += up_t; }
        }
        if (lane == 31u) { sm.plan.warp_cnt[warp] = inc_c; sm.plan.warp_tiles[warp] = inc_t; }
        bw_sync128();

        uint32_t w_pref_c = 0u, w_pref_t = 0u, chunk_c = 0u, chunk_t = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const uint32_t wc = sm.plan.warp_cnt[w], wt = sm.plan.warp_tiles[w];
            if (w < warp) { w_pref_c += wc; w_pref_t += wt; }
            chunk_c += wc; chunk_t += wt;
        }
        if (e < d.experts) {
            sm.plan.off[e] = static_cast<uint16_t>(running_route + w_pref_c + inc_c - c);
            sm.plan.tbase[e] = static_cast<uint16_t>(running_tile + w_pref_t + inc_t - nt);
        }
        running_route += chunk_c;
        running_tile += chunk_t;
        bw_sync128();
    }

    for (uint32_t r = tid; r < routes; r += 128u) {
        const uint16_t e = sm.plan.route_e[r];
        const uint32_t rank = static_cast<uint32_t>(sm.plan.rank_in_e[r]);
        if (e == 0xffffu) sm.plan.sorted_slots[running_route + rank] = static_cast<uint16_t>(r);
        else sm.plan.sorted_slots[static_cast<uint32_t>(sm.plan.off[e]) + rank] = static_cast<uint16_t>(r);
    }
    bw_sync128();

    for (uint32_t e = tid; e < d.experts; e += 128u) {
        const uint32_t c = static_cast<uint32_t>(sm.plan.cnt[e]);
        if (c == 0u) continue;
        const uint32_t rbase = static_cast<uint32_t>(sm.plan.off[e]);
        const uint32_t tbase = static_cast<uint32_t>(sm.plan.tbase[e]);
        const uint32_t nt = (c + 7u) >> 3u;
        for (uint32_t t = 0u; t < nt; ++t) {
            BlackwellMoePlanTile8 tile;
            tile.expert = static_cast<uint16_t>(e);
            const uint32_t start = t * 8u;
            const uint32_t cnt = (c - start < 8u) ? (c - start) : 8u;
            tile.count = static_cast<uint16_t>(cnt);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint16_t slot = (j < cnt) ? sm.plan.sorted_slots[rbase + start + j] : 0u;
                tile.slots[j] = slot;
                tile.tokens[j] = (j < cnt) ? sm.plan.toks[slot] : 0u;
            }
            d.plan_tiles[tbase + t] = tile;
        }
    }

    const uint32_t bad_tiles = (total_bad + 7u) >> 3u;
    for (uint32_t bt = tid; bt < bad_tiles; bt += 128u) {
        BlackwellMoePlanTile8 tile;
        tile.expert = 0xffffu;
        const uint32_t start = bt * 8u;
        const uint32_t cnt = (total_bad - start < 8u) ? (total_bad - start) : 8u;
        tile.count = static_cast<uint16_t>(cnt);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t slot = (j < cnt) ? sm.plan.sorted_slots[running_route + start + j] : 0u;
            tile.slots[j] = slot;
            tile.tokens[j] = (j < cnt) ? sm.plan.toks[slot] : 0u;
        }
        d.plan_tiles[running_tile + bt] = tile;
    }

    if (tid == 0u) {
        d.plan_header->num_tiles = running_tile + bad_tiles;
        d.plan_header->invalid_routes = total_bad;
        d.plan_header->tile_cap = 8u;
        d.plan_header->pad0 = 0u;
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
    const __nv_bfloat16* wr = (is_down ? d.w_down : d.w_inj) + static_cast<size_t>(local_row) * d.k;
    const __nv_bfloat16* xr = d.hn + static_cast<size_t>(r) * d.k;
    const bool fast_aligned = ((d.k & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(wr) | reinterpret_cast<uintptr_t>(xr)) & 15ull) == 0ull;

    float acc = 0.0f;
    if (fast_aligned) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        const uint4* xr4 = reinterpret_cast<const uint4*>(xr);
        const uint32_t g8_total = d.k >> 3u;
        #pragma unroll 4
        for (uint32_t g8 = tid; g8 < g8_total; g8 += 256u) {
            const uint4 qw = load_u4_l1_noalloc(wr4, g8);
            const uint4 qx = __ldg(xr4 + g8);
            acc = bw_dot_bf16x8_u4(qx, qw, acc);
        }
    } else {
        const uint32_t g8_ceil = (d.k + 7u) >> 3u;
        for (uint32_t g8 = tid; g8 < g8_ceil; g8 += 256u) {
            const uint32_t k0 = g8 << 3u;
            const uint4 qw = bw_load_bf16x8_tail_stream(wr, k0, d.k);
            const uint4 qx = bw_load_bf16x8_tail_ldg(xr, k0, d.k);
            acc = bw_dot_bf16x8_u4(qx, qw, acc);
        }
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

/* Wave S52 256-thread (8 channels/CTA, Block=256) & 128-thread (4 channels/CTA, Block=128)
 * Zero-Reload Multi-Row (`M=1..=16`) 128-Bit Streaming BF16 W_up + Exact mHC Sigmoid Stream Mix.
 * When `gridDim.y < d.rows` (e.g. `Grid = [ceil(dim/8), ceil(rows/16)], Block = 256`), streams
 * `W_up` ONCE across up to 16 token rows (`0-ULP M=1 == M=2..=16`, 0 spills). */
__global__ __launch_bounds__(256, 2) void k_blackwell_hc_up_mix_bf16(
    const __grid_constant__ BlackwellHcUpMixBf16Desc d)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps_per_cta = blockDim.x >> 5u;
    const uint32_t c = blockIdx.x * warps_per_cta + warp;
    const bool multi_row = (gridDim.y < d.rows);
    const uint32_t r_base = multi_row ? (blockIdx.y * 16u) : blockIdx.y;
    if (c >= d.dim || r_base >= d.rows) return;
    const uint32_t m_cnt = multi_row ? ((d.rows - r_base < 16u) ? (d.rows - r_base) : 16u) : 1u;

    if (d.rank == 256u && d.hc == 4u &&
        ((reinterpret_cast<uintptr_t>(d.low_act) | reinterpret_cast<uintptr_t>(d.w_up)) & 15ull) == 0ull) {
        /* Register-resident fast path: 32 lanes * 8 BF16 = 256 rank elements, 4 stream uint4
         * weight loads issued ONCE and reused across all `m = 0..m_cnt` rows (0 SMEM, 0 barriers!). */
        const size_t stride_u4 = static_cast<size_t>(d.dim) * 32ull;
        const uint4* w0p = reinterpret_cast<const uint4*>(d.w_up + static_cast<size_t>(c) * 256ull) + lane;
        const uint4 q0 = load_u4_l1_noalloc(w0p, 0ull * stride_u4);
        const uint4 q1 = load_u4_l1_noalloc(w0p, 1ull * stride_u4);
        const uint4 q2 = load_u4_l1_noalloc(w0p, 2ull * stride_u4);
        const uint4 q3 = load_u4_l1_noalloc(w0p, 3ull * stride_u4);

        for (uint32_t m = 0u; m < m_cnt; ++m) {
            const uint32_t r = r_base + m;
            const __nv_bfloat16* low_r = d.low_act + static_cast<size_t>(r) * 256ull;
            const size_t hn_base = static_cast<size_t>(r) * 4ull * d.dim + c;
            const uint4 qx = __ldg(reinterpret_cast<const uint4*>(low_r) + lane);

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
        }
        return;
    }

    const bool fast_aligned = ((d.rank & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d.low_act) | reinterpret_cast<uintptr_t>(d.w_up)) & 15ull) == 0ull;
    const uint32_t g8_ceil = (d.rank + 7u) >> 3u;
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const uint32_t r = r_base + m;
        const __nv_bfloat16* low_r = d.low_act + static_cast<size_t>(r) * d.rank;
        const size_t hn_base = static_cast<size_t>(r) * d.hc * d.dim + c;
        float sum = 0.0f;
        for (uint32_t g = 0u; g < d.hc; ++g) {
            const __nv_bfloat16* wr = d.w_up + (static_cast<size_t>(g) * d.dim + c) * d.rank;
            float acc = 0.0f;
            if (fast_aligned) {
                const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
                const uint4* xr4 = reinterpret_cast<const uint4*>(low_r);
                for (uint32_t g8 = lane; g8 < g8_ceil; g8 += 32u) {
                    const uint4 qx = __ldg(xr4 + g8);
                    const uint4 qw = load_u4_l1_noalloc(wr4, g8);
                    acc = bw_dot_bf16x8_u4(qx, qw, acc);
                }
            } else {
                for (uint32_t g8 = lane; g8 < g8_ceil; g8 += 32u) {
                    const uint32_t k0 = g8 << 3u;
                    const uint4 qx = bw_load_bf16x8_tail_ldg(low_r, k0, d.rank);
                    const uint4 qw = bw_load_bf16x8_tail_stream(wr, k0, d.rank);
                    acc = bw_dot_bf16x8_u4(qx, qw, acc);
                }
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
}

/* Wave S52 Standalone `hc_norm_bf16` + 2-Subgroup `hc_down_bot_2sg_bf16` +
 * Ping-Pong Zero-Barrier Fused `hc_norm_down_bot_bf16` (`[inject +] hc_norm + down + bottleneck [+ next_inj]`,
 * staging `K_TILE = 1024` in SMEM, `0-ULP M=1 == M=2..=16`, eliminating standalone `hc_norm` launches!). */
__device__ __forceinline__ float bw_block_sum_warps(float v, float* scratch, uint32_t warps) {
    v = warp_reduce_sum(v);
    if (warps == 1u) return v;
    if ((threadIdx.x & 31u) == 0u) scratch[threadIdx.x >> 5u] = v;
    __syncthreads();
    float acc = scratch[0];
    for (uint32_t w = 1u; w < warps; ++w) acc += scratch[w];
    __syncthreads();
    return acc;
}

struct BlackwellHcNormBf16Desc {
    __nv_bfloat16* h;          /* [rows, hc, dim] updated in-place when inject != 0 */
    const __nv_bfloat16* y;    /* nullable [rows, dim] branch output to inject */
    const __nv_bfloat16* z;    /* nullable [rows, hc] inject logits */
    const __nv_bfloat16* w;    /* [hc, dim] per-stream RMSNorm weights */
    __nv_bfloat16* hn_out;     /* [rows, hc, dim] normalized multi-stream state */
    uint32_t rows;
    uint32_t dim;
    uint32_t hc;
    uint32_t inject;
    float eps;
};

/* Grid: [hc, rows, 1], Block: [256, 1, 1] */
__global__ __launch_bounds__(256, 4) void k_blackwell_hc_norm_bf16(
    const __grid_constant__ BlackwellHcNormBf16Desc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t g = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (g >= d.hc || r >= d.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t dim = d.dim;
    const size_t base = (static_cast<size_t>(r) * d.hc + g) * dim;
    float inj = 0.0f;
    if (d.inject != 0u && d.z) {
        const float a = round_bf16_f32(bf16_to_f32_exact(d.z[static_cast<size_t>(r) * d.hc + g]) / static_cast<float>(d.hc));
        const float sig = round_bf16_f32(1.0f / (1.0f + expf(-a)));
        inj = round_bf16_f32(2.0f * sig);
    }

    const bool vec_ok = ((dim & 7u) == 0u) && ((dim >> 3u) <= 1024u) &&
        ((reinterpret_cast<uintptr_t>(d.h) | reinterpret_cast<uintptr_t>(d.w) |
          reinterpret_cast<uintptr_t>(d.hn_out) |
          ((d.inject != 0u && d.y) ? reinterpret_cast<uintptr_t>(d.y) : 0ull)) & 15ull) == 0ull;

    if (vec_ok) {
        const uint32_t nvec = dim >> 3u;
        __nv_bfloat16* hb = d.h + base;
        const __nv_bfloat16* yb = (d.inject != 0u && d.y) ? (d.y + static_cast<size_t>(r) * dim) : nullptr;
        const __nv_bfloat16* wb = d.w + static_cast<size_t>(g) * dim;
        __nv_bfloat16* ob = d.hn_out + base;
        uint4 cached[4];
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t v = tid + step * 256u;
            if (v < nvec) {
                uint4 hv = __ldg(reinterpret_cast<const uint4*>(hb) + v);
                if (yb) {
                    const uint4 yv = __ldg(reinterpret_cast<const uint4*>(yb) + v);
                    float hf[8], yf[8], uf[8];
                    unpack_bf16x8_u4(hv, hf);
                    unpack_bf16x8_u4(yv, yf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uf[i] = round_bf16_f32(hf[i] + round_bf16_f32(yf[i] * inj));
                        ss += uf[i] * uf[i];
                    }
                    hv = pack_bf16x8_u4(uf);
                    reinterpret_cast<uint4*>(hb)[v] = hv;
                } else {
                    float hf[8];
                    unpack_bf16x8_u4(hv, hf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) ss += hf[i] * hf[i];
                }
                cached[step] = hv;
            }
        }
        ss = bw_block_sum_warps(ss, s_red, 8u);
        const float inv = 1.0f / sqrtf(ss / static_cast<float>(dim) + d.eps);
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t v = tid + step * 256u;
            if (v < nvec) {
                float hf[8], wf[8], of[8];
                unpack_bf16x8_u4(cached[step], hf);
                unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(wb) + v), wf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) of[i] = round_bf16_f32(hf[i] * inv) * wf[i];
                reinterpret_cast<uint4*>(ob)[v] = pack_bf16x8_u4(of);
            }
        }
        return;
    }

    float ss = 0.0f;
    for (uint32_t c = tid; c < dim; c += 256u) {
        float hv = bf16_to_f32_exact(d.h[base + c]);
        if (d.inject != 0u && d.y) {
            const float prod = round_bf16_f32(bf16_to_f32_exact(d.y[static_cast<size_t>(r) * dim + c]) * inj);
            const __nv_bfloat16 upd = f32_to_bf16_rn_exact(hv + prod);
            d.h[base + c] = upd;
            hv = bf16_to_f32_exact(upd);
        }
        ss += hv * hv;
    }
    ss = bw_block_sum_warps(ss, s_red, 8u);
    const float inv = 1.0f / sqrtf(ss / static_cast<float>(dim) + d.eps);
    const __nv_bfloat16* wb = d.w + static_cast<size_t>(g) * dim;
    __nv_bfloat16* ob = d.hn_out + base;
    for (uint32_t c = tid; c < dim; c += 256u) {
        const float nrm = round_bf16_f32(bf16_to_f32_exact(d.h[base + c]) * inv);
        ob[c] = f32_to_bf16_rn_exact(nrm * bf16_to_f32_exact(wb[c]));
    }
}

/* 1-Wave 2-Subgroup (`2 x 4` warps, Grid = `[ceil((rank+n_inj)/2), ceil(rows/16)]`, Block = `256`)
 * Zero-Reload Multi-Row `hc_down_bot_2sg_bf16`, sharing the exact 0-ULP 4-warp reduction tree of
 * `k_blackwell_hc_norm_down_bot_bf16`! */
template <int M>
__device__ __forceinline__ void bw_hc_down_bot_2sg_run(
    const __nv_bfloat16* __restrict__ hn,
    const __nv_bfloat16* __restrict__ wr,
    __nv_bfloat16* __restrict__ low_act,
    __nv_bfloat16* __restrict__ next_inj,
    float (&s_wsum)[2][16][4],
    uint32_t sg,
    uint32_t ltid,
    uint32_t lwarp,
    uint32_t lane,
    bool row_ok,
    bool is_down,
    uint32_t row,
    uint32_t local_row,
    uint32_t r_base,
    uint32_t m_cnt,
    uint32_t k,
    uint32_t hc,
    uint32_t rank,
    uint32_t n_inj)
{
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (row_ok) {
        const bool fast_aligned = ((k & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(hn) | reinterpret_cast<uintptr_t>(wr)) & 15ull) == 0ull;
        if (fast_aligned) {
            const uint32_t g8_total = k >> 3u;
            const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
            #pragma unroll 4
            for (uint32_t g8 = ltid; g8 < g8_total; g8 += 128u) {
                const uint4 qw = load_u4_l1_noalloc(wr4, g8);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (static_cast<uint32_t>(m) < m_cnt) {
                        const uint4 qx = __ldg(reinterpret_cast<const uint4*>(hn + static_cast<size_t>(r_base + static_cast<uint32_t>(m)) * k) + g8);
                        acc[m] = bw_dot_bf16x8_u4(qx, qw, acc[m]);
                    }
                }
            }
        } else {
            const uint32_t g8_ceil = (k + 7u) >> 3u;
            for (uint32_t g8 = ltid; g8 < g8_ceil; g8 += 128u) {
                const uint32_t k0 = g8 << 3u;
                const uint4 qw = bw_load_bf16x8_tail_stream(wr, k0, k);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (static_cast<uint32_t>(m) < m_cnt) {
                        const uint4 qx = bw_load_bf16x8_tail_ldg(hn + static_cast<size_t>(r_base + static_cast<uint32_t>(m)) * k, k0, k);
                        acc[m] = bw_dot_bf16x8_u4(qx, qw, acc[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (static_cast<uint32_t>(m) < m_cnt) {
                const float ws = bw_warp_sum_rn(acc[m]);
                if (lane == 0u) s_wsum[sg][m][lwarp] = ws;
            }
        }
    }
    __syncthreads();

    if (row_ok && ltid < m_cnt) {
        const uint32_t r = r_base + ltid;
        const float dot = (s_wsum[sg][ltid][0] + s_wsum[sg][ltid][1]) +
                          (s_wsum[sg][ltid][2] + s_wsum[sg][ltid][3]);
        if (is_down) {
            const float lv = round_bf16_f32(dot);
            const float a  = round_bf16_f32(lv / static_cast<float>(hc));
            low_act[static_cast<size_t>(r) * rank + row] = f32_to_bf16_rn_exact(a / (1.0f + expf(-a)));
        } else if (next_inj) {
            next_inj[static_cast<size_t>(r) * n_inj + local_row] = f32_to_bf16_rn_exact(dot);
        }
    }
}

__global__ __launch_bounds__(256, 1) void k_blackwell_hc_down_bot_2sg_bf16(
    const __grid_constant__ BlackwellHcDownBotBf16Desc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[2][16][4];
    const uint32_t r_base = blockIdx.y * 16u;
    if (r_base >= d.rows) return;
    const uint32_t m_cnt = (d.rows - r_base < 16u) ? (d.rows - r_base) : 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 7u;
    const uint32_t ltid = tid & 127u;
    const uint32_t lwarp = ltid >> 5u;
    const uint32_t lane = ltid & 31u;
    const uint32_t row = blockIdx.x * 2u + sg;
    const bool row_ok = (row < d.rank + d.n_inj);
    const bool is_down = (row < d.rank);
    const uint32_t local_row = is_down ? row : (row - d.rank);
    const __nv_bfloat16* wr = !row_ok ? nullptr : ((is_down ? d.w_down : d.w_inj) + static_cast<size_t>(local_row) * d.k);

    if (m_cnt == 1u)      bw_hc_down_bot_2sg_run<1>(d.hn, wr, d.low_act, d.next_inj, s_wsum, sg, ltid, lwarp, lane, row_ok, is_down, row, local_row, r_base, m_cnt, d.k, d.hc, d.rank, d.n_inj);
    else if (m_cnt == 2u) bw_hc_down_bot_2sg_run<2>(d.hn, wr, d.low_act, d.next_inj, s_wsum, sg, ltid, lwarp, lane, row_ok, is_down, row, local_row, r_base, m_cnt, d.k, d.hc, d.rank, d.n_inj);
    else if (m_cnt <= 4u) bw_hc_down_bot_2sg_run<4>(d.hn, wr, d.low_act, d.next_inj, s_wsum, sg, ltid, lwarp, lane, row_ok, is_down, row, local_row, r_base, m_cnt, d.k, d.hc, d.rank, d.n_inj);
    else if (m_cnt <= 8u) bw_hc_down_bot_2sg_run<8>(d.hn, wr, d.low_act, d.next_inj, s_wsum, sg, ltid, lwarp, lane, row_ok, is_down, row, local_row, r_base, m_cnt, d.k, d.hc, d.rank, d.n_inj);
    else                  bw_hc_down_bot_2sg_run<16>(d.hn, wr, d.low_act, d.next_inj, s_wsum, sg, ltid, lwarp, lane, row_ok, is_down, row, local_row, r_base, m_cnt, d.k, d.hc, d.rank, d.n_inj);
}

struct BlackwellHcNormDownBotBf16Desc {
    const __nv_bfloat16* h_in;     /* [rows, hc, dim] input multi-stream state (read-only ping-pong!) */
    const __nv_bfloat16* y;        /* nullable [rows, dim] branch output to inject */
    const __nv_bfloat16* z;        /* nullable [rows, hc] inject gate logits */
    const __nv_bfloat16* w_norm;   /* [hc, dim] per-stream RMSNorm weights */
    const __nv_bfloat16* w_down;   /* [rank, hc * dim] */
    const __nv_bfloat16* w_inj;    /* nullable [n_inj, hc * dim] */
    __nv_bfloat16* h_out;          /* nullable [rows, hc, dim] ping-pong updated state when inject != 0 */
    __nv_bfloat16* hn_out;         /* [rows, hc, dim] normalized multi-stream state for hc_up_mix */
    __nv_bfloat16* low_act;        /* [rows, rank] */
    __nv_bfloat16* next_inj;       /* nullable [rows, n_inj] */
    uint32_t rows;                 /* 1..=16 */
    uint32_t dim;
    uint32_t hc;                   /* 1..=8 */
    uint32_t k;                    /* hc * dim */
    uint32_t rank;
    uint32_t n_inj;
    uint32_t inject;
    float eps;
};

template <int M>
__device__ __forceinline__ void bw_hc_norm_down_bot_body(
    const BlackwellHcNormDownBotBf16Desc& d,
    uint4 (&s_hn)[16][128],
    float (&s_inv)[16][8],
    float (&s_inj)[16][8],
    float (&s_wsum)[2][16][4],
    float (&s_red)[8])
{
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 7u;
    const uint32_t ltid = tid & 127u;
    const uint32_t lwarp = ltid >> 5u;
    const uint32_t lane = ltid & 31u;
    const uint32_t dim = d.dim;
    const uint32_t hc = d.hc;
    const uint32_t total_rg = d.rows * hc;
    const bool vec_ok = ((dim & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d.h_in) | reinterpret_cast<uintptr_t>(d.w_norm) |
          reinterpret_cast<uintptr_t>(d.hn_out) | (d.h_out ? reinterpret_cast<uintptr_t>(d.h_out) : 0ull) |
          ((d.inject != 0u && d.y) ? reinterpret_cast<uintptr_t>(d.y) : 0ull)) & 15ull) == 0ull;

    /* Step 1: Exact 256-thread RMSNorm across L2-hot `h_in` (& `y`), while owner CTA
     * `((rg % gridDim.x) == blockIdx.x)` writes ping-pong `h_out` and `hn_out` ONCE (zero grid sync!). */
    for (uint32_t rg = 0u; rg < total_rg; ++rg) {
        const uint32_t r = rg / hc;
        const uint32_t g = rg - r * hc;
        float inj = 0.0f;
        if (d.inject != 0u && d.z) {
            const float a = round_bf16_f32(bf16_to_f32_exact(d.z[static_cast<size_t>(r) * hc + g]) / static_cast<float>(hc));
            const float sig = round_bf16_f32(1.0f / (1.0f + expf(-a)));
            inj = round_bf16_f32(2.0f * sig);
        }
        if (tid == 0u) s_inj[r][g] = inj;

        const bool write_rg = ((rg % gridDim.x) == blockIdx.x);
        const bool write_h = write_rg && (d.h_out != nullptr);
        const size_t base = static_cast<size_t>(rg) * dim;
        const __nv_bfloat16* hb_in = d.h_in + base;
        __nv_bfloat16* hb_out = d.h_out ? (d.h_out + base) : nullptr;
        __nv_bfloat16* ob = d.hn_out + base;
        const __nv_bfloat16* wb = d.w_norm + static_cast<size_t>(g) * dim;
        const __nv_bfloat16* yb = (d.inject != 0u && d.y) ? (d.y + static_cast<size_t>(r) * dim) : nullptr;

        if (vec_ok && (dim >> 3u) <= 1024u) {
            const uint32_t nvec = dim >> 3u;
            uint4 cached[4];
            float ss = 0.0f;
            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t v = tid + step * 256u;
                if (v < nvec) {
                    uint4 hv = __ldg(reinterpret_cast<const uint4*>(hb_in) + v);
                    if (yb) {
                        const uint4 yv = __ldg(reinterpret_cast<const uint4*>(yb) + v);
                        float hf[8], yf[8], uf[8];
                        unpack_bf16x8_u4(hv, hf);
                        unpack_bf16x8_u4(yv, yf);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            uf[i] = round_bf16_f32(hf[i] + round_bf16_f32(yf[i] * inj));
                            ss += uf[i] * uf[i];
                        }
                        hv = pack_bf16x8_u4(uf);
                    } else {
                        float hf[8];
                        unpack_bf16x8_u4(hv, hf);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) ss += hf[i] * hf[i];
                    }
                    if (write_h) reinterpret_cast<uint4*>(hb_out)[v] = hv;
                    cached[step] = hv;
                }
            }
            ss = bw_block_sum_warps(ss, s_red, 8u);
            const float inv = 1.0f / sqrtf(ss / static_cast<float>(dim) + d.eps);
            if (tid == 0u) s_inv[r][g] = inv;
            if (write_rg) {
                #pragma unroll
                for (uint32_t step = 0u; step < 4u; ++step) {
                    const uint32_t v = tid + step * 256u;
                    if (v < nvec) {
                        float hf[8], wf[8], of[8];
                        unpack_bf16x8_u4(cached[step], hf);
                        unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(wb) + v), wf);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            of[i] = round_bf16_f32(hf[i] * inv) * wf[i];
                        }
                        reinterpret_cast<uint4*>(ob)[v] = pack_bf16x8_u4(of);
                    }
                }
            }
        } else {
            float ss = 0.0f;
            for (uint32_t c = tid; c < dim; c += 256u) {
                float hv = bf16_to_f32_exact(__ldg(hb_in + c));
                if (yb) {
                    const float prod = round_bf16_f32(bf16_to_f32_exact(__ldg(yb + c)) * inj);
                    hv = round_bf16_f32(hv + prod);
                }
                if (write_h) hb_out[c] = f32_to_bf16_rn_exact(hv);
                ss += hv * hv;
            }
            ss = bw_block_sum_warps(ss, s_red, 8u);
            const float inv = 1.0f / sqrtf(ss / static_cast<float>(dim) + d.eps);
            if (tid == 0u) s_inv[r][g] = inv;
            if (write_rg) {
                for (uint32_t c = tid; c < dim; c += 256u) {
                    float hv = bf16_to_f32_exact(__ldg(hb_in + c));
                    if (yb) {
                        const float prod = round_bf16_f32(bf16_to_f32_exact(__ldg(yb + c)) * inj);
                        hv = round_bf16_f32(hv + prod);
                    }
                    const float nrm = round_bf16_f32(hv * inv);
                    ob[c] = f32_to_bf16_rn_exact(nrm * bf16_to_f32_exact(__ldg(wb + c)));
                }
            }
        }
    }
    __syncthreads();

    /* Step 2: Cooperatively stage `K_TILE = 1024` BF16s (`128` uint4s) of normalized `hn` in SMEM
     * and stream `w_down` / `w_inj` ONCE across `rows = 1..=16`! */
    const uint32_t row = blockIdx.x * 2u + sg;
    const bool row_ok = (row < d.rank + d.n_inj);
    const bool is_down = (row < d.rank);
    const uint32_t local_row = is_down ? row : (row - d.rank);
    const __nv_bfloat16* __restrict__ wr = !row_ok
        ? nullptr
        : ((is_down ? d.w_down : d.w_inj) + static_cast<size_t>(local_row) * d.k);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (uint32_t k_base = 0u; k_base < d.k; k_base += 1024u) {
        const uint32_t rem_k = d.k - k_base;
        const uint32_t tile_g8 = (rem_k >= 1024u) ? 128u : ((rem_k + 7u) >> 3u);
        const uint32_t k_col = k_base + (ltid << 3u);

        if (vec_ok) {
            const uint32_t g = k_col / dim;
            const uint32_t c = k_col - g * dim;
            float wf[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (ltid < tile_g8) {
                unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(d.w_norm + static_cast<size_t>(g) * dim + c)), wf);
            }
            for (uint32_t m = sg; m < static_cast<uint32_t>(M); m += 2u) {
                if (m < d.rows && ltid < tile_g8) {
                    float hf[8], of[8];
                    unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(d.h_in + (static_cast<size_t>(m) * hc + g) * dim + c)), hf);
                    if (d.inject != 0u && d.y) {
                        const float inj = s_inj[m][g];
                        float yf[8];
                        unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(d.y + static_cast<size_t>(m) * dim + c)), yf);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) hf[i] = round_bf16_f32(hf[i] + round_bf16_f32(yf[i] * inj));
                    }
                    const float inv = s_inv[m][g];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) of[i] = round_bf16_f32(hf[i] * inv) * wf[i];
                    s_hn[m][ltid] = pack_bf16x8_u4(of);
                } else {
                    s_hn[m][ltid] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (uint32_t m = sg; m < static_cast<uint32_t>(M); m += 2u) {
                if (m < d.rows && ltid < tile_g8) {
                    float of[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t kc = k_col + j;
                        if (kc < d.k) {
                            const uint32_t g = kc / dim;
                            const uint32_t c = kc - g * dim;
                            float hv = bf16_to_f32_exact(__ldg(d.h_in + (static_cast<size_t>(m) * hc + g) * dim + c));
                            if (d.inject != 0u && d.y) {
                                const float prod = round_bf16_f32(bf16_to_f32_exact(__ldg(d.y + static_cast<size_t>(m) * dim + c)) * s_inj[m][g]);
                                hv = round_bf16_f32(hv + prod);
                            }
                            const float nrm = round_bf16_f32(hv * s_inv[m][g]);
                            of[j] = nrm * bf16_to_f32_exact(__ldg(d.w_norm + static_cast<size_t>(g) * dim + c));
                        }
                    }
                    s_hn[m][ltid] = pack_bf16x8_u4(of);
                } else {
                    s_hn[m][ltid] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        if (row_ok && ltid < tile_g8) {
            const uint4 qw = bw_load_bf16x8_tail_stream(wr, k_col, d.k);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (static_cast<uint32_t>(m) < d.rows) {
                    acc[m] = bw_dot_bf16x8_u4(s_hn[m][ltid], qw, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (static_cast<uint32_t>(m) < d.rows) {
                const float ws = bw_warp_sum_rn(acc[m]);
                if (lane == 0u) s_wsum[sg][m][lwarp] = ws;
            }
        }
    }
    __syncthreads();

    if (row_ok && ltid < d.rows) {
        const float dot = (s_wsum[sg][ltid][0] + s_wsum[sg][ltid][1]) +
                          (s_wsum[sg][ltid][2] + s_wsum[sg][ltid][3]);
        if (is_down) {
            const float lv = round_bf16_f32(dot);
            const float a  = round_bf16_f32(lv / static_cast<float>(hc));
            d.low_act[static_cast<size_t>(ltid) * d.rank + row] = f32_to_bf16_rn_exact(a / (1.0f + expf(-a)));
        } else if (d.next_inj) {
            d.next_inj[static_cast<size_t>(ltid) * d.n_inj + local_row] = f32_to_bf16_rn_exact(dot);
        }
    }
}

/* Grid: [ceil((rank + n_inj) / 2), 1, 1], Block: [256, 1, 1] */
__global__ __launch_bounds__(256, 1) void k_blackwell_hc_norm_down_bot_bf16(
    const __grid_constant__ BlackwellHcNormDownBotBf16Desc d)
{
    BE_PDL_ENTRY();
    __shared__ uint4 s_hn[16][128];
    __shared__ float s_inv[16][8];
    __shared__ float s_inj[16][8];
    __shared__ float s_wsum[2][16][4];
    __shared__ float s_red[8];

    if (d.rows == 0u || d.rows > 16u || d.hc == 0u || d.hc > 8u) return;
    if (d.rows == 1u)      bw_hc_norm_down_bot_body<1>(d, s_hn, s_inv, s_inj, s_wsum, s_red);
    else if (d.rows == 2u) bw_hc_norm_down_bot_body<2>(d, s_hn, s_inv, s_inj, s_wsum, s_red);
    else if (d.rows <= 4u) bw_hc_norm_down_bot_body<4>(d, s_hn, s_inv, s_inj, s_wsum, s_red);
    else if (d.rows <= 8u) bw_hc_norm_down_bot_body<8>(d, s_hn, s_inv, s_inj, s_wsum, s_red);
    else                   bw_hc_norm_down_bot_body<16>(d, s_hn, s_inv, s_inj, s_wsum, s_red);
}

/* Wave S52 1-Launch 256-Thread 128-Bit `uint4` Vectorized Prefill Stream Mix (+ odd-dim fallback):
 * `out[r, c] = round_bf16(sum_{g=0..hc-1} round_bf16(hn[r, g, c] * round_bf16(sigmoid(mix[r, g, c]))) / hc)` */
struct BlackwellHcStreamMixBf16Desc {
    const __nv_bfloat16* hn;   /* [rows, hc, dim] */
    const __nv_bfloat16* mix;  /* [rows, hc, dim] */
    __nv_bfloat16* out;        /* [rows, dim] */
    uint32_t rows;
    uint32_t dim;
    uint32_t hc;
};

__global__ __launch_bounds__(256, 4) void k_blackwell_hc_stream_mix_bf16(
    const __grid_constant__ BlackwellHcStreamMixBf16Desc d)
{
    BE_PDL_ENTRY();
    const bool vec_ok = ((d.dim & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d.hn) | reinterpret_cast<uintptr_t>(d.mix) |
          reinterpret_cast<uintptr_t>(d.out)) & 15ull) == 0ull;
    const float inv_hc = 1.0f / static_cast<float>(d.hc);

    if (vec_ok) {
        const uint32_t d_u4 = d.dim >> 3u;
        const uint64_t total_u4 = static_cast<uint64_t>(d.rows) * d_u4;
        const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
        if (gid >= total_u4) return;
        const uint32_t r = static_cast<uint32_t>(gid / d_u4);
        const uint32_t u4c = static_cast<uint32_t>(gid - static_cast<uint64_t>(r) * d_u4);
        const uint32_t c0 = u4c << 3u;

        float sum[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        if (d.hc == 4u) {
            const size_t b0 = (static_cast<size_t>(r) * 4ull) * d.dim + c0;
            const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(d.hn + b0));
            const uint4 y0 = __ldg(reinterpret_cast<const uint4*>(d.mix + b0));
            const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(d.hn + b0 + d.dim));
            const uint4 y1 = __ldg(reinterpret_cast<const uint4*>(d.mix + b0 + d.dim));
            const uint4 x2 = __ldg(reinterpret_cast<const uint4*>(d.hn + b0 + 2ull * d.dim));
            const uint4 y2 = __ldg(reinterpret_cast<const uint4*>(d.mix + b0 + 2ull * d.dim));
            const uint4 x3 = __ldg(reinterpret_cast<const uint4*>(d.hn + b0 + 3ull * d.dim));
            const uint4 y3 = __ldg(reinterpret_cast<const uint4*>(d.mix + b0 + 3ull * d.dim));
            const uint4 xs[4] = { x0, x1, x2, x3 };
            const uint4 ys[4] = { y0, y1, y2, y3 };
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                float xv[8], yv[8];
                unpack_bf16x8_u4(xs[g], xv);
                unpack_bf16x8_u4(ys[g], yv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float s = round_bf16_f32(1.0f / (1.0f + expf(-yv[j])));
                    sum[j] += round_bf16_f32(xv[j] * s);
                }
            }
        } else {
            for (uint32_t g = 0u; g < d.hc; ++g) {
                const size_t idx = (static_cast<size_t>(r) * d.hc + g) * d.dim + c0;
                float xv[8], yv[8];
                unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(d.hn + idx)), xv);
                unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(d.mix + idx)), yv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float s = round_bf16_f32(1.0f / (1.0f + expf(-yv[j])));
                    sum[j] += round_bf16_f32(xv[j] * s);
                }
            }
        }
        float out_f[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) out_f[j] = sum[j] * inv_hc;
        reinterpret_cast<uint4*>(d.out)[gid] = pack_bf16x8_u4(out_f);
        return;
    }

    const uint64_t total = static_cast<uint64_t>(d.rows) * d.dim;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
         idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ull) {
        const uint32_t r = static_cast<uint32_t>(idx / d.dim);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * d.dim);
        float sum = 0.0f;
        for (uint32_t g = 0u; g < d.hc; ++g) {
            const size_t off = (static_cast<size_t>(r) * d.hc + g) * d.dim + c;
            const float xv = bf16_to_f32_exact(__ldg(d.hn + off));
            const float yv = bf16_to_f32_exact(__ldg(d.mix + off));
            const float s = round_bf16_f32(1.0f / (1.0f + expf(-yv)));
            sum += round_bf16_f32(xv * s);
        }
        d.out[idx] = f32_to_bf16_rn_exact(sum * inv_hc);
    }
}

/* 256-Thread 8-Warp Prefill mHC Bottleneck + W_up + Sigmoid Stream Mix (`rank <= 256, rank % 8 == 0`):
 * Grid: [ceil(dim / 8), ceil(rows / 16), 1], Block: [256, 1, 1] */
__global__ __launch_bounds__(256, 2) void k_blackwell_hc_mix_prefill_bf16(
    const __grid_constant__ BlackwellHcUpMixBf16Desc d)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_low[16][256];
    __shared__ float s_sum[8][16];

    const uint32_t r0 = blockIdx.y * 16u;
    if (r0 >= d.rows || d.rank > 256u || (d.rank & 7u) != 0u) return;
    const uint32_t nr = (d.rows - r0 < 16u) ? (d.rows - r0) : 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c = blockIdx.x * 8u + warp;
    const bool valid_col = (c < d.dim);
    const float inv_hc = 1.0f / static_cast<float>(d.hc);

    const uint32_t total_s = nr * d.rank;
    for (uint32_t idx = tid; idx < total_s; idx += 256u) {
        const uint32_t j = idx / d.rank;
        const uint32_t kk = idx - j * d.rank;
        const float a = round_bf16_f32(bf16_to_f32_exact(d.low_act[static_cast<size_t>(r0 + j) * d.rank + kk]) * inv_hc);
        s_low[j][kk] = round_bf16_f32(a / (1.0f + expf(-a)));
    }
    if (lane < 16u) s_sum[warp][lane] = 0.0f;
    __syncthreads();

    if (!valid_col) return;

    const uint32_t kk = lane * 8u;
    const bool active_k = (kk < d.rank);
    for (uint32_t g = 0u; g < d.hc; ++g) {
        float wf0 = 0.0f, wf1 = 0.0f, wf2 = 0.0f, wf3 = 0.0f;
        float wf4 = 0.0f, wf5 = 0.0f, wf6 = 0.0f, wf7 = 0.0f;
        if (active_k) {
            float wf[8];
            unpack_bf16x8_u4(
                bw_load_bf16x8_tail_stream(d.w_up + (static_cast<size_t>(g) * d.dim + c) * d.rank, kk, d.rank),
                wf);
            wf0 = wf[0]; wf1 = wf[1]; wf2 = wf[2]; wf3 = wf[3];
            wf4 = wf[4]; wf5 = wf[5]; wf6 = wf[6]; wf7 = wf[7];
        }
        for (uint32_t j = 0u; j < nr; ++j) {
            float a0 = 0.0f;
            if (active_k) {
                const float4 sa = *reinterpret_cast<const float4*>(&s_low[j][kk]);
                const float4 sb = *reinterpret_cast<const float4*>(&s_low[j][kk + 4u]);
                a0 += wf0 * sa.x; a0 += wf1 * sa.y; a0 += wf2 * sa.z; a0 += wf3 * sa.w;
                a0 += wf4 * sb.x; a0 += wf5 * sb.y; a0 += wf6 * sb.z; a0 += wf7 * sb.w;
            }
            const float up = round_bf16_f32(bw_warp_sum_rn(a0));
            if (lane == 0u) {
                const float sig = round_bf16_f32(1.0f / (1.0f + expf(-up)));
                s_sum[warp][j] += round_bf16_f32(bf16_to_f32_exact(d.hn[(static_cast<size_t>(r0 + j) * d.hc + g) * d.dim + c]) * sig);
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t j = 0u; j < nr; ++j) {
            d.out[static_cast<size_t>(r0 + j) * d.dim + c] = f32_to_bf16_rn_exact(s_sum[warp][j] * inv_hc);
        }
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
    #pragma unroll 4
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

__host__ __device__ __forceinline__ uint32_t blackwell_sdpa_split_kv(uint32_t max_kv_len) {
    const uint32_t blks = (max_kv_len + 255u) >> 8u;
    return (blks < 1u) ? 1u : ((blks > 16u) ? 16u : blks);
}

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
        const float sc = __ldg(&fp8_scales[scale_base_grp + grp]);
        if constexpr (ELEMS == 8) {
            if (((reinterpret_cast<uintptr_t>(row + col0)) & 7ull) == 0ull) {
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(row + col0));
                dst[0] = fp8_e4m3_to_f32( q.x        & 0xffu) * sc;
                dst[1] = fp8_e4m3_to_f32((q.x >>  8) & 0xffu) * sc;
                dst[2] = fp8_e4m3_to_f32((q.x >> 16) & 0xffu) * sc;
                dst[3] = fp8_e4m3_to_f32((q.x >> 24) & 0xffu) * sc;
                dst[4] = fp8_e4m3_to_f32( q.y        & 0xffu) * sc;
                dst[5] = fp8_e4m3_to_f32((q.y >>  8) & 0xffu) * sc;
                dst[6] = fp8_e4m3_to_f32((q.y >> 16) & 0xffu) * sc;
                dst[7] = fp8_e4m3_to_f32((q.y >> 24) & 0xffu) * sc;
                return;
            }
        } else if constexpr (ELEMS == 4) {
            if (((reinterpret_cast<uintptr_t>(row + col0)) & 3ull) == 0ull) {
                const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(row + col0));
                dst[0] = fp8_e4m3_to_f32( w        & 0xffu) * sc;
                dst[1] = fp8_e4m3_to_f32((w >>  8) & 0xffu) * sc;
                dst[2] = fp8_e4m3_to_f32((w >> 16) & 0xffu) * sc;
                dst[3] = fp8_e4m3_to_f32((w >> 24) & 0xffu) * sc;
                return;
            }
        } else if constexpr (ELEMS == 2) {
            if (((reinterpret_cast<uintptr_t>(row + col0)) & 1ull) == 0ull) {
                const uint16_t w = __ldg(reinterpret_cast<const uint16_t*>(row + col0));
                dst[0] = fp8_e4m3_to_f32( w       & 0xffu) * sc;
                dst[1] = fp8_e4m3_to_f32((w >> 8) & 0xffu) * sc;
                return;
            }
        }
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            dst[j] = fp8_e4m3_to_f32(__ldg(&row[col0 + static_cast<uint32_t>(j)])) * sc;
        }
    } else if constexpr (KvFmt == BW_KV_Q8_INT8) {
        const uint8_t* row = static_cast<const uint8_t*>(cache_base) + head_off + seq_off;
        const uint32_t grp = col0 >> 5u;
        const uint16_t hbits = (((reinterpret_cast<uintptr_t>(row + D)) & 1ull) == 0ull)
            ? __ldg(reinterpret_cast<const uint16_t*>(row + D) + grp)
            : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(&row[D + grp * 2u])) |
                                    (static_cast<uint32_t>(__ldg(&row[D + grp * 2u + 1u])) << 8u));
        const float sc = __half2float(__ushort_as_half(hbits));
        if constexpr (ELEMS == 8) {
            if (((reinterpret_cast<uintptr_t>(row + col0)) & 7ull) == 0ull) {
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(row + col0));
                dst[0] = static_cast<float>(static_cast<int8_t>( q.x        & 0xffu)) * sc;
                dst[1] = static_cast<float>(static_cast<int8_t>((q.x >>  8) & 0xffu)) * sc;
                dst[2] = static_cast<float>(static_cast<int8_t>((q.x >> 16) & 0xffu)) * sc;
                dst[3] = static_cast<float>(static_cast<int8_t>((q.x >> 24) & 0xffu)) * sc;
                dst[4] = static_cast<float>(static_cast<int8_t>( q.y        & 0xffu)) * sc;
                dst[5] = static_cast<float>(static_cast<int8_t>((q.y >>  8) & 0xffu)) * sc;
                dst[6] = static_cast<float>(static_cast<int8_t>((q.y >> 16) & 0xffu)) * sc;
                dst[7] = static_cast<float>(static_cast<int8_t>((q.y >> 24) & 0xffu)) * sc;
                return;
            }
        } else if constexpr (ELEMS == 4) {
            if (((reinterpret_cast<uintptr_t>(row + col0)) & 3ull) == 0ull) {
                const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(row + col0));
                dst[0] = static_cast<float>(static_cast<int8_t>( w        & 0xffu)) * sc;
                dst[1] = static_cast<float>(static_cast<int8_t>((w >>  8) & 0xffu)) * sc;
                dst[2] = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xffu)) * sc;
                dst[3] = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xffu)) * sc;
                return;
            }
        } else if constexpr (ELEMS == 2) {
            if (((reinterpret_cast<uintptr_t>(row + col0)) & 1ull) == 0ull) {
                const uint16_t w = __ldg(reinterpret_cast<const uint16_t*>(row + col0));
                dst[0] = static_cast<float>(static_cast<int8_t>( w       & 0xffu)) * sc;
                dst[1] = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xffu)) * sc;
                return;
            }
        }
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            dst[j] = static_cast<float>(static_cast<int8_t>(__ldg(&row[col0 + static_cast<uint32_t>(j)]))) * sc;
        }
    } else {
        const __nv_bfloat16* row = static_cast<const __nv_bfloat16*>(cache_base) + head_off + seq_off + col0;
        if constexpr (ELEMS == 8) {
            if (((reinterpret_cast<uintptr_t>(row)) & 15ull) == 0ull) {
                unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(row)), dst);
                return;
            }
        } else if constexpr (ELEMS == 4) {
            if (((reinterpret_cast<uintptr_t>(row)) & 7ull) == 0ull) {
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(row));
                dst[0] = __uint_as_float(q.x << 16);
                dst[1] = __uint_as_float(q.x & 0xffff0000u);
                dst[2] = __uint_as_float(q.y << 16);
                dst[3] = __uint_as_float(q.y & 0xffff0000u);
                return;
            }
        } else if constexpr (ELEMS == 2) {
            if (((reinterpret_cast<uintptr_t>(row)) & 3ull) == 0ull) {
                const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(row));
                dst[0] = __uint_as_float(w << 16);
                dst[1] = __uint_as_float(w & 0xffff0000u);
                return;
            }
        }
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            dst[j] = bf16_to_f32_exact(__ldg(&row[j]));
        }
    }
}

/* Wave S52 4-Key Online-Softmax Prefetch:
 * Hoists 4 vectorized `__ldg` K loads -> 4 dot scores -> 4 vectorized `__ldg` V loads ->
 * sequential `u = 0..3` online-softmax merge (`0-ULP` identical across all sequence lengths!). */
template <int KvFmt, int D>
__device__ __forceinline__ void bw_sdpa_chunk_online(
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
    uint32_t chunk_beg,
    uint32_t chunk_end,
    uint32_t lane,
    const float (&qv)[D / 32],
    float& m,
    float& sum,
    float (&o)[D / 32])
{
    constexpr int ELEMS = D / 32;
    const uint32_t gph = static_cast<uint32_t>(D >> 5);
    uint32_t t = chunk_beg;
    for (; t + 4u <= chunk_end; t += 4u) {
        float kv[4][ELEMS];
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint64_t s_grp = (static_cast<uint64_t>(t + u) * num_kv_heads + kv_h) * gph;
            bw_load_kv_vec<KvFmt, D>(k_cache, k_scale, k_head_off,
                                     static_cast<uint64_t>(t + u) * k_seq_stride, s_grp, lane, kv[u]);
        }
        float scores[4];
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) {
                dot = __fadd_rn(dot, __fmul_rn(qv[j], kv[u][j]));
            }
            scores[u] = bw_warp_sum_rn(dot);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint64_t s_grp = (static_cast<uint64_t>(t + u) * num_kv_heads + kv_h) * gph;
            bw_load_kv_vec<KvFmt, D>(v_cache, v_scale, v_head_off,
                                     static_cast<uint64_t>(t + u) * v_seq_stride, s_grp, lane, kv[u]);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const float score = scores[u];
            const float m_next = bw_max_prop_nan(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_next);
            const float weight = expf(score - m_next);
            m = m_next;
            sum = __fadd_rn(__fmul_rn(sum, alpha), weight);
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) {
                o[j] = __fadd_rn(__fmul_rn(o[j], alpha), __fmul_rn(weight, kv[u][j]));
            }
        }
    }
    for (; t < chunk_end; ++t) {
        const uint64_t s_grp = (static_cast<uint64_t>(t) * num_kv_heads + kv_h) * gph;
        float kv[ELEMS];
        bw_load_kv_vec<KvFmt, D>(k_cache, k_scale, k_head_off,
                                 static_cast<uint64_t>(t) * k_seq_stride, s_grp, lane, kv);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) dot = __fadd_rn(dot, __fmul_rn(qv[j], kv[j]));
        const float score = bw_warp_sum_rn(dot);
        const float m_next = bw_max_prop_nan(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_next);
        const float weight = expf(score - m_next);
        m = m_next;
        sum = __fadd_rn(__fmul_rn(sum, alpha), weight);

        bw_load_kv_vec<KvFmt, D>(v_cache, v_scale, v_head_off,
                                 static_cast<uint64_t>(t) * v_seq_stride, s_grp, lane, kv);
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            o[j] = __fadd_rn(__fmul_rn(o[j], alpha), __fmul_rn(weight, kv[j]));
        }
    }
}

/* Unified Split-KV 8-warp 256-key-block online LSE core shared by BOTH single-stream (q_len=1..=16)
 * and multi-lane batched QSA. When launched with `gridDim.z = blackwell_sdpa_split_kv(max_kv_len)`,
 * `active_splits = min(n_blks, 16)` depends EXCLUSIVELY on `kv_len` (never on `q_len` or `max_kv_len`),
 * and the last arriving split reduces `s = 0..active_splits-1` in strict ascending order via `__ldcg`,
 * saturating all 152 GB300 SMs while preserving `0-ULP` bit-identity across `q_len = 1..=16`! */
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
    uint32_t q_slot,
    uint32_t* split_counters,
    float* split_partials,
    __nv_bfloat16* out_head_ptr)
{
    constexpr uint32_t KW = 8u;
    constexpr uint32_t KEYS_PER_WARP = 32u;
    constexpr int ELEMS = D / 32;
    constexpr uint32_t MAX_SPLITS = 16u;

    __shared__ __align__(16) float sm_o[KW - 1u][D];
    __shared__ float sm_m[KW - 1u];
    __shared__ float sm_s[KW - 1u];
    __shared__ uint32_t sm_last;

    const uint32_t n_blks = (kv_len + 255u) >> 8u;
    const uint32_t sz = blockIdx.z;
    const uint32_t cap_splits = (split_counters != nullptr && split_partials != nullptr && gridDim.z > 1u)
        ? ((gridDim.z < MAX_SPLITS) ? gridDim.z : MAX_SPLITS)
        : 1u;
    const uint32_t active_splits = (n_blks == 0u)
        ? 1u
        : ((n_blks < cap_splits) ? n_blks : cap_splits);
    if (sz >= active_splits) return;

    const uint32_t lid = threadIdx.x;
    const uint32_t lane = lid & 31u;
    const uint32_t kw = lid >> 5u;
    const uint32_t col0 = lane * static_cast<uint32_t>(ELEMS);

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

    const uint32_t base_blks = n_blks / active_splits;
    const uint32_t rem_blks  = n_blks % active_splits;
    const uint32_t b_beg = sz * base_blks + (sz < rem_blks ? sz : rem_blks);
    const uint32_t b_end = b_beg + base_blks + (sz < rem_blks ? 1u : 0u);

    for (uint32_t bi = b_beg; bi < b_end; ++bi) {
        const uint32_t chunk_beg = bi * 256u + kw * KEYS_PER_WARP;
        const uint32_t chunk_end = (chunk_beg + KEYS_PER_WARP < kv_len) ? (chunk_beg + KEYS_PER_WARP) : kv_len;

        float m = -INFINITY;
        float sum = 0.0f;
        float o[ELEMS];
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) o[j] = 0.0f;

        bw_sdpa_chunk_online<KvFmt, D>(
            k_cache, v_cache, k_scale, v_scale,
            k_head_off, k_seq_stride, v_head_off, v_seq_stride,
            kv_h, num_kv_heads, chunk_beg, chunk_end, lane, qv, m, sum, o);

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
                if (ws != 0.0f || wm != wm) {
                    const float mn = bw_max_prop_nan(m, wm);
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
            if (sum != 0.0f || m != m) {
                if (sum_tot == 0.0f && m_tot == -INFINITY) {
                    m_tot = m;
                    sum_tot = sum;
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) o_tot[j] = o[j];
                } else {
                    const float mn = bw_max_prop_nan(m_tot, m);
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

    if (kw != 0u) return;

    if (active_splits > 1u) {
        constexpr uint64_t PART_STRIDE = static_cast<uint64_t>(D + 2);
        float* slot_parts = split_partials + static_cast<uint64_t>(q_slot) * MAX_SPLITS * PART_STRIDE;
        float* my_part = slot_parts + static_cast<uint64_t>(sz) * PART_STRIDE;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            __stcg(&my_part[2u + col0 + static_cast<uint32_t>(j)], o_tot[j]);
        }
        if (lane == 0u) {
            __stcg(&my_part[0], m_tot);
            __stcg(&my_part[1], sum_tot);
        }
        __syncwarp();
        __threadfence();
        if (lane == 0u) {
            const uint32_t prev = bw_atom_acq_rel_add_u32(&split_counters[q_slot], 1u);
            const bool last = (prev + 1u == active_splits);
            if (last) atomicExch(&split_counters[q_slot], 0u);
            sm_last = last ? 1u : 0u;
        }
        __syncwarp();
        if (sm_last == 0u) return;
        __threadfence();

        m_tot = -INFINITY;
        sum_tot = 0.0f;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) o_tot[j] = 0.0f;

        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float* sp = slot_parts + static_cast<uint64_t>(s) * PART_STRIDE;
            const float pm = __ldcg(&sp[0]);
            const float ps = __ldcg(&sp[1]);
            if (ps != 0.0f || pm != pm) {
                float po[ELEMS];
                #pragma unroll
                for (int j = 0; j < ELEMS; ++j) {
                    po[j] = __ldcg(&sp[2u + col0 + static_cast<uint32_t>(j)]);
                }
                if (sum_tot == 0.0f && m_tot == -INFINITY) {
                    m_tot = pm;
                    sum_tot = ps;
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) o_tot[j] = po[j];
                } else {
                    const float mn = bw_max_prop_nan(m_tot, pm);
                    const float sa = expf(__fadd_rn(m_tot, -mn));
                    const float sb = expf(__fadd_rn(pm, -mn));
                    m_tot = mn;
                    sum_tot = __fadd_rn(__fmul_rn(sum_tot, sa), __fmul_rn(ps, sb));
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) {
                        o_tot[j] = __fadd_rn(__fmul_rn(o_tot[j], sa), __fmul_rn(po[j], sb));
                    }
                }
            }
        }
    }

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
    uint32_t* split_counters = nullptr; /* optional [q_len * q_heads] zero-init scratch for Split-KV */
    float* split_partials = nullptr;    /* optional [q_len * q_heads * 16 * (D + 2)] scratch */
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
    const uint32_t q_slot = qi * d.q_heads + qh;

    const __nv_bfloat16* q_ptr = d.q_rot + (static_cast<size_t>(qi) * d.q_heads + qh) * D;
    const __nv_bfloat16* g_ptr = d.gate_buf
        ? (d.gate_buf + static_cast<size_t>(qi) * d.gate_token_stride + static_cast<size_t>(qh) * d.gate_head_stride + d.gate_head_offset)
        : nullptr;
    __nv_bfloat16* o_ptr = d.out + (static_cast<size_t>(qi) * d.q_heads + qh) * D;

    bw_sdpa_256key_8warp_core<KvFmt, D>(
        q_ptr, g_ptr, d.k_cache, d.v_cache, d.k_scale, d.v_scale,
        static_cast<uint64_t>(kvh) * d.k_head_stride, d.k_seq_stride,
        static_cast<uint64_t>(kvh) * d.v_head_stride, d.v_seq_stride,
        kvh, d.kv_heads, kv_len, d.scale, q_slot, d.split_counters, d.split_partials, o_ptr);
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
    uint32_t* split_counters = nullptr; /* optional [batch * q_heads] zero-init scratch for Split-KV */
    float* split_partials = nullptr;    /* optional [batch * q_heads * 16 * (D + 2)] scratch */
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
    const uint32_t q_slot = lane_idx * d.q_heads + qh;

    const __nv_bfloat16* q_ptr = d.q_rot + (static_cast<size_t>(lane_idx) * d.q_heads + qh) * D;
    const __nv_bfloat16* g_ptr = d.gate_buf
        ? (d.gate_buf + static_cast<size_t>(lane_idx) * d.gate_token_stride + static_cast<size_t>(qh) * d.gate_head_stride + d.gate_head_offset)
        : nullptr;
    __nv_bfloat16* o_ptr = d.out + (static_cast<size_t>(lane_idx) * d.q_heads + qh) * D;

    bw_sdpa_256key_8warp_core<KvFmt, D>(
        q_ptr, g_ptr, desc.k_cache, desc.v_cache, desc.k_scale, desc.v_scale,
        static_cast<uint64_t>(kvh) * desc.k_head_stride, desc.k_seq_stride,
        static_cast<uint64_t>(kvh) * desc.v_head_stride, desc.v_seq_stride,
        kvh, d.kv_heads, desc.kv_len, d.scale, q_slot, d.split_counters, d.split_partials, o_ptr);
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

__device__ __forceinline__ void bw_write_q8_row_from_smem(
    const float* s_vals, uint8_t* dst_row, uint32_t dim, uint32_t warp, uint32_t lane)
{
    const uint32_t groups = dim >> 5u;
    const bool aligned_u32 = ((reinterpret_cast<uintptr_t>(dst_row)) & 3ull) == 0ull;
    for (uint32_t g = warp; g < groups; g += 2u) {
        const uint32_t j = g * 32u + lane;
        const float v = s_vals[j];
        float a = fabsf(v);
        #pragma unroll
        for (uint32_t m = 16u; m != 0u; m >>= 1u) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, static_cast<int>(m)));
        }
        const bool finite = (__all_sync(0xffffffffu, isfinite(v)) != 0);
        uint16_t hbits = __half_as_ushort(__float2half_rn((a == 0.0f) ? 1.0f : __fdiv_rn(a, 127.0f)));
        if (a > 0.0f && hbits == 0u) hbits = 1u;
        const float scale = __half2float(__ushort_as_half(hbits));
        if (!finite || !isfinite(scale)) hbits = 0x7e00u;
        const float sc = __half2float(__ushort_as_half(hbits));
        const uint32_t qbyte = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
            isfinite(sc) ? fminf(fmaxf(rintf(__fdiv_rn(v, sc)), -127.0f), 127.0f) : 0.0f)));
        if (aligned_u32) {
            const uint32_t b0 = __shfl_sync(0xffffffffu, qbyte, static_cast<int>((lane & 7u) * 4u + 0u));
            const uint32_t b1 = __shfl_sync(0xffffffffu, qbyte, static_cast<int>((lane & 7u) * 4u + 1u));
            const uint32_t b2 = __shfl_sync(0xffffffffu, qbyte, static_cast<int>((lane & 7u) * 4u + 2u));
            const uint32_t b3 = __shfl_sync(0xffffffffu, qbyte, static_cast<int>((lane & 7u) * 4u + 3u));
            if (lane < 8u) {
                reinterpret_cast<uint32_t*>(dst_row)[g * 8u + lane] =
                    b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
        } else {
            dst_row[j] = static_cast<uint8_t>(qbyte);
        }
        if (lane == 0u) {
            dst_row[dim + g * 2u]      = static_cast<uint8_t>(hbits & 0xffu);
            dst_row[dim + g * 2u + 1u] = static_cast<uint8_t>(hbits >> 8u);
        }
    }
    const uint32_t used = dim + groups * 2u;
    const uint32_t padded = (used + 3u) & ~3u;
    if (warp == 0u) {
        for (uint32_t j = used + lane; j < padded; j += 32u) dst_row[j] = 0u;
    }
}

__global__ __launch_bounds__(64, 8) void k_blackwell_batch_rope_kv_write_q8(
    const __grid_constant__ BlackwellBatchRopeKvDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_warps[2];
    __shared__ float s_kv_tmp[512];
    const uint32_t lane_idx = blockIdx.y;
    if (lane_idx >= d.batch || d.head_dim > 512u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t wlane = tid & 31u;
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
        for (uint32_t j = tid; j < half_rot; j += 64u) {
            const uint32_t i1 = d.traditional ? (2u * j) : j;
            const uint32_t i2 = d.traditional ? (2u * j + 1u) : (j + half_rot);
            const float x1 = normed(xr, d.k_norm, i1, inv);
            const float x2 = normed(xr, d.k_norm, i2, inv);
            float s, c;
            be_sincosf_zerostack(pos * d.inv_freq[j], &s, &c);
            s_kv_tmp[i1] = round_bf16_f32(fmaf(x1, c, -__fmul_rn(x2, s)));
            s_kv_tmp[i2] = round_bf16_f32(fmaf(x1, s,  __fmul_rn(x2, c)));
        }
        for (uint32_t i = d.rotary_dim + tid; i < dim; i += 64u) {
            s_kv_tmp[i] = round_bf16_f32(normed(xr, d.k_norm, i, inv));
        }
        __syncthreads();
        uint8_t* k_dst = const_cast<uint8_t*>(static_cast<const uint8_t*>(desc.k_cache)) +
                         static_cast<size_t>(kh) * desc.k_head_stride +
                         static_cast<size_t>(desc.write_pos) * desc.k_seq_stride;
        bw_write_q8_row_from_smem(s_kv_tmp, k_dst, dim, warp, wlane);
        return;
    }

    const uint32_t vh = blockIdx.x - d.q_heads - d.kv_heads;
    if (vh >= d.kv_heads) return;
    const __nv_bfloat16* vr = d.v_in + (static_cast<size_t>(lane_idx) * d.kv_heads + vh) * dim;
    for (uint32_t i = tid; i < dim; i += 64u) s_kv_tmp[i] = bf16_to_f32_exact(vr[i]);
    __syncthreads();
    uint8_t* v_dst = const_cast<uint8_t*>(static_cast<const uint8_t*>(desc.v_cache)) +
                     static_cast<size_t>(vh) * desc.v_head_stride +
                     static_cast<size_t>(desc.write_pos) * desc.v_seq_stride;
    bw_write_q8_row_from_smem(s_kv_tmp, v_dst, dim, warp, wlane);
}

/* Wave S52 Vectorized 128-Bit Once-Per-Layer Q8 -> BF16 KV Pair Dequantization
 * (`[kv_heads, src_capacity, q8_row_bytes]` -> `[kv_heads, total_seq, head_dim]`).
 * Grid: [ceil(kv_heads * total_seq * (head_dim / 8) / 256), 2, 1], Block: [256, 1, 1] */
struct BlackwellDequantQ8KvPairDesc {
    const uint8_t* k_q8;
    const uint8_t* v_q8;
    __nv_bfloat16* k_bf16;
    __nv_bfloat16* v_bf16;
    uint32_t kv_heads;
    uint32_t total_seq;
    uint32_t src_capacity;
    uint32_t head_dim;
    uint32_t q8_row_bytes;
    uint32_t pad;
};

__global__ __launch_bounds__(256, 4) void k_blackwell_dequant_q8_kv_pair_bf16(
    const __grid_constant__ BlackwellDequantQ8KvPairDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t d_u4 = d.head_dim >> 3u;
    const uint64_t total_u4 = static_cast<uint64_t>(d.kv_heads) * d.total_seq * d_u4;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    if (gid >= total_u4 || blockIdx.y >= 2u) return;

    const uint32_t u4c = static_cast<uint32_t>(gid % d_u4);
    const uint64_t row_idx = gid / d_u4;
    const uint32_t kh = static_cast<uint32_t>(row_idx / d.total_seq);
    const uint32_t seq = static_cast<uint32_t>(row_idx - static_cast<uint64_t>(kh) * d.total_seq);
    const uint32_t kd8 = u4c << 3u;

    const uint8_t* src_base = (blockIdx.y == 0u) ? d.k_q8 : d.v_q8;
    __nv_bfloat16* dst_base = (blockIdx.y == 0u) ? d.k_bf16 : d.v_bf16;
    const uint8_t* row = src_base +
        (static_cast<uint64_t>(kh) * d.src_capacity + seq) * d.q8_row_bytes;

    const uint16_t sc_bits = (((reinterpret_cast<uintptr_t>(row + d.head_dim)) & 1ull) == 0ull)
        ? __ldg(reinterpret_cast<const uint16_t*>(row + d.head_dim) + (kd8 >> 5u))
        : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(&row[d.head_dim + (kd8 >> 5u) * 2u])) |
                                (static_cast<uint32_t>(__ldg(&row[d.head_dim + (kd8 >> 5u) * 2u + 1u])) << 8u));
    const float sc = __half2float(__ushort_as_half(sc_bits));

    float vf[8];
    if (((reinterpret_cast<uintptr_t>(row + kd8)) & 3ull) == 0ull) {
        const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(row + kd8));
        const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(row + kd8 + 4u));
        vf[0] = static_cast<float>(static_cast<int8_t>( w0        & 0xffu)) * sc;
        vf[1] = static_cast<float>(static_cast<int8_t>((w0 >>  8) & 0xffu)) * sc;
        vf[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xffu)) * sc;
        vf[3] = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xffu)) * sc;
        vf[4] = static_cast<float>(static_cast<int8_t>( w1        & 0xffu)) * sc;
        vf[5] = static_cast<float>(static_cast<int8_t>((w1 >>  8) & 0xffu)) * sc;
        vf[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xffu)) * sc;
        vf[7] = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xffu)) * sc;
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vf[j] = static_cast<float>(static_cast<int8_t>(__ldg(&row[kd8 + static_cast<uint32_t>(j)]))) * sc;
        }
    }
    reinterpret_cast<uint4*>(dst_base)[gid] = pack_bf16x8_u4(vf);
}

/* Wave S52 8-Warp Cooperative `ratio == 4` Q8 Sparse QSA Gather (`8 KiB` SMEM Burst Load + Fused Sigmoid Gate):
 * Grid: [kv_heads * ceil(gqa / 8), q_len, split_k], Block: [256, 1, 1] (8 warps).
 * All 8 warps cooperatively burst-load 4 K rows + 4 V rows (`8 KiB` `s_kv[2][4][D]` at `D=256`) per
 * selected `ratio == 4` KV block once from HBM3e/L2, then up to 8 GQA query warps compute exact F32
 * online softmax against SMEM and fuse self-resetting Split-K LSE reduction + BF16 sigmoid gating! */
struct BlackwellQsaQ8GatherDesc {
    const __nv_bfloat16* q_rot;    /* [q_len, q_heads, D] */
    const __nv_bfloat16* gate_buf; /* nullable */
    const uint8_t* k_q8;           /* [kv_heads, capacity, q8_row_bytes] */
    const uint8_t* v_q8;           /* [kv_heads, capacity, q8_row_bytes] */
    const int32_t* sel_blocks;     /* [q_len, (sel_per_kv ? kv_heads : 1), max_sel] ascending block IDs */
    const uint32_t* sel_counts;    /* nullable; if null, uses num_sel */
    uint32_t* split_counters;      /* nullable; [q_len * q_heads] zero-initialized scratch */
    float* split_partials;         /* nullable; [q_len * q_heads * 16 * (D + 2)] scratch */
    __nv_bfloat16* out;            /* [q_len, q_heads, D] */
    uint64_t kv_head_stride;
    uint32_t q8_row_bytes;
    uint32_t q_len;
    uint32_t kv_base;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t max_sel;
    uint32_t num_sel;
    uint32_t sel_per_kv;
    uint32_t gate_token_stride;
    uint32_t gate_head_stride;
    uint32_t gate_head_offset;
    float scale;
};

template <int D>
__global__ __launch_bounds__(256, 2) void k_blackwell_qsa_q8_gather_8w(
    const __grid_constant__ BlackwellQsaQ8GatherDesc d)
{
    BE_PDL_ENTRY();
    constexpr int ELEMS = D / 32;
    constexpr uint32_t MAX_SPLITS = 16u;

    /* 2 (K,V) x 4 (ratio==4 tokens) x D floats = exact 8 KiB SMEM burst buffer at D=256! */
    __shared__ __align__(16) float s_kv[2][4][D];
    __shared__ uint32_t sm_last[8];

    const uint32_t qi = blockIdx.y;
    if (qi >= d.q_len || d.kv_heads == 0u || d.q_heads == 0u) return;
    const uint32_t gqa = d.q_heads / d.kv_heads;
    const uint32_t gqa_tiles = (gqa + 7u) >> 3u;
    if (blockIdx.x >= d.kv_heads * gqa_tiles) return;

    const uint32_t kvh = blockIdx.x / gqa_tiles;
    const uint32_t gqa_sub = blockIdx.x - kvh * gqa_tiles;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = lane * static_cast<uint32_t>(ELEMS);

    const uint32_t local_q = gqa_sub * 8u + warp;
    const bool qh_valid = (local_q < gqa);
    const uint32_t qh = kvh * gqa + local_q;
    const uint32_t q_pos = d.kv_base + qi;

    const size_t sel_group = d.sel_per_kv ? (static_cast<size_t>(qi) * d.kv_heads + kvh) : static_cast<size_t>(qi);
    const int32_t* sel_row = d.sel_blocks + sel_group * d.max_sel;
    const uint32_t cnt_raw = d.sel_counts ? __ldg(&d.sel_counts[sel_group]) : d.num_sel;
    const uint32_t cnt = (cnt_raw < d.max_sel) ? cnt_raw : d.max_sel;

    const uint32_t sz = blockIdx.z;
    const uint32_t cap_splits = (d.split_counters != nullptr && d.split_partials != nullptr && gridDim.z > 1u)
        ? ((gridDim.z < MAX_SPLITS) ? gridDim.z : MAX_SPLITS)
        : 1u;
    const uint32_t active_splits = (cnt == 0u)
        ? 1u
        : ((cnt < cap_splits) ? cnt : cap_splits);
    if (sz >= active_splits) return;

    float qv[ELEMS];
    if (qh_valid) {
        const __nv_bfloat16* q_ptr = d.q_rot + (static_cast<size_t>(qi) * d.q_heads + qh) * D;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            qv[j] = __fmul_rn(bf16_to_f32_exact(q_ptr[col0 + static_cast<uint32_t>(j)]), d.scale);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) qv[j] = 0.0f;
    }

    float o_tot[ELEMS];
    float m_tot = -INFINITY;
    float sum_tot = 0.0f;
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) o_tot[j] = 0.0f;

    const uint32_t base_blks = cnt / active_splits;
    const uint32_t rem_blks  = cnt % active_splits;
    const uint32_t b_beg = sz * base_blks + (sz < rem_blks ? sz : rem_blks);
    const uint32_t b_end = b_beg + base_blks + (sz < rem_blks ? 1u : 0u);

    /* Cooperative burst-load coordinates: warps 0..3 load K[sub=0..3], warps 4..7 load V[sub=0..3] */
    const uint32_t ld_kv = warp >> 2u;   /* 0 = K, 1 = V */
    const uint32_t ld_sub = warp & 3u;   /* 0..3 within ratio==4 block */
    const void* ld_base = (ld_kv == 0u) ? static_cast<const void*>(d.k_q8) : static_cast<const void*>(d.v_q8);
    const uint64_t head_off = static_cast<uint64_t>(kvh) * d.kv_head_stride;

    for (uint32_t bi = b_beg; bi < b_end; ++bi) {
        const int32_t blk = __ldg(&sel_row[bi]);
        const uint32_t ld_tok = (blk >= 0) ? (static_cast<uint32_t>(blk) * 4u + ld_sub) : 0xffffffffu;
        float burst[ELEMS];
        if (blk >= 0 && ld_tok <= q_pos) {
            bw_load_kv_vec<BW_KV_Q8_INT8, D>(
                ld_base, nullptr, head_off,
                static_cast<uint64_t>(ld_tok) * d.q8_row_bytes, 0ull, lane, burst);
        } else {
            #pragma unroll
            for (int j = 0; j < ELEMS; ++j) burst[j] = 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            s_kv[ld_kv][ld_sub][col0 + static_cast<uint32_t>(j)] = burst[j];
        }
        __syncthreads();

        if (qh_valid && blk >= 0) {
            const uint32_t base_tok = static_cast<uint32_t>(blk) * 4u;
            float scores[4];
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < ELEMS; ++j) {
                    dot = __fadd_rn(dot, __fmul_rn(qv[j], s_kv[0][u][col0 + static_cast<uint32_t>(j)]));
                }
                scores[u] = bw_warp_sum_rn(dot);
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                if (base_tok + u <= q_pos) {
                    const float score = scores[u];
                    const float m_next = bw_max_prop_nan(m_tot, score);
                    const float alpha = (m_tot == -INFINITY) ? 0.0f : expf(m_tot - m_next);
                    const float weight = expf(score - m_next);
                    m_tot = m_next;
                    sum_tot = __fadd_rn(__fmul_rn(sum_tot, alpha), weight);
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) {
                        const float vv = s_kv[1][u][col0 + static_cast<uint32_t>(j)];
                        o_tot[j] = __fadd_rn(__fmul_rn(o_tot[j], alpha), __fmul_rn(weight, vv));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!qh_valid) return;

    if (active_splits > 1u) {
        const uint32_t q_slot = qi * d.q_heads + qh;
        constexpr uint64_t PART_STRIDE = static_cast<uint64_t>(D + 2);
        float* slot_parts = d.split_partials + static_cast<uint64_t>(q_slot) * MAX_SPLITS * PART_STRIDE;
        float* my_part = slot_parts + static_cast<uint64_t>(sz) * PART_STRIDE;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            __stcg(&my_part[2u + col0 + static_cast<uint32_t>(j)], o_tot[j]);
        }
        if (lane == 0u) {
            __stcg(&my_part[0], m_tot);
            __stcg(&my_part[1], sum_tot);
        }
        __syncwarp();
        __threadfence();
        if (lane == 0u) {
            const uint32_t prev = bw_atom_acq_rel_add_u32(&d.split_counters[q_slot], 1u);
            const bool last = (prev + 1u == active_splits);
            if (last) atomicExch(&d.split_counters[q_slot], 0u);
            sm_last[warp] = last ? 1u : 0u;
        }
        __syncwarp();
        if (sm_last[warp] == 0u) return;
        __threadfence();

        m_tot = -INFINITY;
        sum_tot = 0.0f;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) o_tot[j] = 0.0f;

        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float* sp = slot_parts + static_cast<uint64_t>(s) * PART_STRIDE;
            const float pm = __ldcg(&sp[0]);
            const float ps = __ldcg(&sp[1]);
            if (ps != 0.0f || pm != pm) {
                float po[ELEMS];
                #pragma unroll
                for (int j = 0; j < ELEMS; ++j) {
                    po[j] = __ldcg(&sp[2u + col0 + static_cast<uint32_t>(j)]);
                }
                if (sum_tot == 0.0f && m_tot == -INFINITY) {
                    m_tot = pm;
                    sum_tot = ps;
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) o_tot[j] = po[j];
                } else {
                    const float mn = bw_max_prop_nan(m_tot, pm);
                    const float sa = expf(__fadd_rn(m_tot, -mn));
                    const float sb = expf(__fadd_rn(pm, -mn));
                    m_tot = mn;
                    sum_tot = __fadd_rn(__fmul_rn(sum_tot, sa), __fmul_rn(ps, sb));
                    #pragma unroll
                    for (int j = 0; j < ELEMS; ++j) {
                        o_tot[j] = __fadd_rn(__fmul_rn(o_tot[j], sa), __fmul_rn(po[j], sb));
                    }
                }
            }
        }
    }

    __nv_bfloat16* o_ptr = d.out + (static_cast<size_t>(qi) * d.q_heads + qh) * D;
    const __nv_bfloat16* g_ptr = d.gate_buf
        ? (d.gate_buf + static_cast<size_t>(qi) * d.gate_token_stride +
           static_cast<size_t>(qh) * d.gate_head_stride + d.gate_head_offset)
        : nullptr;
    const bool zero_sum = (sum_tot == 0.0f);
    #pragma unroll
    for (int j = 0; j < ELEMS; ++j) {
        const float vf = zero_sum ? bw_quiet_nan() : (o_tot[j] / sum_tot);
        __nv_bfloat16 ot = f32_to_bf16_rn_exact(vf);
        if (g_ptr) {
            const float g = bf16_to_f32_exact(g_ptr[col0 + static_cast<uint32_t>(j)]);
            ot = f32_to_bf16_rn_exact(bf16_to_f32_exact(ot) / (1.0f + expf(-g)));
        }
        o_ptr[col0 + static_cast<uint32_t>(j)] = ot;
    }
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
    /* Optional runtime extensions (default-initialized so legacy callers remain binary/source-compatible) */
    const int32_t* d_start_pos = nullptr;
    uint32_t max_seq = 0u;
    uint32_t slot = 0u;
    uint32_t window = 0u;
    float softcap = 0.0f;
};

__global__ __launch_bounds__(32, 4) void k_blackwell_fp8_sdpa_splitk(
    const __grid_constant__ SplitKFp8SdpaDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads || sk >= d.split_k) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t max_seq_lim = (d.max_seq > 0u) ? d.max_seq : d.seq_len;
    const uint32_t raw_seq = d.d_start_pos ? (static_cast<uint32_t>(*d.d_start_pos) + 1u) : d.seq_len;
    const uint32_t eff_seq = (raw_seq < max_seq_lim) ? raw_seq : max_seq_lim;
    const uint32_t t0 = (d.window > 0u && eff_seq > d.window) ? (eff_seq - d.window) : 0u;
    const uint32_t span = eff_seq - t0;
    const uint32_t chunk = (span + d.split_k - 1u) / d.split_k;
    const uint32_t t_start = t0 + sk * chunk;
    const uint32_t t_end = (t_start + chunk < eff_seq) ? (t_start + chunk) : eff_seq;
    const uint32_t kvh = qh / (d.num_q_heads / d.num_kv_heads);
    const uint32_t gph = d.head_dim >> 5u;
    const float* qp = d.q + static_cast<size_t>(qh) * d.head_dim;
    const size_t slot_off = static_cast<size_t>(d.slot) * max_seq_lim;

    float m_max = -INFINITY, l_sum = 0.0f;
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (uint32_t t = t_start; t < t_end; t++) {
        const size_t kv_head = (slot_off + t) * d.num_kv_heads + kvh;
        const size_t kv_base = kv_head * d.head_dim;
        const size_t s_base = kv_head * gph;
        float dot = 0.0f;
        for (uint32_t g = 0u; g < gph; g++) {
            float kv = fp8_e4m3_to_f32(d.k_fp8[kv_base + g * 32u + lane]) * d.k_scale[s_base + g];
            dot = fmaf(qp[g * 32u + lane], kv, dot);
        }
        float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        if (d.softcap > 0.0f) score = d.softcap * tanhf(score / d.softcap);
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
    BE_PDL_TAIL();
}

struct SplitKReduceDesc {
    const float* partial_o;
    const float* partial_lse;
    float* out;
    uint32_t num_q_heads;
    uint32_t head_dim;
    uint32_t split_k;
    const float* gate = nullptr;
};

__global__ __launch_bounds__(32, 4) void k_blackwell_fp8_sdpa_reduce(
    const __grid_constant__ SplitKReduceDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads) {
        BE_PDL_TAIL();
        return;
    }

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
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; g++) {
            if (g < gph) acc[g] = fmaf(po[g * 32u + lane], scale, acc[g]);
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    const size_t q_off = static_cast<size_t>(qh) * d.head_dim;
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
    BE_PDL_TAIL();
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

/* ---- Wave S52 2-Phase L2-Resident BF16 Tensor-Core WY Chunked GDN Prefill ----
 * Splits Gated DeltaNet 16-token WY chunked prefill into:
 *   Phase 1 (`k_blackwell_gdn_chunk_prep_bf16`): Grid = [n_chunks, batches * value_heads]
 *     (up to 8,192 parallel CTAs @ 4K tokens!), Block = [128] (4 warps). Computes L2-normalized
 *     BF16 `(qh, kh)`, gates `(gl, beta, wdecay, keep)`, and all 4 warps compute `A` (warps 0,1)
 *     and `P` (warps 2,3) on Tensor Cores (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
 *     ONCE per `(bh, chunk)` into a 10.25 KiB L2-resident `BlackwellGdnChunkRecord`.
 *   Phase 2 (`k_blackwell_gdn_chunk_scan_bf16`): Grid = [ceil(value_dim / 32), batches * value_heads]
 *     (`[4, 32] = 128` CTAs <= 152 GB300 SMs = 1-wave!), Block = [256] (`__launch_bounds__(256, 1)`),
 *     2 x 4-warp subgroups of 16 value rows sharing 1 L2-resident `BlackwellGdnChunkRecord`, with
 *     all 4 warps per subgroup simultaneously running `S_0 q` & `S_0 k` via BF16 hi/lo split MMAs! */
struct __align__(16) BlackwellGdnChunkRecord {
    uint16_t qh[16][128];
    uint16_t kh[16][128];
    uint16_t ph[16][16];
    uint16_t pl[16][16];
    float at[16][16];
    float gl[16];
    float beta[16];
    float wdecay[16];
    float keep;
    uint32_t n_valid;
    uint32_t pad[14];
};
static_assert(sizeof(BlackwellGdnChunkRecord) == 10496u, "BlackwellGdnChunkRecord must be 10496 bytes");

struct BlackwellGdnWyDesc {
    const __nv_bfloat16* q;        /* [batches, tokens, key_heads, key_dim] */
    const __nv_bfloat16* k;        /* [batches, tokens, key_heads, key_dim] */
    const __nv_bfloat16* v;        /* [batches, tokens, value_heads, value_dim] */
    const __nv_bfloat16* a;        /* [batches, tokens, value_heads] */
    const __nv_bfloat16* b;        /* [batches, tokens, value_heads] */
    const float* a_log;            /* [value_heads] */
    const __nv_bfloat16* dt_bias;  /* [value_heads] */
    BlackwellGdnChunkRecord* records; /* [batches * value_heads, n_chunks] */
    const float* initial_state;    /* nullable [batches * value_heads * value_dim, key_dim] */
    float* state;                  /* [batches * value_heads * value_dim, key_dim] */
    __nv_bfloat16* y;              /* [batches, tokens, value_heads, value_dim] */
    uint32_t batches;
    uint32_t tokens;
    uint32_t key_heads;
    uint32_t value_heads;
    uint32_t key_dim;              /* <= 128 */
    uint32_t value_dim;            /* arbitrary, including odd dims e.g. 117 */
    uint32_t t_begin;
    uint32_t t_end;
    float q_scale;
    float k_scale;
    float norm_eps;
};

__device__ __forceinline__ void bw_mma_m16n8k16_bf16(
    float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b;
#endif
}

__device__ __forceinline__ void bw_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void bw_ldmatrix_x2(uint32_t (&b)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
#else
    (void)b; (void)p;
#endif
}

__device__ __forceinline__ void bw_ldmatrix_x2_trans(uint32_t (&b)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
#else
    (void)b; (void)p;
#endif
}

__device__ __forceinline__ uint32_t bw_gdn_bf16x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(x1), "f"(x0));
    return r;
#else
    return static_cast<uint32_t>(f32_to_bf16_bits_rn(x0)) |
           (static_cast<uint32_t>(f32_to_bf16_bits_rn(x1)) << 16u);
#endif
}

__device__ __forceinline__ void bw_gdn_split2(float x0, float x1, uint16_t* hi, uint16_t* lo, uint32_t i) {
    const uint32_t h = bw_gdn_bf16x2(x0, x1);
    const float h0 = __uint_as_float(h << 16u);
    const float h1 = __uint_as_float(h & 0xffff0000u);
    *reinterpret_cast<uint32_t*>(&hi[i]) = h;
    *reinterpret_cast<uint32_t*>(&lo[i]) = bw_gdn_bf16x2(__fadd_rn(x0, -h0), __fadd_rn(x1, -h1));
}

__device__ __forceinline__ void bw_gdn_mma3(
    float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
    const uint32_t (&bh)[2], const uint32_t (&bl)[2])
{
    bw_mma_m16n8k16_bf16(c, al, bh);
    bw_mma_m16n8k16_bf16(c, ah, bl);
    bw_mma_m16n8k16_bf16(c, ah, bh);
}

__device__ __forceinline__ void bw_gdn_load_a(
    uint32_t (&a)[4], const uint16_t* m, uint32_t ld, uint32_t r0, uint32_t k0, uint32_t lane)
{
    bw_ldmatrix_x4(a, &m[(r0 + (lane & 15u)) * ld + k0 + (lane >> 4u) * 8u]);
}

__device__ __forceinline__ void bw_gdn_load_bt(
    uint32_t (&b)[2], const uint16_t* m, uint32_t ld, uint32_t n0, uint32_t k0, uint32_t lane)
{
    bw_ldmatrix_x2(b, &m[(n0 + (lane & 7u)) * ld + k0 + ((lane >> 3u) & 1u) * 8u]);
}

__device__ __forceinline__ void bw_gdn_load_b(
    uint32_t (&b)[2], const uint16_t* m, uint32_t ld, uint32_t n0, uint32_t k0, uint32_t lane)
{
    bw_ldmatrix_x2_trans(b, &m[(k0 + (lane & 15u)) * ld + n0]);
}

__device__ __forceinline__ float bw_gdn_inv_norm(float sum_sq, float eps) {
    return rsqrtf(__fadd_rn(sum_sq, eps));
}

__device__ __forceinline__ float bw_gdn_normed_bf16(float x, float inv, float scale) {
    const float n = round_bf16_f32(__fmul_rn(x, inv));
    return round_bf16_f32(__fmul_rn(n, scale));
}

__device__ __forceinline__ void bw_gdn_gate_token(
    float a_raw, float b_raw, float dt_bias_h, float a_log_h, float& log_decay, float& beta)
{
    const float x = __fadd_rn(a_raw, dt_bias_h);
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    log_decay = __fmul_rn(-expf(a_log_h), sp);
    beta = 1.0f / (1.0f + expf(-b_raw));
}

/* Phase 1: Grid = [n_chunks, batches * value_heads, 1], Block = [128, 1, 1] */
__global__ __launch_bounds__(128, 4) void k_blackwell_gdn_chunk_prep_bf16(
    const __grid_constant__ BlackwellGdnWyDesc d)
{
    BE_PDL_ENTRY();
    constexpr uint32_t LD_KEYS = 136u;
    __shared__ __align__(16) uint16_t s_qh[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_kh[16u * LD_KEYS];

    const uint32_t n_chunks = (d.t_end > d.t_begin) ? ((d.t_end - d.t_begin + 15u) >> 4u) : 0u;
    const uint32_t c_idx = blockIdx.x;
    const uint32_t bh = blockIdx.y;
    if (c_idx >= n_chunks || bh >= d.batches * d.value_heads) return;

    const uint32_t c0 = d.t_begin + c_idx * 16u;
    const uint32_t n = (d.t_end - c0 < 16u) ? (d.t_end - c0) : 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t2 = (lane & 3u) * 2u;

    const uint32_t h = bh % d.value_heads;
    const uint32_t batch = bh / d.value_heads;
    const uint32_t khead = h / (d.value_heads / d.key_heads);
    const uint32_t dk = d.key_dim;
    const float dt_bias_h = bf16_to_f32_exact(d.dt_bias[h]);
    const float a_log_h = d.a_log[h];
    const bool vec2 = (dk == 128u) &&
        (((reinterpret_cast<uintptr_t>(d.q) | reinterpret_cast<uintptr_t>(d.k)) & 7ull) == 0ull);

    BlackwellGdnChunkRecord* __restrict__ rec = d.records + static_cast<size_t>(bh) * n_chunks + c_idx;

    #pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        const uint32_t i = warp + 4u * u;
        const bool live = (i < n);
        const uint64_t qi = ((static_cast<uint64_t>(batch) * d.tokens + c0 + i) * d.key_heads + khead) * dk + 4u * lane;
        float rq[4], rk[4];
        if (vec2) {
            if (live) {
                const uint2 q4 = __ldg(reinterpret_cast<const uint2*>(d.q + qi));
                const uint2 k4 = __ldg(reinterpret_cast<const uint2*>(d.k + qi));
                rq[0] = __uint_as_float(q4.x << 16u);
                rq[1] = __uint_as_float(q4.x & 0xffff0000u);
                rq[2] = __uint_as_float(q4.y << 16u);
                rq[3] = __uint_as_float(q4.y & 0xffff0000u);
                rk[0] = __uint_as_float(k4.x << 16u);
                rk[1] = __uint_as_float(k4.x & 0xffff0000u);
                rk[2] = __uint_as_float(k4.y << 16u);
                rk[3] = __uint_as_float(k4.y & 0xffff0000u);
            } else {
                rq[0] = rq[1] = rq[2] = rq[3] = 0.0f;
                rk[0] = rk[1] = rk[2] = rk[3] = 0.0f;
            }
        } else {
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const bool has = live && (4u * lane + s < dk);
                rq[s] = has ? bf16_to_f32_exact(d.q[qi + s]) : 0.0f;
                rk[s] = has ? bf16_to_f32_exact(d.k[qi + s]) : 0.0f;
            }
        }
        float qq = 0.0f, kq = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            qq = fmaf(rq[s], rq[s], qq);
            kq = fmaf(rk[s], rk[s], kq);
        }
        const float qinv = bw_gdn_inv_norm(bw_warp_sum_rn(qq), d.norm_eps);
        const float kinv = bw_gdn_inv_norm(bw_warp_sum_rn(kq), d.norm_eps);
        float qn[4], kn[4];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            qn[s] = bw_gdn_normed_bf16(rq[s], qinv, d.q_scale);
            kn[s] = bw_gdn_normed_bf16(rk[s], kinv, d.k_scale);
        }
        const uint32_t qp0 = bw_gdn_bf16x2(qn[0], qn[1]);
        const uint32_t qp1 = bw_gdn_bf16x2(qn[2], qn[3]);
        const uint32_t kp0 = bw_gdn_bf16x2(kn[0], kn[1]);
        const uint32_t kp1 = bw_gdn_bf16x2(kn[2], kn[3]);
        const uint32_t at_key = i * LD_KEYS + 4u * lane;
        *reinterpret_cast<uint2*>(&s_qh[at_key]) = make_uint2(qp0, qp1);
        *reinterpret_cast<uint2*>(&s_kh[at_key]) = make_uint2(kp0, kp1);
        *reinterpret_cast<uint2*>(&rec->qh[i][4u * lane]) = make_uint2(qp0, qp1);
        *reinterpret_cast<uint2*>(&rec->kh[i][4u * lane]) = make_uint2(kp0, kp1);
    }

    float lv = 0.0f, beta = 0.0f;
    if (lane < n) {
        const uint64_t gi = (static_cast<uint64_t>(batch) * d.tokens + c0 + lane) * d.value_heads + h;
        bw_gdn_gate_token(bf16_to_f32_exact(d.a[gi]), bf16_to_f32_exact(d.b[gi]),
                          dt_bias_h, a_log_h, lv, beta);
    }
    #pragma unroll
    for (uint32_t off = 1u; off < 16u; off <<= 1u) {
        const float before = __shfl_up_sync(0xffffffffu, lv, static_cast<int>(off));
        if (lane >= off) lv = __fadd_rn(before, lv);
    }
    const float l_last = __shfl_sync(0xffffffffu, lv, static_cast<int>(n - 1u));
    if (warp == 0u && lane < 16u) {
        rec->gl[lane] = expf(lv);
        rec->beta[lane] = beta;
        rec->wdecay[lane] = (lane < n) ? expf(__fadd_rn(l_last, -lv)) : 0.0f;
        if (lane == 0u) {
            rec->keep = expf(l_last);
            rec->n_valid = n;
        }
    }
    __syncthreads();

    const bool qk = (warp >= 2u);
    const uint32_t n0 = (warp & 1u) * 8u;
    const uint16_t* ah_src = qk ? s_qh : s_kh;
    float c_tile[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
        uint32_t ah[4], bkh[2];
        bw_gdn_load_a(ah, ah_src, LD_KEYS, 0u, k0, lane);
        bw_gdn_load_bt(bkh, s_kh, LD_KEYS, n0, k0, lane);
        bw_mma_m16n8k16_bf16(c_tile, ah, bkh);
    }

    const float l_lo = __shfl_sync(0xffffffffu, lv, static_cast<int>(g));
    const float l_hi = __shfl_sync(0xffffffffu, lv, static_cast<int>(g + 8u));
    const float b_lo = __shfl_sync(0xffffffffu, beta, static_cast<int>(g));
    const float b_hi = __shfl_sync(0xffffffffu, beta, static_cast<int>(g + 8u));
    const float l_j0 = __shfl_sync(0xffffffffu, lv, static_cast<int>(n0 + t2));
    const float l_j1 = __shfl_sync(0xffffffffu, lv, static_cast<int>(n0 + t2 + 1u));

    if (qk) {
        float out_p[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t i = g + 8u * (e >> 1u);
            const uint32_t j = n0 + t2 + (e & 1u);
            const float li = (e < 2u) ? l_lo : l_hi;
            const float lj = (e & 1u) ? l_j1 : l_j0;
            if (j < i && i < n) out_p[e] = __fmul_rn(c_tile[e], expf(__fadd_rn(li, -lj)));
            else if (j == i && i < n) out_p[e] = c_tile[e];
            else out_p[e] = 0.0f;
        }
        bw_gdn_split2(out_p[0], out_p[1], &rec->ph[g][0], &rec->pl[g][0], n0 + t2);
        bw_gdn_split2(out_p[2], out_p[3], &rec->ph[g + 8u][0], &rec->pl[g + 8u][0], n0 + t2);
    } else {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t i = g + 8u * (e >> 1u);
            const uint32_t j = n0 + t2 + (e & 1u);
            const float li = (e < 2u) ? l_lo : l_hi;
            const float lj = (e & 1u) ? l_j1 : l_j0;
            if (j < i && i < n) {
                const float bi = (e < 2u) ? b_lo : b_hi;
                rec->at[j][i] = __fmul_rn(__fmul_rn(bi, c_tile[e]), expf(__fadd_rn(li, -lj)));
            } else {
                rec->at[j][i] = 0.0f;
            }
        }
    }
}

union BlackwellGdnScanSubSmem {
    struct {
        uint16_t sh[16u * 136u];
        uint16_t sl[16u * 136u];
    } st;
    struct {
        uint16_t dh[16u * 24u];
        uint16_t dl[16u * 24u];
        uint16_t wh[16u * 24u];
        uint16_t wl[16u * 24u];
    } wy;
};

/* Phase 2: Grid = [ceil(value_dim / 32), batches * value_heads, 1], Block = [256, 1, 1] */
__global__ __launch_bounds__(256, 1) void k_blackwell_gdn_chunk_scan_bf16(
    const __grid_constant__ BlackwellGdnWyDesc d)
{
    BE_PDL_ENTRY();
    constexpr uint32_t LD_KEYS = 136u;
    constexpr uint32_t LD_TOK = 24u;

    __shared__ __align__(16) uint16_t s_qh[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_kh[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_ph[16u * LD_TOK];
    __shared__ __align__(16) uint16_t s_pl[16u * LD_TOK];
    __shared__ __align__(16) float s_at[16][20];
    __shared__ float s_gl[16];
    __shared__ float s_beta[16];
    __shared__ float s_wdecay[16];
    __shared__ float s_keep;
    __shared__ uint32_t s_n;
    __shared__ __align__(16) BlackwellGdnScanSubSmem su[2];
    __shared__ float s_vs[2][16][17];

    const uint32_t n_chunks = (d.t_end > d.t_begin) ? ((d.t_end - d.t_begin + 15u) >> 4u) : 0u;
    const uint32_t bh = blockIdx.y;
    const uint32_t d_cta = blockIdx.x * 32u;
    if (n_chunks == 0u || bh >= d.batches * d.value_heads || d_cta >= d.value_dim) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 7u;
    const uint32_t ltid = tid & 127u;
    const uint32_t lwarp = ltid >> 5u;
    const uint32_t lane = ltid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t2 = (lane & 3u) * 2u;

    const uint32_t h = bh % d.value_heads;
    const uint32_t batch = bh / d.value_heads;
    const uint32_t dk = d.key_dim;
    const uint32_t d0 = d_cta + sg * 16u;
    const uint32_t rows = (d0 < d.value_dim) ? ((d.value_dim - d0 < 16u) ? (d.value_dim - d0) : 16u) : 0u;
    const uint32_t first_row = bh * d.value_dim + d0;

    float st[4][4];
    {
        const float* from = ((d.initial_state != nullptr) ? d.initial_state : d.state) + static_cast<size_t>(first_row) * dk;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t r = g + 8u * (e >> 1u);
                const uint32_t c = 8u * (4u * lwarp + s) + t2 + (e & 1u);
                st[s][e] = (r < rows && c < dk) ? from[static_cast<size_t>(r) * dk + c] : 0.0f;
            }
        }
    }

    const BlackwellGdnChunkRecord* __restrict__ bh_recs = d.records + static_cast<size_t>(bh) * n_chunks;
    for (uint32_t c_idx = 0u; c_idx < n_chunks; ++c_idx) {
        const uint32_t c0 = d.t_begin + c_idx * 16u;
        const BlackwellGdnChunkRecord* __restrict__ rec = bh_recs + c_idx;

        {
            const uint32_t qr = tid >> 4u;
            const uint32_t qc8 = (tid & 15u) << 3u;
            *reinterpret_cast<uint4*>(&s_qh[qr * LD_KEYS + qc8]) =
                *reinterpret_cast<const uint4*>(&rec->qh[qr][qc8]);
            *reinterpret_cast<uint4*>(&s_kh[qr * LD_KEYS + qc8]) =
                *reinterpret_cast<const uint4*>(&rec->kh[qr][qc8]);
        }
        if (tid < 32u) {
            const uint32_t pr = tid >> 1u;
            const uint32_t pc8 = (tid & 1u) << 3u;
            *reinterpret_cast<uint4*>(&s_ph[pr * LD_TOK + pc8]) =
                *reinterpret_cast<const uint4*>(&rec->ph[pr][pc8]);
            *reinterpret_cast<uint4*>(&s_pl[pr * LD_TOK + pc8]) =
                *reinterpret_cast<const uint4*>(&rec->pl[pr][pc8]);
        } else if (tid < 96u) {
            const uint32_t ai = tid - 32u;
            const uint32_t ar = ai >> 2u;
            const uint32_t ac4 = (ai & 3u) << 2u;
            *reinterpret_cast<float4*>(&s_at[ar][ac4]) =
                *reinterpret_cast<const float4*>(&rec->at[ar][ac4]);
        } else if (tid < 112u) {
            const uint32_t si = tid - 96u;
            s_gl[si] = rec->gl[si];
            s_beta[si] = rec->beta[si];
            s_wdecay[si] = rec->wdecay[si];
            if (si == 0u) {
                s_keep = rec->keep;
                s_n = rec->n_valid;
            }
        }

        {
            const uint32_t n_lim = (d.t_end - c0 < 16u) ? (d.t_end - c0) : 16u;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t i = lwarp + 4u * u;
                if (lane < 16u) {
                    float vv = 0.0f;
                    if (i < n_lim && lane < rows) {
                        const uint64_t gi = (static_cast<uint64_t>(batch) * d.tokens + c0 + i) * d.value_heads + h;
                        vv = bf16_to_f32_exact(d.v[gi * d.value_dim + d0 + lane]);
                    }
                    s_vs[sg][i][lane] = vv;
                }
            }
            if (rows > 0u) {
                uint16_t* sh = su[sg].st.sh;
                uint16_t* sl = su[sg].st.sl;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t c = 8u * (4u * lwarp + s) + t2;
                    bw_gdn_split2(st[s][0], st[s][1], sh, sl, g * LD_KEYS + c);
                    bw_gdn_split2(st[s][2], st[s][3], sh, sl, (g + 8u) * LD_KEYS + c);
                }
            }
        }
        __syncthreads();

        float base[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (rows > 0u) {
            const uint16_t* sh = su[sg].st.sh;
            const uint16_t* sl = su[sg].st.sl;
            const uint32_t n0 = (lwarp & 1u) * 8u;
            const uint16_t* qk_src = (lwarp < 2u) ? s_qh : s_kh;
            float acc_tc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
                uint32_t ah[4], bsh[2], bsl[2];
                bw_gdn_load_bt(bsh, sh, LD_KEYS, n0, k0, lane);
                bw_gdn_load_bt(bsl, sl, LD_KEYS, n0, k0, lane);
                bw_gdn_load_a(ah, qk_src, LD_KEYS, 0u, k0, lane);
                bw_mma_m16n8k16_bf16(acc_tc, ah, bsl);
                bw_mma_m16n8k16_bf16(acc_tc, ah, bsh);
            }
            const float gl_lo = s_gl[g];
            const float gl_hi = s_gl[g + 8u];
            if (lwarp < 2u) {
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const float gl = (e < 2u) ? gl_lo : gl_hi;
                    base[e] = __fmul_rn(gl, acc_tc[e]);
                }
            } else {
                const float b_lo = s_beta[g];
                const float b_hi = s_beta[g + 8u];
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t i = g + 8u * (e >> 1u);
                    const uint32_t col = n0 + t2 + (e & 1u);
                    const float gl = (e < 2u) ? gl_lo : gl_hi;
                    const float bi = (e < 2u) ? b_lo : b_hi;
                    s_vs[sg][i][col] = __fmul_rn(bi, __fadd_rn(s_vs[sg][i][col], -__fmul_rn(gl, acc_tc[e])));
                }
            }
        }
        __syncthreads();

        const uint32_t n = s_n;
        if (rows > 0u && lwarp == 0u) {
            float acc[16];
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) acc[i] = (lane < 16u) ? s_vs[sg][i][lane] : 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 16u; ++m) {
                acc[m] = (m < n) ? acc[m] : 0.0f;
                const float am = acc[m];
                #pragma unroll
                for (uint32_t i4 = 0u; i4 < 16u; i4 += 4u) {
                    if (i4 + 3u > m) {
                        const float4 x4 = *reinterpret_cast<const float4*>(&s_at[m][i4]);
                        if (i4 + 0u > m) acc[i4 + 0u] = fmaf(-x4.x, am, acc[i4 + 0u]);
                        if (i4 + 1u > m) acc[i4 + 1u] = fmaf(-x4.y, am, acc[i4 + 1u]);
                        if (i4 + 2u > m) acc[i4 + 2u] = fmaf(-x4.z, am, acc[i4 + 2u]);
                        if (i4 + 3u > m) acc[i4 + 3u] = fmaf(-x4.w, am, acc[i4 + 3u]);
                    }
                }
            }
            if (lane < 16u) {
                uint16_t* dh = su[sg].wy.dh;
                uint16_t* dl = su[sg].wy.dl;
                uint16_t* wh = su[sg].wy.wh;
                uint16_t* wl = su[sg].wy.wl;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; i += 2u) {
                    const float w0 = __fmul_rn(s_wdecay[i], acc[i]);
                    const float w1 = __fmul_rn(s_wdecay[i + 1u], acc[i + 1u]);
                    bw_gdn_split2(acc[i], acc[i + 1u], dh, dl, lane * LD_TOK + i);
                    bw_gdn_split2(w0, w1, wh, wl, lane * LD_TOK + i);
                }
            }
        }
        __syncthreads();

        if (rows > 0u) {
            if (lwarp < 2u) {
                const uint32_t n0 = 8u * lwarp;
                uint32_t aph[4], apl[4], bdh[2], bdl[2];
                bw_gdn_load_a(aph, s_ph, LD_TOK, 0u, 0u, lane);
                bw_gdn_load_a(apl, s_pl, LD_TOK, 0u, 0u, lane);
                bw_gdn_load_bt(bdh, su[sg].wy.dh, LD_TOK, n0, 0u, lane);
                bw_gdn_load_bt(bdl, su[sg].wy.dl, LD_TOK, n0, 0u, lane);
                bw_gdn_mma3(base, aph, apl, bdh, bdl);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t i = g + 8u * (e >> 1u);
                    const uint32_t col = n0 + t2 + (e & 1u);
                    if (i < n && col < rows) {
                        const uint64_t gi = (static_cast<uint64_t>(batch) * d.tokens + c0 + i) * d.value_heads + h;
                        d.y[gi * d.value_dim + d0 + col] = f32_to_bf16_rn_exact(base[e]);
                    }
                }
            }
            const float keep = s_keep;
            uint32_t awh[4], awl[4];
            bw_gdn_load_a(awh, su[sg].wy.wh, LD_TOK, 0u, 0u, lane);
            bw_gdn_load_a(awl, su[sg].wy.wl, LD_TOK, 0u, 0u, lane);
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t bkh[2];
                bw_gdn_load_b(bkh, s_kh, LD_KEYS, 8u * (4u * lwarp + s), 0u, lane);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) st[s][e] = __fmul_rn(st[s][e], keep);
                bw_mma_m16n8k16_bf16(st[s], awl, bkh);
                bw_mma_m16n8k16_bf16(st[s], awh, bkh);
            }
        }
        if (c_idx + 1u < n_chunks) __syncthreads();
    }

    if (rows > 0u) {
        float* to = d.state + static_cast<size_t>(first_row) * dk;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t r = g + 8u * (e >> 1u);
                const uint32_t c = 8u * (4u * lwarp + s) + t2 + (e & 1u);
                if (r < rows && c < dk) to[static_cast<size_t>(r) * dk + c] = st[s][e];
            }
        }
    }
}

/* Token-recurrent BF16 Gated DeltaNet reference/decode kernel with identical per-token norm/gate
 * rounding (`Grid = [ceil(value_dim / 16), batches * value_heads]`, `Block = [128]`). */
__global__ __launch_bounds__(128, 4) void k_blackwell_gdn_recurrent_bf16(
    const __grid_constant__ BlackwellGdnWyDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t bh = blockIdx.y;
    if (bh >= d.batches * d.value_heads || d.t_begin >= d.t_end) return;

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d0 = blockIdx.x * 16u + warp * 4u;
    if (d0 >= d.value_dim) return;

    const uint32_t h = bh % d.value_heads;
    const uint32_t batch = bh / d.value_heads;
    const uint32_t khead = h / (d.value_heads / d.key_heads);
    const uint32_t dk = d.key_dim;
    const float dt_bias_h = bf16_to_f32_exact(d.dt_bias[h]);
    const float a_log_h = d.a_log[h];
    const uint32_t first_row = bh * d.value_dim + d0;

    float st[4][4];
    const float* from = (d.initial_state != nullptr) ? d.initial_state : d.state;
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const bool live = (d0 + r < d.value_dim);
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t kc = 4u * lane + s;
            st[r][s] = (live && kc < dk) ? from[static_cast<size_t>(first_row + r) * dk + kc] : 0.0f;
        }
    }

    for (uint32_t t = d.t_begin; t < d.t_end; ++t) {
        const uint64_t qi = ((static_cast<uint64_t>(batch) * d.tokens + t) * d.key_heads + khead) * dk + 4u * lane;
        const uint64_t gi = (static_cast<uint64_t>(batch) * d.tokens + t) * d.value_heads + h;
        float qv[4], kv[4];
        float qq = 0.0f, kq = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const bool has = (4u * lane + s < dk);
            qv[s] = has ? bf16_to_f32_exact(d.q[qi + s]) : 0.0f;
            kv[s] = has ? bf16_to_f32_exact(d.k[qi + s]) : 0.0f;
            qq = fmaf(qv[s], qv[s], qq);
            kq = fmaf(kv[s], kv[s], kq);
        }
        const float qinv = bw_gdn_inv_norm(bw_warp_sum_rn(qq), d.norm_eps);
        const float kinv = bw_gdn_inv_norm(bw_warp_sum_rn(kq), d.norm_eps);
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            qv[s] = bw_gdn_normed_bf16(qv[s], qinv, d.q_scale);
            kv[s] = bw_gdn_normed_bf16(kv[s], kinv, d.k_scale);
        }
        float lv = 0.0f, beta = 0.0f;
        bw_gdn_gate_token(bf16_to_f32_exact(d.a[gi]), bf16_to_f32_exact(d.b[gi]),
                          dt_bias_h, a_log_h, lv, beta);
        const float decay = expf(lv);

        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (d0 + r < d.value_dim) {
                float mem = 0.0f;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (4u * lane + s < dk) {
                        st[r][s] = __fmul_rn(st[r][s], decay);
                        mem = fmaf(st[r][s], kv[s], mem);
                    }
                }
                mem = bw_warp_sum_rn(mem);
                const float vv = bf16_to_f32_exact(d.v[gi * d.value_dim + d0 + r]);
                const float delta = __fmul_rn(__fadd_rn(vv, -mem), beta);
                float out_acc = 0.0f;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (4u * lane + s < dk) {
                        st[r][s] = fmaf(kv[s], delta, st[r][s]);
                        out_acc = fmaf(st[r][s], qv[s], out_acc);
                    }
                }
                out_acc = bw_warp_sum_rn(out_acc);
                if (lane == 0u) d.y[gi * d.value_dim + d0 + r] = f32_to_bf16_rn_exact(out_acc);
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (d0 + r < d.value_dim) {
            float* to = d.state + static_cast<size_t>(first_row + r) * dk;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (4u * lane + s < dk) to[4u * lane + s] = st[r][s];
            }
        }
    }
}

/* ============================================================================
 * 8. Wave S52 Zero-cuBLAS PDL Multi-Row BF16 GEMV, `split5` 5-Way Horizontal
 *    Multi-Output GEMV, Narrow-N Prefill, Pure-SIMT 128-Bit Affine GEMV, and
 *    Zero-Host-Sync GPU-Resident VRAM PLE 64-Bit Hash + Multi-Shard Gather
 * ============================================================================ */
struct BlackwellGemvDesc {
    const void* x;           /* [m, k] BF16 (or F32 when F32_IO=true) */
    const __nv_bfloat16* w;  /* [n, k] BF16 */
    void* out;               /* [m, n] BF16 (or F32 when F32_IO=true) */
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t pad;
};

__device__ __forceinline__ uint4 bw_load_f32x8_tail_as_bf16_u4(const float* row, uint32_t k0, uint32_t k_len) {
    if (k0 + 8u <= k_len && ((reinterpret_cast<uintptr_t>(row + k0) & 15ull) == 0ull)) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(row + k0));
        const float4 b = __ldg(reinterpret_cast<const float4*>(row + k0 + 4u));
        const float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        return pack_bf16x8_u4(v);
    }
    float v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (k0 + j < k_len) v[j] = __ldg(&row[k0 + j]);
    }
    return pack_bf16x8_u4(v);
}

template <uint32_t MAX_M, uint32_t ROWS_PER_WARP, bool F32_IO>
__global__ __launch_bounds__(128, (MAX_M <= 4u ? 4 : 3)) void k_blackwell_bf16_gemv_pdl_kw1(
    const __grid_constant__ BlackwellGemvDesc d)
{
    BE_PDL_ENTRY();
    __shared__ uint4 s_x[MAX_M][128];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * ROWS_PER_WARP;
    const uint32_t col1 = col0 + 1u;
    const bool has0 = (col0 < d.n);
    const bool has1 = (ROWS_PER_WARP == 2u) && (col1 < d.n);
    const bool k_aligned8 = ((d.k & 7u) == 0u);

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    for (uint32_t k_base = 0u; k_base < d.k; k_base += 1024u) {
        const uint32_t rem_k = d.k - k_base;
        const uint32_t tile_g8 = (rem_k >= 1024u) ? 128u : ((rem_k + 7u) >> 3u);
        const uint32_t k0 = k_base + (tid << 3u);
        #pragma unroll
        for (uint32_t r = 0u; r < MAX_M; ++r) {
            if (r < d.m && tid < tile_g8) {
                if constexpr (F32_IO) {
                    const float* xr = static_cast<const float*>(d.x) + static_cast<size_t>(r) * d.k;
                    s_x[r][tid] = bw_load_f32x8_tail_as_bf16_u4(xr, k0, d.k);
                } else {
                    const __nv_bfloat16* xr = static_cast<const __nv_bfloat16*>(d.x) + static_cast<size_t>(r) * d.k;
                    s_x[r][tid] = k_aligned8
                        ? __ldg(reinterpret_cast<const uint4*>(xr + k0))
                        : bw_load_bf16x8_tail_ldg(xr, k0, d.k);
                }
            } else {
                s_x[r][tid] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (has0) {
            const __nv_bfloat16* wr0 = d.w + static_cast<size_t>(col0) * d.k;
            const __nv_bfloat16* wr1 = has1 ? (d.w + static_cast<size_t>(col1) * d.k) : nullptr;
            if (tile_g8 == 128u && k_aligned8) {
                #pragma unroll
                for (uint32_t step = 0u; step < 4u; ++step) {
                    const uint32_t idx = (step << 5u) + lane;
                    const uint32_t wk = k_base + (idx << 3u);
                    const uint4 qw0 = bw_ld_stream_u4(wr0 + wk);
                    uint4 qw1 = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (ROWS_PER_WARP == 2u) {
                        if (has1) qw1 = bw_ld_stream_u4(wr1 + wk);
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < MAX_M; ++r) {
                        const uint4 qx = s_x[r][idx];
                        acc0[r] = bw_dot_bf16x8_u4(qx, qw0, acc0[r]);
                        if constexpr (ROWS_PER_WARP == 2u) {
                            if (has1) acc1[r] = bw_dot_bf16x8_u4(qx, qw1, acc1[r]);
                        }
                    }
                }
            } else {
                const uint32_t steps = (tile_g8 + 31u) >> 5u;
                for (uint32_t step = 0u; step < steps; ++step) {
                    const uint32_t idx = (step << 5u) + lane;
                    if (idx < tile_g8) {
                        const uint32_t wk = k_base + (idx << 3u);
                        const uint4 qw0 = k_aligned8 ? bw_ld_stream_u4(wr0 + wk)
                                                     : bw_load_bf16x8_tail_stream(wr0, wk, d.k);
                        uint4 qw1 = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (ROWS_PER_WARP == 2u) {
                            if (has1) {
                                qw1 = k_aligned8 ? bw_ld_stream_u4(wr1 + wk)
                                                 : bw_load_bf16x8_tail_stream(wr1, wk, d.k);
                            }
                        }
                        #pragma unroll
                        for (uint32_t r = 0u; r < MAX_M; ++r) {
                            const uint4 qx = s_x[r][idx];
                            acc0[r] = bw_dot_bf16x8_u4(qx, qw0, acc0[r]);
                            if constexpr (ROWS_PER_WARP == 2u) {
                                if (has1) acc1[r] = bw_dot_bf16x8_u4(qx, qw1, acc1[r]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!has0) return;

    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) {
        const float s0 = bw_warp_sum_rn(acc0[r]);
        float s1 = 0.0f;
        if constexpr (ROWS_PER_WARP == 2u) s1 = bw_warp_sum_rn(acc1[r]);
        if (lane == 0u && r < d.m) {
            if constexpr (F32_IO) {
                float* out = static_cast<float*>(d.out);
                out[static_cast<size_t>(r) * d.n + col0] = s0;
                if constexpr (ROWS_PER_WARP == 2u) {
                    if (has1) out[static_cast<size_t>(r) * d.n + col1] = s1;
                }
            } else {
                __nv_bfloat16* out = static_cast<__nv_bfloat16*>(d.out);
                out[static_cast<size_t>(r) * d.n + col0] = f32_to_bf16_rn_exact(s0);
                if constexpr (ROWS_PER_WARP == 2u) {
                    if (has1) out[static_cast<size_t>(r) * d.n + col1] = f32_to_bf16_rn_exact(s1);
                }
            }
        }
    }
}

template <uint32_t MAX_M, uint32_t KW, bool F32_IO>
__global__ __launch_bounds__(KW * 32u, (KW == 8u ? 2 : 4)) void k_blackwell_bf16_gemv_pdl_kwn(
    const __grid_constant__ BlackwellGemvDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[MAX_M][KW];

    const uint32_t col = blockIdx.x;
    if (col >= d.n) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t THREADS = KW * 32u;
    const __nv_bfloat16* wr = d.w + static_cast<size_t>(col) * d.k;

    float acc[MAX_M];
    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) acc[r] = 0.0f;

    if ((d.k & 7u) == 0u) {
        const uint32_t g8_total = d.k >> 3u;
        #pragma unroll 4
        for (uint32_t g8 = tid; g8 < g8_total; g8 += THREADS) {
            const uint32_t k0 = g8 << 3u;
            const uint4 qw = bw_ld_stream_u4(wr + k0);
            #pragma unroll
            for (uint32_t r = 0u; r < MAX_M; ++r) {
                if (r < d.m) {
                    uint4 qx;
                    if constexpr (F32_IO) {
                        const float* xr = static_cast<const float*>(d.x) + static_cast<size_t>(r) * d.k;
                        qx = bw_load_f32x8_tail_as_bf16_u4(xr, k0, d.k);
                    } else {
                        const __nv_bfloat16* xr = static_cast<const __nv_bfloat16*>(d.x) + static_cast<size_t>(r) * d.k + k0;
                        qx = __ldg(reinterpret_cast<const uint4*>(xr));
                    }
                    acc[r] = bw_dot_bf16x8_u4(qx, qw, acc[r]);
                }
            }
        }
    } else {
        const uint32_t g8_total = (d.k + 7u) >> 3u;
        for (uint32_t g8 = tid; g8 < g8_total; g8 += THREADS) {
            const uint32_t k0 = g8 << 3u;
            const uint4 qw = bw_load_bf16x8_tail_stream(wr, k0, d.k);
            #pragma unroll
            for (uint32_t r = 0u; r < MAX_M; ++r) {
                if (r < d.m) {
                    uint4 qx;
                    if constexpr (F32_IO) {
                        const float* xr = static_cast<const float*>(d.x) + static_cast<size_t>(r) * d.k;
                        qx = bw_load_f32x8_tail_as_bf16_u4(xr, k0, d.k);
                    } else {
                        const __nv_bfloat16* xr = static_cast<const __nv_bfloat16*>(d.x) + static_cast<size_t>(r) * d.k;
                        qx = bw_load_bf16x8_tail_ldg(xr, k0, d.k);
                    }
                    acc[r] = bw_dot_bf16x8_u4(qx, qw, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) {
        const float ws = bw_warp_sum_rn(acc[r]);
        if (lane == 0u) s_red[r][warp] = ws;
    }
    __syncthreads();

    if (tid < d.m) {
        const uint32_t r = tid;
        float sum;
        if constexpr (KW == 4u) {
            sum = __fadd_rn(__fadd_rn(s_red[r][0], s_red[r][1]),
                            __fadd_rn(s_red[r][2], s_red[r][3]));
        } else {
            const float lo = __fadd_rn(__fadd_rn(s_red[r][0], s_red[r][1]),
                                       __fadd_rn(s_red[r][2], s_red[r][3]));
            const float hi = __fadd_rn(__fadd_rn(s_red[r][4], s_red[r][5]),
                                       __fadd_rn(s_red[r][6], s_red[r][7]));
            sum = __fadd_rn(lo, hi);
        }
        if constexpr (F32_IO) {
            static_cast<float*>(d.out)[static_cast<size_t>(r) * d.n + col] = sum;
        } else {
            static_cast<__nv_bfloat16*>(d.out)[static_cast<size_t>(r) * d.n + col] = f32_to_bf16_rn_exact(sum);
        }
    }
}

/* Scalar-field-only descriptor (zero struct arrays -> guaranteed 0 bytes stack frame in ptxas!) */
struct BlackwellGemvSplit5Desc {
    const __nv_bfloat16* x; /* [m, k] */
    const __nv_bfloat16* w; /* [total_n, k] */
    __nv_bfloat16* d0;
    __nv_bfloat16* d1;
    __nv_bfloat16* d2;
    __nv_bfloat16* d3;
    __nv_bfloat16* d4;
    uint32_t m;
    uint32_t total_n;
    uint32_t k;
    uint32_t num_dsts;
    uint32_t off0, off1, off2, off3, off4;
    uint32_t wid0, wid1, wid2, wid3, wid4;
};

__device__ __forceinline__ void bw_split5_store(
    const BlackwellGemvSplit5Desc& d, uint32_t r, uint32_t col, float sum)
{
    const __nv_bfloat16 val = f32_to_bf16_rn_exact(sum);
    if (0u < d.num_dsts && d.d0 && col >= d.off0 && (col - d.off0) < d.wid0) {
        d.d0[static_cast<size_t>(r) * d.wid0 + (col - d.off0)] = val;
    } else if (1u < d.num_dsts && d.d1 && col >= d.off1 && (col - d.off1) < d.wid1) {
        d.d1[static_cast<size_t>(r) * d.wid1 + (col - d.off1)] = val;
    } else if (2u < d.num_dsts && d.d2 && col >= d.off2 && (col - d.off2) < d.wid2) {
        d.d2[static_cast<size_t>(r) * d.wid2 + (col - d.off2)] = val;
    } else if (3u < d.num_dsts && d.d3 && col >= d.off3 && (col - d.off3) < d.wid3) {
        d.d3[static_cast<size_t>(r) * d.wid3 + (col - d.off3)] = val;
    } else if (4u < d.num_dsts && d.d4 && col >= d.off4 && (col - d.off4) < d.wid4) {
        d.d4[static_cast<size_t>(r) * d.wid4 + (col - d.off4)] = val;
    }
}

template <uint32_t MAX_M, uint32_t ROWS_PER_WARP>
__global__ __launch_bounds__(128, (MAX_M <= 4u ? 4 : 3)) void k_blackwell_bf16_gemv_split5_pdl_kw1(
    const __grid_constant__ BlackwellGemvSplit5Desc d)
{
    BE_PDL_ENTRY();
    __shared__ uint4 s_x[MAX_M][128];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * ROWS_PER_WARP;
    const uint32_t col1 = col0 + 1u;
    const bool has0 = (col0 < d.total_n);
    const bool has1 = (ROWS_PER_WARP == 2u) && (col1 < d.total_n);
    const bool k_aligned8 = ((d.k & 7u) == 0u);

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    for (uint32_t k_base = 0u; k_base < d.k; k_base += 1024u) {
        const uint32_t rem_k = d.k - k_base;
        const uint32_t tile_g8 = (rem_k >= 1024u) ? 128u : ((rem_k + 7u) >> 3u);
        const uint32_t k0 = k_base + (tid << 3u);
        #pragma unroll
        for (uint32_t r = 0u; r < MAX_M; ++r) {
            if (r < d.m && tid < tile_g8) {
                const __nv_bfloat16* xr = d.x + static_cast<size_t>(r) * d.k;
                s_x[r][tid] = k_aligned8
                    ? __ldg(reinterpret_cast<const uint4*>(xr + k0))
                    : bw_load_bf16x8_tail_ldg(xr, k0, d.k);
            } else {
                s_x[r][tid] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (has0) {
            const __nv_bfloat16* wr0 = d.w + static_cast<size_t>(col0) * d.k;
            const __nv_bfloat16* wr1 = has1 ? (d.w + static_cast<size_t>(col1) * d.k) : nullptr;
            if (tile_g8 == 128u && k_aligned8) {
                #pragma unroll
                for (uint32_t step = 0u; step < 4u; ++step) {
                    const uint32_t idx = (step << 5u) + lane;
                    const uint32_t wk = k_base + (idx << 3u);
                    const uint4 qw0 = bw_ld_stream_u4(wr0 + wk);
                    uint4 qw1 = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (ROWS_PER_WARP == 2u) {
                        if (has1) qw1 = bw_ld_stream_u4(wr1 + wk);
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < MAX_M; ++r) {
                        const uint4 qx = s_x[r][idx];
                        acc0[r] = bw_dot_bf16x8_u4(qx, qw0, acc0[r]);
                        if constexpr (ROWS_PER_WARP == 2u) {
                            if (has1) acc1[r] = bw_dot_bf16x8_u4(qx, qw1, acc1[r]);
                        }
                    }
                }
            } else {
                const uint32_t steps = (tile_g8 + 31u) >> 5u;
                for (uint32_t step = 0u; step < steps; ++step) {
                    const uint32_t idx = (step << 5u) + lane;
                    if (idx < tile_g8) {
                        const uint32_t wk = k_base + (idx << 3u);
                        const uint4 qw0 = k_aligned8 ? bw_ld_stream_u4(wr0 + wk)
                                                     : bw_load_bf16x8_tail_stream(wr0, wk, d.k);
                        uint4 qw1 = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (ROWS_PER_WARP == 2u) {
                            if (has1) {
                                qw1 = k_aligned8 ? bw_ld_stream_u4(wr1 + wk)
                                                 : bw_load_bf16x8_tail_stream(wr1, wk, d.k);
                            }
                        }
                        #pragma unroll
                        for (uint32_t r = 0u; r < MAX_M; ++r) {
                            const uint4 qx = s_x[r][idx];
                            acc0[r] = bw_dot_bf16x8_u4(qx, qw0, acc0[r]);
                            if constexpr (ROWS_PER_WARP == 2u) {
                                if (has1) acc1[r] = bw_dot_bf16x8_u4(qx, qw1, acc1[r]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!has0) return;

    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) {
        const float s0 = bw_warp_sum_rn(acc0[r]);
        float s1 = 0.0f;
        if constexpr (ROWS_PER_WARP == 2u) s1 = bw_warp_sum_rn(acc1[r]);
        if (lane == 0u && r < d.m) {
            bw_split5_store(d, r, col0, s0);
            if constexpr (ROWS_PER_WARP == 2u) {
                if (has1) bw_split5_store(d, r, col1, s1);
            }
        }
    }
}

template <uint32_t MAX_M, uint32_t KW>
__global__ __launch_bounds__(KW * 32u, ((MAX_M == 16u && KW == 8u) ? 1 : ((KW == 8u) ? 2 : 3)))
void k_blackwell_bf16_gemv_split5_pdl_kwn(
    const __grid_constant__ BlackwellGemvSplit5Desc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[MAX_M][KW];

    const uint32_t col = blockIdx.x;
    if (col >= d.total_n) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t THREADS = KW * 32u;
    const __nv_bfloat16* wr = d.w + static_cast<size_t>(col) * d.k;

    float acc[MAX_M];
    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) acc[r] = 0.0f;

    if ((d.k & 7u) == 0u) {
        const uint32_t g8_total = d.k >> 3u;
        #pragma unroll 4
        for (uint32_t g8 = tid; g8 < g8_total; g8 += THREADS) {
            const uint32_t k0 = g8 << 3u;
            const uint4 qw = bw_ld_stream_u4(wr + k0);
            #pragma unroll
            for (uint32_t r = 0u; r < MAX_M; ++r) {
                if (r < d.m) {
                    const uint4 qx = __ldg(reinterpret_cast<const uint4*>(d.x + static_cast<size_t>(r) * d.k + k0));
                    acc[r] = bw_dot_bf16x8_u4(qx, qw, acc[r]);
                }
            }
        }
    } else {
        const uint32_t g8_total = (d.k + 7u) >> 3u;
        for (uint32_t g8 = tid; g8 < g8_total; g8 += THREADS) {
            const uint32_t k0 = g8 << 3u;
            const uint4 qw = bw_load_bf16x8_tail_stream(wr, k0, d.k);
            #pragma unroll
            for (uint32_t r = 0u; r < MAX_M; ++r) {
                if (r < d.m) {
                    const uint4 qx = bw_load_bf16x8_tail_ldg(d.x + static_cast<size_t>(r) * d.k, k0, d.k);
                    acc[r] = bw_dot_bf16x8_u4(qx, qw, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) {
        const float ws = bw_warp_sum_rn(acc[r]);
        if (lane == 0u) s_red[r][warp] = ws;
    }
    __syncthreads();

    if (tid < d.m) {
        const uint32_t r = tid;
        float sum;
        if constexpr (KW == 4u) {
            sum = __fadd_rn(__fadd_rn(s_red[r][0], s_red[r][1]),
                            __fadd_rn(s_red[r][2], s_red[r][3]));
        } else {
            const float lo = __fadd_rn(__fadd_rn(s_red[r][0], s_red[r][1]),
                                       __fadd_rn(s_red[r][2], s_red[r][3]));
            const float hi = __fadd_rn(__fadd_rn(s_red[r][4], s_red[r][5]),
                                       __fadd_rn(s_red[r][6], s_red[r][7]));
            sum = __fadd_rn(lo, hi);
        }
        bw_split5_store(d, r, col, sum);
    }
}

/* Law-7 Row-Invariant Host Dispatchers:
 * Tier selection (`kw1` vs `kw4` vs `kw8`) depends EXCLUSIVELY on `(n, k)` and NEVER on `m`,
 * guaranteeing `0-ULP M=1 == M=2..=16` across AR CUDA Graph replay and Native MTP verification! */
inline void blackwell_launch_bf16_gemv_pdl(
    cudaStream_t stream, bool enable_pdl, const BlackwellGemvDesc& d)
{
    if (d.m == 0u || d.m > 16u || d.n == 0u || d.k == 0u) return;
    auto launch_m = [&](auto tag) {
        constexpr uint32_t MAX_M = decltype(tag)::value;
        if (d.k >= 2048u && d.n <= 384u) {
            be_launch_pdl(stream, dim3(d.n), dim3(256), 0, enable_pdl,
                          k_blackwell_bf16_gemv_pdl_kwn<MAX_M, 8u, false>, d);
        } else if (d.k >= 1024u && d.n <= 768u) {
            be_launch_pdl(stream, dim3(d.n), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_pdl_kwn<MAX_M, 4u, false>, d);
        } else if (d.n >= 1024u) {
            be_launch_pdl(stream, dim3((d.n + 7u) / 8u), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_pdl_kw1<MAX_M, 2u, false>, d);
        } else {
            be_launch_pdl(stream, dim3((d.n + 3u) / 4u), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_pdl_kw1<MAX_M, 1u, false>, d);
        }
    };
    if (d.m == 1u)      launch_m(std::integral_constant<uint32_t, 1u>{});
    else if (d.m <= 4u) launch_m(std::integral_constant<uint32_t, 4u>{});
    else if (d.m <= 8u) launch_m(std::integral_constant<uint32_t, 8u>{});
    else                launch_m(std::integral_constant<uint32_t, 16u>{});
}

inline void blackwell_launch_bf16_gemv_f32io_pdl(
    cudaStream_t stream, bool enable_pdl, const BlackwellGemvDesc& d)
{
    if (d.m == 0u || d.m > 16u || d.n == 0u || d.k == 0u) return;
    auto launch_m = [&](auto tag) {
        constexpr uint32_t MAX_M = decltype(tag)::value;
        if (d.k >= 2048u && d.n <= 384u) {
            be_launch_pdl(stream, dim3(d.n), dim3(256), 0, enable_pdl,
                          k_blackwell_bf16_gemv_pdl_kwn<MAX_M, 8u, true>, d);
        } else if (d.k >= 1024u && d.n <= 768u) {
            be_launch_pdl(stream, dim3(d.n), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_pdl_kwn<MAX_M, 4u, true>, d);
        } else if (d.n >= 1024u) {
            be_launch_pdl(stream, dim3((d.n + 7u) / 8u), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_pdl_kw1<MAX_M, 2u, true>, d);
        } else {
            be_launch_pdl(stream, dim3((d.n + 3u) / 4u), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_pdl_kw1<MAX_M, 1u, true>, d);
        }
    };
    if (d.m == 1u)      launch_m(std::integral_constant<uint32_t, 1u>{});
    else if (d.m <= 4u) launch_m(std::integral_constant<uint32_t, 4u>{});
    else if (d.m <= 8u) launch_m(std::integral_constant<uint32_t, 8u>{});
    else                launch_m(std::integral_constant<uint32_t, 16u>{});
}

inline void blackwell_launch_bf16_gemv_split5_pdl(
    cudaStream_t stream, bool enable_pdl, const BlackwellGemvSplit5Desc& d)
{
    if (d.m == 0u || d.m > 16u || d.total_n == 0u || d.k == 0u) return;
    auto launch_m = [&](auto tag) {
        constexpr uint32_t MAX_M = decltype(tag)::value;
        if (d.k >= 2048u && d.total_n <= 384u) {
            be_launch_pdl(stream, dim3(d.total_n), dim3(256), 0, enable_pdl,
                          k_blackwell_bf16_gemv_split5_pdl_kwn<MAX_M, 8u>, d);
        } else if (d.k >= 1024u && d.total_n <= 768u) {
            be_launch_pdl(stream, dim3(d.total_n), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_split5_pdl_kwn<MAX_M, 4u>, d);
        } else if (d.total_n >= 1024u) {
            be_launch_pdl(stream, dim3((d.total_n + 7u) / 8u), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_split5_pdl_kw1<MAX_M, 2u>, d);
        } else {
            be_launch_pdl(stream, dim3((d.total_n + 3u) / 4u), dim3(128), 0, enable_pdl,
                          k_blackwell_bf16_gemv_split5_pdl_kw1<MAX_M, 1u>, d);
        }
    };
    if (d.m == 1u)      launch_m(std::integral_constant<uint32_t, 1u>{});
    else if (d.m <= 4u) launch_m(std::integral_constant<uint32_t, 4u>{});
    else if (d.m <= 8u) launch_m(std::integral_constant<uint32_t, 8u>{});
    else                launch_m(std::integral_constant<uint32_t, 16u>{});
}

/* Narrow-N Prefill (`m > 16`, `n in 1..=7`): stages `W[0..n, K_TILE=1024]` (`<= 14 KiB`) in SMEM
 * and streams `X[m, k]` once across `ceil(m / 4)` CTAs (supports arbitrary/odd `m` and `k`!). */
__global__ __launch_bounds__(128, 3) void k_blackwell_bf16_narrow_n_prefill(
    const __grid_constant__ BlackwellGemvDesc d)
{
    BE_PDL_ENTRY();
    __shared__ uint4 s_w[7][128];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t n = (d.n < 7u) ? d.n : 7u;
    const __nv_bfloat16* x_ptr = static_cast<const __nv_bfloat16*>(d.x);
    __nv_bfloat16* out_ptr = static_cast<__nv_bfloat16*>(d.out);
    const bool k_aligned8 = ((d.k & 7u) == 0u);

    float acc[7] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t k_base = 0u; k_base < d.k; k_base += 1024u) {
        const uint32_t rem_k = d.k - k_base;
        const uint32_t tile_g8 = (rem_k >= 1024u) ? 128u : ((rem_k + 7u) >> 3u);
        const uint32_t k0 = k_base + (tid << 3u);
        for (uint32_t c = 0u; c < n; ++c) {
            const __nv_bfloat16* wc = d.w + static_cast<size_t>(c) * d.k;
            s_w[c][tid] = (tid < tile_g8)
                ? (k_aligned8 ? __ldg(reinterpret_cast<const uint4*>(wc + k0))
                              : bw_load_bf16x8_tail_ldg(wc, k0, d.k))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if (row < d.m) {
            const __nv_bfloat16* xr = x_ptr + static_cast<size_t>(row) * d.k;
            const uint32_t steps = (tile_g8 + 31u) >> 5u;
            for (uint32_t step = 0u; step < steps; ++step) {
                const uint32_t idx = (step << 5u) + lane;
                if (idx < tile_g8) {
                    const uint32_t xk = k_base + (idx << 3u);
                    const uint4 qx = k_aligned8 ? bw_ld_stream_u4(xr + xk)
                                                : bw_load_bf16x8_tail_stream(xr, xk, d.k);
                    #pragma unroll
                    for (uint32_t c = 0u; c < 7u; ++c) {
                        if (c < n) acc[c] = bw_dot_bf16x8_u4(qx, s_w[c][idx], acc[c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < d.m) {
        for (uint32_t c = 0u; c < n; ++c) {
            const float sum = bw_warp_sum_rn(acc[c]);
            if (lane == 0u) out_ptr[static_cast<size_t>(row) * d.n + c] = f32_to_bf16_rn_exact(sum);
        }
    }
}

/* Wave S52 Pure-SIMT 128-Bit Coalesced `sm_103` Affine GEMV (`BITS` in {4, 6, 8}, `0-ULP M=1..=16`) */
struct BlackwellAffineGemvDesc {
    const uint32_t* w;
    const __nv_bfloat16* scales;
    const __nv_bfloat16* biases;
    const void* x;           /* [m, k] BF16 (or F32 when F32_IO=true) */
    void* out;               /* [m, n] BF16 (or F32 when F32_IO=true) */
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
    uint32_t chunks;         /* k / 32 */
    uint32_t groups_per_row; /* k / group_size */
};

__device__ __forceinline__ uint32_t bw_shfl_pair(uint32_t a, uint32_t b, int src, bool lo) {
    const uint32_t va = __shfl_sync(0xffffffffu, a, src);
    const uint32_t vb = __shfl_sync(0xffffffffu, b, src);
    return lo ? va : vb;
}

__device__ __forceinline__ uint4 bw_shfl_u4_48(uint4 qa, uint4 qb, uint32_t idx48) {
    const int src_a = static_cast<int>(idx48 & 31u);
    const int src_b = static_cast<int>((idx48 - 32u) & 31u);
    const bool hi = (idx48 >= 32u);
    uint4 ra, rb;
    ra.x = __shfl_sync(0xffffffffu, qa.x, src_a);
    ra.y = __shfl_sync(0xffffffffu, qa.y, src_a);
    ra.z = __shfl_sync(0xffffffffu, qa.z, src_a);
    ra.w = __shfl_sync(0xffffffffu, qa.w, src_a);
    rb.x = __shfl_sync(0xffffffffu, qb.x, src_b);
    rb.y = __shfl_sync(0xffffffffu, qb.y, src_b);
    rb.z = __shfl_sync(0xffffffffu, qb.z, src_b);
    rb.w = __shfl_sync(0xffffffffu, qb.w, src_b);
    return hi ? rb : ra;
}

template <uint32_t BITS>
__device__ __forceinline__ void bw_affine_load_tile_words_warp(
    const uint32_t* __restrict__ wr,
    uint32_t tile,
    uint32_t rem_chunks,
    uint32_t lane,
    uint32_t (&words)[BITS])
{
    if constexpr (BITS == 4u) {
        const uint32_t* wbase = wr + static_cast<size_t>(tile) * 4u;
        if ((reinterpret_cast<uintptr_t>(wbase) & 15ull) == 0ull) {
            const uint4* wp = reinterpret_cast<const uint4*>(wbase);
            const uint4 q = (lane < rem_chunks) ? bw_ld_stream_u4(wp + lane) : make_uint4(0u, 0u, 0u, 0u);
            words[0] = q.x; words[1] = q.y; words[2] = q.z; words[3] = q.w;
        } else if (lane < rem_chunks) {
            const uint32_t* p = wbase + static_cast<size_t>(lane) * 4u;
            words[0] = load_u32_l1_noalloc(p, 0u); words[1] = load_u32_l1_noalloc(p, 1u);
            words[2] = load_u32_l1_noalloc(p, 2u); words[3] = load_u32_l1_noalloc(p, 3u);
        } else {
            words[0] = 0u; words[1] = 0u; words[2] = 0u; words[3] = 0u;
        }
    } else if constexpr (BITS == 6u) {
        const uint32_t* wbase = wr + static_cast<size_t>(tile) * 6u;
        if ((reinterpret_cast<uintptr_t>(wbase) & 15ull) == 0ull) {
            const uint4* wp = reinterpret_cast<const uint4*>(wbase);
            const uint32_t rem_u4 = (rem_chunks * 6u + 3u) >> 2u;
            const uint4 qa = (lane < rem_u4) ? bw_ld_stream_u4(wp + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 qb = (rem_u4 > 32u && (32u + lane) < rem_u4)
                ? bw_ld_stream_u4(wp + 32u + lane)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t idx0 = (lane * 6u) >> 2u;
            const uint4 u0 = bw_shfl_u4_48(qa, qb, idx0);
            const uint4 u1 = bw_shfl_u4_48(qa, qb, idx0 + 1u);
            if ((lane & 1u) == 0u) {
                words[0] = u0.x; words[1] = u0.y; words[2] = u0.z;
                words[3] = u0.w; words[4] = u1.x; words[5] = u1.y;
            } else {
                words[0] = u0.z; words[1] = u0.w; words[2] = u1.x;
                words[3] = u1.y; words[4] = u1.z; words[5] = u1.w;
            }
        } else if (lane < rem_chunks) {
            const uint32_t* p = wbase + static_cast<size_t>(lane) * 6u;
            #pragma unroll
            for (uint32_t w = 0u; w < 6u; ++w) words[w] = load_u32_l1_noalloc(p, w);
        } else {
            #pragma unroll
            for (uint32_t w = 0u; w < 6u; ++w) words[w] = 0u;
        }
    } else if constexpr (BITS == 8u) {
        const uint32_t* wbase = wr + static_cast<size_t>(tile) * 8u;
        if ((reinterpret_cast<uintptr_t>(wbase) & 15ull) == 0ull) {
            const uint4* wp = reinterpret_cast<const uint4*>(wbase);
            const uint32_t rem_u4 = rem_chunks << 1u;
            const uint4 qa = (lane < rem_u4) ? bw_ld_stream_u4(wp + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 qb = (rem_u4 > 32u && (32u + lane) < rem_u4)
                ? bw_ld_stream_u4(wp + 32u + lane)
                : make_uint4(0u, 0u, 0u, 0u);
            const int src_a = static_cast<int>((lane & 15u) << 1u);
            const int src_b = src_a | 1;
            const bool lo = (lane < 16u);
            words[0] = bw_shfl_pair(qa.x, qb.x, src_a, lo);
            words[1] = bw_shfl_pair(qa.y, qb.y, src_a, lo);
            words[2] = bw_shfl_pair(qa.z, qb.z, src_a, lo);
            words[3] = bw_shfl_pair(qa.w, qb.w, src_a, lo);
            words[4] = bw_shfl_pair(qa.x, qb.x, src_b, lo);
            words[5] = bw_shfl_pair(qa.y, qb.y, src_b, lo);
            words[6] = bw_shfl_pair(qa.z, qb.z, src_b, lo);
            words[7] = bw_shfl_pair(qa.w, qb.w, src_b, lo);
        } else if (lane < rem_chunks) {
            const uint32_t* p = wbase + static_cast<size_t>(lane) * 8u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) words[w] = load_u32_l1_noalloc(p, w);
        } else {
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) words[w] = 0u;
        }
    }
}

template <uint32_t BITS, uint32_t Q, uint32_t J>
__device__ __forceinline__ float bw_affine_dequant_elem_const(
    const uint32_t (&words)[BITS], float s, float b)
{
    constexpr uint32_t bit = (Q * 8u + J) * BITS;
    constexpr uint32_t wi = bit >> 5u;
    constexpr uint32_t sh = bit & 31u;
    uint32_t v = words[wi] >> sh;
    if constexpr (sh + BITS > 32u) {
        v |= words[wi + 1u] << (32u - sh);
    }
    return fmaf(s, static_cast<float>(v & ((1u << BITS) - 1u)), b);
}

template <uint32_t BITS, uint32_t Q>
__device__ __forceinline__ void bw_affine_dequant_quarter_const(
    const uint32_t (&words)[BITS], float s, float b, float (&wq)[8])
{
    wq[0] = bw_affine_dequant_elem_const<BITS, Q, 0u>(words, s, b);
    wq[1] = bw_affine_dequant_elem_const<BITS, Q, 1u>(words, s, b);
    wq[2] = bw_affine_dequant_elem_const<BITS, Q, 2u>(words, s, b);
    wq[3] = bw_affine_dequant_elem_const<BITS, Q, 3u>(words, s, b);
    wq[4] = bw_affine_dequant_elem_const<BITS, Q, 4u>(words, s, b);
    wq[5] = bw_affine_dequant_elem_const<BITS, Q, 5u>(words, s, b);
    wq[6] = bw_affine_dequant_elem_const<BITS, Q, 6u>(words, s, b);
    wq[7] = bw_affine_dequant_elem_const<BITS, Q, 7u>(words, s, b);
}

template <uint32_t BITS, uint32_t MAX_M, uint32_t WARPS_PER_CTA, uint32_t ROWS_PER_WARP, bool F32_IO = false>
__global__ __launch_bounds__(WARPS_PER_CTA * 32u, (MAX_M <= 4u ? 4 : (MAX_M <= 8u ? 3 : 2)))
void k_blackwell_affine_gemv_pdl(
    const __grid_constant__ BlackwellAffineGemvDesc d)
{
    BE_PDL_ENTRY();
    __shared__ uint4 s_x[MAX_M][4][32];

    constexpr uint32_t THREADS = WARPS_PER_CTA * 32u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    const uint32_t col1 = col0 + 1u;
    const bool has0 = (col0 < d.n);
    const bool has1 = (ROWS_PER_WARP == 2u) && (col1 < d.n);
    (void)has1;
    if (d.group_size < 32u || (d.group_size & (d.group_size - 1u)) != 0u) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t gshift = static_cast<uint32_t>(__ffs(static_cast<int>(d.group_size)) - 6);
    const uint64_t row_words = static_cast<uint64_t>(d.chunks) * BITS;
    const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(d.w) & 15ull) == 0ull) && ((row_words & 3ull) == 0ull);

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    for (uint32_t tile = 0u; tile < d.chunks; tile += 32u) {
        const uint32_t rem_chunks = (d.chunks - tile < 32u) ? (d.chunks - tile) : 32u;
        const uint32_t tile_g8 = rem_chunks << 2u;
        #pragma unroll 4
        for (uint32_t u = tid; u < 128u; u += THREADS) {
            const uint32_t c_local = u >> 2u;
            const uint32_t q_local = u & 3u;
            #pragma unroll
            for (uint32_t r = 0u; r < MAX_M; ++r) {
                if constexpr (F32_IO) {
                    const float* xr = reinterpret_cast<const float*>(d.x) + static_cast<size_t>(r) * d.k;
                    s_x[r][q_local][c_local] = (r < d.m && u < tile_g8)
                        ? bw_load_f32x8_tail_as_bf16_u4(xr, (tile << 5u) + (u << 3u), d.k)
                        : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(d.x) + static_cast<size_t>(r) * d.k;
                    s_x[r][q_local][c_local] = (r < d.m && u < tile_g8)
                        ? __ldg(reinterpret_cast<const uint4*>(
                            xr + (static_cast<size_t>(tile) << 5u) + (static_cast<size_t>(u) << 3u)))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        if (has0) {
            const uint32_t c = tile + lane;
            const bool full_tile = (rem_chunks == 32u) && w_aligned16;
            const bool active = (lane < rem_chunks);
            uint32_t words0[BITS];
            uint32_t words1[BITS];
            (void)words1;
            if (full_tile) {
                /* Fast branchless non-volatile 128-bit GDDR7/HBM3e streaming path: issues back-to-back
                 * ld.global.nc.L1::no_allocate.v4.u32 loads for col0 & col1 across all 188 SMs! */
                if constexpr (BITS == 4u) {
                    const uint4* wp0 = reinterpret_cast<const uint4*>(d.w + static_cast<size_t>(col0) * row_words + static_cast<size_t>(tile) * 4u);
                    const uint4 q0 = bw_ld_stream_u4(wp0 + lane);
                    words0[0] = q0.x; words0[1] = q0.y; words0[2] = q0.z; words0[3] = q0.w;
                    if constexpr (ROWS_PER_WARP == 2u) {
                        if (has1) {
                            const uint4* wp1 = reinterpret_cast<const uint4*>(d.w + static_cast<size_t>(col1) * row_words + static_cast<size_t>(tile) * 4u);
                            const uint4 q1 = bw_ld_stream_u4(wp1 + lane);
                            words1[0] = q1.x; words1[1] = q1.y; words1[2] = q1.z; words1[3] = q1.w;
                        }
                    }
                } else {
                    bw_affine_load_tile_words_warp<BITS>(d.w + static_cast<size_t>(col0) * row_words, tile, 32u, lane, words0);
                    if constexpr (ROWS_PER_WARP == 2u) {
                        if (has1) bw_affine_load_tile_words_warp<BITS>(d.w + static_cast<size_t>(col1) * row_words, tile, 32u, lane, words1);
                    }
                }
            } else {
                bw_affine_load_tile_words_warp<BITS>(d.w + static_cast<size_t>(col0) * row_words, tile, rem_chunks, lane, words0);
                if constexpr (ROWS_PER_WARP == 2u) {
                    if (has1) bw_affine_load_tile_words_warp<BITS>(d.w + static_cast<size_t>(col1) * row_words, tile, rem_chunks, lane, words1);
                }
            }
            if (active) {
                const uint32_t g = c >> gshift;
                const float s0 = bf16_to_f32_exact(__ldg(&d.scales[static_cast<size_t>(col0) * d.groups_per_row + g]));
                const float b0 = bf16_to_f32_exact(__ldg(&d.biases[static_cast<size_t>(col0) * d.groups_per_row + g]));
                float s1 = 0.0f, b1 = 0.0f;
                (void)s1;
                (void)b1;
                if constexpr (ROWS_PER_WARP == 2u) {
                    if (has1) {
                        s1 = bf16_to_f32_exact(__ldg(&d.scales[static_cast<size_t>(col1) * d.groups_per_row + g]));
                        b1 = bf16_to_f32_exact(__ldg(&d.biases[static_cast<size_t>(col1) * d.groups_per_row + g]));
                    }
                }
                auto run_q = [&](auto q_tag) {
                    constexpr uint32_t Q = decltype(q_tag)::value;
                    float wq0[8], wq1[8];
                    (void)wq1;
                    bw_affine_dequant_quarter_const<BITS, Q>(words0, s0, b0, wq0);
                    if constexpr (ROWS_PER_WARP == 2u) {
                        if (has1) bw_affine_dequant_quarter_const<BITS, Q>(words1, s1, b1, wq1);
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < MAX_M; ++r) {
                        float xv[8];
                        unpack_bf16x8_u4(s_x[r][Q][lane], xv);
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            acc0[r] = fmaf(xv[j], wq0[j], acc0[r]);
                            if constexpr (ROWS_PER_WARP == 2u) {
                                if (has1) acc1[r] = fmaf(xv[j], wq1[j], acc1[r]);
                            }
                        }
                    }
                };
                run_q(std::integral_constant<uint32_t, 0u>{});
                run_q(std::integral_constant<uint32_t, 1u>{});
                run_q(std::integral_constant<uint32_t, 2u>{});
                run_q(std::integral_constant<uint32_t, 3u>{});
            }
        }
        __syncthreads();
    }

    if (!has0) {
        BE_PDL_TAIL();
        return;
    }

    #pragma unroll
    for (uint32_t r = 0u; r < MAX_M; ++r) {
        const float sum0 = bw_warp_sum_rn(acc0[r]);
        float sum1 = 0.0f;
        if constexpr (ROWS_PER_WARP == 2u) sum1 = bw_warp_sum_rn(acc1[r]);
        if (lane == 0u && r < d.m) {
            if constexpr (F32_IO) {
                float* yo = reinterpret_cast<float*>(d.out) + static_cast<size_t>(r) * d.n;
                yo[col0] = sum0;
                if constexpr (ROWS_PER_WARP == 2u) {
                    if (has1) yo[col1] = sum1;
                }
            } else {
                __nv_bfloat16* yo = reinterpret_cast<__nv_bfloat16*>(d.out) + static_cast<size_t>(r) * d.n;
                yo[col0] = f32_to_bf16_rn_exact(sum0);
                if constexpr (ROWS_PER_WARP == 2u) {
                    if (has1) yo[col1] = f32_to_bf16_rn_exact(sum1);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Law-7 Row-Invariant Compact 4/6/8-Bit Affine GEMV Dispatcher (gs = 32/64/128, 0-ULP M=1 == M=2..=16):
 * On 188-SM RTX PRO 6000 (1,792 GB/s GDDR7), keeps LM head in compact 4/6/8-bit Affine (2.46-3.9x fewer
 * GDDR7 bytes than BF16 across all 4 LM-head calls of a D=3 Native MTP cycle). */
template <bool F32_IO = false>
inline void blackwell_launch_affine_gemv_pdl_impl(
    cudaStream_t stream, bool enable_pdl, uint32_t bits, const BlackwellAffineGemvDesc& d)
{
    if (d.m == 0u || d.m > 16u || d.n == 0u || d.k == 0u || (d.k & 31u) != 0u) return;
    auto launch_bm = [&](auto b_tag, auto m_tag) {
        constexpr uint32_t B = decltype(b_tag)::value;
        constexpr uint32_t MAX_M = decltype(m_tag)::value;
        if (d.n >= 1024u) {
            be_launch_pdl(stream, dim3((d.n + 7u) / 8u), dim3(128u), 0u, enable_pdl,
                          k_blackwell_affine_gemv_pdl<B, MAX_M, 4u, 2u, F32_IO>, d);
        } else if (d.n >= 256u) {
            be_launch_pdl(stream, dim3((d.n + 3u) / 4u), dim3(128u), 0u, enable_pdl,
                          k_blackwell_affine_gemv_pdl<B, MAX_M, 4u, 1u, F32_IO>, d);
        } else {
            be_launch_pdl(stream, dim3(d.n), dim3(32u), 0u, enable_pdl,
                          k_blackwell_affine_gemv_pdl<B, MAX_M, 1u, 1u, F32_IO>, d);
        }
    };
    auto launch_b = [&](auto b_tag) {
        if (d.m == 1u)      launch_bm(b_tag, std::integral_constant<uint32_t, 1u>{});
        else if (d.m <= 4u) launch_bm(b_tag, std::integral_constant<uint32_t, 4u>{});
        else if (d.m <= 8u) launch_bm(b_tag, std::integral_constant<uint32_t, 8u>{});
        else                launch_bm(b_tag, std::integral_constant<uint32_t, 16u>{});
    };
    if (bits == 4u)      launch_b(std::integral_constant<uint32_t, 4u>{});
    else if (bits == 6u) launch_b(std::integral_constant<uint32_t, 6u>{});
    else if (bits == 8u) launch_b(std::integral_constant<uint32_t, 8u>{});
}

inline void blackwell_launch_affine_gemv_pdl(
    cudaStream_t stream, bool enable_pdl, uint32_t bits, const BlackwellAffineGemvDesc& d)
{
    blackwell_launch_affine_gemv_pdl_impl<false>(stream, enable_pdl, bits, d);
}

inline void blackwell_launch_affine_gemv_f32io_pdl(
    cudaStream_t stream, bool enable_pdl, uint32_t bits, const BlackwellAffineGemvDesc& d)
{
    blackwell_launch_affine_gemv_pdl_impl<true>(stream, enable_pdl, bits, d);
}

/* ---- Wave S52 Zero-Host-Sync GPU-Resident VRAM PLE 64-Bit Hash + Multi-Shard Gather ---- */
struct BlackwellPleVramHashDesc {
    const int32_t* ids;      /* [n_tokens] */
    int32_t* ssm;            /* [ngram_n - 1] recurrent history updated in-place */
    int32_t* journal_ssm;    /* nullable [n_tokens, ngram_n - 1] */
    int32_t* ckpt_ssm;       /* nullable [num_points, ngram_n - 1] */
    uint32_t* global_rows;   /* [n_tokens * (ngram_n - 1) * heads] */
    int32_t* compact_ids;    /* nullable [n_tokens * (ngram_n - 1) * heads] */
    int64_t multipliers[8];
    int64_t sizes[64];
    int64_t offsets[64];
    uint32_t point_offsets[16];
    uint32_t n_tokens;
    uint32_t ngram_n;        /* 2..=8 */
    uint32_t heads;
    int32_t eos;
    uint32_t is_unsigned;
    uint32_t has_journal;
    uint32_t num_points;
    uint32_t pad;
};

/* Zero-stack-frame 1-CTA (`Block = 256`) EOS-segmented 64-bit PLE N-gram hasher:
 * Copies constant-indexed `__grid_constant__` tables into SMEM and computes shifted tokens inline
 * in scalar registers -> guaranteed `0 bytes stack frame, 0 bytes spill` under `ptxas -v`! */
__global__ __launch_bounds__(256, 2) void k_blackwell_ple_vram_hash_history(
    const __grid_constant__ BlackwellPleVramHashDesc d)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_prev[8];
    __shared__ int64_t s_mult[8];
    __shared__ int64_t s_sizes[64];
    __shared__ int64_t s_offsets[64];
    __shared__ uint32_t s_pts[16];

    const uint32_t tid = threadIdx.x;
    if (d.ngram_n < 2u || d.ngram_n > 8u) return;
    const uint32_t keep = d.ngram_n - 1u;

    if (tid < keep) s_prev[tid] = d.ssm[tid];
    if (tid == 0u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_mult[i] = d.multipliers[i];
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            s_sizes[i] = d.sizes[i];
            s_offsets[i] = d.offsets[i];
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_pts[i] = d.point_offsets[i];
    }
    __syncthreads();

    auto history_at = [&](uint32_t idx) -> int32_t {
        return (idx < keep) ? s_prev[idx] : d.ids[idx - keep];
    };

    const uint32_t num_hash_heads = keep * d.heads;
    for (uint32_t tok = tid; tok < d.n_tokens; tok += 256u) {
        const uint32_t t = keep + tok;
        const int32_t tok0 = history_at(t);
        uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(tok0)) *
                         static_cast<uint64_t>(s_mult[0]);

        for (uint32_t pos = 1u; pos < d.ngram_n; ++pos) {
            bool saw_eos = false;
            for (uint32_t k = t - pos; k < t; ++k) {
                if (history_at(k) == d.eos) {
                    saw_eos = true;
                    break;
                }
            }
            const int32_t sh_tok = (!saw_eos) ? history_at(t - pos) : d.eos;
            mixed ^= static_cast<uint64_t>(static_cast<int64_t>(sh_tok)) *
                     static_cast<uint64_t>(s_mult[pos]);

            for (uint32_t j = 0u; j < d.heads; ++j) {
                const uint32_t h = (pos - 1u) * d.heads + j;
                const int64_t sz = s_sizes[h];
                int64_t slot;
                if (d.is_unsigned != 0u) {
                    slot = static_cast<int64_t>(mixed % static_cast<uint64_t>(sz));
                } else {
                    const int64_t sm = static_cast<int64_t>(mixed);
                    const int64_t rem = sm % sz;
                    slot = (rem < 0ll) ? (rem + sz) : rem;
                }
                const uint32_t out_idx = tok * num_hash_heads + h;
                d.global_rows[out_idx] = static_cast<uint32_t>(slot + s_offsets[h]);
                if (d.compact_ids) d.compact_ids[out_idx] = static_cast<int32_t>(out_idx);
            }
        }

        if (d.has_journal != 0u && d.journal_ssm) {
            for (uint32_t k = 0u; k < keep; ++k) {
                d.journal_ssm[tok * keep + k] = history_at(tok + 1u + k);
            }
        }
    }

    if (d.num_points > 0u && d.ckpt_ssm) {
        for (uint32_t pi = tid; pi < d.num_points; pi += 256u) {
            const uint32_t off = s_pts[pi];
            for (uint32_t k = 0u; k < keep; ++k) {
                d.ckpt_ssm[pi * keep + k] = history_at(off + k);
            }
        }
    }
    __syncthreads();

    if (tid < keep) {
        d.ssm[tid] = history_at(d.n_tokens + tid);
    }
}

/* Scalar-field-only multi-shard gather descriptor (zero struct arrays -> 0 bytes stack frame!) */
struct BlackwellPleVramGatherDesc {
    const uint32_t* global_rows;  /* [total_rows] */
    const uint32_t* shard_starts; /* nullable when uniform_per > 0 */
    const uint32_t* shard_ends;   /* nullable when uniform_per > 0 */
    const void* const* part_ptrs; /* [num_shards * num_parts] device pointers */
    uint8_t* dst0;
    uint8_t* dst1;
    uint8_t* dst2;
    uint8_t* dst3;
    uint32_t total_rows;
    uint32_t num_shards;
    uint32_t num_parts;           /* 1..=4 */
    uint32_t uniform_per;         /* >0 for O(1) division, 0 for binary search */
    uint32_t rb0, rb1, rb2, rb3;
};

__global__ __launch_bounds__(128, 4) void k_blackwell_ple_vram_gather_parts(
    const __grid_constant__ BlackwellPleVramGatherDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t part = blockIdx.y;
    if (part >= d.num_parts || part >= 4u) return;

    uint8_t* dst_base = (part == 0u) ? d.dst0 : ((part == 1u) ? d.dst1 : ((part == 2u) ? d.dst2 : d.dst3));
    const uint32_t rb = (part == 0u) ? d.rb0 : ((part == 1u) ? d.rb1 : ((part == 2u) ? d.rb2 : d.rb3));
    if (dst_base == nullptr || rb == 0u) return;

    for (uint32_t r = blockIdx.x; r < d.total_rows; r += gridDim.x) {
        const uint32_t row = __ldg(&d.global_rows[r]);
        uint32_t shard_idx = 0u;
        uint32_t local_row = 0u;
        if (d.uniform_per > 0u) {
            shard_idx = row / d.uniform_per;
            local_row = row - shard_idx * d.uniform_per;
        } else {
            uint32_t lo = 0u, hi = d.num_shards;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1u;
                if (__ldg(&d.shard_ends[mid]) <= row) lo = mid + 1u;
                else hi = mid;
            }
            shard_idx = lo;
            local_row = (shard_idx < d.num_shards) ? (row - __ldg(&d.shard_starts[shard_idx])) : 0u;
        }
        if (shard_idx >= d.num_shards) continue;

        const uint8_t* src = static_cast<const uint8_t*>(
            d.part_ptrs[static_cast<size_t>(shard_idx) * d.num_parts + part]) +
            static_cast<size_t>(local_row) * rb;
        uint8_t* dst = dst_base + static_cast<size_t>(r) * rb;

        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15ull) == 0ull &&
            ((rb & 15u) == 0u)) {
            const uint32_t n16 = rb >> 4u;
            for (uint32_t i = threadIdx.x; i < n16; i += 128u) {
                reinterpret_cast<uint4*>(dst)[i] = bw_ld_stream_u4(reinterpret_cast<const uint4*>(src) + i);
            }
        } else if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3ull) == 0ull &&
                   ((rb & 3u) == 0u)) {
            const uint32_t n4 = rb >> 2u;
            for (uint32_t i = threadIdx.x; i < n4; i += 128u) {
                reinterpret_cast<uint32_t*>(dst)[i] = load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(src), i);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < rb; i += 128u) dst[i] = __ldg(&src[i]);
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * Wave S53: Zero-Host-Sync Strided cuBLAS MoE Prefill + m16n8k16 TC Overflow Tail
 *           & Native sm_120a (RTX PRO 6000, 188 SMs, 1,792 GB/s GDDR7) Block-Scaled MMA
 * ============================================================================ */

static constexpr uint32_t kBlackwellMoeOvfFlag = 0x40000000u;

struct __align__(16) BlackwellMoeStridedHeader {
    uint32_t num_ovf_routes;
    uint32_t num_ovf_tiles;
    uint32_t pad0;
    uint32_t pad1;
};

struct __align__(16) BlackwellMoeOverflowTile16 {
    uint16_t expert;
    uint16_t count;      /* 1..16 valid overflow routes in this tile */
    uint32_t ovf_base;   /* base row in mid_ovf / down_ovf */
    uint32_t tokens[16]; /* source token index = route / top_k */
    uint32_t pad[2];
};

struct BlackwellMoeGroupStridedDesc {
    const int32_t* ids;                    /* [routes] */
    uint32_t* strided_counts;              /* [experts] */
    int32_t* strided_tokens;               /* [experts * strided_cap] nullable when strided_cap == 0 */
    int32_t* route_loc;                    /* [routes]: >=0 strided slot, (kBlackwellMoeOvfFlag|ovf) overflow slot, -1 invalid */
    BlackwellMoeStridedHeader* hdr;        /* device-only overflow counters (ZERO host readback!) */
    BlackwellMoeOverflowTile16* ovf_tiles; /* [max_ovf_tiles] */
    uint32_t routes;
    uint32_t experts;                      /* <= 2048 */
    uint32_t top_k;
    uint32_t strided_cap;
};

__global__ __launch_bounds__(256, 2) void k_blackwell_moe_group_strided(
    const __grid_constant__ BlackwellMoeGroupStridedDesc d)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[2048];
    __shared__ uint32_t s_cur[2048];
    __shared__ uint32_t s_ovf_off[2048];
    __shared__ uint32_t s_tile_off[2048];

    const uint32_t tid = threadIdx.x;
    if (d.experts == 0u || d.experts > 2048u || d.top_k == 0u) {
        if (tid == 0u && d.hdr) {
            d.hdr->num_ovf_routes = 0u;
            d.hdr->num_ovf_tiles = 0u;
        }
        BE_PDL_TAIL();
        return;
    }

    for (uint32_t e = tid; e < d.experts; e += 256u) {
        s_cnt[e] = 0u;
        s_cur[e] = 0u;
    }
    __syncthreads();

    for (uint32_t r = tid; r < d.routes; r += 256u) {
        const int32_t id = d.ids[r];
        if (id >= 0 && static_cast<uint32_t>(id) < d.experts) {
            atomicAdd(&s_cnt[static_cast<uint32_t>(id)], 1u);
        }
    }
    __syncthreads();

    if (tid < 32u) {
        uint32_t carry_ovf = 0u;
        uint32_t carry_tiles = 0u;
        for (uint32_t base = 0u; base < d.experts; base += 32u) {
            const uint32_t e = base + tid;
            const uint32_t cnt = (e < d.experts) ? s_cnt[e] : 0u;
            const uint32_t sc = (cnt < d.strided_cap) ? cnt : d.strided_cap;
            const uint32_t ovf = cnt - sc;
            const uint32_t nt = (ovf + 15u) >> 4u;

            uint32_t scan_ovf = ovf;
            uint32_t scan_nt = nt;
            #pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t u_ovf = __shfl_up_sync(0xffffffffu, scan_ovf, static_cast<int>(off));
                const uint32_t u_nt  = __shfl_up_sync(0xffffffffu, scan_nt, static_cast<int>(off));
                if (tid >= off) {
                    scan_ovf += u_ovf;
                    scan_nt  += u_nt;
                }
            }
            if (e < d.experts) {
                if (d.strided_counts) d.strided_counts[e] = sc;
                s_ovf_off[e]  = carry_ovf + (scan_ovf - ovf);
                s_tile_off[e] = carry_tiles + (scan_nt - nt);
            }
            carry_ovf   += __shfl_sync(0xffffffffu, scan_ovf, 31);
            carry_tiles += __shfl_sync(0xffffffffu, scan_nt, 31);
        }
        if (tid == 0u && d.hdr) {
            d.hdr->num_ovf_routes = carry_ovf;
            d.hdr->num_ovf_tiles  = carry_tiles;
            d.hdr->pad0 = 0u;
            d.hdr->pad1 = 0u;
        }
    }
    __syncthreads();

    for (uint32_t e = tid; e < d.experts; e += 256u) {
        const uint32_t cnt = s_cnt[e];
        if (cnt > d.strided_cap) {
            const uint32_t ovf = cnt - d.strided_cap;
            const uint32_t nt = (ovf + 15u) >> 4u;
            const uint32_t t_base = s_tile_off[e];
            const uint32_t r_base = s_ovf_off[e];
            for (uint32_t ti = 0u; ti < nt; ++ti) {
                const uint32_t rem = ovf - ti * 16u;
                d.ovf_tiles[t_base + ti].expert   = static_cast<uint16_t>(e);
                d.ovf_tiles[t_base + ti].count    = static_cast<uint16_t>(rem < 16u ? rem : 16u);
                d.ovf_tiles[t_base + ti].ovf_base = r_base + ti * 16u;
            }
        }
    }
    __syncthreads();

    /* Deterministic Warp-0 __match_any_sync route scatter: assigns strided & overflow slots in
     * strictly increasing route order 0..routes-1 so eager runs and CUDA Graph replays are 0-ULP identical! */
    if (tid < 32u) {
        for (uint32_t r0 = 0u; r0 < d.routes; r0 += 32u) {
            const uint32_t r = r0 + tid;
            const int32_t id = (r < d.routes) ? d.ids[r] : -1;
            const bool valid = (id >= 0 && static_cast<uint32_t>(id) < d.experts);
            const unsigned active_mask = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const uint32_t e = static_cast<uint32_t>(id);
                const unsigned same_e = __match_any_sync(active_mask, e);
                const uint32_t lane_rank = static_cast<uint32_t>(__popc(same_e & ((1u << tid) - 1u)));
                const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(same_e)) - 1);
                uint32_t base_idx = 0u;
                if (tid == leader) {
                    base_idx = s_cur[e];
                    s_cur[e] = base_idx + static_cast<uint32_t>(__popc(same_e));
                }
                base_idx = __shfl_sync(same_e, base_idx, static_cast<int>(leader));
                const uint32_t idx = base_idx + lane_rank;
                const uint32_t tok = r / d.top_k;
                if (idx < d.strided_cap) {
                    const uint32_t sloc = e * d.strided_cap + idx;
                    if (d.strided_tokens) d.strided_tokens[sloc] = static_cast<int32_t>(tok);
                    d.route_loc[r] = static_cast<int32_t>(sloc);
                } else {
                    const uint32_t oidx = idx - d.strided_cap;
                    const uint32_t govf = s_ovf_off[e] + oidx;
                    const uint32_t tidx = s_tile_off[e] + (oidx >> 4u);
                    d.ovf_tiles[tidx].tokens[oidx & 15u] = tok;
                    d.route_loc[r] = static_cast<int32_t>(kBlackwellMoeOvfFlag | govf);
                }
            } else if (r < d.routes) {
                d.route_loc[r] = -1;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

struct BlackwellMoeGatherStridedDesc {
    const __nv_bfloat16* x;          /* [tokens, hidden] */
    const uint32_t* strided_counts;  /* [experts] */
    const int32_t* strided_tokens;   /* [experts * strided_cap] */
    __nv_bfloat16* x_strided;        /* [experts * strided_cap, hidden] */
    uint32_t experts;
    uint32_t strided_cap;
    uint32_t hidden;
};

__global__ __launch_bounds__(256, 4) void k_blackwell_moe_gather_strided_bf16(
    const __grid_constant__ BlackwellMoeGatherStridedDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t total_slots = d.experts * d.strided_cap;
    if (d.strided_cap == 0u || total_slots == 0u || d.hidden == 0u) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t g8 = d.hidden >> 3u;
    const bool aligned8 = ((d.hidden & 7u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(d.x) | reinterpret_cast<uintptr_t>(d.x_strided)) & 15ull) == 0ull);

    for (uint32_t sloc = blockIdx.x; sloc < total_slots; sloc += gridDim.x) {
        const uint32_t e = sloc / d.strided_cap;
        const uint32_t slot = sloc - e * d.strided_cap;
        __nv_bfloat16* dst = d.x_strided + static_cast<size_t>(sloc) * d.hidden;
        if (slot < __ldg(&d.strided_counts[e])) {
            const uint32_t tok = static_cast<uint32_t>(__ldg(&d.strided_tokens[sloc]));
            const __nv_bfloat16* src = d.x + static_cast<size_t>(tok) * d.hidden;
            if (aligned8) {
                for (uint32_t i = threadIdx.x; i < g8; i += 256u) {
                    reinterpret_cast<uint4*>(dst)[i] = __ldg(reinterpret_cast<const uint4*>(src) + i);
                }
            } else {
                for (uint32_t c = threadIdx.x; c < d.hidden; c += 256u) dst[c] = src[c];
            }
        } else {
            if (aligned8) {
                for (uint32_t i = threadIdx.x; i < g8; i += 256u) {
                    reinterpret_cast<uint4*>(dst)[i] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                for (uint32_t c = threadIdx.x; c < d.hidden; c += 256u) dst[c] = f32_to_bf16_rn_exact(0.0f);
            }
        }
    }
    BE_PDL_TAIL();
}

__device__ __forceinline__ uint32_t bw_load_bf16x2_tail_u32(
    const __nv_bfloat16* row, uint32_t k0, uint32_t k_len)
{
    if (k0 + 2u <= k_len && ((reinterpret_cast<uintptr_t>(row + k0) & 3ull) == 0ull)) {
        return load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(row + k0), 0u);
    }
    const uint16_t lo = (k0 < k_len) ? *reinterpret_cast<const uint16_t*>(row + k0) : 0u;
    const uint16_t hi = (k0 + 1u < k_len) ? *reinterpret_cast<const uint16_t*>(row + k0 + 1u) : 0u;
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

struct BlackwellMoeOverflowGateUpDesc {
    const __nv_bfloat16* x;                       /* [tokens, hidden] */
    const __nv_bfloat16* gate_up_w;               /* [experts, 2 * inter, hidden] */
    const BlackwellMoeStridedHeader* hdr;         /* device-resident num_ovf_tiles */
    const BlackwellMoeOverflowTile16* ovf_tiles;  /* [max_ovf_tiles] */
    __nv_bfloat16* mid_ovf;                       /* [max_ovf_routes, inter] */
    uint32_t hidden;
    uint32_t inter;
};

/* Device-predicated m16n8k16 BF16 Tensor-Core MoE Overflow Gate+Up+SiLU (0 host sync, 0 token drops):
 * Grid: [ceil(inter / 32), max_ovf_tiles, 1], Block: 128 (4 warps x 8 inter cols/warp = 32 cols/CTA). */
__global__ __launch_bounds__(128, 3) void k_blackwell_moe_overflow_gate_up_silu_bf16(
    const __grid_constant__ BlackwellMoeOverflowGateUpDesc d)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_x[16][72];
    __shared__ uint32_t s_toks[16];
    __shared__ uint32_t s_meta[3];

    const uint32_t tile_idx = blockIdx.y;
    if (!d.hdr || tile_idx >= d.hdr->num_ovf_tiles) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;

    if (tid < 16u) {
        s_toks[tid] = __ldg(&d.ovf_tiles[tile_idx].tokens[tid]);
        if (tid == 0u) {
            s_meta[0] = static_cast<uint32_t>(__ldg(&d.ovf_tiles[tile_idx].expert));
            s_meta[1] = static_cast<uint32_t>(__ldg(&d.ovf_tiles[tile_idx].count));
            s_meta[2] = __ldg(&d.ovf_tiles[tile_idx].ovf_base);
        }
    }
    __syncthreads();

    const uint32_t expert = s_meta[0];
    const uint32_t count = s_meta[1];
    const uint32_t ovf_base = s_meta[2];
    const uint32_t c_base = blockIdx.x * 32u + warp * 8u;
    const uint32_t c_row = c_base + g;
    const bool has_col = (c_row < d.inter);
    const bool x_aligned8 = ((d.hidden & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(d.x) & 15ull) == 0ull);

    const __nv_bfloat16* gate_row = has_col
        ? (d.gate_up_w + (static_cast<size_t>(expert) * 2ull * d.inter + c_row) * d.hidden)
        : nullptr;
    const __nv_bfloat16* up_row = has_col ? (gate_row + static_cast<size_t>(d.inter) * d.hidden) : nullptr;

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const uint32_t lr = tid >> 3u;         /* 0..15 */
    const uint32_t lc = (tid & 7u) << 3u;  /* 0, 8, .. 56 */

    for (uint32_t k_base = 0u; k_base < d.hidden; k_base += 64u) {
        uint4 qx = make_uint4(0u, 0u, 0u, 0u);
        if (lr < count && k_base + lc < d.hidden) {
            const __nv_bfloat16* xr = d.x + static_cast<size_t>(s_toks[lr]) * d.hidden;
            qx = (x_aligned8 && (k_base + lc + 8u <= d.hidden))
                ? __ldg(reinterpret_cast<const uint4*>(xr + k_base + lc))
                : bw_load_bf16x8_tail_ldg(xr, k_base + lc, d.hidden);
        }
        *reinterpret_cast<uint4*>(&s_x[lr][lc]) = qx;
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            if (k_base + ks < d.hidden) {
                uint32_t a[4];
                bw_ldmatrix_x4(a, &s_x[lane & 15u][ks + (lane >> 4u) * 8u]);
                uint32_t b_g[2] = { 0u, 0u };
                uint32_t b_u[2] = { 0u, 0u };
                if (has_col) {
                    const uint32_t k0 = k_base + ks + t * 2u;
                    b_g[0] = bw_load_bf16x2_tail_u32(gate_row, k0, d.hidden);
                    b_g[1] = bw_load_bf16x2_tail_u32(gate_row, k0 + 8u, d.hidden);
                    b_u[0] = bw_load_bf16x2_tail_u32(up_row,   k0, d.hidden);
                    b_u[1] = bw_load_bf16x2_tail_u32(up_row,   k0 + 8u, d.hidden);
                }
                bw_mma_m16n8k16_bf16(acc_g, a, b_g);
                bw_mma_m16n8k16_bf16(acc_u, a, b_u);
            }
        }
        __syncthreads();
    }

    const uint32_t r0 = g;
    const uint32_t r1 = g + 8u;
    const uint32_t cc0 = c_base + t * 2u;
    const uint32_t cc1 = cc0 + 1u;
    auto silu_mul_bf16 = [](float gv_raw, float uv_raw) -> __nv_bfloat16 {
        const float gv = round_bf16_f32(gv_raw);
        const float uv = round_bf16_f32(uv_raw);
        return f32_to_bf16_rn_exact((gv / (1.0f + expf(-gv))) * uv);
    };
    if (r0 < count && cc0 < d.inter) {
        d.mid_ovf[static_cast<size_t>(ovf_base + r0) * d.inter + cc0] = silu_mul_bf16(acc_g[0], acc_u[0]);
    }
    if (r0 < count && cc1 < d.inter) {
        d.mid_ovf[static_cast<size_t>(ovf_base + r0) * d.inter + cc1] = silu_mul_bf16(acc_g[1], acc_u[1]);
    }
    if (r1 < count && cc0 < d.inter) {
        d.mid_ovf[static_cast<size_t>(ovf_base + r1) * d.inter + cc0] = silu_mul_bf16(acc_g[2], acc_u[2]);
    }
    if (r1 < count && cc1 < d.inter) {
        d.mid_ovf[static_cast<size_t>(ovf_base + r1) * d.inter + cc1] = silu_mul_bf16(acc_g[3], acc_u[3]);
    }
    BE_PDL_TAIL();
}

struct BlackwellMoeOverflowDownDesc {
    const __nv_bfloat16* mid_ovf;                 /* [max_ovf_routes, inter] */
    const __nv_bfloat16* down_w;                  /* [experts, hidden, inter] */
    const BlackwellMoeStridedHeader* hdr;         /* device-resident num_ovf_tiles */
    const BlackwellMoeOverflowTile16* ovf_tiles;  /* [max_ovf_tiles] */
    __nv_bfloat16* down_ovf;                      /* [max_ovf_routes, hidden] */
    uint32_t hidden;
    uint32_t inter;
};

/* Device-predicated m16n8k16 BF16 Tensor-Core MoE Overflow Down Projection:
 * Grid: [ceil(hidden / 64), max_ovf_tiles, 1], Block: 128 (4 warps x 16 cols/warp = 64 cols/CTA). */
__global__ __launch_bounds__(128, 3) void k_blackwell_moe_overflow_down_bf16(
    const __grid_constant__ BlackwellMoeOverflowDownDesc d)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_mid[16][72];
    __shared__ uint32_t s_meta[3];

    const uint32_t tile_idx = blockIdx.y;
    if (!d.hdr || tile_idx >= d.hdr->num_ovf_tiles) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;

    if (tid == 0u) {
        s_meta[0] = static_cast<uint32_t>(__ldg(&d.ovf_tiles[tile_idx].expert));
        s_meta[1] = static_cast<uint32_t>(__ldg(&d.ovf_tiles[tile_idx].count));
        s_meta[2] = __ldg(&d.ovf_tiles[tile_idx].ovf_base);
    }
    __syncthreads();

    const uint32_t expert = s_meta[0];
    const uint32_t count = s_meta[1];
    const uint32_t ovf_base = s_meta[2];
    const uint32_t c_base0 = blockIdx.x * 64u + warp * 16u;
    const uint32_t c_base1 = c_base0 + 8u;
    const bool has_c0 = (c_base0 + g < d.hidden);
    const bool has_c1 = (c_base1 + g < d.hidden);
    const bool mid_aligned8 = ((d.inter & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(d.mid_ovf) & 15ull) == 0ull);

    const __nv_bfloat16* w_row0 = has_c0
        ? (d.down_w + (static_cast<size_t>(expert) * d.hidden + c_base0 + g) * d.inter)
        : nullptr;
    const __nv_bfloat16* w_row1 = has_c1
        ? (d.down_w + (static_cast<size_t>(expert) * d.hidden + c_base1 + g) * d.inter)
        : nullptr;

    float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const uint32_t lr = tid >> 3u;
    const uint32_t lc = (tid & 7u) << 3u;

    for (uint32_t k_base = 0u; k_base < d.inter; k_base += 64u) {
        uint4 qm = make_uint4(0u, 0u, 0u, 0u);
        if (lr < count && k_base + lc < d.inter) {
            const __nv_bfloat16* mr = d.mid_ovf + static_cast<size_t>(ovf_base + lr) * d.inter;
            qm = (mid_aligned8 && (k_base + lc + 8u <= d.inter))
                ? __ldg(reinterpret_cast<const uint4*>(mr + k_base + lc))
                : bw_load_bf16x8_tail_ldg(mr, k_base + lc, d.inter);
        }
        *reinterpret_cast<uint4*>(&s_mid[lr][lc]) = qm;
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            if (k_base + ks < d.inter) {
                uint32_t a[4];
                bw_ldmatrix_x4(a, &s_mid[lane & 15u][ks + (lane >> 4u) * 8u]);
                const uint32_t k0 = k_base + ks + t * 2u;
                uint32_t b0[2] = { 0u, 0u };
                uint32_t b1[2] = { 0u, 0u };
                if (has_c0) {
                    b0[0] = bw_load_bf16x2_tail_u32(w_row0, k0, d.inter);
                    b0[1] = bw_load_bf16x2_tail_u32(w_row0, k0 + 8u, d.inter);
                }
                if (has_c1) {
                    b1[0] = bw_load_bf16x2_tail_u32(w_row1, k0, d.inter);
                    b1[1] = bw_load_bf16x2_tail_u32(w_row1, k0 + 8u, d.inter);
                }
                bw_mma_m16n8k16_bf16(acc0, a, b0);
                bw_mma_m16n8k16_bf16(acc1, a, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t r0 = g;
    const uint32_t r1 = g + 8u;
    auto store_tile = [&](uint32_t cb, const float (&ac)[4]) {
        const uint32_t cc0 = cb + t * 2u;
        const uint32_t cc1 = cc0 + 1u;
        if (r0 < count && cc0 < d.hidden) d.down_ovf[static_cast<size_t>(ovf_base + r0) * d.hidden + cc0] = f32_to_bf16_rn_exact(ac[0]);
        if (r0 < count && cc1 < d.hidden) d.down_ovf[static_cast<size_t>(ovf_base + r0) * d.hidden + cc1] = f32_to_bf16_rn_exact(ac[1]);
        if (r1 < count && cc0 < d.hidden) d.down_ovf[static_cast<size_t>(ovf_base + r1) * d.hidden + cc0] = f32_to_bf16_rn_exact(ac[2]);
        if (r1 < count && cc1 < d.hidden) d.down_ovf[static_cast<size_t>(ovf_base + r1) * d.hidden + cc1] = f32_to_bf16_rn_exact(ac[3]);
    };
    store_tile(c_base0, acc0);
    store_tile(c_base1, acc1);
    BE_PDL_TAIL();
}

struct BlackwellMoeScatterCombineStridedDesc {
    const __nv_bfloat16* down_strided; /* [experts * strided_cap, hidden] */
    const __nv_bfloat16* down_ovf;     /* [max_ovf_routes, hidden] */
    const int32_t* route_loc;          /* [tokens * top_k] */
    const float* router_weights;       /* [tokens * top_k] */
    const __nv_bfloat16* shared;       /* nullable [tokens, hidden] */
    const __nv_bfloat16* shared_gate;  /* nullable [tokens] */
    __nv_bfloat16* out;                /* [tokens, hidden] */
    uint32_t tokens;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t has_shared;               /* 0=none, 1=add shared, 2=add sigmoid(shared_gate)*shared */
};

__global__ __launch_bounds__(256, 4) void k_blackwell_moe_scatter_combine_strided_bf16(
    const __grid_constant__ BlackwellMoeScatterCombineStridedDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t col8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3u;
    const uint32_t tok = blockIdx.y;
    if (col8 >= d.hidden || tok >= d.tokens) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t rbase = tok * d.top_k;
    const bool full8 = (col8 + 8u <= d.hidden) && ((d.hidden & 7u) == 0u);
    float sum[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t s = 0u; s < d.top_k; ++s) {
        const int32_t loc = __ldg(&d.route_loc[rbase + s]);
        const float rw = __ldg(&d.router_weights[rbase + s]);
        if (loc >= 0) {
            const uint32_t uloc = static_cast<uint32_t>(loc);
            const bool is_ovf = (uloc & kBlackwellMoeOvfFlag) != 0u;
            const uint32_t row = uloc & ~kBlackwellMoeOvfFlag;
            const __nv_bfloat16* dp = (is_ovf ? d.down_ovf : d.down_strided) +
                                      static_cast<size_t>(row) * d.hidden + col8;
            if (full8 && ((reinterpret_cast<uintptr_t>(dp) & 15ull) == 0ull)) {
                float dv[8];
                unpack_bf16x8_u4(__ldg(reinterpret_cast<const uint4*>(dp)), dv);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) sum[j] = fmaf(rw, dv[j], sum[j]);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col8 + j < d.hidden) sum[j] = fmaf(rw, bf16_to_f32_exact(dp[j]), sum[j]);
                }
            }
        }
    }

    if (d.has_shared != 0u && d.shared) {
        const float g_scale = (d.has_shared == 2u && d.shared_gate)
            ? (1.0f / (1.0f + expf(-bf16_to_f32_exact(d.shared_gate[tok]))))
            : 1.0f;
        const __nv_bfloat16* sp = d.shared + static_cast<size_t>(tok) * d.hidden + col8;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (col8 + j < d.hidden) sum[j] = fmaf(bf16_to_f32_exact(sp[j]), g_scale, sum[j]);
        }
    }

    __nv_bfloat16* dst = d.out + static_cast<size_t>(tok) * d.hidden + col8;
    if (full8 && ((reinterpret_cast<uintptr_t>(dst) & 15ull) == 0ull)) {
        *reinterpret_cast<uint4*>(dst) = pack_bf16x8_u4(sum);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (col8 + j < d.hidden) dst[j] = f32_to_bf16_rn_exact(sum[j]);
        }
    }
    BE_PDL_TAIL();
}

/* ---- Native sm_120a (RTX PRO 6000, 188 SMs, 1,792 GB/s GDDR7, 128 MiB L2) Block-Scaled MMA ----
 * Uses bank-conflict-free +16B SMEM row padding (sA[64][48], sB[64][48]) + non-volatile 128-bit
 * streaming loads (`bw_ld_stream_u4`) + hardware `QMMA.SF.16832` / `OMMA.SF.16864` on `sm_120a`,
 * with exact BF16 Tensor-Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) fallback on
 * `sm_100a` / `sm_103a` / `sm_103f` so multi-arch fatbins run cleanly on every Blackwell GPU! */

struct BlackwellSm120Mxfp8GemmDesc {
    const uint8_t* a_fp8;      /* [m, k] OCP E4M3 */
    const uint8_t* a_scale;    /* [m, k / 32] OCP UE8M0 */
    const uint8_t* b_fp8;      /* [n, k] OCP E4M3 */
    const uint8_t* b_scale;    /* [n, k / 32] OCP UE8M0 */
    float* out_f32;            /* nullable [m, n] FP32 */
    __nv_bfloat16* out_bf16;   /* nullable [m, n] BF16 */
    uint32_t m;
    uint32_t n;
    uint32_t k;                /* multiple of 32 */
    float alpha;
};

__device__ __forceinline__ uint4 bw_ld_u4_bytes_fallback(const uint8_t* p) {
    auto u32_at = [](const uint8_t* q) -> uint32_t {
        return static_cast<uint32_t>(__ldg(&q[0])) |
               (static_cast<uint32_t>(__ldg(&q[1])) << 8u) |
               (static_cast<uint32_t>(__ldg(&q[2])) << 16u) |
               (static_cast<uint32_t>(__ldg(&q[3])) << 24u);
    };
    return make_uint4(u32_at(p + 0u), u32_at(p + 4u), u32_at(p + 8u), u32_at(p + 12u));
}

__global__ __launch_bounds__(128, 3) void k_blackwell_sm120_mxfp8_gemm(
    const __grid_constant__ BlackwellSm120Mxfp8GemmDesc d)
{
    BE_PDL_ENTRY();
    /* 32 data bytes + 16-byte pad = 48 bytes/row (12 banks/row -> bijection onto 32 SMEM banks!) */
    __shared__ __align__(16) uint8_t sA[64][48];
    __shared__ __align__(16) uint8_t sB[64][48];
    __shared__ __align__(16) uint8_t sSA[64];
    __shared__ __align__(16) uint8_t sSB[64];

    const uint32_t bm = blockIdx.y * 64u;
    const uint32_t bn = blockIdx.x * 64u;
    if (bm >= d.m || bn >= d.n || d.k == 0u || (d.k & 31u) != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1u;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t k_blk = d.k >> 5u;
    const uint32_t lr    = tid >> 1u;
    const uint32_t lc    = (tid & 1u) << 4u;
    const bool a_aligned = ((reinterpret_cast<uintptr_t>(d.a_fp8) & 15ull) == 0ull);
    const bool b_aligned = ((reinterpret_cast<uintptr_t>(d.b_fp8) & 15ull) == 0ull);

    float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            c0[ms][ns] = 0.0f; c1[ms][ns] = 0.0f; c2[ms][ns] = 0.0f; c3[ms][ns] = 0.0f;
        }
    }

    for (uint32_t k0 = 0u; k0 < d.k; k0 += 32u) {
        const uint32_t kc = k0 + lc;
        if (bm + lr < d.m) {
            const uint8_t* ap = d.a_fp8 + static_cast<size_t>(bm + lr) * d.k + kc;
            *reinterpret_cast<uint4*>(&sA[lr][lc]) = a_aligned ? bw_ld_stream_u4(ap) : bw_ld_u4_bytes_fallback(ap);
        } else {
            *reinterpret_cast<uint4*>(&sA[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (bn + lr < d.n) {
            const uint8_t* bp = d.b_fp8 + static_cast<size_t>(bn + lr) * d.k + kc;
            *reinterpret_cast<uint4*>(&sB[lr][lc]) = b_aligned ? bw_ld_stream_u4(bp) : bw_ld_u4_bytes_fallback(bp);
        } else {
            *reinterpret_cast<uint4*>(&sB[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            const uint32_t kb = k0 >> 5u;
            sSA[tid] = (bm + tid < d.m) ? __ldg(&d.a_scale[static_cast<size_t>(bm + tid) * k_blk + kb]) : 0x7Fu;
            sSB[tid] = (bn + tid < d.n) ? __ldg(&d.b_scale[static_cast<size_t>(bn + tid) * k_blk + kb]) : 0x7Fu;
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
        uint32_t a0[2], a1[2], a2[2], a3[2], sa[2];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            const uint32_t r0 = wm * 32u + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            a0[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u]);
            a1[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u]);
            a2[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u + 16u]);
            a3[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u + 16u]);
            sa[ms] = (t < 2u) ? static_cast<uint32_t>(sSA[wm * 32u + ms * 16u + g + (t ? 8u : 0u)]) : 0x7Fu;
        }
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t rn = wn * 32u + ns * 8u + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u + 16u]);
            const uint32_t sb = (t == 0u) ? static_cast<uint32_t>(sSB[rn]) : 0x7Fu;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(c0[0][ns]), "+f"(c1[0][ns]), "+f"(c2[0][ns]), "+f"(c3[0][ns])
                : "r"(a0[0]), "r"(a1[0]), "r"(a2[0]), "r"(a3[0]), "r"(b0), "r"(b1), "r"(sa[0]), "r"(sb));
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(c0[1][ns]), "+f"(c1[1][ns]), "+f"(c2[1][ns]), "+f"(c3[1][ns])
                : "r"(a0[1]), "r"(a1[1]), "r"(a2[1]), "r"(a3[1]), "r"(b0), "r"(b1), "r"(sa[1]), "r"(sb));
        }
#else
        /* Exact BF16 Tensor-Core fallback on sm_100a / sm_103a / sm_103f (E4M3 * UE8M0 -> 3-bit mantissa = lossless in BF16!) */
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            const uint32_t k0_sub = ks + t * 2u;
            uint32_t a_tc[2][4];
            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = wm * 32u + ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const float sa0 = decode_ue8m0_f32(sSA[r0]);
                const float sa1 = decode_ue8m0_f32(sSA[r1]);
                a_tc[ms][0] = bw_gdn_bf16x2(fp8_e4m3_to_f32(sA[r0][k0_sub + 0u]) * sa0, fp8_e4m3_to_f32(sA[r0][k0_sub + 1u]) * sa0);
                a_tc[ms][1] = bw_gdn_bf16x2(fp8_e4m3_to_f32(sA[r1][k0_sub + 0u]) * sa1, fp8_e4m3_to_f32(sA[r1][k0_sub + 1u]) * sa1);
                a_tc[ms][2] = bw_gdn_bf16x2(fp8_e4m3_to_f32(sA[r0][k0_sub + 8u]) * sa0, fp8_e4m3_to_f32(sA[r0][k0_sub + 9u]) * sa0);
                a_tc[ms][3] = bw_gdn_bf16x2(fp8_e4m3_to_f32(sA[r1][k0_sub + 8u]) * sa1, fp8_e4m3_to_f32(sA[r1][k0_sub + 9u]) * sa1);
            }
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t rn = wn * 32u + ns * 8u + g;
                const float sb_f = decode_ue8m0_f32(sSB[rn]);
                const uint32_t b0 = bw_gdn_bf16x2(fp8_e4m3_to_f32(sB[rn][k0_sub + 0u]) * sb_f, fp8_e4m3_to_f32(sB[rn][k0_sub + 1u]) * sb_f);
                const uint32_t b1 = bw_gdn_bf16x2(fp8_e4m3_to_f32(sB[rn][k0_sub + 8u]) * sb_f, fp8_e4m3_to_f32(sB[rn][k0_sub + 9u]) * sb_f);
                mma_m16n8k16_bf16(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns], a_tc[0][0], a_tc[0][1], a_tc[0][2], a_tc[0][3], b0, b1);
                mma_m16n8k16_bf16(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns], a_tc[1][0], a_tc[1][1], a_tc[1][2], a_tc[1][3], b0, b1);
            }
        }
#endif
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = bm + wm * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t cc0 = bn + wn * 32u + ns * 8u + t * 2u;
            const uint32_t cc1 = cc0 + 1u;
            const float v0 = c0[ms][ns] * d.alpha;
            const float v1 = c1[ms][ns] * d.alpha;
            const float v2 = c2[ms][ns] * d.alpha;
            const float v3 = c3[ms][ns] * d.alpha;
            if (d.out_f32) {
                if (r0 < d.m && cc0 < d.n) d.out_f32[static_cast<size_t>(r0) * d.n + cc0] = v0;
                if (r0 < d.m && cc1 < d.n) d.out_f32[static_cast<size_t>(r0) * d.n + cc1] = v1;
                if (r1 < d.m && cc0 < d.n) d.out_f32[static_cast<size_t>(r1) * d.n + cc0] = v2;
                if (r1 < d.m && cc1 < d.n) d.out_f32[static_cast<size_t>(r1) * d.n + cc1] = v3;
            }
            if (d.out_bf16) {
                if (r0 < d.m && cc0 < d.n) d.out_bf16[static_cast<size_t>(r0) * d.n + cc0] = f32_to_bf16_rn_exact(v0);
                if (r0 < d.m && cc1 < d.n) d.out_bf16[static_cast<size_t>(r0) * d.n + cc1] = f32_to_bf16_rn_exact(v1);
                if (r1 < d.m && cc0 < d.n) d.out_bf16[static_cast<size_t>(r1) * d.n + cc0] = f32_to_bf16_rn_exact(v2);
                if (r1 < d.m && cc1 < d.n) d.out_bf16[static_cast<size_t>(r1) * d.n + cc1] = f32_to_bf16_rn_exact(v3);
            }
        }
    }
    BE_PDL_TAIL();
}

struct BlackwellSm120Nvfp4GemmDesc {
    const uint8_t* a_fp4;      /* [m, k / 2] packed E2M1x2 */
    const uint8_t* a_scale;    /* [m, k / 16] UE4M3 */
    const uint8_t* b_fp4;      /* [n, k / 2] packed E2M1x2 */
    const uint8_t* b_scale;    /* [n, k / 16] UE4M3 */
    float* out_f32;            /* nullable [m, n] FP32 */
    __nv_bfloat16* out_bf16;   /* nullable [m, n] BF16 */
    uint32_t m;
    uint32_t n;
    uint32_t k;                /* multiple of 64 */
    float global_scale;
};

/* Branchless register-only E2M1 -> FP32 decode (eliminates 64-byte local stack LUT on sm_100a/103a) */
__device__ __forceinline__ float bw_decode_e2m1_zerostack(uint32_t nib) {
    const uint32_t e = (nib >> 1u) & 3u;
    const uint32_t m = nib & 1u;
    const uint32_t mag2 = (e == 0u) ? m : ((2u | m) << (e - 1u));
    const float v = static_cast<float>(mag2) * 0.5f;
    return (nib & 8u) ? -v : v;
}

struct BlackwellFp8KvQuantDesc {
    const float* src;
    uint8_t* dst_fp8;
    float* dst_scale;
    uint32_t total_groups;
};

__global__ __launch_bounds__(32, 4) void k_blackwell_fp8_kv_quantize(
    const __grid_constant__ BlackwellFp8KvQuantDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t grp = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (grp >= d.total_groups) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t idx = grp * 32u + lane;
    const float v = d.src[idx];
    const float amax = warp_reduce_max(fabsf(v));
    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    d.dst_fp8[idx] = f32_to_fp8_e4m3(v * inv_s);
    if (lane == 0u) d.dst_scale[grp] = scale;
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 3) void k_blackwell_sm120_nvfp4_gemm(
    const __grid_constant__ BlackwellSm120Nvfp4GemmDesc d)
{
    BE_PDL_ENTRY();
    /* 32 data bytes + 16-byte pad = 48 bytes/row (0 SMEM bank conflicts across all 32 warp lanes!) */
    __shared__ __align__(16) uint8_t  sA[64][48];
    __shared__ __align__(16) uint8_t  sB[64][48];
    __shared__ __align__(16) uint32_t sSA[64];
    __shared__ __align__(16) uint32_t sSB[64];

    const uint32_t bm = blockIdx.y * 64u;
    const uint32_t bn = blockIdx.x * 64u;
    if (bm >= d.m || bn >= d.n || d.k == 0u || (d.k & 63u) != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t wm     = warp >> 1u;
    const uint32_t wn     = warp & 1u;
    const uint32_t g      = lane >> 2u;
    const uint32_t t      = lane & 3u;
    const uint32_t k_half = d.k >> 1u;
    const uint32_t k_blk16 = d.k >> 4u;
    const uint32_t lr     = tid >> 1u;
    const uint32_t lc     = (tid & 1u) << 4u;
    const bool a_aligned  = ((reinterpret_cast<uintptr_t>(d.a_fp4) & 15ull) == 0ull);
    const bool b_aligned  = ((reinterpret_cast<uintptr_t>(d.b_fp4) & 15ull) == 0ull);

    float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            c0[ms][ns] = 0.0f; c1[ms][ns] = 0.0f; c2[ms][ns] = 0.0f; c3[ms][ns] = 0.0f;
        }
    }

    for (uint32_t k0 = 0u; k0 < d.k; k0 += 64u) {
        const uint32_t kh = (k0 >> 1u) + lc;
        if (bm + lr < d.m) {
            const uint8_t* ap = d.a_fp4 + static_cast<size_t>(bm + lr) * k_half + kh;
            *reinterpret_cast<uint4*>(&sA[lr][lc]) = a_aligned ? bw_ld_stream_u4(ap) : bw_ld_u4_bytes_fallback(ap);
        } else {
            *reinterpret_cast<uint4*>(&sA[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (bn + lr < d.n) {
            const uint8_t* bp = d.b_fp4 + static_cast<size_t>(bn + lr) * k_half + kh;
            *reinterpret_cast<uint4*>(&sB[lr][lc]) = b_aligned ? bw_ld_stream_u4(bp) : bw_ld_u4_bytes_fallback(bp);
        } else {
            *reinterpret_cast<uint4*>(&sB[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            const uint32_t kb = k0 >> 4u;
            if (bm + tid < d.m) {
                const uint8_t* sp = d.a_scale + static_cast<size_t>(bm + tid) * k_blk16 + kb;
                sSA[tid] = static_cast<uint32_t>(__ldg(&sp[0])) |
                           (static_cast<uint32_t>(__ldg(&sp[1])) << 8u) |
                           (static_cast<uint32_t>(__ldg(&sp[2])) << 16u) |
                           (static_cast<uint32_t>(__ldg(&sp[3])) << 24u);
            } else {
                sSA[tid] = 0u;
            }
            if (bn + tid < d.n) {
                const uint8_t* sp = d.b_scale + static_cast<size_t>(bn + tid) * k_blk16 + kb;
                sSB[tid] = static_cast<uint32_t>(__ldg(&sp[0])) |
                           (static_cast<uint32_t>(__ldg(&sp[1])) << 8u) |
                           (static_cast<uint32_t>(__ldg(&sp[2])) << 16u) |
                           (static_cast<uint32_t>(__ldg(&sp[3])) << 24u);
            } else {
                sSB[tid] = 0u;
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
        uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            const uint32_t r0 = wm * 32u + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            a0[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u]);
            a1[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u]);
            a2[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u + 16u]);
            a3[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u + 16u]);
            sfa[ms] = (t < 2u) ? sSA[wm * 32u + ms * 16u + g + (t ? 8u : 0u)] : 0u;
        }
        const uint16_t z16 = 0u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t rn = wn * 32u + ns * 8u + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u + 16u]);
            const uint32_t sfb = (t == 0u) ? sSB[rn] : 0u;
            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                : "+f"(c0[0][ns]), "+f"(c1[0][ns]), "+f"(c2[0][ns]), "+f"(c3[0][ns])
                : "r"(a0[0]), "r"(a1[0]), "r"(a2[0]), "r"(a3[0]), "r"(b0), "r"(b1),
                  "r"(sfa[0]), "h"(z16), "h"(z16), "r"(sfb), "h"(z16), "h"(z16));
            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                : "+f"(c0[1][ns]), "+f"(c1[1][ns]), "+f"(c2[1][ns]), "+f"(c3[1][ns])
                : "r"(a0[1]), "r"(a1[1]), "r"(a2[1]), "r"(a3[1]), "r"(b0), "r"(b1),
                  "r"(sfa[1]), "h"(z16), "h"(z16), "r"(sfb), "h"(z16), "h"(z16));
        }
#else
        /* Exact BF16 Tensor-Core fallback on sm_100a / sm_103a / sm_103f (E2M1 * UE4M3 -> 4-bit mantissa = lossless in BF16!) */
        #pragma unroll
        for (uint32_t si = 0u; si < 4u; ++si) {
            const uint32_t b_base = si * 8u;
            const uint32_t sh = si * 8u;
            uint32_t a_tc[2][4];
            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = wm * 32u + ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const float sa0 = decode_ue4m3_f32(static_cast<uint8_t>((sSA[r0] >> sh) & 0xffu));
                const float sa1 = decode_ue4m3_f32(static_cast<uint8_t>((sSA[r1] >> sh) & 0xffu));
                const uint8_t p00 = sA[r0][b_base + t],      p01 = sA[r0][b_base + t + 4u];
                const uint8_t p10 = sA[r1][b_base + t],      p11 = sA[r1][b_base + t + 4u];
                a_tc[ms][0] = bw_gdn_bf16x2(bw_decode_e2m1_zerostack(p00 & 15u) * sa0, bw_decode_e2m1_zerostack(p00 >> 4u) * sa0);
                a_tc[ms][1] = bw_gdn_bf16x2(bw_decode_e2m1_zerostack(p10 & 15u) * sa1, bw_decode_e2m1_zerostack(p10 >> 4u) * sa1);
                a_tc[ms][2] = bw_gdn_bf16x2(bw_decode_e2m1_zerostack(p01 & 15u) * sa0, bw_decode_e2m1_zerostack(p01 >> 4u) * sa0);
                a_tc[ms][3] = bw_gdn_bf16x2(bw_decode_e2m1_zerostack(p11 & 15u) * sa1, bw_decode_e2m1_zerostack(p11 >> 4u) * sa1);
            }
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t rn = wn * 32u + ns * 8u + g;
                const float sb_f = decode_ue4m3_f32(static_cast<uint8_t>((sSB[rn] >> sh) & 0xffu));
                const uint8_t q0 = sB[rn][b_base + t], q1 = sB[rn][b_base + t + 4u];
                const uint32_t b0 = bw_gdn_bf16x2(bw_decode_e2m1_zerostack(q0 & 15u) * sb_f, bw_decode_e2m1_zerostack(q0 >> 4u) * sb_f);
                const uint32_t b1 = bw_gdn_bf16x2(bw_decode_e2m1_zerostack(q1 & 15u) * sb_f, bw_decode_e2m1_zerostack(q1 >> 4u) * sb_f);
                mma_m16n8k16_bf16(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns], a_tc[0][0], a_tc[0][1], a_tc[0][2], a_tc[0][3], b0, b1);
                mma_m16n8k16_bf16(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns], a_tc[1][0], a_tc[1][1], a_tc[1][2], a_tc[1][3], b0, b1);
            }
        }
#endif
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = bm + wm * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t cc0 = bn + wn * 32u + ns * 8u + t * 2u;
            const uint32_t cc1 = cc0 + 1u;
            const float v0 = c0[ms][ns] * d.global_scale;
            const float v1 = c1[ms][ns] * d.global_scale;
            const float v2 = c2[ms][ns] * d.global_scale;
            const float v3 = c3[ms][ns] * d.global_scale;
            if (d.out_f32) {
                if (r0 < d.m && cc0 < d.n) d.out_f32[static_cast<size_t>(r0) * d.n + cc0] = v0;
                if (r0 < d.m && cc1 < d.n) d.out_f32[static_cast<size_t>(r0) * d.n + cc1] = v1;
                if (r1 < d.m && cc0 < d.n) d.out_f32[static_cast<size_t>(r1) * d.n + cc0] = v2;
                if (r1 < d.m && cc1 < d.n) d.out_f32[static_cast<size_t>(r1) * d.n + cc1] = v3;
            }
            if (d.out_bf16) {
                if (r0 < d.m && cc0 < d.n) d.out_bf16[static_cast<size_t>(r0) * d.n + cc0] = f32_to_bf16_rn_exact(v0);
                if (r0 < d.m && cc1 < d.n) d.out_bf16[static_cast<size_t>(r0) * d.n + cc1] = f32_to_bf16_rn_exact(v1);
                if (r1 < d.m && cc0 < d.n) d.out_bf16[static_cast<size_t>(r1) * d.n + cc0] = f32_to_bf16_rn_exact(v2);
                if (r1 < d.m && cc1 < d.n) d.out_bf16[static_cast<size_t>(r1) * d.n + cc1] = f32_to_bf16_rn_exact(v3);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 10. Runtime Integration Bridge Kernels (Zero-Spill PDL F32<->BF16, GDN Pack/Post, MoE Pack)
 * ============================================================================ */
__global__ __launch_bounds__(256, 4) void k_bw_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rn_exact(__ldg(src + i));
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_bw_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32_exact(__ldg(src + i));
    BE_PDL_TAIL();
}

struct BlackwellGdnPackInputsDesc {
    const float* qkv_f32;    /* [m, 2*hk*dk + hv*dv] */
    const float* a_f32;      /* [m, hv] */
    const float* b_f32;      /* [m, hv] */
    const float* dt_bias_f32;/* [hv] */
    __nv_bfloat16* q_bf16;   /* [m, hk*dk] */
    __nv_bfloat16* k_bf16;   /* [m, hk*dk] */
    __nv_bfloat16* v_bf16;   /* [m, hv*dv] */
    __nv_bfloat16* a_bf16;   /* [m, hv] */
    __nv_bfloat16* b_bf16;   /* [m, hv] */
    __nv_bfloat16* dtb_bf16; /* [hv] */
    uint32_t m;
    uint32_t q_dim;
    uint32_t v_dim;
    uint32_t hv;
};

__global__ __launch_bounds__(256, 4) void k_bw_gdn_pack_inputs_f32_to_bf16(
    const __grid_constant__ BlackwellGdnPackInputsDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t tok = blockIdx.y;
    if (tok >= d.m) { BE_PDL_TAIL(); return; }
    const uint32_t conv_dim = d.q_dim * 2u + d.v_dim;
    const float* row = d.qkv_f32 + static_cast<size_t>(tok) * conv_dim;
    for (uint32_t c = blockIdx.x * 256u + threadIdx.x; c < conv_dim; c += gridDim.x * 256u) {
        const __nv_bfloat16 bv = f32_to_bf16_rn_exact(__ldg(row + c));
        if (c < d.q_dim) {
            d.q_bf16[static_cast<size_t>(tok) * d.q_dim + c] = bv;
        } else if (c < d.q_dim * 2u) {
            d.k_bf16[static_cast<size_t>(tok) * d.q_dim + (c - d.q_dim)] = bv;
        } else {
            d.v_bf16[static_cast<size_t>(tok) * d.v_dim + (c - d.q_dim * 2u)] = bv;
        }
    }
    if (blockIdx.x == 0u) {
        for (uint32_t h = threadIdx.x; h < d.hv; h += 256u) {
            const size_t gi = static_cast<size_t>(tok) * d.hv + h;
            d.a_bf16[gi] = f32_to_bf16_rn_exact(__ldg(d.a_f32 + gi));
            d.b_bf16[gi] = f32_to_bf16_rn_exact(__ldg(d.b_f32 + gi));
            if (tok == 0u) d.dtb_bf16[h] = f32_to_bf16_rn_exact(__ldg(d.dt_bias_f32 + h));
        }
    }
    BE_PDL_TAIL();
}

struct BlackwellGdnPostNormDesc {
    const __nv_bfloat16* y_bf16; /* [m, hv, dv] */
    const float* z_gate;         /* [m, hv * dv] */
    const float* norm_w;         /* nullable [dv] */
    float* out_f32;              /* [m, hv * dv] */
    uint32_t m;
    uint32_t hv;
    uint32_t dv;
    float norm_eps;
};

__global__ __launch_bounds__(256, 4) void k_bw_gdn_post_rmsnorm_silu_bf16_to_f32(
    const __grid_constant__ BlackwellGdnPostNormDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t tok = blockIdx.y;
    const uint32_t h   = blockIdx.x;
    if (tok >= d.m || h >= d.hv) { BE_PDL_TAIL(); return; }
    const uint32_t tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(tok) * d.hv + h) * d.dv;
    float ss = 0.0f;
    for (uint32_t c = tid; c < d.dv; c += 256u) {
        const float yv = bf16_to_f32_exact(__ldg(d.y_bf16 + base + c));
        ss = fmaf(yv, yv, ss);
    }
    ss = bw_block_sum_warps(ss, s_red, 8u);
    const float inv_rms = rsqrtf(ss / static_cast<float>(d.dv) + d.norm_eps);
    for (uint32_t c = tid; c < d.dv; c += 256u) {
        const float yv = bf16_to_f32_exact(__ldg(d.y_bf16 + base + c));
        const float nw = d.norm_w ? __ldg(d.norm_w + c) : 1.0f;
        const float zv = __ldg(d.z_gate + base + c);
        const float silu_z = zv / (1.0f + expf(-zv));
        d.out_f32[base + c] = (yv * inv_rms * nw) * silu_z;
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_bw_pack_moe_experts_bf16(
    void* const* __restrict__ gate_ptrs,
    void* const* __restrict__ up_ptrs,
    void* const* __restrict__ down_ptrs,
    __nv_bfloat16* __restrict__ dst_gu,   /* [E, 2 * inter, H] */
    __nv_bfloat16* __restrict__ dst_dn,   /* [E, H, inter] */
    uint32_t num_experts,
    uint32_t hidden,
    uint32_t inter)
{
    const uint32_t eid = blockIdx.y;
    if (eid >= num_experts) return;
    const size_t n_elem = static_cast<size_t>(inter) * hidden;
    const __nv_bfloat16* src_g = reinterpret_cast<const __nv_bfloat16*>(gate_ptrs[eid]);
    const __nv_bfloat16* src_u = reinterpret_cast<const __nv_bfloat16*>(up_ptrs[eid]);
    const __nv_bfloat16* src_d = reinterpret_cast<const __nv_bfloat16*>(down_ptrs[eid]);
    __nv_bfloat16* dg = dst_gu + (static_cast<size_t>(eid) * 2ull) * n_elem;
    __nv_bfloat16* du = dst_gu + (static_cast<size_t>(eid) * 2ull + 1ull) * n_elem;
    __nv_bfloat16* dd = dst_dn + static_cast<size_t>(eid) * n_elem;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x; i < n_elem; i += static_cast<size_t>(gridDim.x) * 256u) {
        dg[i] = src_g[i];
        du[i] = src_u[i];
        dd[i] = src_d[i];
    }
}

} // namespace bloodengine::blackwell
