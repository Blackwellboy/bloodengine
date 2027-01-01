/*
 * spark_staged_state_vmm.cuh — Clean-Room NVIDIA DGX Spark (sm_121a) Wide Linear Verify
 *                              State Staging, O(1) 2:1 Compressed-KV Carry Journal,
 *                              Double-Buffered Recurrent State Commit, and Dynamic CUDA
 *                              Driver VMM Elastic Slab Pool.
 *
 * Components (`namespace bloodengine::spark::staged_vmm`):
 *   A. Per-Pass Staged-SWA Ring & Collision-Free O(1) Tail Scatter (M <= 2,048,
 *      W_swa in {128, 512, 2048, 4096} and arbitrary positive W_swa):
 *        - `k_staged_swa_write_bf16`         : Contiguous per-pass staging (live ring untouched)
 *        - `k_staged_swa_gather_causal_bf16` : Exact 0-ULP causal window gather across
 *                                              [max(0, pos - W_swa + 1) .. pos]
 *        - `k_staged_swa_commit_tail_bf16`   : Collision-free O(min(e, W_swa)) multi-layer
 *                                              surviving-tail scatter (zero rollback copy)
 *   B. O(1) 2:1 Stride-Compressed KV Carry Journal & Double-Buffered Recurrent Commit:
 *        - `k_carry21_journal_save_bf16`     : Compact <= (M+1)/2 even-position journal
 *        - `k_carry21_commit_bf16`           : O(1) pending half-pair carry recovery (e == 0 safe)
 *        - `k_recurrent_snap_save_f32`       : Batched 128-bit recurrent snapshot save
 *        - `k_recurrent_snap_commit_f32`     : 1-launch batched 128-bit KDA/GDN state commit
 *   C. Elastic CUDA Driver VMM Slab Pool (`BeCudaVmmPool`):
 *        - Dynamically loads libcuda.so.1 VMM symbols via dlopen/dlsym (no -lcuda needed)
 *        - Contiguous VA window reservation aligned to hardware VMM allocation granularity
 *        - Elastic `grow_slab()` (tracks `last_map_ms` for GrowPace) and `shrink_slab()`
 *          (unmaps + releases top physical slab back to OS while preserving VA reservation)
 *
 * Compilation & Physics Invariants:
 *   - BF16 (`__nv_bfloat16`) and FP32 (`float`) only — BOS-spike safe, no FP16 types
 *   - Strict single-exit PDL on every `__global__` kernel (`BE_PDL_ENTRY()` first,
 *     zero early returns, `BE_PDL_TAIL()` final)
 *   - Compiles cleanly WITHOUT `--use_fast_math` under
 *     `-std=c++17 -arch=sm_121a -O3 -Xptxas=-v -Werror=all-warnings`
 *   - Zero warnings, zero stack frame, zero register spills
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if defined(__has_include)
#if __has_include("spark_pdl.cuh")
#include "spark_pdl.cuh"
#endif
#endif

#if defined(__has_include) && __has_include(<cuda.h>)
#include <cuda.h>
#define BE_STAGED_VMM_HAS_CUDA_H 1
#else
#define BE_STAGED_VMM_HAS_CUDA_H 0
#endif

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                                  \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
    } while (0)
#else
#define BE_PDL_ENTRY() do {} while (0)
#endif
#endif

#ifndef BE_PDL_TAIL
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_TAIL()                                                   \
    do {                                                                \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_TAIL() do {} while (0)
#endif
#endif

namespace bloodengine::spark::staged_vmm {

/* ============================================================================
 * 0. Constants & Internal Zero-Spill Device Copy Primitives
 * ============================================================================ */

inline constexpr uint32_t kMaxWideVerifyM         = 2048u;
inline constexpr uint32_t kDefaultBlockThreads    = 256u;
inline constexpr uint32_t kSupportedSwaWindows[4] = {128u, 512u, 2048u, 4096u};

namespace detail {

static __device__ __forceinline__ uint32_t ring_slot(uint32_t pos, uint32_t W_swa) {
    return ((W_swa & (W_swa - 1u)) == 0u) ? (pos & (W_swa - 1u)) : (pos % W_swa);
}

static __device__ __forceinline__ __nv_bfloat16 bf16_zero_val() {
    const uint16_t zbits = 0u;
    __nv_bfloat16 z;
    memcpy(&z, &zbits, sizeof(z));
    return z;
}

/* Alignment-safe 128-bit (`uint4` = 8 BF16) vectorized strided copy with exact scalar
 * lead/tail peeling for odd dimensions or unaligned row starts. Zero local memory. */
static __device__ __forceinline__ void copy_bf16_vec_strided(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    uint32_t D,
    uint32_t tid,
    uint32_t stride)
{
    const uintptr_t dst_a = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t src_a = reinterpret_cast<uintptr_t>(src);

    if ((dst_a & 15ULL) == (src_a & 15ULL)) {
        const uint32_t mis  = static_cast<uint32_t>((dst_a >> 1u) & 7ULL);
        const uint32_t lead = (mis == 0u) ? 0u : (8u - mis);
        if (D >= lead + 8u) {
            for (uint32_t d = tid; d < lead; d += stride) {
                dst[d] = src[d];
            }
            const uint32_t vec_n = (D - lead) >> 3u;
            uint4* __restrict__ dst4       = reinterpret_cast<uint4*>(dst + lead);
            const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src + lead);
            for (uint32_t i = tid; i < vec_n; i += stride) {
                dst4[i] = src4[i];
            }
            const uint32_t tail_base = lead + (vec_n << 3u);
            for (uint32_t d = tail_base + tid; d < D; d += stride) {
                dst[d] = src[d];
            }
        } else {
            for (uint32_t d = tid; d < D; d += stride) {
                dst[d] = src[d];
            }
        }
    } else if (((dst_a & 3ULL) == 0ULL) && ((src_a & 3ULL) == 0ULL)) {
        const uint32_t vec2_n = D >> 1u;
        uint32_t* __restrict__ dst2       = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* __restrict__ src2 = reinterpret_cast<const uint32_t*>(src);
        for (uint32_t i = tid; i < vec2_n; i += stride) {
            dst2[i] = src2[i];
        }
        const uint32_t tail_base = vec2_n << 1u;
        for (uint32_t d = tail_base + tid; d < D; d += stride) {
            dst[d] = src[d];
        }
    } else {
        for (uint32_t d = tid; d < D; d += stride) {
            dst[d] = src[d];
        }
    }
}

/* Alignment-safe 128-bit (`uint4`) vectorized zero-fill for BF16 vectors. */
static __device__ __forceinline__ void zero_bf16_vec_strided(
    __nv_bfloat16* __restrict__ dst,
    uint32_t D,
    uint32_t tid,
    uint32_t stride)
{
    const uintptr_t dst_a = reinterpret_cast<uintptr_t>(dst);
    const uint32_t mis    = static_cast<uint32_t>((dst_a >> 1u) & 7ULL);
    const uint32_t lead   = (mis == 0u) ? 0u : (8u - mis);
    const __nv_bfloat16 z = bf16_zero_val();

    if (D >= lead + 8u) {
        for (uint32_t d = tid; d < lead; d += stride) {
            dst[d] = z;
        }
        const uint32_t vec_n = (D - lead) >> 3u;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst + lead);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            dst4[i] = z4;
        }
        const uint32_t tail_base = lead + (vec_n << 3u);
        for (uint32_t d = tail_base + tid; d < D; d += stride) {
            dst[d] = z;
        }
    } else {
        for (uint32_t d = tid; d < D; d += stride) {
            dst[d] = z;
        }
    }
}

/* Alignment-safe 128-bit (`float4` = 4 FP32) vectorized strided copy with exact scalar
 * lead/tail peeling for odd recurrent state sizes (e.g. state_elems = 4097). */
static __device__ __forceinline__ void copy_f32_vec_strided(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n,
    size_t tid,
    size_t stride)
{
    const uintptr_t dst_a = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t src_a = reinterpret_cast<uintptr_t>(src);

    if ((dst_a & 15ULL) == (src_a & 15ULL)) {
        const size_t mis  = static_cast<size_t>((dst_a >> 2u) & 3ULL);
        const size_t lead = (mis == 0u) ? 0u : (4u - mis);
        if (n >= lead + 4u) {
            for (size_t d = tid; d < lead; d += stride) {
                dst[d] = src[d];
            }
            const size_t vec_n = (n - lead) >> 2u;
            float4* __restrict__ dst4       = reinterpret_cast<float4*>(dst + lead);
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src + lead);
            for (size_t i = tid; i < vec_n; i += stride) {
                dst4[i] = src4[i];
            }
            const size_t tail_base = lead + (vec_n << 2u);
            for (size_t d = tail_base + tid; d < n; d += stride) {
                dst[d] = src[d];
            }
        } else {
            for (size_t d = tid; d < n; d += stride) {
                dst[d] = src[d];
            }
        }
    } else {
        for (size_t d = tid; d < n; d += stride) {
            dst[d] = src[d];
        }
    }
}

#if defined(__CUDACC__)
template <typename KernelFn, typename... Args>
inline cudaError_t launch_maybe_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    bool enable_pdl,
    KernelFn kernel,
    Args... args)
{
    if (!enable_pdl) {
        kernel<<<grid, block, 0, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream           = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs    = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}
#endif

} /* namespace detail */

/* ============================================================================
 * COMPONENT A — Per-Pass Staged-SWA Ring & Collision-Free O(1) Tail Scatter
 * ============================================================================ */

/*
 * k_staged_swa_write_bf16:
 *   Stages speculative `[num_layers, M, D]` (or single-layer `[M, D]`) BF16 vectors into
 *   contiguous per-pass staging buffer `d_stage[L_total, stage_cap_m, D]`.
 *   Live SWA ring is NEVER mutated during speculative verification.
 *
 * Grid:  dim3(M, 1, num_layers)   (grid-strided over M if gridDim.x < M)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 4) void k_staged_swa_write_bf16(
    const __nv_bfloat16* __restrict__ d_src,        /* [num_layers, M, D] */
    __nv_bfloat16*       __restrict__ d_stage,      /* [L_total, stage_cap_m, D] */
    uint32_t M,
    uint32_t D,
    uint32_t stage_cap_m,
    uint32_t layer_offset,
    uint32_t num_layers,
    const int32_t*       __restrict__ d_M = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t rel_l = blockIdx.z;
    uint32_t m_eff = M;
    if (d_M != nullptr) {
        const int32_t raw_m = *d_M;
        m_eff = (raw_m > 0) ? static_cast<uint32_t>(raw_m) : 0u;
        if (m_eff > M) {
            m_eff = M;
        }
    }
    if (rel_l < num_layers && D > 0u && m_eff <= stage_cap_m) {
        const uint32_t li = layer_offset + rel_l;
        for (uint32_t m = blockIdx.x; m < m_eff; m += gridDim.x) {
            const __nv_bfloat16* src =
                d_src + (static_cast<size_t>(rel_l) * M + m) * D;
            __nv_bfloat16* dst =
                d_stage + (static_cast<size_t>(li) * stage_cap_m + m) * D;
            detail::copy_bf16_vec_strided(dst, src, D, threadIdx.x, blockDim.x);
        }
    }
    BE_PDL_TAIL();
}

/*
 * k_staged_swa_gather_causal_bf16:
 *   Gathers exact causal SWA windows `[max(0, pos - W_swa + 1) .. pos]` for `num_queries`
 *   speculative positions `pos = bp + q_off` (where `q_off` is `d_query_offsets[qi]` if
 *   provided, else `q_start + qi`).
 *   Seamlessly reads `p < bp` from untouched `d_live_ring[li, p % W_swa]` and `p >= bp`
 *   from `d_stage[li, p - bp]` — bit-exact 0-ULP identical to sequential decode.
 *
 * Output `d_out`: `[num_layers, num_queries, W_swa, D]`.
 * Optional `d_out_win_lens`: `[num_queries]` exact causal window lengths `pos - win_start + 1`.
 *
 * Grid:  dim3(W_swa, num_queries, num_layers)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 4) void k_staged_swa_gather_causal_bf16(
    const __nv_bfloat16* __restrict__ d_live_ring,    /* [L_total, W_swa, D] */
    const __nv_bfloat16* __restrict__ d_stage,        /* [L_total, stage_cap_m, D] */
    __nv_bfloat16*       __restrict__ d_out,          /* [num_layers, num_queries, W_swa, D] */
    uint32_t*            __restrict__ d_out_win_lens, /* nullable [num_queries] */
    const uint32_t*      __restrict__ d_query_offsets,/* nullable [num_queries], in [0..M-1] */
    uint32_t base_pos,
    uint32_t q_start,
    uint32_t num_queries,
    uint32_t M,
    uint32_t W_swa,
    uint32_t D,
    uint32_t stage_cap_m,
    uint32_t layer_offset,
    uint32_t num_layers,
    uint32_t zero_pad = 1u,
    const uint32_t*      __restrict__ d_base_pos = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t w     = blockIdx.x;
    const uint32_t qi    = blockIdx.y;
    const uint32_t rel_l = blockIdx.z;

    if (rel_l < num_layers && qi < num_queries && w < W_swa && W_swa > 0u && D > 0u) {
        const uint32_t bp    = (d_base_pos != nullptr) ? *d_base_pos : base_pos;
        const uint32_t q_off = (d_query_offsets != nullptr) ? d_query_offsets[qi] : (q_start + qi);
        if (q_off < M) {
            const uint32_t pos       = bp + q_off;
            const uint32_t win_start = (pos >= W_swa) ? (pos - W_swa + 1u) : 0u;
            const uint32_t win_len   = pos - win_start + 1u;
            const uint32_t li        = layer_offset + rel_l;

            __nv_bfloat16* dst =
                d_out + ((static_cast<size_t>(rel_l) * num_queries + qi) * W_swa + w) * D;

            if (w < win_len) {
                const uint32_t p = win_start + w;
                const __nv_bfloat16* src = nullptr;
                if (p < bp) {
                    const uint32_t slot = detail::ring_slot(p, W_swa);
                    src = d_live_ring + (static_cast<size_t>(li) * W_swa + slot) * D;
                } else {
                    const uint32_t stage_row = p - bp;
                    if (stage_row < stage_cap_m) {
                        src = d_stage + (static_cast<size_t>(li) * stage_cap_m + stage_row) * D;
                    }
                }
                if (src != nullptr) {
                    detail::copy_bf16_vec_strided(dst, src, D, threadIdx.x, blockDim.x);
                }
            } else if (zero_pad != 0u) {
                detail::zero_bf16_vec_strided(dst, D, threadIdx.x, blockDim.x);
            }

            if (d_out_win_lens != nullptr && rel_l == 0u && w == 0u && threadIdx.x == 0u) {
                d_out_win_lens[qi] = win_len;
            }
        }
    }
    BE_PDL_TAIL();
}

/*
 * k_staged_swa_commit_tail_bf16:
 *   Given accepted count `e in [0..M]` (from host `accepted_host` or device `d_accepted`),
 *   commits ONLY the surviving tail `j in [max(0, e - W_swa), e)` into
 *   `d_live_ring[li, (bp + j) % W_swa]`.
 *
 *   Because `tail_len = min(e, W_swa) <= W_swa`, all written slots are pairwise distinct:
 *   100% collision-free, O(min(e, W_swa)), zero rollback copy on rejection (e == 0 is a no-op).
 *   Multi-layer batched commit in a single launch (`blockIdx.z = layer`).
 *
 * Grid:  dim3(min(e_or_M, W_swa), 1, num_layers)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 4) void k_staged_swa_commit_tail_bf16(
    const __nv_bfloat16* __restrict__ d_stage,       /* [L_total, stage_cap_m, D] */
    __nv_bfloat16*       __restrict__ d_live_ring,   /* [L_total, W_swa, D] */
    uint32_t base_pos,
    uint32_t accepted_host,
    const int32_t*       __restrict__ d_accepted,    /* nullable [1] */
    uint32_t M,
    uint32_t W_swa,
    uint32_t D,
    uint32_t stage_cap_m,
    uint32_t layer_offset,
    uint32_t num_layers,
    const uint32_t*      __restrict__ d_base_pos = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t rel_l = blockIdx.z;
    if (rel_l < num_layers && W_swa > 0u && D > 0u && M <= stage_cap_m) {
        const uint32_t bp = (d_base_pos != nullptr) ? *d_base_pos : base_pos;
        uint32_t e = accepted_host;
        if (d_accepted != nullptr) {
            const int32_t raw_e = *d_accepted;
            e = (raw_e > 0) ? static_cast<uint32_t>(raw_e) : 0u;
        }
        if (e > M) {
            e = M;
        }
        const uint32_t tail_start = (e > W_swa) ? (e - W_swa) : 0u;
        const uint32_t tail_len   = e - tail_start;
        const uint32_t li         = layer_offset + rel_l;

        for (uint32_t k = blockIdx.x; k < tail_len; k += gridDim.x) {
            const uint32_t j    = tail_start + k;
            const uint32_t slot = detail::ring_slot(bp + j, W_swa);
            const __nv_bfloat16* src =
                d_stage + (static_cast<size_t>(li) * stage_cap_m + j) * D;
            __nv_bfloat16* dst =
                d_live_ring + (static_cast<size_t>(li) * W_swa + slot) * D;
            detail::copy_bf16_vec_strided(dst, src, D, threadIdx.x, blockDim.x);
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * COMPONENT B — O(1) 2:1 Stride-Compressed KV Carry Journal &
 *               Double-Buffered Recurrent/KDA/GDN State Commit
 * ============================================================================ */

/*
 * k_carry21_journal_save_bf16:
 *   For 2:1 stride-compressed layers (merging pairs `(2k, 2k+1)` into slot `k`), saves all
 *   even-global-position unmerged input vectors `[D]` from `[bp, bp + M)` into compact
 *   per-pass journal `d_even_journal[L_total, journal_cap_rows, D]` (`<= (M+1)/2` rows).
 *   Journal row `r` stores token offset `m = (bp & 1) + 2*r`, leaving live carry untouched.
 *
 * Grid:  dim3((M + 1) / 2, 1, num_layers)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 4) void k_carry21_journal_save_bf16(
    const __nv_bfloat16* __restrict__ d_in,           /* [num_layers, M, D] */
    __nv_bfloat16*       __restrict__ d_even_journal, /* [L_total, journal_cap_rows, D] */
    uint32_t base_pos,
    uint32_t M,
    uint32_t D,
    uint32_t journal_cap_rows,
    uint32_t layer_offset,
    uint32_t num_layers,
    const uint32_t*      __restrict__ d_base_pos = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t rel_l = blockIdx.z;
    if (rel_l < num_layers && D > 0u && M > 0u) {
        const uint32_t bp         = (d_base_pos != nullptr) ? *d_base_pos : base_pos;
        const uint32_t first_even = bp & 1u;
        const uint32_t num_even   = (M > first_even) ? (((M - first_even) + 1u) >> 1u) : 0u;
        const uint32_t li         = layer_offset + rel_l;

        if (num_even <= journal_cap_rows) {
            for (uint32_t r = blockIdx.x; r < num_even; r += gridDim.x) {
                const uint32_t m = first_even + (r << 1u);
                const __nv_bfloat16* src =
                    d_in + (static_cast<size_t>(rel_l) * M + m) * D;
                __nv_bfloat16* dst =
                    d_even_journal + (static_cast<size_t>(li) * journal_cap_rows + r) * D;
                detail::copy_bf16_vec_strided(dst, src, D, threadIdx.x, blockDim.x);
            }
        }
    }
    BE_PDL_TAIL();
}

/*
 * k_carry21_commit_bf16:
 *   After verification commits `e in [0..M]` tokens (`end_pos = bp + e`):
 *     - If `e == 0`: preserves prior live carry, `d_has_carry`, and `d_carry_pos` untouched.
 *     - If `e > 0` and `end_pos` is odd: recovers exact pending half-pair carry for even
 *       position `end_pos - 1` from journal row `r = (e - 1) >> 1` in O(1) (zero recompute),
 *       setting `d_has_carry[li] = 1` and `d_carry_pos[li] = end_pos - 1`.
 *     - If `e > 0` and `end_pos` is even: all pairs are complete, setting `d_has_carry[li] = 0`
 *       and `d_carry_pos[li] = -1`.
 *
 * Grid:  dim3(blocks_x, 1, num_layers)   (blocks_x >= 1; 1 block suffices for D <= 4096)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 4) void k_carry21_commit_bf16(
    const __nv_bfloat16* __restrict__ d_even_journal, /* [L_total, journal_cap_rows, D] */
    __nv_bfloat16*       __restrict__ d_live_carry,   /* [L_total, D] */
    int32_t*             __restrict__ d_has_carry,    /* nullable [L_total] */
    int32_t*             __restrict__ d_carry_pos,    /* nullable [L_total] */
    uint32_t base_pos,
    uint32_t accepted_host,
    const int32_t*       __restrict__ d_accepted,     /* nullable [1] */
    uint32_t M,
    uint32_t D,
    uint32_t journal_cap_rows,
    uint32_t layer_offset,
    uint32_t num_layers,
    const uint32_t*      __restrict__ d_base_pos = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t rel_l = blockIdx.z;
    if (rel_l < num_layers && D > 0u) {
        const uint32_t bp = (d_base_pos != nullptr) ? *d_base_pos : base_pos;
        uint32_t e = accepted_host;
        if (d_accepted != nullptr) {
            const int32_t raw_e = *d_accepted;
            e = (raw_e > 0) ? static_cast<uint32_t>(raw_e) : 0u;
        }
        if (e > M) {
            e = M;
        }
        if (e > 0u) {
            const uint32_t li      = layer_offset + rel_l;
            const uint32_t end_pos = bp + e;
            if ((end_pos & 1u) != 0u) {
                const uint32_t last_pos   = end_pos - 1u;
                const uint32_t r          = (e - 1u) >> 1u;
                const uint32_t first_even = bp & 1u;
                const uint32_t num_even   = (M > first_even) ? (((M - first_even) + 1u) >> 1u) : 0u;
                if (r < num_even && r < journal_cap_rows) {
                    const __nv_bfloat16* src =
                        d_even_journal + (static_cast<size_t>(li) * journal_cap_rows + r) * D;
                    __nv_bfloat16* dst =
                        d_live_carry + static_cast<size_t>(li) * D;
                    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
                    const uint32_t stride = gridDim.x * blockDim.x;
                    detail::copy_bf16_vec_strided(dst, src, D, tid, stride);
                    if (blockIdx.x == 0u && threadIdx.x == 0u) {
                        if (d_has_carry != nullptr) {
                            d_has_carry[li] = 1;
                        }
                        if (d_carry_pos != nullptr) {
                            d_carry_pos[li] = static_cast<int32_t>(last_pos);
                        }
                    }
                }
            } else {
                if (blockIdx.x == 0u && threadIdx.x == 0u) {
                    if (d_has_carry != nullptr) {
                        d_has_carry[li] = 0;
                    }
                    if (d_carry_pos != nullptr) {
                        d_carry_pos[li] = -1;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/*
 * k_recurrent_snap_save_f32:
 *   Batched 128-bit FP32 snapshot save across `num_layers` recurrent/KDA/GDN layers.
 *   Copies `d_src_state[li, 0..state_elems-1]` into `d_dst_snaps[li * dst_layer_stride + step * dst_step_stride]`.
 *   For saving `d_snap_base`, pass `step_idx = 0`, `dst_step_stride = 0`, `dst_layer_stride = state_elems`.
 *
 * Grid:  dim3(blocks_x, 1, num_layers)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 4) void k_recurrent_snap_save_f32(
    const float* __restrict__ d_src_state, /* [num_layers, state_elems] */
    float*       __restrict__ d_dst_snaps, /* strided by dst_layer_stride / dst_step_stride */
    size_t state_elems,
    size_t dst_layer_stride,
    size_t dst_step_stride,
    uint32_t step_idx,
    uint32_t num_layers)
{
    BE_PDL_ENTRY();
    const uint32_t li = blockIdx.z;
    if (li < num_layers && state_elems > 0u) {
        const float* src = d_src_state + static_cast<size_t>(li) * state_elems;
        float* dst = d_dst_snaps
                   + static_cast<size_t>(li) * dst_layer_stride
                   + static_cast<size_t>(step_idx) * dst_step_stride;
        const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        detail::copy_f32_vec_strided(dst, src, state_elems, tid, stride);
    }
    BE_PDL_TAIL();
}

/*
 * k_recurrent_snap_commit_f32:
 *   Double-buffered recurrent/KDA/GDN state commit across all `L_rec` layers in 1 batched
 *   128-bit (`float4`) vectorized launch.
 *     - For `e in [1..max_snaps]`: commits post-step snapshot `snap[e - 1]` into `d_live_state`.
 *     - For `e == 0`: restores `d_snap_base` into `d_live_state` (if `d_snap_base != nullptr`).
 *   Supports both `[L_rec, snap_cap_m, state_elems]` (`snap_layer_stride = snap_cap_m * state_elems`,
 *   `snap_step_stride = state_elems`) and `[snap_cap_m, L_rec, state_elems]` layouts.
 *
 * Grid:  dim3(blocks_x, 1, num_layers)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 4) void k_recurrent_snap_commit_f32(
    const float*   __restrict__ d_snaps,     /* strided snapshot pool */
    const float*   __restrict__ d_snap_base, /* nullable [num_layers, state_elems] */
    float*         __restrict__ d_live_state,/* [num_layers, state_elems] */
    size_t state_elems,
    size_t snap_layer_stride,
    size_t snap_step_stride,
    uint32_t accepted_host,
    const int32_t* __restrict__ d_accepted,  /* nullable [1] */
    uint32_t max_snaps,
    uint32_t num_layers)
{
    BE_PDL_ENTRY();
    const uint32_t li = blockIdx.z;
    if (li < num_layers && state_elems > 0u) {
        uint32_t e = accepted_host;
        if (d_accepted != nullptr) {
            const int32_t raw_e = *d_accepted;
            e = (raw_e > 0) ? static_cast<uint32_t>(raw_e) : 0u;
        }
        if (e > max_snaps) {
            e = max_snaps;
        }
        const float* src = nullptr;
        if (e == 0u) {
            if (d_snap_base != nullptr) {
                src = d_snap_base + static_cast<size_t>(li) * state_elems;
            }
        } else {
            const size_t step = static_cast<size_t>(e - 1u);
            src = d_snaps
                + static_cast<size_t>(li) * snap_layer_stride
                + step * snap_step_stride;
        }
        if (src != nullptr) {
            float* dst = d_live_state + static_cast<size_t>(li) * state_elems;
            const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            detail::copy_f32_vec_strided(dst, src, state_elems, tid, stride);
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * Host Launch Wrappers (Components A & B, Optional PDL)
 * ============================================================================ */

#if defined(__CUDACC__)

inline cudaError_t launch_staged_swa_write_bf16(
    const __nv_bfloat16* d_src,
    __nv_bfloat16* d_stage,
    uint32_t M,
    uint32_t D,
    uint32_t stage_cap_m,
    uint32_t layer_offset = 0u,
    uint32_t num_layers = 1u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false,
    const int32_t* d_M = nullptr)
{
    if (M == 0u || D == 0u || num_layers == 0u) return cudaSuccess;
    const dim3 grid(M, 1u, num_layers);
    const dim3 block(kDefaultBlockThreads, 1u, 1u);
    return detail::launch_maybe_pdl(
        stream, grid, block, enable_pdl,
        k_staged_swa_write_bf16,
        d_src, d_stage, M, D, stage_cap_m, layer_offset, num_layers, d_M);
}

inline cudaError_t launch_staged_swa_gather_causal_bf16(
    const __nv_bfloat16* d_live_ring,
    const __nv_bfloat16* d_stage,
    __nv_bfloat16* d_out,
    uint32_t* d_out_win_lens,
    const uint32_t* d_query_offsets,
    uint32_t base_pos,
    uint32_t q_start,
    uint32_t num_queries,
    uint32_t M,
    uint32_t W_swa,
    uint32_t D,
    uint32_t stage_cap_m,
    uint32_t layer_offset = 0u,
    uint32_t num_layers = 1u,
    uint32_t zero_pad = 1u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false,
    const uint32_t* d_base_pos = nullptr)
{
    if (num_queries == 0u || W_swa == 0u || D == 0u || num_layers == 0u) return cudaSuccess;
    const dim3 grid(W_swa, num_queries, num_layers);
    const dim3 block(kDefaultBlockThreads, 1u, 1u);
    return detail::launch_maybe_pdl(
        stream, grid, block, enable_pdl,
        k_staged_swa_gather_causal_bf16,
        d_live_ring, d_stage, d_out, d_out_win_lens, d_query_offsets,
        base_pos, q_start, num_queries, M, W_swa, D, stage_cap_m,
        layer_offset, num_layers, zero_pad, d_base_pos);
}

inline cudaError_t launch_staged_swa_commit_tail_bf16(
    const __nv_bfloat16* d_stage,
    __nv_bfloat16* d_live_ring,
    uint32_t base_pos,
    uint32_t accepted_host,
    const int32_t* d_accepted,
    uint32_t M,
    uint32_t W_swa,
    uint32_t D,
    uint32_t stage_cap_m,
    uint32_t layer_offset = 0u,
    uint32_t num_layers = 1u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false,
    const uint32_t* d_base_pos = nullptr)
{
    if (M == 0u || W_swa == 0u || D == 0u || num_layers == 0u) return cudaSuccess;
    uint32_t blocks_x = std::min<uint32_t>(M, W_swa);
    if (d_accepted == nullptr) {
        const uint32_t e_clamped = std::min<uint32_t>(accepted_host, M);
        if (e_clamped == 0u) return cudaSuccess;
        blocks_x = std::min<uint32_t>(e_clamped, W_swa);
    }
    const dim3 grid(blocks_x, 1u, num_layers);
    const dim3 block(kDefaultBlockThreads, 1u, 1u);
    return detail::launch_maybe_pdl(
        stream, grid, block, enable_pdl,
        k_staged_swa_commit_tail_bf16,
        d_stage, d_live_ring, base_pos, accepted_host, d_accepted,
        M, W_swa, D, stage_cap_m, layer_offset, num_layers, d_base_pos);
}

inline cudaError_t launch_carry21_journal_save_bf16(
    const __nv_bfloat16* d_in,
    __nv_bfloat16* d_even_journal,
    uint32_t base_pos,
    uint32_t M,
    uint32_t D,
    uint32_t journal_cap_rows,
    uint32_t layer_offset = 0u,
    uint32_t num_layers = 1u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false,
    const uint32_t* d_base_pos = nullptr)
{
    if (M == 0u || D == 0u || num_layers == 0u) return cudaSuccess;
    uint32_t blocks_x = (M + 1u) >> 1u;
    if (d_base_pos == nullptr) {
        const uint32_t first_even = base_pos & 1u;
        blocks_x = (M > first_even) ? (((M - first_even) + 1u) >> 1u) : 0u;
        if (blocks_x == 0u) return cudaSuccess;
    }
    const dim3 grid(blocks_x, 1u, num_layers);
    const dim3 block(kDefaultBlockThreads, 1u, 1u);
    return detail::launch_maybe_pdl(
        stream, grid, block, enable_pdl,
        k_carry21_journal_save_bf16,
        d_in, d_even_journal, base_pos, M, D, journal_cap_rows,
        layer_offset, num_layers, d_base_pos);
}

inline cudaError_t launch_carry21_commit_bf16(
    const __nv_bfloat16* d_even_journal,
    __nv_bfloat16* d_live_carry,
    int32_t* d_has_carry,
    int32_t* d_carry_pos,
    uint32_t base_pos,
    uint32_t accepted_host,
    const int32_t* d_accepted,
    uint32_t M,
    uint32_t D,
    uint32_t journal_cap_rows,
    uint32_t layer_offset = 0u,
    uint32_t num_layers = 1u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false,
    const uint32_t* d_base_pos = nullptr)
{
    if (D == 0u || num_layers == 0u) return cudaSuccess;
    const uint32_t vec_work = (D + 7u) >> 3u;
    const uint32_t blocks_x = std::max<uint32_t>(
        1u, std::min<uint32_t>(64u, (vec_work + kDefaultBlockThreads - 1u) / kDefaultBlockThreads));
    const dim3 grid(blocks_x, 1u, num_layers);
    const dim3 block(kDefaultBlockThreads, 1u, 1u);
    return detail::launch_maybe_pdl(
        stream, grid, block, enable_pdl,
        k_carry21_commit_bf16,
        d_even_journal, d_live_carry, d_has_carry, d_carry_pos,
        base_pos, accepted_host, d_accepted, M, D, journal_cap_rows,
        layer_offset, num_layers, d_base_pos);
}

inline cudaError_t launch_recurrent_snap_save_f32(
    const float* d_src_state,
    float* d_dst_snaps,
    size_t state_elems,
    size_t dst_layer_stride,
    size_t dst_step_stride,
    uint32_t step_idx,
    uint32_t num_layers,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false)
{
    if (state_elems == 0u || num_layers == 0u) return cudaSuccess;
    const size_t vec_work   = (state_elems + 3u) >> 2u;
    const size_t raw_blocks = (vec_work + kDefaultBlockThreads - 1u) / kDefaultBlockThreads;
    const uint32_t blocks_x = static_cast<uint32_t>(
        std::max<size_t>(1u, std::min<size_t>(1024u, raw_blocks)));
    const dim3 grid(blocks_x, 1u, num_layers);
    const dim3 block(kDefaultBlockThreads, 1u, 1u);
    return detail::launch_maybe_pdl(
        stream, grid, block, enable_pdl,
        k_recurrent_snap_save_f32,
        d_src_state, d_dst_snaps, state_elems, dst_layer_stride, dst_step_stride,
        step_idx, num_layers);
}

inline cudaError_t launch_recurrent_snap_commit_f32(
    const float* d_snaps,
    const float* d_snap_base,
    float* d_live_state,
    size_t state_elems,
    size_t snap_layer_stride,
    size_t snap_step_stride,
    uint32_t accepted_host,
    const int32_t* d_accepted,
    uint32_t max_snaps,
    uint32_t num_layers,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false)
{
    if (state_elems == 0u || num_layers == 0u) return cudaSuccess;
    const size_t vec_work   = (state_elems + 3u) >> 2u;
    const size_t raw_blocks = (vec_work + kDefaultBlockThreads - 1u) / kDefaultBlockThreads;
    const uint32_t blocks_x = static_cast<uint32_t>(
        std::max<size_t>(1u, std::min<size_t>(1024u, raw_blocks)));
    const dim3 grid(blocks_x, 1u, num_layers);
    const dim3 block(kDefaultBlockThreads, 1u, 1u);
    return detail::launch_maybe_pdl(
        stream, grid, block, enable_pdl,
        k_recurrent_snap_commit_f32,
        d_snaps, d_snap_base, d_live_state, state_elems,
        snap_layer_stride, snap_step_stride,
        accepted_host, d_accepted, max_snaps, num_layers);
}

#endif /* defined(__CUDACC__) */

/* ============================================================================
 * COMPONENT C — Elastic CUDA Driver VMM Slab Pool (`BeCudaVmmPool`)
 * ============================================================================ */

#if !BE_STAGED_VMM_HAS_CUDA_H
/* ABI-compatible fallback declarations for non-CUDA host syntax validation. */
namespace vmm_abi {

using CUresult                     = int;
using CUdeviceptr                  = unsigned long long;
struct CUctx_st;
using CUcontext                    = CUctx_st*;
using CUmemGenericAllocationHandle = unsigned long long;

constexpr CUresult CUDA_SUCCESS               = 0;
constexpr CUresult CUDA_ERROR_NOT_SUPPORTED   = 801;

enum CUmemAllocationType {
    CU_MEM_ALLOCATION_TYPE_INVALID = 0,
    CU_MEM_ALLOCATION_TYPE_PINNED  = 1
};

enum CUmemLocationType {
    CU_MEM_LOCATION_TYPE_INVALID = 0,
    CU_MEM_LOCATION_TYPE_DEVICE  = 1
};

enum CUmemAllocationHandleType {
    CU_MEM_HANDLE_TYPE_NONE = 0
};

struct CUmemLocation {
    CUmemLocationType type;
    int id;
};

struct CUmemAllocationProp {
    CUmemAllocationType type;
    CUmemAllocationHandleType requestedHandleTypes;
    CUmemLocation location;
    void* win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
};

enum CUmemAccess_flags {
    CU_MEM_ACCESS_FLAGS_PROT_NONE      = 0,
    CU_MEM_ACCESS_FLAGS_PROT_READ      = 1,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
};

struct CUmemAccessDesc {
    CUmemLocation location;
    CUmemAccess_flags flags;
};

enum CUmemAllocationGranularity_flags {
    CU_MEM_ALLOC_GRANULARITY_MINIMUM     = 0,
    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1
};

} /* namespace vmm_abi */
#endif /* !BE_STAGED_VMM_HAS_CUDA_H */

enum class VmmStatus : int32_t {
    kOk              = 0,
    kInvalidArg      = 1,
    kUnsupported     = 2,
    kInitFailed      = 3,
    kNoContext       = 4,
    kAlreadyReserved = 5,
    kNotReserved     = 6,
    kReserveFailed   = 7,
    kPoolFull        = 8,
    kPoolEmpty       = 9,
    kAllocFailed     = 10,
    kMapFailed       = 11,
    kSetAccessFailed = 12,
    kUnmapFailed     = 13,
    kReleaseFailed   = 14
};

inline const char* vmm_status_str(VmmStatus s) {
    switch (s) {
        case VmmStatus::kOk:              return "ok";
        case VmmStatus::kInvalidArg:      return "invalid_arg";
        case VmmStatus::kUnsupported:     return "vmm_unsupported";
        case VmmStatus::kInitFailed:      return "cuInit_failed";
        case VmmStatus::kNoContext:       return "no_cuda_context";
        case VmmStatus::kAlreadyReserved: return "already_reserved";
        case VmmStatus::kNotReserved:     return "not_reserved";
        case VmmStatus::kReserveFailed:   return "cuMemAddressReserve_failed";
        case VmmStatus::kPoolFull:        return "pool_full";
        case VmmStatus::kPoolEmpty:       return "pool_empty";
        case VmmStatus::kAllocFailed:     return "cuMemCreate_failed";
        case VmmStatus::kMapFailed:       return "cuMemMap_failed";
        case VmmStatus::kSetAccessFailed: return "cuMemSetAccess_failed";
        case VmmStatus::kUnmapFailed:     return "cuMemUnmap_failed";
        case VmmStatus::kReleaseFailed:   return "cuMemRelease_failed";
    }
    return "unknown";
}

class BeCudaVmmPool {
public:
#if BE_STAGED_VMM_HAS_CUDA_H
    using CuResult                     = ::CUresult;
    using CuDevicePtr                  = ::CUdeviceptr;
    using CuContext                    = ::CUcontext;
    using CuMemGenericAllocationHandle = ::CUmemGenericAllocationHandle;
    using CuMemAllocationProp          = ::CUmemAllocationProp;
    using CuMemAccessDesc              = ::CUmemAccessDesc;
    using CuMemAllocGranFlags          = ::CUmemAllocationGranularity_flags;
#else
    using CuResult                     = vmm_abi::CUresult;
    using CuDevicePtr                  = vmm_abi::CUdeviceptr;
    using CuContext                    = vmm_abi::CUcontext;
    using CuMemGenericAllocationHandle = vmm_abi::CUmemGenericAllocationHandle;
    using CuMemAllocationProp          = vmm_abi::CUmemAllocationProp;
    using CuMemAccessDesc              = vmm_abi::CUmemAccessDesc;
    using CuMemAllocGranFlags          = vmm_abi::CUmemAllocationGranularity_flags;
#endif

    BeCudaVmmPool() = default;

    ~BeCudaVmmPool() {
        destroy();
    }

    BeCudaVmmPool(const BeCudaVmmPool&) = delete;
    BeCudaVmmPool& operator=(const BeCudaVmmPool&) = delete;

    BeCudaVmmPool(BeCudaVmmPool&& other) noexcept
        : dl_handle_(other.dl_handle_),
          api_(other.api_),
          alloc_prop_(other.alloc_prop_),
          base_va_(other.base_va_),
          granularity_(other.granularity_),
          slab_bytes_(other.slab_bytes_),
          total_va_bytes_(other.total_va_bytes_),
          max_slabs_(other.max_slabs_),
          mapped_slabs_(other.mapped_slabs_),
          device_id_(other.device_id_),
          last_cu_error_(other.last_cu_error_),
          last_map_ms_(other.last_map_ms_),
          last_unmap_ms_(other.last_unmap_ms_),
          total_map_ms_(other.total_map_ms_),
          grow_count_(other.grow_count_),
          shrink_count_(other.shrink_count_),
          reserved_(other.reserved_),
          handles_(std::move(other.handles_))
    {
        other.dl_handle_      = nullptr;
        other.api_            = DriverVmmApi{};
        other.base_va_        = 0;
        other.granularity_    = 0;
        other.slab_bytes_     = 0;
        other.total_va_bytes_ = 0;
        other.max_slabs_      = 0;
        other.mapped_slabs_   = 0;
        other.device_id_      = -1;
        other.last_cu_error_  = 0;
        other.last_map_ms_    = 0.0;
        other.last_unmap_ms_  = 0.0;
        other.total_map_ms_   = 0.0;
        other.grow_count_     = 0;
        other.shrink_count_   = 0;
        other.reserved_       = false;
    }

    BeCudaVmmPool& operator=(BeCudaVmmPool&& other) noexcept {
        if (this != &other) {
            destroy();
            dl_handle_      = other.dl_handle_;
            api_            = other.api_;
            alloc_prop_     = other.alloc_prop_;
            base_va_        = other.base_va_;
            granularity_    = other.granularity_;
            slab_bytes_     = other.slab_bytes_;
            total_va_bytes_ = other.total_va_bytes_;
            max_slabs_      = other.max_slabs_;
            mapped_slabs_   = other.mapped_slabs_;
            device_id_      = other.device_id_;
            last_cu_error_  = other.last_cu_error_;
            last_map_ms_    = other.last_map_ms_;
            last_unmap_ms_  = other.last_unmap_ms_;
            total_map_ms_   = other.total_map_ms_;
            grow_count_     = other.grow_count_;
            shrink_count_   = other.shrink_count_;
            reserved_       = other.reserved_;
            handles_        = std::move(other.handles_);

            other.dl_handle_      = nullptr;
            other.api_            = DriverVmmApi{};
            other.base_va_        = 0;
            other.granularity_    = 0;
            other.slab_bytes_     = 0;
            other.total_va_bytes_ = 0;
            other.max_slabs_      = 0;
            other.mapped_slabs_   = 0;
            other.device_id_      = -1;
            other.last_cu_error_  = 0;
            other.last_map_ms_    = 0.0;
            other.last_unmap_ms_  = 0.0;
            other.total_map_ms_   = 0.0;
            other.grow_count_     = 0;
            other.shrink_count_   = 0;
            other.reserved_       = false;
        }
        return *this;
    }

    /*
     * Reserves a contiguous virtual address window of `max_slabs * aligned(slab_bytes)`
     * on `device_id` (if `device_id < 0`, queries the current CUDA runtime device).
     * Returns `VmmStatus::kUnsupported` cleanly if libcuda VMM is unavailable.
     */
    VmmStatus reserve(size_t max_slabs, size_t slab_bytes, int device_id = 0) {
        if (reserved_) return VmmStatus::kAlreadyReserved;
        if (max_slabs == 0u || slab_bytes == 0u) return VmmStatus::kInvalidArg;

        if (!ensure_driver_loaded()) {
            return VmmStatus::kUnsupported;
        }

        if (device_id < 0) {
            int cur_dev = 0;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) {
                return VmmStatus::kNoContext;
            }
            device_id = cur_dev;
        }

        const CuResult init_rc = api_.fn_cuInit(0u);
        last_cu_error_ = static_cast<int>(init_rc);
        if (!is_cu_ok(init_rc)) {
            return is_cu_unsupported(init_rc) ? VmmStatus::kUnsupported : VmmStatus::kInitFailed;
        }

        CuContext ctx = nullptr;
        CuResult ctx_rc = api_.fn_cuCtxGetCurrent(&ctx);
        last_cu_error_ = static_cast<int>(ctx_rc);
        if (!is_cu_ok(ctx_rc) || ctx == nullptr) {
            /* Materialize the CUDA Runtime primary context on `device_id`. */
            if (cudaSetDevice(device_id) != cudaSuccess) {
                return VmmStatus::kNoContext;
            }
            (void)cudaFree(nullptr);
            ctx_rc = api_.fn_cuCtxGetCurrent(&ctx);
            last_cu_error_ = static_cast<int>(ctx_rc);
            if (!is_cu_ok(ctx_rc) || ctx == nullptr) {
                return VmmStatus::kNoContext;
            }
        }

        CuMemAllocationProp prop{};
        std::memset(&prop, 0, sizeof(prop));
#if BE_STAGED_VMM_HAS_CUDA_H
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        const CuMemAllocGranFlags gran_opt = CU_MEM_ALLOC_GRANULARITY_MINIMUM;
#else
        prop.type          = vmm_abi::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = vmm_abi::CU_MEM_LOCATION_TYPE_DEVICE;
        const CuMemAllocGranFlags gran_opt = vmm_abi::CU_MEM_ALLOC_GRANULARITY_MINIMUM;
#endif
        prop.location.id = device_id;

        size_t gran = 0u;
        const CuResult gran_rc = api_.fn_cuMemGetAllocationGranularity(&gran, &prop, gran_opt);
        last_cu_error_ = static_cast<int>(gran_rc);
        if (!is_cu_ok(gran_rc) || gran == 0u) {
            return VmmStatus::kUnsupported;
        }

        if (slab_bytes > (std::numeric_limits<size_t>::max() - (gran - 1u))) {
            return VmmStatus::kInvalidArg;
        }
        const size_t aligned_slab = ((slab_bytes + gran - 1u) / gran) * gran;
        if (max_slabs > (std::numeric_limits<size_t>::max() / aligned_slab)) {
            return VmmStatus::kInvalidArg;
        }
        const size_t total_va = max_slabs * aligned_slab;

        CuDevicePtr va = 0;
        const CuResult res_rc = api_.fn_cuMemAddressReserve(&va, total_va, gran, 0, 0ULL);
        last_cu_error_ = static_cast<int>(res_rc);
        if (!is_cu_ok(res_rc)) {
            return is_cu_unsupported(res_rc) ? VmmStatus::kUnsupported : VmmStatus::kReserveFailed;
        }

        alloc_prop_     = prop;
        base_va_        = va;
        granularity_    = gran;
        slab_bytes_     = aligned_slab;
        total_va_bytes_ = total_va;
        max_slabs_      = max_slabs;
        mapped_slabs_   = 0u;
        device_id_      = device_id;
        last_map_ms_    = 0.0;
        last_unmap_ms_  = 0.0;
        total_map_ms_   = 0.0;
        grow_count_     = 0u;
        shrink_count_   = 0u;
        handles_.clear();
        handles_.reserve(max_slabs);
        reserved_       = true;
        return VmmStatus::kOk;
    }

    /*
     * Allocates and maps the next physical slab at `base_va + mapped_slabs * slab_bytes`
     * with device RW access (`CU_MEM_ACCESS_FLAGS_PROT_READWRITE`), recording `last_map_ms`.
     */
    VmmStatus grow_slab() {
        if (!reserved_) return VmmStatus::kNotReserved;
        if (mapped_slabs_ >= max_slabs_) return VmmStatus::kPoolFull;

        const auto t0 = std::chrono::steady_clock::now();

        CuMemGenericAllocationHandle handle = 0;
        const CuResult create_rc = api_.fn_cuMemCreate(&handle, slab_bytes_, &alloc_prop_, 0ULL);
        last_cu_error_ = static_cast<int>(create_rc);
        if (!is_cu_ok(create_rc)) {
            return is_cu_unsupported(create_rc) ? VmmStatus::kUnsupported : VmmStatus::kAllocFailed;
        }

        const CuDevicePtr slab_va =
            base_va_ + static_cast<CuDevicePtr>(mapped_slabs_) * static_cast<CuDevicePtr>(slab_bytes_);
        const CuResult map_rc = api_.fn_cuMemMap(slab_va, slab_bytes_, 0u, handle, 0ULL);
        last_cu_error_ = static_cast<int>(map_rc);
        if (!is_cu_ok(map_rc)) {
            (void)api_.fn_cuMemRelease(handle);
            return VmmStatus::kMapFailed;
        }

        CuMemAccessDesc access{};
        std::memset(&access, 0, sizeof(access));
#if BE_STAGED_VMM_HAS_CUDA_H
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
#else
        access.location.type = vmm_abi::CU_MEM_LOCATION_TYPE_DEVICE;
        access.flags         = vmm_abi::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
#endif
        access.location.id = device_id_;

        const CuResult acc_rc = api_.fn_cuMemSetAccess(slab_va, slab_bytes_, &access, 1u);
        last_cu_error_ = static_cast<int>(acc_rc);
        if (!is_cu_ok(acc_rc)) {
            (void)api_.fn_cuMemUnmap(slab_va, slab_bytes_);
            (void)api_.fn_cuMemRelease(handle);
            return VmmStatus::kSetAccessFailed;
        }

        const auto t1 = std::chrono::steady_clock::now();
        last_map_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_map_ms_ += last_map_ms_;
        grow_count_ += 1u;

        handles_.push_back(handle);
        mapped_slabs_ += 1u;
        return VmmStatus::kOk;
    }

    /*
     * Unmaps and releases the top physical slab (`cuMemUnmap` + `cuMemRelease`), returning
     * physical pages to the OS while keeping the virtual address reservation intact.
     * Caller must ensure no in-flight GPU work references the top slab before shrinking.
     */
    VmmStatus shrink_slab() {
        if (!reserved_) return VmmStatus::kNotReserved;
        if (mapped_slabs_ == 0u) return VmmStatus::kPoolEmpty;

        const auto t0 = std::chrono::steady_clock::now();

        const size_t top_idx = mapped_slabs_ - 1u;
        const CuDevicePtr slab_va =
            base_va_ + static_cast<CuDevicePtr>(top_idx) * static_cast<CuDevicePtr>(slab_bytes_);
        const CuMemGenericAllocationHandle handle = handles_[top_idx];

        const CuResult unmap_rc   = api_.fn_cuMemUnmap(slab_va, slab_bytes_);
        const CuResult release_rc = api_.fn_cuMemRelease(handle);

        handles_.pop_back();
        mapped_slabs_ -= 1u;
        shrink_count_ += 1u;

        const auto t1 = std::chrono::steady_clock::now();
        last_unmap_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (!is_cu_ok(unmap_rc)) {
            last_cu_error_ = static_cast<int>(unmap_rc);
            return VmmStatus::kUnmapFailed;
        }
        if (!is_cu_ok(release_rc)) {
            last_cu_error_ = static_cast<int>(release_rc);
            return VmmStatus::kReleaseFailed;
        }
        last_cu_error_ = 0;
        return VmmStatus::kOk;
    }

    VmmStatus grow_to(size_t target_slabs) {
        if (!reserved_) return VmmStatus::kNotReserved;
        if (target_slabs > max_slabs_) return VmmStatus::kPoolFull;
        while (mapped_slabs_ < target_slabs) {
            const VmmStatus st = grow_slab();
            if (st != VmmStatus::kOk) return st;
        }
        return VmmStatus::kOk;
    }

    VmmStatus shrink_to(size_t target_slabs) {
        if (!reserved_) return VmmStatus::kNotReserved;
        while (mapped_slabs_ > target_slabs) {
            const VmmStatus st = shrink_slab();
            if (st != VmmStatus::kOk) return st;
        }
        return VmmStatus::kOk;
    }

    void destroy() {
        if (reserved_) {
            while (mapped_slabs_ > 0u) {
                (void)shrink_slab();
            }
            if (base_va_ != 0 && api_.fn_cuMemAddressFree != nullptr) {
                (void)api_.fn_cuMemAddressFree(base_va_, total_va_bytes_);
            }
            base_va_        = 0;
            granularity_    = 0;
            slab_bytes_     = 0;
            total_va_bytes_ = 0;
            max_slabs_      = 0;
            mapped_slabs_   = 0;
            device_id_      = -1;
            handles_.clear();
            reserved_       = false;
        }
        if (dl_handle_ != nullptr) {
            (void)dlclose(dl_handle_);
            dl_handle_ = nullptr;
            api_       = DriverVmmApi{};
        }
    }

    void* base_ptr() const {
        return reserved_ ? reinterpret_cast<void*>(static_cast<uintptr_t>(base_va_)) : nullptr;
    }

    void* slab_ptr(size_t slab_idx) const {
        if (!reserved_ || slab_idx >= mapped_slabs_) return nullptr;
        const CuDevicePtr va =
            base_va_ + static_cast<CuDevicePtr>(slab_idx) * static_cast<CuDevicePtr>(slab_bytes_);
        return reinterpret_cast<void*>(static_cast<uintptr_t>(va));
    }

    CuDevicePtr base_va() const        { return base_va_; }
    size_t      granularity() const    { return granularity_; }
    size_t      slab_bytes() const     { return slab_bytes_; }
    size_t      max_slabs() const      { return max_slabs_; }
    size_t      mapped_slabs() const   { return mapped_slabs_; }
    size_t      reserved_bytes() const { return total_va_bytes_; }
    size_t      mapped_bytes() const   { return mapped_slabs_ * slab_bytes_; }
    int         device_id() const      { return device_id_; }
    int         last_cu_error() const  { return last_cu_error_; }
    double      last_map_ms() const    { return last_map_ms_; }
    double      last_unmap_ms() const  { return last_unmap_ms_; }
    double      total_map_ms() const   { return total_map_ms_; }
    uint64_t    grow_count() const     { return grow_count_; }
    uint64_t    shrink_count() const   { return shrink_count_; }
    bool        is_reserved() const    { return reserved_; }

private:
    struct DriverVmmApi {
        CuResult (*fn_cuInit)(unsigned int) = nullptr;
        CuResult (*fn_cuCtxGetCurrent)(CuContext*) = nullptr;
        CuResult (*fn_cuMemGetAllocationGranularity)(size_t*, const CuMemAllocationProp*, CuMemAllocGranFlags) = nullptr;
        CuResult (*fn_cuMemAddressReserve)(CuDevicePtr*, size_t, size_t, CuDevicePtr, unsigned long long) = nullptr;
        CuResult (*fn_cuMemAddressFree)(CuDevicePtr, size_t) = nullptr;
        CuResult (*fn_cuMemCreate)(CuMemGenericAllocationHandle*, size_t, const CuMemAllocationProp*, unsigned long long) = nullptr;
        CuResult (*fn_cuMemMap)(CuDevicePtr, size_t, size_t, CuMemGenericAllocationHandle, unsigned long long) = nullptr;
        CuResult (*fn_cuMemUnmap)(CuDevicePtr, size_t) = nullptr;
        CuResult (*fn_cuMemRelease)(CuMemGenericAllocationHandle) = nullptr;
        CuResult (*fn_cuMemSetAccess)(CuDevicePtr, size_t, const CuMemAccessDesc*, size_t) = nullptr;
    };

    template <typename FnPtr>
    static bool load_sym(void* lib, const char* name, FnPtr& out) {
        void* sym = dlsym(lib, name);
        if (sym == nullptr) {
            out = nullptr;
            return false;
        }
        std::memcpy(&out, &sym, sizeof(out));
        return true;
    }

    static bool is_cu_ok(CuResult r) {
#if BE_STAGED_VMM_HAS_CUDA_H
        return r == CUDA_SUCCESS;
#else
        return r == vmm_abi::CUDA_SUCCESS;
#endif
    }

    static bool is_cu_unsupported(CuResult r) {
#if BE_STAGED_VMM_HAS_CUDA_H
        return r == CUDA_ERROR_NOT_SUPPORTED;
#else
        return r == vmm_abi::CUDA_ERROR_NOT_SUPPORTED;
#endif
    }

    bool ensure_driver_loaded() {
        if (dl_handle_ != nullptr && api_.fn_cuMemCreate != nullptr) {
            return true;
        }
        dl_handle_ = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (dl_handle_ == nullptr) {
            dl_handle_ = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (dl_handle_ == nullptr) {
            return false;
        }

        DriverVmmApi loaded{};
        const bool ok =
            load_sym(dl_handle_, "cuInit", loaded.fn_cuInit) &&
            load_sym(dl_handle_, "cuCtxGetCurrent", loaded.fn_cuCtxGetCurrent) &&
            load_sym(dl_handle_, "cuMemGetAllocationGranularity", loaded.fn_cuMemGetAllocationGranularity) &&
            load_sym(dl_handle_, "cuMemAddressReserve", loaded.fn_cuMemAddressReserve) &&
            load_sym(dl_handle_, "cuMemAddressFree", loaded.fn_cuMemAddressFree) &&
            load_sym(dl_handle_, "cuMemCreate", loaded.fn_cuMemCreate) &&
            load_sym(dl_handle_, "cuMemMap", loaded.fn_cuMemMap) &&
            load_sym(dl_handle_, "cuMemUnmap", loaded.fn_cuMemUnmap) &&
            load_sym(dl_handle_, "cuMemRelease", loaded.fn_cuMemRelease) &&
            load_sym(dl_handle_, "cuMemSetAccess", loaded.fn_cuMemSetAccess);

        if (!ok) {
            (void)dlclose(dl_handle_);
            dl_handle_ = nullptr;
            api_       = DriverVmmApi{};
            return false;
        }
        api_ = loaded;
        return true;
    }

    void*                                     dl_handle_      = nullptr;
    DriverVmmApi                              api_{};
    CuMemAllocationProp                       alloc_prop_{};
    CuDevicePtr                               base_va_        = 0;
    size_t                                    granularity_    = 0;
    size_t                                    slab_bytes_     = 0;
    size_t                                    total_va_bytes_ = 0;
    size_t                                    max_slabs_      = 0;
    size_t                                    mapped_slabs_   = 0;
    int                                       device_id_      = -1;
    int                                       last_cu_error_  = 0;
    double                                    last_map_ms_    = 0.0;
    double                                    last_unmap_ms_  = 0.0;
    double                                    total_map_ms_   = 0.0;
    uint64_t                                  grow_count_     = 0;
    uint64_t                                  shrink_count_   = 0;
    bool                                      reserved_       = false;
    std::vector<CuMemGenericAllocationHandle> handles_{};
};

} /* namespace bloodengine::spark::staged_vmm */
