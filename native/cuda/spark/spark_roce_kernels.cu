/*
 * spark_roce_kernels.cu — Zero-spill, zero-CPU-sync GB10 UMA NIC-coherent collective &
 *                         PDL mega-fused AllReduce + ResidualAdd + RMSNorm (+ MXFP8) kernels.
 *
 * Enforces:
 *   1. Strict `gpu_ready_seq -> host-proxy 2-WR RDMA + send-CQ slot-wrap drain -> cpu_done_seq`
 *      system-coherent handshake (`st.release.sys` / `ld.acquire.sys`), eliminating GPU-vs-proxy
 *      descriptor races and send-slab DMA clobbers.
 *   2. Exact per-kernel-template `cudaOccupancyMaxActiveBlocksPerMultiprocessor` cooperative grid
 *      capping (`<= 24` CTAs) so multi-CTA barriers never deadlock on any TP=2/3/4 configuration.
 *   3. Bounded GPU spin deadline (`120M` spins -> `atomicOr_system(&ctx->fault, 1u)`) so peer
 *      failure never hangs a GPU context permanently.
 *   4. System-coherent `dev_seq` (`ld.acquire.sys.global.u64`) and 100% warp-convergent
 *      `__shfl_xor_sync(0xFFFFFFFFu, ...)` across arbitrary hidden sizes.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "be_quant_math.cuh"

/* Shared mapped GPU <-> Host-Proxy ring control & 4-slot slab table (must match spark_roce.cpp) */
struct alignas(64) BeRoceGpuCtx {
    /* Cacheline 0: GPU -> Host-Proxy doorbell */
    volatile uint64_t gpu_ready_seq;
    volatile uint64_t dev_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    volatile uint32_t gpu_op;
    uint32_t          pad_cl0[9];

    /* Cacheline 1: Host-Proxy -> GPU completion & fault status (isolated 64B cacheline!) */
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint32_t          rank;
    uint32_t          world_size;
    uint32_t          num_cw_rails;
    uint32_t          num_ccw_rails;
    uint32_t          pad_cl1;
    uint64_t          buf_bytes;
    uint32_t*         d_bar;          /* [2] in GPU L2 device memory: [0]=arrived, [1]=gen */
    uint32_t          pad_cl1b[4];

    /* Cachelines 2..3: Device-mapped UMA slab pointers for 4 rotating slots */
    void*             d_send[4];
    void*             d_recv[4][3];   /* [slot][0=CW, 1=CCW, 2=OPP] */
};

namespace bloodengine::spark::roce {

using namespace bloodengine::cuda_math;

static constexpr uint32_t kRoceMaxSpinIters = 120000000u;

__device__ __forceinline__ void st_wt_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(ptr), "r"(v));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_wt_u16(uint16_t* ptr, uint16_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.u16 [%0], %1;" :: "l"(ptr), "h"(v));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ld_cv_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void st_rel_sys_u64(volatile uint64_t* ptr, uint64_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#else
    *ptr = val;
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint64_t ld_acq_sys_u64(const volatile uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
#else
    uint64_t val = *ptr;
    __threadfence_system();
    return val;
#endif
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const volatile uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
#else
    uint32_t val = *ptr;
    __threadfence_system();
    return val;
#endif
}

/* Use BE_PDL_ENTRY() at kernel start and BE_PDL_TAIL() after final global stores (from be_quant_math.cuh) */

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_8) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = warp_reduce_sum(v);
    if (lane == 0u) smem_8[wid] = v;
    __syncthreads();
    float tot = (lane < 8u) ? smem_8[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    __syncthreads();
    return tot;
}

/* Elected CTA thread 0: strict gpu_ready_seq -> proxy 2-WR RDMA -> cpu_done_seq handshake + timeout */
__device__ __forceinline__ void roce_signal_and_wait_thread0(
    BeRoceGpuCtx* ctx, uint64_t prev_seq, uint32_t slot, uint32_t nbytes)
{
    const uint64_t seq = prev_seq + 1ULL;
    ctx->gpu_slot   = slot;
    ctx->gpu_nbytes = nbytes;
    ctx->gpu_op     = 1u;
    st_rel_sys_u64(&ctx->dev_seq, seq);
    __threadfence_system();
    st_rel_sys_u64(&ctx->gpu_ready_seq, seq);

    uint32_t spins = 0u;
    for (;;) {
        if (ld_acq_sys_u64(&ctx->cpu_done_seq) >= seq) {
            __threadfence_system();
            return;
        }
        if ((spins & 63u) == 0u && ld_acq_sys_u32(&ctx->fault) != 0u) {
            return;
        }
        if (++spins >= kRoceMaxSpinIters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
            atomicOr_system(const_cast<uint32_t*>(&ctx->fault), 1u);
#endif
            __threadfence_system();
            return;
        }
        if (spins > 8192u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32u);
#endif
        }
    }
}

/* Deadlock-free multi-CTA cooperative barrier + zero-CPU-sync RoCEv2 exchange */
__device__ __forceinline__ void coop_barrier_and_roce_xchg(
    BeRoceGpuCtx* ctx, uint32_t num_ctas, uint64_t prev_seq, uint32_t slot, uint32_t nbytes)
{
    __syncthreads();
    if (num_ctas <= 1u) {
        if (threadIdx.x == 0u) {
            roce_signal_and_wait_thread0(ctx, prev_seq, slot, nbytes);
        }
        __syncthreads();
        return;
    }
    if (threadIdx.x == 0u) {
        uint32_t* d_bar = ctx->d_bar;
        uint32_t cur_gen = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_gen) : "l"(d_bar + 1) : "memory");
        const uint32_t target_gen = cur_gen + 1u;
        __threadfence_system();
        const uint32_t prev = atomicAdd(d_bar, 1u);
        if (prev == num_ctas - 1u) {
            d_bar[0] = 0u;
            roce_signal_and_wait_thread0(ctx, prev_seq, slot, nbytes);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(d_bar + 1), "r"(target_gen) : "memory");
        } else {
            uint32_t spins = 0u;
            for (;;) {
                uint32_t g = 0u;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(d_bar + 1) : "memory");
                if (static_cast<int32_t>(g - target_gen) >= 0) break;
                if ((spins & 127u) == 127u && ld_acq_sys_u32(&ctx->fault) != 0u) break;
                if (++spins >= kRoceMaxSpinIters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
                    atomicOr_system(const_cast<uint32_t*>(&ctx->fault), 1u);
#endif
                    break;
                }
                if (spins > 8192u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    __nanosleep(32u);
#endif
                }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t add2_bf16_u32(uint32_t a, uint32_t b) {
    float x = __uint_as_float(a << 16) + __uint_as_float(b << 16);
    float y = __uint_as_float(a & 0xFFFF0000u) + __uint_as_float(b & 0xFFFF0000u);
    __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 add_bf16x8_u4(uint4 a, uint4 b) {
    return make_uint4(
        add2_bf16_u32(a.x, b.x), add2_bf16_u32(a.y, b.y),
        add2_bf16_u32(a.z, b.z), add2_bf16_u32(a.w, b.w));
}

template <int WS>
__device__ __forceinline__ void reduce_ordered_bf16x8_f32(
    uint4 loc, const uint4* cw_p, const uint4* ccw_p, const uint4* opp_p,
    size_t idx, uint32_t rank, float (&out_f)[8])
{
    if constexpr (WS == 1) {
        unpack_bf16x8_u4(loc, out_f);
    } else if constexpr (WS == 2) {
        const uint4 peer = load_u4_nic_coherent(cw_p + idx);
        const uint4 r0 = (rank == 0u) ? loc  : peer;
        const uint4 r1 = (rank == 0u) ? peer : loc;
        float f0[8], f1[8];
        unpack_bf16x8_u4(r0, f0);
        unpack_bf16x8_u4(r1, f1);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out_f[k] = round_bf16_f32(f0[k] + f1[k]);
    } else if constexpr (WS == 3) {
        const uint4 cw  = load_u4_nic_coherent(cw_p + idx);
        const uint4 ccw = load_u4_nic_coherent(ccw_p + idx);
        uint4 r0, r1, r2;
        if (rank == 0u)      { r0 = loc; r1 = cw;  r2 = ccw; }
        else if (rank == 1u) { r0 = ccw; r1 = loc; r2 = cw;  }
        else                 { r0 = cw;  r1 = ccw; r2 = loc; }
        float f0[8], f1[8], f2[8];
        unpack_bf16x8_u4(r0, f0);
        unpack_bf16x8_u4(r1, f1);
        unpack_bf16x8_u4(r2, f2);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out_f[k] = round_bf16_f32((f0[k] + f1[k]) + f2[k]);
    } else {
        const uint4 cw  = load_u4_nic_coherent(cw_p + idx);
        const uint4 ccw = load_u4_nic_coherent(ccw_p + idx);
        const uint4 opp = load_u4_nic_coherent(opp_p + idx);
        uint4 r0, r1, r2, r3;
        if (rank == 0u)      { r0 = loc; r1 = cw;  r2 = opp; r3 = ccw; }
        else if (rank == 1u) { r0 = ccw; r1 = loc; r2 = cw;  r3 = opp; }
        else if (rank == 2u) { r0 = opp; r1 = ccw; r2 = loc; r3 = cw;  }
        else                 { r0 = cw;  r1 = opp; r2 = ccw; r3 = loc; }
        float f0[8], f1[8], f2[8], f3[8];
        unpack_bf16x8_u4(r0, f0);
        unpack_bf16x8_u4(r1, f1);
        unpack_bf16x8_u4(r2, f2);
        unpack_bf16x8_u4(r3, f3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out_f[k] = round_bf16_f32((f0[k] + f1[k]) + (f2[k] + f3[k]));
    }
}

/* 1-Launch Zero-Sync Cooperative BF16 In-Place AllReduce (WS = 2, 3, 4) */
template <int WS>
__global__ __launch_bounds__(256, 3) void k_spark_roce_allreduce_bf16_inplace(
    BeRoceGpuCtx* __restrict__ ctx,
    __nv_bfloat16* __restrict__ d_buf,
    size_t elems)
{
    BE_PDL_ENTRY();
    const uint64_t prev_seq = ld_acq_sys_u64(&ctx->dev_seq);
    const uint32_t slot = static_cast<uint32_t>(prev_seq & 3ULL);
    const uint32_t rank = ctx->rank;
    const size_t   nbytes = elems * sizeof(uint16_t);
    const size_t   tid = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL);
    const size_t n_u4 = aligned16 ? (elems >> 3u) : 0ULL;

    if (aligned16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(d_buf);
        uint4* dst4 = reinterpret_cast<uint4*>(ctx->d_send[slot]);
        for (size_t i = tid; i < n_u4; i += stride) {
            store_u4_nic_coherent(dst4 + i, src4[i]);
        }
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(ctx->d_send[slot]);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(d_buf);
        for (size_t e = (n_u4 << 3u) + tid; e < elems; e += stride) {
            st_wt_u16(dst16 + e, src16[e]);
        }
    } else {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(ctx->d_send[slot]);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(d_buf);
        for (size_t e = tid; e < elems; e += stride) {
            st_wt_u16(dst16 + e, src16[e]);
        }
    }

    coop_barrier_and_roce_xchg(ctx, gridDim.x, prev_seq, slot, static_cast<uint32_t>(nbytes));
    if (ld_acq_sys_u32(&ctx->fault) != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const void* p_cw  = ctx->d_recv[slot][0];
    const void* p_ccw = ctx->d_recv[slot][1];
    const void* p_opp = ctx->d_recv[slot][2];

    if (aligned16) {
        uint4* b4 = reinterpret_cast<uint4*>(d_buf);
        const uint4* cw4  = reinterpret_cast<const uint4*>(p_cw);
        const uint4* ccw4 = reinterpret_cast<const uint4*>(p_ccw);
        const uint4* opp4 = reinterpret_cast<const uint4*>(p_opp);
        for (size_t i = tid; i < n_u4; i += stride) {
            float rf[8];
            reduce_ordered_bf16x8_f32<WS>(b4[i], cw4, ccw4, opp4, i, rank, rf);
            b4[i] = pack_bf16x8_u4(rf);
        }
    }

    const size_t tail0 = aligned16 ? (n_u4 << 3u) : 0ULL;
    const uint16_t* cw16  = reinterpret_cast<const uint16_t*>(p_cw);
    const uint16_t* ccw16 = reinterpret_cast<const uint16_t*>(p_ccw);
    const uint16_t* opp16 = reinterpret_cast<const uint16_t*>(p_opp);
    uint16_t* b16 = reinterpret_cast<uint16_t*>(d_buf);
    for (size_t e = tail0 + tid; e < elems; e += stride) {
        float loc = __uint_as_float(static_cast<uint32_t>(b16[e]) << 16);
        float sum = loc;
        if constexpr (WS == 2) {
            float pw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + e)) << 16);
            sum = (rank == 0u) ? (loc + pw) : (pw + loc);
        } else if constexpr (WS == 3) {
            float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + e)) << 16);
            float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + e)) << 16);
            float r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : cw);
            float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ccw);
            float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : loc);
            sum = (r0 + r1) + r2;
        } else if constexpr (WS == 4) {
            float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + e)) << 16);
            float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + e)) << 16);
            float opp = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(opp16 + e)) << 16);
            float r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
            float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ((rank == 2u) ? ccw : opp));
            float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? loc : ccw));
            float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : loc));
            sum = (r0 + r1) + (r2 + r3);
        }
        b16[e] = f32_to_bf16_bits_rn(sum);
    }
    BE_PDL_TAIL();
}

/* 1-Launch Zero-Sync Cooperative FP32 In-Place AllReduce (WS = 2, 3, 4) */
template <int WS>
__global__ __launch_bounds__(256, 3) void k_spark_roce_allreduce_f32_inplace(
    BeRoceGpuCtx* __restrict__ ctx,
    float* __restrict__ d_buf,
    size_t elems)
{
    BE_PDL_ENTRY();
    const uint64_t prev_seq = ld_acq_sys_u64(&ctx->dev_seq);
    const uint32_t slot = static_cast<uint32_t>(prev_seq & 3ULL);
    const uint32_t rank = ctx->rank;
    const size_t   nbytes = elems * sizeof(float);
    const size_t   tid = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t   stride = static_cast<size_t>(gridDim.x) * 256ULL;

    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(d_buf);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(ctx->d_send[slot]);
    for (size_t e = tid; e < elems; e += stride) {
        st_wt_u32(dst32 + e, src32[e]);
    }

    coop_barrier_and_roce_xchg(ctx, gridDim.x, prev_seq, slot, static_cast<uint32_t>(nbytes));
    if (ld_acq_sys_u32(&ctx->fault) != 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t* cw32  = reinterpret_cast<const uint32_t*>(ctx->d_recv[slot][0]);
    const uint32_t* ccw32 = reinterpret_cast<const uint32_t*>(ctx->d_recv[slot][1]);
    const uint32_t* opp32 = reinterpret_cast<const uint32_t*>(ctx->d_recv[slot][2]);
    for (size_t e = tid; e < elems; e += stride) {
        float loc = d_buf[e];
        float sum = loc;
        if constexpr (WS == 2) {
            float pw = __uint_as_float(ld_cv_u32(cw32 + e));
            sum = (rank == 0u) ? (loc + pw) : (pw + loc);
        } else if constexpr (WS == 3) {
            float cw  = __uint_as_float(ld_cv_u32(cw32 + e));
            float ccw = __uint_as_float(ld_cv_u32(ccw32 + e));
            float r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : cw);
            float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ccw);
            float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : loc);
            sum = (r0 + r1) + r2;
        } else if constexpr (WS == 4) {
            float cw  = __uint_as_float(ld_cv_u32(cw32 + e));
            float ccw = __uint_as_float(ld_cv_u32(ccw32 + e));
            float opp = __uint_as_float(ld_cv_u32(opp32 + e));
            float r0 = (rank == 0u) ? loc : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
            float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? loc : ((rank == 2u) ? ccw : opp));
            float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? loc : ccw));
            float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : loc));
            sum = (r0 + r1) + (r2 + r3);
        }
        d_buf[e] = sum;
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * 1-LAUNCH PDL SUPER-MEGAKERNEL:
 *   [local + optional extra] -> Lock-Free 2-WR RoCEv2 AllReduce (WS=1,2,3,4)
 *   -> In-Place Residual Add -> Next-Layer RMSNorm -> BF16 OR OCP MXFP8 (E4M3 + UE8M0 g32)
 *   Handles arbitrary `cols` (including `cols % 8 != 0` tail columns in BF16 mode), checks
 *   `ctx->fault`, and fires `BE_PDL_TAIL()` after final stores!
 * ========================================================================================= */
template <int WS, bool EMIT_MXFP8>
__global__ __launch_bounds__(256, 3) void k_spark_roce_allreduce_rmsnorm(
    BeRoceGpuCtx*        __restrict__ ctx,
    const __nv_bfloat16* __restrict__ d_local,
    const __nv_bfloat16* __restrict__ d_extra,
    __nv_bfloat16*       __restrict__ d_residual,
    const __nv_bfloat16* __restrict__ d_norm_w,
    void*                __restrict__ d_out,
    uint8_t*             __restrict__ d_out_scales,
    uint32_t rows,
    uint32_t cols,
    float    eps)
{
    BE_PDL_ENTRY();

    __shared__ __align__(16) uint4 s_row[1024]; /* 16 KiB: caches up to D = 8192 BF16 */
    __shared__ float s_wsum[8];

    const bool vec8_ok = ((cols & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_local) & 15ULL) == 0ULL) &&
        (!d_extra || (reinterpret_cast<uintptr_t>(d_extra) & 15ULL) == 0ULL) &&
        (!d_residual || (reinterpret_cast<uintptr_t>(d_residual) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(d_norm_w) & 15ULL) == 0ULL) &&
        (EMIT_MXFP8 || (reinterpret_cast<uintptr_t>(d_out) & 15ULL) == 0ULL);

    const uint32_t d8 = vec8_ok ? (cols >> 3u) : 0u;
    const bool single_row_smem = vec8_ok && (rows <= gridDim.x) && (d8 <= 1024u);
    uint32_t slot = 0u;
    uint32_t rank = 0u;

    if constexpr (WS > 1) {
        const uint64_t prev_seq = ld_acq_sys_u64(&ctx->dev_seq);
        slot = static_cast<uint32_t>(prev_seq & 3ULL);
        rank = ctx->rank;
        if (vec8_ok) {
            uint4* send_base = reinterpret_cast<uint4*>(ctx->d_send[slot]);
            for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
                const size_t roff = static_cast<size_t>(row) * d8;
                const uint4* lp = reinterpret_cast<const uint4*>(d_local) + roff;
                const uint4* ep = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
                uint4* sp = send_base + roff;
                for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                    uint4 v = ep ? add_bf16x8_u4(lp[i], ep[i]) : lp[i];
                    store_u4_nic_coherent(sp + i, v);
                    if (single_row_smem) s_row[i] = v;
                }
            }
        } else {
            uint16_t* send16 = reinterpret_cast<uint16_t*>(ctx->d_send[slot]);
            const uint16_t* loc16 = reinterpret_cast<const uint16_t*>(d_local);
            const uint16_t* ext16 = reinterpret_cast<const uint16_t*>(d_extra);
            for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
                const size_t base = static_cast<size_t>(row) * cols;
                for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                    float v = __uint_as_float(static_cast<uint32_t>(loc16[base + c]) << 16);
                    if (ext16) v += __uint_as_float(static_cast<uint32_t>(ext16[base + c]) << 16);
                    st_wt_u16(send16 + base + c, f32_to_bf16_bits_rn(v));
                }
            }
        }
        const uint32_t nbytes = rows * cols * static_cast<uint32_t>(sizeof(uint16_t));
        coop_barrier_and_roce_xchg(ctx, gridDim.x, prev_seq, slot, nbytes);
        if (ld_acq_sys_u32(&ctx->fault) != 0u) {
            BE_PDL_TAIL();
            return;
        }
    }

    /* Scalar fallback for non-multiple-of-8 `cols` or unaligned BF16 buffers (never drops tail cols!) */
    if (!vec8_ok) {
        if constexpr (!EMIT_MXFP8) {
            const uint16_t* loc16 = reinterpret_cast<const uint16_t*>(d_local);
            const uint16_t* ext16 = reinterpret_cast<const uint16_t*>(d_extra);
            uint16_t*       res16 = reinterpret_cast<uint16_t*>(d_residual);
            const uint16_t* nw16  = reinterpret_cast<const uint16_t*>(d_norm_w);
            uint16_t*       out16 = reinterpret_cast<uint16_t*>(d_out);
            const uint16_t* cw16  = (WS > 1) ? reinterpret_cast<const uint16_t*>(ctx->d_recv[slot][0]) : nullptr;
            const uint16_t* ccw16 = (WS > 2) ? reinterpret_cast<const uint16_t*>(ctx->d_recv[slot][1]) : nullptr;
            const uint16_t* opp16 = (WS > 3) ? reinterpret_cast<const uint16_t*>(ctx->d_recv[slot][2]) : nullptr;
            uint16_t* s_u16 = reinterpret_cast<uint16_t*>(s_row);

            auto red_elem = [&](size_t idx) -> float {
                float lv = __uint_as_float(static_cast<uint32_t>(loc16[idx]) << 16);
                if (ext16) lv = round_bf16_f32(lv + __uint_as_float(static_cast<uint32_t>(ext16[idx]) << 16));
                float sum = lv;
                if constexpr (WS == 2) {
                    float pw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    sum = round_bf16_f32((rank == 0u) ? (lv + pw) : (pw + lv));
                } else if constexpr (WS == 3) {
                    float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + idx)) << 16);
                    float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : cw);
                    float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ccw);
                    float r2 = (rank == 0u) ? ccw : ((rank == 1u) ? cw  : lv);
                    sum = round_bf16_f32((r0 + r1) + r2);
                } else if constexpr (WS == 4) {
                    float cw  = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(cw16 + idx)) << 16);
                    float ccw = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(ccw16 + idx)) << 16);
                    float opp = __uint_as_float(static_cast<uint32_t>(ld_cv_u16(opp16 + idx)) << 16);
                    float r0 = (rank == 0u) ? lv  : ((rank == 1u) ? ccw : ((rank == 2u) ? opp : cw));
                    float r1 = (rank == 0u) ? cw  : ((rank == 1u) ? lv  : ((rank == 2u) ? ccw : opp));
                    float r2 = (rank == 0u) ? opp : ((rank == 1u) ? cw  : ((rank == 2u) ? lv  : ccw));
                    float r3 = (rank == 0u) ? ccw : ((rank == 1u) ? opp : ((rank == 2u) ? cw  : lv));
                    sum = round_bf16_f32((r0 + r1) + (r2 + r3));
                }
                return sum;
            };

            for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
                const size_t base = static_cast<size_t>(row) * cols;
                float sq = 0.0f;
                for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                    float rf = red_elem(base + c);
                    if (res16) {
                        rf = round_bf16_f32(rf + __uint_as_float(static_cast<uint32_t>(res16[base + c]) << 16));
                        res16[base + c] = f32_to_bf16_bits_rn(rf);
                    }
                    if (cols <= 8192u) s_u16[c] = f32_to_bf16_bits_rn(rf);
                    sq = fmaf(rf, rf, sq);
                }
                const float tot = block_reduce_sum_256(sq, s_wsum);
                const float inv = rsqrtf(tot / static_cast<float>(cols) + eps);
                for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
                    float fv;
                    if (cols <= 8192u) fv = __uint_as_float(static_cast<uint32_t>(s_u16[c]) << 16);
                    else if (res16)    fv = __uint_as_float(static_cast<uint32_t>(res16[base + c]) << 16);
                    else               fv = red_elem(base + c);
                    const float wv = __uint_as_float(static_cast<uint32_t>(nw16[c]) << 16);
                    out16[base + c] = f32_to_bf16_bits_rn(round_bf16_f32(fv * inv) * wv);
                }
                if (rows > gridDim.x) __syncthreads();
            }
        }
        BE_PDL_TAIL();
        return;
    }

    const uint4* cw_all  = (WS > 1) ? reinterpret_cast<const uint4*>(ctx->d_recv[slot][0]) : nullptr;
    const uint4* ccw_all = (WS > 2) ? reinterpret_cast<const uint4*>(ctx->d_recv[slot][1]) : nullptr;
    const uint4* opp_all = (WS > 3) ? reinterpret_cast<const uint4*>(ctx->d_recv[slot][2]) : nullptr;
    const uint4* wp = reinterpret_cast<const uint4*>(d_norm_w);

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t roff = static_cast<size_t>(row) * d8;
        const uint4* lp = reinterpret_cast<const uint4*>(d_local) + roff;
        const uint4* ep = d_extra ? (reinterpret_cast<const uint4*>(d_extra) + roff) : nullptr;
        uint4* resp     = d_residual ? (reinterpret_cast<uint4*>(d_residual) + roff) : nullptr;
        const uint4* cw_p  = (WS > 1) ? (cw_all  + roff) : nullptr;
        const uint4* ccw_p = (WS > 2) ? (ccw_all + roff) : nullptr;
        const uint4* opp_p = (WS > 3) ? (opp_all + roff) : nullptr;

        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            uint4 loc_v;
            if (WS > 1 && single_row_smem) {
                loc_v = s_row[i];
            } else {
                loc_v = ep ? add_bf16x8_u4(lp[i], ep[i]) : lp[i];
            }
            float rf[8];
            reduce_ordered_bf16x8_f32<WS>(loc_v, cw_p, ccw_p, opp_p, i, rank, rf);
            if (resp) {
                float res_f[8];
                unpack_bf16x8_u4(resp[i], res_f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    rf[k] = round_bf16_f32(rf[k] + res_f[k]);
                }
                resp[i] = pack_bf16x8_u4(rf);
            }
            if (d8 <= 1024u) {
                s_row[i] = pack_bf16x8_u4(rf);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sq = fmaf(rf[k], rf[k], sq);
            }
        }
        const float tot = block_reduce_sum_256(sq, s_wsum);
        const float inv = rsqrtf(tot / static_cast<float>(cols) + eps);

        if constexpr (!EMIT_MXFP8) {
            uint4* outp = reinterpret_cast<uint4*>(d_out) + roff;
            for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                float fv[8], wv[8], ov[8];
                if (d8 <= 1024u) {
                    unpack_bf16x8_u4(s_row[i], fv);
                } else if (resp) {
                    unpack_bf16x8_u4(resp[i], fv);
                } else {
                    uint4 loc_v = ep ? add_bf16x8_u4(lp[i], ep[i]) : lp[i];
                    reduce_ordered_bf16x8_f32<WS>(loc_v, cw_p, ccw_p, opp_p, i, rank, fv);
                }
                unpack_bf16x8_u4(__ldg(&wp[i]), wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ov[k] = round_bf16_f32(fv[k] * inv) * wv[k];
                }
                outp[i] = pack_bf16x8_u4(ov);
            }
        } else {
            uint8_t* out_fp8 = reinterpret_cast<uint8_t*>(d_out) + static_cast<size_t>(row) * cols;
            uint8_t* out_sc  = d_out_scales + static_cast<size_t>(row) * (cols >> 5u);
            const uint32_t sub = threadIdx.x & 3u;
            const uint32_t d8_warp_pad = (d8 + 31u) & ~31u;
            for (uint32_t i = threadIdx.x; i < d8_warp_pad; i += 256u) {
                float nv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (i < d8) {
                    float fv[8], wv[8];
                    if (d8 <= 1024u) {
                        unpack_bf16x8_u4(s_row[i], fv);
                    } else if (resp) {
                        unpack_bf16x8_u4(resp[i], fv);
                    } else {
                        uint4 loc_v = ep ? add_bf16x8_u4(lp[i], ep[i]) : lp[i];
                        reduce_ordered_bf16x8_f32<WS>(loc_v, cw_p, ccw_p, opp_p, i, rank, fv);
                    }
                    unpack_bf16x8_u4(__ldg(&wp[i]), wv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        nv[k] = round_bf16_f32(fv[k] * inv) * wv[k];
                        amax = fmaxf(amax, fabsf(nv[k]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                if (i < d8) {
                    const uint8_t sc = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
                    uint2 q8;
                    q8.x = pack4_fp8_e4m3(nv[0] * inv_s, nv[1] * inv_s, nv[2] * inv_s, nv[3] * inv_s);
                    q8.y = pack4_fp8_e4m3(nv[4] * inv_s, nv[5] * inv_s, nv[6] * inv_s, nv[7] * inv_s);
                    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(i) * 8ULL) = q8;
                    if (sub == 0u) out_sc[i >> 2u] = sc;
                }
            }
        }
        if (rows > gridDim.x) __syncthreads();
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * Existing Staging & MXFP8 Reduce-Scatter Kernels (preserved 100% for ABI compatibility)
 * ========================================================================================= */
__global__ __launch_bounds__(256, 4) void k_roce_stage_to_nic(
    void* __restrict__ dst_nic,
    const void* __restrict__ src_gpu,
    size_t n_u4)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint4 v = reinterpret_cast<const uint4*>(src_gpu)[i];
        store_u4_nic_coherent(reinterpret_cast<uint4*>(dst_nic) + i, v);
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_copy_from_nic(
    void* __restrict__ dst_gpu,
    const void* __restrict__ src_nic,
    size_t n_u4)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint4 v = load_u4_nic_coherent(reinterpret_cast<const uint4*>(src_nic) + i);
        reinterpret_cast<uint4*>(dst_gpu)[i] = v;
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_reduce_bf16_tp2_ordered(
    __nv_bfloat16* __restrict__ d_buf,
    const __nv_bfloat16* __restrict__ h_peer_nic,
    size_t count,
    uint32_t rank)
{
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ULL;
    if (idx >= count) return;

    if (idx + 4ULL <= count) {
        const uint2 a = *reinterpret_cast<const uint2*>(d_buf + idx);
        const uint2 b = __ldcv(reinterpret_cast<const uint2*>(h_peer_nic + idx));
        const uint2 r0 = (rank == 0u) ? a : b;
        const uint2 r1 = (rank == 0u) ? b : a;
        *reinterpret_cast<uint2*>(d_buf + idx) = make_uint2(add2_bf16_u32(r0.x, r1.x), add2_bf16_u32(r0.y, r1.y));
    } else {
        for (size_t i = idx; i < count; ++i) {
            float a = __bfloat162float(d_buf[i]);
            uint16_t raw_b = __ldcv(reinterpret_cast<const uint16_t*>(h_peer_nic + i));
            float b = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw_b));
            d_buf[i] = __float2bfloat16_rn((rank == 0u) ? (a + b) : (b + a));
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_reduce_f32_tp2_ordered(
    float* __restrict__ d_buf,
    const float* __restrict__ h_peer_nic,
    size_t count,
    uint32_t rank)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float a = d_buf[idx];
    const float b = __ldcv(h_peer_nic + idx);
    d_buf[idx] = (rank == 0u) ? (a + b) : (b + a);
}

/* 100% Warp-Convergent BF16 -> OCP MXFP8 Pack (zero divergent __shfl_xor_sync UB!) */
__global__ __launch_bounds__(256, 4) void k_roce_pack_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_fp8_nic,
    uint8_t* __restrict__ dst_sc_nic,
    size_t num_groups32)
{
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t g = tid_g >> 2u;
    const uint32_t sub = static_cast<uint32_t>(tid_g & 3ULL);
    const bool valid = (g < num_groups32);

    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float amax = 0.0f;
    const size_t base = g * 32ULL + static_cast<size_t>(sub) * 8ULL;
    if (valid) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(src_bf16 + base));
        v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xFFFF0000u);
        v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xFFFF0000u);
        v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xFFFF0000u);
        v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xFFFF0000u);
        amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                     fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    if (!valid) return;

    const uint8_t sc = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);

    uint2 out8;
    out8.x = pack4_fp8_e4m3(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
    out8.y = pack4_fp8_e4m3(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
    uint2* dp = reinterpret_cast<uint2*>(dst_fp8_nic + base);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" :: "l"(dp), "r"(out8.x), "r"(out8.y));
#else
    *dp = out8;
#endif
    if (sub == 0u) {
        uint32_t sc32 = sc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(dst_sc_nic + g), "r"(sc32));
#else
        dst_sc_nic[g] = sc;
#endif
    }
}

__global__ __launch_bounds__(256, 4) void k_roce_reduce_mxfp8_tp2_ordered(
    const __nv_bfloat16* __restrict__ local_bf16,
    const uint8_t* __restrict__ peer_fp8_nic,
    const uint8_t* __restrict__ peer_sc_nic,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t num_elems,
    uint32_t rank)
{
    const size_t base = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8ULL;
    if (base >= num_elems) return;
    if (base + 8ULL <= num_elems) {
        const uint4 lv = *reinterpret_cast<const uint4*>(local_bf16 + base);
        const uint2 pv = __ldcv(reinterpret_cast<const uint2*>(peer_fp8_nic + base));
        const float sc = decode_ue8m0_f32(__ldcv(peer_sc_nic + (base >> 5u)));
        auto combine2 = [sc, rank](uint32_t loc2, uint32_t fp8_2) -> uint32_t {
            float l0 = __uint_as_float(loc2 << 16);
            float l1 = __uint_as_float(loc2 & 0xFFFF0000u);
            float p0 = fp8_e4m3_to_f32(static_cast<uint8_t>(fp8_2 & 0xFFu)) * sc;
            float p1 = fp8_e4m3_to_f32(static_cast<uint8_t>((fp8_2 >> 8) & 0xFFu)) * sc;
            float s0 = (rank == 0u) ? (l0 + p0) : (p0 + l0);
            float s1 = (rank == 0u) ? (l1 + p1) : (p1 + l1);
            __nv_bfloat162 out = __floats2bfloat162_rn(s0, s1);
            return *reinterpret_cast<const uint32_t*>(&out);
        };
        uint4 res;
        res.x = combine2(lv.x, pv.x);
        res.y = combine2(lv.y, pv.x >> 16);
        res.z = combine2(lv.z, pv.y);
        res.w = combine2(lv.w, pv.y >> 16);
        *reinterpret_cast<uint4*>(out_bf16 + base) = res;
    } else {
        for (size_t idx = base; idx < num_elems; ++idx) {
            const float loc = __bfloat162float(local_bf16[idx]);
            const float peer = fp8_e4m3_to_f32(__ldcv(peer_fp8_nic + idx)) * decode_ue8m0_f32(__ldcv(peer_sc_nic + (idx >> 5u)));
            out_bf16[idx] = __float2bfloat16_rn((rank == 0u) ? (loc + peer) : (peer + loc));
        }
    }
}

/* Exact per-template occupancy cap (`<= 24` CTAs): guarantees 100% deadlock-free cooperative barriers! */
template <typename KernelFn>
static inline uint32_t safe_coop_grid_for(KernelFn fn, uint32_t desired_blocks) {
    static int cached_sms = []() {
        int dev = 0, sms = 1;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        }
        return (sms > 0) ? sms : 1;
    }();
    int occ = 1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, 0) != cudaSuccess || occ < 1) {
        occ = 1;
    }
    uint32_t max_safe = static_cast<uint32_t>(cached_sms * occ);
    if (max_safe > 24u) max_safe = 24u;
    if (max_safe < 1u)  max_safe = 1u;
    uint32_t g = (desired_blocks < 1u) ? 1u : desired_blocks;
    return (g < max_safe) ? g : max_safe;
}

extern "C" {

void be_roce_launch_allreduce_bf16_zerosync(
    BeRoceGpuCtx* ctx, void* d_buf, size_t elems, cudaStream_t stream)
{
    if (!ctx || elems == 0) return;
    const size_t n_u4 = (elems + 7ULL) >> 3u;
    const uint32_t want = static_cast<uint32_t>((n_u4 + 255ULL) >> 8u);
    auto* p = reinterpret_cast<__nv_bfloat16*>(d_buf);
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_inplace<2>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_bf16_inplace<2>, ctx, p, elems);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_inplace<3>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_bf16_inplace<3>, ctx, p, elems);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_bf16_inplace<4>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_bf16_inplace<4>, ctx, p, elems);
    }
}

void be_roce_launch_allreduce_f32_zerosync(
    BeRoceGpuCtx* ctx, float* d_buf, size_t elems, cudaStream_t stream)
{
    if (!ctx || elems == 0) return;
    const uint32_t want = static_cast<uint32_t>((elems + 255ULL) >> 8u);
    if (ctx->world_size == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_f32_inplace<2>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_f32_inplace<2>, ctx, d_buf, elems);
    } else if (ctx->world_size == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_f32_inplace<3>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_f32_inplace<3>, ctx, d_buf, elems);
    } else if (ctx->world_size == 4u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_f32_inplace<4>, want);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true, k_spark_roce_allreduce_f32_inplace<4>, ctx, d_buf, elems);
    }
}

void be_roce_launch_allreduce_rmsnorm_bf16(
    BeRoceGpuCtx* ctx,
    const void* d_local, const void* d_extra, void* d_residual,
    const void* d_norm_w, void* d_out,
    uint32_t rows, uint32_t cols, float eps, cudaStream_t stream)
{
    if (rows == 0u || cols == 0u) return;
    const uint32_t ws = ctx ? ctx->world_size : 1u;
    const auto* lp = reinterpret_cast<const __nv_bfloat16*>(d_local);
    const auto* ep = reinterpret_cast<const __nv_bfloat16*>(d_extra);
    auto*       rp = reinterpret_cast<__nv_bfloat16*>(d_residual);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(d_norm_w);
    if (ws <= 1u) {
        be_launch_pdl(stream, dim3(rows), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<1, false>, ctx, lp, ep, rp, wp, d_out, static_cast<uint8_t*>(nullptr), rows, cols, eps);
    } else if (ws == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<2, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<2, false>, ctx, lp, ep, rp, wp, d_out, static_cast<uint8_t*>(nullptr), rows, cols, eps);
    } else if (ws == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<3, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<3, false>, ctx, lp, ep, rp, wp, d_out, static_cast<uint8_t*>(nullptr), rows, cols, eps);
    } else {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<4, false>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<4, false>, ctx, lp, ep, rp, wp, d_out, static_cast<uint8_t*>(nullptr), rows, cols, eps);
    }
}

void be_roce_launch_allreduce_rmsnorm_fp8(
    BeRoceGpuCtx* ctx,
    const void* d_local, const void* d_extra, void* d_residual,
    const void* d_norm_w, void* d_out_fp8, void* d_out_scales,
    uint32_t rows, uint32_t cols, float eps, cudaStream_t stream)
{
    if (rows == 0u || cols == 0u) return;
    const uint32_t ws = ctx ? ctx->world_size : 1u;
    const auto* lp = reinterpret_cast<const __nv_bfloat16*>(d_local);
    const auto* ep = reinterpret_cast<const __nv_bfloat16*>(d_extra);
    auto*       rp = reinterpret_cast<__nv_bfloat16*>(d_residual);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(d_norm_w);
    auto*       sp = reinterpret_cast<uint8_t*>(d_out_scales);
    if (ws <= 1u) {
        be_launch_pdl(stream, dim3(rows), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<1, true>, ctx, lp, ep, rp, wp, d_out_fp8, sp, rows, cols, eps);
    } else if (ws == 2u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<2, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<2, true>, ctx, lp, ep, rp, wp, d_out_fp8, sp, rows, cols, eps);
    } else if (ws == 3u) {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<3, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<3, true>, ctx, lp, ep, rp, wp, d_out_fp8, sp, rows, cols, eps);
    } else {
        const uint32_t grid = safe_coop_grid_for(k_spark_roce_allreduce_rmsnorm<4, true>, rows);
        be_launch_pdl(stream, dim3(grid), dim3(256), 0, true,
            k_spark_roce_allreduce_rmsnorm<4, true>, ctx, lp, ep, rp, wp, d_out_fp8, sp, rows, cols, eps);
    }
}

void be_roce_launch_stage_to_nic(void* dst_nic, const void* src_gpu, size_t nbytes, cudaStream_t stream) {
    if (nbytes == 0) return;
    if ((nbytes & 15ULL) == 0 && (reinterpret_cast<uintptr_t>(dst_nic) & 15ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(src_gpu) & 15ULL) == 0) {
        size_t n_u4 = nbytes >> 4;
        k_roce_stage_to_nic<<<static_cast<unsigned>((n_u4 + 255) / 256), 256, 0, stream>>>(dst_nic, src_gpu, n_u4);
    } else {
        cudaMemcpyAsync(dst_nic, src_gpu, nbytes, cudaMemcpyDeviceToHost, stream);
    }
}

void be_roce_launch_copy_from_nic(void* dst_gpu, const void* src_nic, size_t nbytes, cudaStream_t stream) {
    if (nbytes == 0) return;
    if ((nbytes & 15ULL) == 0 && (reinterpret_cast<uintptr_t>(dst_gpu) & 15ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(src_nic) & 15ULL) == 0) {
        size_t n_u4 = nbytes >> 4;
        k_roce_copy_from_nic<<<static_cast<unsigned>((n_u4 + 255) / 256), 256, 0, stream>>>(dst_gpu, src_nic, n_u4);
    } else {
        cudaMemcpyAsync(dst_gpu, src_nic, nbytes, cudaMemcpyHostToDevice, stream);
    }
}

void be_roce_launch_reduce_bf16_tp2(
    void* d_buf, const void* h_peer_nic, size_t elems, uint32_t rank, cudaStream_t stream)
{
    if (elems == 0) return;
    size_t n4 = (elems + 3ULL) >> 2;
    k_roce_reduce_bf16_tp2_ordered<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(d_buf),
        reinterpret_cast<const __nv_bfloat16*>(h_peer_nic),
        elems, rank);
}

void be_roce_launch_reduce_f32_tp2(
    float* d_buf, const float* h_peer_nic, size_t elems, uint32_t rank, cudaStream_t stream)
{
    if (elems == 0) return;
    k_roce_reduce_f32_tp2_ordered<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, stream>>>(
        d_buf, h_peer_nic, elems, rank);
}

void be_roce_launch_pack_mxfp8(
    const void* src_bf16, uint8_t* dst_fp8_nic, uint8_t* dst_sc_nic, size_t elems, cudaStream_t stream)
{
    size_t groups = elems >> 5;
    if (groups == 0) return;
    k_roce_pack_bf16_to_mxfp8<<<static_cast<unsigned>((groups * 4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), dst_fp8_nic, dst_sc_nic, groups);
}

void be_roce_launch_reduce_mxfp8_tp2(
    const void* local_bf16, const uint8_t* peer_fp8_nic, const uint8_t* peer_sc_nic,
    void* out_bf16, size_t elems, uint32_t rank, cudaStream_t stream)
{
    if (elems == 0) return;
    size_t n8 = (elems + 7ULL) >> 3;
    k_roce_reduce_mxfp8_tp2_ordered<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_bf16),
        peer_fp8_nic, peer_sc_nic,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        elems, rank);
}

} // extern "C"

} // namespace bloodengine::spark::roce
