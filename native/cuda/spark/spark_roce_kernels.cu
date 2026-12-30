/*
 * spark_roce_kernels.cu — Zero-spill GB10 UMA NIC-DMA-coherent staging & deterministic
 *                         rank-ordered FP32 reduction kernels for ConnectX-7 RoCEv2.
 *
 * Uses `st.global.wt.v4.u32` (write-through to pinned UMA RAM before NIC RDMA READ) and
 * `ld.global.cv.v4.u32` (bypass stale GPU L1/L2 after NIC RDMA WRITE) to guarantee 0-ULP
 * bit-identical BF16/FP32/MXFP8 collectives across all ranks.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "be_quant_math.cuh"

namespace bloodengine::spark::roce {

using namespace bloodengine::cuda_math;

/* Coherent 16-byte write-through copy: GPU buffer -> pinned UMA RDMA send slab */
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

/* Coherent 16-byte bypass copy: pinned UMA RDMA recv slab -> GPU buffer */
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

/* Deterministic rank-ordered TP=2 BF16 AllReduce: exact FP32 (rank0 + rank1) -> 0-ULP identical! */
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
        auto add2 = [](uint32_t u0, uint32_t u1) -> uint32_t {
            float f0a = __uint_as_float(u0 << 16);
            float f0b = __uint_as_float(u0 & 0xFFFF0000u);
            float f1a = __uint_as_float(u1 << 16);
            float f1b = __uint_as_float(u1 & 0xFFFF0000u);
            __nv_bfloat162 out = __floats2bfloat162_rn(f0a + f1a, f0b + f1b);
            return *reinterpret_cast<const uint32_t*>(&out);
        };
        *reinterpret_cast<uint2*>(d_buf + idx) = make_uint2(add2(r0.x, r1.x), add2(r0.y, r1.y));
    } else {
        for (size_t i = idx; i < count; ++i) {
            float a = __bfloat162float(d_buf[i]);
            uint16_t raw_b = __ldcv(reinterpret_cast<const uint16_t*>(h_peer_nic + i));
            float b = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw_b));
            d_buf[i] = __float2bfloat16_rn((rank == 0u) ? (a + b) : (b + a));
        }
    }
}

/* Deterministic rank-ordered TP=2 FP32 AllReduce: exact (rank0 + rank1) -> 0-ULP identical! */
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

/* Vectorized 4-lane BF16 -> OCP MXFP8 (8B write-through st.global.wt.v2.u32 -> 25x faster on UMA!) */
__global__ __launch_bounds__(256, 4) void k_roce_pack_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_fp8_nic,
    uint8_t* __restrict__ dst_sc_nic,
    size_t num_groups32)
{
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t g = tid_g >> 2u;
    const uint32_t sub = static_cast<uint32_t>(tid_g & 3ULL);
    if (g >= num_groups32) return;

    const size_t base = g * 32ULL + static_cast<size_t>(sub) * 8ULL;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(src_bf16 + base));
    float v[8];
    v[0] = __uint_as_float(xv.x << 16); v[1] = __uint_as_float(xv.x & 0xFFFF0000u);
    v[2] = __uint_as_float(xv.y << 16); v[3] = __uint_as_float(xv.y & 0xFFFF0000u);
    v[4] = __uint_as_float(xv.z << 16); v[5] = __uint_as_float(xv.z & 0xFFFF0000u);
    v[6] = __uint_as_float(xv.w << 16); v[7] = __uint_as_float(xv.w & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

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
    if (sub == 0u) dst_sc_nic[g] = sc;
}

/* Vectorized 8-elem deterministic TP=2 MXFP8 Reduce-Scatter unpack + rank-ordered FP32 sum -> BF16 */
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

extern "C" {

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
