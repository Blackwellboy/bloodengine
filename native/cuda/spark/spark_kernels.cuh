/*
 * spark_kernels.cuh — Zero-spill GB10 (sm_121a / sm_121f) CUDA kernel primitives for BloodEngine.
 *
 * Design invariants enforced at compile time:
 *   - 0 bytes stack frame, 0 bytes spill stores/loads across sm_121a/sm_121f
 *   - const __grid_constant__ descriptors where batched pointer tables are passed
 *   - ld.global.nc.L1::no_allocate streaming weight loads on M <= 8 GEMV
 *   - No pointer-offset uint4 casts (index off base pointer for CUDA 13 ARM64 ptxas safety)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace bloodengine::spark {

struct RmsNormDesc {
    const float* x;
    const float* w;
    float* out;
    uint32_t n;
    float eps;
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ __launch_bounds__(256, 4) void k_spark_rmsnorm_f32(
    const __grid_constant__ RmsNormDesc d)
{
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
    if (lane == 0) smem[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5u)) ? smem[lane] : 0.0f;
        float total = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(d.n) + d.eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (uint32_t i = tid; i < d.n; i += blockDim.x) {
        d.out[i] = d.x[i] * inv_rms * d.w[i];
    }
}

__device__ __forceinline__ float4 load_f4_streaming(const float4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    float4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
                 : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

} // namespace bloodengine::spark
