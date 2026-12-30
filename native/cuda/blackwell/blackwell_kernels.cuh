/*
 * blackwell_kernels.cuh — High-SM-count Blackwell Datacenter & Workstation kernel primitives.
 *
 * Targets:
 *   - DGX Station GB300 & B300 / HGX B300 (sm_103a, 160 SMs, 7.1-8.0 TB/s HBM3e, tcgen05/TMEM)
 *   - B200 (sm_100a, 148 SMs, 8.0 TB/s HBM3e)
 *   - RTX PRO 6000 Blackwell (sm_120a, 188 SMs, 1,792 GB/s GDDR7)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace bloodengine::blackwell {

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

__global__ __launch_bounds__(256, 4) void k_blackwell_rmsnorm_f32(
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

/* Compile-time guard identifying datacenter Blackwell (sm_100a / sm_103a) with tcgen05 TMEM */
__device__ __forceinline__ constexpr bool has_tcgen05_tmem() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200)
    return true;
#else
    return false;
#endif
}

} // namespace bloodengine::blackwell
