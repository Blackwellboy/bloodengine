// Shared by the Kimi dense and routed expert kernels.
#pragma once

#include <math.h>

namespace bloodengine::spark::kimi31 {

static __device__ __forceinline__ float k31_sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float k31_situ_f32(
    float g, float u, float beta, float inv_beta, float lin_beta, float inv_lin_beta)
{
    const float sg = beta * tanhf(g * inv_beta) * k31_sigmoid_f32(g);
    const float su = (lin_beta > 0.0f) ? (lin_beta * tanhf(u * inv_lin_beta)) : u;
    return sg * su;
}

} // namespace bloodengine::spark::kimi31
