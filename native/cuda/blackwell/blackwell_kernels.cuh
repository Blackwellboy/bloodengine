/*
 * blackwell_kernels.cuh — High-SM-count Blackwell Datacenter & Workstation kernel suite.
 *
 * Targets:
 *   - DGX Station GB300 & B300 / HGX B300 (sm_103a, 160 SMs, 7.1-8.0 TB/s HBM3e, tcgen05/TMEM)
 *   - B200 (sm_100a, 148 SMs, 8.0 TB/s HBM3e, tcgen05/TMEM)
 *   - RTX PRO 6000 Blackwell (sm_120a, 188 SMs, 1,792 GB/s GDDR7)
 *
 * Key difference from GB10 Spark:
 *   - Split-K FP8 SDPA decode (`SPLIT_K = 16`) launches >= 188 CTAs to saturate 160-188 SMs
 *     even at B=1 decode with small GQA head counts!
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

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

/* Split-K Direct-FP8 E4M3 GQA SDPA Decode Stage 1 (saturates 160-188 SMs at B=1 long context) */
struct SplitKFp8SdpaDesc {
    const float* q;
    const uint8_t* k_fp8;
    const float* k_scale;
    const uint8_t* v_fp8;
    const float* v_scale;
    float* partial_o;   /* [num_q_heads, split_k, head_dim] */
    float* partial_lse; /* [num_q_heads, split_k, 2] -> (m_max, l_sum) */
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
    const uint32_t qh = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads || sk >= d.split_k) return;

    const uint32_t chunk = (d.seq_len + d.split_k - 1u) / d.split_k;
    const uint32_t t_start = sk * chunk;
    const uint32_t t_end = (t_start + chunk < d.seq_len) ? (t_start + chunk) : d.seq_len;

    const uint32_t gqa = d.num_q_heads / d.num_kv_heads;
    const uint32_t kvh = qh / gqa;
    const uint32_t gph = d.head_dim / 32u;
    const float* qp = d.q + static_cast<size_t>(qh) * d.head_dim;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;

    for (uint32_t t = t_start; t < t_end; t++) {
        const size_t kv_head = static_cast<size_t>(t) * d.num_kv_heads + kvh;
        const size_t kv_base = kv_head * d.head_dim;
        const size_t s_base = kv_head * gph;

        float dot = 0.0f;
        for (uint32_t g = 0; g < gph; g++) {
            float ks = d.k_scale[s_base + g];
            float kv = fp8_e4m3_to_f32(d.k_fp8[kv_base + g * 32u + lane]) * ks;
            dot = fmaf(qp[g * 32u + lane], kv, dot);
        }
        const float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;

        for (uint32_t g = 0; g < gph; g++) {
            float vs = d.v_scale[s_base + g];
            float vv = fp8_e4m3_to_f32(d.v_fp8[kv_base + g * 32u + lane]) * vs;
            acc[g] = acc[g] * alpha + beta * vv;
        }
        m_max = m_new;
    }

    const size_t slot = static_cast<size_t>(qh) * d.split_k + sk;
    float* po = d.partial_o + slot * d.head_dim;
    for (uint32_t g = 0; g < gph; g++) {
        po[g * 32u + lane] = acc[g];
    }
    if (lane == 0) {
        d.partial_lse[slot * 2u] = m_max;
        d.partial_lse[slot * 2u + 1u] = l_sum;
    }
}

/* Split-K Stage 2 Exact FP32 Log-Sum-Exp Reduction */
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
    const uint32_t qh = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads) return;

    const uint32_t gph = d.head_dim / 32u;
    float m_global = -INFINITY;
    for (uint32_t sk = 0; sk < d.split_k; sk++) {
        const size_t slot = static_cast<size_t>(qh) * d.split_k + sk;
        m_global = fmaxf(m_global, d.partial_lse[slot * 2u]);
    }

    float l_global = 0.0f;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;

    for (uint32_t sk = 0; sk < d.split_k; sk++) {
        const size_t slot = static_cast<size_t>(qh) * d.split_k + sk;
        const float m_s = d.partial_lse[slot * 2u];
        const float l_s = d.partial_lse[slot * 2u + 1u];
        if (l_s <= 0.0f || m_s == -INFINITY) continue;
        const float scale = expf(m_s - m_global);
        l_global += l_s * scale;
        const float* po = d.partial_o + slot * d.head_dim;
        for (uint32_t g = 0; g < gph; g++) {
            acc[g] = fmaf(po[g * 32u + lane], scale, acc[g]);
        }
    }

    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float* op = d.out + static_cast<size_t>(qh) * d.head_dim;
    for (uint32_t g = 0; g < gph; g++) {
        op[g * 32u + lane] = acc[g] * inv_l;
    }
}

} // namespace bloodengine::blackwell
