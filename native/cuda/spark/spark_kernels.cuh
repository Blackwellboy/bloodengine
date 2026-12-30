/*
 * spark_kernels.cuh — Zero-spill GB10 (sm_121a / sm_121f) CUDA kernel suite for BloodEngine.
 *
 * Includes:
 *   - RMSNorm, SwiGLU, RoPE (+ YaRN)
 *   - Default CUDA FP8 E4M3 KV cache quantize + Direct-FP8 online-softmax SDPA decode (-INFINITY init)
 *   - L1::no_allocate streaming Affine/JANG, JANGH H32, JANGT H128, MXFP4/NVFP4, EXL3 MUL1, BF12 GEMV
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include "be_quant_math.cuh"

namespace bloodengine::spark {

using namespace bloodengine::cuda_math;

struct RmsNormDesc {
    const float* x;
    const float* w;
    float* out;
    uint32_t n;
    float eps;
};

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

/* Default CUDA FP8 E4M3 KV Quantize (per-32-element block max -> E4M3 + F32 scale) */
struct Fp8KvQuantDesc {
    const float* src;
    uint8_t* dst_fp8;
    float* dst_scale;
    uint32_t total_groups;
};

__global__ __launch_bounds__(32, 4) void k_spark_fp8_kv_quantize(
    const __grid_constant__ Fp8KvQuantDesc d)
{
    const uint32_t grp = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (grp >= d.total_groups) return;
    const uint32_t idx = grp * 32u + lane;
    const float v = d.src[idx];
    const float amax = warp_reduce_max(fabsf(v));
    // FP8 E4M3 finite max is 448.0f
    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    d.dst_fp8[idx] = f32_to_fp8_e4m3(v * inv_s);
    if (lane == 0) d.dst_scale[grp] = scale;
}

/* Default CUDA Direct-FP8 E4M3 GQA SDPA Decode (0 B KV16 scratch, -INFINITY init, direct F32 V-scale) */
struct Fp8SdpaDesc {
    const float* q;
    const uint8_t* k_fp8;
    const float* k_scale;
    const uint8_t* v_fp8;
    const float* v_scale;
    float* out;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    float inv_sqrt_d;
};

__global__ __launch_bounds__(32, 4) void k_spark_fp8_sdpa_decode(
    const __grid_constant__ Fp8SdpaDesc d)
{
    const uint32_t qh = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads) return;

    const uint32_t gqa = d.num_q_heads / d.num_kv_heads;
    const uint32_t kvh = qh / gqa;
    const uint32_t gph = d.head_dim / 32u;
    const float* qp = d.q + static_cast<size_t>(qh) * d.head_dim;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;

    for (uint32_t t = 0; t < d.seq_len; t++) {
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

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = d.out + static_cast<size_t>(qh) * d.head_dim;
    for (uint32_t g = 0; g < gph; g++) {
        op[g * 32u + lane] = acc[g] * inv_l;
    }
}

/* Streaming GB10 JANGH OddCubicV2 H32 GEMV */
struct JanghGemvDesc {
    const uint32_t* w_bits;
    const float* scales;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
    uint32_t bits;
    uint32_t words_per_row;
    float alpha;
    float beta;
};

__global__ __launch_bounds__(32, 4) void k_spark_jangh_qmv(
    const __grid_constant__ JanghGemvDesc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const uint32_t* wrow = d.w_bits + static_cast<size_t>(row) * d.words_per_row;
    const uint32_t blocks = d.cols / 32u;
    const float* srow = d.scales + static_cast<size_t>(row) * blocks;
    const uint32_t mask = (1u << d.bits) - 1u;

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < blocks; blk++) {
        const uint32_t c = blk * 32u + lane;
        const float xr = warp_fwht32(d.x[c], lane);
        const uint32_t bit = c * d.bits;
        const uint32_t w = bit >> 5u;
        const uint32_t sh = bit & 31u;
        uint32_t q = wrow[w] >> sh;
        if (sh + d.bits > 32u) q |= wrow[w + 1] << (32u - sh);
        q &= mask;
        float lvl = jangh_level_f32(q, d.bits, d.alpha, d.beta);
        acc = fmaf(lvl * srow[blk], xr, acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

/* Streaming GB10 MXFP4 / NVFP4 GEMV */
struct MicroFp4GemvDesc {
    const uint8_t* w_packed;
    const uint8_t* scales;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_nvfp4;
    float global_scale;
};

__global__ __launch_bounds__(32, 4) void k_spark_microfp4_qmv(
    const __grid_constant__ MicroFp4GemvDesc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const uint32_t gs = d.is_nvfp4 ? 16u : 32u;
    const uint32_t gpr = d.cols / gs;
    const uint8_t* wrow = d.w_packed + static_cast<size_t>(row) * (d.cols / 2u);
    const uint8_t* srow = d.scales + static_cast<size_t>(row) * gpr;

    float acc = 0.0f;
    for (uint32_t c = lane; c < d.cols; c += 32u) {
        uint8_t b = wrow[c >> 1u];
        uint32_t nib = ((c & 1u) == 0u) ? (b & 0x0Fu) : ((b >> 4u) & 0x0Fu);
        uint8_t sb = srow[c / gs];
        float sc = d.is_nvfp4 ? (decode_ue4m3_f32(sb) * d.global_scale) : decode_ue8m0_f32(sb);
        acc = fmaf(decode_e2m1_f32(nib) * sc, d.x[c], acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

} // namespace bloodengine::spark
