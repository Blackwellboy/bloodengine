/*
 * spark_mistral5.cuh — Zero-Spill 4-Arch Blackwell CUDA Kernel Suite for Mistral-5
 *                      (`Mistral-5-Nano-95B-A7B` & `Mistral-5-Flash-422B-A24B`, `nemochonk`).
 *
 * Subsystems (ALL strict single-exit PDL `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`, 0 stack, 0 spills
 * across sm_100a / sm_103a / sm_120a / sm_121a, 0 `__half2`, Law-7 0-ULP `M=1..16`):
 *   1. 3-Stream Wide Residual (`wide_residual: num_residuals=3`):
 *        - `k_m5_wide_res_init_pdl`       (embedding -> multi-stream state init)
 *        - `k_m5_wide_res_read_norm_pdl`  (fused 1-kernel 3-stream softmax read-mix + RMSNorm)
 *        - `k_m5_wide_res_write_pdl`      (fused 1-kernel retention-discounted multi-stream write)
 *   2. `M` Linear Attention (Gated DeltaNet / KDA-style):
 *        - `k_m5_conv1d_qkv_silu_pdl`     (separate q/k/v causal conv1d + SiLU + state update + snap)
 *        - `k_m5_gdn_decode_step_pdl`     (zero-spill strict-PDL Law-7 0-ULP decode/verify,
 *                                          supports scalar GDN & per-channel KDA, D_k/D_v <= 256)
 *        - `k_m5_gdn_post_norm_gate_pdl`  (per-head RMSNorm + SiLU/Sigmoid output gate, D_v <= 256)
 *        - Prefill M>=17 delegates directly to `launch_spark_gdn_wy64_prefill` (`spark_hybrids.cuh`)
 *   3. `*` Full Sparse Attention (`NoPE`, `n_kv_heads=1` MQA, `HD=256`, FP8 KV + FP8 DSA Indexer):
 *        - `k_m5_kv_write_fp8_pdl`        (optional QK RMSNorm + FP8 E4M3 g32 / BF16 KV cache write)
 *        - `k_m5_dsa_k_norm_write_fp8_pdl`(RMSNorm/LayerNorm + FP8 E4M3 indexer key cache write)
 *        - `k_m5_dsa_score_fp8_pdl`       (causal multi-head ReLU-weighted FP8 indexer scoring)
 *        - `k_m5_dsa_radix_topk_pdl`      (exact deterministic 4-pass radix ascending Top-K)
 *        - `k_m5_mqa_sparse_attn_split_pdl` + `k_m5_mqa_split_reduce_pdl`
 *          (8-head-sharing SMEM MQA NoPE sparse/dense attention, FP8 & BF16 KV, Law-7 0-ULP!)
 *   4. `E` Latent MoE (`NORMALIZED_SIGMOID + load_balancing_bias`, `routed_scale=3.16`):
 *        - `k_m5_moe_router_norm_sigmoid_pdl`
 *        - `k_m5_moe_dedup_m16_pdl`       (0-sync on-device deduplication for M=1..16 weight sharing)
 *        - `k_m5_moe_mxfp4_gu_swiglu_pdl` & `k_m5_moe_mxfp4_down_pdl` (native E2M1 + UE8M0 g32 Law-7!)
 *        - `k_m5_moe_bf16_gu_swiglu_pdl`  & `k_m5_moe_bf16_down_pdl`  (native BF16 3D MoE Law-7!)
 *        - `k_m5_moe_weighted_reduce_pdl` (deterministic weighted sum over EP range)
 *        - `k_m5_moe_group_plan_pdl`      (0-sync GPU histogram + BM=64 tile scheduler for M>=17)
 *        - `k_m5_moe_mxfp4_tc_gu_pdl`     & `k_m5_moe_mxfp4_tc_down_pdl` (Grouped BF16 TC MXFP4!)
 *        - `k_m5_moe_bf16_tc_gu_pdl`      & `k_m5_moe_bf16_tc_down_pdl`  (Grouped BF16 TC BF16!)
 *   5. Utility & MTP-3 Kernels:
 *        - `k_m5_add_inplace_pdl`, `k_m5_swiglu_pdl`, `k_m5_concat_eh_norm_pdl`,
 *          `k_m5_embed_mxfp8_pdl`, `k_m5_copy_rows_pdl`
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../common/be_quant_math.cuh"

namespace bloodengine::spark::mistral5 {

using namespace bloodengine::cuda_math;

static constexpr uint32_t kM5MaxStreams  = 8u;
static constexpr uint32_t kM5MaxTopK     = 32u;
static constexpr uint32_t kM5MaxRouterE  = 2048u;
static constexpr uint32_t kM5MaxDsaHeads = 32u;
static constexpr uint32_t kM5MaxDsaDim   = 128u;
static constexpr uint32_t kM5MaxHeadDim  = 256u;
static constexpr uint32_t kM5MaxConvK    = 8u;
static constexpr uint32_t kM5TcBM        = 64u;
static constexpr uint32_t kM5TcBN        = 64u;
static constexpr uint32_t kM5TcBK        = 64u;
static constexpr uint32_t kM5TcLd        = 72u; /* 144B: 16B aligned, 0-bank-conflict ldmatrix */

template <typename KernelFn, typename... Args>
static inline cudaError_t m5_pdl_launch(
    cudaStream_t stream, dim3 grid, dim3 block, size_t smem_bytes, bool enable_pdl,
    KernelFn kernel, Args... args)
{
    if (enable_pdl) {
        return be_launch_pdl(stream, grid, block, smem_bytes, true, kernel, args...);
    }
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

__device__ __forceinline__ float m5_fp4_e2m1(uint32_t q) {
    const uint32_t m = q & 7u;
    const float v = (m < 4u) ? (0.5f * static_cast<float>(m))
                  : ((m < 6u) ? static_cast<float>(m - 2u)
                  : ((m == 6u) ? 4.0f : 6.0f));
    return (q & 8u) ? -v : v;
}

__device__ __forceinline__ float2 m5_cvt_e2m1x2_f32x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("{.reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b;}\n"
        : "=r"(out) : "r"(byte_val));
    return __half22float2(*reinterpret_cast<const __half2*>(&out));
#else
    return make_float2(
        m5_fp4_e2m1(byte_val & 15u),
        m5_fp4_e2m1((byte_val >> 4u) & 15u));
#endif
}

__device__ __forceinline__ uint32_t m5_e2m1x2_scale_bf16x2(uint32_t byte_val, float sc) {
    const float2 f = m5_cvt_e2m1x2_f32x2(byte_val);
    return pack_bf16x2_u32(f.x * sc, f.y * sc);
}

__device__ __forceinline__ float m5_dot_fp4_u32_8(
    uint32_t wd, const float4& a0, const float4& a1, float sc)
{
    const float2 f01 = m5_cvt_e2m1x2_f32x2( wd         & 0xFFu);
    const float2 f23 = m5_cvt_e2m1x2_f32x2((wd >>  8u) & 0xFFu);
    const float2 f45 = m5_cvt_e2m1x2_f32x2((wd >> 16u) & 0xFFu);
    const float2 f67 = m5_cvt_e2m1x2_f32x2((wd >> 24u) & 0xFFu);
    float p = 0.0f;
    p = fmaf(f01.x, a0.x, p); p = fmaf(f01.y, a0.y, p);
    p = fmaf(f23.x, a0.z, p); p = fmaf(f23.y, a0.w, p);
    p = fmaf(f45.x, a1.x, p); p = fmaf(f45.y, a1.y, p);
    p = fmaf(f67.x, a1.z, p); p = fmaf(f67.y, a1.w, p);
    return p * sc;
}

__device__ __forceinline__ float m5_dot_fp4_pre8(
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    const float4& a0, const float4& a1, float sc)
{
    float p = 0.0f;
    p = fmaf(w0, a0.x, p); p = fmaf(w1, a0.y, p);
    p = fmaf(w2, a0.z, p); p = fmaf(w3, a0.w, p);
    p = fmaf(w4, a1.x, p); p = fmaf(w5, a1.y, p);
    p = fmaf(w6, a1.z, p); p = fmaf(w7, a1.w, p);
    return p * sc;
}

__device__ __forceinline__ void m5_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void m5_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

/* ============================================================================
 * SUITE 1: 3-Stream Wide Residual (`wide_residual: num_residuals=3`)
 *   State layout: R[m, s, d] where m in [0..M), s in [0..S), d in [0..D).
 * ============================================================================ */

enum M5WideResReadMode : uint32_t {
    M5_WR_READ_SOFTMAX = 0u, /* r[s] = softmax(read_logit)[s] */
    M5_WR_READ_SIGMOID = 1u, /* r[s] = sigmoid(read_logit[s]) */
};

enum M5WideResWriteMode : uint32_t {
    M5_WR_WRITE_SOFTMAX    = 0u, /* w[s] = softmax(write_logit)[s] */
    M5_WR_WRITE_SIGMOID    = 1u, /* w[s] = sigmoid(write_logit[s]) */
    M5_WR_WRITE_SIGMOID_2X = 2u, /* w[s] = 2 * sigmoid(write_logit[s]) */
};

/* Initialize S-stream wide residual buffer R[M, S, D] from embedding x_emb[M, D].
 * init_mode == 0: replicate x_emb into all S streams; init_mode == 1: stream 0 = x_emb, others = 0. */
__global__ __launch_bounds__(256, 4)
void k_m5_wide_res_init_pdl(
    const float* __restrict__ x_emb, /* [M, D] */
    float*       __restrict__ R,     /* [M, S, D] */
    uint32_t M, uint32_t S, uint32_t D, uint32_t init_mode)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (m < M && d < D && S > 0u && S <= kM5MaxStreams) {
        const float v = x_emb[static_cast<size_t>(m) * D + d];
        const size_t base = static_cast<size_t>(m) * S * D;
        for (uint32_t s = 0u; s < S; ++s) {
            R[base + static_cast<size_t>(s) * D + d] = (init_mode == 0u || s == 0u) ? v : 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* Fused 1-Kernel 3-Stream Wide-Residual Read-Mix + RMSNorm:
 *   r[s] = read_logit ? (read_mode==SIGMOID ? sigmoid(read_logit[s]) : softmax(read_logit)[s]) : (1 / S)
 *   x_mix[m, d] = sum_{s=0}^{S-1} r[s] * R[m, s, d]
 *   x_norm[m, d] = x_mix[m, d] * rsqrt(mean_d(x_mix^2) + eps) * norm_w[d]
 *   Optional x_mix_out writes un-normalized x_mix[m, d] in the same pass!
 *   Grid = M, Block = 256. Supports ANY odd D (137, 317, 3072, 5632). Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_m5_wide_res_read_norm_pdl(
    const float* __restrict__ R,          /* [M, S, D] */
    const float* __restrict__ read_logit, /* [S] nullable -> uniform 1/S */
    const float* __restrict__ norm_w,     /* [D] nullable -> 1.0f */
    float*       __restrict__ x_norm_out, /* [M, D] nullable if only x_mix needed */
    float*       __restrict__ x_mix_out,  /* [M, D] nullable */
    uint32_t M, uint32_t S, uint32_t D, float eps,
    uint32_t read_mode = M5_WR_READ_SOFTMAX)
{
    BE_PDL_ENTRY();
    __shared__ float s_r[kM5MaxStreams];
    __shared__ float s_wsum[8];

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && S > 0u && S <= kM5MaxStreams && D > 0u) {
        if (tid == 0u) {
            if (read_logit != nullptr) {
                if (read_mode == M5_WR_READ_SIGMOID) {
                    for (uint32_t s = 0u; s < S; ++s) s_r[s] = sigmoid_f32(read_logit[s]);
                } else {
                    float mx = read_logit[0];
                    for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, read_logit[s]);
                    float den = 0.0f;
                    for (uint32_t s = 0u; s < S; ++s) {
                        const float e = expf(read_logit[s] - mx);
                        s_r[s] = e;
                        den += e;
                    }
                    const float inv_den = (den > 0.0f) ? (1.0f / den) : (1.0f / static_cast<float>(S));
                    for (uint32_t s = 0u; s < S; ++s) s_r[s] *= inv_den;
                }
            } else {
                const float u = 1.0f / static_cast<float>(S);
                for (uint32_t s = 0u; s < S; ++s) s_r[s] = u;
            }
        }
        __syncthreads();

        const float* rm = R + static_cast<size_t>(m) * S * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            float mix = 0.0f;
            for (uint32_t s = 0u; s < S; ++s) {
                mix = fmaf(s_r[s], rm[static_cast<size_t>(s) * D + d], mix);
            }
            if (x_mix_out != nullptr) x_mix_out[static_cast<size_t>(m) * D + d] = mix;
            sq = fmaf(mix, mix, sq);
        }

        if (x_norm_out != nullptr) {
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_wsum[warp] = ws;
            __syncthreads();
            const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                              ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
            const float inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
            float* dst = x_norm_out + static_cast<size_t>(m) * D;
            for (uint32_t d = tid; d < D; d += 256u) {
                float mix = 0.0f;
                if (x_mix_out != nullptr) {
                    mix = x_mix_out[static_cast<size_t>(m) * D + d];
                } else {
                    for (uint32_t s = 0u; s < S; ++s) {
                        mix = fmaf(s_r[s], rm[static_cast<size_t>(s) * D + d], mix);
                    }
                }
                const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
                dst[d] = mix * inv_rms * nw;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused 1-Kernel Retention-Discounted 3-Stream Wide-Residual Write:
 *   disc[s] = retention_logit ? (max_forget > 0 ? (1 - max_forget * sigmoid(-retention_logit[s])) : sigmoid(retention_logit[s])) : 1.0f
 *   w[s]    = write_logit ? act(write_logit)[s] : 1.0f
 *   R[m, s, d] = disc[s] * R[m, s, d] + w[s] * y_sub[m, d]
 *   Grid = dim3((D + 255) / 256, M), Block = 256. Supports ANY odd D. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_m5_wide_res_write_pdl(
    float*       __restrict__ R,               /* [M, S, D] in-place */
    const float* __restrict__ y_sub,           /* [M, D] */
    const float* __restrict__ write_logit,     /* [S] nullable -> 1.0f */
    const float* __restrict__ retention_logit, /* [S] nullable -> 1.0f */
    uint32_t M, uint32_t S, uint32_t D, uint32_t write_mode,
    float max_forget = 0.0f)
{
    BE_PDL_ENTRY();
    __shared__ float s_w[kM5MaxStreams];
    __shared__ float s_d[kM5MaxStreams];

    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t tid = threadIdx.x;

    if (m < M && S > 0u && S <= kM5MaxStreams && D > 0u) {
        if (tid == 0u) {
            if (write_logit != nullptr) {
                if (write_mode == M5_WR_WRITE_SOFTMAX) {
                    float mx = write_logit[0];
                    for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, write_logit[s]);
                    float den = 0.0f;
                    for (uint32_t s = 0u; s < S; ++s) {
                        const float e = expf(write_logit[s] - mx);
                        s_w[s] = e;
                        den += e;
                    }
                    const float inv_den = (den > 0.0f) ? (1.0f / den) : (1.0f / static_cast<float>(S));
                    for (uint32_t s = 0u; s < S; ++s) s_w[s] *= inv_den;
                } else {
                    const float mul = (write_mode == M5_WR_WRITE_SIGMOID_2X) ? 2.0f : 1.0f;
                    for (uint32_t s = 0u; s < S; ++s) s_w[s] = mul * sigmoid_f32(write_logit[s]);
                }
            } else {
                for (uint32_t s = 0u; s < S; ++s) s_w[s] = 1.0f;
            }
            if (retention_logit != nullptr) {
                if (max_forget > 0.0f) {
                    for (uint32_t s = 0u; s < S; ++s) {
                        s_d[s] = fmaf(-max_forget, sigmoid_f32(-retention_logit[s]), 1.0f);
                    }
                } else {
                    for (uint32_t s = 0u; s < S; ++s) s_d[s] = sigmoid_f32(retention_logit[s]);
                }
            } else {
                for (uint32_t s = 0u; s < S; ++s) s_d[s] = 1.0f;
            }
        }
        __syncthreads();

        if (d < D) {
            const float yv = y_sub[static_cast<size_t>(m) * D + d];
            float* rm = R + static_cast<size_t>(m) * S * D;
            for (uint32_t s = 0u; s < S; ++s) {
                const size_t idx = static_cast<size_t>(s) * D + d;
                rm[idx] = fmaf(s_d[s], rm[idx], s_w[s] * yv);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 2: `M` Linear Attention (GDN / KDA-style)
 *   - Separate q_conv1d, k_conv1d, v_conv1d + SiLU -> packed qkv [M, 2*q_dim + v_dim]
 *   - Zero-spill strict-PDL Law-7 0-ULP decode/verify (`k_m5_gdn_decode_step_pdl`)
 *   - Per-head RMSNorm + SiLU/Sigmoid gate (`k_m5_gdn_post_norm_gate_pdl`)
 *   - Prefill M>=17 delegates to `launch_spark_gdn_wy64_prefill` (`spark_hybrids.cuh`)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_m5_conv1d_qkv_silu_pdl(
    const float* __restrict__ q_in,     /* [M, q_dim] */
    const float* __restrict__ k_in,     /* [M, q_dim] */
    const float* __restrict__ v_in,     /* [M, v_dim] */
    const float* __restrict__ q_conv_w, /* [q_dim, K_c] nullable */
    const float* __restrict__ k_conv_w, /* [q_dim, K_c] nullable */
    const float* __restrict__ v_conv_w, /* [v_dim, K_c] nullable */
    const float* __restrict__ q_conv_b, /* [q_dim] nullable */
    const float* __restrict__ k_conv_b, /* [q_dim] nullable */
    const float* __restrict__ v_conv_b, /* [v_dim] nullable */
    float*       __restrict__ q_st,     /* [q_dim, K_c - 1] in-place */
    float*       __restrict__ k_st,     /* [q_dim, K_c - 1] in-place */
    float*       __restrict__ v_st,     /* [v_dim, K_c - 1] in-place */
    float*       __restrict__ qkv_out,  /* [M, 2*q_dim + v_dim] */
    uint32_t M, uint32_t q_dim, uint32_t v_dim, uint32_t conv_k, uint32_t apply_silu,
    float*       __restrict__ q_st_slots = nullptr, /* [M, q_dim, K_c - 1] optional per-token snapshot */
    float*       __restrict__ k_st_slots = nullptr, /* [M, q_dim, K_c - 1] optional per-token snapshot */
    float*       __restrict__ v_st_slots = nullptr) /* [M, v_dim, K_c - 1] optional per-token snapshot */
{
    BE_PDL_ENTRY();
    const uint32_t tot_dim = 2u * q_dim + v_dim;
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;

    if (ch < tot_dim && M > 0u && conv_k >= 1u && conv_k <= kM5MaxConvK) {
        const bool is_q = (ch < q_dim);
        const bool is_k = (!is_q && ch < 2u * q_dim);
        const uint32_t lc     = is_q ? ch : (is_k ? (ch - q_dim) : (ch - 2u * q_dim));
        const uint32_t in_str = is_q ? q_dim : (is_k ? q_dim : v_dim);
        const float*   src    = is_q ? q_in : (is_k ? k_in : v_in);
        const float*   cw     = is_q ? q_conv_w : (is_k ? k_conv_w : v_conv_w);
        const float*   cb     = is_q ? q_conv_b : (is_k ? k_conv_b : v_conv_b);
        float*         st_ptr = is_q ? q_st : (is_k ? k_st : v_st);
        float*         sl_ptr = is_q ? q_st_slots : (is_k ? k_st_slots : v_st_slots);

        if (cw == nullptr || conv_k <= 1u) {
            const float bv = cb ? __ldg(&cb[lc]) : 0.0f;
            const float w0 = cw ? __ldg(&cw[lc]) : 1.0f;
            for (uint32_t m = 0u; m < M; ++m) {
                const float x = src[static_cast<size_t>(m) * in_str + lc] * w0 + bv;
                qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(x) : x;
            }
        } else {
            const uint32_t km1 = conv_k - 1u;
            const float* wrow = cw + static_cast<size_t>(lc) * conv_k;
            float*       srow = st_ptr + static_cast<size_t>(lc) * km1;
            const float  bv   = cb ? __ldg(&cb[lc]) : 0.0f;

            /* Unrolled register shift buffer for common K_c <= 4 (0 spills!), fallback for K_c in [5..8] */
            if (conv_k == 4u) {
                const float w0 = __ldg(&wrow[0]), w1 = __ldg(&wrow[1]);
                const float w2 = __ldg(&wrow[2]), w3 = __ldg(&wrow[3]);
                float c0 = srow[0], c1 = srow[1], c2 = srow[2];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    const float acc = fmaf(c0, w0, fmaf(c1, w1, fmaf(c2, w2, fmaf(x, w3, bv))));
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    c0 = c1; c1 = c2; c2 = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * 3u;
                        dst_s[0] = c0; dst_s[1] = c1; dst_s[2] = c2;
                    }
                }
                srow[0] = c0; srow[1] = c1; srow[2] = c2;
            } else if (conv_k == 3u) {
                const float w0 = __ldg(&wrow[0]), w1 = __ldg(&wrow[1]), w2 = __ldg(&wrow[2]);
                float c0 = srow[0], c1 = srow[1];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    const float acc = fmaf(c0, w0, fmaf(c1, w1, fmaf(x, w2, bv)));
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    c0 = c1; c1 = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * 2u;
                        dst_s[0] = c0; dst_s[1] = c1;
                    }
                }
                srow[0] = c0; srow[1] = c1;
            } else {
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    float acc = bv;
                    for (uint32_t j = 0u; j < km1; ++j) {
                        acc = fmaf(srow[j], __ldg(&wrow[j]), acc);
                    }
                    acc = fmaf(x, __ldg(&wrow[km1]), acc);
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    for (uint32_t j = 0u; j + 1u < km1; ++j) srow[j] = srow[j + 1u];
                    srow[km1 - 1u] = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * km1;
                        for (uint32_t j = 0u; j < km1; ++j) dst_s[j] = srow[j];
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Spill Strict-PDL GDN / KDA Decode & SpecDec Verify Recurrence:
 *   Grid = dim3((D_v + 31) / 32, H_v), Block = 128 (4 warps x 32 lanes).
 *   Caches state tile S[0..D_k-1, v0..v0+31] in SMEM when D_k <= 128 (16.5 KB -> 4 CTAs/SM!),
 *   and streams cleanly through L1/L2 when 128 < D_k <= 256.
 *   Matches `launch_spark_gdn_wy64_prefill` equations identically and is 0-ULP Law-7 across M=1..16! */
__global__ __launch_bounds__(128, 2)
void k_m5_gdn_decode_step_pdl(
    const float* __restrict__ qkv,       /* [M, 2*H_k*D_k + H_v*D_v] */
    const float* __restrict__ a_in,      /* [M, H_v] (scalar) or [M, H_v*D_k] (per-channel) */
    const float* __restrict__ b_in,      /* [M, H_v] */
    const float* __restrict__ a_log,     /* [H_v] */
    const float* __restrict__ dt_bias,   /* [H_v] (scalar) or [H_v*D_k] (per-channel), nullable */
    float*       __restrict__ state,     /* [H_v, D_k, D_v] in-place */
    float*       __restrict__ y_raw_out, /* [M, H_v, D_v] */
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    uint32_t decay_per_channel,
    float*       __restrict__ state_slots = nullptr) /* [M, H_v, D_k, D_v] optional per-token snapshot */
{
    BE_PDL_ENTRY();
    __shared__ float s_S[128][33]; /* 16,896 B: bank-conflict-free SMEM state tile for D_k <= 128 */
    __shared__ float s_q[kM5MaxHeadDim];
    __shared__ float s_k[kM5MaxHeadDim];
    __shared__ float s_dec[kM5MaxHeadDim];
    __shared__ float s_v[32];
    __shared__ float s_delta[32];
    __shared__ float s_pred_p[4][33];
    __shared__ float s_y_p[4][33];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_beta;

    const uint32_t v_tile = blockIdx.x;
    const uint32_t hv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t dv     = v_tile * 32u + lane;

    if (hv < H_v && M > 0u && H_k > 0u && (H_v % H_k) == 0u &&
        D_k > 0u && D_k <= kM5MaxHeadDim && D_v > 0u && D_v <= kM5MaxHeadDim)
    {
        const uint32_t hk        = hv / (H_v / H_k);
        const uint32_t q_dim     = H_k * D_k;
        const uint32_t conv_dim  = 2u * q_dim + H_v * D_v;
        const float    neg_exp_a = -expf(__ldg(&a_log[hv]));
        const float    scale_q   = rsqrtf(static_cast<float>(D_k));
        const bool     use_smem  = (D_k <= 128u);
        float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;

        if (use_smem) {
            for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                s_S[dk][lane] = (dv < D_v) ? g_S[static_cast<size_t>(dk) * D_v + dv] : 0.0f;
            }
            __syncthreads();
        }

        for (uint32_t m = 0u; m < M; ++m) {
            const float* row = qkv + static_cast<size_t>(m) * conv_dim;
            const float* qr  = row + hk * D_k;
            const float* kr  = row + q_dim + hk * D_k;
            const float* vr  = row + 2u * q_dim + hv * D_v;

            /* 1. Cooperatively compute L2 norms of q and k + per-dk decay + beta */
            float q_sq = 0.0f, k_sq = 0.0f;
            for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                const float qv = qr[dk];
                const float kv = kr[dk];
                s_q[dk] = qv;
                s_k[dk] = kv;
                q_sq = fmaf(qv, qv, q_sq);
                k_sq = fmaf(kv, kv, k_sq);
            }
            const float wq = warp_reduce_sum(q_sq);
            const float wk = warp_reduce_sum(k_sq);
            if (lane == 0u) {
                s_red_q[warp] = wq;
                s_red_k[warp] = wk;
            }
            if (tid < 32u) {
                s_v[tid] = (v_tile * 32u + tid < D_v) ? vr[v_tile * 32u + tid] : 0.0f;
            }
            if (tid == 0u) {
                s_beta = sigmoid_f32(b_in[static_cast<size_t>(m) * H_v + hv]);
            }
            __syncthreads();

            const float tot_q = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
            const float tot_k = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
            const float inv_q = rsqrtf(tot_q + 1e-6f) * scale_q;
            const float inv_k = rsqrtf(tot_k + 1e-6f);

            if (decay_per_channel != 0u) {
                const float* ar = a_in + (static_cast<size_t>(m) * H_v + hv) * D_k;
                const float* dr = dt_bias ? (dt_bias + static_cast<size_t>(hv) * D_k) : nullptr;
                for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                    s_q[dk] *= inv_q;
                    s_k[dk] *= inv_k;
                    const float a_pre = ar[dk] + (dr ? __ldg(&dr[dk]) : 0.0f);
                    const float sp = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
                    s_dec[dk] = expf(neg_exp_a * sp);
                }
            } else {
                const float a_pre = a_in[static_cast<size_t>(m) * H_v + hv] +
                                    (dt_bias ? __ldg(&dt_bias[hv]) : 0.0f);
                const float sp  = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
                const float dec = expf(neg_exp_a * sp);
                for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                    s_q[dk] *= inv_q;
                    s_k[dk] *= inv_k;
                    s_dec[dk] = dec;
                }
            }
            __syncthreads();

            /* 2. State decay & pred = S^T @ k */
            float pred_p = 0.0f;
            if (use_smem) {
                for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                    const float sv = s_S[dk][lane] * s_dec[dk];
                    s_S[dk][lane] = sv;
                    pred_p = fmaf(s_k[dk], sv, pred_p);
                }
            } else if (dv < D_v) {
                for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                    const size_t idx = static_cast<size_t>(dk) * D_v + dv;
                    const float sv = g_S[idx] * s_dec[dk];
                    g_S[idx] = sv;
                    pred_p = fmaf(s_k[dk], sv, pred_p);
                }
            }
            s_pred_p[warp][lane] = pred_p;
            __syncthreads();

            if (warp == 0u) {
                const float pred = (s_pred_p[0][lane] + s_pred_p[1][lane]) +
                                   (s_pred_p[2][lane] + s_pred_p[3][lane]);
                s_delta[lane] = s_beta * (s_v[lane] - pred);
            }
            __syncthreads();

            /* 3. Rank-1 state update S += k @ delta^T & y = S^T @ q */
            const float del = s_delta[lane];
            float y_p = 0.0f;
            if (use_smem) {
                float* sl_S = (state_slots != nullptr && dv < D_v)
                            ? (state_slots + (static_cast<size_t>(m) * H_v + hv) * D_k * D_v) : nullptr;
                for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                    const float sv = fmaf(s_k[dk], del, s_S[dk][lane]);
                    s_S[dk][lane] = sv;
                    if (sl_S != nullptr) sl_S[static_cast<size_t>(dk) * D_v + dv] = sv;
                    y_p = fmaf(s_q[dk], sv, y_p);
                }
            } else if (dv < D_v) {
                float* sl_S = (state_slots != nullptr)
                            ? (state_slots + (static_cast<size_t>(m) * H_v + hv) * D_k * D_v) : nullptr;
                for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                    const size_t idx = static_cast<size_t>(dk) * D_v + dv;
                    const float sv = fmaf(s_k[dk], del, g_S[idx]);
                    g_S[idx] = sv;
                    if (sl_S != nullptr) sl_S[idx] = sv;
                    y_p = fmaf(s_q[dk], sv, y_p);
                }
            }
            s_y_p[warp][lane] = y_p;
            __syncthreads();

            if (warp == 0u && dv < D_v) {
                const float yv = (s_y_p[0][lane] + s_y_p[1][lane]) +
                                 (s_y_p[2][lane] + s_y_p[3][lane]);
                y_raw_out[(static_cast<size_t>(m) * H_v + hv) * D_v + dv] = yv;
            }
            __syncthreads();
        }

        if (use_smem && dv < D_v) {
            for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                g_S[static_cast<size_t>(dk) * D_v + dv] = s_S[dk][lane];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Separate q/k/v Causal Conv1d + SiLU supporting arbitrary asymmetric k_dim (e.g. GDP num_householder=3:
 *   q_dim = H_k*D_k = 3072, k_dim = H_k*H_r*D_k = 9216, v_dim = H_v*H_r*D_v = 4608).
 *   Grid = (q_dim + k_dim + v_dim + 255) / 256, Block = 256. 0 spills, Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_m5_conv1d_gdp_qkv_silu_pdl(
    const float* __restrict__ q_in,     /* [M, q_dim] */
    const float* __restrict__ k_in,     /* [M, k_dim] */
    const float* __restrict__ v_in,     /* [M, v_dim] */
    const float* __restrict__ q_conv_w, /* [q_dim, K_c] nullable */
    const float* __restrict__ k_conv_w, /* [k_dim, K_c] nullable */
    const float* __restrict__ v_conv_w, /* [v_dim, K_c] nullable */
    const float* __restrict__ q_conv_b, /* [q_dim] nullable */
    const float* __restrict__ k_conv_b, /* [k_dim] nullable */
    const float* __restrict__ v_conv_b, /* [v_dim] nullable */
    float*       __restrict__ q_st,     /* [q_dim, K_c - 1] in-place */
    float*       __restrict__ k_st,     /* [k_dim, K_c - 1] in-place */
    float*       __restrict__ v_st,     /* [v_dim, K_c - 1] in-place */
    float*       __restrict__ qkv_out,  /* [M, q_dim + k_dim + v_dim] */
    uint32_t M, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
    uint32_t conv_k, uint32_t apply_silu,
    float*       __restrict__ q_st_slots = nullptr, /* [M, q_dim, K_c - 1] optional per-token snapshot */
    float*       __restrict__ k_st_slots = nullptr, /* [M, k_dim, K_c - 1] optional per-token snapshot */
    float*       __restrict__ v_st_slots = nullptr) /* [M, v_dim, K_c - 1] optional per-token snapshot */
{
    BE_PDL_ENTRY();
    const uint32_t tot_dim = q_dim + k_dim + v_dim;
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;

    if (ch < tot_dim && M > 0u && conv_k >= 1u && conv_k <= kM5MaxConvK) {
        const bool is_q = (ch < q_dim);
        const bool is_k = (!is_q && ch < q_dim + k_dim);
        const uint32_t lc     = is_q ? ch : (is_k ? (ch - q_dim) : (ch - q_dim - k_dim));
        const uint32_t in_str = is_q ? q_dim : (is_k ? k_dim : v_dim);
        const float*   src    = is_q ? q_in : (is_k ? k_in : v_in);
        const float*   cw     = is_q ? q_conv_w : (is_k ? k_conv_w : v_conv_w);
        const float*   cb     = is_q ? q_conv_b : (is_k ? k_conv_b : v_conv_b);
        float*         st_ptr = is_q ? q_st : (is_k ? k_st : v_st);
        float*         sl_ptr = is_q ? q_st_slots : (is_k ? k_st_slots : v_st_slots);

        if (cw == nullptr || conv_k <= 1u) {
            const float bv = cb ? __ldg(&cb[lc]) : 0.0f;
            const float w0 = cw ? __ldg(&cw[lc]) : 1.0f;
            for (uint32_t m = 0u; m < M; ++m) {
                const float x = src[static_cast<size_t>(m) * in_str + lc] * w0 + bv;
                qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(x) : x;
            }
        } else {
            const uint32_t km1 = conv_k - 1u;
            const float* wrow = cw + static_cast<size_t>(lc) * conv_k;
            float*       srow = st_ptr + static_cast<size_t>(lc) * km1;
            const float  bv   = cb ? __ldg(&cb[lc]) : 0.0f;

            if (conv_k == 4u) {
                const float w0 = __ldg(&wrow[0]), w1 = __ldg(&wrow[1]);
                const float w2 = __ldg(&wrow[2]), w3 = __ldg(&wrow[3]);
                float c0 = srow[0], c1 = srow[1], c2 = srow[2];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    const float acc = fmaf(c0, w0, fmaf(c1, w1, fmaf(c2, w2, fmaf(x, w3, bv))));
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    c0 = c1; c1 = c2; c2 = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * 3u;
                        dst_s[0] = c0; dst_s[1] = c1; dst_s[2] = c2;
                    }
                }
                srow[0] = c0; srow[1] = c1; srow[2] = c2;
            } else if (conv_k == 3u) {
                const float w0 = __ldg(&wrow[0]), w1 = __ldg(&wrow[1]), w2 = __ldg(&wrow[2]);
                float c0 = srow[0], c1 = srow[1];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    const float acc = fmaf(c0, w0, fmaf(c1, w1, fmaf(x, w2, bv)));
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    c0 = c1; c1 = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * 2u;
                        dst_s[0] = c0; dst_s[1] = c1;
                    }
                }
                srow[0] = c0; srow[1] = c1;
            } else {
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    float acc = bv;
                    for (uint32_t j = 0u; j < km1; ++j) acc = fmaf(srow[j], __ldg(&wrow[j]), acc);
                    acc = fmaf(x, __ldg(&wrow[km1]), acc);
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    for (uint32_t j = 0u; j + 1u < km1; ++j) srow[j] = srow[j + 1u];
                    srow[km1 - 1u] = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * km1;
                        for (uint32_t j = 0u; j < km1; ++j) dst_s[j] = srow[j];
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Spill Strict-PDL Gated DeltaProduct (GDP, `num_householder = H_r >= 1`) Recurrence:
 *   Head-major layout matching official checkpoint:
 *     q: [M, H_k, D_k], k: [M, H_k, H_r, D_k], v: [M, H_v, H_r, D_v] packed in `qkv`
 *     b_in: [M, H_v, H_r], a_in: [M, H_v]
 *   For each token m and head hv:
 *     1. S = exp(clamp(-exp(A_log[hv]) * softplus(a_in[m,hv] + dt_bias[hv]), lower_bound, 0)) * S
 *     2. for j in 0..H_r-1:
 *          k_j = L2Norm(k[m, hk, j, :], 1e-6)
 *          S  += sigmoid(b[m, hv, j]) * outer(k_j, v[m, hv, j, :] - S^T k_j)
 *     3. y[m, hv, :] = S^T (L2Norm(q[m, hk, :], 1e-6) * rsqrt(D_k))
 *   Grid = dim3((D_v + 31) / 32, H_v), Block = 128. 0 spills, strictly Law-7 0-ULP across ALL M! */
__global__ __launch_bounds__(128, 2)
void k_m5_gdp_decode_step_pdl(
    const float* __restrict__ qkv,       /* [M, H_k*D_k + H_k*H_r*D_k + H_v*H_r*D_v] */
    const float* __restrict__ a_in,      /* [M, H_v] */
    const float* __restrict__ b_in,      /* [M, H_v * H_r] */
    const float* __restrict__ a_log,     /* [H_v] */
    const float* __restrict__ dt_bias,   /* [H_v] nullable */
    float*       __restrict__ state,     /* [H_v, D_k, D_v] in-place */
    float*       __restrict__ y_raw_out, /* [M, H_v, D_v] */
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    uint32_t H_r, float decay_lower_bound = 0.0f,
    float*       __restrict__ state_slots = nullptr) /* [M, H_v, D_k, D_v] optional per-token snapshot */
{
    BE_PDL_ENTRY();
    __shared__ float s_S[128][33]; /* 16,896 B bank-conflict-free SMEM state tile for D_k <= 128 */
    __shared__ float s_q[kM5MaxHeadDim];
    __shared__ float s_k[kM5MaxHeadDim];
    __shared__ float s_v[32];
    __shared__ float s_delta[32];
    __shared__ float s_pred_p[4][33];
    __shared__ float s_y_p[4][33];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_alpha;
    __shared__ float s_beta;

    const uint32_t v_tile = blockIdx.x;
    const uint32_t hv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t dv     = v_tile * 32u + lane;

    if (hv < H_v && M > 0u && H_r > 0u && H_k > 0u && (H_v % H_k) == 0u &&
        D_k > 0u && D_k <= kM5MaxHeadDim && D_v > 0u && D_v <= kM5MaxHeadDim)
    {
        const uint32_t hk        = hv / (H_v / H_k);
        const uint32_t q_dim     = H_k * D_k;
        const uint32_t k_dim     = H_k * H_r * D_k;
        const uint32_t conv_dim  = q_dim + k_dim + H_v * H_r * D_v;
        const float    neg_exp_a = -expf(__ldg(&a_log[hv]));
        const float    dtb_h     = dt_bias ? __ldg(&dt_bias[hv]) : 0.0f;
        const float    scale_q   = rsqrtf(static_cast<float>(D_k));
        const bool     use_smem  = (D_k <= 128u);
        float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;

        if (use_smem) {
            for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                s_S[dk][lane] = (dv < D_v) ? g_S[static_cast<size_t>(dk) * D_v + dv] : 0.0f;
            }
            __syncthreads();
        }

        for (uint32_t m = 0u; m < M; ++m) {
            const float* row = qkv + static_cast<size_t>(m) * conv_dim;
            const float* qr  = row + hk * D_k;

            /* 1. Cooperatively load & L2-normalize q + compute scalar decay alpha ONCE per token */
            float q_sq = 0.0f;
            for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                const float qv = qr[dk];
                s_q[dk] = qv;
                q_sq = fmaf(qv, qv, q_sq);
            }
            const float wq = warp_reduce_sum(q_sq);
            if (lane == 0u) s_red_q[warp] = wq;
            if (tid == 0u) {
                const float a_pre = a_in[static_cast<size_t>(m) * H_v + hv] + dtb_h;
                const float sp    = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
                float g_log       = neg_exp_a * sp;
                if (decay_lower_bound < 0.0f) g_log = fmaxf(g_log, decay_lower_bound);
                s_alpha = expf(g_log);
            }
            __syncthreads();

            const float tot_q = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
            const float inv_q = rsqrtf(tot_q + 1e-6f) * scale_q;
            for (uint32_t dk = tid; dk < D_k; dk += 128u) s_q[dk] *= inv_q;

            const float alpha = s_alpha;
            if (use_smem) {
                for (uint32_t dk = warp; dk < D_k; dk += 4u) s_S[dk][lane] *= alpha;
            } else if (dv < D_v) {
                for (uint32_t dk = warp; dk < D_k; dk += 4u) g_S[static_cast<size_t>(dk) * D_v + dv] *= alpha;
            }
            __syncthreads();

            /* 2. Sequential H_r Householder delta updates (j = 0 .. H_r - 1); last step fuses y = S^T q! */
            for (uint32_t j = 0u; j < H_r; ++j) {
                const float* kr = row + q_dim + (static_cast<size_t>(hk) * H_r + j) * D_k;
                const float* vr = row + q_dim + k_dim + (static_cast<size_t>(hv) * H_r + j) * D_v;

                float k_sq = 0.0f;
                for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                    const float kv = kr[dk];
                    s_k[dk] = kv;
                    k_sq = fmaf(kv, kv, k_sq);
                }
                const float wk = warp_reduce_sum(k_sq);
                if (lane == 0u) s_red_k[warp] = wk;
                if (tid < 32u) {
                    s_v[tid] = (v_tile * 32u + tid < D_v) ? vr[v_tile * 32u + tid] : 0.0f;
                }
                if (tid == 0u) {
                    s_beta = sigmoid_f32(b_in[(static_cast<size_t>(m) * H_v + hv) * H_r + j]);
                }
                __syncthreads();

                const float tot_k = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
                const float inv_k = rsqrtf(tot_k + 1e-6f);
                for (uint32_t dk = tid; dk < D_k; dk += 128u) s_k[dk] *= inv_k;
                __syncthreads();

                float pred_p = 0.0f;
                if (use_smem) {
                    for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                        pred_p = fmaf(s_k[dk], s_S[dk][lane], pred_p);
                    }
                } else if (dv < D_v) {
                    for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                        pred_p = fmaf(s_k[dk], g_S[static_cast<size_t>(dk) * D_v + dv], pred_p);
                    }
                }
                s_pred_p[warp][lane] = pred_p;
                __syncthreads();

                if (warp == 0u) {
                    const float pred = (s_pred_p[0][lane] + s_pred_p[1][lane]) +
                                       (s_pred_p[2][lane] + s_pred_p[3][lane]);
                    s_delta[lane] = s_beta * (s_v[lane] - pred);
                }
                __syncthreads();

                const float del = s_delta[lane];
                const bool last_j = (j + 1u == H_r);
                float* sl_S = (last_j && state_slots != nullptr && dv < D_v)
                            ? (state_slots + (static_cast<size_t>(m) * H_v + hv) * D_k * D_v) : nullptr;
                float y_p = 0.0f;
                if (use_smem) {
                    for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                        const float sv = fmaf(s_k[dk], del, s_S[dk][lane]);
                        s_S[dk][lane] = sv;
                        if (sl_S != nullptr) sl_S[static_cast<size_t>(dk) * D_v + dv] = sv;
                        if (last_j) y_p = fmaf(s_q[dk], sv, y_p);
                    }
                } else if (dv < D_v) {
                    for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                        const size_t idx = static_cast<size_t>(dk) * D_v + dv;
                        const float sv = fmaf(s_k[dk], del, g_S[idx]);
                        g_S[idx] = sv;
                        if (sl_S != nullptr) sl_S[idx] = sv;
                        if (last_j) y_p = fmaf(s_q[dk], sv, y_p);
                    }
                }
                if (last_j) {
                    s_y_p[warp][lane] = y_p;
                }
                __syncthreads();

                if (last_j && warp == 0u && dv < D_v) {
                    const float yv = (s_y_p[0][lane] + s_y_p[1][lane]) +
                                     (s_y_p[2][lane] + s_y_p[3][lane]);
                    y_raw_out[(static_cast<size_t>(m) * H_v + hv) * D_v + dv] = yv;
                }
                __syncthreads();
            }
        }

        if (use_smem && dv < D_v) {
            for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                g_S[static_cast<size_t>(dk) * D_v + dv] = s_S[dk][lane];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Per-Head RMSNorm + SiLU / Sigmoid Output Gate (supports D_v up to 256, including odd D_v).
 *   norm_before_gate == 1 (default): RMSNorm(y) * gate(z)
 *   norm_before_gate == 0 (mamba2):  RMSNorm(y * gate(z)) * norm_w
 * Grid = dim3(M, H_v), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_m5_gdn_post_norm_gate_pdl(
    const float* __restrict__ y_raw,  /* [M, H_v, D_v] */
    const float* __restrict__ z_gate, /* [M, H_v, D_v] nullable */
    const float* __restrict__ norm_w, /* [D_v] or [H_v, D_v] nullable */
    float*       __restrict__ out,    /* [M, H_v, D_v] */
    uint32_t M, uint32_t H_v, uint32_t D_v, float rms_eps, uint32_t z_sig, uint32_t norm_per_head,
    uint32_t norm_before_gate = 1u)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];
    __shared__ float s_gy[kM5MaxHeadDim];
    const uint32_t m    = blockIdx.x;
    const uint32_t hv   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && hv < H_v && D_v > 0u && D_v <= kM5MaxHeadDim) {
        const size_t base = (static_cast<size_t>(m) * H_v + hv) * D_v;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D_v; d += 128u) {
            float yv = y_raw[base + d];
            if (norm_before_gate == 0u && z_gate != nullptr) {
                const float zv = z_gate[base + d];
                yv *= (z_sig != 0u) ? sigmoid_f32(zv) : silu_f32(zv);
                s_gy[d] = yv;
            }
            sq = fmaf(yv, yv, sq);
        }
        const float ws = warp_reduce_sum(sq);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float inv_rms = rsqrtf(tot / static_cast<float>(D_v) + rms_eps);
        const float* nw_row = norm_w ? (norm_per_head ? (norm_w + static_cast<size_t>(hv) * D_v) : norm_w) : nullptr;
        for (uint32_t d = tid; d < D_v; d += 128u) {
            const float nw = nw_row ? __ldg(&nw_row[d]) : 1.0f;
            if (norm_before_gate == 0u) {
                const float gy = (z_gate != nullptr) ? s_gy[d] : y_raw[base + d];
                out[base + d] = gy * inv_rms * nw;
            } else {
                float r = y_raw[base + d] * inv_rms * nw;
                if (z_gate != nullptr) {
                    const float zv = z_gate[base + d];
                    r *= (z_sig != 0u) ? sigmoid_f32(zv) : silu_f32(zv);
                }
                out[base + d] = r;
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 3: `*` Full Sparse Attention (`NoPE`, MQA `n_kv_heads=1`, `HD=256`,
 *          FP8 E4M3 g32 KV Cache + FP8 DSA Indexer `topk=2048`)
 * ============================================================================ */

/* Optional Per-Head RMSNorm on Q (when q_norm_w != nullptr), Grid = dim3(H_q, M), Block = 256 */
__global__ __launch_bounds__(256, 4)
void k_m5_head_rmsnorm_pdl(
    float*       __restrict__ x,      /* [M, H, HD] in-place */
    const float* __restrict__ norm_w, /* [HD] */
    uint32_t M, uint32_t H, uint32_t HD, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t h    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && h < H && HD > 0u) {
        float* row = x + (static_cast<size_t>(m) * H + h) * HD;
        float sq = 0.0f;
        for (uint32_t d = tid; d < HD; d += 256u) {
            const float v = row[d];
            sq = fmaf(v, v, sq);
        }
        const float ws = warp_reduce_sum(sq);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                          ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
        const float inv_rms = rsqrtf(tot / static_cast<float>(HD) + eps);
        for (uint32_t d = tid; d < HD; d += 256u) {
            const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
            row[d] = row[d] * inv_rms * nw;
        }
    }
    BE_PDL_TAIL();
}

/* Write K [M, H_kv, HD] & V [M, H_kv, HD] into FP8 E4M3 group-32 cache AND/OR BF16 cache.
 * Grid = dim3(H_kv * n_groups, M), Block = 32 (1 warp per 32-dim group -> 0 SMEM, 0 spills!). */
__global__ __launch_bounds__(32, 8)
void k_m5_kv_write_fp8_pdl(
    const float*   __restrict__ k_in,    /* [M, H_kv, HD] */
    const float*   __restrict__ v_in,    /* [M, H_kv, HD] */
    uint8_t*       __restrict__ k_fp8,   /* [max_ctx, H_kv, HD] nullable */
    float*         __restrict__ k_sc,    /* [max_ctx, H_kv, n_groups] nullable */
    uint8_t*       __restrict__ v_fp8,   /* [max_ctx, H_kv, HD] nullable */
    float*         __restrict__ v_sc,    /* [max_ctx, H_kv, n_groups] nullable */
    __nv_bfloat16* __restrict__ k_bf16,  /* [max_ctx, H_kv, HD] nullable */
    __nv_bfloat16* __restrict__ v_bf16,  /* [max_ctx, H_kv, HD] nullable */
    uint32_t M, uint32_t H_kv, uint32_t HD,
    uint32_t pos0_host, uint32_t max_ctx,
    const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t n_groups = (HD + 31u) >> 5u;
    const uint32_t m        = blockIdx.y;
    const uint32_t hg       = blockIdx.x;
    const uint32_t lane     = threadIdx.x;

    if (m < M && hg < H_kv * n_groups) {
        const uint32_t h   = hg / n_groups;
        const uint32_t g   = hg - h * n_groups;
        const uint32_t d   = (g << 5u) + lane;
        const uint32_t pos = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;

        if (pos < max_ctx) {
            const size_t src_base = (static_cast<size_t>(m) * H_kv + h) * HD;
            const size_t dst_base = (static_cast<size_t>(pos) * H_kv + h) * HD;
            const size_t sc_idx   = (static_cast<size_t>(pos) * H_kv + h) * n_groups + g;

            const float kv = (d < HD) ? k_in[src_base + d] : 0.0f;
            const float vv = (d < HD) ? v_in[src_base + d] : 0.0f;

            if (k_fp8 != nullptr && k_sc != nullptr) {
                const float kamax = warp_reduce_max(fabsf(kv));
                const float ksc   = (kamax > 0.0f) ? (kamax / 448.0f) : 1.0f;
                const float kinv  = (kamax > 0.0f) ? (448.0f / kamax) : 0.0f;
                if (d < HD) k_fp8[dst_base + d] = f32_to_fp8_e4m3(kv * kinv);
                if (lane == 0u) k_sc[sc_idx] = ksc;
            }
            if (v_fp8 != nullptr && v_sc != nullptr) {
                const float vamax = warp_reduce_max(fabsf(vv));
                const float vsc   = (vamax > 0.0f) ? (vamax / 448.0f) : 1.0f;
                const float vinv  = (vamax > 0.0f) ? (448.0f / vamax) : 0.0f;
                if (d < HD) v_fp8[dst_base + d] = f32_to_fp8_e4m3(vv * vinv);
                if (lane == 0u) v_sc[sc_idx] = vsc;
            }
            if (k_bf16 != nullptr && d < HD) k_bf16[dst_base + d] = f32_to_bf16_rn_exact(kv);
            if (v_bf16 != nullptr && d < HD) v_bf16[dst_base + d] = f32_to_bf16_rn_exact(vv);
        }
    }
    BE_PDL_TAIL();
}

/* DSA Indexer Key Norm (RMSNorm when k_norm_b == nullptr, LayerNorm when k_norm_b != nullptr)
 * + FP8 E4M3 Cache Write (`k_ix_fp8 [max_ctx, D_ix]` + `k_ix_sc [max_ctx]`).
 * Grid = M, Block = 128. CUDA-Graph safe via d_pos_dev. */
__global__ __launch_bounds__(128, 4)
void k_m5_dsa_k_norm_write_fp8_pdl(
    const float*   __restrict__ k_ix_in,   /* [M, D_ix] */
    const float*   __restrict__ k_norm_w,  /* [D_ix] nullable */
    const float*   __restrict__ k_norm_b,  /* [D_ix] nullable -> RMSNorm if null, LayerNorm if non-null */
    uint8_t*       __restrict__ k_ix_fp8,  /* [max_ctx, D_ix] */
    float*         __restrict__ k_ix_sc,   /* [max_ctx] */
    uint32_t M, uint32_t D_ix, uint32_t pos0_host, uint32_t max_ctx,
    float eps, const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[4];
    const uint32_t m    = blockIdx.x;
    const uint32_t d    = threadIdx.x;
    const uint32_t warp = d >> 5u;
    const uint32_t lane = d & 31u;

    if (m < M && D_ix > 0u && D_ix <= kM5MaxDsaDim) {
        const uint32_t pos = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const float x = (d < D_ix) ? k_ix_in[static_cast<size_t>(m) * D_ix + d] : 0.0f;

        float mean = 0.0f;
        if (k_norm_b != nullptr) {
            const float ws = warp_reduce_sum(x);
            if (lane == 0u) s_red[warp] = ws;
            __syncthreads();
            mean = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) / static_cast<float>(D_ix);
            __syncthreads();
        }
        const float diff = (d < D_ix) ? (x - mean) : 0.0f;
        const float vs   = warp_reduce_sum(diff * diff);
        if (lane == 0u) s_red[warp] = vs;
        __syncthreads();
        const float var = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) / static_cast<float>(D_ix);
        __syncthreads();

        const float nw = (k_norm_w && d < D_ix) ? __ldg(&k_norm_w[d]) : 1.0f;
        const float nb = (k_norm_b && d < D_ix) ? __ldg(&k_norm_b[d]) : 0.0f;
        const float kn = (d < D_ix) ? (diff * rsqrtf(var + eps) * nw + nb) : 0.0f;

        const float wm = warp_reduce_max(fabsf(kn));
        if (lane == 0u) s_red[warp] = wm;
        __syncthreads();
        const float amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        const float sc   = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        const float inv  = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

        if (pos < max_ctx) {
            if (d < D_ix) k_ix_fp8[static_cast<size_t>(pos) * D_ix + d] = f32_to_fp8_e4m3(kn * inv);
            if (d == 0u)  k_ix_sc[pos] = sc;
        }
    }
    BE_PDL_TAIL();
}

/* DSA Token-Level FP8 Indexer Scoring Kernel:
 *   score[m, t] = sum_{ih=0}^{H_ix-1} w_ix[m, ih] * max(dot(Q_ix[m, ih], K_ix_fp8[t]), 0.0f)
 *   for causal t <= pos_q, else -inf.
 *   Grid = dim3((score_stride + 3) / 4, M), Block = 128 (4 warps, 1 warp per key t).
 *   Supports H_ix <= 32 (4 Nano, 8 Flash) and D_ix <= 128 (128). Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(128, 2)
void k_m5_dsa_score_fp8_pdl(
    const float*   __restrict__ q_ix,       /* [M, H_ix, D_ix] */
    const float*   __restrict__ w_ix,       /* [M, H_ix] */
    const uint8_t* __restrict__ k_ix_fp8,   /* [max_ctx, D_ix] */
    const float*   __restrict__ k_ix_sc,    /* [max_ctx] */
    float*         __restrict__ scores_out, /* [M, score_stride] */
    uint32_t M, uint32_t H_ix, uint32_t D_ix,
    uint32_t pos0_host, uint32_t score_stride,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    float weights_scale = 1.0f)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[kM5MaxDsaHeads][kM5MaxDsaDim]; /* 16 KiB */
    __shared__ float s_w[kM5MaxDsaHeads];

    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = blockIdx.x * 4u + warp;

    if (m < M && H_ix > 0u && H_ix <= kM5MaxDsaHeads && D_ix > 0u && D_ix <= kM5MaxDsaDim) {
        const uint32_t pos_q = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const float* qm = q_ix + static_cast<size_t>(m) * H_ix * D_ix;
        const uint32_t q_tot = H_ix * D_ix;
        for (uint32_t i = tid; i < q_tot; i += 128u) {
            const uint32_t ih = i / D_ix;
            const uint32_t dd = i - ih * D_ix;
            s_q[ih][dd] = qm[i];
        }
        if (tid < H_ix) s_w[tid] = w_ix[static_cast<size_t>(m) * H_ix + tid] * weights_scale;
        __syncthreads();

        if (t < score_stride) {
            if (t <= pos_q) {
                const float sc = __ldg(&k_ix_sc[t]);
                const uint8_t* kr = k_ix_fp8 + static_cast<size_t>(t) * D_ix;
                const uint32_t c0 = lane << 2u;
                const float k0 = (c0 + 0u < D_ix) ? (fp8_e4m3_to_f32(__ldg(&kr[c0 + 0u])) * sc) : 0.0f;
                const float k1 = (c0 + 1u < D_ix) ? (fp8_e4m3_to_f32(__ldg(&kr[c0 + 1u])) * sc) : 0.0f;
                const float k2 = (c0 + 2u < D_ix) ? (fp8_e4m3_to_f32(__ldg(&kr[c0 + 2u])) * sc) : 0.0f;
                const float k3 = (c0 + 3u < D_ix) ? (fp8_e4m3_to_f32(__ldg(&kr[c0 + 3u])) * sc) : 0.0f;

                float total = 0.0f;
                for (uint32_t ih = 0u; ih < H_ix; ++ih) {
                    float p = 0.0f;
                    if (c0 + 0u < D_ix) p = fmaf(s_q[ih][c0 + 0u], k0, p);
                    if (c0 + 1u < D_ix) p = fmaf(s_q[ih][c0 + 1u], k1, p);
                    if (c0 + 2u < D_ix) p = fmaf(s_q[ih][c0 + 2u], k2, p);
                    if (c0 + 3u < D_ix) p = fmaf(s_q[ih][c0 + 3u], k3, p);
                    const float dot = warp_reduce_sum(p);
                    if (lane == 0u && dot > 0.0f) {
                        total = fmaf(dot, s_w[ih], total);
                    }
                }
                if (lane == 0u) scores_out[static_cast<size_t>(m) * score_stride + t] = total;
            } else if (lane == 0u) {
                scores_out[static_cast<size_t>(m) * score_stride + t] = -CUDART_INF_F;
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

__device__ __forceinline__ uint32_t m5_score_sort_key(float score) {
    const uint32_t u   = __float_as_uint(score);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return u ^ ((u >> 31u) ? 0xFFFFFFFFu : 0x80000000u);
}

/* Exact Deterministic 4-Pass 8-Bit Radix Top-K Selection (strictly ascending token order,
 * deterministic lowest-index tie-breaking, optional skip_offset pinning recent tokens).
 * Grid = M, Block = 256. 0 spills, Law-7 0-ULP! */
__global__ __launch_bounds__(256, 2)
void k_m5_dsa_radix_topk_pdl(
    const float*   __restrict__ scores,     /* [M, score_stride] */
    int32_t*       __restrict__ topk_out,   /* [M, top_k] ascending */
    uint32_t M, uint32_t pos0_host, uint32_t score_stride,
    uint32_t top_k, uint32_t skip_offset,
    const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ int      hist[256];
    __shared__ uint32_t cutoff;
    __shared__ int      need;
    __shared__ int      done;
    __shared__ int      n_higher[8];
    __shared__ int      n_tied[8];
    __shared__ int      off_higher[8];
    __shared__ int      off_tied[8];
    __shared__ int      total_higher;

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    if (m < M && top_k > 0u) {
        const uint32_t pos_q  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t kv_len = pos_q + 1u;
        int32_t* dst = topk_out + static_cast<size_t>(m) * top_k;

        if (kv_len <= top_k) {
            for (uint32_t i = tid; i < top_k; i += 256u) {
                dst[i] = (i < kv_len) ? static_cast<int32_t>(i) : -1;
            }
        } else {
            const float* sc = scores + static_cast<size_t>(m) * score_stride;
            const uint32_t eff_skip = (skip_offset < top_k && skip_offset < kv_len) ? skip_offset : 0u;
            const uint32_t n_cand   = kv_len - eff_skip;
            const uint32_t k_sel    = top_k - eff_skip;

            if (tid == 0u) {
                cutoff = 0u;
                need   = static_cast<int>(k_sel);
                done   = 0;
            }
            __syncthreads();

            for (int pass = 0; pass < 4; ++pass) {
                if (!done) {
                    const int shift = 24 - pass * 8;
                    const uint32_t pmask = (pass == 0) ? 0u : (~0u << (shift + 8));
                    hist[tid] = 0;
                    __syncthreads();

                    for (uint32_t t = tid; t < n_cand; t += 256u) {
                        const uint32_t key = m5_score_sort_key(sc[t]);
                        if ((key & pmask) == cutoff) {
                            atomicAdd(&hist[(key >> shift) & 255u], 1);
                        }
                    }
                    __syncthreads();

                    if (tid == 0u) {
                        uint32_t cur_cut = cutoff;
                        int cur_need = need;
                        int is_done  = 0;
                        for (int bin = 255; bin >= 0; --bin) {
                            const int cnt = hist[bin];
                            if (cnt >= cur_need) {
                                cur_cut |= static_cast<uint32_t>(bin) << shift;
                                if (cnt == cur_need) is_done = 1;
                                break;
                            }
                            cur_need -= cnt;
                        }
                        cutoff = cur_cut;
                        need   = cur_need;
                        done   = is_done;
                    }
                }
                __syncthreads();
            }

            const uint32_t cut_val  = cutoff;
            const uint32_t chunk    = (n_cand + 7u) >> 3u;
            const uint32_t w_beg    = warp * chunk;
            const uint32_t w_end    = (w_beg + chunk < n_cand) ? (w_beg + chunk) : n_cand;
            const uint32_t earlier  = (1u << lane) - 1u;

            /* Pass A: count strictly higher and equal-to-cutoff tokens per warp (ascending ranges!) */
            int hi_c = 0, eq_c = 0;
            for (uint32_t base = w_beg; base < w_end; base += 32u) {
                const uint32_t t = base + lane;
                const bool ok = (t < w_end);
                const uint32_t key = ok ? m5_score_sort_key(sc[t]) : 0u;
                hi_c += __popc(__ballot_sync(0xFFFFFFFFu, ok && (key > cut_val)));
                eq_c += __popc(__ballot_sync(0xFFFFFFFFu, ok && (key == cut_val)));
            }
            if (lane == 0u) {
                n_higher[warp] = hi_c;
                n_tied[warp]   = eq_c;
            }
            __syncthreads();

            if (tid == 0u) {
                int sh = 0, st = 0;
                for (int w = 0; w < 8; ++w) {
                    off_higher[w] = sh;
                    off_tied[w]   = st;
                    sh += n_higher[w];
                    st += n_tied[w];
                }
                total_higher = sh;
            }
            __syncthreads();

            /* Pass B: emit strictly ascending selected tokens (lowest-index tie-break for key == cut_val) */
            const int max_tied_take = static_cast<int>(k_sel) - total_higher;
            int my_tie_seen = off_tied[warp];
            int my_out_base = off_higher[warp];
            /* Count how many tied tokens before this warp were accepted */
            const int prev_tied_accepted = (my_tie_seen < max_tied_take) ? my_tie_seen : max_tied_take;
            int out_cursor = my_out_base + ((prev_tied_accepted > 0) ? prev_tied_accepted : 0);

            for (uint32_t base = w_beg; base < w_end; base += 32u) {
                const uint32_t t = base + lane;
                const bool ok = (t < w_end);
                const uint32_t key = ok ? m5_score_sort_key(sc[t]) : 0u;
                const bool is_hi = ok && (key > cut_val);
                const bool is_eq = ok && (key == cut_val);
                const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
                const int tie_rank = my_tie_seen + __popc(eq_mask & earlier);
                const bool take = is_hi || (is_eq && tie_rank < max_tied_take);
                const uint32_t take_mask = __ballot_sync(0xFFFFFFFFu, take);
                if (take) {
                    const int pos_out = out_cursor + __popc(take_mask & earlier);
                    if (pos_out < static_cast<int>(k_sel)) {
                        dst[pos_out] = static_cast<int32_t>(t);
                    }
                }
                out_cursor  += __popc(take_mask);
                my_tie_seen += __popc(eq_mask);
            }
            __syncthreads();

            /* Append pinned most-recent `eff_skip` tokens in ascending order */
            for (uint32_t i = tid; i < eff_skip; i += 256u) {
                dst[k_sel + i] = static_cast<int32_t>(n_cand + i);
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 8-Head-Sharing SMEM NoPE MQA/GQA Sparse/Dense Attention — Split-KV Phase 1:
 *   Grid = dim3(num_splits, H_kv * groups_per_kv, M), Block = 256 (8 warps = up to 8 Q heads
 *   sharing ONE cooperatively loaded BK=4 SMEM K/V tile -> 8x lower KV cache DRAM traffic!).
 *   Supports FP8 E4M3 g32 KV AND BF16 KV, HD <= 256 (including 256 & odd HD), sparse topk_idx
 *   AND dense causal, and writes directly to `out_direct` when num_splits == 1!
 *   Strictly Law-7 0-ULP for fixed num_splits across M=1..16! */
__global__ __launch_bounds__(256, 2)
void k_m5_mqa_sparse_attn_split_pdl(
    const float*         __restrict__ q_in,       /* [M, H_q, HD] */
    const uint8_t*       __restrict__ k_fp8,      /* [max_ctx, H_kv, HD] nullable */
    const float*         __restrict__ k_sc,       /* [max_ctx, H_kv, n_groups] nullable */
    const uint8_t*       __restrict__ v_fp8,      /* [max_ctx, H_kv, HD] nullable */
    const float*         __restrict__ v_sc,       /* [max_ctx, H_kv, n_groups] nullable */
    const __nv_bfloat16* __restrict__ k_bf16,     /* [max_ctx, H_kv, HD] nullable */
    const __nv_bfloat16* __restrict__ v_bf16,     /* [max_ctx, H_kv, HD] nullable */
    const int32_t*       __restrict__ topk_idx,   /* [M, top_k] nullable */
    float*               __restrict__ partial_out,/* [M, H_q, num_splits, 2 + HD] nullable if num_splits==1 */
    float*               __restrict__ direct_out, /* [M, H_q, HD] used when num_splits==1 */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t HD,
    uint32_t pos0_host, uint32_t top_k, uint32_t num_splits, float attn_scale,
    const int32_t*       __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ float   s_k[4][kM5MaxHeadDim]; /* 4 KiB */
    __shared__ float   s_v[4][kM5MaxHeadDim]; /* 4 KiB */
    __shared__ int32_t s_tok[4];

    const uint32_t sp   = blockIdx.x;
    const uint32_t blk_h= blockIdx.y;
    const uint32_t m    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && sp < num_splits && H_kv > 0u && H_q >= H_kv && (H_q % H_kv) == 0u &&
        HD > 0u && HD <= kM5MaxHeadDim)
    {
        const uint32_t g_sz    = H_q / H_kv;
        const uint32_t c_per_kv= (g_sz + 7u) >> 3u;
        const uint32_t h_kv    = blk_h / c_per_kv;
        const uint32_t h_blk   = blk_h - h_kv * c_per_kv;
        const uint32_t h_q_rel = h_blk * 8u + warp;
        const bool     h_valid = (h_kv < H_kv) && (h_q_rel < g_sz);
        const uint32_t h_q     = h_kv * g_sz + h_q_rel;

        const uint32_t pos_q   = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t kv_len  = pos_q + 1u;
        const bool     sparse  = (topk_idx != nullptr) && (top_k > 0u) && (kv_len > top_k);
        const uint32_t n_act   = sparse ? top_k : kv_len;
        const int32_t* tk_row  = sparse ? (topk_idx + static_cast<size_t>(m) * top_k) : nullptr;
        const uint32_t n_grp   = (HD + 31u) >> 5u;

        /* Partition [0..n_act) deterministically across num_splits */
        const uint32_t chunk = (n_act + num_splits - 1u) / num_splits;
        const uint32_t j_beg = sp * chunk;
        const uint32_t j_end = (j_beg + chunk < n_act) ? (j_beg + chunk) : n_act;

        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
        if (h_valid) {
            const float* qr = q_in + (static_cast<size_t>(m) * H_q + h_q) * HD;
            if (lane +   0u < HD) q0 = qr[lane +   0u];
            if (lane +  32u < HD) q1 = qr[lane +  32u];
            if (lane +  64u < HD) q2 = qr[lane +  64u];
            if (lane +  96u < HD) q3 = qr[lane +  96u];
            if (lane + 128u < HD) q4 = qr[lane + 128u];
            if (lane + 160u < HD) q5 = qr[lane + 160u];
            if (lane + 192u < HD) q6 = qr[lane + 192u];
            if (lane + 224u < HD) q7 = qr[lane + 224u];
        }

        float m_cur = -CUDART_INF_F;
        float l_cur = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint32_t j0 = j_beg; j0 < j_end; j0 += 4u) {
            const uint32_t cnt = (j_end - j0 < 4u) ? (j_end - j0) : 4u;
            if (tid < 4u) {
                if (tid < cnt) {
                    const int32_t t = sparse ? tk_row[j0 + tid] : static_cast<int32_t>(j0 + tid);
                    s_tok[tid] = (t >= 0 && static_cast<uint32_t>(t) <= pos_q) ? t : -1;
                } else {
                    s_tok[tid] = -1;
                }
            }
            __syncthreads();

            /* Cooperatively load BK <= 4 K/V vectors into SMEM (256 threads cover all HD <= 256!) */
            for (uint32_t b = 0u; b < cnt; ++b) {
                const int32_t t = s_tok[b];
                float kv = 0.0f, vv = 0.0f;
                if (t >= 0 && tid < HD) {
                    const size_t base = (static_cast<size_t>(t) * H_kv + h_kv) * HD;
                    if (k_bf16 != nullptr && v_bf16 != nullptr) {
                        kv = bf16_to_f32_exact(__ldg(&k_bf16[base + tid]));
                        vv = bf16_to_f32_exact(__ldg(&v_bf16[base + tid]));
                    } else if (k_fp8 != nullptr && k_sc != nullptr && v_fp8 != nullptr && v_sc != nullptr) {
                        const size_t sidx = (static_cast<size_t>(t) * H_kv + h_kv) * n_grp + (tid >> 5u);
                        kv = fp8_e4m3_to_f32(__ldg(&k_fp8[base + tid])) * __ldg(&k_sc[sidx]);
                        vv = fp8_e4m3_to_f32(__ldg(&v_fp8[base + tid])) * __ldg(&v_sc[sidx]);
                    }
                }
                if (tid < kM5MaxHeadDim) {
                    s_k[b][tid] = kv;
                    s_v[b][tid] = vv;
                }
            }
            __syncthreads();

            if (h_valid) {
                for (uint32_t b = 0u; b < cnt; ++b) {
                    if (s_tok[b] < 0) continue;
                    float dot = 0.0f;
                    dot = fmaf(q0, s_k[b][lane +   0u], dot);
                    dot = fmaf(q1, s_k[b][lane +  32u], dot);
                    dot = fmaf(q2, s_k[b][lane +  64u], dot);
                    dot = fmaf(q3, s_k[b][lane +  96u], dot);
                    dot = fmaf(q4, s_k[b][lane + 128u], dot);
                    dot = fmaf(q5, s_k[b][lane + 160u], dot);
                    dot = fmaf(q6, s_k[b][lane + 192u], dot);
                    dot = fmaf(q7, s_k[b][lane + 224u], dot);
                    const float score = warp_reduce_sum(dot) * attn_scale;

                    const float m_new = fmaxf(m_cur, score);
                    const float alpha = (l_cur > 0.0f) ? expf(m_cur - m_new) : 0.0f;
                    const float p     = expf(score - m_new);
                    l_cur = fmaf(l_cur, alpha, p);
                    m_cur = m_new;

                    a0 = fmaf(a0, alpha, p * s_v[b][lane +   0u]);
                    a1 = fmaf(a1, alpha, p * s_v[b][lane +  32u]);
                    a2 = fmaf(a2, alpha, p * s_v[b][lane +  64u]);
                    a3 = fmaf(a3, alpha, p * s_v[b][lane +  96u]);
                    a4 = fmaf(a4, alpha, p * s_v[b][lane + 128u]);
                    a5 = fmaf(a5, alpha, p * s_v[b][lane + 160u]);
                    a6 = fmaf(a6, alpha, p * s_v[b][lane + 192u]);
                    a7 = fmaf(a7, alpha, p * s_v[b][lane + 224u]);
                }
            }
            __syncthreads();
        }

        if (h_valid) {
            if (num_splits == 1u && direct_out != nullptr) {
                const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
                float* dst = direct_out + (static_cast<size_t>(m) * H_q + h_q) * HD;
                if (lane +   0u < HD) dst[lane +   0u] = a0 * inv_l;
                if (lane +  32u < HD) dst[lane +  32u] = a1 * inv_l;
                if (lane +  64u < HD) dst[lane +  64u] = a2 * inv_l;
                if (lane +  96u < HD) dst[lane +  96u] = a3 * inv_l;
                if (lane + 128u < HD) dst[lane + 128u] = a4 * inv_l;
                if (lane + 160u < HD) dst[lane + 160u] = a5 * inv_l;
                if (lane + 192u < HD) dst[lane + 192u] = a6 * inv_l;
                if (lane + 224u < HD) dst[lane + 224u] = a7 * inv_l;
            } else if (partial_out != nullptr) {
                const size_t p_stride = static_cast<size_t>(2u + HD);
                float* dst = partial_out + ((static_cast<size_t>(m) * H_q + h_q) * num_splits + sp) * p_stride;
                if (lane == 0u) { dst[0] = m_cur; dst[1] = l_cur; }
                float* adst = dst + 2u;
                if (lane +   0u < HD) adst[lane +   0u] = a0;
                if (lane +  32u < HD) adst[lane +  32u] = a1;
                if (lane +  64u < HD) adst[lane +  64u] = a2;
                if (lane +  96u < HD) adst[lane +  96u] = a3;
                if (lane + 128u < HD) adst[lane + 128u] = a4;
                if (lane + 160u < HD) adst[lane + 160u] = a5;
                if (lane + 192u < HD) adst[lane + 192u] = a6;
                if (lane + 224u < HD) adst[lane + 224u] = a7;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Split-KV Deterministic Reduce Phase 2: Grid = dim3(H_q, M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_m5_mqa_split_reduce_pdl(
    const float* __restrict__ partial_in, /* [M, H_q, num_splits, 2 + HD] */
    float*       __restrict__ out,        /* [M, H_q, HD] */
    uint32_t M, uint32_t H_q, uint32_t HD, uint32_t num_splits)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t d = threadIdx.x;

    if (m < M && h < H_q && d < HD && num_splits > 0u) {
        const size_t p_stride = static_cast<size_t>(2u + HD);
        const float* base = partial_in + (static_cast<size_t>(m) * H_q + h) * num_splits * p_stride;

        float m_max = -CUDART_INF_F;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const float ls = base[s * p_stride + 1u];
            if (ls > 0.0f) m_max = fmaxf(m_max, base[s * p_stride + 0u]);
        }

        float l_tot = 0.0f;
        float acc   = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const float ms = base[s * p_stride + 0u];
            const float ls = base[s * p_stride + 1u];
            if (ls > 0.0f) {
                const float w = expf(ms - m_max);
                l_tot = fmaf(ls, w, l_tot);
                acc   = fmaf(base[s * p_stride + 2u + d], w, acc);
            }
        }
        out[(static_cast<size_t>(m) * H_q + h) * HD + d] = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4: `E` Latent MoE Native Roofline Kernels (`MXFP4` + `BF16` + Router)
 *   - Router: NORMALIZED_SIGMOID + load_balancing_bias in score space, routed_scale=3.16
 *   - M=1..16: 0-sync Dedup + Cooperative Weight-Sharing Law-7 0-ULP Decode/Verify
 *   - M>=17:   0-sync GPU Group Plan + Grouped BF16 TC `mma.m16n8k16` Prefill
 * ============================================================================ */

struct M5MoeMxfp4Proj {
    uint32_t E = 0u, N = 0u, K = 0u;
    uint32_t row_offset = 0u;
    uint32_t stride_n   = 0u;
    const uint32_t* d_w = nullptr; /* [E, stride_n, K/8] packed E2M1 nibbles (also valid for U8 [E, stride_n, K/2]) */
    const uint8_t*  d_s = nullptr; /* [E, stride_n, K/32] UE8M0 block-32 scales */

    __host__ __device__ __forceinline__ uint32_t eff_stride_n() const {
        return (stride_n != 0u) ? stride_n : N;
    }
};

struct M5MoeBf16Proj {
    uint32_t E = 0u, N = 0u, K = 0u;
    uint32_t row_offset = 0u;
    uint32_t stride_n   = 0u;
    const __nv_bfloat16* d_w = nullptr; /* [E, stride_n, K] */

    __host__ __device__ __forceinline__ uint32_t eff_stride_n() const {
        return (stride_n != 0u) ? stride_n : N;
    }
};

/* NORMALIZED_SIGMOID + load_balancing_bias Router (supports E <= 2048, top_k <= 32).
 *   p[e]     = sigmoid(logits[m, e])
 *   score[e] = (bias_on_logits ? logits[m, e] : p[e]) + (bias ? bias[e] : 0)
 *   Select top_k experts by descending score[e] (lowest expert id tie-break),
 *   w[k]     = (p[id_k] / (sum_j p[id_j] + 1e-20f)) * routed_scale.
 * Grid = M, Block = 256. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_router_norm_sigmoid_pdl(
    const float* __restrict__ logits,       /* [M, E] */
    const float* __restrict__ lb_bias,      /* [E] nullable */
    int32_t*     __restrict__ top_ids,      /* [M, top_k] */
    float*       __restrict__ top_w,        /* [M, top_k] */
    uint32_t M, uint32_t E, uint32_t top_k, float routed_scale,
    uint32_t bias_on_logits = 0u)
{
    BE_PDL_ENTRY();
    __shared__ float    s_p[kM5MaxRouterE];
    __shared__ float    s_sc[kM5MaxRouterE];
    __shared__ float    s_best_v[8];
    __shared__ int32_t  s_best_i[8];
    __shared__ int32_t  s_sel_i[kM5MaxTopK];
    __shared__ float    s_sel_p[kM5MaxTopK];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && E > 0u && E <= kM5MaxRouterE && top_k > 0u && top_k <= kM5MaxTopK && top_k <= E) {
        const float* row = logits + static_cast<size_t>(m) * E;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float lg = row[e];
            const float p  = sigmoid_f32(lg);
            const float b  = lb_bias ? __ldg(&lb_bias[e]) : 0.0f;
            s_p[e]  = p;
            s_sc[e] = (bias_on_logits ? lg : p) + b;
        }
        __syncthreads();

        for (uint32_t k = 0u; k < top_k; ++k) {
            float   bv = -CUDART_INF_F;
            int32_t bi = static_cast<int32_t>(E);
            for (uint32_t e = tid; e < E; e += 256u) {
                const float v = s_sc[e];
                if (v > bv || (v == bv && static_cast<int32_t>(e) < bi)) {
                    bv = v;
                    bi = static_cast<int32_t>(e);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                s_best_v[warp] = bv;
                s_best_i[warp] = bi;
            }
            __syncthreads();

            if (tid == 0u) {
                float   gv = s_best_v[0];
                int32_t gi = s_best_i[0];
                for (uint32_t w = 1u; w < 8u; ++w) {
                    if (s_best_v[w] > gv || (s_best_v[w] == gv && s_best_i[w] < gi)) {
                        gv = s_best_v[w];
                        gi = s_best_i[w];
                    }
                }
                s_sel_i[k] = gi;
                s_sel_p[k] = s_p[gi];
                s_sc[gi]   = -CUDART_INF_F;
            }
            __syncthreads();
        }

        if (tid == 0u) {
            float sum_p = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) sum_p += s_sel_p[k];
            const float mul = routed_scale / (sum_p + 1e-20f);
            int32_t* dst_i = top_ids + static_cast<size_t>(m) * top_k;
            float*   dst_w = top_w   + static_cast<size_t>(m) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                dst_i[k] = s_sel_i[k];
                dst_w[k] = s_sel_p[k] * mul;
            }
        }
    }
    BE_PDL_TAIL();
}

/* 0-Sync On-Device Route Deduplicator for M=1..16 Cooperative Weight Sharing (C in [1..8]).
 * Grid = 1, Block = 256. Supports M*top_k <= 256. EP filters [ep_start, ep_end). */
__global__ __launch_bounds__(256, 1)
void k_m5_moe_dedup_m16_pdl(
    const int32_t* __restrict__ top_ids, /* [M * top_k] */
    int32_t*       __restrict__ u_exp,   /* [M * top_k] local expert id */
    uint32_t*      __restrict__ u_cnt,   /* [M * top_k] multiplicity in [1..8] */
    uint32_t*      __restrict__ u_slots, /* [M * top_k, 8] slot indices (m*top_k + k) */
    uint32_t*      __restrict__ num_u,   /* [1] */
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_ids[256];
    __shared__ uint8_t s_visited[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t n_slots = M * top_k;

    if (n_slots <= 256u) {
        if (tid < n_slots) {
            s_ids[tid]     = top_ids[tid];
            s_visited[tid] = 0u;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t nu = 0u;
            for (uint32_t i = 0u; i < n_slots; ++i) {
                if (s_visited[i]) continue;
                const int32_t eid = s_ids[i];
                if (eid < static_cast<int32_t>(ep_start) || eid >= static_cast<int32_t>(ep_end)) {
                    s_visited[i] = 1u;
                    continue;
                }
                const int32_t loc_e = eid - static_cast<int32_t>(ep_start);
                uint32_t c = 0u;
                for (uint32_t j = i; j < n_slots; ++j) {
                    if (!s_visited[j] && s_ids[j] == eid) {
                        if (c == 0u) {
                            u_exp[nu] = loc_e;
                        }
                        u_slots[nu * 8u + c] = j;
                        s_visited[j] = 1u;
                        ++c;
                        if (c == 8u) {
                            u_cnt[nu] = 8u;
                            ++nu;
                            c = 0u;
                        }
                    }
                }
                if (c > 0u) {
                    u_cnt[nu] = c;
                    ++nu;
                }
            }
            num_u[0] = nu;
        }
    }
    BE_PDL_TAIL();
}

/* Native Roofline OCP MXFP4 (E2M1 + UE8M0 g32) Fused Gate+Up+SwiGLU for M=1..16 (Law-7 0-ULP!).
 * Grid = dim3((N + 3) / 4, max_u), Block = 128 (4 warps = 4 output rows/CTA).
 * Streaming LDG.128.EF (`load_u4_l1_noalloc`), exact same FMA order for C=1 and C=2..8! */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_mxfp4_gu_swiglu_pdl(
    M5MoeMxfp4Proj gate,
    M5MoeMxfp4Proj up,
    const float*    __restrict__ x_in,    /* [M, K] */
    const int32_t*  __restrict__ u_exp,   /* [max_u] */
    const uint32_t* __restrict__ u_cnt,   /* [max_u] */
    const uint32_t* __restrict__ u_slots, /* [max_u, 8] */
    const uint32_t* __restrict__ num_u,   /* [1] */
    float*          __restrict__ act_out, /* [M * top_k, N] */
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < gate.N && (gate.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = gate.K;
        const uint32_t n4    = K >> 5u;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        const size_t gr = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset + row;
        const size_t ur = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset   + row;
        const uint4*   wg4 = reinterpret_cast<const uint4*>(gate.d_w + gr * wpr);
        const uint4*   wu4 = reinterpret_cast<const uint4*>(up.d_w   + ur * wpr);
        const uint8_t* sg  = gate.d_s + gr * gpr;
        const uint8_t* su  = up.d_s   + ur * gpr;

        if (c == 1u) {
            const uint32_t sl  = u_slots[u * 8u];
            const uint32_t tok = sl / top_k;
            const float4*  x4  = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(tok) * K);
            float ag = 0.0f, au = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 vg = load_u4_l1_noalloc(wg4, i4);
                const uint4 vu = load_u4_l1_noalloc(wu4, i4);
                const float scg = decode_ue8m0_f32(__ldg(&sg[i4]));
                const float scu = decode_ue8m0_f32(__ldg(&su[i4]));
                const uint32_t x0 = i4 << 3u;
                const float4 a0 = __ldg(&x4[x0 + 0u]), a1 = __ldg(&x4[x0 + 1u]);
                const float4 a2 = __ldg(&x4[x0 + 2u]), a3 = __ldg(&x4[x0 + 3u]);
                const float4 a4 = __ldg(&x4[x0 + 4u]), a5 = __ldg(&x4[x0 + 5u]);
                const float4 a6 = __ldg(&x4[x0 + 6u]), a7 = __ldg(&x4[x0 + 7u]);
                ag += m5_dot_fp4_u32_8(vg.x, a0, a1, scg);
                ag += m5_dot_fp4_u32_8(vg.y, a2, a3, scg);
                ag += m5_dot_fp4_u32_8(vg.z, a4, a5, scg);
                ag += m5_dot_fp4_u32_8(vg.w, a6, a7, scg);
                au += m5_dot_fp4_u32_8(vu.x, a0, a1, scu);
                au += m5_dot_fp4_u32_8(vu.y, a2, a3, scu);
                au += m5_dot_fp4_u32_8(vu.z, a4, a5, scu);
                au += m5_dot_fp4_u32_8(vu.w, a6, a7, scu);
            }
            ag = warp_reduce_sum(ag);
            au = warp_reduce_sum(au);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl) * gate.N + row] = silu_f32(ag) * au;
            }
        } else {
            /* C in [2..8]: process in 4-slot register passes so 0 spills across ALL 4 Blackwell arches! */
            for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
                const uint32_t pc = (c - p0 < 4u) ? (c - p0) : 4u;
                const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
                const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
                const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
                const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
                const float4* x4_0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
                const float4* x4_1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);
                const float4* x4_2 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl2 / top_k) * K);
                const float4* x4_3 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl3 / top_k) * K);

                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

                for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                    const uint4 vg = load_u4_l1_noalloc(wg4, i4);
                    const uint4 vu = load_u4_l1_noalloc(wu4, i4);
                    const float scg = decode_ue8m0_f32(__ldg(&sg[i4]));
                    const float scu = decode_ue8m0_f32(__ldg(&su[i4]));
                    #pragma unroll 1
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wdg = (q == 0u) ? vg.x : ((q == 1u) ? vg.y : ((q == 2u) ? vg.z : vg.w));
                        const uint32_t wdu = (q == 0u) ? vu.x : ((q == 1u) ? vu.y : ((q == 2u) ? vu.z : vu.w));
                        const float2 g01 = m5_cvt_e2m1x2_f32x2( wdg         & 0xFFu);
                        const float2 g23 = m5_cvt_e2m1x2_f32x2((wdg >>  8u) & 0xFFu);
                        const float2 g45 = m5_cvt_e2m1x2_f32x2((wdg >> 16u) & 0xFFu);
                        const float2 g67 = m5_cvt_e2m1x2_f32x2((wdg >> 24u) & 0xFFu);
                        const float2 u01 = m5_cvt_e2m1x2_f32x2( wdu         & 0xFFu);
                        const float2 u23 = m5_cvt_e2m1x2_f32x2((wdu >>  8u) & 0xFFu);
                        const float2 u45 = m5_cvt_e2m1x2_f32x2((wdu >> 16u) & 0xFFu);
                        const float2 u67 = m5_cvt_e2m1x2_f32x2((wdu >> 24u) & 0xFFu);
                        const float g0 = g01.x, g1 = g01.y, g2 = g23.x, g3 = g23.y;
                        const float g4 = g45.x, g5 = g45.y, g6 = g67.x, g7 = g67.y;
                        const float u0 = u01.x, u1 = u01.y, u2 = u23.x, u3 = u23.y;
                        const float u4 = u45.x, u5 = u45.y, u6 = u67.x, u7 = u67.y;
                        const uint32_t xo = (i4 << 3u) + (q << 1u);
                        {
                            const float4 a0 = __ldg(&x4_0[xo]), a1 = __ldg(&x4_0[xo + 1u]);
                            ag0 += m5_dot_fp4_pre8(g0, g1, g2, g3, g4, g5, g6, g7, a0, a1, scg);
                            au0 += m5_dot_fp4_pre8(u0, u1, u2, u3, u4, u5, u6, u7, a0, a1, scu);
                        }
                        if (pc > 1u) {
                            const float4 a0 = __ldg(&x4_1[xo]), a1 = __ldg(&x4_1[xo + 1u]);
                            ag1 += m5_dot_fp4_pre8(g0, g1, g2, g3, g4, g5, g6, g7, a0, a1, scg);
                            au1 += m5_dot_fp4_pre8(u0, u1, u2, u3, u4, u5, u6, u7, a0, a1, scu);
                        }
                        if (pc > 2u) {
                            const float4 a0 = __ldg(&x4_2[xo]), a1 = __ldg(&x4_2[xo + 1u]);
                            ag2 += m5_dot_fp4_pre8(g0, g1, g2, g3, g4, g5, g6, g7, a0, a1, scg);
                            au2 += m5_dot_fp4_pre8(u0, u1, u2, u3, u4, u5, u6, u7, a0, a1, scu);
                        }
                        if (pc > 3u) {
                            const float4 a0 = __ldg(&x4_3[xo]), a1 = __ldg(&x4_3[xo + 1u]);
                            ag3 += m5_dot_fp4_pre8(g0, g1, g2, g3, g4, g5, g6, g7, a0, a1, scg);
                            au3 += m5_dot_fp4_pre8(u0, u1, u2, u3, u4, u5, u6, u7, a0, a1, scu);
                        }
                    }
                }
                ag0 = warp_reduce_sum(ag0); au0 = warp_reduce_sum(au0);
                ag1 = warp_reduce_sum(ag1); au1 = warp_reduce_sum(au1);
                ag2 = warp_reduce_sum(ag2); au2 = warp_reduce_sum(au2);
                ag3 = warp_reduce_sum(ag3); au3 = warp_reduce_sum(au3);
                if (lane == 0u) {
                    act_out[static_cast<size_t>(sl0) * gate.N + row] = silu_f32(ag0) * au0;
                    if (pc > 1u) act_out[static_cast<size_t>(sl1) * gate.N + row] = silu_f32(ag1) * au1;
                    if (pc > 2u) act_out[static_cast<size_t>(sl2) * gate.N + row] = silu_f32(ag2) * au2;
                    if (pc > 3u) act_out[static_cast<size_t>(sl3) * gate.N + row] = silu_f32(ag3) * au3;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native Roofline OCP MXFP4 (E2M1 + UE8M0 g32) MoE Down-Proj for M=1..16 (Law-7 0-ULP!). */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_mxfp4_down_pdl(
    M5MoeMxfp4Proj down,
    const float*    __restrict__ act_in,   /* [M * top_k, K] */
    const int32_t*  __restrict__ u_exp,    /* [max_u] */
    const uint32_t* __restrict__ u_cnt,    /* [max_u] */
    const uint32_t* __restrict__ u_slots,  /* [max_u, 8] */
    const uint32_t* __restrict__ num_u,    /* [1] */
    float*          __restrict__ down_out) /* [M * top_k, N] */
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < down.N && (down.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = down.K;
        const uint32_t n4    = K >> 5u;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        const size_t dr = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset + row;
        const uint4*   wd4 = reinterpret_cast<const uint4*>(down.d_w + dr * wpr);
        const uint8_t* sd  = down.d_s + dr * gpr;

        if (c == 1u) {
            const uint32_t sl = u_slots[u * 8u];
            const float4*  x4 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl) * K);
            float acc = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 vd = load_u4_l1_noalloc(wd4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sd[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vd.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vd.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vd.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vd.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0u) down_out[static_cast<size_t>(sl) * down.N + row] = acc;
        } else {
            for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
                const uint32_t pc = (c - p0 < 4u) ? (c - p0) : 4u;
                const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
                const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
                const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
                const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
                const float4* x4_0 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl0) * K);
                const float4* x4_1 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl1) * K);
                const float4* x4_2 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl2) * K);
                const float4* x4_3 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl3) * K);

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                    const uint4 vd = load_u4_l1_noalloc(wd4, i4);
                    const float sc = decode_ue8m0_f32(__ldg(&sd[i4]));
                    #pragma unroll 1
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? vd.x : ((q == 1u) ? vd.y : ((q == 2u) ? vd.z : vd.w));
                        const float2 w01 = m5_cvt_e2m1x2_f32x2( wd         & 0xFFu);
                        const float2 w23 = m5_cvt_e2m1x2_f32x2((wd >>  8u) & 0xFFu);
                        const float2 w45 = m5_cvt_e2m1x2_f32x2((wd >> 16u) & 0xFFu);
                        const float2 w67 = m5_cvt_e2m1x2_f32x2((wd >> 24u) & 0xFFu);
                        const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
                        const float w4 = w45.x, w5 = w45.y, w6 = w67.x, w7 = w67.y;
                        const uint32_t xo = (i4 << 3u) + (q << 1u);
                        a0 += m5_dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_0[xo]), __ldg(&x4_0[xo + 1u]), sc);
                        if (pc > 1u) a1 += m5_dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_1[xo]), __ldg(&x4_1[xo + 1u]), sc);
                        if (pc > 2u) a2 += m5_dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_2[xo]), __ldg(&x4_2[xo + 1u]), sc);
                        if (pc > 3u) a3 += m5_dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_3[xo]), __ldg(&x4_3[xo + 1u]), sc);
                    }
                }
                a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
                a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
                if (lane == 0u) {
                    down_out[static_cast<size_t>(sl0) * down.N + row] = a0;
                    if (pc > 1u) down_out[static_cast<size_t>(sl1) * down.N + row] = a1;
                    if (pc > 2u) down_out[static_cast<size_t>(sl2) * down.N + row] = a2;
                    if (pc > 3u) down_out[static_cast<size_t>(sl3) * down.N + row] = a3;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native 3D BF16 MoE Fused Gate+Up+SwiGLU for M=1..16 (Law-7 0-ULP, supports arbitrary odd K/N!). */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_bf16_gu_swiglu_pdl(
    M5MoeBf16Proj gate,
    M5MoeBf16Proj up,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ num_u,
    float*          __restrict__ act_out,
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < gate.N) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = gate.K;
        const size_t gr = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset + row;
        const size_t ur = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset   + row;
        const __nv_bfloat16* wg = gate.d_w + gr * K;
        const __nv_bfloat16* wu = up.d_w   + ur * K;

        for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
            const uint32_t pc = (c - p0 < 4u) ? (c - p0) : 4u;
            const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
            const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
            const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
            const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
            const float* x0 = x_in + static_cast<size_t>(sl0 / top_k) * K;
            const float* x1 = x_in + static_cast<size_t>(sl1 / top_k) * K;
            const float* x2 = x_in + static_cast<size_t>(sl2 / top_k) * K;
            const float* x3 = x_in + static_cast<size_t>(sl3 / top_k) * K;

            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float g = bf16_to_f32_exact(__ldg(&wg[k]));
                const float v = bf16_to_f32_exact(__ldg(&wu[k]));
                const float v0 = __ldg(&x0[k]);
                ag0 = fmaf(g, v0, ag0); au0 = fmaf(v, v0, au0);
                if (pc > 1u) { const float vx = __ldg(&x1[k]); ag1 = fmaf(g, vx, ag1); au1 = fmaf(v, vx, au1); }
                if (pc > 2u) { const float vx = __ldg(&x2[k]); ag2 = fmaf(g, vx, ag2); au2 = fmaf(v, vx, au2); }
                if (pc > 3u) { const float vx = __ldg(&x3[k]); ag3 = fmaf(g, vx, ag3); au3 = fmaf(v, vx, au3); }
            }
            ag0 = warp_reduce_sum(ag0); au0 = warp_reduce_sum(au0);
            ag1 = warp_reduce_sum(ag1); au1 = warp_reduce_sum(au1);
            ag2 = warp_reduce_sum(ag2); au2 = warp_reduce_sum(au2);
            ag3 = warp_reduce_sum(ag3); au3 = warp_reduce_sum(au3);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl0) * gate.N + row] = silu_f32(ag0) * au0;
                if (pc > 1u) act_out[static_cast<size_t>(sl1) * gate.N + row] = silu_f32(ag1) * au1;
                if (pc > 2u) act_out[static_cast<size_t>(sl2) * gate.N + row] = silu_f32(ag2) * au2;
                if (pc > 3u) act_out[static_cast<size_t>(sl3) * gate.N + row] = silu_f32(ag3) * au3;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native 3D BF16 MoE Down-Proj for M=1..16 (Law-7 0-ULP, supports arbitrary odd K/N!). */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_bf16_down_pdl(
    M5MoeBf16Proj down,
    const float*    __restrict__ act_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ num_u,
    float*          __restrict__ down_out)
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < down.N) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = down.K;
        const size_t dr = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset + row;
        const __nv_bfloat16* wd = down.d_w + dr * K;

        for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
            const uint32_t pc = (c - p0 < 4u) ? (c - p0) : 4u;
            const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
            const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
            const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
            const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
            const float* x0 = act_in + static_cast<size_t>(sl0) * K;
            const float* x1 = act_in + static_cast<size_t>(sl1) * K;
            const float* x2 = act_in + static_cast<size_t>(sl2) * K;
            const float* x3 = act_in + static_cast<size_t>(sl3) * K;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float w = bf16_to_f32_exact(__ldg(&wd[k]));
                a0 = fmaf(w, __ldg(&x0[k]), a0);
                if (pc > 1u) a1 = fmaf(w, __ldg(&x1[k]), a1);
                if (pc > 2u) a2 = fmaf(w, __ldg(&x2[k]), a2);
                if (pc > 3u) a3 = fmaf(w, __ldg(&x3[k]), a3);
            }
            a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
            a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
            if (lane == 0u) {
                down_out[static_cast<size_t>(sl0) * down.N + row] = a0;
                if (pc > 1u) down_out[static_cast<size_t>(sl1) * down.N + row] = a1;
                if (pc > 2u) down_out[static_cast<size_t>(sl2) * down.N + row] = a2;
                if (pc > 3u) down_out[static_cast<size_t>(sl3) * down.N + row] = a3;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Weighted MoE Output Reduction (strictly k=0..top_k-1, EP-filtered, 0-ULP Law-7!).
 * Grid = dim3((L_out + 255) / 256, M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_m5_moe_weighted_reduce_pdl(
    const float*   __restrict__ down_slots, /* [M * top_k, L_out] */
    const int32_t* __restrict__ top_ids,    /* [M, top_k] */
    const float*   __restrict__ top_w,      /* [M, top_k] */
    float*         __restrict__ y_out,      /* [M, L_out] */
    uint32_t M, uint32_t top_k, uint32_t L_out, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (m < M && c < L_out) {
        const size_t base = static_cast<size_t>(m) * top_k;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = top_ids[base + k];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                acc = fmaf(down_slots[(base + k) * L_out + c], top_w[base + k], acc);
            }
        }
        y_out[static_cast<size_t>(m) * L_out + c] = acc;
    }
    BE_PDL_TAIL();
}

/* Zero-Sync GPU-Native Group Plan & BM=64 Tile Scheduler for M>=17 TC MoE Prefill.
 * Grid = 1, Block = 256. Supports E_loc <= 1024. */
__global__ __launch_bounds__(256, 1)
void k_m5_moe_group_plan_pdl(
    const int32_t* __restrict__ top_ids,     /* [M * top_k] */
    int32_t*       __restrict__ sorted_tok,  /* [M * top_k] */
    int32_t*       __restrict__ sorted_slot, /* [M * top_k] original route slot (m*top_k + k) */
    int32_t*       __restrict__ tile_exp,    /* [max_tiles] */
    uint32_t*      __restrict__ tile_m0,     /* [max_tiles] */
    uint32_t*      __restrict__ tile_mc,     /* [max_tiles] */
    uint32_t*      __restrict__ num_tiles,   /* [1] */
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t E_loc, uint32_t max_tiles)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[1024];
    __shared__ uint32_t s_cur[1024];

    const uint32_t tid = threadIdx.x;
    const uint32_t n_slots = M * top_k;
    const uint32_t ep_end  = ep_start + E_loc;

    if (E_loc > 0u && E_loc <= 1024u) {
        for (uint32_t e = tid; e < E_loc; e += 256u) s_cnt[e] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < n_slots; i += 256u) {
            const int32_t eid = top_ids[i];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                atomicAdd(&s_cnt[static_cast<uint32_t>(eid) - ep_start], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t off = 0u;
            uint32_t nt  = 0u;
            for (uint32_t e = 0u; e < E_loc; ++e) {
                const uint32_t c = s_cnt[e];
                s_cur[e] = off;
                for (uint32_t t0 = 0u; t0 < c && nt < max_tiles; t0 += kM5TcBM) {
                    const uint32_t tc = (c - t0 < kM5TcBM) ? (c - t0) : kM5TcBM;
                    tile_exp[nt] = static_cast<int32_t>(e);
                    tile_m0[nt]  = off + t0;
                    tile_mc[nt]  = tc;
                    ++nt;
                }
                off += c;
            }
            num_tiles[0] = nt;
        }
        __syncthreads();

        for (uint32_t i = tid; i < n_slots; i += 256u) {
            const int32_t eid = top_ids[i];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                const uint32_t le  = static_cast<uint32_t>(eid) - ep_start;
                const uint32_t dst = atomicAdd(&s_cur[le], 1u);
                sorted_tok[dst]  = static_cast<int32_t>(i / top_k);
                sorted_slot[dst] = static_cast<int32_t>(i);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) MXFP4 Fused Gate+Up+SwiGLU Prefill!
 *   BM=64, BN=64, BK=64, Block=256 (8 warps = 4 M-warps x 2 N-warps; 27.6 KiB SMEM, 0 spills!).
 *   Grid = dim3((N + 63) / 64, max_tiles). */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_mxfp4_tc_gu_pdl(
    M5MoeMxfp4Proj gate,
    M5MoeMxfp4Proj up,
    const float*    __restrict__ x_in,       /* [M, K] */
    const int32_t*  __restrict__ sorted_tok, /* [total] */
    const int32_t*  __restrict__ tile_exp,   /* [max_tiles] */
    const uint32_t* __restrict__ tile_m0,    /* [max_tiles] */
    const uint32_t* __restrict__ tile_mc,    /* [max_tiles] */
    const uint32_t* __restrict__ num_tiles,  /* [1] */
    float*          __restrict__ act_sorted) /* [total, N] */
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A [kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_Bg[kM5TcBN][kM5TcLd];
    __shared__ __align__(16) uint16_t s_Bu[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_tok[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < gate.N && (gate.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = gate.K;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        if (tid < kM5TcBM) {
            s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        }
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;  /* 0..3 */
        const uint32_t warp_n = warp & 1u;   /* 0..1 */
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float cg0[4] = {0, 0, 0, 0}, cg1[4] = {0, 0, 0, 0}, cg2[4] = {0, 0, 0, 0}, cg3[4] = {0, 0, 0, 0};
        float cu0[4] = {0, 0, 0, 0}, cu1[4] = {0, 0, 0, 0}, cu2[4] = {0, 0, 0, 0}, cu3[4] = {0, 0, 0, 0};

        const size_t e_g_base = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset;
        const size_t e_u_base = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            /* 1. Cooperatively load A[64, 64] FP32 -> BF16 (256 threads x 8 float2 = 4096 elems) */
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;         /* 0..63 */
                const uint32_t c2 = (idx & 31u) << 1u; /* 0..62 step 2 */
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0 && (k0 + c2 + 1u) < K) {
                    const float2 f2 = *reinterpret_cast<const float2*>(
                        x_in + static_cast<size_t>(tok) * K + k0 + c2);
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);
            }

            /* 2. Cooperatively stream & dequantize MXFP4 Bg[64, 64] & Bu[64, 64] -> BF16
             *    64 rows x 2 groups of 32 = 128 groups (tid 0..127 -> gate, tid 128..255 -> up!) */
            {
                const bool is_up = (tid >= 128u);
                const uint32_t lt = tid & 127u;
                const uint32_t r  = lt >> 1u;      /* 0..63 */
                const uint32_t g2 = lt & 1u;       /* 0 or 1 (32-col group inside BK=64) */
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g2 << 5u);
                uint16_t* dst = is_up ? &s_Bu[r][g2 << 5u] : &s_Bg[r][g2 << 5u];
                if (gn < gate.N && gk < K) {
                    const size_t row_abs = (is_up ? e_u_base : e_g_base) + gn;
                    const uint32_t* wbase = is_up ? up.d_w : gate.d_w;
                    const uint8_t*  sbase = is_up ? up.d_s : gate.d_s;
                    const uint4* w4p = reinterpret_cast<const uint4*>(wbase + row_abs * wpr);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 5u);
                    const float sc = decode_ue8m0_f32(__ldg(&sbase[row_abs * gpr + (gk >> 5u)]));
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? v.x : ((q == 1u) ? v.y : ((q == 2u) ? v.z : v.w));
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 0u]) = m5_e2m1x2_scale_bf16x2( wd         & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 2u]) = m5_e2m1x2_scale_bf16x2((wd >>  8u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 4u]) = m5_e2m1x2_scale_bf16x2((wd >> 16u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 6u]) = m5_e2m1x2_scale_bf16x2((wd >> 24u) & 0xFFu, sc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 16u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            }
            __syncthreads();

            /* 3. 4x k-step BF16 Tensor-Core MMA `m16n8k16` */
            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rbg[2], rbu[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    m5_ldmatrix_x2(rbg, &s_Bg[br][kk + b_ldm_c]);
                    m5_ldmatrix_x2(rbu, &s_Bu[br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(cg0[ns], cg1[ns], cg2[ns], cg3[ns], ra[0], ra[1], ra[2], ra[3], rbg[0], rbg[1]);
                    mma_m16n8k16_bf16(cu0[ns], cu1[ns], cu2[ns], cu3[ns], ra[0], ra[1], ra[2], ra[3], rbu[0], rbu[1]);
                }
            }
            __syncthreads();
        }

        /* 4. Epilogue: silu(gate) * up -> act_sorted[m0 + r, n0 + c] */
        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t c0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t c1 = c0 + 1u;
            if (r0 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r0) * gate.N;
                if (c0 < gate.N) dr[c0] = silu_f32(cg0[ns]) * cu0[ns];
                if (c1 < gate.N) dr[c1] = silu_f32(cg1[ns]) * cu1[ns];
            }
            if (r1 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r1) * gate.N;
                if (c0 < gate.N) dr[c0] = silu_f32(cg2[ns]) * cu2[ns];
                if (c1 < gate.N) dr[c1] = silu_f32(cg3[ns]) * cu3[ns];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) MXFP4 MoE Down-Proj Prefill (ATOMIC-FREE!).
 *   Writes deterministically to down_slots[sorted_slot[m0 + r], col] (0 atomicAdd -> 0 NONDET_ATOMG_F32!),
 *   followed by deterministic k_m5_moe_weighted_reduce_pdl. BM=64, BN=64, BK=64, 18.4 KiB SMEM, 0 spills! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_mxfp4_tc_down_pdl(
    M5MoeMxfp4Proj down,
    const float*    __restrict__ act_sorted,  /* [total, K] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,    /* [max_tiles] */
    const uint32_t* __restrict__ tile_m0,     /* [max_tiles] */
    const uint32_t* __restrict__ tile_mc,     /* [max_tiles] */
    const uint32_t* __restrict__ num_tiles,   /* [1] */
    float*          __restrict__ down_slots)  /* [M * top_k, N] direct coalesced stores */
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_B[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_slot[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < down.N && (down.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = down.K;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        if (tid < kM5TcBM) {
            s_slot[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
        }
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        const size_t e_base = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                float v0 = 0.0f, v1 = 0.0f;
                if (r < mc && (k0 + c2 + 1u) < K) {
                    const float2 f2 = *reinterpret_cast<const float2*>(
                        act_sorted + static_cast<size_t>(m0 + r) * K + k0 + c2);
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);
            }

            if (tid < 128u) {
                const uint32_t r  = tid >> 1u;
                const uint32_t g2 = tid & 1u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g2 << 5u);
                uint16_t* dst = &s_B[r][g2 << 5u];
                if (gn < down.N && gk < K) {
                    const size_t row_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(down.d_w + row_abs * wpr);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 5u);
                    const float sc = decode_ue8m0_f32(__ldg(&down.d_s[row_abs * gpr + (gk >> 5u)]));
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? v.x : ((q == 1u) ? v.y : ((q == 2u) ? v.z : v.w));
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 0u]) = m5_e2m1x2_scale_bf16x2( wd         & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 2u]) = m5_e2m1x2_scale_bf16x2((wd >>  8u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 4u]) = m5_e2m1x2_scale_bf16x2((wd >> 16u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 6u]) = m5_e2m1x2_scale_bf16x2((wd >> 24u) & 0xFFu, sc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 16u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    m5_ldmatrix_x2(rb, &s_B[wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? s_slot[r0] : -1;
        const int32_t sl1 = (r1 < mc) ? s_slot[r1] : -1;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t col1 = col0 + 1u;
            if (sl0 >= 0) {
                float* dst = down_slots + static_cast<size_t>(sl0) * down.N;
                if (col0 < down.N) dst[col0] = c0[ns];
                if (col1 < down.N) dst[col1] = c1[ns];
            }
            if (sl1 >= 0) {
                float* dst = down_slots + static_cast<size_t>(sl1) * down.N;
                if (col0 < down.N) dst[col0] = c2[ns];
                if (col1 < down.N) dst[col1] = c3[ns];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) BF16 Fused Gate+Up+SwiGLU Prefill! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_bf16_tc_gu_pdl(
    M5MoeBf16Proj gate,
    M5MoeBf16Proj up,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ sorted_tok,
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ act_sorted)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A [kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_Bg[kM5TcBN][kM5TcLd];
    __shared__ __align__(16) uint16_t s_Bu[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_tok[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < gate.N) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = gate.K;

        if (tid < kM5TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t wr0    = (warp >> 1u) * 16u;
        const uint32_t wn0    = (warp & 1u) * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float cg0[4] = {0, 0, 0, 0}, cg1[4] = {0, 0, 0, 0}, cg2[4] = {0, 0, 0, 0}, cg3[4] = {0, 0, 0, 0};
        float cu0[4] = {0, 0, 0, 0}, cu1[4] = {0, 0, 0, 0}, cu2[4] = {0, 0, 0, 0}, cu3[4] = {0, 0, 0, 0};

        const size_t e_g_base = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset;
        const size_t e_u_base = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0) {
                    const float* xr = x_in + static_cast<size_t>(tok) * K;
                    if (k0 + c2 + 0u < K) v0 = xr[k0 + c2 + 0u];
                    if (k0 + c2 + 1u < K) v1 = xr[k0 + c2 + 1u];
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);

                const uint32_t gn = n0 + r;
                uint16_t g0 = 0u, g1 = 0u, u0 = 0u, u1 = 0u;
                if (gn < gate.N) {
                    const uint16_t* gp = reinterpret_cast<const uint16_t*>(gate.d_w + (e_g_base + gn) * K);
                    const uint16_t* up_p = reinterpret_cast<const uint16_t*>(up.d_w + (e_u_base + gn) * K);
                    if (k0 + c2 + 0u < K) { g0 = __ldg(&gp[k0 + c2 + 0u]); u0 = __ldg(&up_p[k0 + c2 + 0u]); }
                    if (k0 + c2 + 1u < K) { g1 = __ldg(&gp[k0 + c2 + 1u]); u1 = __ldg(&up_p[k0 + c2 + 1u]); }
                }
                s_Bg[r][c2 + 0u] = g0; s_Bg[r][c2 + 1u] = g1;
                s_Bu[r][c2 + 0u] = u0; s_Bu[r][c2 + 1u] = u1;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rbg[2], rbu[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    m5_ldmatrix_x2(rbg, &s_Bg[br][kk + b_ldm_c]);
                    m5_ldmatrix_x2(rbu, &s_Bu[br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(cg0[ns], cg1[ns], cg2[ns], cg3[ns], ra[0], ra[1], ra[2], ra[3], rbg[0], rbg[1]);
                    mma_m16n8k16_bf16(cu0[ns], cu1[ns], cu2[ns], cu3[ns], ra[0], ra[1], ra[2], ra[3], rbu[0], rbu[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t c0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t c1 = c0 + 1u;
            if (r0 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r0) * gate.N;
                if (c0 < gate.N) dr[c0] = silu_f32(cg0[ns]) * cu0[ns];
                if (c1 < gate.N) dr[c1] = silu_f32(cg1[ns]) * cu1[ns];
            }
            if (r1 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r1) * gate.N;
                if (c0 < gate.N) dr[c0] = silu_f32(cg2[ns]) * cu2[ns];
                if (c1 < gate.N) dr[c1] = silu_f32(cg3[ns]) * cu3[ns];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) BF16 MoE Down-Proj Prefill (ATOMIC-FREE!). */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_bf16_tc_down_pdl(
    M5MoeBf16Proj down,
    const float*    __restrict__ act_sorted,
    const int32_t*  __restrict__ sorted_slot,
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ down_slots)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_B[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_slot[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < down.N) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = down.K;

        if (tid < kM5TcBM) {
            s_slot[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
        }
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t wr0    = (warp >> 1u) * 16u;
        const uint32_t wn0    = (warp & 1u) * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        const size_t e_base = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                float v0 = 0.0f, v1 = 0.0f;
                if (r < mc) {
                    const float* ar = act_sorted + static_cast<size_t>(m0 + r) * K;
                    if (k0 + c2 + 0u < K) v0 = ar[k0 + c2 + 0u];
                    if (k0 + c2 + 1u < K) v1 = ar[k0 + c2 + 1u];
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);

                const uint32_t gn = n0 + r;
                uint16_t b0 = 0u, b1 = 0u;
                if (gn < down.N) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(down.d_w + (e_base + gn) * K);
                    if (k0 + c2 + 0u < K) b0 = __ldg(&bp[k0 + c2 + 0u]);
                    if (k0 + c2 + 1u < K) b1 = __ldg(&bp[k0 + c2 + 1u]);
                }
                s_B[r][c2 + 0u] = b0; s_B[r][c2 + 1u] = b1;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    m5_ldmatrix_x2(rb, &s_B[wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? s_slot[r0] : -1;
        const int32_t sl1 = (r1 < mc) ? s_slot[r1] : -1;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t col1 = col0 + 1u;
            if (sl0 >= 0) {
                float* dst = down_slots + static_cast<size_t>(sl0) * down.N;
                if (col0 < down.N) dst[col0] = c0[ns];
                if (col1 < down.N) dst[col1] = c1[ns];
            }
            if (sl1 >= 0) {
                float* dst = down_slots + static_cast<size_t>(sl1) * down.N;
                if (col0 < down.N) dst[col0] = c2[ns];
                if (col1 < down.N) dst[col1] = c3[ns];
            }
        }
    }
    BE_PDL_TAIL();
}

__device__ __forceinline__ float m5_clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float v = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x * inv_clamp_scale)) : x;
    return v * v;
}

__device__ __forceinline__ float m5_qwarp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

/* Dedicated Ultra-Low-Register M==1 Non-Gated 2-Matrix OCP MXFP4 (w1 -> clamped_relu2) Kernel:
 *   Quarter-warp (8 lanes/row, 16 rows/CTA -> 8*16B = 128B full cache-line loads at K=768 & K=1536,
 *   ZERO idle lanes, ZERO dedup launch, <=48 regs for maximum DRAM MLP on GB10!).
 *   Exact same lane/reduction order as k_m5_moe_mxfp4_w1_relu2_pdl -> strict Law-7 0-ULP!
 *   Grid = dim3((N + 15) / 16, top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_m5_moe_mxfp4_w1_relu2_m1_pdl(
    M5MoeMxfp4Proj w1,
    const float*   __restrict__ x_in,    /* [1, K] */
    const int32_t* __restrict__ top_ids, /* [top_k] */
    float*         __restrict__ act_out, /* [top_k, N] */
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end,
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const uint32_t k   = blockIdx.y;
    const uint32_t qw  = threadIdx.x >> 3u; /* 0..15 quarter-warp */
    const uint32_t l8  = threadIdx.x & 7u;  /* 0..7 lane in quarter-warp */
    const uint32_t row = blockIdx.x * 16u + qw;

    if (k < top_k && row < w1.N && (w1.K & 31u) == 0u) {
        const int32_t eid = top_ids[k];
        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
            const uint32_t loc_e = static_cast<uint32_t>(eid) - ep_start;
            const uint32_t K     = w1.K;
            const uint32_t n4    = K >> 5u;
            const uint32_t wpr   = K >> 3u;
            const uint32_t gpr   = K >> 5u;
            const size_t   wr    = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset + row;
            const uint4*   w4    = reinterpret_cast<const uint4*>(w1.d_w + wr * wpr);
            const uint8_t* sw    = w1.d_s + wr * gpr;
            const float4*  x4    = reinterpret_cast<const float4*>(x_in);

            float acc = 0.0f;
            for (uint32_t i4 = l8; i4 < n4; i4 += 8u) {
                const uint4 vw = load_u4_l1_noalloc(w4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sw[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vw.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vw.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vw.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vw.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = m5_qwarp_reduce_sum(acc);
            if (l8 == 0u) {
                act_out[static_cast<size_t>(k) * w1.N + row] = m5_clamped_relu2(acc, clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Dedicated Ultra-Low-Register M==1 OCP MXFP4 Down-Proj Kernel:
 *   Warp (32 lanes/row, 4 rows/CTA), ZERO dedup launch, <=48 regs for 6+ CTAs/SM DRAM MLP!
 *   Exact same lane/reduction order as k_m5_moe_mxfp4_down_pdl -> strict Law-7 0-ULP!
 *   Grid = dim3((N + 3) / 4, top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_m5_moe_mxfp4_down_m1_pdl(
    M5MoeMxfp4Proj down,
    const float*   __restrict__ act_in,   /* [top_k, K] */
    const int32_t* __restrict__ top_ids,  /* [top_k] */
    float*         __restrict__ down_out, /* [top_k, N] */
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t k    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (k < top_k && row < down.N && (down.K & 31u) == 0u) {
        const int32_t eid = top_ids[k];
        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
            const uint32_t loc_e = static_cast<uint32_t>(eid) - ep_start;
            const uint32_t K     = down.K;
            const uint32_t n4    = K >> 5u;
            const uint32_t wpr   = K >> 3u;
            const uint32_t gpr   = K >> 5u;
            const size_t   dr    = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset + row;
            const uint4*   wd4   = reinterpret_cast<const uint4*>(down.d_w + dr * wpr);
            const uint8_t* sd    = down.d_s + dr * gpr;
            const float4*  x4    = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(k) * K);

            float acc = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 vd = load_u4_l1_noalloc(wd4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sd[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vd.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vd.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vd.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vd.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0u) {
                down_out[static_cast<size_t>(k) * down.N + row] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native Roofline Non-Gated 2-Matrix OCP MXFP4 (w1 -> clamped_relu2) MoE for M=2..16 (Law-7 0-ULP!).
 *   Quarter-warp (8 lanes/row, 16 rows/CTA) keeps 100% coalesced 128B cache-line loads at K=768 (24 groups)
 *   & K=1536 (48 groups), 0 spills across all 4 Blackwell arches, streaming LDG.128.EF!
 *   Grid = dim3((N + 15) / 16, max_u), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_mxfp4_w1_relu2_pdl(
    M5MoeMxfp4Proj w1,
    const float*    __restrict__ x_in,    /* [M, K] */
    const int32_t*  __restrict__ u_exp,   /* [max_u] */
    const uint32_t* __restrict__ u_cnt,   /* [max_u] */
    const uint32_t* __restrict__ u_slots, /* [max_u, 8] */
    const uint32_t* __restrict__ num_u,   /* [1] */
    float*          __restrict__ act_out, /* [M * top_k, N] */
    uint32_t top_k, float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const uint32_t u   = blockIdx.y;
    const uint32_t qw  = threadIdx.x >> 3u; /* 0..15 quarter-warp */
    const uint32_t l8  = threadIdx.x & 7u;  /* 0..7 lane in quarter-warp */
    const uint32_t row = blockIdx.x * 16u + qw;

    if (u < num_u[0] && w1.N > 0u && (w1.K & 31u) == 0u) {
        const uint32_t safe_row = (row < w1.N) ? row : (w1.N - 1u);
        const uint32_t loc_e    = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c        = u_cnt[u];
        const uint32_t K        = w1.K;
        const uint32_t n4       = K >> 5u;
        const uint32_t wpr      = K >> 3u;
        const uint32_t gpr      = K >> 5u;

        const size_t wr = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset + safe_row;
        const uint4*   w4 = reinterpret_cast<const uint4*>(w1.d_w + wr * wpr);
        const uint8_t* sw = w1.d_s + wr * gpr;

        if (c == 1u) {
            const uint32_t sl  = u_slots[u * 8u];
            const uint32_t tok = sl / top_k;
            const float4*  x4  = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(tok) * K);
            float acc = 0.0f;
            for (uint32_t i4 = l8; i4 < n4; i4 += 8u) {
                const uint4 vw = load_u4_l1_noalloc(w4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sw[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vw.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vw.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vw.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vw.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = m5_qwarp_reduce_sum(acc);
            if (l8 == 0u && row < w1.N) {
                act_out[static_cast<size_t>(sl) * w1.N + row] = m5_clamped_relu2(acc, clamp_scale, inv_clamp_scale);
            }
        } else {
            for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
                const uint32_t pc  = (c - p0 < 4u) ? (c - p0) : 4u;
                const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
                const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
                const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
                const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
                const float4* x4_0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
                const float4* x4_1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);
                const float4* x4_2 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl2 / top_k) * K);
                const float4* x4_3 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl3 / top_k) * K);

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t i4 = l8; i4 < n4; i4 += 8u) {
                    const uint4 vw = load_u4_l1_noalloc(w4, i4);
                    const float sc = decode_ue8m0_f32(__ldg(&sw[i4]));
                    #pragma unroll 1
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? vw.x : ((q == 1u) ? vw.y : ((q == 2u) ? vw.z : vw.w));
                        const float2 f01 = m5_cvt_e2m1x2_f32x2( wd         & 0xFFu);
                        const float2 f23 = m5_cvt_e2m1x2_f32x2((wd >>  8u) & 0xFFu);
                        const float2 f45 = m5_cvt_e2m1x2_f32x2((wd >> 16u) & 0xFFu);
                        const float2 f67 = m5_cvt_e2m1x2_f32x2((wd >> 24u) & 0xFFu);
                        const float f0 = f01.x, f1 = f01.y, f2 = f23.x, f3 = f23.y;
                        const float f4 = f45.x, f5 = f45.y, f6 = f67.x, f7 = f67.y;
                        const uint32_t xo = (i4 << 3u) + (q << 1u);
                        a0 += m5_dot_fp4_pre8(f0, f1, f2, f3, f4, f5, f6, f7, __ldg(&x4_0[xo]), __ldg(&x4_0[xo + 1u]), sc);
                        if (pc > 1u) a1 += m5_dot_fp4_pre8(f0, f1, f2, f3, f4, f5, f6, f7, __ldg(&x4_1[xo]), __ldg(&x4_1[xo + 1u]), sc);
                        if (pc > 2u) a2 += m5_dot_fp4_pre8(f0, f1, f2, f3, f4, f5, f6, f7, __ldg(&x4_2[xo]), __ldg(&x4_2[xo + 1u]), sc);
                        if (pc > 3u) a3 += m5_dot_fp4_pre8(f0, f1, f2, f3, f4, f5, f6, f7, __ldg(&x4_3[xo]), __ldg(&x4_3[xo + 1u]), sc);
                    }
                }
                a0 = m5_qwarp_reduce_sum(a0); a1 = m5_qwarp_reduce_sum(a1);
                a2 = m5_qwarp_reduce_sum(a2); a3 = m5_qwarp_reduce_sum(a3);
                if (l8 == 0u && row < w1.N) {
                    act_out[static_cast<size_t>(sl0) * w1.N + row] = m5_clamped_relu2(a0, clamp_scale, inv_clamp_scale);
                    if (pc > 1u) act_out[static_cast<size_t>(sl1) * w1.N + row] = m5_clamped_relu2(a1, clamp_scale, inv_clamp_scale);
                    if (pc > 2u) act_out[static_cast<size_t>(sl2) * w1.N + row] = m5_clamped_relu2(a2, clamp_scale, inv_clamp_scale);
                    if (pc > 3u) act_out[static_cast<size_t>(sl3) * w1.N + row] = m5_clamped_relu2(a3, clamp_scale, inv_clamp_scale);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) Non-Gated MXFP4 w1 + clamped_relu2 Prefill!
 *   BM=64, BN=64, BK=64, Block=256, 18.4 KiB SMEM (2x occupancy vs gated GU!), 0 spills! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_mxfp4_tc_w1_relu2_pdl(
    M5MoeMxfp4Proj w1,
    const float*    __restrict__ x_in,       /* [M, K] */
    const int32_t*  __restrict__ sorted_tok, /* [total] */
    const int32_t*  __restrict__ tile_exp,   /* [max_tiles] */
    const uint32_t* __restrict__ tile_m0,    /* [max_tiles] */
    const uint32_t* __restrict__ tile_mc,    /* [max_tiles] */
    const uint32_t* __restrict__ num_tiles,  /* [1] */
    float*          __restrict__ act_sorted, /* [total, N] */
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_B[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_tok[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < w1.N && (w1.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = w1.K;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        if (tid < kM5TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t wr0    = (warp >> 1u) * 16u;
        const uint32_t wn0    = (warp & 1u) * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        const size_t e_base = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0 && (k0 + c2 + 1u) < K) {
                    const float2 f2 = *reinterpret_cast<const float2*>(
                        x_in + static_cast<size_t>(tok) * K + k0 + c2);
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);
            }

            if (tid < 128u) {
                const uint32_t r  = tid >> 1u;
                const uint32_t g2 = tid & 1u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g2 << 5u);
                uint16_t* dst = &s_B[r][g2 << 5u];
                if (gn < w1.N && gk < K) {
                    const size_t row_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(w1.d_w + row_abs * wpr);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 5u);
                    const float sc = decode_ue8m0_f32(__ldg(&w1.d_s[row_abs * gpr + (gk >> 5u)]));
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? v.x : ((q == 1u) ? v.y : ((q == 2u) ? v.z : v.w));
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 0u]) = m5_e2m1x2_scale_bf16x2( wd         & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 2u]) = m5_e2m1x2_scale_bf16x2((wd >>  8u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 4u]) = m5_e2m1x2_scale_bf16x2((wd >> 16u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 6u]) = m5_e2m1x2_scale_bf16x2((wd >> 24u) & 0xFFu, sc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 16u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    m5_ldmatrix_x2(rb, &s_B[wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t col1 = col0 + 1u;
            if (r0 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r0) * w1.N;
                if (col0 < w1.N) dr[col0] = m5_clamped_relu2(c0[ns], clamp_scale, inv_clamp_scale);
                if (col1 < w1.N) dr[col1] = m5_clamped_relu2(c1[ns], clamp_scale, inv_clamp_scale);
            }
            if (r1 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r1) * w1.N;
                if (col0 < w1.N) dr[col0] = m5_clamped_relu2(c2[ns], clamp_scale, inv_clamp_scale);
                if (col1 < w1.N) dr[col1] = m5_clamped_relu2(c3[ns], clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native 3D Non-Gated BF16 w1 + clamped_relu2 MoE for M=1..16 (Law-7 0-ULP, odd K/N safe!). */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_bf16_w1_relu2_pdl(
    M5MoeBf16Proj w1,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ num_u,
    float*          __restrict__ act_out,
    uint32_t top_k, float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < w1.N) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = w1.K;
        const size_t wr = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset + row;
        const __nv_bfloat16* wg = w1.d_w + wr * K;

        for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
            const uint32_t pc  = (c - p0 < 4u) ? (c - p0) : 4u;
            const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
            const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
            const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
            const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
            const float* x0 = x_in + static_cast<size_t>(sl0 / top_k) * K;
            const float* x1 = x_in + static_cast<size_t>(sl1 / top_k) * K;
            const float* x2 = x_in + static_cast<size_t>(sl2 / top_k) * K;
            const float* x3 = x_in + static_cast<size_t>(sl3 / top_k) * K;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float g = bf16_to_f32_exact(__ldg(&wg[k]));
                a0 = fmaf(g, __ldg(&x0[k]), a0);
                if (pc > 1u) a1 = fmaf(g, __ldg(&x1[k]), a1);
                if (pc > 2u) a2 = fmaf(g, __ldg(&x2[k]), a2);
                if (pc > 3u) a3 = fmaf(g, __ldg(&x3[k]), a3);
            }
            a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
            a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl0) * w1.N + row] = m5_clamped_relu2(a0, clamp_scale, inv_clamp_scale);
                if (pc > 1u) act_out[static_cast<size_t>(sl1) * w1.N + row] = m5_clamped_relu2(a1, clamp_scale, inv_clamp_scale);
                if (pc > 2u) act_out[static_cast<size_t>(sl2) * w1.N + row] = m5_clamped_relu2(a2, clamp_scale, inv_clamp_scale);
                if (pc > 3u) act_out[static_cast<size_t>(sl3) * w1.N + row] = m5_clamped_relu2(a3, clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core Non-Gated BF16 w1 + clamped_relu2 Prefill! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_bf16_tc_w1_relu2_pdl(
    M5MoeBf16Proj w1,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ sorted_tok,
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ act_sorted,
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_B[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_tok[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < w1.N) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = w1.K;

        if (tid < kM5TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t wr0    = (warp >> 1u) * 16u;
        const uint32_t wn0    = (warp & 1u) * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        const size_t e_base = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0) {
                    const float* xr = x_in + static_cast<size_t>(tok) * K;
                    if (k0 + c2 + 0u < K) v0 = xr[k0 + c2 + 0u];
                    if (k0 + c2 + 1u < K) v1 = xr[k0 + c2 + 1u];
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);

                const uint32_t gn = n0 + r;
                uint16_t b0 = 0u, b1 = 0u;
                if (gn < w1.N) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(w1.d_w + (e_base + gn) * K);
                    if (k0 + c2 + 0u < K) b0 = __ldg(&bp[k0 + c2 + 0u]);
                    if (k0 + c2 + 1u < K) b1 = __ldg(&bp[k0 + c2 + 1u]);
                }
                s_B[r][c2 + 0u] = b0; s_B[r][c2 + 1u] = b1;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    m5_ldmatrix_x2(rb, &s_B[wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t col1 = col0 + 1u;
            if (r0 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r0) * w1.N;
                if (col0 < w1.N) dr[col0] = m5_clamped_relu2(c0[ns], clamp_scale, inv_clamp_scale);
                if (col1 < w1.N) dr[col1] = m5_clamped_relu2(c1[ns], clamp_scale, inv_clamp_scale);
            }
            if (r1 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r1) * w1.N;
                if (col0 < w1.N) dr[col0] = m5_clamped_relu2(c2[ns], clamp_scale, inv_clamp_scale);
                if (col1 < w1.N) dr[col1] = m5_clamped_relu2(c3[ns], clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 5: Utility & MTP-3 Helper Kernels (all strict single-exit PDL, 0 spills)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_m5_add_inplace_pdl(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) dst[i] += src[i];
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_swiglu_pdl(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = silu_f32(gate[i]) * up[i];
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_clamped_relu2_pdl(
    const float* __restrict__ in,
    float*       __restrict__ out,
    size_t n, float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = m5_clamped_relu2(in[i], clamp_scale, inv_clamp_scale);
    BE_PDL_TAIL();
}

/* Exact Row-Wise LayerNorm (mean + variance + weight + bias, supports odd D & any eps).
 * Grid = M, Block = 256. 0 spills, strict single-exit PDL, Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_m5_layernorm_rows_pdl(
    const float* __restrict__ x,
    const float* __restrict__ w, /* nullable */
    const float* __restrict__ b, /* nullable */
    float*       __restrict__ y,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float*       yr = y + static_cast<size_t>(m) * D;
        float sm = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) sm += xr[d];
        const float wm = warp_reduce_sum(sm);
        if (lane == 0u) s_wsum[warp] = wm;
        __syncthreads();
        const float mean = (((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                            ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]))) / static_cast<float>(D);
        __syncthreads();

        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float diff = xr[d] - mean;
            sq = fmaf(diff, diff, sq);
        }
        const float wv = warp_reduce_sum(sq);
        if (lane == 0u) s_wsum[warp] = wv;
        __syncthreads();
        const float var = (((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                           ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]))) / static_cast<float>(D);
        const float inv_std = rsqrtf(var + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = w ? __ldg(&w[d]) : 1.0f;
            const float nb = b ? __ldg(&b[d]) : 0.0f;
            yr[d] = fmaf((xr[d] - mean) * inv_std, nw, nb);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_rmsnorm_rows_pdl(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float*       __restrict__ y,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float*       yr = y + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = xr[d];
            sq = fmaf(v, v, sq);
        }
        const float ws = warp_reduce_sum(sq);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                          ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
        const float inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = w ? __ldg(&w[d]) : 1.0f;
            yr[d] = xr[d] * inv_rms * nw;
        }
    }
    BE_PDL_TAIL();
}

/* Fused MTP-3 Input Norm & Concat: out[m, 0..D-1] = RMSNorm(emb, enorm), out[m, D..2D-1] = RMSNorm(h, hnorm).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_m5_concat_eh_norm_pdl(
    const float* __restrict__ emb,    /* [M, D] */
    const float* __restrict__ h_prev, /* [M, D] */
    const float* __restrict__ enorm,  /* [D] nullable */
    const float* __restrict__ hnorm,  /* [D] nullable */
    float*       __restrict__ out_2d, /* [M, 2*D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_we[8];
    __shared__ float s_wh[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u) {
        const float* er = emb    + static_cast<size_t>(m) * D;
        const float* hr = h_prev + static_cast<size_t>(m) * D;
        float*       dr = out_2d + static_cast<size_t>(m) * (2u * D);
        float sq_e = 0.0f, sq_h = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float ev = er[d], hv = hr[d];
            sq_e = fmaf(ev, ev, sq_e);
            sq_h = fmaf(hv, hv, sq_h);
        }
        const float rwe = warp_reduce_sum(sq_e);
        const float rwh = warp_reduce_sum(sq_h);
        if (lane == 0u) { s_we[warp] = rwe; s_wh[warp] = rwh; }
        __syncthreads();
        const float te = ((s_we[0] + s_we[1]) + (s_we[2] + s_we[3])) + ((s_we[4] + s_we[5]) + (s_we[6] + s_we[7]));
        const float th = ((s_wh[0] + s_wh[1]) + (s_wh[2] + s_wh[3])) + ((s_wh[4] + s_wh[5]) + (s_wh[6] + s_wh[7]));
        const float inv_e = rsqrtf(te / static_cast<float>(D) + eps);
        const float inv_h = rsqrtf(th / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float ew = enorm ? __ldg(&enorm[d]) : 1.0f;
            const float hw = hnorm ? __ldg(&hnorm[d]) : 1.0f;
            dr[d]     = er[d] * inv_e * ew;
            dr[D + d] = hr[d] * inv_h * hw;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_embed_mxfp8_pdl(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ ue8m0_scales,
    const int32_t* __restrict__ ids,
    float*         __restrict__ out,
    uint32_t M, uint32_t H, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (m < M && c < H) {
        const size_t tok = static_cast<size_t>(ids[m]);
        const uint32_t gpr = H >> 5u;
        const float sc = decode_ue8m0_f32(__ldg(&ue8m0_scales[tok * gpr + (c >> 5u)]));
        const float v  = fp8_e4m3_to_f32(__ldg(&w_fp8[tok * H + c]));
        out[static_cast<size_t>(m) * H + c] = v * sc * scale;
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_slice_cols_pdl(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    uint32_t M, uint32_t full_K, uint32_t col_off, uint32_t loc_K)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (m < M && c < loc_K) {
        dst[static_cast<size_t>(m) * loc_K + c] = src[static_cast<size_t>(m) * full_K + col_off + c];
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * Host-Side Launch Wrappers & Scratch Manager for Latent MoE (MXFP4 & BF16)
 * ============================================================================ */

struct M5MoeScratch {
    int32_t*  d_top_ids    = nullptr; /* [M, top_k] */
    float*    d_top_w      = nullptr; /* [M, top_k] */
    int32_t*  d_u_exp      = nullptr; /* [256] */
    uint32_t* d_u_cnt      = nullptr; /* [256] */
    uint32_t* d_u_slots    = nullptr; /* [256 * 8] */
    uint32_t* d_num_u      = nullptr; /* [1] */
    float*    d_act        = nullptr; /* [M * top_k, I_loc] */
    float*    d_down_slots = nullptr; /* [M * top_k, L_out] (M <= 16) */

    /* Prefill (M >= 17) zero-sync grouped TC scratch */
    int32_t*  d_sorted_tok  = nullptr; /* [M * top_k] */
    int32_t*  d_sorted_slot = nullptr; /* [M * top_k] */
    int32_t*  d_tile_exp    = nullptr; /* [max_tiles] */
    uint32_t* d_tile_m0     = nullptr; /* [max_tiles] */
    uint32_t* d_tile_mc     = nullptr; /* [max_tiles] */
    uint32_t* d_num_tiles   = nullptr; /* [1] */

    size_t cap_mk    = 0u;
    size_t cap_act   = 0u;
    size_t cap_down  = 0u;
    size_t cap_tiles = 0u;

    bool ensure(uint32_t M, uint32_t top_k, uint32_t I_loc, uint32_t L_out, uint32_t E_loc) {
        const size_t n_mk = static_cast<size_t>(M) * top_k;
        if (!d_u_exp) {
            if (cudaMalloc(&d_u_exp,     256ULL * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_u_cnt,     256ULL * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_u_slots,   256ULL * 8ULL * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_num_u,     sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_num_tiles, sizeof(uint32_t)) != cudaSuccess) {
                free_all();
                return false;
            }
        }
        if (n_mk > cap_mk) {
            if (d_top_ids)     cudaFree(d_top_ids);
            if (d_top_w)       cudaFree(d_top_w);
            if (d_sorted_tok)  cudaFree(d_sorted_tok);
            if (d_sorted_slot) cudaFree(d_sorted_slot);
            if (cudaMalloc(&d_top_ids,     n_mk * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_top_w,       n_mk * sizeof(float))   != cudaSuccess ||
                cudaMalloc(&d_sorted_tok,  n_mk * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_sorted_slot, n_mk * sizeof(int32_t)) != cudaSuccess) {
                free_all();
                return false;
            }
            cap_mk = n_mk;
        }
        const size_t need_act = n_mk * I_loc;
        if (need_act > cap_act) {
            if (d_act) cudaFree(d_act);
            if (cudaMalloc(&d_act, need_act * sizeof(float)) != cudaSuccess) { free_all(); return false; }
            cap_act = need_act;
        }
        const size_t need_down = n_mk * L_out;
        if (need_down > cap_down) {
            if (d_down_slots) cudaFree(d_down_slots);
            if (cudaMalloc(&d_down_slots, need_down * sizeof(float)) != cudaSuccess) { free_all(); return false; }
            cap_down = need_down;
        }
        if (M > 16u) {
            const size_t need_tiles = static_cast<size_t>(E_loc) + (n_mk / kM5TcBM) + 16u;
            if (need_tiles > cap_tiles) {
                if (d_tile_exp) cudaFree(d_tile_exp);
                if (d_tile_m0)  cudaFree(d_tile_m0);
                if (d_tile_mc)  cudaFree(d_tile_mc);
                if (cudaMalloc(&d_tile_exp, need_tiles * sizeof(int32_t))  != cudaSuccess ||
                    cudaMalloc(&d_tile_m0,  need_tiles * sizeof(uint32_t)) != cudaSuccess ||
                    cudaMalloc(&d_tile_mc,  need_tiles * sizeof(uint32_t)) != cudaSuccess) {
                    free_all();
                    return false;
                }
                cap_tiles = need_tiles;
            }
        }
        return true;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_top_ids); cf(d_top_w); cf(d_u_exp); cf(d_u_cnt); cf(d_u_slots); cf(d_num_u);
        cf(d_act); cf(d_down_slots);
        cf(d_sorted_tok); cf(d_sorted_slot); cf(d_tile_exp); cf(d_tile_m0); cf(d_tile_mc); cf(d_num_tiles);
        cap_mk = cap_act = cap_down = cap_tiles = 0u;
    }
};

/* Unified MXFP4 3D MoE Forward: M=1..16 (Law-7 0-ULP Cooperative) + M>=17 (Grouped BF16 TC Prefill). */
static inline cudaError_t launch_m5_moe_mxfp4_forward(
    const M5MoeMxfp4Proj& gate,
    const M5MoeMxfp4Proj& up,
    const M5MoeMxfp4Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, gate.N, down.N, E_loc)) return cudaErrorInvalidValue;

    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, 0u);
        if (err != cudaSuccess) return err;
        ++launches;
    }

    if (M <= 16u && (M * top_k) <= 256u) {
        const uint32_t max_u = M * top_k;
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_dedup_m16_pdl,
            sc.d_top_ids, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, M, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((gate.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_gu_swiglu_pdl,
            gate, up, d_x_in, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_act, top_k);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_down_pdl,
            down, sc.d_act, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((gate.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_gu_pdl,
            gate, up, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_down_pdl,
            down, sc.d_act, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    }

    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

/* Unified BF16 3D MoE Forward: M=1..16 (Law-7 0-ULP Cooperative) + M>=17 (Grouped BF16 TC Prefill). */
static inline cudaError_t launch_m5_moe_bf16_forward(
    const M5MoeBf16Proj& gate,
    const M5MoeBf16Proj& up,
    const M5MoeBf16Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, gate.N, down.N, E_loc)) return cudaErrorInvalidValue;

    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, 0u);
        if (err != cudaSuccess) return err;
        ++launches;
    }

    if (M <= 16u && (M * top_k) <= 256u) {
        const uint32_t max_u = M * top_k;
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_dedup_m16_pdl,
            sc.d_top_ids, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, M, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((gate.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_bf16_gu_swiglu_pdl,
            gate, up, d_x_in, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_act, top_k);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_bf16_down_pdl,
            down, sc.d_act, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((gate.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_bf16_tc_gu_pdl,
            gate, up, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_bf16_tc_down_pdl,
            down, sc.d_act, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    }

    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

/* Unified Non-Gated 2-Matrix MXFP4 (`w1 -> clamped_relu2 -> w2`) MoE Forward:
 *   M=1..16 (Law-7 0-ULP Half-Warp Cooperative) + M>=17 (Grouped BF16 TC Prefill). */
static inline cudaError_t launch_m5_moe_mxfp4_relu2_forward(
    const M5MoeMxfp4Proj& w1,
    const M5MoeMxfp4Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    float clamp_scale, uint32_t bias_on_logits,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? w1.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, w1.N, down.N, E_loc)) return cudaErrorInvalidValue;

    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, bias_on_logits);
        if (err != cudaSuccess) return err;
        ++launches;
    }

    if (M == 1u && top_k <= 256u) {
        /* Ultra-low-register M==1 direct path: skips dedup launch, <=48 regs -> maximum DRAM MLP!
         * Strictly Law-7 0-ULP identical to M=2..16 quarter-warp + warp path! */
        err = m5_pdl_launch(stream, dim3((w1.N + 15u) >> 4u, top_k), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_w1_relu2_m1_pdl,
            w1, d_x_in, sc.d_top_ids, sc.d_act, top_k, ep_start, eff_end, clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, top_k), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_down_m1_pdl,
            down, sc.d_act, sc.d_top_ids, sc.d_down_slots, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, 1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, 1u, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 3u;
    } else if (M <= 16u && (M * top_k) <= 256u) {
        const uint32_t max_u = M * top_k;
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_dedup_m16_pdl,
            sc.d_top_ids, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, M, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((w1.N + 15u) >> 4u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_w1_relu2_pdl,
            w1, d_x_in, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_act, top_k, clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_down_pdl,
            down, sc.d_act, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((w1.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_w1_relu2_pdl,
            w1, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act,
            clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_down_pdl,
            down, sc.d_act, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    }

    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

/* Unified Non-Gated 2-Matrix BF16 (`w1 -> clamped_relu2 -> w2`) MoE Forward. */
static inline cudaError_t launch_m5_moe_bf16_relu2_forward(
    const M5MoeBf16Proj& w1,
    const M5MoeBf16Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    float clamp_scale, uint32_t bias_on_logits,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? w1.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, w1.N, down.N, E_loc)) return cudaErrorInvalidValue;

    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, bias_on_logits);
        if (err != cudaSuccess) return err;
        ++launches;
    }

    if (M <= 16u && (M * top_k) <= 256u) {
        const uint32_t max_u = M * top_k;
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_dedup_m16_pdl,
            sc.d_top_ids, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, M, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((w1.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_bf16_w1_relu2_pdl,
            w1, d_x_in, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_act, top_k, clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_bf16_down_pdl,
            down, sc.d_act, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((w1.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_bf16_tc_w1_relu2_pdl,
            w1, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act,
            clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_bf16_tc_down_pdl,
            down, sc.d_act, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    }

    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

} // namespace bloodengine::spark::mistral5
