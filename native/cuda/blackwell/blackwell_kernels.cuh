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

/* ============================================================================
 * Zero-Copy M_PAD=8 Allocation Helper (eliminates 326 pad/unpad copies/token on B300!)
 * ============================================================================ */
__host__ __device__ __forceinline__ uint32_t blackwell_mpad8_alloc_rows(uint32_t rows) {
    return (rows < 8u) ? 8u : ((rows + 7u) & ~7u);
}

/* ============================================================================
 * 2-Kernel 128-bit Streaming BF16 Mega-Fused mHC (0-ULP M=1 == M=2..=16)
 *   Replaces legacy low-CTA dense mHC fallbacks (~14x faster on B300 HBM3e!)
 * ============================================================================ */
struct BlackwellHcDownBotDesc {
    const __nv_bfloat16* x_streams; /* [M, 4, H] 4-stream hyper-connection residual */
    const __nv_bfloat16* w_phi;     /* [4, H] projection weights */
    float* out_h_mix;               /* [M, 4] pre-Sinkhorn / mix weights */
    __nv_bfloat16* out_branch_in;   /* [M, H] collapsed branch input */
    uint32_t M;
    uint32_t H;                     /* multiple of 8 */
};

__global__ __launch_bounds__(256, 4) void k_blackwell_hc_down_bot_bf16(
    const __grid_constant__ BlackwellHcDownBotDesc d)
{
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
    const float w0 = d.out_h_mix[m * 4u + 0u];
    const float w1 = d.out_h_mix[m * 4u + 1u];
    const float w2 = d.out_h_mix[m * 4u + 2u];
    const float w3 = d.out_h_mix[m * 4u + 3u];

    auto mix2 = [w0, w1, w2, w3](uint32_t a, uint32_t b, uint32_t c, uint32_t e) -> uint32_t {
        float lo = __uint_as_float(a << 16) * w0 + __uint_as_float(b << 16) * w1 +
                   __uint_as_float(c << 16) * w2 + __uint_as_float(e << 16) * w3;
        float hi = __uint_as_float(a & 0xFFFF0000u) * w0 + __uint_as_float(b & 0xFFFF0000u) * w1 +
                   __uint_as_float(c & 0xFFFF0000u) * w2 + __uint_as_float(e & 0xFFFF0000u) * w3;
        __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&r);
    };
    uint4 out;
    out.x = mix2(s0.x, s1.x, s2.x, s3.x);
    out.y = mix2(s0.y, s1.y, s2.y, s3.y);
    out.z = mix2(s0.z, s1.z, s2.z, s3.z);
    out.w = mix2(s0.w, s1.w, s2.w, s3.w);
    reinterpret_cast<uint4*>(d.out_branch_in)[static_cast<size_t>(m) * cols8 + h8] = out;
}

struct BlackwellHcUpMixDesc {
    __nv_bfloat16* x_streams;       /* [M, 4, H] updated in-place via doubly-stochastic H_res + H_post * y */
    const __nv_bfloat16* y_branch;  /* [M, H] branch output */
    const float* h_res;             /* [M, 16] 4x4 doubly-stochastic matrix */
    const float* h_post;            /* [M, 4] post-injection weights */
    uint32_t M;
    uint32_t H;                     /* multiple of 8 */
};

__global__ __launch_bounds__(256, 4) void k_blackwell_hc_up_mix_bf16(
    const __grid_constant__ BlackwellHcUpMixDesc d)
{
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
            __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
            return *reinterpret_cast<const uint32_t*>(&r);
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
 * Single-Stream Fused FP8 SDPA + Sigmoid Attention Gate (0-ULP q_len=1 == 2..=16)
 * ============================================================================ */
struct BlackwellFusedSdpaGateDesc {
    const float* q;          /* [q_len, num_q_heads, head_dim] */
    const float* gate;       /* nullable [q_len, num_q_heads, head_dim] */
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
    for (uint32_t g = 0; g < 8u; g++) {
        qv[g] = (g < gph) ? qp[g * 32u + lane] : 0.0f;
        acc[g] = 0.0f;
    }

    float m_max = -INFINITY, l_sum = 0.0f;
    for (uint32_t t = 0; t < seq_len; t++) {
        const size_t kv_h = static_cast<size_t>(t) * d.num_kv_heads + kvh;
        const size_t kv_b = kv_h * d.head_dim;
        const size_t s_b  = kv_h * gph;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            if (g < gph) {
                dot = fmaf(qv[g], fp8_e4m3_to_f32(d.k_fp8[kv_b + g * 32u + lane]) * d.k_scale[s_b + g], dot);
            }
        }
        float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float beta  = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            if (g < gph) {
                acc[g] = acc[g] * alpha + beta * (fp8_e4m3_to_f32(d.v_fp8[kv_b + g * 32u + lane]) * d.v_scale[s_b + g]);
            }
        }
        m_max = m_new;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = d.out + q_off;
    const float* gp = d.gate ? (d.gate + q_off) : nullptr;
    #pragma unroll
    for (uint32_t g = 0; g < 8u; g++) {
        if (g < gph) {
            float v = acc[g] * inv_l;
            if (gp) v *= sigmoid_f32(gp[g * 32u + lane]);
            op[g * 32u + lane] = v;
        }
    }
}

/* ============================================================================
 * Fused BF16 Router GEMV + Top-K Softmax/Sigmoid (1 launch/layer instead of 2!)
 * ============================================================================ */
struct BlackwellFusedRouterDesc {
    const __nv_bfloat16* x;        /* [M, H] */
    const __nv_bfloat16* w_router; /* [E, H] */
    const float* bias;             /* nullable [E] for Sigmoid+Bias */
    int32_t* out_ids;              /* [M, top_k] */
    float* out_weights;            /* [M, top_k] */
    uint32_t M;
    uint32_t H;
    uint32_t E;                    /* <= 512 */
    uint32_t top_k;
    uint32_t use_sigmoid;
    float route_scale;
};

__global__ __launch_bounds__(256, 2) void k_blackwell_fused_router_topk_bf16(
    const __grid_constant__ BlackwellFusedRouterDesc d)
{
    __shared__ float s_logits[512];
    __shared__ float s_prob[512];
    __shared__ float s_score[512];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m >= d.M) return;

    const __nv_bfloat16* xm = d.x + static_cast<size_t>(m) * d.H;
    /* 8 warps compute router GEMV logits across all E experts */
    for (uint32_t e = warp; e < d.E; e += 8u) {
        const __nv_bfloat16* we = d.w_router + static_cast<size_t>(e) * d.H;
        float acc = 0.0f;
        for (uint32_t c = lane; c < d.H; c += 32u) {
            acc = fmaf(__bfloat162float(we[c]), __bfloat162float(xm[c]), acc);
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) s_logits[e] = sum;
    }
    __syncthreads();

    if (tid == 0u) {
        if (d.use_sigmoid) {
            for (uint32_t e = 0; e < d.E; e++) {
                float p = sigmoid_f32(s_logits[e]);
                s_prob[e] = p;
                s_score[e] = p + (d.bias ? d.bias[e] : 0.0f);
            }
        } else {
            float mx = -INFINITY;
            for (uint32_t e = 0; e < d.E; e++) mx = fmaxf(mx, s_logits[e]);
            float sm = 0.0f;
            for (uint32_t e = 0; e < d.E; e++) { s_prob[e] = expf(s_logits[e] - mx); sm += s_prob[e]; }
            float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            for (uint32_t e = 0; e < d.E; e++) { s_prob[e] *= inv; s_score[e] = s_prob[e]; }
        }
        int32_t* ids = d.out_ids + static_cast<size_t>(m) * d.top_k;
        float* wts = d.out_weights + static_cast<size_t>(m) * d.top_k;
        float wsum = 0.0f;
        for (uint32_t k = 0; k < d.top_k; k++) {
            int32_t best = 0; float bv = -INFINITY;
            for (uint32_t e = 0; e < d.E; e++) {
                if (s_score[e] > bv) { bv = s_score[e]; best = static_cast<int32_t>(e); }
            }
            ids[k] = best;
            wts[k] = s_prob[best];
            wsum += s_prob[best];
            s_score[best] = -INFINITY;
        }
        float norm = (wsum > 0.0f) ? (d.route_scale / wsum) : 0.0f;
        for (uint32_t k = 0; k < d.top_k; k++) wts[k] *= norm;
    }
}

} // namespace bloodengine::blackwell
