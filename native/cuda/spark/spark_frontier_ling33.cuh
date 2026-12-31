/*
 * spark_frontier_ling33.cuh — Native GB10 Runtime (`Ling33Runtime`) for Ling-3.3-Flash
 *                             (`bailing_moe_v3_vl`) across JANGT1.5, JANGHT3.0, JANG Affine,
 *                             BF16/FP8/NVFP4, and Native 3-Layer DSpark Speculative Drafter.
 *
 * Included directly inside spark_engine.cu after spark_frontier_common.cuh.
 *
 * Architecture Summary (100% grounded from Ling-3.3-Flash checkpoints on GB10):
 *   - Backbone: L=72, D=4096, V=157184, eps=1e-6, rope_theta=2e7
 *       * L0..3  : Dense MLP (I=10240, unclamped SwiGLU)
 *       * L4..71 : MoE 512E top-8 I=1280 (8G/4G group-limited sigmoid + expert_bias, scale=2.5)
 *                  + 1 shared expert I=1280.
 *                  SwiGLU limit: 0.0f on L0..63 (ACT_SWIGLU), 10.0f POST-SiLU on L64..71
 *                  (ACT_POSTSILU_CLAMP10) for BOTH routed AND shared experts!
 *       * 63 KDA layers ((L & 7) != 7): 64H x 128D, kda_lower_bound=-5.0f, K_conv=4
 *           - TP=1/2/4 head sharding (64/32/16 heads per rank)
 *           - M<=8: k_l33_kda_decode_vsplit (v_splits=4); M>8: k_l33_kda_chunked_wy16
 *       * 9 CSA-MLA layers ((L & 7) == 7 -> {7,15,23,31,39,47,55,63,71}):
 *           - 64H, q_lora=1536, kv_lora=512, qk_nope=128, qk_rope=64, v_dim=128, scale=1/sqrt(192)
 *           - Absorbed W_KC / W_VC dequantized to BF16 [H_loc, 128, 512] on load across all codecs
 *           - Head-wise scalar gate g_proj [64, 4096]
 *           - BailingCSAIndexer (32H x 128D, 4-tok softmax-APE block pooling, exact radix top-512
 *             for total_len >= 2052, dense causal for total_len < 2052)
 *       * Multi-GPU Sharding:
 *           - TP=2: H128-aligned MoE row/col sharding (640/rank) + KDA/MLA head sharding (32H/rank)
 *           - TP=4: EP=4 whole-expert MoE ownership (128E/rank, avoiding unaligned 320=1280/4)
 *                   + KDA/MLA head sharding (16H/rank)
 *           - Block-16 cyclic sharded lm_head (+ aligned DSpark markov_w2!) when ws > 1
 *   - Native DSpark Drafter:
 *       * Auto-discovers --draft-dir, <mpath>/dspark/dspark.safetensors, <mpath>/draft_model.safetensors,
 *         or <parent>/Ling-3.3-flash-dspark/draft_model.safetensors (dynamic dspark.* vs root prefix)
 *       * Captures pre-norm residual taps after layers {55, 63, 71}
 *       * 3 absorbed MLA + 128E top-4 MoE layers (JANGT/JANGH2/Affine/BF16), SWA-2048 circular ring
 *       * B=5 ([anchor, gMASK=156894 x4]), non-destructive bidirectional block SDPA
 *       * Sequential Markov + pre-norm ConfidenceHead walk with 0-ULP global argmax across TP=1/2/4
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_ling33.cuh"
#include "spark_frontier_common.cuh"

namespace bloodengine::spark::ling33_rt {

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::eng;
using namespace bloodengine::spark::ling33;
using namespace bloodengine::spark::moe3d;

/* ============================================================================
 * 1. Lightweight Zero-Spill Helper Kernels (KV_B Split, Slice, MXFP8 Embed,
 *    and 3D BF16 MoE for Unquantized BF16 DSpark / Backbone Checkpoints)
 * ============================================================================ */

static __global__ __launch_bounds__(64, 4)
void k_l33rt_split_kvb_bf16(
    const __nv_bfloat16* __restrict__ src,  /* [H_loc * 256, 512] */
    __nv_bfloat16*       __restrict__ w_kc, /* [H_loc, 128, 512] */
    __nv_bfloat16*       __restrict__ w_vc, /* [H_loc, 128, 512] */
    uint32_t H_loc)
{
    /* Each row is 512 BF16 = 64 uint4 (1024 bytes). Grid: dim3(H_loc, 256), Block: 64..256. */
    const uint32_t h   = blockIdx.x;
    const uint32_t row = blockIdx.y; /* 0..255 */
    if (h >= H_loc || row >= 256u) return;

    const size_t src_row = static_cast<size_t>(h) * 256ULL + row;
    const uint4* sp = reinterpret_cast<const uint4*>(src + src_row * kMlaKvLora);
    __nv_bfloat16* dst_base = (row < kMlaQkNope)
        ? (w_kc + (static_cast<size_t>(h) * kMlaQkNope + row) * kMlaKvLora)
        : (w_vc + (static_cast<size_t>(h) * kMlaVDim + (row - kMlaQkNope)) * kMlaKvLora);
    uint4* dp = reinterpret_cast<uint4*>(dst_base);

    for (uint32_t i = threadIdx.x; i < 64u; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

static __global__ __launch_bounds__(256, 4)
void k_l33rt_f16_to_bf16(
    const __half*  __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
}

static __global__ __launch_bounds__(256, 4)
void k_l33rt_slice_cols_f32(
    const float* __restrict__ src, /* [M, full_K] */
    float*       __restrict__ dst, /* [M, loc_K] */
    uint32_t M, uint32_t full_K, uint32_t col_off, uint32_t loc_K)
{
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && c < loc_K) {
        dst[static_cast<size_t>(m) * loc_K + c] = src[static_cast<size_t>(m) * full_K + col_off + c];
    }
}

static __global__ __launch_bounds__(256, 4)
void k_l33rt_embed_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ ue8m0_scales,
    const int32_t* __restrict__ ids,
    float*         __restrict__ out,
    uint32_t M, uint32_t H, float scale)
{
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c >= H) return;
    const size_t tok = static_cast<size_t>(ids[m]);
    const uint32_t gpr = H >> 5u;
    const float sc = ue8m0_to_f32(__ldg(&ue8m0_scales[tok * gpr + (c >> 5u)]));
    const float v  = fp8_e4m3_to_f32(__ldg(&w_fp8[tok * H + c]));
    out[static_cast<size_t>(m) * H + c] = v * sc * scale;
}

static __global__ __launch_bounds__(1, 1)
void k_l33rt_record_slot_tok(const int32_t* __restrict__ src, int32_t* __restrict__ dst, uint32_t slot) {
    dst[slot] = src[0];
}

/* Zero-Spill 3D BF16 MoE Gate + Up + Activation (for BF16 DSpark draft_model.safetensors & BF16 MoE).
 * Grid: dim3((I_loc + 3) / 4, M * top_k), Block: 128 (4 warps x 32 lanes). */
static __global__ __launch_bounds__(128, 4)
void k_l33rt_moe3d_bf16_gu_act(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const int32_t*       __restrict__ top_ids, /* [M, top_k] */
    const float*         __restrict__ x_in,    /* [M, K] */
    float*               __restrict__ act_out, /* [M, top_k, I_loc] */
    uint32_t M, uint32_t top_k, uint32_t E_loc,
    uint32_t I_loc, uint32_t K,
    uint32_t stride_n_g, uint32_t row_off_g,
    uint32_t stride_n_u, uint32_t row_off_u,
    uint32_t act_kind, float clamp_limit,
    uint32_t ep_start, uint32_t ep_end)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t ms   = blockIdx.y;
    if (row >= I_loc || ms >= M * top_k) return;

    const int32_t gid = top_ids[ms];
    if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
        if (lane == 0u) act_out[static_cast<size_t>(ms) * I_loc + row] = 0.0f;
        return;
    }
    const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
    if (local_e >= E_loc) {
        if (lane == 0u) act_out[static_cast<size_t>(ms) * I_loc + row] = 0.0f;
        return;
    }

    const uint32_t m = ms / top_k;
    const float* xr  = x_in + static_cast<size_t>(m) * K;
    const size_t er_g = static_cast<size_t>(local_e) * stride_n_g + row_off_g + row;
    const size_t er_u = static_cast<size_t>(local_e) * stride_n_u + row_off_u + row;
    const __nv_bfloat16* wg = w_gate + er_g * K;
    const __nv_bfloat16* wu = w_up   + er_u * K;

    float ag = 0.0f, au = 0.0f;
    const bool vec8 = ((K & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(wg) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(wu) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
    if (vec8) {
        const uint32_t k8 = K >> 3u;
        const uint4* wg4 = reinterpret_cast<const uint4*>(wg);
        const uint4* wu4 = reinterpret_cast<const uint4*>(wu);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 gv = __ldg(&wg4[i]);
            const uint4 uv = __ldg(&wu4[i]);
            const float4 x0 = x4[i * 2u + 0u];
            const float4 x1 = x4[i * 2u + 1u];

            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.z));
            const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.w));
            ag = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, fmaf(g1.x, x0.z, fmaf(g1.y, x0.w, ag))));
            ag = fmaf(g2.x, x1.x, fmaf(g2.y, x1.y, fmaf(g3.x, x1.z, fmaf(g3.y, x1.w, ag))));

            const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
            const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
            const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.z));
            const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.w));
            au = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, fmaf(u1.x, x0.z, fmaf(u1.y, x0.w, au))));
            au = fmaf(u2.x, x1.x, fmaf(u2.y, x1.y, fmaf(u3.x, x1.z, fmaf(u3.y, x1.w, au))));
        }
    } else {
        for (uint32_t c = lane; c < K; c += 32u) {
            const float xv = xr[c];
            ag = fmaf(__bfloat162float(__ldg(&wg[c])), xv, ag);
            au = fmaf(__bfloat162float(__ldg(&wu[c])), xv, au);
        }
    }
    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    if (lane == 0u) {
        act_out[static_cast<size_t>(ms) * I_loc + row] = moe3d_apply_act(ag, au, act_kind, clamp_limit);
    }
}

/* Zero-Spill 3D BF16 MoE Down + Weighted Combine.
 * Grid: dim3((H + 3) / 4, M), Block: 128 (4 warps x 32 lanes). */
static __global__ __launch_bounds__(128, 4)
void k_l33rt_moe3d_bf16_down_combine(
    const __nv_bfloat16* __restrict__ w_down,  /* [E_loc, H, I_loc] */
    const int32_t*       __restrict__ top_ids, /* [M, top_k] */
    const float*         __restrict__ top_w,   /* [M, top_k] */
    const float*         __restrict__ act_in,  /* [M, top_k, I_loc] */
    float*               __restrict__ y_out,   /* [M, H] */
    uint32_t M, uint32_t top_k, uint32_t E_loc,
    uint32_t H, uint32_t I_loc,
    uint32_t ep_start, uint32_t ep_end)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row >= H || m >= M) return;

    const size_t m_base = static_cast<size_t>(m) * top_k;
    const bool vec8 = ((I_loc & 7u) == 0u);
    float tot = 0.0f;

    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        const size_t  ms  = m_base + slot;
        const int32_t gid = top_ids[ms];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
        const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
        if (local_e >= E_loc) continue;

        const float* ar = act_in + ms * I_loc;
        const __nv_bfloat16* wd = w_down + (static_cast<size_t>(local_e) * H + row) * I_loc;
        float acc = 0.0f;
        if (vec8 && ((reinterpret_cast<uintptr_t>(wd) & 15ULL) == 0ULL) &&
                    ((reinterpret_cast<uintptr_t>(ar) & 15ULL) == 0ULL)) {
            const uint32_t k8 = I_loc >> 3u;
            const uint4* wd4 = reinterpret_cast<const uint4*>(wd);
            const float4* a4 = reinterpret_cast<const float4*>(ar);
            for (uint32_t i = lane; i < k8; i += 32u) {
                const uint4 dv = __ldg(&wd4[i]);
                const float4 x0 = a4[i * 2u + 0u];
                const float4 x1 = a4[i * 2u + 1u];
                const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
                const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
                const float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.z));
                const float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.w));
                acc = fmaf(d0.x, x0.x, fmaf(d0.y, x0.y, fmaf(d1.x, x0.z, fmaf(d1.y, x0.w, acc))));
                acc = fmaf(d2.x, x1.x, fmaf(d2.y, x1.y, fmaf(d3.x, x1.z, fmaf(d3.y, x1.w, acc))));
            }
        } else {
            for (uint32_t c = lane; c < I_loc; c += 32u) {
                acc = fmaf(__bfloat162float(__ldg(&wd[c])), ar[c], acc);
            }
        }
        const float dot = warp_reduce_sum(acc);
        if (lane == 0u) tot = fmaf(dot, top_w[ms], tot);
    }

    if (lane == 0u) {
        y_out[static_cast<size_t>(m) * H + row] = tot;
    }
}

/* ============================================================================
 * 2. Host Utility Helpers (FS, FP8 Cache Invalidation, KV_B Dequant, BF16 MoE)
 * ============================================================================ */

struct L33Bf16MoeProj {
    __nv_bfloat16* d_w = nullptr;
    uint32_t E = 0u, N = 0u, K = 0u;
    uint32_t row_offset = 0u, stride_n = 0u;

    uint32_t eff_stride_n() const { return (stride_n != 0u) ? stride_n : N; }
    void free_gpu() {
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        E = N = K = row_offset = stride_n = 0u;
    }
};

/* Compact zero-drift INT4-g32 decode shadow (used for 0-ULP-verified DSpark drafter
 * & opt-in BE_L33_DECODE_BITS=4 backbone KDA decode). */
struct L33Int4Linear {
    uint32_t*      d_w = nullptr; /* [N, K/8] */
    __nv_bfloat16* d_s = nullptr; /* [N, K/32] */
    uint32_t       N = 0u, K = 0u;

    bool valid() const { return d_w != nullptr && d_s != nullptr && N > 0u && K > 0u; }
    void free_gpu() {
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        if (d_s) { cudaFree(d_s); d_s = nullptr; }
        N = K = 0u;
    }
    bool build_from_matrix(const BeMatrix& m, cudaStream_t stream, uint64_t& tot_bytes) {
        free_gpu();
        if (m.d_bias != nullptr || m.d_signs != nullptr || m.N == 0u || (m.K & 63u) != 0u) return false;
        const bool is_bf16 = (m.kind == MAT_BF16);
        const bool is_aff8 = (m.kind == MAT_JANG_AFFINE && m.bits == 8u && m.gs == 64u);
        if (!is_bf16 && !is_aff8) return false;
        const size_t wb = static_cast<size_t>(m.N) * (m.K >> 3u) * sizeof(uint32_t);
        const size_t sb = static_cast<size_t>(m.N) * (m.K >> 5u) * sizeof(__nv_bfloat16);
        if (cudaMalloc(&d_w, wb) != cudaSuccess || cudaMalloc(&d_s, sb) != cudaSuccess) {
            free_gpu();
            return false;
        }
        const uint32_t total_g = m.N * (m.K >> 5u);
        const dim3 grid((total_g + 7u) >> 3u);
        if (is_bf16) {
            bloodengine::spark::ling33::k_l33_build_i4_g32_from_bf16<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(m.d_w), d_w, d_s, m.N, m.K);
        } else {
            bloodengine::spark::ling33::k_l33_build_i4_g32_from_affine8<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(m.d_w),
                reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                reinterpret_cast<const __nv_bfloat16*>(m.d_b),
                d_w, d_s, m.N, m.K);
        }
        N = m.N; K = m.K;
        tot_bytes += wb + sb;
        return true;
    }
};

static inline bool l33_is_affine8_g64(const BeMatrix& m) {
    return (m.kind == MAT_JANG_AFFINE) && (m.bits == 8u) && (m.gs == 64u) &&
           (m.d_bias == nullptr) && (m.d_signs == nullptr) && (m.N > 0u) && ((m.K & 63u) == 0u);
}

static inline void l33_add_affine8_proj(
    bloodengine::spark::ling33::L33Affine8MultiParams& mp, const BeMatrix& m, float* y)
{
    auto& d = mp.p[mp.num_proj++];
    d.w        = reinterpret_cast<const uint32_t*>(m.d_w);
    d.s        = reinterpret_cast<const __nv_bfloat16*>(m.d_s);
    d.b        = reinterpret_cast<const __nv_bfloat16*>(m.d_b);
    d.y        = y;
    d.N        = m.N;
    d.row_base = mp.total_N;
    mp.total_N += m.N;
}

static inline void l33_run_i4_q8(
    const L33Int4Linear& m, const int8_t* x_q8, const float* x_sc,
    float* y, uint32_t M, cudaStream_t stream)
{
    const dim3 grid((m.N + 15u) >> 4u);
    if (M == 1u) {
        bloodengine::spark::ling33::k_l33_i4_g32_gemv_q8<1><<<grid, 256, 0, stream>>>(
            m.d_w, m.d_s, x_q8, x_sc, y, M, m.N, m.K);
    } else if (M <= 4u) {
        bloodengine::spark::ling33::k_l33_i4_g32_gemv_q8<4><<<grid, 256, 0, stream>>>(
            m.d_w, m.d_s, x_q8, x_sc, y, M, m.N, m.K);
    } else {
        bloodengine::spark::ling33::k_l33_i4_g32_gemv_q8<8><<<grid, 256, 0, stream>>>(
            m.d_w, m.d_s, x_q8, x_sc, y, M, m.N, m.K);
    }
}

template <typename T>
static inline bool l33_cuda_malloc(T*& p, size_t cnt) {
    return cudaMalloc(&p, cnt * sizeof(T)) == cudaSuccess;
}

template <typename T>
static inline void l33_cuda_free_null(T*& p) {
    if (p) { cudaFree(p); p = nullptr; }
}

static inline void l33_invalidate_fp8_x(be_engine* e) {
#ifdef BE_HAS_CUBLASLT
    if (e) e->fp8_pf.invalidate_x_cache();
#else
    (void)e;
#endif
}

static inline void l33_precompute_sw(be_engine* e, BeMatrix& m) {
#ifdef BE_HAS_CUBLASLT
    if (e && m.kind == MAT_JANG_AFFINE) {
        bloodengine::spark::prefill::SparkFp8PrefillEngine::precompute_affine_sw(m, e->stream);
    }
#else
    (void)e; (void)m;
#endif
}

static inline bool l33_is_file(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static inline bool l33_is_dir(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static inline std::string l33_parent_dir(const std::string& p) {
    size_t end = p.size();
    while (end > 1u && p[end - 1u] == '/') --end;
    const size_t sl = p.rfind('/', end - 1u);
    if (sl == std::string::npos) return ".";
    if (sl == 0u) return "/";
    return p.substr(0u, sl);
}

static inline std::string l33_basename(const std::string& p) {
    size_t end = p.size();
    while (end > 1u && p[end - 1u] == '/') --end;
    const size_t sl = p.rfind('/', end - 1u);
    return (sl == std::string::npos) ? p.substr(0u, end) : p.substr(sl + 1u, end - sl - 1u);
}

/* Infer matrix output rows [0] across all codecs (dense, JANGT, JANGH2, Affine, NVFP4, MXFP8) */
static inline uint32_t l33_probe_mat_rows(const TensorStore& ts, const std::string& prefix, uint32_t fallback = 0u) {
    static const char* const kSfx[] = {
        ".weight", ".jt_packed", ".tq2_packed", ".weight_packed", ".qweight", "._weight_qdata"
    };
    for (const char* s : kSfx) {
        if (const TensorEntry* te = ts.get(prefix + s)) {
            if (te->shape.size() >= 2 && te->shape[0] > 0) {
                return static_cast<uint32_t>(te->shape[0]);
            }
        }
    }
    return fallback;
}

/* Dequantize a loaded kv_b_proj BeMatrix [H_loc * 256, 512] of ANY codec into
 * w_kc [H_loc, 128, 512] BF16 and w_vc [H_loc, 128, 512] BF16! */
static inline bool l33_dequant_kv_b_to_kc_vc_bf16(
    const BeMatrix& m, uint32_t H_loc,
    __nv_bfloat16** out_kc, __nv_bfloat16** out_vc,
    cudaStream_t stream, uint64_t& tot_bytes)
{
    *out_kc = nullptr;
    *out_vc = nullptr;
    const uint32_t N = H_loc * (kMlaQkNope + kMlaVDim); /* H_loc * 256 */
    const uint32_t K = kMlaKvLora;                      /* 512 */
    if (m.kind == MAT_NONE || m.N != N || m.K != K) return false;

    const size_t half_elems = static_cast<size_t>(H_loc) * kMlaQkNope * K;
    const size_t half_bytes = half_elems * sizeof(__nv_bfloat16);
    if (cudaMalloc(out_kc, half_bytes) != cudaSuccess ||
        cudaMalloc(out_vc, half_bytes) != cudaSuccess) {
        if (*out_kc) { cudaFree(*out_kc); *out_kc = nullptr; }
        if (*out_vc) { cudaFree(*out_vc); *out_vc = nullptr; }
        return false;
    }

    const __nv_bfloat16* src_bf16 = nullptr;
    __nv_bfloat16* d_tmp = nullptr;
    const size_t tot_elems = static_cast<size_t>(N) * K;
    const unsigned b256 = static_cast<unsigned>((tot_elems + 255ULL) / 256ULL);

    if (m.kind == MAT_BF16) {
        src_bf16 = reinterpret_cast<const __nv_bfloat16*>(m.d_w);
    } else {
        if (cudaMalloc(&d_tmp, tot_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            cudaFree(*out_kc); cudaFree(*out_vc);
            *out_kc = *out_vc = nullptr;
            return false;
        }
        bool ok = true;
        if (m.kind == MAT_F32) {
            k_eng_f32_to_bf16<<<b256, 256, 0, stream>>>(reinterpret_cast<const float*>(m.d_w), d_tmp, tot_elems);
        } else if (m.kind == MAT_F16) {
            k_l33rt_f16_to_bf16<<<b256, 256, 0, stream>>>(reinterpret_cast<const __half*>(m.d_w), d_tmp, tot_elems);
        } else if (m.kind == MAT_BF12) {
            const size_t tot_g = tot_elems >> 3u;
            k_eng_dequant_bf12_to_bf16<<<static_cast<unsigned>((tot_g + 255ULL) / 256ULL), 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(m.d_w), d_tmp, N, K);
        } else if (m.kind == MAT_JANGT) {
            Moe3DProj p{};
            p.kind = MOE3D_JANGT; p.E = 1u; p.N = N; p.K = K;
            p.bits = m.bits; p.wpr = m.wpr; p.O = m.gs; p.jp = m.jangt_p;
            p.d_w = m.d_w; p.d_s = m.d_s; p.d_b = m.d_b;
            p.d_su = m.d_signs; p.d_cs = m.d_jt_cs; p.d_ocol = m.d_jt_ocol;
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, false, stream) == cudaSuccess);
        } else if (m.kind == MAT_JANGH2) {
            Moe3DProj p{};
            p.kind = MOE3D_JANGH2; p.E = 1u; p.N = N; p.K = K;
            p.bits = m.bits; p.gs = 32u; p.wpr = m.wpr;
            p.d_w = m.d_w; p.d_s = m.d_s;
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, false, stream) == cudaSuccess);
        } else if (m.kind == MAT_JANG_AFFINE) {
            Moe3DProj p{};
            p.kind = MOE3D_AFFINE; p.E = 1u; p.N = N; p.K = K;
            p.bits = m.bits; p.gs = m.gs; p.wpr = m.wpr;
            p.d_w = m.d_w; p.d_s = m.d_s; p.d_b = m.d_b;
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, false, stream) == cudaSuccess);
        } else if (m.kind == MAT_MXFP8) {
            k_eng_dequant_mxfp8_to_bf16<<<b256, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(m.d_w), reinterpret_cast<const uint8_t*>(m.d_s), d_tmp, N, K);
        } else if (m.kind == MAT_BLOCK_FP8) {
            k_eng_dequant_block_fp8_to_bf16<<<b256, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(m.d_w), reinterpret_cast<const float*>(m.d_s), d_tmp, N, K, m.bits, m.gs);
        } else if (m.kind == MAT_FP4_MICRO) {
            k_eng_dequant_fp4_micro_to_bf16<<<b256, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(m.d_w), reinterpret_cast<const uint8_t*>(m.d_s), d_tmp, N, K, m.bits, m.global_mult);
        } else if (m.kind == MAT_NF4) {
            k_eng_dequant_nf4_to_bf16<<<b256, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(m.d_w), reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                reinterpret_cast<const float*>(m.d_b), d_tmp, N, K, m.gs);
        } else {
            ok = false;
        }
        if (!ok) {
            cudaFree(d_tmp); cudaFree(*out_kc); cudaFree(*out_vc);
            *out_kc = *out_vc = nullptr;
            return false;
        }
        src_bf16 = d_tmp;
    }

    k_l33rt_split_kvb_bf16<<<dim3(H_loc, 256u), 64, 0, stream>>>(src_bf16, *out_kc, *out_vc, H_loc);
    cudaStreamSynchronize(stream);
    if (d_tmp) cudaFree(d_tmp);
    tot_bytes += half_bytes * 2ULL;
    return true;
}

/* Load a 3D stacked OR per-expert dense (BF16/F16/F32) MoE projection into L33Bf16MoeProj */
static inline bool l33_load_bf16_moe3d_proj(
    const TensorStore& ts,
    const std::string& stacked_prefix,   /* e.g. "...mlp.experts.gate_proj" */
    const std::string& experts_prefix,   /* e.g. "...mlp.experts" */
    const std::string& proj_name,        /* e.g. "gate_proj" */
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    L33Bf16MoeProj& out,
    uint64_t& tot_bytes)
{
    out.free_gpu();
    if (e_count == 0u || r_count == 0u || c_count == 0u) return false;

    const std::string sw = stacked_prefix + ".weight";
    const TensorEntry* p3 = ts.get(sw);
    if (p3 && p3->shape.size() == 3 && !ts.has(stacked_prefix + ".scales") &&
        (p3->dtype == "BF16" || p3->dtype == "F16" || p3->dtype == "F32")) {
        const size_t esz = (p3->dtype == "F32") ? 4u : 2u;
        const size_t total = static_cast<size_t>(e_count) * r_count * c_count;
        std::vector<uint16_t> hbf(total);
        const bool contig = (r_start == 0u && r_count == n_full && c_start == 0u && c_count == k_full);
        if (contig && p3->dtype == "BF16") {
            ts.read_named(sw, static_cast<uint64_t>(e_start) * n_full * k_full * 2ULL, hbf.data(), total * 2ULL);
        } else {
            std::vector<uint8_t> row_raw(static_cast<size_t>(c_count) * esz);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const uint32_t eg = e_start + ei;
                for (uint32_t r = 0u; r < r_count; ++r) {
                    const uint64_t off = ((static_cast<uint64_t>(eg) * n_full + (r_start + r)) * k_full + c_start) * esz;
                    uint16_t* dst = hbf.data() + (static_cast<size_t>(ei) * r_count + r) * c_count;
                    if (p3->dtype == "BF16") {
                        ts.read_named(sw, off, dst, static_cast<size_t>(c_count) * 2ULL);
                    } else {
                        ts.read_named(sw, off, row_raw.data(), row_raw.size());
                        for (uint32_t c = 0u; c < c_count; ++c) {
                            dst[c] = host_f32_to_bf16(host_elem_to_f32(row_raw.data(), p3->dtype, c));
                        }
                    }
                }
            }
        }
        if (cudaMalloc(&out.d_w, total * 2ULL) != cudaSuccess) return false;
        cudaMemcpy(out.d_w, hbf.data(), total * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += total * 2ULL;
        out.E = e_count; out.N = r_count; out.K = c_count; out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }

    /* Per-expert dense fallback: experts.{e}.{proj_name}.weight */
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pe0 = ts.get(p0 + ".weight");
    if (pe0 && pe0->shape.size() == 2 && !ts.has(p0 + ".scales") &&
        (pe0->dtype == "BF16" || pe0->dtype == "F16" || pe0->dtype == "F32")) {
        const size_t total = static_cast<size_t>(e_count) * r_count * c_count;
        std::vector<uint16_t> hbf(total);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string wname = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name + ".weight";
            const TensorEntry* pe = ts.get(wname);
            if (!pe || pe->shape.size() != 2) return false;
            const size_t esz = (pe->dtype == "F32") ? 4u : 2u;
            if (c_start == 0u && c_count == k_full && pe->dtype == "BF16") {
                ts.read_named(wname, static_cast<uint64_t>(r_start) * k_full * 2ULL,
                              hbf.data() + static_cast<size_t>(ei) * r_count * c_count,
                              static_cast<size_t>(r_count) * c_count * 2ULL);
            } else {
                std::vector<uint8_t> row_raw(static_cast<size_t>(c_count) * esz);
                for (uint32_t r = 0u; r < r_count; ++r) {
                    const uint64_t off = (static_cast<uint64_t>(r_start + r) * k_full + c_start) * esz;
                    uint16_t* dst = hbf.data() + (static_cast<size_t>(ei) * r_count + r) * c_count;
                    if (pe->dtype == "BF16") {
                        ts.read_named(wname, off, dst, static_cast<size_t>(c_count) * 2ULL);
                    } else {
                        ts.read_named(wname, off, row_raw.data(), row_raw.size());
                        for (uint32_t c = 0u; c < c_count; ++c) {
                            dst[c] = host_f32_to_bf16(host_elem_to_f32(row_raw.data(), pe->dtype, c));
                        }
                    }
                }
            }
        }
        if (cudaMalloc(&out.d_w, total * 2ULL) != cudaSuccess) return false;
        cudaMemcpy(out.d_w, hbf.data(), total * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += total * 2ULL;
        out.E = e_count; out.N = r_count; out.K = c_count; out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }

    return false;
}

/* Unified embedding gather supporting all engine embedding formats */
static inline void l33_embed_lookup(be_engine* e, const int32_t* d_ids, float* d_out, uint32_t M, uint32_t H) {
    const dim3 g((H + 255u) / 256u, M);
    if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
        k_eng_embed_affine<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
            d_ids, d_out, M, H,
            e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
    } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
        k_eng_embed_fp4_micro<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
            d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
    } else if (e->embed_tokens.kind == MAT_MXFP8) {
        k_l33rt_embed_mxfp8<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
            d_ids, d_out, M, H, e->embed_scale);
    } else {
        const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                          : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
        k_eng_embed_dense<<<g, 256, 0, e->stream>>>(
            e->embed_tokens.d_w, d_ids, d_out, M, H, dt, e->embed_scale);
    }
    e->cur_launches++;
    if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u &&
        (H % e->embed_tokens.had_block) == 0u) {
        k_eng_prism_fwht_rows<<<dim3(H / e->embed_tokens.had_block, M), 256, 0, e->stream>>>(
            d_out, e->embed_tokens.d_signs, d_out, M, H, e->embed_tokens.had_block, 1u);
        e->cur_launches++;
    }
}

/* Load a 2D BF16/F16/F32 matrix into device BF16 with optional Block-16 cyclic row sharding */
static inline bool l33_load_mat_bf16_b16(
    const TensorStore& ts, const std::string& tensor_name,
    uint32_t full_rows, uint32_t cols,
    bool b16_cyclic, uint32_t tp_rank, uint32_t tp_ws,
    __nv_bfloat16** out_d, uint32_t& out_rows, uint64_t& tot_bytes)
{
    *out_d = nullptr;
    out_rows = 0u;
    const TensorEntry* te = ts.get(tensor_name);
    if (!te || te->shape.size() != 2 ||
        te->shape[0] != full_rows || te->shape[1] != cols ||
        (te->dtype != "BF16" && te->dtype != "F16" && te->dtype != "F32")) {
        return false;
    }
    if (b16_cyclic && (tp_ws <= 1u || (full_rows % (16u * tp_ws)) != 0u)) {
        b16_cyclic = false;
    }
    const uint32_t n_loc = b16_cyclic ? (full_rows / tp_ws) : full_rows;
    const size_t esz = (te->dtype == "F32") ? 4u : 2u;

    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(tensor_name, raw)) return false;

    const size_t tot = static_cast<size_t>(n_loc) * cols;
    std::vector<uint16_t> hbf(tot);
    for (uint32_t r = 0u; r < n_loc; ++r) {
        const uint32_t sr = b16_cyclic
            ? ((((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u))
            : r;
        uint16_t* dst = hbf.data() + static_cast<size_t>(r) * cols;
        if (te->dtype == "BF16") {
            memcpy(dst, raw.data() + static_cast<size_t>(sr) * cols * 2ULL, static_cast<size_t>(cols) * 2ULL);
        } else {
            const uint8_t* src_row = raw.data() + static_cast<size_t>(sr) * cols * esz;
            for (uint32_t c = 0u; c < cols; ++c) {
                dst[c] = host_f32_to_bf16(host_elem_to_f32(src_row, te->dtype, c));
            }
        }
    }
    if (cudaMalloc(out_d, tot * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    cudaMemcpy(*out_d, hbf.data(), tot * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    tot_bytes += tot * sizeof(__nv_bfloat16);
    out_rows = n_loc;
    return true;
}

} // namespace bloodengine::spark::ling33_rt

/* ============================================================================
 * 3. Global-Scope Ling33Runtime (Matching Forward Declaration in spark_engine.cu)
 * ============================================================================ */

struct Ling33Runtime {
    struct Layer {
        bool is_mla = false;
        bool is_moe = false;
        bool has_shared = false;
        bool shared_owner_only = false;
        bool has_indexer = false;
        bool shared_gu_3d = false;
        bool moe_is_bf16 = false;
        float swiglu_limit = 0.0f;

        /* Norms */
        float* d_in_norm = nullptr;
        float* d_post_attn_norm = nullptr;

        /* KDA Weights & Recurrent State (63 layers) */
        BeMatrix kda_q_proj, kda_k_proj, kda_v_proj, kda_f_proj, kda_g_proj, kda_b_proj, kda_o_proj;
        BeMatrix kda_f_a_proj, kda_g_a_proj; /* optional low-rank bottleneck fallback */
        bloodengine::spark::ling33_rt::L33Int4Linear kda_q_i4, kda_k_i4, kda_v_i4, kda_f_i4, kda_g_i4, kda_o_i4;
        float* d_q_conv_w = nullptr;
        float* d_k_conv_w = nullptr;
        float* d_v_conv_w = nullptr;
        float* d_q_conv_b = nullptr;
        float* d_k_conv_b = nullptr;
        float* d_v_conv_b = nullptr;
        float* d_a_log    = nullptr;
        float* d_dt_bias  = nullptr;
        float* d_o_norm   = nullptr;
        uint32_t o_norm_stride = 0u;
        float* d_q_conv_st = nullptr;
        float* d_k_conv_st = nullptr;
        float* d_v_conv_st = nullptr;
        float* d_ssm_st    = nullptr;

        /* CSA-MLA Weights, Indexer & Latent KV Cache (9 layers) */
        BeMatrix mla_q_a_proj, mla_q_b_proj, mla_kv_a_proj, mla_g_proj, mla_dense;
        float* d_q_a_norm  = nullptr;
        float* d_kv_a_norm = nullptr;
        __nv_bfloat16* d_w_kc_bf16 = nullptr;
        __nv_bfloat16* d_w_vc_bf16 = nullptr;

        /* BailingCSAIndexer */
        BeMatrix idx_wq_b, idx_wk, idx_wk_gate, idx_weights_proj;
        float* d_idx_ape      = nullptr;
        float* d_idx_k_norm_w = nullptr;
        float* d_idx_k_norm_b = nullptr;
        float* d_csa_k_blk    = nullptr; /* [max_blocks, 128] */
        float* d_csa_k_stage  = nullptr; /* [4, 128] */
        float* d_csa_kg_stage = nullptr; /* [4, 128] */

        /* MLA Latent KV Cache */
        __nv_bfloat16* d_c_kv_bf16 = nullptr;
        __nv_bfloat16* d_k_pe_bf16 = nullptr;
        uint8_t*       d_c_kv_fp8  = nullptr;
        float*         d_c_kv_scale = nullptr;

        /* Dense MLP (L0..3) */
        BeMatrix dense_gate, dense_up, dense_down;

        /* Sparse MoE (L4..71) */
        BeMatrix moe_router;
        float* d_expert_bias = nullptr;
        bloodengine::spark::moe3d::Moe3DProj moe_gate, moe_up, moe_down;
        bloodengine::spark::ling33_rt::L33Bf16MoeProj moe_gate_bf16, moe_up_bf16, moe_down_bf16;
        uint32_t ep_start = 0u, ep_end = 0u;
        BeMatrix shared_gate, shared_up, shared_down;
    };

    struct DsparkLayer {
        bool is_moe = false;
        bool has_shared = false;
        bool shared_owner_only = false;
        bool moe_is_bf16 = false;
        bool shared_gu_3d = false;
        float swiglu_limit = 0.0f;

        float* d_in_norm = nullptr;
        float* d_post_attn_norm = nullptr;

        /* Absorbed MLA */
        BeMatrix q_proj, q_a_proj, q_b_proj, kv_a_proj, g_proj, dense;
        bloodengine::spark::ling33_rt::L33Int4Linear q_a_i4, q_b_i4, kv_a_i4, dense_i4;
        bloodengine::spark::ling33_rt::L33Int4Linear sh_gate_i4, sh_up_i4, sh_down_i4;
        float* d_q_a_norm  = nullptr;
        float* d_kv_a_norm = nullptr;
        __nv_bfloat16* d_w_kc_bf16 = nullptr;
        __nv_bfloat16* d_w_vc_bf16 = nullptr;

        /* SWA-2048 Circular Latent KV Ring */
        __nv_bfloat16* d_c_kv_bf16  = nullptr;
        __nv_bfloat16* d_k_pe_bf16  = nullptr;
        uint8_t*       d_c_kv_fp8   = nullptr;
        float*         d_c_kv_scale = nullptr;

        /* MoE (128E top-4) or Dense fallback */
        BeMatrix moe_router;
        float* d_expert_bias = nullptr;
        bloodengine::spark::moe3d::Moe3DProj moe_gate, moe_up, moe_down;
        bloodengine::spark::ling33_rt::L33Bf16MoeProj moe_gate_bf16, moe_up_bf16, moe_down_bf16;
        uint32_t ep_start = 0u, ep_end = 0u;
        BeMatrix shared_gate, shared_up, shared_down;
        BeMatrix dense_gate, dense_up, dense_down;
    };

    /* Backbone configuration */
    bool loaded = false;
    bool use_bf16_kv = false;
    uint32_t num_layers = bloodengine::spark::ling33::kNumLayers;
    uint32_t first_k_dense = bloodengine::spark::ling33::kFirstKDense;
    uint32_t H = bloodengine::spark::ling33::kHidden;
    uint32_t V = bloodengine::spark::ling33::kVocab;
    uint32_t dense_inter = bloodengine::spark::ling33::kDenseInter;
    uint32_t dense_inter_loc = bloodengine::spark::ling33::kDenseInter;
    uint32_t moe_num_experts = bloodengine::spark::ling33::kMoeNumExperts;
    uint32_t moe_top_k = bloodengine::spark::ling33::kMoeTopK;
    uint32_t moe_inter = bloodengine::spark::ling33::kMoeInter;
    uint32_t moe_n_group = bloodengine::spark::ling33::kMoeNumGroups;
    uint32_t moe_topk_group = bloodengine::spark::ling33::kMoeTopKGroups;
    float    moe_route_scale = bloodengine::spark::ling33::kMoeRoutedScale;
    uint32_t num_heads = bloodengine::spark::ling33::kKdaNumHeads;
    uint32_t H_loc = bloodengine::spark::ling33::kKdaNumHeads;
    uint32_t dim_loc = bloodengine::spark::ling33::kKdaDim;
    uint32_t q_lora = bloodengine::spark::ling33::kMlaQLora;
    uint32_t max_seq = 2048u;
    uint32_t max_blocks = 512u;
    uint32_t tp_rank = 0u;
    uint32_t tp_ws = 1u;
    float    rms_eps = bloodengine::spark::ling33::kRmsEps;
    float    rope_theta = bloodengine::spark::ling33::kRopeTheta;
    float    kda_lower_bound = bloodengine::spark::ling33::kKdaLowerBound;
    float    mla_scale = bloodengine::spark::ling33::kMlaScale;

    std::vector<Layer> layers;

    /* Shared Backbone Scratch Buffers (grown lazily to M_pad, zero per-step malloc!) */
    float*   d_work = nullptr;
    size_t   work_cap_floats = 0u;
    float*   d_csa_scores = nullptr;
    size_t   csa_scores_cap = 0u;
    int32_t* d_csa_topk = nullptr;
    size_t   csa_topk_cap = 0u;
    void*    d_kda_tc_ws = nullptr;
    size_t   kda_tc_ws_bytes = 0u;
    float*   d_mla_sp_o = nullptr;
    float*   d_mla_sp_m = nullptr;
    float*   d_mla_sp_l = nullptr;
    size_t   mla_sp_cap_m = 0u;

    /* MoE 3D scratch */
    bloodengine::spark::moe3d::Moe3DScratch moe_sc{};
    size_t moe_cap_rg = 0u, moe_cap_ru = 0u, moe_cap_act = 0u, moe_cap_ar = 0u, moe_cap_ut = 0u, moe_cap_ids = 0u;

    /* Optional recurrent snapshot buffer for SpecDec verify rollback (lazy-allocated on first save) */
    uint8_t* d_rec_snap = nullptr;
    size_t   rec_snap_bytes = 0u;

    /* Native DSpark Drafter State */
    bool     dspark_loaded = false;
    uint32_t dsp_num_layers = bloodengine::spark::ling33::kDsparkLayers;
    uint32_t dsp_block_size = bloodengine::spark::ling33::kDsparkBlockSize;
    int32_t  dsp_mask_tok = bloodengine::spark::ling33::kDsparkMaskTokId;
    uint32_t dsp_swa_window = bloodengine::spark::ling33::kDsparkSwaWindow;
    uint32_t dsp_tap_layers[3] = { 55u, 63u, 71u };
    uint32_t dsp_num_heads = bloodengine::spark::ling33::kMlaNumHeads;
    uint32_t dsp_h_loc = bloodengine::spark::ling33::kMlaNumHeads;
    uint32_t dsp_q_lora = bloodengine::spark::ling33::kMlaQLora;
    uint32_t dsp_num_experts = bloodengine::spark::ling33::kDsparkExperts;
    uint32_t dsp_top_k = bloodengine::spark::ling33::kDsparkTopK;
    uint32_t dsp_moe_inter = 0u;
    bloodengine::spark::moe3d::Moe3DRouteKind dsp_route_kind = bloodengine::spark::moe3d::ROUTE_SIGMOID_GROUP_TOPK;
    uint32_t dsp_n_group = bloodengine::spark::ling33::kMoeNumGroups;
    uint32_t dsp_topk_group = bloodengine::spark::ling33::kMoeTopKGroups;
    float    dsp_route_scale = bloodengine::spark::ling33::kMoeRoutedScale;
    float    dsp_rms_eps = bloodengine::spark::ling33::kRmsEps;
    float    dsp_rope_theta = bloodengine::spark::ling33::kRopeTheta;
    float    dsp_conf_thresh = 0.0f;
    uint32_t dsp_kv_len = 0u;

    BeMatrix dsp_target_proj;
    bloodengine::spark::ling33_rt::L33Int4Linear dsp_target_proj_i4;
    bool     dsp_target_proj_sharded = false;
    float*   d_dsp_target_norm = nullptr;
    float*   d_dsp_final_norm = nullptr;
    bool     dsp_owns_final_norm = false;

    bool     dsp_has_markov = false;
    bool     dsp_has_conf = false;
    uint32_t dsp_markov_rank = bloodengine::spark::ling33::kDsparkMarkovRank;
    uint32_t dsp_vocab_loc = 0u;
    __nv_bfloat16* d_dsp_markov_w1 = nullptr; /* [V, rank] */
    __nv_bfloat16* d_dsp_markov_w2 = nullptr; /* [vocab_loc, rank] (Block-16 cyclic when lm_head is!) */
    float*   d_dsp_markov_w2_l2 = nullptr;    /* [vocab_loc] precomputed L2 norms for 67x pruned Markov */
    float*   d_dsp_mk_part_val = nullptr;     /* [194] pruned Markov partial vals + [192]=lb, [193]=emb_l2 */
    int32_t* d_dsp_mk_part_id = nullptr;      /* [192] pruned Markov partial ids */
    float*   d_dsp_conf_w = nullptr;          /* [H + rank] */
    float    dsp_conf_b = 0.0f;

    std::vector<DsparkLayer> dsp_layers;

    /* Target tap buffers [M, 4096] for layers {55, 63, 71} */
    float*   d_tap[3] = { nullptr, nullptr, nullptr };
    size_t   tap_cap_rows = 0u;
    uint32_t last_tap_M = 0u;

    /* Persistent DSpark Commit & Propose Scratch Buffers */
    static constexpr uint32_t kDspCommitChunk = 256u;
    float*   d_dsp_cat = nullptr;       /* [kDspCommitChunk, 3 * H] */
    float*   d_dsp_cat_slice = nullptr; /* [kDspCommitChunk, (3 * H) / ws] */
    float*   d_dsp_ctx = nullptr;       /* [kDspCommitChunk, H] */
    float*   d_dsp_kv_a = nullptr;      /* [kDspCommitChunk, 576] */
    float*   d_dsp_c_kv = nullptr;      /* [kDspCommitChunk, 512] */

    float*   d_dsp_h = nullptr;         /* [B_pad, H] */
    float*   d_dsp_norm = nullptr;      /* [B_pad, H] */
    float*   d_dsp_o = nullptr;         /* [B_pad, H] */
    float*   d_dsp_down = nullptr;      /* [B_pad, H] */
    float*   d_dsp_q_a = nullptr;       /* [B_pad, dsp_q_lora] */
    float*   d_dsp_q_b = nullptr;       /* [B_pad, dsp_h_loc * 192] */
    float*   d_dsp_q_abs = nullptr;     /* [B_pad, dsp_h_loc * 512] */
    float*   d_dsp_attn_lat = nullptr;  /* [B_pad, dsp_h_loc * 512] */
    float*   d_dsp_blk_c_kv = nullptr;  /* [B_pad, 512] */
    float*   d_dsp_blk_k_pe = nullptr;  /* [B_pad, 64] */
    float*   d_dsp_g = nullptr;         /* [B_pad, dsp_h_loc] */
    float*   d_dsp_o_heads = nullptr;   /* [B_pad, dsp_h_loc * 128] */
    float*   d_dsp_gate = nullptr;      /* [B_pad, max_dsp_mlp_i] */
    float*   d_dsp_up = nullptr;        /* [B_pad, max_dsp_mlp_i] */
    float*   d_dsp_act = nullptr;       /* [B_pad, max_dsp_mlp_i] */
    float*   d_dsp_base_logits = nullptr; /* [B, vocab_loc] */
    float*   d_dsp_confs = nullptr;     /* [B] */
    int32_t* d_dsp_ids = nullptr;       /* [B] */
    int32_t* d_dsp_prev_tok = nullptr;  /* [1] */
    int32_t* d_dsp_out_ids = nullptr;   /* [B] */

    bloodengine::spark::moe3d::Moe3DScratch dsp_moe_sc{};
    size_t dsp_cap_rg = 0u, dsp_cap_ru = 0u, dsp_cap_act = 0u, dsp_cap_ar = 0u, dsp_cap_ut = 0u, dsp_cap_ids = 0u;

    /* ========================================================================
     * Internal Scratch Allocation Helpers
     * ======================================================================== */

    bool ensure_work(uint32_t M_pad) {
        using namespace bloodengine::spark::ling33;
        const size_t kda_row = 6ULL * dim_loc + H_loc + 256ULL;
        const size_t mla_row = static_cast<size_t>(q_lora)
                             + static_cast<size_t>(H_loc) * kMlaQkHead
                             + static_cast<size_t>(H_loc) * kMlaKvLora
                             + static_cast<size_t>(H_loc) * kMlaKvLora
                             + (kMlaKvLora + kMlaQkRope)
                             + kMlaKvLora
                             + H_loc
                             + static_cast<size_t>(kCsaIdxHeads) * kCsaIdxDim
                             + kCsaIdxDim + kCsaIdxDim + kCsaIdxHeads + 512ULL;
        const size_t per_row = std::max(kda_row, mla_row);
        const size_t need = static_cast<size_t>(M_pad) * per_row;
        if (need <= work_cap_floats && d_work != nullptr) return true;
        if (d_work) { cudaFree(d_work); d_work = nullptr; work_cap_floats = 0u; }
        if (cudaMalloc(&d_work, need * sizeof(float)) != cudaSuccess) return false;
        work_cap_floats = need;
        return true;
    }

    bool ensure_taps(uint32_t M) {
        if (!dspark_loaded || M == 0u) return true;
        if (M <= tap_cap_rows && d_tap[0] && d_tap[1] && d_tap[2]) return true;
        for (int t = 0; t < 3; ++t) {
            if (d_tap[t]) { cudaFree(d_tap[t]); d_tap[t] = nullptr; }
        }
        tap_cap_rows = 0u;
        const size_t bytes = static_cast<size_t>(M) * H * sizeof(float);
        for (int t = 0; t < 3; ++t) {
            if (cudaMalloc(&d_tap[t], bytes) != cudaSuccess) {
                for (int k = 0; k < t; ++k) { cudaFree(d_tap[k]); d_tap[k] = nullptr; }
                return false;
            }
        }
        tap_cap_rows = M;
        return true;
    }

    bool ensure_csa_scratch(uint32_t M) {
        using namespace bloodengine::spark::ling33;
        const size_t need_sc = static_cast<size_t>(M) * max_blocks;
        if (need_sc > csa_scores_cap) {
            if (d_csa_scores) { cudaFree(d_csa_scores); d_csa_scores = nullptr; csa_scores_cap = 0u; }
            if (cudaMalloc(&d_csa_scores, need_sc * sizeof(float)) != cudaSuccess) return false;
            csa_scores_cap = need_sc;
        }
        const size_t need_tk = static_cast<size_t>(M) * kCsaTopKBlocks;
        if (need_tk > csa_topk_cap) {
            if (d_csa_topk) { cudaFree(d_csa_topk); d_csa_topk = nullptr; csa_topk_cap = 0u; }
            if (cudaMalloc(&d_csa_topk, need_tk * sizeof(int32_t)) != cudaSuccess) return false;
            csa_topk_cap = need_tk;
        }
        return true;
    }

    bool ensure_kda_tc_ws() {
        using namespace bloodengine::spark::ling33;
        const size_t need = l33_kda_tc_stripe_bytes(kKdaTcStripeChks, H_loc);
        if (need <= kda_tc_ws_bytes && d_kda_tc_ws != nullptr) return true;
        if (d_kda_tc_ws) { cudaFree(d_kda_tc_ws); d_kda_tc_ws = nullptr; kda_tc_ws_bytes = 0u; }
        if (cudaMalloc(&d_kda_tc_ws, need) != cudaSuccess) return false;
        kda_tc_ws_bytes = need;
        return true;
    }

    bool ensure_mla_splitk_scratch(uint32_t M) {
        using namespace bloodengine::spark::ling33;
        const uint32_t m_need = std::max<uint32_t>(M, 16u);
        if (m_need <= mla_sp_cap_m && d_mla_sp_o != nullptr) return true;
        if (d_mla_sp_o) { cudaFree(d_mla_sp_o); d_mla_sp_o = nullptr; }
        if (d_mla_sp_m) { cudaFree(d_mla_sp_m); d_mla_sp_m = nullptr; }
        if (d_mla_sp_l) { cudaFree(d_mla_sp_l); d_mla_sp_l = nullptr; }
        mla_sp_cap_m = 0u;
        const size_t mh_sp = static_cast<size_t>(m_need) * H_loc * kMlaSplitKMax;
        if (cudaMalloc(&d_mla_sp_o, mh_sp * kMlaKvLora * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_mla_sp_m, mh_sp * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_mla_sp_l, mh_sp * sizeof(float)) != cudaSuccess) {
            if (d_mla_sp_o) { cudaFree(d_mla_sp_o); d_mla_sp_o = nullptr; }
            if (d_mla_sp_m) { cudaFree(d_mla_sp_m); d_mla_sp_m = nullptr; }
            if (d_mla_sp_l) { cudaFree(d_mla_sp_l); d_mla_sp_l = nullptr; }
            return false;
        }
        mla_sp_cap_m = m_need;
        return true;
    }

    void free_dspark_gpu() {
        dsp_target_proj.free_gpu();
        dsp_target_proj_i4.free_gpu();
        if (d_dsp_target_norm) { cudaFree(d_dsp_target_norm); d_dsp_target_norm = nullptr; }
        if (dsp_owns_final_norm && d_dsp_final_norm) cudaFree(d_dsp_final_norm);
        d_dsp_final_norm = nullptr;
        dsp_owns_final_norm = false;
        if (d_dsp_markov_w1)    { cudaFree(d_dsp_markov_w1);    d_dsp_markov_w1    = nullptr; }
        if (d_dsp_markov_w2)    { cudaFree(d_dsp_markov_w2);    d_dsp_markov_w2    = nullptr; }
        if (d_dsp_markov_w2_l2) { cudaFree(d_dsp_markov_w2_l2); d_dsp_markov_w2_l2 = nullptr; }
        if (d_dsp_mk_part_val)  { cudaFree(d_dsp_mk_part_val);  d_dsp_mk_part_val  = nullptr; }
        if (d_dsp_mk_part_id)   { cudaFree(d_dsp_mk_part_id);   d_dsp_mk_part_id   = nullptr; }
        if (d_dsp_conf_w)       { cudaFree(d_dsp_conf_w);       d_dsp_conf_w       = nullptr; }
        for (auto& dl : dsp_layers) {
            if (dl.d_in_norm)        cudaFree(dl.d_in_norm);
            if (dl.d_post_attn_norm) cudaFree(dl.d_post_attn_norm);
            dl.q_proj.free_gpu(); dl.q_a_proj.free_gpu(); dl.q_b_proj.free_gpu(); dl.kv_a_proj.free_gpu();
            dl.g_proj.free_gpu(); dl.dense.free_gpu();
            dl.q_a_i4.free_gpu(); dl.q_b_i4.free_gpu(); dl.kv_a_i4.free_gpu(); dl.dense_i4.free_gpu();
            dl.sh_gate_i4.free_gpu(); dl.sh_up_i4.free_gpu(); dl.sh_down_i4.free_gpu();
            if (dl.d_q_a_norm)   cudaFree(dl.d_q_a_norm);
            if (dl.d_kv_a_norm)  cudaFree(dl.d_kv_a_norm);
            if (dl.d_w_kc_bf16)  cudaFree(dl.d_w_kc_bf16);
            if (dl.d_w_vc_bf16)  cudaFree(dl.d_w_vc_bf16);
            if (dl.d_c_kv_bf16)  cudaFree(dl.d_c_kv_bf16);
            if (dl.d_k_pe_bf16)  cudaFree(dl.d_k_pe_bf16);
            if (dl.d_c_kv_fp8)   cudaFree(dl.d_c_kv_fp8);
            if (dl.d_c_kv_scale) cudaFree(dl.d_c_kv_scale);
            dl.moe_router.free_gpu();
            if (dl.d_expert_bias) cudaFree(dl.d_expert_bias);
            dl.moe_gate.free_gpu();
            if (!dl.shared_gu_3d) dl.moe_up.free_gpu();
            dl.moe_down.free_gpu();
            dl.moe_gate_bf16.free_gpu();
            if (!dl.shared_gu_3d) dl.moe_up_bf16.free_gpu();
            dl.moe_down_bf16.free_gpu();
            dl.shared_gate.free_gpu(); dl.shared_up.free_gpu(); dl.shared_down.free_gpu();
            dl.dense_gate.free_gpu();  dl.dense_up.free_gpu();  dl.dense_down.free_gpu();
        }
        dsp_layers.clear();
        for (int t = 0; t < 3; ++t) {
            if (d_tap[t]) { cudaFree(d_tap[t]); d_tap[t] = nullptr; }
        }
        tap_cap_rows = 0u; last_tap_M = 0u;
        using bloodengine::spark::ling33_rt::l33_cuda_free_null;
        l33_cuda_free_null(d_dsp_cat); l33_cuda_free_null(d_dsp_cat_slice); l33_cuda_free_null(d_dsp_ctx);
        l33_cuda_free_null(d_dsp_kv_a); l33_cuda_free_null(d_dsp_c_kv);
        l33_cuda_free_null(d_dsp_h); l33_cuda_free_null(d_dsp_norm); l33_cuda_free_null(d_dsp_o); l33_cuda_free_null(d_dsp_down);
        l33_cuda_free_null(d_dsp_q_a); l33_cuda_free_null(d_dsp_q_b); l33_cuda_free_null(d_dsp_q_abs); l33_cuda_free_null(d_dsp_attn_lat);
        l33_cuda_free_null(d_dsp_blk_c_kv); l33_cuda_free_null(d_dsp_blk_k_pe); l33_cuda_free_null(d_dsp_g); l33_cuda_free_null(d_dsp_o_heads);
        l33_cuda_free_null(d_dsp_gate); l33_cuda_free_null(d_dsp_up); l33_cuda_free_null(d_dsp_act);
        l33_cuda_free_null(d_dsp_base_logits); l33_cuda_free_null(d_dsp_confs);
        l33_cuda_free_null(d_dsp_ids); l33_cuda_free_null(d_dsp_prev_tok); l33_cuda_free_null(d_dsp_out_ids);
        frontier_free_moe3d_scratch(dsp_moe_sc);
        dsp_cap_rg = dsp_cap_ru = dsp_cap_act = dsp_cap_ar = dsp_cap_ut = dsp_cap_ids = 0u;
        dsp_has_markov = false; dsp_has_conf = false;
        dsp_kv_len = 0u;
        dspark_loaded = false;
    }

    /* ========================================================================
     * Native DSpark Loader (supports dspark.safetensors & draft_model.safetensors)
     * ======================================================================== */

    bool load_dspark(be_engine* e, const JVal* cfg, const JVal& root_cfg,
                     const std::string& mpath, bool is_gguf,
                     uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        using namespace bloodengine::spark::moe3d;

        free_dspark_gpu();

        /* 1. Discover DSpark checkpoint path (file or directory) */
        std::string dsp_src;
        std::string dsp_dir;
        if (e->opts.draft_path && e->opts.draft_path[0]) {
            dsp_src = e->opts.draft_path;
            dsp_dir = l33_is_dir(dsp_src) ? dsp_src : l33_parent_dir(dsp_src);
        } else if (!is_gguf) {
            const std::string c1 = mpath + "/dspark/dspark.safetensors";
            const std::string c2 = mpath + "/dspark";
            const std::string c3 = mpath + "/draft_model.safetensors";
            const std::string c4 = l33_parent_dir(mpath) + "/Ling-3.3-flash-dspark/draft_model.safetensors";
            const std::string c5 = l33_parent_dir(mpath) + "/Ling-3.3-flash-dspark";
            if (l33_is_file(c1))      { dsp_src = c1; dsp_dir = mpath + "/dspark"; }
            else if (l33_is_dir(c2))  { dsp_src = c2; dsp_dir = c2; }
            else if (l33_is_file(c3)) { dsp_src = c3; dsp_dir = mpath; }
            else if (l33_is_file(c4)) { dsp_src = c4; dsp_dir = l33_parent_dir(mpath) + "/Ling-3.3-flash-dspark"; }
            else if (l33_is_dir(c5))  { dsp_src = c5; dsp_dir = c5; }
        }
        if (dsp_src.empty()) return false;

        TensorStore dts;
        dts.use_dio = (e->opts.use_direct_io != 0);
        bool indexed = false;
        if (l33_is_file(dsp_src)) {
            indexed = dts.index_safetensors_files(l33_parent_dir(dsp_src), { l33_basename(dsp_src) }, nullptr);
        } else if (l33_is_dir(dsp_src)) {
            if (l33_is_file(dsp_src + "/dspark.safetensors")) {
                indexed = dts.index_safetensors_files(dsp_src, { "dspark.safetensors" }, nullptr);
            } else if (l33_is_file(dsp_src + "/draft_model.safetensors")) {
                indexed = dts.index_safetensors_files(dsp_src, { "draft_model.safetensors" }, nullptr);
            } else {
                indexed = dts.index_safetensors_dir(dsp_src);
            }
        }
        if (!indexed || dts.map.empty()) return false;

        /* 2. Dynamic prefix detection (`dspark.` vs `model.` vs `draft_model.` vs root `""`) */
        std::string pfx = "";
        for (const auto& kv : dts.map) {
            const size_t pos = kv.first.find("layers.0.");
            if (pos != std::string::npos) {
                pfx = kv.first.substr(0u, pos);
                break;
            }
        }
        auto pick_name = [&](const std::vector<std::string>& cands) -> std::string {
            for (const auto& c : cands) {
                if (has_any_matrix(dts, c) || dts.has(c)) return c;
            }
            return "";
        };

        /* Verify this is actually a DSpark MLA checkpoint (not a DFlash2 GQA checkpoint) */
        const std::string l0_attn = has_any_matrix(dts, pfx + "layers.0.attention.kv_a_proj_with_mqa")
            ? (pfx + "layers.0.attention") : (pfx + "layers.0.self_attn");
        if (!has_any_matrix(dts, l0_attn + ".kv_a_proj_with_mqa")) {
            return false;
        }

        /* 3. Read optional draft config.json & dspark_config */
        JVal dc_root;
        const JVal* dc = nullptr;
        {
            std::string ctxt;
            if (!dsp_dir.empty() && l33_is_file(dsp_dir + "/config.json") &&
                read_file_text(dsp_dir + "/config.json", ctxt) && parse_json(ctxt, dc_root) &&
                dc_root.kind == JVal::JObj) {
                dc = &dc_root;
            }
        }
        const JVal* dc_sub = nullptr;
        if (dc && dc->get("dspark_config") && dc->get("dspark_config")->kind == JVal::JObj) {
            dc_sub = dc->get("dspark_config");
        } else if (cfg && cfg->get("dspark_config") && cfg->get("dspark_config")->kind == JVal::JObj) {
            dc_sub = cfg->get("dspark_config");
        } else if (root_cfg.get("dspark_config") && root_cfg.get("dspark_config")->kind == JVal::JObj) {
            dc_sub = root_cfg.get("dspark_config");
        }
        auto dc_i64 = [&](const char* k, int64_t def) -> int64_t {
            if (dc_sub && dc_sub->has(k)) return dc_sub->get_i64(k, def);
            if (dc && dc->has(k)) return dc->get_i64(k, def);
            return def;
        };
        auto dc_f64 = [&](const char* k, double def) -> double {
            if (dc_sub && dc_sub->has(k)) return dc_sub->get_f64(k, def);
            if (dc && dc->has(k)) return dc->get_f64(k, def);
            return def;
        };
        auto dc_str = [&](const char* k, const std::string& def) -> std::string {
            if (dc_sub && dc_sub->has(k)) return dc_sub->get_str(k, def);
            if (dc && dc->has(k)) return dc->get_str(k, def);
            return def;
        };

        /* Count actual layers in checkpoint */
        uint32_t found_layers = 0u;
        while (dts.has(pfx + "layers." + std::to_string(found_layers) + ".input_layernorm.weight")) {
            ++found_layers;
        }
        dsp_num_layers = (found_layers > 0u) ? found_layers : static_cast<uint32_t>(dc_i64("num_hidden_layers", kDsparkLayers));
        dsp_block_size = static_cast<uint32_t>(dc_i64("block_size", kDsparkBlockSize));
        if (dsp_block_size < 2u || dsp_block_size > 16u) dsp_block_size = kDsparkBlockSize;
        dsp_mask_tok   = static_cast<int32_t>(dc_i64("mask_token_id", kDsparkMaskTokId));
        dsp_swa_window = static_cast<uint32_t>(dc_i64("swa_window_size", dc_i64("sliding_window", kDsparkSwaWindow)));
        if (dsp_swa_window == 0u) dsp_swa_window = kDsparkSwaWindow;
        dsp_rms_eps    = static_cast<float>(dc_f64("rms_norm_eps", rms_eps));
        dsp_rope_theta = static_cast<float>(dc_f64("rope_theta", rope_theta));
        dsp_conf_thresh = static_cast<float>(dc_f64("confidence_threshold", 0.0));
        if (const char* ct_env = std::getenv("BE_DSPARK_CONF_THRESH")) {
            dsp_conf_thresh = static_cast<float>(std::atof(ct_env));
        }
        dsp_tap_layers[0] = kDsparkTapLayers[0];
        dsp_tap_layers[1] = kDsparkTapLayers[1];
        dsp_tap_layers[2] = kDsparkTapLayers[2];
        const JVal* tl = (dc_sub && dc_sub->get("target_layer_ids")) ? dc_sub->get("target_layer_ids")
                       : ((dc && dc->get("target_layer_ids")) ? dc->get("target_layer_ids") : nullptr);
        if (tl && tl->kind == JVal::JArr && tl->arr.size() == 3u) {
            for (int t = 0; t < 3; ++t) dsp_tap_layers[t] = static_cast<uint32_t>(llround(tl->arr[t].num));
        }

        /* Infer MLA geometry from layer 0 tensors */
        dsp_q_lora = has_any_matrix(dts, l0_attn + ".q_a_proj")
                   ? l33_probe_mat_rows(dts, l0_attn + ".q_a_proj", q_lora) : q_lora;
        const uint32_t qb_rows = has_any_matrix(dts, l0_attn + ".q_b_proj")
                               ? l33_probe_mat_rows(dts, l0_attn + ".q_b_proj", num_heads * kMlaQkHead)
                               : l33_probe_mat_rows(dts, l0_attn + ".q_proj", num_heads * kMlaQkHead);
        dsp_num_heads = (qb_rows > 0u && (qb_rows % kMlaQkHead) == 0u) ? (qb_rows / kMlaQkHead) : num_heads;
        if (dsp_num_heads == 0u || (dsp_num_heads % tp_ws) != 0u) return false;
        dsp_h_loc = dsp_num_heads / tp_ws;

        uint64_t dsp_w_bytes = 0u;
        uint64_t dsp_kv_bytes = 0u;

        /* 4. Target tap projection [H, 3*H] + target_norm [H] + optional final norm [H] */
        const std::string tproj_name = pick_name({
            pfx + "target_proj", pfx + "fc", pfx + "hidden_proj", pfx + "target_projection",
            pfx + "feature_proj", "target_proj", "fc"
        });
        const std::string tnorm_name = pick_name({
            pfx + "target_norm.weight", pfx + "hidden_norm.weight", pfx + "target_layernorm.weight",
            "target_norm.weight", "hidden_norm.weight"
        });
        if (tproj_name.empty() || tnorm_name.empty()) return false;

        const uint32_t cat_dim = 3u * H;
        const bool can_shard_tproj = (tp_ws > 1u) && ((cat_dim % tp_ws) == 0u) &&
            (!dts.has(tproj_name + ".jt_packed") || (((cat_dim / tp_ws) % 128u) == 0u));
        dsp_target_proj_sharded = can_shard_tproj;
        if (!load_matrix(dts, tproj_name, H, cat_dim, can_shard_tproj ? 2u : 0u,
                         can_shard_tproj ? tp_rank : 0u, can_shard_tproj ? tp_ws : 1u,
                         0u, dsp_target_proj, dsp_w_bytes, true)) {
            free_dspark_gpu();
            return false;
        }
        l33_precompute_sw(e, dsp_target_proj);
        if (!load_vec_f32(dts, tnorm_name, &d_dsp_target_norm, nullptr, &dsp_w_bytes)) {
            free_dspark_gpu();
            return false;
        }

        const std::string fnorm_name = pick_name({ pfx + "norm.weight", pfx + "final_layernorm.weight", "norm.weight" });
        if (!fnorm_name.empty() && load_vec_f32(dts, fnorm_name, &d_dsp_final_norm, nullptr, &dsp_w_bytes)) {
            dsp_owns_final_norm = true;
        } else {
            d_dsp_final_norm = e->d_final_norm;
            dsp_owns_final_norm = false;
        }

        /* 5. Load DSpark layers (MLA + SWA-2048 ring + 128E top-4 MoE / Dense) */
        dsp_num_experts = static_cast<uint32_t>(dc_i64("num_experts", dc_i64("n_routed_experts", kDsparkExperts)));
        dsp_top_k       = static_cast<uint32_t>(dc_i64("num_experts_per_tok", kDsparkTopK));
        dsp_n_group     = static_cast<uint32_t>(dc_i64("n_group", kMoeNumGroups));
        dsp_topk_group  = static_cast<uint32_t>(dc_i64("topk_group", kMoeTopKGroups));
        dsp_route_scale = static_cast<float>(dc_f64("routed_scaling_factor", kMoeRoutedScale));
        const std::string dsp_sfunc = dc_str("scoring_func", "");

        uint32_t max_dsp_mlp_i = 1280u;
        const uint32_t sh_row = (tp_ws > 1u) ? 1u : 0u;
        const uint32_t sh_col = (tp_ws > 1u) ? 2u : 0u;

        dsp_layers.resize(dsp_num_layers);
        for (uint32_t li = 0u; li < dsp_num_layers; ++li) {
            DsparkLayer& dl = dsp_layers[li];
            const std::string lp = pfx + "layers." + std::to_string(li);
            const std::string ap = has_any_matrix(dts, lp + ".attention.kv_a_proj_with_mqa")
                                 ? (lp + ".attention") : (lp + ".self_attn");
            const std::string mp = has_any_matrix(dts, lp + ".mlp.gate") || has_any_matrix(dts, lp + ".mlp.gate_proj")
                                 ? (lp + ".mlp") : (lp + ".feed_forward");

            if (!load_vec_f32(dts, lp + ".input_layernorm.weight", &dl.d_in_norm, nullptr, &dsp_w_bytes) ||
                !load_vec_f32(dts, lp + ".post_attention_layernorm.weight", &dl.d_post_attn_norm, nullptr, &dsp_w_bytes)) {
                free_dspark_gpu();
                return false;
            }

            /* MLA projections (q_a+q_b LoRA primary, direct q_proj fallback) */
            BeMatrix tmp_kvb;
            uint64_t tmp_kvb_bytes = 0u;
            const std::string dense_name = has_any_matrix(dts, ap + ".dense") ? (ap + ".dense") : (ap + ".o_proj");
            bool q_ok = false;
            if (has_any_matrix(dts, ap + ".q_a_proj")) {
                q_ok = load_matrix(dts, ap + ".q_a_proj", dsp_q_lora, H, 0u, 0u, 1u, 0u, dl.q_a_proj, dsp_w_bytes, true)
                    && load_vec_f32(dts, ap + ".q_a_layernorm.weight", &dl.d_q_a_norm, nullptr, &dsp_w_bytes)
                    && load_matrix(dts, ap + ".q_b_proj", dsp_num_heads * kMlaQkHead, dsp_q_lora, sh_row, tp_rank, tp_ws, 0u, dl.q_b_proj, dsp_w_bytes, true);
            } else {
                q_ok = load_matrix(dts, ap + ".q_proj", dsp_num_heads * kMlaQkHead, H, sh_row, tp_rank, tp_ws, 0u, dl.q_proj, dsp_w_bytes, true);
            }
            bool attn_ok = q_ok
                        && load_matrix(dts, ap + ".kv_a_proj_with_mqa", kMlaKvLora + kMlaQkRope, H, 0u, 0u, 1u, 0u, dl.kv_a_proj, dsp_w_bytes, true)
                        && load_vec_f32(dts, ap + ".kv_a_layernorm.weight", &dl.d_kv_a_norm, nullptr, &dsp_w_bytes)
                        && load_matrix(dts, ap + ".kv_b_proj", dsp_num_heads * (kMlaQkNope + kMlaVDim), kMlaKvLora, sh_row, tp_rank, tp_ws, 0u, tmp_kvb, tmp_kvb_bytes, false)
                        && load_matrix(dts, dense_name, H, dsp_num_heads * kMlaVDim, sh_col, tp_rank, tp_ws, 0u, dl.dense, dsp_w_bytes, true);
            if (attn_ok && has_any_matrix(dts, ap + ".g_proj")) {
                attn_ok = load_matrix(dts, ap + ".g_proj", dsp_num_heads, H, sh_row, tp_rank, tp_ws, 0u, dl.g_proj, dsp_w_bytes, true);
            }
            if (!attn_ok || !l33_dequant_kv_b_to_kc_vc_bf16(tmp_kvb, dsp_h_loc, &dl.d_w_kc_bf16, &dl.d_w_vc_bf16, e->stream, dsp_w_bytes)) {
                tmp_kvb.free_gpu();
                free_dspark_gpu();
                return false;
            }
            tmp_kvb.free_gpu();
            l33_precompute_sw(e, dl.q_proj); l33_precompute_sw(e, dl.q_a_proj); l33_precompute_sw(e, dl.q_b_proj);
            l33_precompute_sw(e, dl.kv_a_proj); l33_precompute_sw(e, dl.g_proj); l33_precompute_sw(e, dl.dense);

            /* Allocate SWA-2048 circular latent KV ring */
            const size_t kpe_bytes = static_cast<size_t>(dsp_swa_window) * kMlaQkRope * sizeof(__nv_bfloat16);
            if (cudaMalloc(&dl.d_k_pe_bf16, kpe_bytes) != cudaSuccess) { free_dspark_gpu(); return false; }
            cudaMemset(dl.d_k_pe_bf16, 0, kpe_bytes);
            dsp_kv_bytes += kpe_bytes;
            if (use_bf16_kv) {
                const size_t c_bytes = static_cast<size_t>(dsp_swa_window) * kMlaKvLora * sizeof(__nv_bfloat16);
                if (cudaMalloc(&dl.d_c_kv_bf16, c_bytes) != cudaSuccess) { free_dspark_gpu(); return false; }
                cudaMemset(dl.d_c_kv_bf16, 0, c_bytes);
                dsp_kv_bytes += c_bytes;
            } else {
                const size_t c_bytes = static_cast<size_t>(dsp_swa_window) * kMlaKvLora;
                const size_t s_bytes = static_cast<size_t>(dsp_swa_window) * 16ULL * sizeof(float);
                if (cudaMalloc(&dl.d_c_kv_fp8, c_bytes) != cudaSuccess ||
                    cudaMalloc(&dl.d_c_kv_scale, s_bytes) != cudaSuccess) {
                    free_dspark_gpu();
                    return false;
                }
                cudaMemset(dl.d_c_kv_fp8, 0, c_bytes);
                cudaMemset(dl.d_c_kv_scale, 0, s_bytes);
                dsp_kv_bytes += c_bytes + s_bytes;
            }

            /* DSpark MLP: 128E MoE (experts.* / switch_mlp.* / experts.{e}.*) OR dense fallback */
            if (has_any_matrix(dts, mp + ".gate")) {
                dl.is_moe = true;
                const uint32_t e_cnt_full = l33_probe_mat_rows(dts, mp + ".gate", dsp_num_experts);
                dsp_num_experts = e_cnt_full;
                if (!load_matrix(dts, mp + ".gate", e_cnt_full, H, 0u, 0u, 1u, 0u, dl.moe_router, dsp_w_bytes, true)) {
                    free_dspark_gpu();
                    return false;
                }
                l33_precompute_sw(e, dl.moe_router);
                if (!load_vec_f32(dts, mp + ".gate.expert_bias", &dl.d_expert_bias, nullptr, &dsp_w_bytes)) {
                    if (!load_vec_f32(dts, mp + ".expert_bias", &dl.d_expert_bias, nullptr, &dsp_w_bytes)) {
                        load_vec_f32(dts, mp + ".gate.e_score_correction_bias", &dl.d_expert_bias, nullptr, &dsp_w_bytes);
                    }
                }
                if (li == 0u) {
                    if (dsp_sfunc == "softmax") {
                        dsp_route_kind = ROUTE_SOFTMAX_TOPK;
                        if (!dc || (!dc->has("routed_scaling_factor") && (!dc_sub || !dc_sub->has("routed_scaling_factor")))) {
                            dsp_route_scale = 1.0f;
                        }
                    } else if (dsp_sfunc == "sigmoid" || dl.d_expert_bias != nullptr) {
                        dsp_route_kind = (dsp_n_group > 1u && dsp_topk_group < dsp_n_group && (e_cnt_full % dsp_n_group) == 0u)
                                       ? ROUTE_SIGMOID_GROUP_TOPK : ROUTE_SIGMOID_BIAS_TOPK;
                    } else {
                        dsp_route_kind = ROUTE_SOFTMAX_TOPK;
                        dsp_route_scale = 1.0f;
                    }
                }

                /* Detect expert weight container & intermediate size */
                std::string exp_base;
                bool is_fused_gu = false;
                uint32_t exp_inter = static_cast<uint32_t>(dc_i64("moe_intermediate_size", 0));
                auto probe_3d = [&](const std::string& base) -> bool {
                    static const char* const kSfx[] = { ".jt_packed", ".tq2_packed", ".weight" };
                    for (const char* s : kSfx) {
                        if (const TensorEntry* te = dts.get(base + ".gate_proj" + s)) {
                            if (te->shape.size() == 3) {
                                exp_base = base;
                                if (exp_inter == 0u) exp_inter = static_cast<uint32_t>(te->shape[1]);
                                return true;
                            }
                        }
                        if (const TensorEntry* te = dts.get(base + ".gate_up_proj" + s)) {
                            if (te->shape.size() == 3) {
                                exp_base = base; is_fused_gu = true;
                                if (exp_inter == 0u) exp_inter = static_cast<uint32_t>(te->shape[1] / 2ULL);
                                return true;
                            }
                        }
                    }
                    return false;
                };
                if (!probe_3d(mp + ".experts") && !probe_3d(mp + ".switch_mlp")) {
                    exp_base = mp + ".experts";
                    if (exp_inter == 0u) exp_inter = l33_probe_mat_rows(dts, exp_base + ".0.gate_proj", moe_inter);
                }
                if (exp_inter == 0u) exp_inter = moe_inter;
                dsp_moe_inter = exp_inter;
                max_dsp_mlp_i = std::max(max_dsp_mlp_i, exp_inter);

                /* Use EP whole-expert ownership on ws > 1 whenever E % ws == 0 (alignment-proof for ANY I_exp!) */
                uint32_t e0 = 0u, ec = e_cnt_full, r0 = 0u, rc = exp_inter, c0 = 0u, cc = exp_inter;
                if (tp_ws > 1u) {
                    if ((e_cnt_full % tp_ws) == 0u) {
                        ec = e_cnt_full / tp_ws;
                        e0 = tp_rank * ec;
                    } else {
                        rc = exp_inter / tp_ws;
                        r0 = tp_rank * rc;
                        cc = rc; c0 = r0;
                    }
                }
                dl.ep_start = e0;
                dl.ep_end   = e0 + ec;

                bool exp_ok = false;
                if (is_fused_gu) {
                    exp_ok = load_moe3d_fused_gu(dts, exp_base + ".gate_up_proj", e0, ec, exp_inter, r0, rc, H,
                                                 dl.moe_gate, dl.moe_up, dl.shared_gu_3d, dsp_w_bytes)
                          && load_moe3d_stacked_proj(dts, exp_base + ".down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc,
                                                     dl.moe_down, dsp_w_bytes);
                } else {
                    exp_ok = load_moe3d_stacked_proj(dts, exp_base + ".gate_proj", e0, ec, exp_inter, r0, rc, H, 0u, H,
                                                     dl.moe_gate, dsp_w_bytes)
                          && load_moe3d_stacked_proj(dts, exp_base + ".up_proj",   e0, ec, exp_inter, r0, rc, H, 0u, H,
                                                     dl.moe_up, dsp_w_bytes)
                          && load_moe3d_stacked_proj(dts, exp_base + ".down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc,
                                                     dl.moe_down, dsp_w_bytes);
                }
                if (!exp_ok) {
                    /* Try per-expert NVFP4 */
                    exp_ok = load_moe3d_nvfp4_experts(dts, exp_base, "gate_proj", e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_gate, dsp_w_bytes)
                          && load_moe3d_nvfp4_experts(dts, exp_base, "up_proj",   e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_up, dsp_w_bytes)
                          && load_moe3d_nvfp4_experts(dts, exp_base, "down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down, dsp_w_bytes);
                }
                if (!exp_ok) {
                    /* Try 3D stacked or per-expert BF16/F16/F32 (e.g. Ling-3.3-flash-dspark/draft_model.safetensors!) */
                    if (is_fused_gu) {
                        if (r0 == 0u && rc == exp_inter &&
                            l33_load_bf16_moe3d_proj(dts, exp_base + ".gate_up_proj", exp_base, "gate_up_proj",
                                                     e0, ec, 2u * exp_inter, 0u, 2u * exp_inter, H, 0u, H, dl.moe_gate_bf16, dsp_w_bytes) &&
                            l33_load_bf16_moe3d_proj(dts, exp_base + ".down_proj", exp_base, "down_proj",
                                                     e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down_bf16, dsp_w_bytes)) {
                            dl.moe_gate_bf16.N = exp_inter;
                            dl.moe_gate_bf16.row_offset = 0u;
                            dl.moe_gate_bf16.stride_n = 2u * exp_inter;
                            dl.moe_up_bf16 = dl.moe_gate_bf16;
                            dl.moe_up_bf16.row_offset = exp_inter;
                            dl.shared_gu_3d = true;
                            dl.moe_is_bf16 = true;
                            exp_ok = true;
                        }
                    } else if (l33_load_bf16_moe3d_proj(dts, exp_base + ".gate_proj", exp_base, "gate_proj",
                                                        e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_gate_bf16, dsp_w_bytes) &&
                               l33_load_bf16_moe3d_proj(dts, exp_base + ".up_proj",   exp_base, "up_proj",
                                                        e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_up_bf16, dsp_w_bytes) &&
                               l33_load_bf16_moe3d_proj(dts, exp_base + ".down_proj", exp_base, "down_proj",
                                                        e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down_bf16, dsp_w_bytes)) {
                        dl.moe_is_bf16 = true;
                        exp_ok = true;
                    }
                }
                if (!exp_ok) {
                    fprintf(stderr, "[spark_ling33] DSpark load failed on layer %u experts (check GPU memory / format) from %s\n",
                            li, dsp_src.c_str());
                    free_dspark_gpu();
                    return false;
                }

                /* Optional shared expert */
                const std::string sp = has_any_matrix(dts, mp + ".shared_experts.gate_proj")
                    ? (mp + ".shared_experts")
                    : (has_any_matrix(dts, mp + ".shared_expert.gate_proj") ? (mp + ".shared_expert") : "");
                if (!sp.empty()) {
                    const uint32_t sh_i = l33_probe_mat_rows(dts, sp + ".gate_proj", exp_inter);
                    max_dsp_mlp_i = std::max(max_dsp_mlp_i, sh_i);
                    const bool sh_can_tp = (tp_ws == 1u) || (((sh_i % tp_ws) == 0u) &&
                        (!dts.has(sp + ".down_proj.jt_packed") || (((sh_i / tp_ws) % 128u) == 0u)));
                    dl.has_shared = true;
                    if (sh_can_tp) {
                        if (!load_matrix(dts, sp + ".gate_proj", sh_i, H, sh_row, tp_rank, tp_ws, 0u, dl.shared_gate, dsp_w_bytes, false) ||
                            !load_matrix(dts, sp + ".up_proj",   sh_i, H, sh_row, tp_rank, tp_ws, 0u, dl.shared_up,   dsp_w_bytes, false) ||
                            !load_matrix(dts, sp + ".down_proj", H, sh_i, sh_col, tp_rank, tp_ws, 0u, dl.shared_down, dsp_w_bytes, false)) {
                            free_dspark_gpu();
                            return false;
                        }
                    } else {
                        dl.shared_owner_only = true;
                        if (tp_rank == 0u) {
                            if (!load_matrix(dts, sp + ".gate_proj", sh_i, H, 0u, 0u, 1u, 0u, dl.shared_gate, dsp_w_bytes, false) ||
                                !load_matrix(dts, sp + ".up_proj",   sh_i, H, 0u, 0u, 1u, 0u, dl.shared_up,   dsp_w_bytes, false) ||
                                !load_matrix(dts, sp + ".down_proj", H, sh_i, 0u, 0u, 1u, 0u, dl.shared_down, dsp_w_bytes, false)) {
                                free_dspark_gpu();
                                return false;
                            }
                        }
                    }
                    l33_precompute_sw(e, dl.shared_gate); l33_precompute_sw(e, dl.shared_up); l33_precompute_sw(e, dl.shared_down);
                }
            } else {
                /* Dense MLP fallback */
                const uint32_t di = l33_probe_mat_rows(dts, mp + ".gate_proj", dense_inter);
                max_dsp_mlp_i = std::max(max_dsp_mlp_i, di);
                if (!load_matrix(dts, mp + ".gate_proj", di, H, sh_row, tp_rank, tp_ws, 0u, dl.dense_gate, dsp_w_bytes, false) ||
                    !load_matrix(dts, mp + ".up_proj",   di, H, sh_row, tp_rank, tp_ws, 0u, dl.dense_up,   dsp_w_bytes, false) ||
                    !load_matrix(dts, mp + ".down_proj", H, di, sh_col, tp_rank, tp_ws, 0u, dl.dense_down, dsp_w_bytes, false)) {
                    free_dspark_gpu();
                    return false;
                }
                l33_precompute_sw(e, dl.dense_gate); l33_precompute_sw(e, dl.dense_up); l33_precompute_sw(e, dl.dense_down);
            }
        }

        /* 6. VanillaMarkov head (w1 replicated [V, rank], w2 aligned to lm_head [vocab_loc, rank]!) & ConfidenceHead */
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        dsp_vocab_loc = head.N;

        const std::string mw1_name = pick_name({
            pfx + "markov_head.markov_w1.weight", pfx + "markov_head.w1.weight", pfx + "markov_w1.weight",
            "dspark.markov_head.markov_w1.weight", "markov_head.markov_w1.weight"
        });
        const std::string mw2_name = pick_name({
            pfx + "markov_head.markov_w2.weight", pfx + "markov_head.w2.weight", pfx + "markov_w2.weight",
            "dspark.markov_head.markov_w2.weight", "markov_head.markov_w2.weight"
        });
        if (!mw1_name.empty() && !mw2_name.empty()) {
            const TensorEntry* tw1 = dts.get(mw1_name);
            if (tw1 && tw1->shape.size() == 2 && tw1->shape[0] == V && tw1->shape[1] > 0 && tw1->shape[1] <= kDsparkMarkovRank) {
                dsp_markov_rank = static_cast<uint32_t>(tw1->shape[1]);
                uint32_t r1 = 0u, r2 = 0u;
                const bool b16_w2 = e->lm_head_sharded_b16 && (tp_ws > 1u);
                if (l33_load_mat_bf16_b16(dts, mw1_name, V, dsp_markov_rank, false, 0u, 1u, &d_dsp_markov_w1, r1, dsp_w_bytes) &&
                    l33_load_mat_bf16_b16(dts, mw2_name, V, dsp_markov_rank, b16_w2, tp_rank, tp_ws, &d_dsp_markov_w2, r2, dsp_w_bytes) &&
                    r2 == dsp_vocab_loc) {
                    dsp_has_markov = true;
                }
            }
        }

        const std::string cw_name = pick_name({
            pfx + "confidence_head.proj.weight", pfx + "confidence_head.weight",
            "dspark.confidence_head.proj.weight", "confidence_head.proj.weight"
        });
        const std::string cb_name = pick_name({
            pfx + "confidence_head.proj.bias", pfx + "confidence_head.bias",
            "dspark.confidence_head.proj.bias", "confidence_head.proj.bias"
        });
        if (dsp_has_markov && !cw_name.empty()) {
            uint32_t cw_len = 0u;
            if (load_vec_f32(dts, cw_name, &d_dsp_conf_w, &cw_len, &dsp_w_bytes) && cw_len >= H + dsp_markov_rank) {
                dsp_has_conf = true;
                dsp_conf_b = 0.0f;
                if (!cb_name.empty()) {
                    const TensorEntry* tcb = dts.get(cb_name);
                    std::vector<uint8_t> rcb;
                    if (tcb && dts.read_tensor_host(cb_name, rcb) && !rcb.empty()) {
                        dsp_conf_b = host_elem_to_f32(rcb.data(), tcb->dtype, 0u);
                    }
                }
            }
        }

        /* 7. Allocate persistent DSpark scratch buffers (zero per-step malloc!) */
        const uint32_t B_pad = (dsp_block_size + 15u) & ~15u;
        const uint32_t cat_loc = can_shard_tproj ? (cat_dim / tp_ws) : cat_dim;
        const bool sc_ok =
            l33_cuda_malloc(d_dsp_cat,         static_cast<size_t>(kDspCommitChunk) * cat_dim) &&
            l33_cuda_malloc(d_dsp_cat_slice,   static_cast<size_t>(kDspCommitChunk) * cat_loc) &&
            l33_cuda_malloc(d_dsp_ctx,         static_cast<size_t>(kDspCommitChunk) * H) &&
            l33_cuda_malloc(d_dsp_kv_a,        static_cast<size_t>(kDspCommitChunk) * (kMlaKvLora + kMlaQkRope)) &&
            l33_cuda_malloc(d_dsp_c_kv,        static_cast<size_t>(kDspCommitChunk) * kMlaKvLora) &&
            l33_cuda_malloc(d_dsp_h,           static_cast<size_t>(B_pad) * H) &&
            l33_cuda_malloc(d_dsp_norm,        static_cast<size_t>(B_pad) * H) &&
            l33_cuda_malloc(d_dsp_o,           static_cast<size_t>(B_pad) * H) &&
            l33_cuda_malloc(d_dsp_down,        static_cast<size_t>(B_pad) * H) &&
            l33_cuda_malloc(d_dsp_q_a,         static_cast<size_t>(B_pad) * dsp_q_lora) &&
            l33_cuda_malloc(d_dsp_q_b,         static_cast<size_t>(B_pad) * dsp_h_loc * kMlaQkHead) &&
            l33_cuda_malloc(d_dsp_q_abs,       static_cast<size_t>(B_pad) * dsp_h_loc * kMlaKvLora) &&
            l33_cuda_malloc(d_dsp_attn_lat,    static_cast<size_t>(B_pad) * dsp_h_loc * kMlaKvLora) &&
            l33_cuda_malloc(d_dsp_blk_c_kv,    static_cast<size_t>(B_pad) * kMlaKvLora) &&
            l33_cuda_malloc(d_dsp_blk_k_pe,    static_cast<size_t>(B_pad) * kMlaQkRope) &&
            l33_cuda_malloc(d_dsp_g,           static_cast<size_t>(B_pad) * dsp_h_loc) &&
            l33_cuda_malloc(d_dsp_o_heads,     static_cast<size_t>(B_pad) * dsp_h_loc * kMlaVDim) &&
            l33_cuda_malloc(d_dsp_gate,        static_cast<size_t>(B_pad) * max_dsp_mlp_i) &&
            l33_cuda_malloc(d_dsp_up,          static_cast<size_t>(B_pad) * max_dsp_mlp_i) &&
            l33_cuda_malloc(d_dsp_act,         static_cast<size_t>(B_pad) * max_dsp_mlp_i) &&
            l33_cuda_malloc(d_dsp_base_logits, static_cast<size_t>(dsp_block_size) * dsp_vocab_loc) &&
            l33_cuda_malloc(d_dsp_confs,       static_cast<size_t>(dsp_block_size)) &&
            l33_cuda_malloc(d_dsp_ids,         static_cast<size_t>(dsp_block_size)) &&
            l33_cuda_malloc(d_dsp_prev_tok,    1ULL) &&
            l33_cuda_malloc(d_dsp_out_ids,     static_cast<size_t>(dsp_block_size)) &&
            l33_cuda_malloc(d_dsp_mk_part_val, 194ULL) &&
            l33_cuda_malloc(d_dsp_mk_part_id,  192ULL);
        if (!sc_ok) {
            fprintf(stderr, "[spark_ling33] DSpark scratch allocation failed from %s\n", dsp_src.c_str());
            free_dspark_gpu();
            return false;
        }

        /* 7b. Precompute Markov w2 L2 norms for exact 67x Cauchy-Schwarz pruned Markov (0-ULP identical!) */
        if (dsp_has_markov && d_dsp_markov_w2 != nullptr && dsp_vocab_loc > 0u) {
            if (l33_cuda_malloc(d_dsp_markov_w2_l2, static_cast<size_t>(dsp_vocab_loc))) {
                k_l33_dspark_markov_w2_l2<<<(dsp_vocab_loc + 7u) >> 3u, 256, 0, e->stream>>>(
                    d_dsp_markov_w2, d_dsp_markov_w2_l2, dsp_vocab_loc, dsp_markov_rank);
                dsp_w_bytes += static_cast<size_t>(dsp_vocab_loc) * sizeof(float);
            }
        }

        /* 7c. Zero-drift INT4-g32 DSpark drafter shadow (~140 MB, 100% target-verified 0-ULP!) */
        const char* dsp_i4_env = std::getenv("BE_DSPARK_I4");
        const bool build_dsp_i4 = (dsp_i4_env == nullptr || std::atoi(dsp_i4_env) != 0);
        uint32_t dsp_i4_cnt = 0u;
        if (build_dsp_i4) {
            if (dsp_target_proj_i4.build_from_matrix(dsp_target_proj, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
            for (auto& dl : dsp_layers) {
                if (dl.q_a_i4.build_from_matrix(dl.q_a_proj, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
                if (dl.q_b_i4.build_from_matrix(dl.q_b_proj, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
                if (dl.kv_a_i4.build_from_matrix(dl.kv_a_proj, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
                if (dl.dense_i4.build_from_matrix(dl.dense, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
                if (dl.has_shared && (!dl.shared_owner_only || tp_rank == 0u)) {
                    if (dl.sh_gate_i4.build_from_matrix(dl.shared_gate, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
                    if (dl.sh_up_i4.build_from_matrix(dl.shared_up, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
                    if (dl.sh_down_i4.build_from_matrix(dl.shared_down, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
                }
            }
        }
        cudaStreamSynchronize(e->stream);

        dspark_loaded = true;
        dsp_kv_len = 0u;
        tot_bytes += dsp_w_bytes;
        kv_tot    += dsp_kv_bytes;
        fprintf(stderr, "[spark_ling33] loaded native DSpark %uL B=%u swa=%u %uH %uE-top%u markov=%u(pruned=%u) conf=%u i4=%u (%.2f GiB) from %s\n",
                dsp_num_layers, dsp_block_size, dsp_swa_window, dsp_num_heads, dsp_num_experts, dsp_top_k,
                dsp_has_markov ? dsp_markov_rank : 0u, d_dsp_markov_w2_l2 ? 1u : 0u,
                dsp_has_conf ? 1u : 0u, dsp_i4_cnt,
                static_cast<double>(dsp_w_bytes) / (1024.0 * 1024.0 * 1024.0), dsp_src.c_str());
        return true;
    }

    /* ========================================================================
     * Public Interface: load()
     * ======================================================================== */

    bool load(be_engine* e, const TensorStore& ts, const JVal* cfg, const JVal& root_cfg,
              const std::string& mpath, bool is_gguf, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        using namespace bloodengine::spark::moe3d;

        free_gpu();
        if (!e || !cfg) return false;

        tp_ws   = std::max(1u, e->opts.tp_world_size);
        tp_rank = e->opts.tp_rank;

        /* 1. Read architectural parameters with Ling-3.3-Flash defaults */
        num_layers      = static_cast<uint32_t>(cfg->get_i64("num_hidden_layers", kNumLayers));
        first_k_dense   = static_cast<uint32_t>(cfg->get_i64("first_k_dense_replace", cfg->get_i64("num_dense_layers", kFirstKDense)));
        H               = static_cast<uint32_t>(cfg->get_i64("hidden_size", kHidden));
        dense_inter     = static_cast<uint32_t>(cfg->get_i64("intermediate_size", kDenseInter));
        V               = static_cast<uint32_t>(cfg->get_i64("vocab_size", kVocab));
        moe_num_experts = static_cast<uint32_t>(cfg->get_i64("num_experts", cfg->get_i64("n_routed_experts", kMoeNumExperts)));
        moe_top_k       = static_cast<uint32_t>(cfg->get_i64("num_experts_per_tok", kMoeTopK));
        moe_inter       = static_cast<uint32_t>(cfg->get_i64("moe_intermediate_size", kMoeInter));
        moe_n_group     = static_cast<uint32_t>(cfg->get_i64("n_group", kMoeNumGroups));
        moe_topk_group  = static_cast<uint32_t>(cfg->get_i64("topk_group", kMoeTopKGroups));
        moe_route_scale = static_cast<float>(cfg->get_f64("routed_scaling_factor", kMoeRoutedScale));
        num_heads       = static_cast<uint32_t>(cfg->get_i64("num_attention_heads", kKdaNumHeads));
        q_lora          = static_cast<uint32_t>(cfg->get_i64("q_lora_rank", kMlaQLora));
        rms_eps         = static_cast<float>(cfg->get_f64("rms_norm_eps", cfg->get_f64("norm_eps", kRmsEps)));
        kda_lower_bound = static_cast<float>(cfg->get_f64("kda_lower_bound", kKdaLowerBound));
        rope_theta      = static_cast<float>(cfg->get_f64("rope_theta", kRopeTheta));
        if (const JVal* rp = cfg->get("rope_parameters"); rp && rp->kind == JVal::JObj && rp->has("rope_theta")) {
            rope_theta = static_cast<float>(rp->get_f64("rope_theta", rope_theta));
        } else if (const JVal* rs = cfg->get("rope_scaling"); rs && rs->kind == JVal::JObj && rs->has("rope_theta")) {
            rope_theta = static_cast<float>(rs->get_f64("rope_theta", rope_theta));
        }
        mla_scale = kMlaScale;
        if ((num_heads % tp_ws) != 0u || (dense_inter % tp_ws) != 0u) {
            fprintf(stderr, "[spark_ling33] unsupported TP=%u for heads=%u dense_inter=%u\n", tp_ws, num_heads, dense_inter);
            return false;
        }
        H_loc           = num_heads / tp_ws;
        dim_loc         = H_loc * kKdaHeadDim;
        dense_inter_loc = dense_inter / tp_ws;
        max_seq         = std::max<uint32_t>(e->opts.max_seq_len, 64u);
        max_blocks      = (max_seq + kCsaBlockSize - 1u) / kCsaBlockSize;
        use_bf16_kv     = (e->opts.kv_mode == BE_KV_BF16);

        /* Populate be_engine info & architectural flags */
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "bailing_moe_v3_vl (Ling-3.3-Flash)");
        e->info.num_layers        = num_layers;
        e->info.hidden_size       = H;
        e->info.intermediate_size = dense_inter;
        e->info.num_q_heads       = num_heads;
        e->info.num_kv_heads      = num_heads;
        e->info.head_dim          = kKdaHeadDim;
        e->info.vocab_size        = V;
        e->info.num_experts       = moe_num_experts;
        e->info.top_k             = moe_top_k;
        e->q_heads_loc            = H_loc;
        e->kv_heads_loc           = H_loc;
        e->inter_loc              = dense_inter_loc;
        e->rms_eps                = rms_eps;
        e->post_norm_eps          = rms_eps;
        e->rmsnorm_unit_offset    = false;
        e->embed_scale            = 1.0f;
        e->output_mult            = 1.0f;
        e->final_softcap          = 0.0f;
        e->residual_mult          = 1.0f;
        e->tie_embeddings         = cfg->get_bool("tie_word_embeddings", false);
        e->can_graph_decode       = false;

        if (e->eos_ids.empty()) {
            std::string gtxt; JVal gj;
            if (read_file_text(mpath + "/generation_config.json", gtxt) && parse_json(gtxt, gj)) {
                e->eos_ids = read_eos_ids(gj, V);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*cfg, V);
            if (e->eos_ids.empty() && cfg != &root_cfg) e->eos_ids = read_eos_ids(root_cfg, V);
        }

        /* 2. Detect prefix & load embeddings, final norm, and lm_head */
        if (!has_any_matrix(ts, "model.word_embeddings") && !has_any_matrix(ts, "model.embed_tokens") &&
            !has_any_matrix(ts, "language_model.model.word_embeddings") &&
            !has_any_matrix(ts, "model.language_model.word_embeddings")) {
            ts.find_left_out_files("");
        }
        std::string mpref = "model.";
        std::string hpref = "";
        if (has_any_matrix(ts, "language_model.model.word_embeddings") || has_any_matrix(ts, "language_model.model.embed_tokens")) {
            mpref = "language_model.model.";
            hpref = has_any_matrix(ts, "language_model.lm_head") ? "language_model." : "";
        } else if (has_any_matrix(ts, "model.language_model.word_embeddings") || has_any_matrix(ts, "model.language_model.embed_tokens")) {
            mpref = "model.language_model.";
            hpref = has_any_matrix(ts, "lm_head") ? "" : "model.language_model.";
        }
        const std::string emb_name = has_any_matrix(ts, mpref + "word_embeddings")
            ? (mpref + "word_embeddings") : (mpref + "embed_tokens");
        if (!load_matrix(ts, emb_name, V, H, 0u, 0u, 1u, 0u, e->embed_tokens, tot_bytes, false)) {
            fprintf(stderr, "[spark_ling33] failed to load embedding %s\n", emb_name.c_str());
            free_gpu();
            return false;
        }
        if (!load_vec_f32(ts, mpref + "norm.weight", &e->d_final_norm, nullptr, &tot_bytes)) {
            fprintf(stderr, "[spark_ling33] failed to load %snorm.weight\n", mpref.c_str());
            free_gpu();
            return false;
        }
        const std::string lm_name = hpref + "lm_head";
        if (!e->tie_embeddings && has_any_matrix(ts, lm_name)) {
            /* Guard Block-16 cyclic sharding against codecs that require contiguous row indexing in load_matrix */
            const bool shard_lm = (tp_ws > 1u) && ((V % (16u * tp_ws)) == 0u) &&
                                  !ts.has(lm_name + ".trellis") && !ts.has(lm_name + ".jt_packed");
            e->lm_head_sharded_b16 = shard_lm;
            if (!load_matrix(ts, lm_name, V, H,
                             shard_lm ? 3u : 0u, shard_lm ? tp_rank : 0u, shard_lm ? tp_ws : 1u,
                             0u, e->lm_head, tot_bytes, false)) {
                fprintf(stderr, "[spark_ling33] failed to load %s\n", lm_name.c_str());
                free_gpu();
                return false;
            }
            l33_precompute_sw(e, e->lm_head);
        } else {
            e->tie_embeddings = true;
            e->lm_head_sharded_b16 = false;
        }

        /* 3. Load all 72 layers (63 KDA + 9 CSA-MLA; L0..3 dense + L4..71 512E MoE) */
        const uint32_t sh_row = (tp_ws > 1u) ? 1u : 0u;
        const uint32_t sh_col = (tp_ws > 1u) ? 2u : 0u;
        const uint32_t head_start = tp_rank * H_loc;
        const uint32_t dim_start  = tp_rank * dim_loc;

        layers.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];
            const std::string lp = mpref + "layers." + std::to_string(li);
            const std::string ap = has_any_matrix(ts, lp + ".attention.q_proj") ||
                                   has_any_matrix(ts, lp + ".attention.kv_a_proj_with_mqa")
                                 ? (lp + ".attention") : (lp + ".self_attn");
            const std::string mp = has_any_matrix(ts, lp + ".mlp.gate") ||
                                   has_any_matrix(ts, lp + ".mlp.gate_proj") ||
                                   has_any_matrix(ts, lp + ".mlp.gate_up_proj")
                                 ? (lp + ".mlp") : (lp + ".feed_forward");

            L.is_mla       = is_csa_mla_layer(static_cast<int>(li)) || has_any_matrix(ts, ap + ".kv_a_proj_with_mqa");
            L.swiglu_limit = swiglu_limit_for_layer(static_cast<int>(li));

            if (!load_vec_f32(ts, lp + ".input_layernorm.weight", &L.d_in_norm, nullptr, &tot_bytes) ||
                !load_vec_f32(ts, lp + ".post_attention_layernorm.weight", &L.d_post_attn_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[spark_ling33] missing norms on layer %u\n", li);
                free_gpu();
                return false;
            }

            if (!L.is_mla) {
                /* ---- KDA Layer (63 layers) ---- */
                const uint32_t full_kda_dim = num_heads * kKdaHeadDim;
                const std::string oname = has_any_matrix(ts, ap + ".o_proj") ? (ap + ".o_proj") : (ap + ".dense");

                bool kda_ok =
                    load_matrix(ts, ap + ".q_proj", full_kda_dim, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.kda_q_proj, tot_bytes, true) &&
                    load_matrix(ts, ap + ".k_proj", full_kda_dim, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.kda_k_proj, tot_bytes, true) &&
                    load_matrix(ts, ap + ".v_proj", full_kda_dim, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.kda_v_proj, tot_bytes, true) &&
                    load_matrix(ts, ap + ".b_proj", num_heads,    H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.kda_b_proj, tot_bytes, true) &&
                    load_matrix(ts, oname,          H, full_kda_dim, sh_col, tp_rank, tp_ws, e->opts.weight_mode, L.kda_o_proj, tot_bytes, true);

                /* f_proj & g_proj: direct [8192, 4096] (primary) with 2-stage low-rank fallback */
                if (kda_ok) {
                    if (has_any_matrix(ts, ap + ".f_proj")) {
                        kda_ok = load_matrix(ts, ap + ".f_proj", full_kda_dim, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.kda_f_proj, tot_bytes, true);
                    } else if (has_any_matrix(ts, ap + ".f_proj.0") && has_any_matrix(ts, ap + ".f_proj.1")) {
                        const uint32_t fr = l33_probe_mat_rows(ts, ap + ".f_proj.0", kKdaHeadDim);
                        kda_ok = load_matrix(ts, ap + ".f_proj.0", fr, H, 0u, 0u, 1u, 0u, L.kda_f_a_proj, tot_bytes, true) &&
                                 load_matrix(ts, ap + ".f_proj.1", full_kda_dim, fr, sh_row, tp_rank, tp_ws, 0u, L.kda_f_proj, tot_bytes, true);
                    } else {
                        kda_ok = false;
                    }
                }
                if (kda_ok) {
                    if (has_any_matrix(ts, ap + ".g_proj")) {
                        kda_ok = load_matrix(ts, ap + ".g_proj", full_kda_dim, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.kda_g_proj, tot_bytes, true);
                    } else if (has_any_matrix(ts, ap + ".g_proj.0") && has_any_matrix(ts, ap + ".g_proj.1")) {
                        const uint32_t gr = l33_probe_mat_rows(ts, ap + ".g_proj.0", kKdaHeadDim);
                        kda_ok = load_matrix(ts, ap + ".g_proj.0", gr, H, 0u, 0u, 1u, 0u, L.kda_g_a_proj, tot_bytes, true) &&
                                 load_matrix(ts, ap + ".g_proj.1", full_kda_dim, gr, sh_row, tp_rank, tp_ws, 0u, L.kda_g_proj, tot_bytes, true);
                    } else {
                        kda_ok = false;
                    }
                }

                /* Conv1d weights [8192, 4] sliced to [dim_loc, 4], A_log [64] -> [H_loc], dt_bias [8192] -> [dim_loc], o_norm */
                if (kda_ok) {
                    kda_ok = load_vec_f32(ts, ap + ".q_conv1d.weight", &L.d_q_conv_w, nullptr, &tot_bytes, dim_start * kKdaConvK, dim_loc * kKdaConvK)
                          && load_vec_f32(ts, ap + ".k_conv1d.weight", &L.d_k_conv_w, nullptr, &tot_bytes, dim_start * kKdaConvK, dim_loc * kKdaConvK)
                          && load_vec_f32(ts, ap + ".v_conv1d.weight", &L.d_v_conv_w, nullptr, &tot_bytes, dim_start * kKdaConvK, dim_loc * kKdaConvK)
                          && load_vec_f32(ts, ap + ".A_log",           &L.d_a_log,    nullptr, &tot_bytes, head_start, H_loc)
                          && load_vec_f32(ts, ap + ".dt_bias",         &L.d_dt_bias,  nullptr, &tot_bytes, dim_start, dim_loc);
                    /* Optional conv1d biases */
                    if (ts.has(ap + ".q_conv1d.bias")) load_vec_f32(ts, ap + ".q_conv1d.bias", &L.d_q_conv_b, nullptr, &tot_bytes, dim_start, dim_loc);
                    if (ts.has(ap + ".k_conv1d.bias")) load_vec_f32(ts, ap + ".k_conv1d.bias", &L.d_k_conv_b, nullptr, &tot_bytes, dim_start, dim_loc);
                    if (ts.has(ap + ".v_conv1d.bias")) load_vec_f32(ts, ap + ".v_conv1d.bias", &L.d_v_conv_b, nullptr, &tot_bytes, dim_start, dim_loc);
                    /* o_norm [128] (replicated) or [8192] (per-head sliced) */
                    const TensorEntry* ton = ts.get(ap + ".o_norm.weight");
                    if (ton && !ton->shape.empty() && ton->shape[0] == full_kda_dim) {
                        kda_ok = kda_ok && load_vec_f32(ts, ap + ".o_norm.weight", &L.d_o_norm, nullptr, &tot_bytes, dim_start, dim_loc);
                        L.o_norm_stride = kKdaHeadDim;
                    } else {
                        kda_ok = kda_ok && load_vec_f32(ts, ap + ".o_norm.weight", &L.d_o_norm, nullptr, &tot_bytes, 0u, kKdaHeadDim);
                        L.o_norm_stride = 0u;
                    }
                }
                if (!kda_ok) {
                    fprintf(stderr, "[spark_ling33] failed to load KDA layer %u\n", li);
                    free_gpu();
                    return false;
                }
                l33_precompute_sw(e, L.kda_q_proj); l33_precompute_sw(e, L.kda_k_proj); l33_precompute_sw(e, L.kda_v_proj);
                l33_precompute_sw(e, L.kda_f_proj); l33_precompute_sw(e, L.kda_g_proj); l33_precompute_sw(e, L.kda_b_proj);
                l33_precompute_sw(e, L.kda_o_proj); l33_precompute_sw(e, L.kda_f_a_proj); l33_precompute_sw(e, L.kda_g_a_proj);

                /* Opt-in BE_L33_DECODE_BITS=4 INT4-g32 decode shadow for 63 KDA layers (2x less DRAM BW!) */
                const char* dec_bits_env = std::getenv("BE_L33_DECODE_BITS");
                if (dec_bits_env && std::atoi(dec_bits_env) == 4) {
                    (void)L.kda_q_i4.build_from_matrix(L.kda_q_proj, e->stream, tot_bytes);
                    (void)L.kda_k_i4.build_from_matrix(L.kda_k_proj, e->stream, tot_bytes);
                    (void)L.kda_v_i4.build_from_matrix(L.kda_v_proj, e->stream, tot_bytes);
                    (void)L.kda_g_i4.build_from_matrix(L.kda_g_proj, e->stream, tot_bytes);
                    (void)L.kda_o_i4.build_from_matrix(L.kda_o_proj, e->stream, tot_bytes);
                    const char* fi4_env = std::getenv("BE_L33_KDA_F_I4");
                    if (fi4_env && std::atoi(fi4_env) != 0) {
                        (void)L.kda_f_i4.build_from_matrix(L.kda_f_proj, e->stream, tot_bytes);
                    }
                }

                /* Allocate KDA recurrent states: 3 conv rings [3, dim_loc] + SSM [H_loc, 128, 128] */
                const size_t conv_st_bytes = 3ULL * dim_loc * sizeof(float);
                const size_t ssm_st_bytes  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
                if (cudaMalloc(&L.d_q_conv_st, conv_st_bytes) != cudaSuccess ||
                    cudaMalloc(&L.d_k_conv_st, conv_st_bytes) != cudaSuccess ||
                    cudaMalloc(&L.d_v_conv_st, conv_st_bytes) != cudaSuccess ||
                    cudaMalloc(&L.d_ssm_st,    ssm_st_bytes)  != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(L.d_q_conv_st, 0, conv_st_bytes);
                cudaMemset(L.d_k_conv_st, 0, conv_st_bytes);
                cudaMemset(L.d_v_conv_st, 0, conv_st_bytes);
                cudaMemset(L.d_ssm_st,    0, ssm_st_bytes);
                kv_tot += 3ULL * conv_st_bytes + ssm_st_bytes;
            } else {
                /* ---- CSA-MLA Layer (9 layers: {7,15,23,31,39,47,55,63,71}) ---- */
                BeMatrix tmp_kvb;
                uint64_t tmp_kvb_bytes = 0u;
                const std::string dense_name = has_any_matrix(ts, ap + ".dense") ? (ap + ".dense") : (ap + ".o_proj");

                bool mla_ok =
                    load_matrix(ts, ap + ".q_a_proj", q_lora, H, 0u, 0u, 1u, e->opts.weight_mode, L.mla_q_a_proj, tot_bytes, true) &&
                    load_vec_f32(ts, ap + ".q_a_layernorm.weight", &L.d_q_a_norm, nullptr, &tot_bytes) &&
                    load_matrix(ts, ap + ".q_b_proj", num_heads * kMlaQkHead, q_lora, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.mla_q_b_proj, tot_bytes, true) &&
                    load_matrix(ts, ap + ".kv_a_proj_with_mqa", kMlaKvLora + kMlaQkRope, H, 0u, 0u, 1u, e->opts.weight_mode, L.mla_kv_a_proj, tot_bytes, true) &&
                    load_vec_f32(ts, ap + ".kv_a_layernorm.weight", &L.d_kv_a_norm, nullptr, &tot_bytes) &&
                    load_matrix(ts, ap + ".kv_b_proj", num_heads * (kMlaQkNope + kMlaVDim), kMlaKvLora, sh_row, tp_rank, tp_ws, 0u, tmp_kvb, tmp_kvb_bytes, false) &&
                    load_matrix(ts, dense_name, H, num_heads * kMlaVDim, sh_col, tp_rank, tp_ws, e->opts.weight_mode, L.mla_dense, tot_bytes, true);
                if (mla_ok && has_any_matrix(ts, ap + ".g_proj")) {
                    mla_ok = load_matrix(ts, ap + ".g_proj", num_heads, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.mla_g_proj, tot_bytes, true);
                }
                if (!mla_ok || !l33_dequant_kv_b_to_kc_vc_bf16(tmp_kvb, H_loc, &L.d_w_kc_bf16, &L.d_w_vc_bf16, e->stream, tot_bytes)) {
                    tmp_kvb.free_gpu();
                    fprintf(stderr, "[spark_ling33] failed to load CSA-MLA layer %u\n", li);
                    free_gpu();
                    return false;
                }
                tmp_kvb.free_gpu();
                l33_precompute_sw(e, L.mla_q_a_proj); l33_precompute_sw(e, L.mla_q_b_proj);
                l33_precompute_sw(e, L.mla_kv_a_proj); l33_precompute_sw(e, L.mla_g_proj); l33_precompute_sw(e, L.mla_dense);

                /* BailingCSAIndexer (replicated across ranks) */
                const std::string ip = ap + ".indexer";
                if (has_any_matrix(ts, ip + ".wq_b") && has_any_matrix(ts, ip + ".wk")) {
                    bool idx_ok =
                        load_matrix(ts, ip + ".wq_b",         kCsaIdxHeads * kCsaIdxDim, q_lora, 0u, 0u, 1u, 0u, L.idx_wq_b, tot_bytes, true) &&
                        load_matrix(ts, ip + ".wk",           kCsaIdxDim, H, 0u, 0u, 1u, 0u, L.idx_wk, tot_bytes, true) &&
                        load_matrix(ts, ip + ".wk_gate",      kCsaIdxDim, H, 0u, 0u, 1u, 0u, L.idx_wk_gate, tot_bytes, true) &&
                        load_matrix(ts, ip + ".weights_proj", kCsaIdxHeads, H, 0u, 0u, 1u, 0u, L.idx_weights_proj, tot_bytes, true) &&
                        load_vec_f32(ts, ip + ".k_norm.weight", &L.d_idx_k_norm_w, nullptr, &tot_bytes) &&
                        load_vec_f32(ts, ip + ".k_norm.bias",   &L.d_idx_k_norm_b, nullptr, &tot_bytes);
                    const std::string ape_name = ts.has(ip + ".wk_gate_ape") ? (ip + ".wk_gate_ape") : (ip + ".wk_gate_ape.weight");
                    idx_ok = idx_ok && load_vec_f32(ts, ape_name, &L.d_idx_ape, nullptr, &tot_bytes);
                    if (!idx_ok) {
                        fprintf(stderr, "[spark_ling33] failed to load CSA indexer on layer %u\n", li);
                        free_gpu();
                        return false;
                    }
                    l33_precompute_sw(e, L.idx_wq_b); l33_precompute_sw(e, L.idx_wk);
                    l33_precompute_sw(e, L.idx_wk_gate); l33_precompute_sw(e, L.idx_weights_proj);

                    const size_t blk_bytes = static_cast<size_t>(max_blocks) * kCsaIdxDim * sizeof(float);
                    const size_t stg_bytes = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
                    if (cudaMalloc(&L.d_csa_k_blk,    blk_bytes) != cudaSuccess ||
                        cudaMalloc(&L.d_csa_k_stage,  stg_bytes) != cudaSuccess ||
                        cudaMalloc(&L.d_csa_kg_stage, stg_bytes) != cudaSuccess) {
                        free_gpu();
                        return false;
                    }
                    cudaMemset(L.d_csa_k_blk,    0, blk_bytes);
                    cudaMemset(L.d_csa_k_stage,  0, stg_bytes);
                    cudaMemset(L.d_csa_kg_stage, 0, stg_bytes);
                    kv_tot += blk_bytes + 2ULL * stg_bytes;
                    L.has_indexer = true;
                }

                /* Allocate MLA Latent KV Cache */
                const size_t kpe_bytes = static_cast<size_t>(max_seq) * kMlaQkRope * sizeof(__nv_bfloat16);
                if (cudaMalloc(&L.d_k_pe_bf16, kpe_bytes) != cudaSuccess) { free_gpu(); return false; }
                cudaMemset(L.d_k_pe_bf16, 0, kpe_bytes);
                kv_tot += kpe_bytes;
                if (use_bf16_kv) {
                    const size_t c_bytes = static_cast<size_t>(max_seq) * kMlaKvLora * sizeof(__nv_bfloat16);
                    if (cudaMalloc(&L.d_c_kv_bf16, c_bytes) != cudaSuccess) { free_gpu(); return false; }
                    cudaMemset(L.d_c_kv_bf16, 0, c_bytes);
                    kv_tot += c_bytes;
                } else {
                    const size_t c_bytes = static_cast<size_t>(max_seq) * kMlaKvLora;
                    const size_t s_bytes = static_cast<size_t>(max_seq) * 16ULL * sizeof(float);
                    if (cudaMalloc(&L.d_c_kv_fp8, c_bytes) != cudaSuccess ||
                        cudaMalloc(&L.d_c_kv_scale, s_bytes) != cudaSuccess) {
                        free_gpu();
                        return false;
                    }
                    cudaMemset(L.d_c_kv_fp8, 0, c_bytes);
                    cudaMemset(L.d_c_kv_scale, 0, s_bytes);
                    kv_tot += c_bytes + s_bytes;
                }
            }

            /* ---- MLP: Dense (L0..3) or 512E Sparse MoE + 1 Shared Expert (L4..71) ---- */
            const bool layer_is_moe = (li >= first_k_dense) && has_any_matrix(ts, mp + ".gate");
            if (!layer_is_moe) {
                L.is_moe = false;
                bool dense_ok = false;
                if (has_any_matrix(ts, mp + ".gate_proj")) {
                    dense_ok = load_matrix(ts, mp + ".gate_proj", dense_inter, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.dense_gate, tot_bytes, false)
                            && load_matrix(ts, mp + ".up_proj",   dense_inter, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.dense_up,   tot_bytes, false)
                            && load_matrix(ts, mp + ".down_proj", H, dense_inter, sh_col, tp_rank, tp_ws, e->opts.weight_mode, L.dense_down, tot_bytes, false);
                } else if (has_any_matrix(ts, mp + ".gate_up_proj")) {
                    dense_ok = load_matrix(ts, mp + ".gate_up_proj", dense_inter, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.dense_gate, tot_bytes, false, 0u)
                            && load_matrix(ts, mp + ".gate_up_proj", dense_inter, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.dense_up,   tot_bytes, false, dense_inter)
                            && load_matrix(ts, mp + ".down_proj", H, dense_inter, sh_col, tp_rank, tp_ws, e->opts.weight_mode, L.dense_down, tot_bytes, false);
                }
                if (!dense_ok) {
                    fprintf(stderr, "[spark_ling33] failed to load dense MLP on layer %u\n", li);
                    free_gpu();
                    return false;
                }
                l33_precompute_sw(e, L.dense_gate); l33_precompute_sw(e, L.dense_up); l33_precompute_sw(e, L.dense_down);
            } else {
                L.is_moe = true;
                if (!load_matrix(ts, mp + ".gate", moe_num_experts, H, 0u, 0u, 1u, 0u, L.moe_router, tot_bytes, true)) {
                    fprintf(stderr, "[spark_ling33] failed to load MoE router on layer %u\n", li);
                    free_gpu();
                    return false;
                }
                l33_precompute_sw(e, L.moe_router);
                if (!load_vec_f32(ts, mp + ".gate.expert_bias", &L.d_expert_bias, nullptr, &tot_bytes)) {
                    if (!load_vec_f32(ts, mp + ".expert_bias", &L.d_expert_bias, nullptr, &tot_bytes)) {
                        load_vec_f32(ts, mp + ".gate.e_score_correction_bias", &L.d_expert_bias, nullptr, &tot_bytes);
                    }
                }

                /* Multi-GPU MoE Sharding Policy:
                 *   - TP=1: all 512E, full I=1280
                 *   - TP=2: H128-aligned row/col sharding (I_loc = 640 = 5*128, all 512E)
                 *   - TP=4 (or any ws where 1280/ws is not H128-aligned!): EP whole-expert ownership (128E/rank, full I=1280)! */
                uint32_t e0 = 0u, ec = moe_num_experts, r0 = 0u, rc = moe_inter, c0 = 0u, cc = moe_inter;
                if (tp_ws > 1u) {
                    const bool tp_h128_ok = (tp_ws == 2u) && ((moe_inter % tp_ws) == 0u) && (((moe_inter / tp_ws) % 128u) == 0u);
                    if (tp_h128_ok) {
                        rc = moe_inter / tp_ws;
                        r0 = tp_rank * rc;
                        cc = rc; c0 = r0;
                    } else if ((moe_num_experts % tp_ws) == 0u) {
                        ec = moe_num_experts / tp_ws;
                        e0 = tp_rank * ec;
                    } else {
                        e0 = (moe_num_experts * tp_rank) / tp_ws;
                        ec = (moe_num_experts * (tp_rank + 1u)) / tp_ws - e0;
                    }
                }
                L.ep_start = e0;
                L.ep_end   = e0 + ec;

                const std::string exp_base =
                    (ts.has(mp + ".switch_mlp.gate_proj.jt_packed") ||
                     ts.has(mp + ".switch_mlp.gate_proj.tq2_packed") ||
                     ts.has(mp + ".switch_mlp.gate_proj.weight") ||
                     ts.has(mp + ".switch_mlp.gate_up_proj.jt_packed") ||
                     ts.has(mp + ".switch_mlp.gate_up_proj.weight"))
                    ? (mp + ".switch_mlp") : (mp + ".experts");
                const bool is_fused_gu =
                    ts.has(exp_base + ".gate_up_proj.jt_packed") ||
                    ts.has(exp_base + ".gate_up_proj.tq2_packed") ||
                    ts.has(exp_base + ".gate_up_proj.weight");

                bool exp_ok = false;
                if (is_fused_gu) {
                    exp_ok = load_moe3d_fused_gu(ts, exp_base + ".gate_up_proj", e0, ec, moe_inter, r0, rc, H,
                                                 L.moe_gate, L.moe_up, L.shared_gu_3d, tot_bytes)
                          && load_moe3d_stacked_proj(ts, exp_base + ".down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc,
                                                     L.moe_down, tot_bytes);
                } else {
                    exp_ok = load_moe3d_stacked_proj(ts, exp_base + ".gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H,
                                                     L.moe_gate, tot_bytes)
                          && load_moe3d_stacked_proj(ts, exp_base + ".up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H,
                                                     L.moe_up, tot_bytes)
                          && load_moe3d_stacked_proj(ts, exp_base + ".down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc,
                                                     L.moe_down, tot_bytes);
                }
                if (!exp_ok) {
                    exp_ok = load_moe3d_nvfp4_experts(ts, mp + ".experts", "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes)
                          && load_moe3d_nvfp4_experts(ts, mp + ".experts", "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up, tot_bytes)
                          && load_moe3d_nvfp4_experts(ts, mp + ".experts", "down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc, L.moe_down, tot_bytes);
                }
                if (!exp_ok) {
                    if (l33_load_bf16_moe3d_proj(ts, exp_base + ".gate_proj", mp + ".experts", "gate_proj",
                                                 e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate_bf16, tot_bytes) &&
                        l33_load_bf16_moe3d_proj(ts, exp_base + ".up_proj",   mp + ".experts", "up_proj",
                                                 e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up_bf16, tot_bytes) &&
                        l33_load_bf16_moe3d_proj(ts, exp_base + ".down_proj", mp + ".experts", "down_proj",
                                                 e0, ec, H, 0u, H, moe_inter, c0, cc, L.moe_down_bf16, tot_bytes)) {
                        L.moe_is_bf16 = true;
                        exp_ok = true;
                    }
                }
                if (!exp_ok) {
                    fprintf(stderr, "[spark_ling33] failed to load MoE experts on layer %u\n", li);
                    free_gpu();
                    return false;
                }

                /* Shared expert (I=1280; TP-sharded when aligned, else rank-0 owned before single AllReduce!) */
                const std::string sp = has_any_matrix(ts, mp + ".shared_experts.gate_proj")
                    ? (mp + ".shared_experts")
                    : (has_any_matrix(ts, mp + ".shared_expert.gate_proj") ? (mp + ".shared_expert") : "");
                if (!sp.empty()) {
                    const uint32_t sh_i = l33_probe_mat_rows(ts, sp + ".gate_proj", kMoeSharedInter);
                    const bool sh_can_tp = (tp_ws == 1u) || (((sh_i % tp_ws) == 0u) &&
                        (!ts.has(sp + ".down_proj.jt_packed") || (((sh_i / tp_ws) % 128u) == 0u)));
                    L.has_shared = true;
                    if (sh_can_tp) {
                        if (!load_matrix(ts, sp + ".gate_proj", sh_i, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.shared_gate, tot_bytes, false) ||
                            !load_matrix(ts, sp + ".up_proj",   sh_i, H, sh_row, tp_rank, tp_ws, e->opts.weight_mode, L.shared_up,   tot_bytes, false) ||
                            !load_matrix(ts, sp + ".down_proj", H, sh_i, sh_col, tp_rank, tp_ws, e->opts.weight_mode, L.shared_down, tot_bytes, false)) {
                            fprintf(stderr, "[spark_ling33] failed to load shared_experts on layer %u\n", li);
                            free_gpu();
                            return false;
                        }
                    } else {
                        L.shared_owner_only = true;
                        if (tp_rank == 0u) {
                            if (!load_matrix(ts, sp + ".gate_proj", sh_i, H, 0u, 0u, 1u, e->opts.weight_mode, L.shared_gate, tot_bytes, false) ||
                                !load_matrix(ts, sp + ".up_proj",   sh_i, H, 0u, 0u, 1u, e->opts.weight_mode, L.shared_up,   tot_bytes, false) ||
                                !load_matrix(ts, sp + ".down_proj", H, sh_i, 0u, 0u, 1u, e->opts.weight_mode, L.shared_down, tot_bytes, false)) {
                                fprintf(stderr, "[spark_ling33] failed to load rank-0 shared_experts on layer %u\n", li);
                                free_gpu();
                                return false;
                            }
                        }
                    }
                    l33_precompute_sw(e, L.shared_gate); l33_precompute_sw(e, L.shared_up); l33_precompute_sw(e, L.shared_down);
                }
            }
        }

        /* Summarize MoE quantization format */
        if (num_layers > first_k_dense) {
            const Layer& lm = layers[first_k_dense];
            if (lm.moe_is_bf16) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "BF16");
            } else if (lm.moe_gate.kind == MOE3D_JANGT && lm.moe_down.kind == MOE3D_JANGT) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANGT (H128 %.1f-bit)", 0.5 * lm.moe_gate.bits);
            } else if (lm.moe_gate.kind == MOE3D_JANGT && lm.moe_down.kind == MOE3D_JANGH2) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANGHT (%.1fb-T / %ub-H32)",
                         0.5 * lm.moe_gate.bits, lm.moe_down.bits);
            } else if (lm.moe_gate.kind == MOE3D_JANGH2) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANGH (H32 %u-bit)", lm.moe_gate.bits);
            } else if (lm.moe_gate.kind == MOE3D_AFFINE) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANG-Affine (%ub g%u)", lm.moe_gate.bits, lm.moe_gate.gs);
            } else if (lm.moe_gate.kind == MOE3D_NVFP4) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "NVFP4 (E2M1 g16)");
            } else {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Native");
            }
        }

        loaded = true;

        /* 4. Optional Native DSpark Drafter (never fails backbone load!) */
        try {
            (void)load_dspark(e, cfg, root_cfg, mpath, is_gguf, tot_bytes, kv_tot);
        } catch (const TensorLoadError& err) {
            fprintf(stderr, "[spark_ling33] skipping optional DSpark due to unreadable tensor %s\n", err.name.c_str());
            free_dspark_gpu();
        }

        return true;
    }

    /* ========================================================================
     * Public Interface: forward_rows()
     * ======================================================================== */

    bool forward_rows(be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
                      uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits)
    {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        using namespace bloodengine::spark::moe3d;

        (void)h_ids;
        if (!e || !loaded || !d_ids || M == 0u) return false;

        const uint32_t M_pad = (M + 15u) & ~15u;
        if (!ensure_work(M_pad)) return false;
        if (dspark_loaded && !ensure_taps(M)) return false;

        /* Carve aligned non-overlapping KDA & MLA scratch slices out of d_work */
        auto bump = [](float*& ptr, size_t cnt) -> float* {
            float* out = ptr;
            ptr += (cnt + 31ULL) & ~31ULL;
            return out;
        };

        float* pk = d_work;
        float* d_kda_q = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_k = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_v = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_f = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_g = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_y = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_b = bump(pk, static_cast<size_t>(M_pad) * H_loc);

        float* pm = d_work;
        float* d_mla_q_a      = bump(pm, static_cast<size_t>(M_pad) * q_lora);
        float* d_mla_q_b      = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaQkHead);
        float* d_mla_q_abs    = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaKvLora);
        float* d_mla_attn_lat = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaKvLora);
        float* d_mla_kv_a     = bump(pm, static_cast<size_t>(M_pad) * (kMlaKvLora + kMlaQkRope));
        float* d_mla_c_kv     = bump(pm, static_cast<size_t>(M_pad) * kMlaKvLora);
        float* d_mla_g        = bump(pm, static_cast<size_t>(M_pad) * H_loc);
        float* d_csa_qix      = bump(pm, static_cast<size_t>(M_pad) * kCsaIdxHeads * kCsaIdxDim);
        float* d_csa_wk       = bump(pm, static_cast<size_t>(M_pad) * kCsaIdxDim);
        float* d_csa_wkg      = bump(pm, static_cast<size_t>(M_pad) * kCsaIdxDim);
        float* d_csa_idx_w    = bump(pm, static_cast<size_t>(M_pad) * kCsaIdxHeads);
        /* d_mla_q_abs is dead once SDPA completes -> reuse for V unembed output [M_pad, H_loc * 128] */
        float* d_mla_o_heads  = d_mla_q_abs;

        const bool may_need_csa = (d_start_pos != nullptr) || (start_pos + M >= kCsaSparseThreshold);
        if (may_need_csa && !ensure_csa_scratch(M)) return false;

        /* 1. Token embedding lookup -> e->d_x [M, H] */
        e->prof_mark(be_engine::PB_EMBED);
        l33_embed_lookup(e, d_ids, e->d_x, M, H);
        l33_invalidate_fp8_x(e);

        /* 2. 72-Layer Hybrid Forward (63 KDA + 9 CSA-MLA; L0..3 Dense + L4..71 MoE) */
        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];

            /* Pre-attention RMSNorm -> e->d_norm [M, H] */
            e->prof_mark(be_engine::PB_NORM_HC);
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_x, L.d_in_norm, e->d_norm, M, H, rms_eps, 0u);
            e->cur_launches++;
            l33_invalidate_fp8_x(e);

            if (!L.is_mla) {
                /* ---- KDA Block ---- */
                e->prof_mark(be_engine::PB_QKV);
                const bool kda_direct_fg = (L.kda_f_a_proj.kind == MAT_NONE && L.kda_g_a_proj.kind == MAT_NONE);
                const bool can_q8_h = (M <= 16u && e->d_xq8 != nullptr && H <= e->xq8_max_k && (H & 63u) == 0u);
                const bool use_kda_i4 = (M <= 8u && can_q8_h && kda_direct_fg &&
                                         L.kda_q_i4.valid() && L.kda_k_i4.valid() && L.kda_v_i4.valid() && L.kda_g_i4.valid());
                const bool use_kda_fused8 = (!use_kda_i4 && can_q8_h && kda_direct_fg &&
                                             l33_is_affine8_g64(L.kda_q_proj) && l33_is_affine8_g64(L.kda_k_proj) &&
                                             l33_is_affine8_g64(L.kda_v_proj) && l33_is_affine8_g64(L.kda_f_proj) &&
                                             l33_is_affine8_g64(L.kda_g_proj));

                if (use_kda_i4) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    l33_run_i4_q8(L.kda_q_i4, e->d_xq8, e->d_xsc, d_kda_q, M, e->stream);
                    l33_run_i4_q8(L.kda_k_i4, e->d_xq8, e->d_xsc, d_kda_k, M, e->stream);
                    l33_run_i4_q8(L.kda_v_i4, e->d_xq8, e->d_xsc, d_kda_v, M, e->stream);
                    if (L.kda_f_i4.valid()) {
                        l33_run_i4_q8(L.kda_f_i4, e->d_xq8, e->d_xsc, d_kda_f, M, e->stream);
                    } else if (l33_is_affine8_g64(L.kda_f_proj)) {
                        L33Affine8MultiParams mf{};
                        l33_add_affine8_proj(mf, L.kda_f_proj, d_kda_f);
                        launch_l33_affine8_g64_multi_q8(mf, e->d_xq8, e->d_xsc, e->d_xsum, M, H, e->stream);
                    } else {
                        run_linear(e, L.kda_f_proj, e->d_norm, d_kda_f, M, true);
                    }
                    l33_run_i4_q8(L.kda_g_i4, e->d_xq8, e->d_xsc, d_kda_g, M, e->stream);
                    e->cur_launches += 6u;
                    run_linear(e, L.kda_b_proj, e->d_norm, d_kda_b, M, true);
                } else if (use_kda_fused8) {
                    /* Single Q8-g64 quant + single fused 5-matrix streaming DP4A launch (saves 9 launches/layer!) */
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    L33Affine8MultiParams mp{};
                    l33_add_affine8_proj(mp, L.kda_q_proj, d_kda_q);
                    l33_add_affine8_proj(mp, L.kda_k_proj, d_kda_k);
                    l33_add_affine8_proj(mp, L.kda_v_proj, d_kda_v);
                    l33_add_affine8_proj(mp, L.kda_f_proj, d_kda_f);
                    l33_add_affine8_proj(mp, L.kda_g_proj, d_kda_g);
                    launch_l33_affine8_g64_multi_q8(mp, e->d_xq8, e->d_xsc, e->d_xsum, M, H, e->stream);
                    e->cur_launches += 2u;
                    run_linear(e, L.kda_b_proj, e->d_norm, d_kda_b, M, true);
                } else {
                    run_linear(e, L.kda_q_proj, e->d_norm, d_kda_q, M, true);
                    run_linear(e, L.kda_k_proj, e->d_norm, d_kda_k, M, true);
                    run_linear(e, L.kda_v_proj, e->d_norm, d_kda_v, M, true);
                    if (L.kda_f_a_proj.kind != MAT_NONE) {
                        run_linear(e, L.kda_f_a_proj, e->d_norm, e->d_gate, M, true);
                        l33_invalidate_fp8_x(e);
                        run_linear(e, L.kda_f_proj, e->d_gate, d_kda_f, M, true);
                        l33_invalidate_fp8_x(e);
                    } else {
                        run_linear(e, L.kda_f_proj, e->d_norm, d_kda_f, M, true);
                    }
                    if (L.kda_g_a_proj.kind != MAT_NONE) {
                        run_linear(e, L.kda_g_a_proj, e->d_norm, e->d_gate, M, true);
                        l33_invalidate_fp8_x(e);
                        run_linear(e, L.kda_g_proj, e->d_gate, d_kda_g, M, true);
                        l33_invalidate_fp8_x(e);
                    } else {
                        run_linear(e, L.kda_g_proj, e->d_norm, d_kda_g, M, true);
                    }
                    run_linear(e, L.kda_b_proj, e->d_norm, d_kda_b, M, true);
                }

                e->prof_mark(be_engine::PB_SSM_GDN);
                const uint32_t c_grid = (dim_loc + 255u) / 256u;
                k_l33_conv1d_silu_k4_qkv<<<dim3(c_grid, 3u), 256, 0, e->stream>>>(
                    d_kda_q, L.d_q_conv_w, L.d_q_conv_st, L.d_q_conv_b,
                    d_kda_k, L.d_k_conv_w, L.d_k_conv_st, L.d_k_conv_b,
                    d_kda_v, L.d_v_conv_w, L.d_v_conv_st, L.d_v_conv_b,
                    M, dim_loc);
                e->cur_launches++;

                if (M <= 8u) {
                    k_l33_kda_decode_vsplit<<<dim3(4u, H_loc), 128, 0, e->stream>>>(
                        d_kda_q, d_kda_k, d_kda_v, d_kda_f, d_kda_b,
                        L.d_a_log, L.d_dt_bias, L.d_ssm_st, d_kda_y,
                        M, H_loc, kda_lower_bound, nullptr);
                    e->cur_launches++;
                } else if (ensure_kda_tc_ws()) {
                    /* 2-Phase Ozaki-HiLo BF16 TC WY-16 KDA Prefill (L2-resident 128-tok stripes!) */
                    const uint32_t stripe_toks = kKdaTcStripeChks * kKdaTcChunk;
                    for (uint32_t ts0 = 0u; ts0 < M; ts0 += stripe_toks) {
                        const uint32_t st_T   = std::min(stripe_toks, M - ts0);
                        const uint32_t n_chks = (st_T + kKdaTcChunk - 1u) / kKdaTcChunk;
                        const L33KdaTcStripeBufs sb = l33_kda_tc_slice_bufs(d_kda_tc_ws, n_chks, H_loc);
                        k_l33_kda_tc_prep<<<dim3(n_chks, H_loc), 128, 0, e->stream>>>(
                            d_kda_q, d_kda_k, d_kda_v, d_kda_f, d_kda_b,
                            L.d_a_log, L.d_dt_bias, sb,
                            ts0, st_T, n_chks, H_loc, kda_lower_bound);
                        k_l33_kda_tc_scan<<<dim3(4u, H_loc), 128, 0, e->stream>>>(
                            sb, L.d_ssm_st, d_kda_y, ts0, st_T, n_chks, H_loc);
                        e->cur_launches += 2u;
                    }
                } else {
                    k_l33_kda_chunked_wy16<<<dim3(4u, H_loc), 128, 0, e->stream>>>(
                        d_kda_q, d_kda_k, d_kda_v, d_kda_f, d_kda_b,
                        L.d_a_log, L.d_dt_bias, L.d_ssm_st, d_kda_y,
                        M, H_loc, kda_lower_bound, nullptr);
                    e->cur_launches++;
                }

                const bool o_can_fused_q8 = (M <= 16u && e->d_xq8 != nullptr && dim_loc <= e->xq8_max_k &&
                                             (dim_loc & 63u) == 0u &&
                                             ((M <= 8u && L.kda_o_i4.valid()) || l33_is_affine8_g64(L.kda_o_proj)));
                if (o_can_fused_q8) {
                    k_l33_kda_gated_rmsnorm_q8<<<dim3(H_loc, M), 128, 0, e->stream>>>(
                        d_kda_y, d_kda_g, L.d_o_norm, nullptr,
                        e->d_xq8, e->d_xsc, e->d_xsum, M, H_loc, rms_eps, L.o_norm_stride);
                    e->cur_launches++;
                    e->prof_mark(be_engine::PB_QKV);
                    if (M <= 8u && L.kda_o_i4.valid()) {
                        l33_run_i4_q8(L.kda_o_i4, e->d_xq8, e->d_xsc, e->d_o, M, e->stream);
                    } else {
                        L33Affine8MultiParams mo{};
                        l33_add_affine8_proj(mo, L.kda_o_proj, e->d_o);
                        launch_l33_affine8_g64_multi_q8(mo, e->d_xq8, e->d_xsc, e->d_xsum, M, dim_loc, e->stream);
                    }
                    e->cur_launches++;
                } else {
                    k_l33_kda_gated_rmsnorm<<<dim3(H_loc, M), 128, 0, e->stream>>>(
                        d_kda_y, d_kda_g, L.d_o_norm, d_kda_y, M, H_loc, rms_eps, L.o_norm_stride);
                    e->cur_launches++;
                    e->prof_mark(be_engine::PB_QKV);
                    l33_invalidate_fp8_x(e);
                    run_linear(e, L.kda_o_proj, d_kda_y, e->d_o, M, true);
                }
                if (!frontier_allreduce_f32(e, e->d_o, static_cast<size_t>(M) * H, "l33_kda_o_ar")) return false;
            } else {
                /* ---- CSA-MLA Block ---- */
                e->prof_mark(be_engine::PB_QKV);
                const bool mla_fused8 = (M <= 16u && e->d_xq8 != nullptr && H <= e->xq8_max_k && (H & 63u) == 0u &&
                                         l33_is_affine8_g64(L.mla_q_a_proj) && l33_is_affine8_g64(L.mla_kv_a_proj));
                if (mla_fused8) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    L33Affine8MultiParams mp{};
                    l33_add_affine8_proj(mp, L.mla_q_a_proj,  d_mla_q_a);
                    l33_add_affine8_proj(mp, L.mla_kv_a_proj, d_mla_kv_a);
                    const bool g_in  = (L.mla_g_proj.kind != MAT_NONE && l33_is_affine8_g64(L.mla_g_proj));
                    const bool wk_in = (L.has_indexer && l33_is_affine8_g64(L.idx_wk));
                    const bool wg_in = (L.has_indexer && l33_is_affine8_g64(L.idx_wk_gate));
                    const bool wp_in = (L.has_indexer && may_need_csa && l33_is_affine8_g64(L.idx_weights_proj));
                    if (g_in)  l33_add_affine8_proj(mp, L.mla_g_proj,       d_mla_g);
                    if (wk_in) l33_add_affine8_proj(mp, L.idx_wk,           d_csa_wk);
                    if (wg_in) l33_add_affine8_proj(mp, L.idx_wk_gate,      d_csa_wkg);
                    if (wp_in) l33_add_affine8_proj(mp, L.idx_weights_proj, d_csa_idx_w);
                    launch_l33_affine8_g64_multi_q8(mp, e->d_xq8, e->d_xsc, e->d_xsum, M, H, e->stream);
                    e->cur_launches += 2u;
                    if (L.mla_g_proj.kind != MAT_NONE && !g_in) run_linear(e, L.mla_g_proj, e->d_norm, d_mla_g, M, true);
                    if (L.has_indexer && !wk_in) run_linear(e, L.idx_wk, e->d_norm, d_csa_wk, M, true);
                    if (L.has_indexer && !wg_in) run_linear(e, L.idx_wk_gate, e->d_norm, d_csa_wkg, M, true);
                    if (L.has_indexer && may_need_csa && !wp_in) run_linear(e, L.idx_weights_proj, e->d_norm, d_csa_idx_w, M, true);
                } else {
                    run_linear(e, L.mla_q_a_proj, e->d_norm, d_mla_q_a, M, true);
                    run_linear(e, L.mla_kv_a_proj, e->d_norm, d_mla_kv_a, M, true);
                    if (L.mla_g_proj.kind != MAT_NONE) {
                        run_linear(e, L.mla_g_proj, e->d_norm, d_mla_g, M, true);
                    }
                    if (L.has_indexer) {
                        run_linear(e, L.idx_wk,      e->d_norm, d_csa_wk,  M, true);
                        run_linear(e, L.idx_wk_gate, e->d_norm, d_csa_wkg, M, true);
                        if (may_need_csa) {
                            run_linear(e, L.idx_weights_proj, e->d_norm, d_csa_idx_w, M, true);
                        }
                    }
                }

                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_mla_q_a, L.d_q_a_norm, d_mla_q_a, M, q_lora, rms_eps, 0u);
                k_eng_rmsnorm_strided<<<M, 256, 0, e->stream>>>(
                    d_mla_kv_a, L.d_kv_a_norm, d_mla_c_kv, M, kMlaKvLora, kMlaKvLora + kMlaQkRope, rms_eps);
                e->cur_launches += 2u;

                l33_invalidate_fp8_x(e);
                if (M <= 16u && e->d_xq8 != nullptr && q_lora <= e->xq8_max_k && (q_lora & 63u) == 0u &&
                    l33_is_affine8_g64(L.mla_q_b_proj)) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_mla_q_a, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, q_lora, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    L33Affine8MultiParams mqb{};
                    l33_add_affine8_proj(mqb, L.mla_q_b_proj, d_mla_q_b);
                    const bool iq_in = (L.has_indexer && may_need_csa && l33_is_affine8_g64(L.idx_wq_b));
                    if (iq_in) l33_add_affine8_proj(mqb, L.idx_wq_b, d_csa_qix);
                    launch_l33_affine8_g64_multi_q8(mqb, e->d_xq8, e->d_xsc, e->d_xsum, M, q_lora, e->stream);
                    e->cur_launches += 2u;
                    if (L.has_indexer && may_need_csa && !iq_in) run_linear(e, L.idx_wq_b, d_mla_q_a, d_csa_qix, M, true);
                } else {
                    run_linear(e, L.mla_q_b_proj, d_mla_q_a, d_mla_q_b, M, true);
                    if (L.has_indexer && may_need_csa) {
                        run_linear(e, L.idx_wq_b, d_mla_q_a, d_csa_qix, M, true);
                    }
                }

                e->prof_mark(be_engine::PB_ATTN_KV);
                /* Interleaved RoPE on trailing-64 of q_b & k_pe */
                k_l33_rope_interleaved<<<dim3((H_loc + 3u) / 4u, M), 128, 0, e->stream>>>(
                    d_mla_q_b, nullptr, M, H_loc, kMlaQkHead, kMlaQkNope, kMlaQkRope, start_pos, d_start_pos, rope_theta);
                k_l33_rope_interleaved<<<dim3(1u, M), 128, 0, e->stream>>>(
                    d_mla_kv_a, nullptr, M, 1u, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope, start_pos, d_start_pos, rope_theta);
                /* Append latent KV (BF16 or FP8 c_kv + lossless BF16 k_pe) */
                if (use_bf16_kv) {
                    k_l33_mla_kv_write_bf16<<<dim3(1u, M), 256, 0, e->stream>>>(
                        d_mla_c_kv, d_mla_kv_a + kMlaKvLora,
                        L.d_c_kv_bf16, L.d_k_pe_bf16,
                        M, start_pos, 0u, d_start_pos,
                        kMlaKvLora, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope);
                } else {
                    k_l33_mla_kv_write_fp8<<<dim3(18u, M), 32, 0, e->stream>>>(
                        d_mla_c_kv, d_mla_kv_a + kMlaKvLora,
                        L.d_c_kv_fp8, L.d_c_kv_scale,
                        nullptr, nullptr, L.d_k_pe_bf16,
                        M, start_pos, 0u, d_start_pos,
                        kMlaKvLora, kMlaKvLora + kMlaQkRope);
                }
                /* Q absorption into latent space */
                k_l33_mla_q_absorb<<<dim3(4u, H_loc, (M + 3u) / 4u), 128, 0, e->stream>>>(
                    d_mla_q_b, L.d_w_kc_bf16, d_mla_q_abs, M, H_loc, kMlaQkHead);
                e->cur_launches += 4u;

                /* CSA 4-token block pooling + optional sparse Top-512 selection */
                const int32_t* topk_ptr = nullptr;
                if (L.has_indexer) {
                    if (d_start_pos == nullptr && M >= 16u) {
                        const uint32_t head_rem = (4u - (start_pos & 3u)) & 3u;
                        const uint32_t h_cnt = std::min(head_rem, M);
                        if (h_cnt > 0u) {
                            k_l33_csa_pool_block4_stream<<<1, 128, 0, e->stream>>>(
                                d_csa_wk, d_csa_wkg, L.d_idx_ape, L.d_idx_k_norm_w, L.d_idx_k_norm_b,
                                L.d_csa_k_stage, L.d_csa_kg_stage, L.d_csa_k_blk,
                                start_pos, h_cnt, max_blocks, nullptr, rms_eps, rope_theta);
                            e->cur_launches++;
                        }
                        const uint32_t mid_rem = M - h_cnt;
                        const uint32_t n_full = mid_rem >> 2u;
                        if (n_full > 0u) {
                            k_l33_csa_pool_block4<<<n_full, 128, 0, e->stream>>>(
                                d_csa_wk  + static_cast<size_t>(h_cnt) * kCsaIdxDim,
                                d_csa_wkg + static_cast<size_t>(h_cnt) * kCsaIdxDim,
                                L.d_idx_ape, L.d_idx_k_norm_w, L.d_idx_k_norm_b, L.d_csa_k_blk,
                                (start_pos + h_cnt) >> 2u, n_full, max_blocks, rms_eps, rope_theta);
                            e->cur_launches++;
                        }
                        const uint32_t tail_off = h_cnt + (n_full << 2u);
                        const uint32_t tail_cnt = M - tail_off;
                        if (tail_cnt > 0u) {
                            k_l33_csa_pool_block4_stream<<<1, 128, 0, e->stream>>>(
                                d_csa_wk  + static_cast<size_t>(tail_off) * kCsaIdxDim,
                                d_csa_wkg + static_cast<size_t>(tail_off) * kCsaIdxDim,
                                L.d_idx_ape, L.d_idx_k_norm_w, L.d_idx_k_norm_b,
                                L.d_csa_k_stage, L.d_csa_kg_stage, L.d_csa_k_blk,
                                start_pos + tail_off, tail_cnt, max_blocks, nullptr, rms_eps, rope_theta);
                            e->cur_launches++;
                        }
                    } else {
                        k_l33_csa_pool_block4_stream<<<1, 128, 0, e->stream>>>(
                            d_csa_wk, d_csa_wkg, L.d_idx_ape, L.d_idx_k_norm_w, L.d_idx_k_norm_b,
                            L.d_csa_k_stage, L.d_csa_kg_stage, L.d_csa_k_blk,
                            start_pos, M, max_blocks, d_start_pos, rms_eps, rope_theta);
                        e->cur_launches++;
                    }

                    if (may_need_csa) {
                        /* Leading-64 interleaved RoPE on Q_ix [M, 32, 128] */
                        k_l33_rope_interleaved<<<dim3((kCsaIdxHeads + 3u) / 4u, M), 128, 0, e->stream>>>(
                            d_csa_qix, nullptr, M, kCsaIdxHeads, kCsaIdxDim, 0u, kMlaQkRope, start_pos, d_start_pos, rope_theta);
                        if (M <= 4u && max_blocks >= 1024u) {
                            const uint32_t act_blks = (d_start_pos == nullptr)
                                ? std::min(max_blocks, std::max<uint32_t>(1u, (start_pos + M) >> 2u))
                                : max_blocks;
                            k_l33_csa_score_blocks<<<dim3((act_blks + 3u) / 4u, M), 128, 0, e->stream>>>(
                                d_csa_qix, d_csa_idx_w, L.d_csa_k_blk, d_csa_scores,
                                start_pos, M, max_blocks, d_start_pos, 0u, rope_theta);
                            k_l33_csa_select_topk512<<<M, 256, 0, e->stream>>>(
                                d_csa_scores, d_csa_topk, start_pos, M, max_blocks, d_start_pos);
                            e->cur_launches += 3u;
                        } else {
                            k_l33_csa_score_topk512<<<M, 256, 0, e->stream>>>(
                                d_csa_qix, d_csa_idx_w, L.d_csa_k_blk, d_csa_scores, d_csa_topk,
                                start_pos, M, max_blocks, d_start_pos, 0u, rope_theta);
                            e->cur_launches += 2u;
                        }
                        topk_ptr = d_csa_topk;
                    }
                }

                /* Absorbed CSA-MLA SDPA:
                 *   - M > 16 && H_loc%16==0: BF16 TC FlashAttention (mma.sync.aligned.m16n8k16!)
                 *   - M <= 16 && ctx >= 64:  Multi-CTA Split-KV Decode (constant n_splits=16 -> 0-ULP M=1==M=5!)
                 *   - Fallback: single-CTA scalar SDPA */
                if (M > 16u && (H_loc & 15u) == 0u) {
                    k_l33_mla_sdpa_csa_tc<<<dim3(M, H_loc >> 4u), 256, 0, e->stream>>>(
                        d_mla_q_abs, d_mla_q_b + kMlaQkNope,
                        use_bf16_kv ? L.d_c_kv_bf16 : nullptr, L.d_k_pe_bf16,
                        use_bf16_kv ? nullptr : L.d_c_kv_fp8, use_bf16_kv ? nullptr : L.d_c_kv_scale,
                        topk_ptr, d_mla_attn_lat,
                        M, H_loc, start_pos, d_start_pos, mla_scale, kMlaQkHead);
                    e->cur_launches++;
                } else if (M <= 16u && (d_start_pos != nullptr || start_pos + M >= 64u) && ensure_mla_splitk_scratch(M)) {
                    const uint32_t n_sp = kMlaSplitKMax; /* constant 16 across M=1..16 -> strict 0-ULP parity! */
                    k_l33_mla_sdpa_csa_splitk_part<<<dim3(H_loc, n_sp, M), 128, 0, e->stream>>>(
                        d_mla_q_abs, d_mla_q_b + kMlaQkNope,
                        use_bf16_kv ? L.d_c_kv_bf16 : nullptr, L.d_k_pe_bf16,
                        use_bf16_kv ? nullptr : L.d_c_kv_fp8, use_bf16_kv ? nullptr : L.d_c_kv_scale,
                        topk_ptr, d_mla_sp_o, d_mla_sp_m, d_mla_sp_l,
                        M, H_loc, n_sp, start_pos, d_start_pos, mla_scale, kMlaQkHead);
                    k_l33_mla_sdpa_csa_splitk_reduce<<<dim3(H_loc, M), 128, 0, e->stream>>>(
                        d_mla_sp_o, d_mla_sp_m, d_mla_sp_l, d_mla_attn_lat, M, H_loc, n_sp);
                    e->cur_launches += 2u;
                } else {
                    k_l33_mla_sdpa_csa<<<dim3(H_loc, M), 128, 0, e->stream>>>(
                        d_mla_q_abs, d_mla_q_b + kMlaQkNope,
                        use_bf16_kv ? L.d_c_kv_bf16 : nullptr, L.d_k_pe_bf16,
                        use_bf16_kv ? nullptr : L.d_c_kv_fp8, use_bf16_kv ? nullptr : L.d_c_kv_scale,
                        nullptr, nullptr,
                        topk_ptr, d_mla_attn_lat,
                        M, H_loc, start_pos, d_start_pos, mla_scale,
                        kMlaQkHead, kMlaKvLora, kMlaQkRope);
                    e->cur_launches++;
                }

                /* V Unembed + Head-Wise Scalar Gate -> d_mla_o_heads [M, H_loc * 128] */
                k_l33_mla_v_unembed_scalar_gate<<<dim3(32u, H_loc, (M + 3u) / 4u), 128, 0, e->stream>>>(
                    d_mla_attn_lat, L.d_w_vc_bf16,
                    (L.mla_g_proj.kind != MAT_NONE) ? d_mla_g : nullptr,
                    d_mla_o_heads, M, H_loc, H_loc, 0u);
                e->cur_launches++;

                e->prof_mark(be_engine::PB_QKV);
                l33_invalidate_fp8_x(e);
                if (M <= 16u && e->d_xq8 != nullptr && (H_loc * kMlaVDim) <= e->xq8_max_k &&
                    l33_is_affine8_g64(L.mla_dense)) {
                    const uint32_t ok = H_loc * kMlaVDim;
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_mla_o_heads, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, ok, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    L33Affine8MultiParams md{};
                    l33_add_affine8_proj(md, L.mla_dense, e->d_o);
                    launch_l33_affine8_g64_multi_q8(md, e->d_xq8, e->d_xsc, e->d_xsum, M, ok, e->stream);
                    e->cur_launches += 2u;
                } else {
                    run_linear(e, L.mla_dense, d_mla_o_heads, e->d_o, M, true);
                }
                if (!frontier_allreduce_f32(e, e->d_o, static_cast<size_t>(M) * H, "l33_mla_o_ar")) return false;
            }

            /* Residual #1 + Post-Attention RMSNorm -> e->d_norm [M, H] */
            e->prof_mark(be_engine::PB_NORM_HC);
            k_eng_add_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                e->d_x, e->d_o, L.d_post_attn_norm, e->d_norm, M, H, 1.0f, rms_eps, 0u);
            e->cur_launches++;
            l33_invalidate_fp8_x(e);

            /* ---- MLP / MoE Block ---- */
            e->prof_mark(be_engine::PB_MOE_MLP);
            if (!L.is_moe) {
                /* L0..3 Dense MLP (I=10240, unclamped SwiGLU) */
                if (M <= 16u && e->d_xq8 != nullptr && H <= e->xq8_max_k &&
                    l33_is_affine8_g64(L.dense_gate) && l33_is_affine8_g64(L.dense_up)) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    L33Affine8MultiParams mgu{};
                    l33_add_affine8_proj(mgu, L.dense_gate, e->d_gate);
                    l33_add_affine8_proj(mgu, L.dense_up,   e->d_up);
                    launch_l33_affine8_g64_multi_q8(mgu, e->d_xq8, e->d_xsc, e->d_xsum, M, H, e->stream);
                    e->cur_launches += 2u;
                } else {
                    run_linear(e, L.dense_gate, e->d_norm, e->d_gate, M, false);
                    run_linear(e, L.dense_up,   e->d_norm, e->d_up,   M, false);
                }
                k_l33_clamped_swiglu<<<dim3((dense_inter_loc + 255u) / 256u, M), 256, 0, e->stream>>>(
                    e->d_gate, e->d_up, e->d_act, M, dense_inter_loc, L.swiglu_limit);
                e->cur_launches++;
                l33_invalidate_fp8_x(e);
                if (M <= 16u && e->d_xq8 != nullptr && dense_inter_loc <= e->xq8_max_k &&
                    l33_is_affine8_g64(L.dense_down)) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_act, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, dense_inter_loc, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    L33Affine8MultiParams mdn{};
                    l33_add_affine8_proj(mdn, L.dense_down, e->d_down);
                    launch_l33_affine8_g64_multi_q8(mdn, e->d_xq8, e->d_xsc, e->d_xsum, M, dense_inter_loc, e->stream);
                    e->cur_launches += 2u;
                } else {
                    run_linear(e, L.dense_down, e->d_act, e->d_down, M, false);
                }
                if (!frontier_allreduce_f32(e, e->d_down, static_cast<size_t>(M) * H, "l33_dense_down_ar")) return false;
            } else {
                /* L4..71 Sparse MoE: 512E top-8 (8G/4G scale=2.5) + 1 Shared Expert */
                const Moe3DActKind act_k = (L.swiglu_limit > 0.0f) ? ACT_POSTSILU_CLAMP10 : ACT_SWIGLU;
                if (!L.moe_is_bf16) {
                    run_moe3d_forward(
                        e, L.moe_router, L.d_expert_bias,
                        L.moe_gate, L.moe_up, L.moe_down,
                        e->d_norm, e->d_norm, e->d_down,
                        moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                        M, moe_num_experts, moe_top_k,
                        ROUTE_SIGMOID_GROUP_TOPK, moe_n_group, moe_topk_group, moe_route_scale,
                        act_k, L.swiglu_limit, L.ep_start, L.ep_end);
                } else {
                    const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                    if (need_lg > e->moe_grp_logits_cap) {
                        if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                        cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float));
                        e->moe_grp_logits_cap = need_lg;
                    }
                    run_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M, true);
                    frontier_ensure_moe3d_scratch(
                        e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                        M, moe_top_k, H, L.moe_gate_bf16.N, false, false, false, false);
                    k_moe3d_route_batch<<<M, 256, 0, e->stream>>>(
                        e->d_moe_grp_logits, L.d_expert_bias, moe_sc.d_top_ids, moe_sc.d_top_w,
                        M, moe_num_experts, moe_top_k,
                        static_cast<uint32_t>(ROUTE_SIGMOID_GROUP_TOPK), moe_n_group, moe_topk_group, moe_route_scale);
                    k_l33rt_moe3d_bf16_gu_act<<<dim3((L.moe_gate_bf16.N + 3u) / 4u, M * moe_top_k), 128, 0, e->stream>>>(
                        L.moe_gate_bf16.d_w, L.moe_up_bf16.d_w, moe_sc.d_top_ids, e->d_norm, moe_sc.d_act,
                        M, moe_top_k, L.moe_gate_bf16.E, L.moe_gate_bf16.N, L.moe_gate_bf16.K,
                        L.moe_gate_bf16.eff_stride_n(), L.moe_gate_bf16.row_offset,
                        L.moe_up_bf16.eff_stride_n(), L.moe_up_bf16.row_offset,
                        static_cast<uint32_t>(act_k), L.swiglu_limit, L.ep_start, L.ep_end);
                    k_l33rt_moe3d_bf16_down_combine<<<dim3((H + 3u) / 4u, M), 128, 0, e->stream>>>(
                        L.moe_down_bf16.d_w, moe_sc.d_top_ids, moe_sc.d_top_w, moe_sc.d_act, e->d_down,
                        M, moe_top_k, L.moe_down_bf16.E, H, L.moe_down_bf16.K, L.ep_start, L.ep_end);
                    e->cur_launches += 3u;
                }

                /* Shared expert (run AFTER run_moe3d_forward since M>=17 MoE prefill reuses e->d_gate/up/act/o!) */
                if (L.has_shared && (!L.shared_owner_only || tp_rank == 0u)) {
                    const uint32_t sh_loc = L.shared_gate.N;
                    l33_invalidate_fp8_x(e);
                    if (M <= 16u && e->d_xq8 != nullptr && H <= e->xq8_max_k &&
                        l33_is_affine8_g64(L.shared_gate) && l33_is_affine8_g64(L.shared_up)) {
                        bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                            e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                        L33Affine8MultiParams msh{};
                        l33_add_affine8_proj(msh, L.shared_gate, e->d_gate);
                        l33_add_affine8_proj(msh, L.shared_up,   e->d_up);
                        launch_l33_affine8_g64_multi_q8(msh, e->d_xq8, e->d_xsc, e->d_xsum, M, H, e->stream);
                        e->cur_launches += 2u;
                    } else {
                        run_linear(e, L.shared_gate, e->d_norm, e->d_gate, M, false);
                        run_linear(e, L.shared_up,   e->d_norm, e->d_up,   M, false);
                    }
                    k_l33_clamped_swiglu<<<dim3((sh_loc + 255u) / 256u, M), 256, 0, e->stream>>>(
                        e->d_gate, e->d_up, e->d_act, M, sh_loc, L.swiglu_limit);
                    e->cur_launches++;
                    l33_invalidate_fp8_x(e);
                    if (M <= 16u && e->d_xq8 != nullptr && sh_loc <= e->xq8_max_k &&
                        l33_is_affine8_g64(L.shared_down)) {
                        bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                            e->d_act, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, sh_loc, 1e-6f, 0u, 0u, 0u, e->stream, true);
                        L33Affine8MultiParams msd{};
                        l33_add_affine8_proj(msd, L.shared_down, e->d_o);
                        launch_l33_affine8_g64_multi_q8(msd, e->d_xq8, e->d_xsc, e->d_xsum, M, sh_loc, e->stream);
                        e->cur_launches += 2u;
                    } else {
                        run_linear(e, L.shared_down, e->d_act, e->d_o, M, false);
                    }
                    const size_t tot_h = static_cast<size_t>(M) * H;
                    k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        e->d_down, e->d_o, tot_h);
                    e->cur_launches++;
                }

                /* ONE single AllReduce for routed_local + shared_local! */
                if (!frontier_allreduce_f32(e, e->d_down, static_cast<size_t>(M) * H, "l33_moe_ar")) return false;
            }

            /* Residual #2 */
            e->prof_mark(be_engine::PB_NORM_HC);
            {
                const size_t tot_h = static_cast<size_t>(M) * H;
                k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    e->d_x, e->d_down, tot_h);
                e->cur_launches++;
            }

            /* Capture pre-norm residual taps after layers {55, 63, 71} for DSpark */
            if (dspark_loaded) {
                for (int t = 0; t < 3; ++t) {
                    if (li == dsp_tap_layers[t]) {
                        cudaMemcpyAsync(d_tap[t], e->d_x, static_cast<size_t>(M) * H * sizeof(float),
                                        cudaMemcpyDeviceToDevice, e->stream);
                    }
                }
            }
        }
        if (dspark_loaded) last_tap_M = M;
        l33_invalidate_fp8_x(e);

        /* 3. Final RMSNorm + LM Head Argmax on last row when requested */
        if (compute_logits) {
            e->prof_mark(be_engine::PB_NORM_HC);
            const float* last_x = e->d_x + static_cast<size_t>(M - 1u) * H;
            k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(last_x, e->d_final_norm, e->d_norm, 1u, H, rms_eps, 0u);
            e->cur_launches++;
            e->prof_mark(be_engine::PB_LM_HEAD);
            run_lm_head_argmax(e, e->d_norm, 1u);
        }
        e->prof_mark(be_engine::PB_NONE);
        return true;
    }

    /* ========================================================================
     * Public Interface: dspark_commit_taps()
     * ======================================================================== */

    void dspark_commit_taps(be_engine* e, uint32_t start_pos, uint32_t M) {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;

        if (!e || !dspark_loaded || M == 0u || !d_tap[0] || !d_tap[1] || !d_tap[2]) return;
        if (M > last_tap_M) M = last_tap_M;
        if (M == 0u) return;

        uint32_t tap_off = 0u;
        if (M > dsp_swa_window) {
            const uint32_t drop = M - dsp_swa_window;
            tap_off   += drop;
            start_pos += drop;
            M          = dsp_swa_window;
        }

        const uint32_t max_chunk = std::min<uint32_t>(kDspCommitChunk, std::max<uint32_t>(e->max_m, 16u));
        const uint32_t cat_dim = 3u * H;
        const uint32_t cat_loc = dsp_target_proj_sharded ? (cat_dim / tp_ws) : cat_dim;
        const uint32_t cat_c0  = dsp_target_proj_sharded ? (tp_rank * cat_loc) : 0u;

        for (uint32_t off = 0u; off < M; off += max_chunk) {
            const uint32_t n = std::min(max_chunk, M - off);
            const uint32_t row_off = tap_off + off;
            const uint32_t cur_pos = start_pos + off;

            /* 1. Concat [h55, h63, h71] -> d_dsp_cat [n, 12288] */
            k_l33_dspark_concat3<<<dim3((H + 255u) / 256u, n), 256, 0, e->stream>>>(
                d_tap[0] + static_cast<size_t>(row_off) * H,
                d_tap[1] + static_cast<size_t>(row_off) * H,
                d_tap[2] + static_cast<size_t>(row_off) * H,
                d_dsp_cat, n, H);
            e->cur_launches++;

            /* 2. Project target_proj -> RMSNorm(target_norm) -> d_dsp_ctx [n, 4096] */
            const float* tp_in = d_dsp_cat;
            if (dsp_target_proj_sharded) {
                k_l33rt_slice_cols_f32<<<dim3((cat_loc + 255u) / 256u, n), 256, 0, e->stream>>>(
                    d_dsp_cat, d_dsp_cat_slice, n, cat_dim, cat_c0, cat_loc);
                e->cur_launches++;
                tp_in = d_dsp_cat_slice;
            }
            l33_invalidate_fp8_x(e);
            if (n <= 8u && e->d_xq8 != nullptr && cat_loc <= e->xq8_max_k && dsp_target_proj_i4.valid()) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    tp_in, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, n, cat_loc, 1e-6f, 0u, 0u, 0u, e->stream, true);
                l33_run_i4_q8(dsp_target_proj_i4, e->d_xq8, e->d_xsc, d_dsp_ctx, n, e->stream);
                e->cur_launches += 2u;
            } else {
                run_linear(e, dsp_target_proj, tp_in, d_dsp_ctx, n, true);
            }
            if (dsp_target_proj_sharded) {
                if (!frontier_allreduce_f32(e, d_dsp_ctx, static_cast<size_t>(n) * H, "dsp_tproj_ar")) return;
            }
            k_eng_rmsnorm_rows<<<n, 256, 0, e->stream>>>(d_dsp_ctx, d_dsp_target_norm, d_dsp_ctx, n, H, dsp_rms_eps, 0u);
            e->cur_launches++;
            l33_invalidate_fp8_x(e);

            /* 3. Append projected target KV into all 3 DSpark SWA-2048 circular rings */
            const bool can_i4_kva = (n <= 8u && e->d_xq8 != nullptr && H <= e->xq8_max_k &&
                                     !dsp_layers.empty() && dsp_layers[0].kv_a_i4.valid());
            if (can_i4_kva) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_dsp_ctx, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, n, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                e->cur_launches++;
            }
            for (uint32_t li = 0u; li < dsp_num_layers; ++li) {
                DsparkLayer& dl = dsp_layers[li];
                if (can_i4_kva && dl.kv_a_i4.valid()) {
                    l33_run_i4_q8(dl.kv_a_i4, e->d_xq8, e->d_xsc, d_dsp_kv_a, n, e->stream);
                    e->cur_launches++;
                } else {
                    run_linear(e, dl.kv_a_proj, d_dsp_ctx, d_dsp_kv_a, n, true);
                }
                k_eng_rmsnorm_strided<<<n, 256, 0, e->stream>>>(
                    d_dsp_kv_a, dl.d_kv_a_norm, d_dsp_c_kv, n, kMlaKvLora, kMlaKvLora + kMlaQkRope, dsp_rms_eps);
                k_l33_rope_interleaved<<<dim3(1u, n), 128, 0, e->stream>>>(
                    d_dsp_kv_a, nullptr, n, 1u, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope, cur_pos, nullptr, dsp_rope_theta);
                if (use_bf16_kv) {
                    k_l33_mla_kv_write_bf16<<<dim3(1u, n), 256, 0, e->stream>>>(
                        d_dsp_c_kv, d_dsp_kv_a + kMlaKvLora,
                        dl.d_c_kv_bf16, dl.d_k_pe_bf16,
                        n, cur_pos, dsp_swa_window, nullptr,
                        kMlaKvLora, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope);
                } else {
                    k_l33_mla_kv_write_fp8<<<dim3(18u, n), 32, 0, e->stream>>>(
                        d_dsp_c_kv, d_dsp_kv_a + kMlaKvLora,
                        dl.d_c_kv_fp8, dl.d_c_kv_scale,
                        nullptr, nullptr, dl.d_k_pe_bf16,
                        n, cur_pos, dsp_swa_window, nullptr,
                        kMlaKvLora, kMlaKvLora + kMlaQkRope);
                }
                e->cur_launches += 3u;
            }
        }
        dsp_kv_len = start_pos + M;
        l33_invalidate_fp8_x(e);
    }

    /* ========================================================================
     * Public Interface: dspark_propose()
     * ======================================================================== */

    bool dspark_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        using namespace bloodengine::spark::moe3d;

        out_draft.clear();
        if (!e || !dspark_loaded || K == 0u || dsp_block_size < 2u) return false;

        const uint32_t B = dsp_block_size; /* 5: [anchor, gMASK, gMASK, gMASK, gMASK] */
        const uint32_t n_slots = std::min(K, B); /* Slot s in [0..n_slots-1] predicts draft[s] (token pos+1+s)! */
        const uint32_t kv_len = std::min(pos, dsp_kv_len);
        const bool can_i4_dsp = (B <= 8u && e->d_xq8 != nullptr && H <= e->xq8_max_k);

        /* 1. Upload [anchor_tok, gMASK, gMASK, gMASK, gMASK] & seed prev_tok = anchor_tok */
        int32_t h_blk_ids[16];
        h_blk_ids[0] = anchor_tok;
        for (uint32_t i = 1u; i < B; ++i) h_blk_ids[i] = dsp_mask_tok;
        cudaMemcpyAsync(d_dsp_ids, h_blk_ids, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(d_dsp_prev_tok, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

        /* 2. Shared target token embedding -> d_dsp_h [B, H] */
        l33_embed_lookup(e, d_dsp_ids, d_dsp_h, B, H);
        l33_invalidate_fp8_x(e);

        /* 3. Run 3 Bidirectional+SWA-2048 MLA + 128E MoE DSpark Layers */
        for (uint32_t li = 0u; li < dsp_num_layers; ++li) {
            DsparkLayer& dl = dsp_layers[li];

            k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(d_dsp_h, dl.d_in_norm, d_dsp_norm, B, H, dsp_rms_eps, 0u);
            e->cur_launches++;
            l33_invalidate_fp8_x(e);

            /* MLA Q & non-destructive block KV (uses zero-drift INT4-g32 shadow when available!) */
            if (can_i4_dsp && dl.kv_a_i4.valid() && dl.q_a_i4.valid()) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_dsp_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                l33_run_i4_q8(dl.kv_a_i4, e->d_xq8, e->d_xsc, d_dsp_kv_a, B, e->stream);
                l33_run_i4_q8(dl.q_a_i4,  e->d_xq8, e->d_xsc, d_dsp_q_a,  B, e->stream);
                e->cur_launches += 3u;
                if (dl.g_proj.kind != MAT_NONE) run_linear(e, dl.g_proj, d_dsp_norm, d_dsp_g, B, true);
                k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(d_dsp_q_a, dl.d_q_a_norm, d_dsp_q_a, B, dsp_q_lora, dsp_rms_eps, 0u);
                k_eng_rmsnorm_strided<<<B, 256, 0, e->stream>>>(
                    d_dsp_kv_a, dl.d_kv_a_norm, d_dsp_blk_c_kv, B, kMlaKvLora, kMlaKvLora + kMlaQkRope, dsp_rms_eps);
                e->cur_launches += 2u;
                if (dl.q_b_i4.valid() && dsp_q_lora <= e->xq8_max_k) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_dsp_q_a, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, dsp_q_lora, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    l33_run_i4_q8(dl.q_b_i4, e->d_xq8, e->d_xsc, d_dsp_q_b, B, e->stream);
                    e->cur_launches += 2u;
                } else {
                    l33_invalidate_fp8_x(e);
                    run_linear(e, dl.q_b_proj, d_dsp_q_a, d_dsp_q_b, B, true);
                }
            } else {
                run_linear(e, dl.kv_a_proj, d_dsp_norm, d_dsp_kv_a, B, true);
                if (dl.g_proj.kind != MAT_NONE) {
                    run_linear(e, dl.g_proj, d_dsp_norm, d_dsp_g, B, true);
                }
                if (dl.q_a_proj.kind != MAT_NONE) {
                    run_linear(e, dl.q_a_proj, d_dsp_norm, d_dsp_q_a, B, true);
                    k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(d_dsp_q_a, dl.d_q_a_norm, d_dsp_q_a, B, dsp_q_lora, dsp_rms_eps, 0u);
                    e->cur_launches++;
                } else {
                    run_linear(e, dl.q_proj, d_dsp_norm, d_dsp_q_b, B, true);
                }
                k_eng_rmsnorm_strided<<<B, 256, 0, e->stream>>>(
                    d_dsp_kv_a, dl.d_kv_a_norm, d_dsp_blk_c_kv, B, kMlaKvLora, kMlaKvLora + kMlaQkRope, dsp_rms_eps);
                e->cur_launches++;

                if (dl.q_a_proj.kind != MAT_NONE) {
                    l33_invalidate_fp8_x(e);
                    run_linear(e, dl.q_b_proj, d_dsp_q_a, d_dsp_q_b, B, true);
                }
            }

            /* Interleaved RoPE at positions [pos .. pos + B - 1] */
            k_l33_rope_interleaved<<<dim3((dsp_h_loc + 3u) / 4u, B), 128, 0, e->stream>>>(
                d_dsp_q_b, nullptr, B, dsp_h_loc, kMlaQkHead, kMlaQkNope, kMlaQkRope, pos, nullptr, dsp_rope_theta);
            k_l33_rope_interleaved<<<dim3(1u, B), 128, 0, e->stream>>>(
                d_dsp_kv_a, nullptr, B, 1u, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope, pos, nullptr, dsp_rope_theta);
            k_l33rt_slice_cols_f32<<<dim3(1u, B), 64, 0, e->stream>>>(
                d_dsp_kv_a, d_dsp_blk_k_pe, B, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope);
            k_l33_mla_q_absorb<<<dim3(4u, dsp_h_loc, (B + 3u) / 4u), 128, 0, e->stream>>>(
                d_dsp_q_b, dl.d_w_kc_bf16, d_dsp_q_abs, B, dsp_h_loc, kMlaQkHead);

            /* Non-destructive Bidirectional B-token + SWA-2048 Committed Ring Absorbed SDPA */
            k_l33_mla_sdpa_dspark_swa<<<dim3(dsp_h_loc, B), 128, 0, e->stream>>>(
                d_dsp_q_abs, d_dsp_q_b + kMlaQkNope,
                use_bf16_kv ? dl.d_c_kv_bf16 : nullptr, dl.d_k_pe_bf16,
                use_bf16_kv ? nullptr : dl.d_c_kv_fp8, use_bf16_kv ? nullptr : dl.d_c_kv_scale,
                nullptr, nullptr,
                d_dsp_attn_lat,
                B, dsp_h_loc, kv_len, dsp_swa_window, nullptr,
                d_dsp_blk_c_kv, d_dsp_blk_k_pe,
                mla_scale, kMlaQkHead, kMlaKvLora, kMlaQkRope);

            k_l33_mla_v_unembed_scalar_gate<<<dim3(32u, dsp_h_loc, (B + 3u) / 4u), 128, 0, e->stream>>>(
                d_dsp_attn_lat, dl.d_w_vc_bf16,
                (dl.g_proj.kind != MAT_NONE) ? d_dsp_g : nullptr,
                d_dsp_o_heads, B, dsp_h_loc, dsp_h_loc, 0u);
            e->cur_launches += 6u;

            l33_invalidate_fp8_x(e);
            if (can_i4_dsp && dl.dense_i4.valid() && (dsp_h_loc * kMlaVDim) <= e->xq8_max_k) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_dsp_o_heads, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, dsp_h_loc * kMlaVDim, 1e-6f, 0u, 0u, 0u, e->stream, true);
                l33_run_i4_q8(dl.dense_i4, e->d_xq8, e->d_xsc, d_dsp_o, B, e->stream);
                e->cur_launches += 2u;
            } else {
                run_linear(e, dl.dense, d_dsp_o_heads, d_dsp_o, B, true);
            }
            if (!frontier_allreduce_f32(e, d_dsp_o, static_cast<size_t>(B) * H, "dsp_o_ar")) return false;

            k_eng_add_rmsnorm_rows<<<B, 256, 0, e->stream>>>(
                d_dsp_h, d_dsp_o, dl.d_post_attn_norm, d_dsp_norm, B, H, 1.0f, dsp_rms_eps, 0u);
            e->cur_launches++;
            l33_invalidate_fp8_x(e);

            /* DSpark MLP (128E top-4 MoE + optional shared expert, or dense fallback) */
            if (dl.is_moe) {
                const Moe3DActKind act_k = (dl.swiglu_limit > 0.0f) ? ACT_POSTSILU_CLAMP10 : ACT_SWIGLU;
                if (!dl.moe_is_bf16) {
                    run_moe3d_forward(
                        e, dl.moe_router, dl.d_expert_bias,
                        dl.moe_gate, dl.moe_up, dl.moe_down,
                        d_dsp_norm, d_dsp_norm, d_dsp_down,
                        dsp_moe_sc, dsp_cap_rg, dsp_cap_ru, dsp_cap_act, dsp_cap_ar, dsp_cap_ut, dsp_cap_ids,
                        B, dsp_num_experts, dsp_top_k,
                        dsp_route_kind, dsp_n_group, dsp_topk_group, dsp_route_scale,
                        act_k, dl.swiglu_limit, dl.ep_start, dl.ep_end);
                } else {
                    const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(B, e->alloc_m_rows)) * dsp_num_experts;
                    if (need_lg > e->moe_grp_logits_cap) {
                        if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                        cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float));
                        e->moe_grp_logits_cap = need_lg;
                    }
                    run_linear(e, dl.moe_router, d_dsp_norm, e->d_moe_grp_logits, B, true);
                    frontier_ensure_moe3d_scratch(
                        e, dsp_moe_sc, dsp_cap_rg, dsp_cap_ru, dsp_cap_act, dsp_cap_ar, dsp_cap_ut, dsp_cap_ids,
                        B, dsp_top_k, H, dl.moe_gate_bf16.N, false, false, false, false);
                    k_moe3d_route_batch<<<B, 256, 0, e->stream>>>(
                        e->d_moe_grp_logits, dl.d_expert_bias, dsp_moe_sc.d_top_ids, dsp_moe_sc.d_top_w,
                        B, dsp_num_experts, dsp_top_k,
                        static_cast<uint32_t>(dsp_route_kind), dsp_n_group, dsp_topk_group, dsp_route_scale);
                    k_l33rt_moe3d_bf16_gu_act<<<dim3((dl.moe_gate_bf16.N + 3u) / 4u, B * dsp_top_k), 128, 0, e->stream>>>(
                        dl.moe_gate_bf16.d_w, dl.moe_up_bf16.d_w, dsp_moe_sc.d_top_ids, d_dsp_norm, dsp_moe_sc.d_act,
                        B, dsp_top_k, dl.moe_gate_bf16.E, dl.moe_gate_bf16.N, dl.moe_gate_bf16.K,
                        dl.moe_gate_bf16.eff_stride_n(), dl.moe_gate_bf16.row_offset,
                        dl.moe_up_bf16.eff_stride_n(), dl.moe_up_bf16.row_offset,
                        static_cast<uint32_t>(act_k), dl.swiglu_limit, dl.ep_start, dl.ep_end);
                    k_l33rt_moe3d_bf16_down_combine<<<dim3((H + 3u) / 4u, B), 128, 0, e->stream>>>(
                        dl.moe_down_bf16.d_w, dsp_moe_sc.d_top_ids, dsp_moe_sc.d_top_w, dsp_moe_sc.d_act, d_dsp_down,
                        B, dsp_top_k, dl.moe_down_bf16.E, H, dl.moe_down_bf16.K, dl.ep_start, dl.ep_end);
                    e->cur_launches += 3u;
                }
                if (dl.has_shared && (!dl.shared_owner_only || tp_rank == 0u)) {
                    const uint32_t sh_loc = dl.shared_gate.N;
                    l33_invalidate_fp8_x(e);
                    if (can_i4_dsp && dl.sh_gate_i4.valid() && dl.sh_up_i4.valid()) {
                        bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                            d_dsp_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                        l33_run_i4_q8(dl.sh_gate_i4, e->d_xq8, e->d_xsc, d_dsp_gate, B, e->stream);
                        l33_run_i4_q8(dl.sh_up_i4,   e->d_xq8, e->d_xsc, d_dsp_up,   B, e->stream);
                        e->cur_launches += 3u;
                    } else {
                        run_linear(e, dl.shared_gate, d_dsp_norm, d_dsp_gate, B, false);
                        run_linear(e, dl.shared_up,   d_dsp_norm, d_dsp_up,   B, false);
                    }
                    k_l33_clamped_swiglu<<<dim3((sh_loc + 255u) / 256u, B), 256, 0, e->stream>>>(
                        d_dsp_gate, d_dsp_up, d_dsp_act, B, sh_loc, dl.swiglu_limit);
                    e->cur_launches++;
                    l33_invalidate_fp8_x(e);
                    if (can_i4_dsp && dl.sh_down_i4.valid() && sh_loc <= e->xq8_max_k) {
                        bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                            d_dsp_act, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, sh_loc, 1e-6f, 0u, 0u, 0u, e->stream, true);
                        l33_run_i4_q8(dl.sh_down_i4, e->d_xq8, e->d_xsc, d_dsp_o, B, e->stream);
                        e->cur_launches += 2u;
                    } else {
                        run_linear(e, dl.shared_down, d_dsp_act, d_dsp_o, B, false);
                    }
                    const size_t tot_h = static_cast<size_t>(B) * H;
                    k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_dsp_down, d_dsp_o, tot_h);
                    e->cur_launches++;
                }
                if (!frontier_allreduce_f32(e, d_dsp_down, static_cast<size_t>(B) * H, "dsp_moe_ar")) return false;
            } else {
                const uint32_t d_loc = dl.dense_gate.N;
                run_linear(e, dl.dense_gate, d_dsp_norm, d_dsp_gate, B, false);
                run_linear(e, dl.dense_up,   d_dsp_norm, d_dsp_up,   B, false);
                k_l33_clamped_swiglu<<<dim3((d_loc + 255u) / 256u, B), 256, 0, e->stream>>>(
                    d_dsp_gate, d_dsp_up, d_dsp_act, B, d_loc, dl.swiglu_limit);
                e->cur_launches++;
                l33_invalidate_fp8_x(e);
                run_linear(e, dl.dense_down, d_dsp_act, d_dsp_down, B, false);
                if (!frontier_allreduce_f32(e, d_dsp_down, static_cast<size_t>(B) * H, "dsp_dense_ar")) return false;
            }

            const size_t tot_h = static_cast<size_t>(B) * H;
            k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                d_dsp_h, d_dsp_down, tot_h);
            e->cur_launches++;
        }

        /* 4. Final RMSNorm on slots [0 .. n_slots - 1] -> Shared Target LM Head -> d_dsp_base_logits [n_slots, vocab_loc]
         *    Slot 0 (anchor at pos) predicts draft[0] (pos+1); slot s predicts draft[s] (pos+1+s)!
         *    (Keep d_dsp_h PRE-NORM intact for DSparkConfidenceHead!) */
        k_eng_rmsnorm_rows<<<n_slots, 256, 0, e->stream>>>(
            d_dsp_h, d_dsp_final_norm, d_dsp_norm, n_slots, H, dsp_rms_eps, 0u);
        e->cur_launches++;
        l33_invalidate_fp8_x(e);

        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        run_linear(e, head, d_dsp_norm, d_dsp_base_logits, n_slots, false);
        if (e->output_mult != 1.0f || e->final_softcap > 0.0f) {
            const size_t tot_v = static_cast<size_t>(n_slots) * dsp_vocab_loc;
            k_eng_final_logits_post<<<static_cast<unsigned>((tot_v + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                d_dsp_base_logits, static_cast<uint32_t>(tot_v), e->output_mult, e->final_softcap);
            e->cur_launches++;
        }

        /* 5. Sequential Exact 67x Pruned Markov + Pre-Norm ConfidenceHead Walk (zero host syncs between slots!) */
        const uint32_t mk_grid = std::min<uint32_t>((dsp_vocab_loc + 7u) / 8u, 512u);
        const bool sharded_b16 = e->lm_head_sharded_b16 && (e->roce != nullptr) && (tp_ws > 1u);
        const bool use_pruned_mk = (dsp_has_markov && d_dsp_markov_w2_l2 != nullptr &&
                                    d_dsp_mk_part_val != nullptr && d_dsp_mk_part_id != nullptr);
        for (uint32_t s = 0u; s < n_slots; ++s) {
            float* slot_logits   = d_dsp_base_logits + static_cast<size_t>(s) * dsp_vocab_loc;
            const float* h_pre_s = d_dsp_h + static_cast<size_t>(s) * H;
            if (use_pruned_mk) {
                if (s >= 1u && dsp_has_conf && dsp_conf_thresh > 0.0f) {
                    k_l33_dspark_confidence_step<<<1, 256, 0, e->stream>>>(
                        h_pre_s, d_dsp_prev_tok, d_dsp_markov_w1, d_dsp_conf_w, dsp_conf_b,
                        d_dsp_confs + s, V, H, dsp_markov_rank);
                    e->cur_launches++;
                }
                constexpr uint32_t kMkParts = 192u;
                k_l33_dspark_markov_seed<<<1, 256, 0, e->stream>>>(
                    slot_logits, d_dsp_prev_tok, d_dsp_markov_w1, d_dsp_markov_w2,
                    d_dsp_mk_part_val, dsp_vocab_loc, V, dsp_markov_rank);
                k_l33_dspark_markov_argmax_pruned<<<kMkParts, 256, 0, e->stream>>>(
                    slot_logits, d_dsp_prev_tok, d_dsp_markov_w1, d_dsp_markov_w2, d_dsp_markov_w2_l2,
                    d_dsp_mk_part_val, d_dsp_mk_part_id, dsp_vocab_loc, V, dsp_markov_rank);
                if (sharded_b16) {
                    k_l33_dspark_markov_argmax_reduce<<<1, 256, 0, e->stream>>>(
                        d_dsp_mk_part_val, d_dsp_mk_part_id, nullptr, e->d_argmax_pairs,
                        kMkParts, tp_rank, tp_ws);
                    if (!check_roce_rc(e, be_roce_argmax_allgather_u64(
                            e->roce, e->d_argmax_pairs, d_dsp_prev_tok, 1u, e->stream), "dsp_argmax")) {
                        return false;
                    }
                    e->cur_launches += 4u;
                } else {
                    k_l33_dspark_markov_argmax_reduce<<<1, 256, 0, e->stream>>>(
                        d_dsp_mk_part_val, d_dsp_mk_part_id, d_dsp_prev_tok, nullptr,
                        kMkParts, 0u, 1u);
                    e->cur_launches += 3u;
                }
            } else {
                if (dsp_has_markov) {
                    k_l33_dspark_markov_conf_step<<<mk_grid, 256, 0, e->stream>>>(
                        slot_logits,
                        (s >= 1u && dsp_has_conf) ? h_pre_s : nullptr,
                        d_dsp_markov_w1, d_dsp_markov_w2,
                        (s >= 1u && dsp_has_conf) ? d_dsp_conf_w : nullptr,
                        dsp_conf_b,
                        anchor_tok,
                        slot_logits,
                        (s >= 1u && dsp_has_conf) ? (d_dsp_confs + s) : nullptr,
                        dsp_vocab_loc,
                        d_dsp_prev_tok,
                        V, H, dsp_markov_rank);
                    e->cur_launches++;
                }
                if (sharded_b16) {
                    k_eng_argmax_sharded_b16_u64<<<1, 256, 0, e->stream>>>(
                        slot_logits, 1u, dsp_vocab_loc, tp_rank, tp_ws, e->d_argmax_pairs);
                    if (!check_roce_rc(e, be_roce_argmax_allgather_u64(
                            e->roce, e->d_argmax_pairs, d_dsp_prev_tok, 1u, e->stream), "dsp_argmax")) {
                        return false;
                    }
                    e->cur_launches += 2u;
                } else {
                    k_eng_argmax_f32<<<1, 256, 0, e->stream>>>(slot_logits, dsp_vocab_loc, d_dsp_prev_tok);
                    e->cur_launches++;
                }
            }
            k_l33rt_record_slot_tok<<<1, 1, 0, e->stream>>>(d_dsp_prev_tok, d_dsp_out_ids, s);
            e->cur_launches++;
        }

        /* 6. Single D2H readback of all n_slots draft tokens (+ optional confidence trim) */
        int32_t h_out[16] = {};
        float   h_conf[16] = {};
        cudaMemcpyAsync(h_out, d_dsp_out_ids, static_cast<size_t>(n_slots) * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        if (dsp_has_conf && dsp_conf_thresh > 0.0f) {
            cudaMemcpyAsync(h_conf, d_dsp_confs, static_cast<size_t>(n_slots) * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
        }
        cudaStreamSynchronize(e->stream);

        out_draft.reserve(n_slots);
        for (uint32_t s = 0u; s < n_slots; ++s) {
            if (s > 0u && dsp_has_conf && dsp_conf_thresh > 0.0f && h_conf[s] < dsp_conf_thresh) break;
            out_draft.push_back(h_out[s]);
        }
        l33_invalidate_fp8_x(e);
        return !out_draft.empty();
    }

    /* ========================================================================
     * Optional Recurrent State Snapshot / Restore (for SpecDec KDA Rollback!)
     * ======================================================================== */

    bool save_recurrent_state(be_engine* e) {
        using namespace bloodengine::spark::ling33;
        if (!e || !loaded) return false;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        size_t need = 0u;
        for (const auto& L : layers) {
            if (!L.is_mla) need += 3ULL * conv_b + ssm_b;
            else if (L.has_indexer) need += 2ULL * stg_b;
        }
        if (need == 0u) return true;
        if (need > rec_snap_bytes) {
            if (d_rec_snap) { cudaFree(d_rec_snap); d_rec_snap = nullptr; rec_snap_bytes = 0u; }
            if (cudaMalloc(&d_rec_snap, need) != cudaSuccess) return false;
            rec_snap_bytes = need;
        }
        size_t off = 0u;
        for (const auto& L : layers) {
            if (!L.is_mla) {
                cudaMemcpyAsync(d_rec_snap + off, L.d_q_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream); off += conv_b;
                cudaMemcpyAsync(d_rec_snap + off, L.d_k_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream); off += conv_b;
                cudaMemcpyAsync(d_rec_snap + off, L.d_v_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream); off += conv_b;
                cudaMemcpyAsync(d_rec_snap + off, L.d_ssm_st,    ssm_b,  cudaMemcpyDeviceToDevice, e->stream); off += ssm_b;
            } else if (L.has_indexer) {
                cudaMemcpyAsync(d_rec_snap + off, L.d_csa_k_stage,  stg_b, cudaMemcpyDeviceToDevice, e->stream); off += stg_b;
                cudaMemcpyAsync(d_rec_snap + off, L.d_csa_kg_stage, stg_b, cudaMemcpyDeviceToDevice, e->stream); off += stg_b;
            }
        }
        return true;
    }

    void restore_recurrent_state(be_engine* e) {
        using namespace bloodengine::spark::ling33;
        if (!e || !loaded || !d_rec_snap) return;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        size_t off = 0u;
        for (auto& L : layers) {
            if (!L.is_mla) {
                cudaMemcpyAsync(L.d_q_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream); off += conv_b;
                cudaMemcpyAsync(L.d_k_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream); off += conv_b;
                cudaMemcpyAsync(L.d_v_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream); off += conv_b;
                cudaMemcpyAsync(L.d_ssm_st,    d_rec_snap + off, ssm_b,  cudaMemcpyDeviceToDevice, e->stream); off += ssm_b;
            } else if (L.has_indexer) {
                cudaMemcpyAsync(L.d_csa_k_stage,  d_rec_snap + off, stg_b, cudaMemcpyDeviceToDevice, e->stream); off += stg_b;
                cudaMemcpyAsync(L.d_csa_kg_stage, d_rec_snap + off, stg_b, cudaMemcpyDeviceToDevice, e->stream); off += stg_b;
            }
        }
    }

    /* ========================================================================
     * Public Interface: reset_state(), free_gpu(), has_native_spec()
     * ======================================================================== */

    void reset_state(be_engine* e) {
        using namespace bloodengine::spark::ling33;
        if (!e || !loaded) return;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        for (auto& L : layers) {
            if (!L.is_mla) {
                if (L.d_q_conv_st) cudaMemsetAsync(L.d_q_conv_st, 0, conv_b, e->stream);
                if (L.d_k_conv_st) cudaMemsetAsync(L.d_k_conv_st, 0, conv_b, e->stream);
                if (L.d_v_conv_st) cudaMemsetAsync(L.d_v_conv_st, 0, conv_b, e->stream);
                if (L.d_ssm_st)    cudaMemsetAsync(L.d_ssm_st,    0, ssm_b,  e->stream);
            } else if (L.has_indexer) {
                if (L.d_csa_k_stage)  cudaMemsetAsync(L.d_csa_k_stage,  0, stg_b, e->stream);
                if (L.d_csa_kg_stage) cudaMemsetAsync(L.d_csa_kg_stage, 0, stg_b, e->stream);
            }
        }
        dsp_kv_len = 0u;
        last_tap_M = 0u;
    }

    void free_gpu() {
        free_dspark_gpu();
        for (auto& L : layers) {
            if (L.d_in_norm)        cudaFree(L.d_in_norm);
            if (L.d_post_attn_norm) cudaFree(L.d_post_attn_norm);

            L.kda_q_proj.free_gpu(); L.kda_k_proj.free_gpu(); L.kda_v_proj.free_gpu();
            L.kda_f_proj.free_gpu(); L.kda_g_proj.free_gpu(); L.kda_b_proj.free_gpu();
            L.kda_o_proj.free_gpu(); L.kda_f_a_proj.free_gpu(); L.kda_g_a_proj.free_gpu();
            L.kda_q_i4.free_gpu(); L.kda_k_i4.free_gpu(); L.kda_v_i4.free_gpu();
            L.kda_f_i4.free_gpu(); L.kda_g_i4.free_gpu(); L.kda_o_i4.free_gpu();
            if (L.d_q_conv_w)  cudaFree(L.d_q_conv_w);
            if (L.d_k_conv_w)  cudaFree(L.d_k_conv_w);
            if (L.d_v_conv_w)  cudaFree(L.d_v_conv_w);
            if (L.d_q_conv_b)  cudaFree(L.d_q_conv_b);
            if (L.d_k_conv_b)  cudaFree(L.d_k_conv_b);
            if (L.d_v_conv_b)  cudaFree(L.d_v_conv_b);
            if (L.d_a_log)     cudaFree(L.d_a_log);
            if (L.d_dt_bias)   cudaFree(L.d_dt_bias);
            if (L.d_o_norm)    cudaFree(L.d_o_norm);
            if (L.d_q_conv_st) cudaFree(L.d_q_conv_st);
            if (L.d_k_conv_st) cudaFree(L.d_k_conv_st);
            if (L.d_v_conv_st) cudaFree(L.d_v_conv_st);
            if (L.d_ssm_st)    cudaFree(L.d_ssm_st);

            L.mla_q_a_proj.free_gpu(); L.mla_q_b_proj.free_gpu(); L.mla_kv_a_proj.free_gpu();
            L.mla_g_proj.free_gpu();   L.mla_dense.free_gpu();
            if (L.d_q_a_norm)   cudaFree(L.d_q_a_norm);
            if (L.d_kv_a_norm)  cudaFree(L.d_kv_a_norm);
            if (L.d_w_kc_bf16)  cudaFree(L.d_w_kc_bf16);
            if (L.d_w_vc_bf16)  cudaFree(L.d_w_vc_bf16);

            L.idx_wq_b.free_gpu(); L.idx_wk.free_gpu(); L.idx_wk_gate.free_gpu(); L.idx_weights_proj.free_gpu();
            if (L.d_idx_ape)      cudaFree(L.d_idx_ape);
            if (L.d_idx_k_norm_w) cudaFree(L.d_idx_k_norm_w);
            if (L.d_idx_k_norm_b) cudaFree(L.d_idx_k_norm_b);
            if (L.d_csa_k_blk)    cudaFree(L.d_csa_k_blk);
            if (L.d_csa_k_stage)  cudaFree(L.d_csa_k_stage);
            if (L.d_csa_kg_stage) cudaFree(L.d_csa_kg_stage);

            if (L.d_c_kv_bf16)  cudaFree(L.d_c_kv_bf16);
            if (L.d_k_pe_bf16)  cudaFree(L.d_k_pe_bf16);
            if (L.d_c_kv_fp8)   cudaFree(L.d_c_kv_fp8);
            if (L.d_c_kv_scale) cudaFree(L.d_c_kv_scale);

            L.dense_gate.free_gpu(); L.dense_up.free_gpu(); L.dense_down.free_gpu();

            L.moe_router.free_gpu();
            if (L.d_expert_bias) cudaFree(L.d_expert_bias);
            L.moe_gate.free_gpu();
            if (!L.shared_gu_3d) L.moe_up.free_gpu();
            L.moe_down.free_gpu();
            L.moe_gate_bf16.free_gpu();
            if (!L.shared_gu_3d) L.moe_up_bf16.free_gpu();
            L.moe_down_bf16.free_gpu();
            L.shared_gate.free_gpu(); L.shared_up.free_gpu(); L.shared_down.free_gpu();
        }
        layers.clear();
        if (d_work)       { cudaFree(d_work);       d_work = nullptr;       work_cap_floats = 0u; }
        if (d_csa_scores) { cudaFree(d_csa_scores); d_csa_scores = nullptr; csa_scores_cap = 0u; }
        if (d_csa_topk)   { cudaFree(d_csa_topk);   d_csa_topk = nullptr;   csa_topk_cap = 0u; }
        if (d_kda_tc_ws)  { cudaFree(d_kda_tc_ws);  d_kda_tc_ws = nullptr;  kda_tc_ws_bytes = 0u; }
        if (d_mla_sp_o)   { cudaFree(d_mla_sp_o);   d_mla_sp_o = nullptr; }
        if (d_mla_sp_m)   { cudaFree(d_mla_sp_m);   d_mla_sp_m = nullptr; }
        if (d_mla_sp_l)   { cudaFree(d_mla_sp_l);   d_mla_sp_l = nullptr;   mla_sp_cap_m = 0u; }
        if (d_rec_snap)   { cudaFree(d_rec_snap);   d_rec_snap = nullptr;   rec_snap_bytes = 0u; }
        frontier_free_moe3d_scratch(moe_sc);
        moe_cap_rg = moe_cap_ru = moe_cap_act = moe_cap_ar = moe_cap_ut = moe_cap_ids = 0u;
        loaded = false;
    }

    bool has_native_spec() const { return dspark_loaded; }
};
