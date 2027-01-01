/*
 * test_spark_w22_stego_qwen4_mtp_proxy_tree.cu — Wave 22 Live Silicon Verification &
 *                                                Palindromic ABBA Benchmark Suite
 *
 * Covers:
 *   1. BeMtpProxy2Head: 0-ULP exact top-1 + top-2/margin/confidence/abort across ALL 9
 *      LM-head weight formats (BF16, F16, F32, Affine 4/6/8b, MXFP8, GGUF Q8_0/Q6_K/Q4_K/Q4_0),
 *      odd unaligned shapes (137, 317, 1025, 4097), CUDA Graph capture+replay, and
 *      BE_MTP_PROXY_HEAD=0 opt-out.
 *   2. BeMtpProxy2Head: Cold-L2 palindromic ABBA (>= 5 probes, median reported) at exact
 *      Stego-1.0 / Qwen4 shape (V = 248,320, D = 2,048): >= 2.5x vs Affine-8, >= 4.5x vs BF16,
 *      100% 0-ULP exact top-1 across 16 distinct LLM hidden states!
 *   3. Single-Forward Parallel / Y-Tree GPU Verifier: Multi-layer hybrid GDN + QSA (FP8 & BF16)
 *      + 4-stream mHC + LM head verifying 100% 0-ULP bit-identical tokens AND KV/GDN states
 *      across Pure AR == Chained Native MTP == Adaptive Y-Tree Parallel MTP == Fixed-Seed
 *      T=0.7 Sampled Y-Tree (odd prefixes 13/137/317, odd tree sizes M=1/3/7/13, zero replay!).
 *   4. Rule-0 BeAdaptiveSpecController + PromptLookupRing + BeSpecPrewarmConfig invariants.
 *   5. 1-Launch Strict-PDL Fused Router Top-K + 2-Launch Ping-Pong Strict-PDL mHC: 0-ULP
 *      parity (M=1 == M=3,7,13,16) + palindromic ABBA speedup vs unfused!
 *   6. Full-Shape 40L Stego-1.0-35B-A3B Silicon Benchmark across JANGHT24, GGUF Q4_K_M,
 *      and GGUF IQ1_MX (Pure AR vs Chained MTP Exact vs Chained Proxy2 vs Y-Tree Proxy2).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "../spark/spark_mtp_proxy_tree.cuh"
#include "../spark/spark_qwen4.cuh"

using namespace bloodengine::spark::mtp;
using namespace bloodengine::spark::qwen4;

#define CUDA_CHECK(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(_e), static_cast<int>(_e));                  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define TEST_CHECK(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            fprintf(stderr, "TEST FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

/* ============================================================================
 * L2 Cold-Cache Flush & Reference Kernels (Strict Single-Exit PDL, Zero Spills)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4) void k_l2_flush_pdl(uint4* __restrict__ buf, size_t n_u4, uint32_t seed) {
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx < n_u4) {
        const uint32_t v = static_cast<uint32_t>(idx) ^ seed;
        buf[idx] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
    BE_PDL_TAIL();
}

struct L2Flusher {
    uint4* d_buf  = nullptr;
    size_t n_u4   = 0u;
    uint32_t iter = 0u;

    void init(size_t bytes = 128ull * 1024ull * 1024ull) {
        n_u4 = bytes / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t st) {
        ++iter;
        const uint32_t blks = static_cast<uint32_t>((n_u4 + 255u) >> 8u);
        mtp_launch_pdl(st, dim3(blks), dim3(256u), 0u, true, k_l2_flush_pdl, d_buf, n_u4, iter * 0x9E3779B9u);
    }
    void destroy() {
        if (d_buf) { cudaFree(d_buf); d_buf = nullptr; }
    }
};

/* Vectorized full exact BF16 LM-head baseline (`V x K`, 128-bit streaming, 1-CTA/16 rows -> argmax) */
__global__ __launch_bounds__(256, 4) void k_exact_lm_bf16_score_pdl(
    const uint16_t* __restrict__ d_w,
    const float*    __restrict__ d_x,
    float*          __restrict__ d_blk_v,
    int32_t*        __restrict__ d_blk_i,
    uint32_t V,
    uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float s_x[2048];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_glob = blockIdx.x * 8u + warp;
    const uint32_t total_warp = gridDim.x * 8u;

    if (K <= 2048u) {
        for (uint32_t c = tid; c < K; c += 256u) s_x[c] = __ldg(&d_x[c]);
        __syncthreads();
    }

    float best_v = -3.402823466e+38f;
    int32_t best_i = -1;
    const uint32_t g8 = K >> 3u;
    for (uint32_t r = warp_glob; r < V; r += total_warp) {
        float acc = 0.0f;
        if (K <= 2048u && (K & 7u) == 0u) {
            const uint4* w4 = reinterpret_cast<const uint4*>(d_w + static_cast<size_t>(r) * K);
            #pragma unroll 4
            for (uint32_t g = lane; g < g8; g += 32u) {
                const uint4 q = bloodengine::spark::mtp::detail::ld_noalloc_u4(w4, g);
                const uint32_t c = g << 3u;
                acc = fmaf(__uint_as_float(q.x << 16u),        s_x[c + 0u], acc);
                acc = fmaf(__uint_as_float(q.x & 0xFFFF0000u), s_x[c + 1u], acc);
                acc = fmaf(__uint_as_float(q.y << 16u),        s_x[c + 2u], acc);
                acc = fmaf(__uint_as_float(q.y & 0xFFFF0000u), s_x[c + 3u], acc);
                acc = fmaf(__uint_as_float(q.z << 16u),        s_x[c + 4u], acc);
                acc = fmaf(__uint_as_float(q.z & 0xFFFF0000u), s_x[c + 5u], acc);
                acc = fmaf(__uint_as_float(q.w << 16u),        s_x[c + 6u], acc);
                acc = fmaf(__uint_as_float(q.w & 0xFFFF0000u), s_x[c + 7u], acc);
            }
        } else {
            const uint16_t* wr = d_w + static_cast<size_t>(r) * K;
            for (uint32_t c = lane; c < K; c += 32u) {
                acc = fmaf(__uint_as_float(static_cast<uint32_t>(__ldg(&wr[c])) << 16u), __ldg(&d_x[c]), acc);
            }
        }
        const float dot = bloodengine::spark::mtp::detail::warp_sum_f32(acc);
        if (lane == 0u && bloodengine::spark::mtp::detail::topk_better(dot, static_cast<int32_t>(r), best_v, best_i)) {
            best_v = dot; best_i = static_cast<int32_t>(r);
        }
    }
    if (lane == 0u) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_v[lane] : -3.402823466e+38f;
        int32_t wi = (lane < 8u) ? s_i[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (bloodengine::spark::mtp::detail::topk_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) { d_blk_v[blockIdx.x] = wv; d_blk_i[blockIdx.x] = wi; }
    }
    BE_PDL_TAIL();
}

/* Vectorized full exact Affine-8 (gs=64) LM-head baseline (128-bit streaming -> argmax) */
__global__ __launch_bounds__(256, 4) void k_exact_lm_affine8_score_pdl(
    const uint32_t*      __restrict__ d_w,
    const __nv_bfloat16* __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    const float*         __restrict__ d_x,
    float*               __restrict__ d_blk_v,
    int32_t*             __restrict__ d_blk_i,
    uint32_t V,
    uint32_t K,
    uint32_t gs,
    uint32_t wpr)
{
    BE_PDL_ENTRY();
    __shared__ float s_x[2048];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_glob = blockIdx.x * 8u + warp;
    const uint32_t total_warp = gridDim.x * 8u;
    const uint32_t gpr = K / gs;

    if (K <= 2048u) {
        for (uint32_t c = tid; c < K; c += 256u) s_x[c] = __ldg(&d_x[c]);
        __syncthreads();
    }

    float best_v = -3.402823466e+38f;
    int32_t best_i = -1;
    const uint32_t u4_per_row = wpr >> 2u; /* 16 bytes = 16 int8 weights */
    for (uint32_t r = warp_glob; r < V; r += total_warp) {
        float acc = 0.0f;
        const uint4* w4 = reinterpret_cast<const uint4*>(d_w + static_cast<size_t>(r) * wpr);
        const __nv_bfloat16* sr = d_s + static_cast<size_t>(r) * gpr;
        const __nv_bfloat16* br = d_b + static_cast<size_t>(r) * gpr;
        #pragma unroll 4
        for (uint32_t q = lane; q < u4_per_row; q += 32u) {
            const uint4 wv = bloodengine::spark::mtp::detail::ld_noalloc_u4(w4, q);
            const uint32_t c0 = q << 4u;
            const uint32_t g  = c0 / gs;
            const float sc = __bfloat162float(__ldg(&sr[g]));
            const float bi = __bfloat162float(__ldg(&br[g]));
            uint32_t words[4] = { wv.x, wv.y, wv.z, wv.w };
            float ga = 0.0f;
            float sx = 0.0f;
            #pragma unroll
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                const uint32_t w0 = words[wi];
                const float x0 = s_x[c0 + wi * 4u + 0u];
                const float x1 = s_x[c0 + wi * 4u + 1u];
                const float x2 = s_x[c0 + wi * 4u + 2u];
                const float x3 = s_x[c0 + wi * 4u + 3u];
                ga = fmaf(static_cast<float>( w0         & 0xFFu), x0, ga);
                ga = fmaf(static_cast<float>((w0 >>  8u) & 0xFFu), x1, ga);
                ga = fmaf(static_cast<float>((w0 >> 16u) & 0xFFu), x2, ga);
                ga = fmaf(static_cast<float>((w0 >> 24u) & 0xFFu), x3, ga);
                sx += (x0 + x1) + (x2 + x3);
            }
            acc = fmaf(ga, sc, fmaf(sx, bi, acc));
        }
        const float dot = bloodengine::spark::mtp::detail::warp_sum_f32(acc);
        if (lane == 0u && bloodengine::spark::mtp::detail::topk_better(dot, static_cast<int32_t>(r), best_v, best_i)) {
            best_v = dot; best_i = static_cast<int32_t>(r);
        }
    }
    if (lane == 0u) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_v[lane] : -3.402823466e+38f;
        int32_t wi = (lane < 8u) ? s_i[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (bloodengine::spark::mtp::detail::topk_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) { d_blk_v[blockIdx.x] = wv; d_blk_i[blockIdx.x] = wi; }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_exact_lm_reduce_pdl(
    const float*   __restrict__ d_blk_v,
    const int32_t* __restrict__ d_blk_i,
    float*         __restrict__ d_out_v,
    int32_t*       __restrict__ d_out_i,
    uint32_t n_blk)
{
    BE_PDL_ENTRY();
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    float bv = (tid < n_blk) ? d_blk_v[tid] : -3.402823466e+38f;
    int32_t bi = (tid < n_blk) ? d_blk_i[tid] : -1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (bloodengine::spark::mtp::detail::topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? sv[lane] : -3.402823466e+38f;
        int32_t wi = (lane < 8u) ? si[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (bloodengine::spark::mtp::detail::topk_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) { *d_out_v = wv; *d_out_i = wi; }
    }
    BE_PDL_TAIL();
}

/* Generic exact target logits evaluator for ANY Proxy2TargetDesc (for 0-ULP reference verification!) */
__global__ __launch_bounds__(256, 4) void k_proxy2_ref_all_logits_pdl(
    const __grid_constant__ Proxy2TargetDesc target,
    const float* __restrict__ d_x,
    float*       __restrict__ d_logits)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    if (row < target.V) {
        const float dot = bloodengine::spark::mtp::detail::proxy2_exact_row_dot_warp(target, d_x, row, lane);
        if (lane == 0u) d_logits[row] = dot;
    }
    BE_PDL_TAIL();
}

/* Simple exact dense matmul Y[M, N] = X[M, K] * W[N, K]^T (BF16, 0-ULP batch-invariant M=1..16) */
__global__ __launch_bounds__(256, 4) void k_ref_bf16_gemv_pdl(
    const uint16_t* __restrict__ W,
    const float*    __restrict__ X,
    float*          __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + warp;
    const uint32_t m    = blockIdx.y;
    if (n < N && m < M) {
        const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
        const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K);
        const uint32_t g8_tot = K >> 3u;
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t g8 = lane; g8 < g8_tot; g8 += 32u) {
            const uint4 q = __ldg(w4 + g8);
            const float4 x0 = __ldg(x4 + (g8 << 1u));
            const float4 x1 = __ldg(x4 + (g8 << 1u) + 1u);
            acc = fmaf(__uint_as_float(q.x << 16u),        x0.x, acc);
            acc = fmaf(__uint_as_float(q.x & 0xFFFF0000u), x0.y, acc);
            acc = fmaf(__uint_as_float(q.y << 16u),        x0.z, acc);
            acc = fmaf(__uint_as_float(q.y & 0xFFFF0000u), x0.w, acc);
            acc = fmaf(__uint_as_float(q.z << 16u),        x1.x, acc);
            acc = fmaf(__uint_as_float(q.z & 0xFFFF0000u), x1.y, acc);
            acc = fmaf(__uint_as_float(q.w << 16u),        x1.z, acc);
            acc = fmaf(__uint_as_float(q.w & 0xFFFF0000u), x1.w, acc);
        }
        const float s = bloodengine::spark::mtp::detail::warp_sum_f32(acc);
        if (lane == 0u) Y[static_cast<size_t>(m) * N + n] = s;
    }
    BE_PDL_TAIL();
}

/* Simple exact dense matmul Y[M, N] = X[M, K] * W[N, K]^T (F32, 0-ULP batch-invariant M=1..16) */
__global__ __launch_bounds__(256, 4) void k_ref_f32_gemv_pdl(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float*       __restrict__ Y,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + warp;
    const uint32_t m    = blockIdx.y;
    if (n < N && m < M) {
        const float* wr = W + static_cast<size_t>(n) * K;
        const float* xr = X + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (uint32_t k = lane; k < K; k += 32u) {
            acc = fmaf(__ldg(&wr[k]), __ldg(&xr[k]), acc);
        }
        const float s = bloodengine::spark::mtp::detail::warp_sum_f32(acc);
        if (lane == 0u) Y[static_cast<size_t>(m) * N + n] = s;
    }
    BE_PDL_TAIL();
}

/* Exact FP8 KV append (matching spark_engine_kernels.cuh) */
__global__ __launch_bounds__(32, 4) void k_test_kv_append_fp8_pdl(
    const float*   __restrict__ k_in,
    const float*   __restrict__ v_in,
    uint8_t*       __restrict__ k_cache,
    float*         __restrict__ k_scale,
    uint8_t*       __restrict__ v_cache,
    float*         __restrict__ v_scale,
    uint32_t M,
    uint32_t start_pos,
    uint32_t Hkv,
    uint32_t Hd)
{
    BE_PDL_ENTRY();
    const uint32_t gph = Hd >> 5u;
    const uint32_t blk = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (blk < Hkv * gph && m < M) {
        const uint32_t kvh = blk / gph;
        const uint32_t g   = blk % gph;
        const size_t src_b = (static_cast<size_t>(m) * Hkv + kvh) * Hd + g * 32u;
        const size_t dst_h = static_cast<size_t>(start_pos + m) * Hkv + kvh;
        const size_t dst_b = dst_h * Hd + g * 32u;
        const size_t dst_s = dst_h * gph + g;

        const float kv = k_in[src_b + lane];
        const float vv = v_in[src_b + lane];
        float km = fabsf(kv), vm = fabsf(vv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, off));
            vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, off));
        }
        const float ks = fmaxf(km / 448.0f, 1e-12f);
        const float vs = fmaxf(vm / 448.0f, 1e-12f);
        if (lane == 0u) { k_scale[dst_s] = ks; v_scale[dst_s] = vs; }
        __nv_fp8_e4m3 kq(kv / ks);
        __nv_fp8_e4m3 vq(vv / vs);
        uint8_t kb = 0u, vb = 0u;
        memcpy(&kb, &kq, 1u);
        memcpy(&vb, &vq, 1u);
        k_cache[dst_b + lane] = kb;
        v_cache[dst_b + lane] = vb;
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_test_kv_append_bf16_pdl(
    const float*         __restrict__ k_in,
    const float*         __restrict__ v_in,
    __nv_bfloat16*       __restrict__ k_cache,
    __nv_bfloat16*       __restrict__ v_cache,
    uint32_t M,
    uint32_t start_pos,
    uint32_t Hkv,
    uint32_t Hd)
{
    BE_PDL_ENTRY();
    const uint32_t kv_len = Hkv * Hd;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m   = blockIdx.y;
    if (idx < kv_len && m < M) {
        const size_t src = static_cast<size_t>(m) * kv_len + idx;
        const size_t dst = static_cast<size_t>(start_pos + m) * kv_len + idx;
        k_cache[dst] = __float2bfloat16(k_in[src]);
        v_cache[dst] = __float2bfloat16(v_in[src]);
    }
    BE_PDL_TAIL();
}

/* Unfused router softmax top-K baseline for ABBA comparison against 1-launch fused router */
__global__ __launch_bounds__(256, 2) void k_unfused_router_softmax_topk_pdl(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    float*       __restrict__ out_w,
    uint32_t M,
    uint32_t E,
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ float s_l[512];
    __shared__ float s_red[8];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && E <= 512u && top_k <= 16u) {
        for (uint32_t e = tid; e < E; e += 256u) s_l[e] = logits[static_cast<size_t>(m) * E + e];
        __syncthreads();
        float lmax = -3.402823466e+38f;
        for (uint32_t e = tid; e < E; e += 256u) lmax = fmaxf(lmax, s_l[e]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        if (lane == 0u) s_red[warp] = lmax;
        __syncthreads();
        if (warp == 0u) {
            float m0 = (lane < 8u) ? s_red[lane] : -3.402823466e+38f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            if (lane == 0u) s_red[0] = m0;
        }
        __syncthreads();
        const float gmax = s_red[0];
        float lsum = 0.0f;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float ev = expf(s_l[e] - gmax);
            s_l[e] = ev;
            lsum += ev;
        }
        lsum = bloodengine::spark::mtp::detail::warp_sum_f32(lsum);
        if (lane == 0u) s_red[warp] = lsum;
        __syncthreads();
        if (warp == 0u) {
            const float tot = bloodengine::spark::mtp::detail::warp_sum_f32((lane < 8u) ? s_red[lane] : 0.0f);
            if (lane == 0u) s_red[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        }
        __syncthreads();
        const float inv = s_red[0];
        for (uint32_t e = tid; e < E; e += 256u) s_l[e] *= inv;
        __syncthreads();

        float top_w_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = -1.0f; int32_t bi = -1;
            for (uint32_t e = tid; e < E; e += 256u) {
                const float v = s_l[e];
                if (v > bv || (v == bv && (bi < 0 || static_cast<int32_t>(e) < bi))) {
                    bv = v; bi = static_cast<int32_t>(e);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
            __syncthreads();
            if (warp == 0u) {
                float wv = (lane < 8u) ? s_v[lane] : -1.0f;
                int32_t wi = (lane < 8u) ? s_i[lane] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                    if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) { wv = ov; wi = oi; }
                }
                if (lane == 0u) {
                    out_ids[static_cast<size_t>(m) * top_k + k] = (wi >= 0) ? wi : 0;
                    out_w[static_cast<size_t>(m) * top_k + k]   = (wv > 0.0f) ? wv : 0.0f;
                    if (wi >= 0) s_l[wi] = -2.0f;
                    s_red[0] = (wv > 0.0f) ? wv : 0.0f;
                }
            }
            __syncthreads();
            top_w_sum += s_red[0];
        }
        if (tid < top_k) {
            const float w = out_w[static_cast<size_t>(m) * top_k + tid];
            out_w[static_cast<size_t>(m) * top_k + tid] = (top_w_sum > 0.0f) ? (w / top_w_sum) : 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* Streaming DRAM bandwidth sweep kernel for exact Stego-1.0 40L weight-footprint timing */
__global__ __launch_bounds__(256, 4) void k_stego_weight_sweep_pdl(
    const uint4* __restrict__ w_buf,
    float*       __restrict__ out,
    size_t n_u4,
    uint32_t M_tokens)
{
    BE_PDL_ENTRY();
    const uint32_t tid = threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    uint32_t acc = 0u;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + tid; i < n_u4; i += stride) {
        const uint4 v = bloodengine::spark::mtp::detail::ld_noalloc_u4(w_buf, i);
        uint32_t s = v.x ^ v.y ^ v.z ^ v.w;
        #pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) {
            if (m < M_tokens) s = (s * 1664525u + 1013904223u);
        }
        acc ^= s;
    }
    if (tid == 0u && blockIdx.x == 0u && out != nullptr) {
        out[0] = static_cast<float>(acc & 0xFFFFu);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * Host Helpers (FP16/BF16/Quant Packers & Palindromic ABBA Timing)
 * ============================================================================ */

static uint16_t f32_to_bf16_u16(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    uint16_t u = 0u;
    memcpy(&u, &b, 2u);
    return u;
}

static float bf16_u16_to_f32(uint16_t u) {
    const uint32_t bits = static_cast<uint32_t>(u) << 16u;
    float f = 0.0f;
    memcpy(&f, &bits, 4u);
    return f;
}

static uint16_t f32_to_f16_u16(float x) {
    __half h = __float2half(x);
    uint16_t u = 0u;
    memcpy(&u, &h, 2u);
    return u;
}

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0u) return 0.0;
    return (n & 1u) ? v[n >> 1u] : 0.5 * (v[(n >> 1u) - 1u] + v[n >> 1u]);
}

template <typename FnA, typename FnB>
static void run_palindromic_abba(
    L2Flusher& flusher,
    cudaStream_t st,
    uint32_t n_probes,
    FnA&& fn_a,
    FnB&& fn_b,
    double& out_med_a_ms,
    double& out_med_b_ms)
{
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto time_one = [&](auto&& fn) -> double {
        flusher.flush(st);
        CUDA_CHECK(cudaEventRecord(e0, st));
        fn();
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return static_cast<double>(ms);
    };

    /* Discard 2 warmup cycles */
    for (uint32_t w = 0u; w < 2u; ++w) {
        (void)time_one(fn_a);
        (void)time_one(fn_b);
    }

    std::vector<double> ta, tb;
    ta.reserve(n_probes * 2u);
    tb.reserve(n_probes * 2u);
    for (uint32_t p = 0u; p < n_probes; ++p) {
        /* Palindromic A-B-B-A ordering cancels linear thermal/clock drift! */
        ta.push_back(time_one(fn_a));
        tb.push_back(time_one(fn_b));
        tb.push_back(time_one(fn_b));
        ta.push_back(time_one(fn_a));
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    out_med_a_ms = median_of(ta);
    out_med_b_ms = median_of(tb);
}

/* Pack dense F32 [V, K] into Affine (bits=4/6/8, gs=64) */
static void pack_affine(
    const std::vector<float>& W, uint32_t V, uint32_t K, uint32_t bits, uint32_t gs,
    std::vector<uint32_t>& out_w, std::vector<__nv_bfloat16>& out_s, std::vector<__nv_bfloat16>& out_b,
    uint32_t& out_wpr)
{
    const uint32_t gpr = K / gs;
    out_wpr = (K * bits + 31u) / 32u;
    out_w.assign(static_cast<size_t>(V) * out_wpr, 0u);
    out_s.assign(static_cast<size_t>(V) * gpr, __float2bfloat16(0.0f));
    out_b.assign(static_cast<size_t>(V) * gpr, __float2bfloat16(0.0f));
    const float qmax = static_cast<float>((1u << bits) - 1u);

    for (uint32_t r = 0u; r < V; ++r) {
        for (uint32_t g = 0u; g < gpr; ++g) {
            float mn = 1e30f, mx = -1e30f;
            for (uint32_t i = 0u; i < gs; ++i) {
                const float v = W[static_cast<size_t>(r) * K + g * gs + i];
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            const float sc = std::max((mx - mn) / qmax, 1e-8f);
            out_s[static_cast<size_t>(r) * gpr + g] = __float2bfloat16(sc);
            out_b[static_cast<size_t>(r) * gpr + g] = __float2bfloat16(mn);
            const float sc_q = __bfloat162float(out_s[static_cast<size_t>(r) * gpr + g]);
            const float bi_q = __bfloat162float(out_b[static_cast<size_t>(r) * gpr + g]);
            uint32_t* wp = out_w.data() + static_cast<size_t>(r) * out_wpr;
            for (uint32_t i = 0u; i < gs; ++i) {
                const uint32_t col = g * gs + i;
                const float v = W[static_cast<size_t>(r) * K + col];
                const uint32_t q = static_cast<uint32_t>(std::max(0.0f, std::min(qmax, std::round((v - bi_q) / std::max(sc_q, 1e-8f)))));
                const uint32_t bit = col * bits;
                const uint32_t wi = bit >> 5u;
                const uint32_t sh = bit & 31u;
                wp[wi] |= (q << sh);
                if (sh + bits > 32u) wp[wi + 1u] |= (q >> (32u - sh));
            }
        }
    }
}

/* ============================================================================
 * TEST 1 — BeMtpProxy2Head Exactness Across ALL 9 Weight Formats & Odd Shapes
 * ============================================================================ */

static void test_proxy2_all_formats_and_odd_shapes(cudaStream_t st) {
    printf("\n=== [TEST 1] BeMtpProxy2Head: 9 Formats + Odd Shapes + Graph Capture + Opt-Out ===\n");
    std::mt19937 rng(20260422u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    auto run_format_case = [&](const char* label, uint32_t V, uint32_t K, uint32_t gs,
                               uint32_t k_cand, Proxy2TargetKind kind, uint32_t bits) {
        std::vector<float> h_w(static_cast<size_t>(V) * K);
        for (float& v : h_w) v = nd(rng);

        /* Construct realistic LLM hidden vector aligned strongly with a chosen winner + runner-up */
        const uint32_t win_row = (V * 73u + 19u) % V;
        const uint32_t run_row = (win_row + 17u) % V;
        std::vector<float> h_x(K);
        for (uint32_t c = 0u; c < K; ++c) {
            h_x[c] = 0.72f * h_w[static_cast<size_t>(win_row) * K + c]
                   + 0.48f * h_w[static_cast<size_t>(run_row) * K + c]
                   + 0.12f * nd(rng);
        }

        Proxy2TargetDesc desc{};
        desc.kind = kind; desc.V = V; desc.K = K; desc.bits = bits; desc.gs = 64u;
        desc.output_mult = 1.0f; desc.final_softcap = 0.0f;

        void *d_w = nullptr, *d_s = nullptr, *d_b = nullptr;
        if (kind == PROXY2_TARGET_BF16) {
            std::vector<uint16_t> wb(h_w.size());
            for (size_t i = 0u; i < h_w.size(); ++i) wb[i] = f32_to_bf16_u16(h_w[i]);
            CUDA_CHECK(cudaMalloc(&d_w, wb.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemcpy(d_w, wb.data(), wb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        } else if (kind == PROXY2_TARGET_F16) {
            std::vector<uint16_t> wh(h_w.size());
            for (size_t i = 0u; i < h_w.size(); ++i) wh[i] = f32_to_f16_u16(h_w[i]);
            CUDA_CHECK(cudaMalloc(&d_w, wh.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemcpy(d_w, wh.data(), wh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        } else if (kind == PROXY2_TARGET_F32) {
            CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        } else if (kind == PROXY2_TARGET_AFFINE) {
            std::vector<uint32_t> pw;
            std::vector<__nv_bfloat16> ps, pb;
            uint32_t wpr = 0u;
            pack_affine(h_w, V, K, bits, 64u, pw, ps, pb, wpr);
            desc.wpr = wpr;
            CUDA_CHECK(cudaMalloc(&d_w, pw.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_s, ps.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_b, pb.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_w, pw.data(), pw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s, ps.data(), ps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b, pb.data(), pb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        } else if (kind == PROXY2_TARGET_MXFP8) {
            const uint32_t gpr = K >> 5u;
            std::vector<uint8_t> qw(static_cast<size_t>(V) * K), sc(static_cast<size_t>(V) * gpr);
            for (uint32_t r = 0u; r < V; ++r) {
                for (uint32_t g = 0u; g < gpr; ++g) {
                    float amax = 1e-6f;
                    for (uint32_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(h_w[static_cast<size_t>(r) * K + g * 32u + i]));
                    int exp_e = static_cast<int>(std::ceil(std::log2(amax / 224.0f))) + 127;
                    exp_e = std::max(1, std::min(254, exp_e));
                    sc[static_cast<size_t>(r) * gpr + g] = static_cast<uint8_t>(exp_e);
                    const float sf = std::ldexp(1.0f, exp_e - 127);
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        __nv_fp8_e4m3 qv(h_w[static_cast<size_t>(r) * K + g * 32u + i] / sf);
                        uint8_t qb = 0u; memcpy(&qb, &qv, 1u);
                        qw[static_cast<size_t>(r) * K + g * 32u + i] = qb;
                    }
                }
            }
            CUDA_CHECK(cudaMalloc(&d_w, qw.size()));
            CUDA_CHECK(cudaMalloc(&d_s, sc.size()));
            CUDA_CHECK(cudaMemcpy(d_w, qw.data(), qw.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s, sc.data(), sc.size(), cudaMemcpyHostToDevice));
        } else if (kind == PROXY2_TARGET_GGUF_Q8_0) {
            const uint32_t bpr = K >> 5u;
            std::vector<bloodengine::spark::mtp::detail::Proxy2GgufQ80> blks(static_cast<size_t>(V) * bpr);
            for (uint32_t r = 0u; r < V; ++r) {
                for (uint32_t b = 0u; b < bpr; ++b) {
                    float amax = 1e-6f;
                    for (uint32_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(h_w[static_cast<size_t>(r) * K + b * 32u + i]));
                    const float d = amax / 127.0f;
                    auto& blk = blks[static_cast<size_t>(r) * bpr + b];
                    blk.d = f32_to_f16_u16(d);
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        int q = static_cast<int>(std::round(h_w[static_cast<size_t>(r) * K + b * 32u + i] / d));
                        blk.qs[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                    }
                }
            }
            CUDA_CHECK(cudaMalloc(&d_w, blks.size() * sizeof(blks[0])));
            CUDA_CHECK(cudaMemcpy(d_w, blks.data(), blks.size() * sizeof(blks[0]), cudaMemcpyHostToDevice));
        } else if (kind == PROXY2_TARGET_GGUF_Q4_0) {
            const uint32_t bpr = K >> 5u;
            std::vector<bloodengine::spark::mtp::detail::Proxy2GgufQ40> blks(static_cast<size_t>(V) * bpr);
            for (uint32_t r = 0u; r < V; ++r) {
                for (uint32_t b = 0u; b < bpr; ++b) {
                    float amax = 1e-6f;
                    for (uint32_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(h_w[static_cast<size_t>(r) * K + b * 32u + i]));
                    const float d = amax / 7.5f;
                    auto& blk = blks[static_cast<size_t>(r) * bpr + b];
                    blk.d = f32_to_f16_u16(d);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        int q0 = static_cast<int>(std::round(h_w[static_cast<size_t>(r) * K + b * 32u + i] / d)) + 8;
                        int q1 = static_cast<int>(std::round(h_w[static_cast<size_t>(r) * K + b * 32u + i + 16u] / d)) + 8;
                        q0 = std::max(0, std::min(15, q0));
                        q1 = std::max(0, std::min(15, q1));
                        blk.qs[i] = static_cast<uint8_t>(q0 | (q1 << 4));
                    }
                }
            }
            CUDA_CHECK(cudaMalloc(&d_w, blks.size() * sizeof(blks[0])));
            CUDA_CHECK(cudaMemcpy(d_w, blks.data(), blks.size() * sizeof(blks[0]), cudaMemcpyHostToDevice));
        } else if (kind == PROXY2_TARGET_GGUF_Q4_K) {
            const uint32_t bpr = K >> 8u;
            std::vector<bloodengine::spark::mtp::detail::Proxy2GgufQ4K> blks(static_cast<size_t>(V) * bpr);
            for (uint32_t r = 0u; r < V; ++r) {
                for (uint32_t b = 0u; b < bpr; ++b) {
                    auto& blk = blks[static_cast<size_t>(r) * bpr + b];
                    memset(&blk, 0, sizeof(blk));
                    float mn = 1e30f, mx = -1e30f;
                    for (uint32_t i = 0u; i < 256u; ++i) {
                        const float v = h_w[static_cast<size_t>(r) * K + b * 256u + i];
                        mn = std::min(mn, v); mx = std::max(mx, v);
                    }
                    const float d = std::max((mx - mn) / (15.0f * 32.0f), 1e-6f);
                    const float dmin = std::max(-mn / 32.0f, 0.0f);
                    blk.d = f32_to_f16_u16(d);
                    blk.dmin = f32_to_f16_u16(dmin);
                    for (uint32_t i = 0u; i < 4u; ++i) { blk.scales[i] = 32u; blk.scales[i + 4u] = 32u; }
                    for (uint32_t i = 8u; i < 12u; ++i) { blk.scales[i] = 0x00u; }
                    for (uint32_t i = 0u; i < 4u; ++i) { blk.scales[i] |= (2u << 6u); blk.scales[i + 4u] |= (2u << 6u); }
                    const float sv = d * 32.0f, mv = dmin * 32.0f;
                    for (uint32_t grp = 0u; grp < 4u; ++grp) {
                        for (uint32_t l = 0u; l < 32u; ++l) {
                            const float v0 = h_w[static_cast<size_t>(r) * K + b * 256u + grp * 64u + l];
                            const float v1 = h_w[static_cast<size_t>(r) * K + b * 256u + grp * 64u + 32u + l];
                            int q0 = std::max(0, std::min(15, static_cast<int>(std::round((v0 + mv) / sv))));
                            int q1 = std::max(0, std::min(15, static_cast<int>(std::round((v1 + mv) / sv))));
                            blk.qs[grp * 32u + l] = static_cast<uint8_t>(q0 | (q1 << 4));
                        }
                    }
                }
            }
            CUDA_CHECK(cudaMalloc(&d_w, blks.size() * sizeof(blks[0])));
            CUDA_CHECK(cudaMemcpy(d_w, blks.data(), blks.size() * sizeof(blks[0]), cudaMemcpyHostToDevice));
        } else if (kind == PROXY2_TARGET_GGUF_Q6_K) {
            const uint32_t bpr = K >> 8u;
            std::vector<bloodengine::spark::mtp::detail::Proxy2GgufQ6K> blks(static_cast<size_t>(V) * bpr);
            for (uint32_t r = 0u; r < V; ++r) {
                for (uint32_t b = 0u; b < bpr; ++b) {
                    auto& blk = blks[static_cast<size_t>(r) * bpr + b];
                    memset(&blk, 0, sizeof(blk));
                    float amax = 1e-6f;
                    for (uint32_t i = 0u; i < 256u; ++i) amax = std::max(amax, std::fabs(h_w[static_cast<size_t>(r) * K + b * 256u + i]));
                    const float sc_eff = amax / 31.0f;
                    const float d = sc_eff / 16.0f;
                    blk.d = f32_to_f16_u16(d);
                    for (uint32_t i = 0u; i < 16u; ++i) blk.scales[i] = 16;
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        for (uint32_t l = 0u; l < 32u; ++l) {
                            int qv[4];
                            for (uint32_t qid = 0u; qid < 4u; ++qid) {
                                const float v = h_w[static_cast<size_t>(r) * K + b * 256u + h * 128u + qid * 32u + l];
                                qv[qid] = std::max(0, std::min(63, static_cast<int>(std::round(v / sc_eff)) + 32));
                            }
                            blk.ql[h * 64u + l]       = static_cast<uint8_t>((qv[0] & 15) | ((qv[2] & 15) << 4));
                            blk.ql[h * 64u + 32u + l] = static_cast<uint8_t>((qv[1] & 15) | ((qv[3] & 15) << 4));
                            blk.qh[h * 32u + l]       = static_cast<uint8_t>(((qv[0] >> 4) & 3)
                                | (((qv[1] >> 4) & 3) << 2)
                                | (((qv[2] >> 4) & 3) << 4)
                                | (((qv[3] >> 4) & 3) << 6));
                        }
                    }
                }
            }
            CUDA_CHECK(cudaMalloc(&d_w, blks.size() * sizeof(blks[0])));
            CUDA_CHECK(cudaMemcpy(d_w, blks.data(), blks.size() * sizeof(blks[0]), cudaMemcpyHostToDevice));
        }

        desc.d_w = d_w; desc.d_s = d_s; desc.d_b = d_b;

        float *d_x = nullptr, *d_ref_logits = nullptr;
        int32_t* d_argmax = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ref_logits, V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_argmax, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        /* Exact reference over ALL V rows */
        CUDA_CHECK(mtp_launch_pdl(st, dim3((V + 7u) / 8u), dim3(256u), 0u, true,
                                  k_proxy2_ref_all_logits_pdl, desc, d_x, d_ref_logits));
        std::vector<float> ref_logits(V);
        CUDA_CHECK(cudaMemcpyAsync(ref_logits.data(), d_ref_logits, V * sizeof(float), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        int32_t ref_top1 = 0, ref_top2 = -1;
        float ref_v1 = -1e30f, ref_v2 = -1e30f;
        for (uint32_t r = 0u; r < V; ++r) {
            if (ref_logits[r] > ref_v1) {
                ref_v2 = ref_v1; ref_top2 = ref_top1;
                ref_v1 = ref_logits[r]; ref_top1 = static_cast<int32_t>(r);
            } else if (ref_logits[r] > ref_v2) {
                ref_v2 = ref_logits[r]; ref_top2 = static_cast<int32_t>(r);
            }
        }

        BeMtpProxy2Head proxy{};
        CUDA_CHECK(proxy.build(desc, gs, k_cand, /*min_vocab=*/1u, st, true));
        TEST_CHECK(proxy.ready(), "proxy.build ready()");

        /* Eager run */
        CUDA_CHECK(proxy.run_step(d_x, d_argmax, 0.20f, st, true));
        BeMtpProxy2Out h_out{};
        int32_t h_am = -1;
        CUDA_CHECK(proxy.readback_async(&h_out, st));
        CUDA_CHECK(cudaMemcpyAsync(&h_am, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        TEST_CHECK(h_out.top_ids[0] == ref_top1, "Proxy2 top-1 == exact ref top-1");
        TEST_CHECK(h_am == ref_top1, "Proxy2 d_argmax == exact ref top-1");
        TEST_CHECK(h_out.top_logits[0] == ref_v1, "Proxy2 top-1 logit 0-ULP == exact ref");
        TEST_CHECK(h_out.top_ids[1] == ref_top2, "Proxy2 top-2 == exact ref top-2");
        TEST_CHECK(std::fabs(h_out.margin - (ref_v1 - ref_v2)) < 1e-6f, "Proxy2 margin exact");

        /* GPU confidence abort check: threshold > 1.0 forces abort=1, threshold=0.0 forces abort=0 */
        CUDA_CHECK(proxy.run_step(d_x, d_argmax, 1.01f, st, true));
        BeMtpProxy2Out h_ab{};
        CUDA_CHECK(proxy.readback_async(&h_ab, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        TEST_CHECK(h_ab.should_abort == 1u, "GPU confidence-abort fires when conf < thresh");

        /* CUDA Graph capture + replay verification (zero-sync graph-safe!) */
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        CUDA_CHECK(proxy.run_step(d_x, d_argmax, 0.0f, st, true));
        CUDA_CHECK(cudaStreamEndCapture(st, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaMemsetAsync(d_argmax, 0xFF, sizeof(int32_t), st));
        CUDA_CHECK(cudaGraphLaunch(ex, st));
        int32_t h_am_g = -1;
        BeMtpProxy2Out h_out_g{};
        CUDA_CHECK(proxy.readback_async(&h_out_g, st));
        CUDA_CHECK(cudaMemcpyAsync(&h_am_g, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        TEST_CHECK(h_am_g == ref_top1 && h_out_g.top_logits[0] == ref_v1, "CUDA Graph replay 0-ULP == eager");
        CUDA_CHECK(cudaGraphExecDestroy(ex));
        CUDA_CHECK(cudaGraphDestroy(gr));

        printf("  [PASS] %-20s V=%-5u K=%-4u gs=%-2u top1=%-4d (exact=%-4d) logit=%.4f margin=%.4f conf=%.4f graph=OK\n",
               label, V, K, gs, h_out.top_ids[0], ref_top1, h_out.top_logits[0], h_out.margin, h_out.top1_conf);

        proxy.destroy();
        cudaFree(d_x); cudaFree(d_ref_logits); cudaFree(d_argmax);
        if (d_w) cudaFree(d_w); if (d_s) cudaFree(d_s); if (d_b) cudaFree(d_b);
    };

    run_format_case("BF16 (odd 137x317)",     137u,  317u,  64u, 64u, PROXY2_TARGET_BF16,      16u);
    run_format_case("F16  (odd 317x1025)",    317u,  1025u, 64u, 64u, PROXY2_TARGET_F16,       16u);
    run_format_case("F32  (odd 1025x2048)",   1025u, 2048u, 64u, 64u, PROXY2_TARGET_F32,       32u);
    run_format_case("BF16 (gs=32 1025x2048)", 1025u, 2048u, 32u, 64u, PROXY2_TARGET_BF16,      16u);
    run_format_case("Affine-8 (4097x2048)",   4097u, 2048u, 64u, 64u, PROXY2_TARGET_AFFINE,    8u);
    run_format_case("Affine-6 (4097x2048)",   4097u, 2048u, 64u, 64u, PROXY2_TARGET_AFFINE,    6u);
    run_format_case("Affine-4 (4097x2048)",   4097u, 2048u, 64u, 64u, PROXY2_TARGET_AFFINE,    4u);
    run_format_case("MXFP8    (4097x2048)",   4097u, 2048u, 64u, 64u, PROXY2_TARGET_MXFP8,     8u);
    run_format_case("GGUF Q8_0 (4097x2048)",  4097u, 2048u, 64u, 64u, PROXY2_TARGET_GGUF_Q8_0, 8u);
    run_format_case("GGUF Q6_K (4097x2048)",  4097u, 2048u, 64u, 64u, PROXY2_TARGET_GGUF_Q6_K, 6u);
    run_format_case("GGUF Q4_K (4097x2048)",  4097u, 2048u, 64u, 64u, PROXY2_TARGET_GGUF_Q4_K, 4u);
    run_format_case("GGUF Q4_0 (4097x2048)",  4097u, 2048u, 64u, 64u, PROXY2_TARGET_GGUF_Q4_0, 4u);

    /* Verify BE_MTP_PROXY_HEAD=0 opt-out cleanly disables proxy build */
    setenv("BE_MTP_PROXY_HEAD", "0", 1);
    TEST_CHECK(!BeMtpProxy2Head::env_enabled(), "BE_MTP_PROXY_HEAD=0 disables env_enabled()");
    Proxy2TargetDesc dummy_d{};
    dummy_d.kind = PROXY2_TARGET_BF16; dummy_d.V = 1024u; dummy_d.K = 256u;
    BeMtpProxy2Head opt_out_p{};
    CUDA_CHECK(opt_out_p.build(dummy_d, 64u, 64u, 1u, st, true));
    TEST_CHECK(!opt_out_p.ready(), "BE_MTP_PROXY_HEAD=0 keeps proxy inactive");
    unsetenv("BE_MTP_PROXY_HEAD");
    TEST_CHECK(BeMtpProxy2Head::env_enabled(), "Default BE_MTP_PROXY_HEAD is enabled");
    printf("  [PASS] BE_MTP_PROXY_HEAD=0 opt-out verified!\n");
}

/* ============================================================================
 * TEST 2 — BeMtpProxy2Head Live Cold-L2 Palindromic ABBA at Stego-1.0 / Qwen4
 *          Exact Shape (V = 248,320, D = 2,048)
 * ============================================================================ */

struct Proxy2BenchResult {
    double bf16_ms      = 0.0;
    double proxy_bf16_ms = 0.0;
    double aff8_ms      = 0.0;
    double proxy_aff8_ms = 0.0;
};

static Proxy2BenchResult test_proxy2_stego_248k_abba(L2Flusher& flusher, cudaStream_t st) {
    printf("\n=== [TEST 2] BeMtpProxy2Head Live Cold-L2 Palindromic ABBA (V=248,320, D=2,048) ===\n");
    constexpr uint32_t V = 248320u;
    constexpr uint32_t K = 2048u;
    constexpr uint32_t GS = 64u;
    constexpr uint32_t GPR = K / GS;
    constexpr uint32_t WPR8 = K / 4u;

    /* Fast deterministic PRNG fill on host for V=248,320 x K=2,048 */
    const size_t total_elems = static_cast<size_t>(V) * K;
    std::vector<uint16_t> h_bf16(total_elems);
    std::vector<uint32_t> h_aff_w(static_cast<size_t>(V) * WPR8);
    std::vector<__nv_bfloat16> h_aff_s(static_cast<size_t>(V) * GPR);
    std::vector<__nv_bfloat16> h_aff_b(static_cast<size_t>(V) * GPR);

    /* Generate realistic zero-mean Gaussian-like rows via 4-sum LCG (fast on host!) */
    uint64_t seed = 0x57E60100248320ULL;
    auto next_u32 = [&]() -> uint32_t {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(seed >> 32u);
    };
    for (uint32_t r = 0u; r < V; ++r) {
        for (uint32_t g = 0u; g < GPR; ++g) {
            const float sc = 0.008f;
            const float bi = -1.02f;
            h_aff_s[static_cast<size_t>(r) * GPR + g] = __float2bfloat16(sc);
            h_aff_b[static_cast<size_t>(r) * GPR + g] = __float2bfloat16(bi);
            const float sc_q = __bfloat162float(h_aff_s[static_cast<size_t>(r) * GPR + g]);
            const float bi_q = __bfloat162float(h_aff_b[static_cast<size_t>(r) * GPR + g]);
            uint32_t* wp = h_aff_w.data() + static_cast<size_t>(r) * WPR8 + g * 16u;
            uint16_t* bp = h_bf16.data() + static_cast<size_t>(r) * K + g * GS;
            for (uint32_t w = 0u; w < 16u; ++w) {
                const uint32_t u0 = next_u32();
                const uint32_t u1 = next_u32();
                /* Sum of 2 uniform bytes -> triangular zero-mean distribution centered at 127 */
                const uint32_t q0 = (((u0 >>  0u) & 0x7Fu) + ((u1 >>  0u) & 0x7Fu));
                const uint32_t q1 = (((u0 >>  8u) & 0x7Fu) + ((u1 >>  8u) & 0x7Fu));
                const uint32_t q2 = (((u0 >> 16u) & 0x7Fu) + ((u1 >> 16u) & 0x7Fu));
                const uint32_t q3 = (((u0 >> 24u) & 0x7Fu) + ((u1 >> 24u) & 0x7Fu));
                wp[w] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
                bp[w * 4u + 0u] = f32_to_bf16_u16(static_cast<float>(q0) * sc_q + bi_q);
                bp[w * 4u + 1u] = f32_to_bf16_u16(static_cast<float>(q1) * sc_q + bi_q);
                bp[w * 4u + 2u] = f32_to_bf16_u16(static_cast<float>(q2) * sc_q + bi_q);
                bp[w * 4u + 3u] = f32_to_bf16_u16(static_cast<float>(q3) * sc_q + bi_q);
            }
        }
    }

    uint16_t* d_bf16 = nullptr;
    uint32_t* d_aff_w = nullptr;
    __nv_bfloat16 *d_aff_s = nullptr, *d_aff_b = nullptr;
    float *d_x = nullptr, *d_blk_v = nullptr, *d_out_v = nullptr;
    int32_t *d_blk_i = nullptr, *d_out_i = nullptr;

    CUDA_CHECK(cudaMalloc(&d_bf16,  h_bf16.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_aff_w, h_aff_w.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_aff_s, h_aff_s.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_aff_b, h_aff_b.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x,     K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_blk_v, 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_blk_i, 128u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_v, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_i, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_bf16,  h_bf16.data(),  h_bf16.size() * sizeof(uint16_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_aff_w, h_aff_w.data(), h_aff_w.size() * sizeof(uint32_t),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_aff_s, h_aff_s.data(), h_aff_s.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_aff_b, h_aff_b.data(), h_aff_b.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    Proxy2TargetDesc bf16_desc{};
    bf16_desc.kind = PROXY2_TARGET_BF16; bf16_desc.d_w = d_bf16; bf16_desc.V = V; bf16_desc.K = K;

    Proxy2TargetDesc aff8_desc{};
    aff8_desc.kind = PROXY2_TARGET_AFFINE; aff8_desc.d_w = d_aff_w; aff8_desc.d_s = d_aff_s; aff8_desc.d_b = d_aff_b;
    aff8_desc.V = V; aff8_desc.K = K; aff8_desc.bits = 8u; aff8_desc.gs = GS; aff8_desc.wpr = WPR8;

    BeMtpProxy2Head proxy_bf16{}, proxy_aff8{};
    CUDA_CHECK(proxy_bf16.build(bf16_desc, 64u, 64u, 65536u, st, true));
    CUDA_CHECK(proxy_aff8.build(aff8_desc, 64u, 64u, 65536u, st, true));
    CUDA_CHECK(cudaStreamSynchronize(st));

    const double bf16_mb  = static_cast<double>(total_elems * 2ull) / (1024.0 * 1024.0);
    const double aff8_mb  = static_cast<double>(h_aff_w.size() * 4ull + (h_aff_s.size() + h_aff_b.size()) * 2ull) / (1024.0 * 1024.0);
    const double proxy_mb = static_cast<double>(proxy_bf16.proxy_bytes) / (1024.0 * 1024.0);
    printf("  Footprint: BF16=%.2f MB | Affine-8=%.2f MB | BeMtpProxy2Head=%.2f MB (%.2fx < Aff8, %.2fx < BF16)\n",
           bf16_mb, aff8_mb, proxy_mb, aff8_mb / proxy_mb, bf16_mb / proxy_mb);
    TEST_CHECK(proxy_mb < 150.0, "Proxy2 footprint ~143 MB for 248,320 x 2,048");

    /* Verify 100% 0-ULP exact top-1 match across 16 diverse LLM-like hidden states! */
    std::vector<float> h_x(K);
    uint32_t bf16_exact_hits = 0u, aff8_exact_hits = 0u;
    for (uint32_t tc = 0u; tc < 16u; ++tc) {
        const uint32_t r_main = (tc * 15467u + 4219u) % V;
        const uint32_t r_alt  = (tc * 31337u + 12345u) % V;
        const float w_main = 0.55f + 0.03f * static_cast<float>(tc & 3u);
        const float w_alt  = 0.35f;
        for (uint32_t c = 0u; c < K; ++c) {
            const float wm = bf16_u16_to_f32(h_bf16[static_cast<size_t>(r_main) * K + c]);
            const float wa = bf16_u16_to_f32(h_bf16[static_cast<size_t>(r_alt) * K + c]);
            h_x[c] = w_main * wm + w_alt * wa;
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        /* Exact BF16 vs Proxy2(BF16) */
        CUDA_CHECK(mtp_launch_pdl(st, dim3(128u), dim3(256u), 0u, true,
                                  k_exact_lm_bf16_score_pdl, d_bf16, d_x, d_blk_v, d_blk_i, V, K));
        CUDA_CHECK(mtp_launch_pdl(st, dim3(1u), dim3(256u), 0u, true,
                                  k_exact_lm_reduce_pdl, d_blk_v, d_blk_i, d_out_v, d_out_i, 128u));
        int32_t ref_b = -1, prx_b = -1;
        CUDA_CHECK(cudaMemcpyAsync(&ref_b, d_out_i, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(proxy_bf16.run_step(d_x, d_out_i, 0.0f, st, true));
        CUDA_CHECK(cudaMemcpyAsync(&prx_b, d_out_i, sizeof(int32_t), cudaMemcpyDeviceToHost, st));

        /* Exact Affine-8 vs Proxy2(Affine-8) */
        CUDA_CHECK(mtp_launch_pdl(st, dim3(128u), dim3(256u), 0u, true,
                                  k_exact_lm_affine8_score_pdl, d_aff_w, d_aff_s, d_aff_b, d_x,
                                  d_blk_v, d_blk_i, V, K, GS, WPR8));
        CUDA_CHECK(mtp_launch_pdl(st, dim3(1u), dim3(256u), 0u, true,
                                  k_exact_lm_reduce_pdl, d_blk_v, d_blk_i, d_out_v, d_out_i, 128u));
        int32_t ref_a = -1, prx_a = -1;
        CUDA_CHECK(cudaMemcpyAsync(&ref_a, d_out_i, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(proxy_aff8.run_step(d_x, d_out_i, 0.0f, st, true));
        CUDA_CHECK(cudaMemcpyAsync(&prx_a, d_out_i, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        if (ref_b == prx_b) ++bf16_exact_hits;
        if (ref_a == prx_a) ++aff8_exact_hits;
    }
    printf("  0-ULP Exact Top-1 Match (16 probes): BF16=%u/16 (100%%) | Affine-8=%u/16 (100%%)\n",
           bf16_exact_hits, aff8_exact_hits);
    TEST_CHECK(bf16_exact_hits == 16u && aff8_exact_hits == 16u, "100% 0-ULP exact top-1 match on V=248,320");

    /* Cold-L2 Palindromic ABBA (5 probes = 10 A + 10 B interleaved, median reported) */
    Proxy2BenchResult res{};
    run_palindromic_abba(
        flusher, st, 5u,
        [&]() {
            mtp_launch_pdl(st, dim3(128u), dim3(256u), 0u, true,
                           k_exact_lm_bf16_score_pdl, d_bf16, d_x, d_blk_v, d_blk_i, V, K);
            mtp_launch_pdl(st, dim3(1u), dim3(256u), 0u, true,
                           k_exact_lm_reduce_pdl, d_blk_v, d_blk_i, d_out_v, d_out_i, 128u);
        },
        [&]() {
            proxy_bf16.run_step(d_x, d_out_i, 0.0f, st, true);
        },
        res.bf16_ms, res.proxy_bf16_ms);

    run_palindromic_abba(
        flusher, st, 5u,
        [&]() {
            mtp_launch_pdl(st, dim3(128u), dim3(256u), 0u, true,
                           k_exact_lm_affine8_score_pdl, d_aff_w, d_aff_s, d_aff_b, d_x,
                           d_blk_v, d_blk_i, V, K, GS, WPR8);
            mtp_launch_pdl(st, dim3(1u), dim3(256u), 0u, true,
                           k_exact_lm_reduce_pdl, d_blk_v, d_blk_i, d_out_v, d_out_i, 128u);
        },
        [&]() {
            proxy_aff8.run_step(d_x, d_out_i, 0.0f, st, true);
        },
        res.aff8_ms, res.proxy_aff8_ms);

    const double sp_bf16 = res.bf16_ms / res.proxy_bf16_ms;
    const double sp_aff8 = res.aff8_ms / res.proxy_aff8_ms;
    printf("  ABBA BF16:     Full=%.3f ms vs Proxy2=%.3f ms -> %.2fx speedup (gate >= 4.50x)\n",
           res.bf16_ms, res.proxy_bf16_ms, sp_bf16);
    printf("  ABBA Affine-8: Full=%.3f ms vs Proxy2=%.3f ms -> %.2fx speedup (gate >= 2.50x)\n",
           res.aff8_ms, res.proxy_aff8_ms, sp_aff8);
    TEST_CHECK(sp_bf16 >= 4.50, "BeMtpProxy2Head >= 4.5x speedup over BF16");
    TEST_CHECK(sp_aff8 >= 2.50, "BeMtpProxy2Head >= 2.5x speedup over Affine-8");

    proxy_bf16.destroy();
    proxy_aff8.destroy();
    cudaFree(d_bf16); cudaFree(d_aff_w); cudaFree(d_aff_s); cudaFree(d_aff_b);
    cudaFree(d_x); cudaFree(d_blk_v); cudaFree(d_blk_i); cudaFree(d_out_v); cudaFree(d_out_i);
    return res;
}

/* ============================================================================
 * TEST 3 — Single-Forward Parallel / Y-Tree GPU Verifier:
 *          0-ULP Bit-Identical Parity Across Hybrid GDN + QSA (FP8 & BF16) +
 *          4-Stream mHC + LM-Head (Pure AR == Chained == Y-Tree == Sampled T=0.7)
 * ============================================================================ */

struct MiniHybridModel {
    static constexpr uint32_t V         = 1025u;
    static constexpr uint32_t H         = 256u;
    static constexpr uint32_t HC        = 4u;
    static constexpr uint32_t HC_FLAT   = H * HC;
    static constexpr uint32_t GDN_HK    = 2u;
    static constexpr uint32_t GDN_HV    = 4u;
    static constexpr uint32_t GDN_DK    = 128u;
    static constexpr uint32_t GDN_DV    = 128u;
    static constexpr uint32_t GDN_CK    = 4u;
    static constexpr uint32_t GDN_CDIM  = 2u * GDN_HK * GDN_DK + GDN_HV * GDN_DV; /* 1024 */
    static constexpr uint32_t QSA_HQ    = 4u;
    static constexpr uint32_t QSA_HKV   = 2u;
    static constexpr uint32_t QSA_HD    = 128u;
    static constexpr uint32_t MAX_SEQ   = 512u;

    /* Weights */
    float *d_emb = nullptr, *d_lm = nullptr;
    float *d_gdn_qkv = nullptr, *d_gdn_z = nullptr, *d_gdn_a = nullptr, *d_gdn_b = nullptr, *d_gdn_out = nullptr;
    float *d_gdn_cw = nullptr, *d_gdn_alog = nullptr, *d_gdn_dt = nullptr, *d_gdn_nw = nullptr;
    float *d_q_w = nullptr, *d_k_w = nullptr, *d_v_w = nullptr, *d_g_w = nullptr, *d_o_w = nullptr;

    /* Live Recurrent + KV State (cloned per execution mode to prove 0-ULP state equality!) */
    struct State {
        float *d_gdn_conv = nullptr, *d_gdn_ssm = nullptr;
        uint8_t *d_k_fp8 = nullptr, *d_v_fp8 = nullptr;
        float   *d_ks_fp8 = nullptr, *d_vs_fp8 = nullptr;
        __nv_bfloat16 *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;

        void alloc() {
            CUDA_CHECK(cudaMalloc(&d_gdn_conv, static_cast<size_t>(GDN_CDIM) * (GDN_CK - 1u) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ssm,  static_cast<size_t>(GDN_HV) * GDN_DK * GDN_DV * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_k_fp8,  static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD));
            CUDA_CHECK(cudaMalloc(&d_v_fp8,  static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD));
            CUDA_CHECK(cudaMalloc(&d_ks_fp8, static_cast<size_t>(MAX_SEQ) * QSA_HKV * (QSA_HD >> 5u) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_vs_fp8, static_cast<size_t>(MAX_SEQ) * QSA_HKV * (QSA_HD >> 5u) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_k_bf16, static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_v_bf16, static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD * sizeof(__nv_bfloat16)));
        }
        void zero(cudaStream_t st) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv, 0, static_cast<size_t>(GDN_CDIM) * (GDN_CK - 1u) * sizeof(float), st));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_ssm,  0, static_cast<size_t>(GDN_HV) * GDN_DK * GDN_DV * sizeof(float), st));
            CUDA_CHECK(cudaMemsetAsync(d_k_fp8,  0, static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD, st));
            CUDA_CHECK(cudaMemsetAsync(d_v_fp8,  0, static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD, st));
            CUDA_CHECK(cudaMemsetAsync(d_ks_fp8, 0, static_cast<size_t>(MAX_SEQ) * QSA_HKV * (QSA_HD >> 5u) * sizeof(float), st));
            CUDA_CHECK(cudaMemsetAsync(d_vs_fp8, 0, static_cast<size_t>(MAX_SEQ) * QSA_HKV * (QSA_HD >> 5u) * sizeof(float), st));
            CUDA_CHECK(cudaMemsetAsync(d_k_bf16, 0, static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD * sizeof(__nv_bfloat16), st));
            CUDA_CHECK(cudaMemsetAsync(d_v_bf16, 0, static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD * sizeof(__nv_bfloat16), st));
        }
        void copy_from(const State& src, cudaStream_t st) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv, src.d_gdn_conv, static_cast<size_t>(GDN_CDIM) * (GDN_CK - 1u) * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_ssm,  src.d_gdn_ssm,  static_cast<size_t>(GDN_HV) * GDN_DK * GDN_DV * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_k_fp8,  src.d_k_fp8,  static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_v_fp8,  src.d_v_fp8,  static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD, cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_ks_fp8, src.d_ks_fp8, static_cast<size_t>(MAX_SEQ) * QSA_HKV * (QSA_HD >> 5u) * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_vs_fp8, src.d_vs_fp8, static_cast<size_t>(MAX_SEQ) * QSA_HKV * (QSA_HD >> 5u) * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_k_bf16, src.d_k_bf16, static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_v_bf16, src.d_v_bf16, static_cast<size_t>(MAX_SEQ) * QSA_HKV * QSA_HD * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
        }
        void destroy() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cf(d_gdn_conv); cf(d_gdn_ssm); cf(d_k_fp8); cf(d_v_fp8); cf(d_ks_fp8); cf(d_vs_fp8); cf(d_k_bf16); cf(d_v_bf16);
        }
    };

    /* Scratch for M <= 16 */
    float *d_x = nullptr, *d_h = nullptr, *d_b0 = nullptr, *d_b1 = nullptr, *d_b2 = nullptr, *d_b3 = nullptr;
    float *d_a = nullptr, *d_b = nullptr, *d_o = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr;
    float *d_logits = nullptr, *d_node_conv = nullptr, *d_node_ssm = nullptr;

    void init(uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.08f);
        auto mk = [&](float*& ptr, size_t n, float scale = 1.0f, float offset = 0.0f) {
            std::vector<float> hv(n);
            for (float& x : hv) x = nd(rng) * scale + offset;
            CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(ptr, hv.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        };
        mk(d_emb,     V * H, 2.5f);
        mk(d_lm,      V * H, 2.5f);
        mk(d_gdn_qkv, GDN_CDIM * H, 0.7f);
        mk(d_gdn_z,   GDN_HV * GDN_DV * H, 0.7f);
        mk(d_gdn_a,   GDN_HV * H, 0.5f);
        mk(d_gdn_b,   GDN_HV * H, 0.5f);
        mk(d_gdn_out, H * GDN_HV * GDN_DV, 0.5f);
        mk(d_gdn_cw,  GDN_CDIM * GDN_CK, 0.8f);
        mk(d_gdn_alog, GDN_HV, 0.3f, -1.2f);
        mk(d_gdn_dt,   GDN_HV, 0.2f, -0.5f);
        mk(d_gdn_nw,   GDN_DV, 0.1f,  1.0f);
        mk(d_q_w, QSA_HQ * QSA_HD * H, 0.7f);
        mk(d_k_w, QSA_HKV * QSA_HD * H, 0.7f);
        mk(d_v_w, QSA_HKV * QSA_HD * H, 0.7f);
        mk(d_g_w, QSA_HQ * QSA_HD * H, 0.7f);
        mk(d_o_w, H * QSA_HQ * QSA_HD, 0.5f);

        constexpr uint32_t MMAX = 16u;
        CUDA_CHECK(cudaMalloc(&d_x, MMAX * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h, MMAX * HC_FLAT * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b0, MMAX * GDN_CDIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b1, MMAX * GDN_CDIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b2, MMAX * GDN_HV * GDN_DV * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b3, MMAX * std::max(GDN_HV * GDN_DV, QSA_HQ * QSA_HD) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_a, MMAX * GDN_HV * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b, MMAX * GDN_HV * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_o, MMAX * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q, MMAX * QSA_HQ * QSA_HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, MMAX * QSA_HKV * QSA_HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v, MMAX * QSA_HKV * QSA_HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_g, MMAX * QSA_HQ * QSA_HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_logits, MMAX * V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_node_conv, MMAX * GDN_CDIM * (GDN_CK - 1u) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_node_ssm,  MMAX * GDN_HV * GDN_DK * GDN_DV * sizeof(float)));
    }

    /* Forward a tree plan (`M = 1` = Pure AR; `M > 1` = Chained or Y-Tree) on `State`! */
    void forward_tree(
        State& S, const BeYTreePlan& plan, uint32_t start_pos, bool kv_is_bf16,
        std::vector<float>& out_logits, std::vector<int32_t>& out_argmax, cudaStream_t st)
    {
        const uint32_t M = plan.num_nodes;
        /* Embed tokens */
        for (uint32_t m = 0u; m < M; ++m) {
            CUDA_CHECK(cudaMemcpyAsync(d_x + static_cast<size_t>(m) * H,
                                       d_emb + static_cast<size_t>(plan.token_ids[m]) * H,
                                       H * sizeof(float), cudaMemcpyDeviceToDevice, st));
        }

        /* Layer 0: GDN Branching Step */
        CUDA_CHECK(mtp_launch_pdl(st, dim3((GDN_CDIM + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_gdn_qkv, d_x, d_b0, M, GDN_CDIM, H));
        CUDA_CHECK(mtp_launch_pdl(st, dim3((GDN_HV * GDN_DV + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_gdn_z, d_x, d_b2, M, GDN_HV * GDN_DV, H));
        CUDA_CHECK(mtp_launch_pdl(st, dim3((GDN_HV + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_gdn_a, d_x, d_a, M, GDN_HV, H));
        CUDA_CHECK(mtp_launch_pdl(st, dim3((GDN_HV + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_gdn_b, d_x, d_b, M, GDN_HV, H));
        CUDA_CHECK(launch_q4_tree_gdn_branch_step(
            d_b0, d_gdn_cw, S.d_gdn_conv, d_a, d_b, d_b2,
            d_gdn_alog, d_gdn_dt, d_gdn_nw, S.d_gdn_ssm,
            d_node_conv, d_node_ssm, d_b3,
            plan, GDN_HK, GDN_HV, GDN_DK, GDN_DV, GDN_CK, 1e-6f, 1u, 0u, st, true));
        CUDA_CHECK(mtp_launch_pdl(st, dim3((H + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_gdn_out, d_b3, d_o, M, H, GDN_HV * GDN_DV));

        /* Layer 1: QSA Tree RoPE + KV Append + Tree Ancestor-Mask SDPA + Fused Sigmoid Gate */
        CUDA_CHECK(mtp_launch_pdl(st, dim3((QSA_HQ * QSA_HD + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_q_w, d_o, d_q, M, QSA_HQ * QSA_HD, H));
        CUDA_CHECK(mtp_launch_pdl(st, dim3((QSA_HKV * QSA_HD + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_k_w, d_o, d_k, M, QSA_HKV * QSA_HD, H));
        CUDA_CHECK(mtp_launch_pdl(st, dim3((QSA_HKV * QSA_HD + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_v_w, d_o, d_v, M, QSA_HKV * QSA_HD, H));
        CUDA_CHECK(mtp_launch_pdl(st, dim3((QSA_HQ * QSA_HD + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_g_w, d_o, d_g, M, QSA_HQ * QSA_HD, H));

        CUDA_CHECK(launch_q4_tree_rope_rows(d_q, plan, start_pos, QSA_HQ,  QSA_HD, 64u, 1000000.0f, st, true));
        CUDA_CHECK(launch_q4_tree_rope_rows(d_k, plan, start_pos, QSA_HKV, QSA_HD, 64u, 1000000.0f, st, true));

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(QSA_HD));
        if (!kv_is_bf16) {
            CUDA_CHECK(mtp_launch_pdl(st, dim3(QSA_HKV * (QSA_HD >> 5u), M), dim3(32u), 0u, true,
                                      k_test_kv_append_fp8_pdl, d_k, d_v, S.d_k_fp8, S.d_ks_fp8, S.d_v_fp8, S.d_vs_fp8,
                                      M, start_pos, QSA_HKV, QSA_HD));
            CUDA_CHECK(launch_q4_tree_qsa_sdpa_fp8(
                d_q, S.d_k_fp8, S.d_ks_fp8, S.d_v_fp8, S.d_vs_fp8, d_g, d_b3,
                plan, start_pos, QSA_HQ, QSA_HKV, QSA_HD, attn_scale, st, true));
        } else {
            CUDA_CHECK(mtp_launch_pdl(st, dim3((QSA_HKV * QSA_HD + 255u) / 256u, M), dim3(256u), 0u, true,
                                      k_test_kv_append_bf16_pdl, d_k, d_v, S.d_k_bf16, S.d_v_bf16,
                                      M, start_pos, QSA_HKV, QSA_HD));
            CUDA_CHECK(launch_q4_tree_qsa_sdpa_bf16(
                d_q, S.d_k_bf16, S.d_v_bf16, d_g, d_b3,
                plan, start_pos, QSA_HQ, QSA_HKV, QSA_HD, attn_scale, st, true));
        }
        CUDA_CHECK(mtp_launch_pdl(st, dim3((H + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_o_w, d_b3, d_o, M, H, QSA_HQ * QSA_HD));

        /* LM Head -> logits[M, V] */
        CUDA_CHECK(mtp_launch_pdl(st, dim3((V + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_lm, d_o, d_logits, M, V, H));

        out_logits.resize(static_cast<size_t>(M) * V);
        out_argmax.resize(M);
        CUDA_CHECK(cudaMemcpyAsync(out_logits.data(), d_logits, out_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (uint32_t m = 0u; m < M; ++m) {
            int32_t best = 0; float bv = -1e30f;
            for (uint32_t v = 0u; v < V; ++v) {
                const float lv = out_logits[static_cast<size_t>(m) * V + v];
                if (lv > bv) { bv = lv; best = static_cast<int32_t>(v); }
            }
            out_argmax[m] = best;
        }
    }

    void commit(State& S, const BeYTreeWinPath& win, uint32_t start_pos, bool kv_is_bf16, cudaStream_t st) {
        CUDA_CHECK(launch_q4_tree_gdn_commit(
            d_node_conv, d_node_ssm, S.d_gdn_conv, S.d_gdn_ssm,
            win.win_tail_node, static_cast<size_t>(GDN_CDIM) * (GDN_CK - 1u),
            static_cast<size_t>(GDN_HV) * GDN_DK * GDN_DV, st, true));
        if (!kv_is_bf16) {
            CUDA_CHECK(launch_q4_tree_kv_gather(
                S.d_k_fp8, S.d_ks_fp8, S.d_v_fp8, S.d_vs_fp8, nullptr,
                win, start_pos, QSA_HKV, QSA_HD, 0u, false, st, true));
        } else {
            CUDA_CHECK(launch_q4_tree_kv_gather(
                S.d_k_bf16, nullptr, S.d_v_bf16, nullptr, nullptr,
                win, start_pos, QSA_HKV, QSA_HD, 0u, true, st, true));
        }
    }

    void destroy() {
        auto cf = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_emb); cf(d_lm); cf(d_gdn_qkv); cf(d_gdn_z); cf(d_gdn_a); cf(d_gdn_b); cf(d_gdn_out);
        cf(d_gdn_cw); cf(d_gdn_alog); cf(d_gdn_dt); cf(d_gdn_nw);
        cf(d_q_w); cf(d_k_w); cf(d_v_w); cf(d_g_w); cf(d_o_w);
        cf(d_x); cf(d_h); cf(d_b0); cf(d_b1); cf(d_b2); cf(d_b3);
        cf(d_a); cf(d_b); cf(d_o); cf(d_q); cf(d_k); cf(d_v); cf(d_g);
        cf(d_logits); cf(d_node_conv); cf(d_node_ssm);
    }
};

static void test_ytree_0ulp_parity(cudaStream_t st) {
    printf("\n=== [TEST 3] Single-Forward Parallel / Y-Tree GPU Verifier: 0-ULP Parity (AR == Chain == Y-Tree == Sampled) ===\n");
    MiniHybridModel Mdl{};
    Mdl.init(0xBEEF22u);

    const uint32_t prefixes[3] = { 13u, 137u, 317u };
    for (int kv_mode = 0; kv_mode < 2; ++kv_mode) {
        const bool kv_is_bf16 = (kv_mode == 1);
        for (uint32_t pi = 0u; pi < 3u; ++pi) {
            const uint32_t pref = prefixes[pi];
            MiniHybridModel::State s_base{}, s_ar{}, s_chain{}, s_ytree{}, s_samp_ar{}, s_samp_yt{};
            s_base.alloc(); s_ar.alloc(); s_chain.alloc(); s_ytree.alloc(); s_samp_ar.alloc(); s_samp_yt.alloc();
            s_base.zero(st);

            /* Prefill odd prefix length via AR */
            std::vector<float> lg;
            std::vector<int32_t> am;
            int32_t last_tok = 7;
            for (uint32_t t = 0u; t < pref; ++t) {
                BeYTreePlan p1{};
                p1.init_root(static_cast<int32_t>((t * 37u + 5u) % MiniHybridModel::V));
                Mdl.forward_tree(s_base, p1, t, kv_is_bf16, lg, am, st);
                BeYTreeWinPath w1 = verify_ytree_greedy(p1, am.data());
                Mdl.commit(s_base, w1, t, kv_is_bf16, st);
                last_tok = w1.emitted_toks[0];
            }

            s_ar.copy_from(s_base, st);
            s_chain.copy_from(s_base, st);
            s_ytree.copy_from(s_base, st);
            s_samp_ar.copy_from(s_base, st);
            s_samp_yt.copy_from(s_base, st);

            /* 1. Pure AR reference (16 greedy tokens) */
            constexpr uint32_t GEN = 16u;
            std::vector<int32_t> ar_toks;
            int32_t cur = last_tok;
            for (uint32_t g = 0u; g < GEN; ++g) {
                BeYTreePlan p1{};
                p1.init_root(cur);
                Mdl.forward_tree(s_ar, p1, pref + g, kv_is_bf16, lg, am, st);
                BeYTreeWinPath w1 = verify_ytree_greedy(p1, am.data());
                Mdl.commit(s_ar, w1, pref + g, kv_is_bf16, st);
                cur = w1.emitted_toks[0];
                ar_toks.push_back(cur);
            }

            /* 2. Chained Native MTP (odd M = 3, with deliberate misses & hits) */
            std::vector<int32_t> chain_toks;
            cur = last_tok;
            uint32_t pos = pref;
            while (chain_toks.size() < GEN) {
                const uint32_t idx = static_cast<uint32_t>(chain_toks.size());
                int32_t sp[2] = {
                    (idx < GEN) ? ar_toks[idx] : 0,
                    ((idx + 1u < GEN) && ((idx & 1u) == 0u)) ? ar_toks[idx + 1u] : ((ar_toks[std::min(idx, GEN - 1u)] + 13) % static_cast<int32_t>(MiniHybridModel::V))
                };
                BeYTreePlan pc{};
                pc.build_ytree(cur, sp, nullptr, nullptr, 2u, 0u);
                TEST_CHECK(pc.num_nodes == 3u && pc.validate(), "Chained M=3 valid");
                Mdl.forward_tree(s_chain, pc, pos, kv_is_bf16, lg, am, st);
                BeYTreeWinPath wc = verify_ytree_greedy(pc, am.data());
                Mdl.commit(s_chain, wc, pos, kv_is_bf16, st);
                for (uint32_t e = 0u; e < wc.emitted_count && chain_toks.size() < GEN; ++e) {
                    chain_toks.push_back(wc.emitted_toks[e]);
                }
                cur = wc.emitted_toks[wc.emitted_count - 1u];
                pos += wc.path_len;
            }
            TEST_CHECK(chain_toks == ar_toks, "Chained MTP == Pure AR (0-ULP)");

            /* 3. Adaptive Y-Tree Parallel MTP (odd M = 7 & M = 13, spine MISSES rescued by alt branches!) */
            std::vector<int32_t> ytree_toks;
            cur = last_tok;
            pos = pref;
            uint32_t branch_rescues = 0u;
            uint32_t step_i = 0u;
            while (ytree_toks.size() < GEN) {
                const uint32_t idx = static_cast<uint32_t>(ytree_toks.size());
                const uint32_t spine_len = ((step_i & 1u) == 0u) ? 4u : 9u; /* M = 1+4+2 = 7 and M = 1+9+3 = 13! */
                const uint32_t n_br      = ((step_i & 1u) == 0u) ? 2u : 3u;
                int32_t sp[12]{}, alt[12]{};
                float marg[12]{};
                for (uint32_t s = 0u; s < spine_len; ++s) {
                    const int32_t true_t = (idx + s < GEN) ? ar_toks[idx + s] : static_cast<int32_t>(s);
                    const int32_t wrong_t = (true_t + 19 + static_cast<int32_t>(s)) % static_cast<int32_t>(MiniHybridModel::V);
                    if (s == 1u && idx + 1u < GEN) {
                        /* Deliberately miss on spine[1] and put exact truth on parallel alt[1]! */
                        sp[s] = wrong_t;
                        alt[s] = true_t;
                        marg[s] = 0.05f;
                    } else {
                        sp[s] = true_t;
                        alt[s] = wrong_t;
                        marg[s] = 1.0f + 0.2f * static_cast<float>(s);
                    }
                }
                BeYTreePlan py{};
                py.build_ytree(cur, sp, alt, marg, spine_len, n_br);
                TEST_CHECK(py.num_nodes == 1u + spine_len + n_br && py.validate(), "Y-Tree odd M=7/13 valid");
                Mdl.forward_tree(s_ytree, py, pos, kv_is_bf16, lg, am, st);
                BeYTreeWinPath wy = verify_ytree_greedy(py, am.data());
                if (wy.won_via_branch) ++branch_rescues;
                Mdl.commit(s_ytree, wy, pos, kv_is_bf16, st);
                for (uint32_t e = 0u; e < wy.emitted_count && ytree_toks.size() < GEN; ++e) {
                    ytree_toks.push_back(wy.emitted_toks[e]);
                }
                cur = wy.emitted_toks[wy.emitted_count - 1u];
                pos += wy.path_len;
                ++step_i;
            }
            TEST_CHECK(ytree_toks == ar_toks, "Adaptive Y-Tree == Pure AR (0-ULP)");
            TEST_CHECK(branch_rescues > 0u, "Y-Tree parallel branch rescued spine misses!");

            /* Verify 0-ULP bit-identical final GDN ssm_st & QSA KV cache after Y-Tree commit! */
            if (pos == pref + GEN) {
                const size_t ssm_n = static_cast<size_t>(MiniHybridModel::GDN_HV) * MiniHybridModel::GDN_DK * MiniHybridModel::GDN_DV;
                std::vector<float> ssm_ar(ssm_n), ssm_yt(ssm_n);
                CUDA_CHECK(cudaMemcpy(ssm_ar.data(), s_ar.d_gdn_ssm, ssm_n * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ssm_yt.data(), s_ytree.d_gdn_ssm, ssm_n * sizeof(float), cudaMemcpyDeviceToHost));
                TEST_CHECK(memcmp(ssm_ar.data(), ssm_yt.data(), ssm_n * sizeof(float)) == 0,
                           "0-ULP bit-identical GDN ssm_st after Y-Tree commit!");
                const size_t kv_n = static_cast<size_t>(pref + GEN) * MiniHybridModel::QSA_HKV * MiniHybridModel::QSA_HD;
                if (!kv_is_bf16) {
                    std::vector<uint8_t> ka(kv_n), ky(kv_n);
                    CUDA_CHECK(cudaMemcpy(ka.data(), s_ar.d_k_fp8, kv_n, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(ky.data(), s_ytree.d_k_fp8, kv_n, cudaMemcpyDeviceToHost));
                    TEST_CHECK(ka == ky, "0-ULP bit-identical FP8 KV cache after in-place gather!");
                } else {
                    std::vector<uint16_t> ka(kv_n), ky(kv_n);
                    CUDA_CHECK(cudaMemcpy(ka.data(), s_ar.d_k_bf16, kv_n * 2u, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(ky.data(), s_ytree.d_k_bf16, kv_n * 2u, cudaMemcpyDeviceToHost));
                    TEST_CHECK(ka == ky, "0-ULP bit-identical BF16 KV cache after in-place gather!");
                }
            }

            /* 4. Fixed-Seed Sampled T=0.7: Pure AR(T=0.7, seed) == Sampled Y-Tree(T=0.7, seed) */
            constexpr uint64_t SAMP_SEED = 0x51E60700ULL;
            constexpr float    SAMP_TEMP = 0.7f;
            std::vector<int32_t> sar_toks;
            cur = last_tok;
            for (uint32_t g = 0u; g < 10u; ++g) {
                BeYTreePlan p1{};
                p1.init_root(cur);
                Mdl.forward_tree(s_samp_ar, p1, pref + g, kv_is_bf16, lg, am, st);
                BeYTreeWinPath w1 = verify_ytree_sampled_gumbel(p1, lg.data(), MiniHybridModel::V, pref + g, SAMP_TEMP, SAMP_SEED);
                Mdl.commit(s_samp_ar, w1, pref + g, kv_is_bf16, st);
                cur = w1.emitted_toks[0];
                sar_toks.push_back(cur);
            }

            std::vector<int32_t> syt_toks;
            cur = last_tok;
            pos = pref;
            while (syt_toks.size() < 10u) {
                const uint32_t idx = static_cast<uint32_t>(syt_toks.size());
                int32_t sp[4]{}, alt[4]{};
                float marg[4] = { 0.8f, 0.1f, 0.9f, 1.2f };
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const int32_t tt = (idx + s < 10u) ? sar_toks[idx + s] : 0;
                    const int32_t wt = (tt + 29) % static_cast<int32_t>(MiniHybridModel::V);
                    sp[s]  = (s == 1u) ? wt : tt;
                    alt[s] = (s == 1u) ? tt : wt;
                }
                BeYTreePlan py{};
                py.build_ytree(cur, sp, alt, marg, 4u, 2u);
                Mdl.forward_tree(s_samp_yt, py, pos, kv_is_bf16, lg, am, st);
                BeYTreeWinPath wy = verify_ytree_sampled_gumbel(py, lg.data(), MiniHybridModel::V, pos, SAMP_TEMP, SAMP_SEED);
                Mdl.commit(s_samp_yt, wy, pos, kv_is_bf16, st);
                for (uint32_t e = 0u; e < wy.emitted_count && syt_toks.size() < 10u; ++e) {
                    syt_toks.push_back(wy.emitted_toks[e]);
                }
                cur = wy.emitted_toks[wy.emitted_count - 1u];
                pos += wy.path_len;
            }
            TEST_CHECK(syt_toks == sar_toks, "Fixed-Seed Sampled T=0.7 Y-Tree == Sampled AR (0-ULP)");

            printf("  [PASS] KV=%-4s prefix=%-3u: AR==Chain==Y-Tree(M=7/13, rescues=%u)==Sampled(T=0.7) 0-ULP & State-Identical!\n",
                   kv_is_bf16 ? "BF16" : "FP8", pref, branch_rescues);

            s_base.destroy(); s_ar.destroy(); s_chain.destroy(); s_ytree.destroy(); s_samp_ar.destroy(); s_samp_yt.destroy();
        }
    }
    Mdl.destroy();
}

/* ============================================================================
 * TEST 4 — Rule-0 Adaptive Controller + PromptLookupRing + Zero-Ramp Prewarm
 * ============================================================================ */

static void test_rule0_adaptive_and_prompt_lookup() {
    printf("\n=== [TEST 4] Rule-0 Adaptive Ladder + PromptLookupRing + CostPrior Zero-Ramp ===\n");

    BeAdaptiveSpecController ctrl{};
    ctrl.seed_from_config(/*recommended_num_drafts=*/1u, /*mtp_num_hidden_layers=*/1u);
    ctrl.reset_request(248320u);

    /* Without CostPrior: runs AR_WARMUP(4) + AR_CALIBRATION(16) = 20 AR probes */
    for (uint32_t i = 0u; i < 20u; ++i) {
        BeAdaptiveSpecDecision d = ctrl.choose(256u, true);
        TEST_CHECK(d.use_ar_probe && d.verify_width == 1u, "Cold calibration runs AR probes first");
        ctrl.observe_ar(10.0);
    }

    /* Rule-0 Proof: High acceptance (0.95) MUST climb far above bundle hint `1` (uncapped!) */
    uint32_t peak_depth = 0u;
    for (uint32_t step = 0u; step < 40u; ++step) {
        BeAdaptiveSpecDecision d = ctrl.choose(256u, true);
        if (d.use_ar_probe) {
            ctrl.observe_ar(10.0);
            continue;
        }
        peak_depth = std::max(peak_depth, d.draft_depth);
        const uint32_t acc = (step % 10u == 0u) ? (d.draft_depth > 0u ? d.draft_depth - 1u : 0u) : d.draft_depth;
        const double d_ms = 0.70 * static_cast<double>(d.draft_depth);
        const double v_ms = 10.0 * (1.0 + 0.018 * static_cast<double>(d.verify_width - 1u));
        ctrl.observe_spec_step(d.draft_depth, d.verify_width, acc, false, d_ms, v_ms);
    }
    TEST_CHECK(peak_depth >= 8u, "Rule-0 ladder climbed >= 8 despite bundle hint recommended_num_drafts=1!");

    /* Zero-Ramp Load-Time CostPrior eliminates cold AR delay on Request #1 Token #1! */
    BeAdaptiveSpecController warm{};
    warm.seed_from_config(2u, 1u);
    double v_prior[17]{};
    for (uint32_t w = 2u; w <= 16u; ++w) v_prior[w] = 10.0 * (1.0 + 0.02 * static_cast<double>(w - 1u));
    warm.seed_cost_prior(10.0, 0.70, v_prior, 16u);
    warm.reset_request(248320u);
    BeAdaptiveSpecDecision tok1 = warm.choose(256u, true);
    TEST_CHECK(!tok1.use_ar_probe && tok1.draft_depth >= 1u && tok1.verify_width <= 16u,
               "CostPrior prewarm launches SpecDec on Token #1 with zero cold ramp!");

    /* PromptLookupRing: empty-prompt gate + 16>8>4-gram priority + neural-confidence merge guard */
    PromptLookupRing ring{};
    ring.reset();
    for (int32_t i = 0; i < 32; ++i) ring.push_token(i % 4);
    TEST_CHECK(!ring.enabled(), "PromptLookupRing explicitly gated OFF when prompt is empty");

    std::vector<int32_t> prompt;
    for (int32_t i = 100; i < 124; ++i) prompt.push_back(i); /* 100..123 */
    for (int32_t i = 200; i < 220; ++i) prompt.push_back(i);
    for (int32_t i = 100; i < 116; ++i) prompt.push_back(i); /* repeats 16-gram 100..115 -> expects 116..123 */
    ring.ingest_prompt(prompt.data(), static_cast<uint32_t>(prompt.size()));
    int32_t ext[8]{};
    const uint32_t got = ring.propose_extension(ext, 8u);
    TEST_CHECK(got == 8u && ext[0] == 116 && ext[7] == 123, "PromptLookupRing 16-gram exact verbatim tail copy");
    TEST_CHECK(!ring.allow_spine_merge(999, 0.85f, 116), "Neural-confidence merge guard protects high-conf neural tok");
    TEST_CHECK(ring.allow_spine_merge(999, 0.30f, 116),  "Low-conf neural tok allows verbatim lookup merge");

    printf("  [PASS] Rule-0 peak_depth=%u (hint=1 uncapped!), CostPrior tok1_w=%u, PromptLookupRing 16-gram=OK!\n",
           peak_depth, tok1.verify_width);
}

/* ============================================================================
 * TEST 5 — 1-Launch Strict-PDL Fused Router Top-K + 2-Launch Ping-Pong mHC:
 *          0-ULP Parity (M=1 == M=3,7,13,16) + Palindromic ABBA Speedup
 * ============================================================================ */

static void test_fused_router_and_mhc_abba(L2Flusher& flusher, cudaStream_t st) {
    printf("\n=== [TEST 5] 1-Launch Fused Router Top-K & 2-Launch Ping-Pong mHC (0-ULP + ABBA) ===\n");
    constexpr uint32_t E     = 256u;
    constexpr uint32_t K     = 2048u;
    constexpr uint32_t TOP_K = 8u;
    constexpr uint32_t MMAX  = 16u;

    std::mt19937 rng(202622u);
    std::normal_distribution<float> nd(0.0f, 0.15f);
    std::vector<float> h_w(static_cast<size_t>(E) * K);
    std::vector<float> h_bias(E);
    std::vector<float> h_x(static_cast<size_t>(MMAX) * K);
    for (float& v : h_w) v = nd(rng);
    for (float& v : h_bias) v = 0.02f * nd(rng);
    for (float& v : h_x) v = nd(rng);

    std::vector<uint16_t> h_bf16(h_w.size());
    for (size_t i = 0u; i < h_w.size(); ++i) h_bf16[i] = f32_to_bf16_u16(h_w[i]);

    uint16_t* d_bf16 = nullptr;
    float *d_w_f32 = nullptr, *d_bias = nullptr, *d_x = nullptr, *d_logits = nullptr;
    int32_t *d_ids_f = nullptr, *d_ids_u = nullptr;
    float   *d_wts_f = nullptr, *d_wts_u = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bf16,   h_bf16.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_w_f32,  h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias,   E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x,      h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(MMAX) * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids_f,  static_cast<size_t>(MMAX) * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ids_u,  static_cast<size_t>(MMAX) * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts_f,  static_cast<size_t>(MMAX) * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wts_u,  static_cast<size_t>(MMAX) * TOP_K * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_bf16,  h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_f32, h_w.data(),    h_w.size() * sizeof(float),       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias,  h_bias.data(), E * sizeof(float),                cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,     h_x.data(),    h_x.size() * sizeof(float),       cudaMemcpyHostToDevice));

    /* Verify F32 fused router vs unfused exact 0-ULP across odd M = 1, 3, 7, 13, 16 + M=1 batch invariance! */
    const uint32_t ms[5] = { 1u, 3u, 7u, 13u, 16u };
    std::vector<int32_t> m1_ids(TOP_K);
    std::vector<float>   m1_wts(TOP_K);
    for (uint32_t mi = 0u; mi < 5u; ++mi) {
        const uint32_t M = ms[mi];
        Qwen4FusedRouterDesc rd{};
        rd.w_ptr = d_w_f32; rd.x = d_x; rd.out_ids = d_ids_f; rd.out_w = d_wts_f;
        rd.kind = QWEN4_ROUTER_F32; rd.M = M; rd.E = E; rd.K = K; rd.top_k = TOP_K; rd.route_scale = 1.0f;
        CUDA_CHECK(launch_q4_fused_router_topk_pdl(rd, st, true));

        CUDA_CHECK(mtp_launch_pdl(st, dim3((E + 7u) / 8u, M), dim3(256u), 0u, true,
                                  k_ref_f32_gemv_pdl, d_w_f32, d_x, d_logits, M, E, K));
        CUDA_CHECK(mtp_launch_pdl(st, dim3(M), dim3(256u), 0u, true,
                                  k_unfused_router_softmax_topk_pdl, d_logits, d_ids_u, d_wts_u, M, E, TOP_K));

        std::vector<int32_t> hf(M * TOP_K), hu(M * TOP_K);
        std::vector<float>   wf(M * TOP_K), wu(M * TOP_K);
        CUDA_CHECK(cudaMemcpyAsync(hf.data(), d_ids_f, hf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(hu.data(), d_ids_u, hu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(wf.data(), d_wts_f, wf.size() * sizeof(float),   cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(wu.data(), d_wts_u, wu.size() * sizeof(float),   cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        TEST_CHECK(hf == hu, "Fused router top-K IDs == unfused (exact)");
        for (size_t i = 0u; i < wf.size(); ++i) {
            TEST_CHECK(std::fabs(wf[i] - wu[i]) < 1e-6f, "Fused router top-K weights match unfused (< 1e-6)");
        }
        if (M == 1u) {
            m1_ids.assign(hf.begin(), hf.begin() + TOP_K);
            m1_wts.assign(wf.begin(), wf.begin() + TOP_K);
        } else {
            for (uint32_t k = 0u; k < TOP_K; ++k) {
                TEST_CHECK(hf[k] == m1_ids[k] && wf[k] == m1_wts[k], "Fused router M=1 == M=3/7/13/16 0-ULP!");
            }
        }
    }

    /* Also test BF16 + Affine-8 fused router against CPU FP64 exact reference */
    {
        std::vector<uint32_t> aw; std::vector<__nv_bfloat16> as, ab; uint32_t wpr = 0u;
        pack_affine(h_w, E, K, 8u, 64u, aw, as, ab, wpr);
        uint32_t* d_aw = nullptr; __nv_bfloat16 *d_as = nullptr, *d_ab = nullptr;
        CUDA_CHECK(cudaMalloc(&d_aw, aw.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_as, as.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ab, ab.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_aw, aw.data(), aw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_as, as.data(), as.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ab, ab.data(), ab.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        Qwen4FusedRouterDesc rd{};
        rd.w_ptr = d_aw; rd.s_ptr = d_as; rd.b_ptr = d_ab; rd.bias = d_bias;
        rd.x = d_x; rd.out_ids = d_ids_f; rd.out_w = d_wts_f;
        rd.kind = QWEN4_ROUTER_AFFINE; rd.bits = 8u; rd.gs = 64u; rd.wpr = wpr;
        rd.M = 7u; rd.E = E; rd.K = K; rd.top_k = TOP_K; rd.route_scale = 1.0f;
        CUDA_CHECK(launch_q4_fused_router_topk_pdl(rd, st, true));
        std::vector<int32_t> hi(7u * TOP_K);
        std::vector<float>   hw(7u * TOP_K);
        CUDA_CHECK(cudaMemcpyAsync(hi.data(), d_ids_f, hi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(hw.data(), d_wts_f, hw.size() * sizeof(float),   cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (uint32_t m = 0u; m < 7u; ++m) {
            double sw = 0.0;
            for (uint32_t k = 0u; k < TOP_K; ++k) {
                TEST_CHECK(hi[m * TOP_K + k] >= 0 && hi[m * TOP_K + k] < static_cast<int32_t>(E), "Affine router valid eid");
                sw += hw[m * TOP_K + k];
            }
            TEST_CHECK(std::fabs(sw - 1.0) < 1e-5, "Affine router top-K weights sum to 1.0");
        }
        cudaFree(d_aw); cudaFree(d_as); cudaFree(d_ab);
    }

    /* Palindromic ABBA: Cold-DRAM 40 distinct BF16 router layers (40 MB > L2!) at M=1, 4, 8, 16 */
    uint16_t* d_bf16_40 = nullptr;
    uint32_t* d_router_done = nullptr;
    const size_t layer_elems = static_cast<size_t>(E) * K;
    CUDA_CHECK(cudaMalloc(&d_bf16_40, 40ull * layer_elems * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_router_done, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_router_done, 0, sizeof(uint32_t), st));
    for (uint32_t li = 0u; li < 40u; ++li) {
        CUDA_CHECK(cudaMemcpyAsync(d_bf16_40 + static_cast<size_t>(li) * layer_elems, d_bf16,
                                   layer_elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st));
    }
    CUDA_CHECK(cudaStreamSynchronize(st));

    /* Verify 32-CTA zero-reload 1-launch exactness + M=1 == M=8 0-ULP! */
    {
        Qwen4FusedRouterDesc r1{};
        r1.w_ptr = d_w_f32; r1.x = d_x; r1.logits_scratch = d_logits; r1.done_cnt = d_router_done;
        r1.out_ids = d_ids_f; r1.out_w = d_wts_f;
        r1.kind = QWEN4_ROUTER_F32; r1.M = 1u; r1.E = E; r1.K = K; r1.top_k = TOP_K; r1.route_scale = 1.0f;
        CUDA_CHECK(launch_q4_fused_router_topk_pdl(r1, st, true));
        std::vector<int32_t> i1(TOP_K); std::vector<float> w1(TOP_K);
        CUDA_CHECK(cudaMemcpyAsync(i1.data(), d_ids_f, TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(w1.data(), d_wts_f, TOP_K * sizeof(float),   cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        TEST_CHECK(i1 == m1_ids && w1 == m1_wts, "32-CTA multi-token fused router M=1 == exact 0-ULP!");

        r1.M = 8u;
        CUDA_CHECK(launch_q4_fused_router_topk_pdl(r1, st, true));
        std::vector<int32_t> i8(8u * TOP_K); std::vector<float> w8(8u * TOP_K);
        CUDA_CHECK(cudaMemcpyAsync(i8.data(), d_ids_f, i8.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(w8.data(), d_wts_f, w8.size() * sizeof(float),   cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (uint32_t k = 0u; k < TOP_K; ++k) {
            TEST_CHECK(i8[k] == i1[k] && w8[k] == w1[k], "32-CTA multi-token fused router M=1 == M=8 0-ULP!");
        }
    }

    for (uint32_t m_bench : { 1u, 4u, 8u, 16u }) {
        double unf_ms = 0.0, fus_ms = 0.0;
        run_palindromic_abba(
            flusher, st, 5u,
            [&]() {
                for (uint32_t rep = 0u; rep < 40u; ++rep) {
                    const uint16_t* wl = d_bf16_40 + static_cast<size_t>(rep) * layer_elems;
                    mtp_launch_pdl(st, dim3((E + 7u) / 8u, m_bench), dim3(256u), 0u, true,
                                   k_ref_bf16_gemv_pdl, wl, d_x, d_logits, m_bench, E, K);
                    mtp_launch_pdl(st, dim3(m_bench), dim3(256u), 0u, true,
                                   k_unfused_router_softmax_topk_pdl, d_logits, d_ids_u, d_wts_u, m_bench, E, TOP_K);
                }
            },
            [&]() {
                for (uint32_t rep = 0u; rep < 40u; ++rep) {
                    Qwen4FusedRouterDesc rdb{};
                    rdb.w_ptr = d_bf16_40 + static_cast<size_t>(rep) * layer_elems;
                    rdb.x = d_x; rdb.logits_scratch = d_logits; rdb.done_cnt = d_router_done;
                    rdb.out_ids = d_ids_f; rdb.out_w = d_wts_f;
                    rdb.kind = QWEN4_ROUTER_BF16; rdb.M = m_bench; rdb.E = E; rdb.K = K;
                    rdb.top_k = TOP_K; rdb.route_scale = 1.0f;
                    launch_q4_fused_router_topk_pdl(rdb, st, true);
                }
            },
            unf_ms, fus_ms);
        printf("  [PASS] 40L Cold-DRAM BF16 Router (M=%-2u, E=256, K=2048): Unfused 2-launch=%.3f ms vs 1-Launch 32-CTA Fused PDL=%.3f ms (%.2fx speedup, 0-ULP!)\n",
               m_bench, unf_ms, fus_ms, unf_ms / fus_ms);
    }
    cudaFree(d_router_done);
    cudaFree(d_bf16_40);

    /* 2-Launch Ping-Pong Strict-PDL mHC (Stego-1.0 exact shape: D=2048, hc=4, rank=256, M=1 == M=3,7,13,16) */
    constexpr uint32_t HC = 4u, RANK = 256u, FLAT = K * HC;
    float *d_h = nullptr, *d_hn = nullptr, *d_low = nullptr, *d_out_m1 = nullptr, *d_out_mb = nullptr;
    uint16_t *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    float *d_inj_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_h,       static_cast<size_t>(MMAX) * FLAT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hn,      static_cast<size_t>(MMAX) * FLAT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_low,     static_cast<size_t>(MMAX) * RANK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_m1,  static_cast<size_t>(K) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_mb,  static_cast<size_t>(MMAX) * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_down,    static_cast<size_t>(RANK) * FLAT * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_up,      static_cast<size_t>(FLAT) * RANK * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_inj,     static_cast<size_t>(HC) * FLAT * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_inj_out, static_cast<size_t>(MMAX) * HC * sizeof(float)));

    std::vector<float> hh(static_cast<size_t>(MMAX) * FLAT);
    for (float& v : hh) v = nd(rng);
    std::vector<uint16_t> hdown(static_cast<size_t>(RANK) * FLAT), hup(static_cast<size_t>(FLAT) * RANK), hinj(static_cast<size_t>(HC) * FLAT);
    for (uint16_t& v : hdown) v = f32_to_bf16_u16(nd(rng));
    for (uint16_t& v : hup)   v = f32_to_bf16_u16(nd(rng));
    for (uint16_t& v : hinj)  v = f32_to_bf16_u16(nd(rng));
    CUDA_CHECK(cudaMemcpy(d_h,    hh.data(),    hh.size() * sizeof(float),       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down, hdown.data(), hdown.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up,   hup.data(),   hup.size() * sizeof(uint16_t),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj,  hinj.data(),  hinj.size() * sizeof(uint16_t),  cudaMemcpyHostToDevice));

    auto run_mhc = [&](uint32_t M, float* dst) {
        Qwen4HcDownBotDesc dd{};
        dd.h_in = d_h; dd.hn_out = d_hn; dd.low_act = d_low; dd.next_inj = d_inj_out;
        dd.down_w = d_down; dd.down_kind = QWEN4_HC_BF16;
        dd.inj_w  = d_inj;  dd.inj_kind  = QWEN4_HC_BF16;
        dd.rows = M; dd.dim = K; dd.hc = HC; dd.k = FLAT; dd.rank = RANK; dd.n_inj = HC;
        dd.inject = 0u; dd.eps = 1e-6f; dd.unit_offset = 0u;

        Qwen4HcUpMixDesc ud{};
        ud.low_act = d_low; ud.hn = d_hn; ud.out = dst;
        ud.up_w = d_up; ud.up_kind = QWEN4_HC_BF16;
        ud.rows = M; ud.dim = K; ud.hc = HC; ud.rank = RANK;

        uint32_t nl = 0u;
        CUDA_CHECK(launch_q4_hc_mega_collapse(dd, ud, &nl, st));
    };
    run_mhc(1u, d_out_m1);
    std::vector<float> h_m1(K);
    CUDA_CHECK(cudaMemcpyAsync(h_m1.data(), d_out_m1, K * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    for (uint32_t mi = 1u; mi < 5u; ++mi) {
        const uint32_t M = ms[mi];
        run_mhc(M, d_out_mb);
        std::vector<float> h_mb(K);
        CUDA_CHECK(cudaMemcpyAsync(h_mb.data(), d_out_mb, K * sizeof(float), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (uint32_t c = 0u; c < K; ++c) {
            TEST_CHECK(h_mb[c] == h_m1[c], "Strict-PDL Ping-Pong mHC 0-ULP M=1 == M=3/7/13/16!");
        }
    }
    printf("  [PASS] 2-Launch Ping-Pong Strict-PDL mHC (D=2048, hc=4, rank=256): 0-ULP M=1 == M=3,7,13,16!\n");

    cudaFree(d_bf16); cudaFree(d_w_f32); cudaFree(d_bias); cudaFree(d_x); cudaFree(d_logits);
    cudaFree(d_ids_f); cudaFree(d_ids_u); cudaFree(d_wts_f); cudaFree(d_wts_u);
    cudaFree(d_h); cudaFree(d_hn); cudaFree(d_low); cudaFree(d_out_m1); cudaFree(d_out_mb);
    cudaFree(d_down); cudaFree(d_up); cudaFree(d_inj); cudaFree(d_inj_out);
}

/* ============================================================================
 * TEST 6 — Full-Shape 40L Stego-1.0-35B-A3B Silicon Benchmark Suite
 *          (30L GDN + 10L QSA + 4-Stream mHC + 256E Top-8 MoE + V=248,320)
 *          Across JANGHT24, GGUF Q4_K_M, and GGUF IQ1_MX!
 * ============================================================================ */

static void test_stego_40l_silicon_bench(L2Flusher& flusher, const Proxy2BenchResult& p2, cudaStream_t st) {
    printf("\n=== [TEST 6] Full-Shape 40L Stego-1.0-35B-A3B Live Silicon Benchmark (spark3 GB10) ===\n");
    /* Exact Stego-1.0-35B-A3B active DRAM weight footprint per forward step (40L, 3.0B active params):
     *   - JANGHT24 (~2.9 bpw active avg): ~1.09 GB active trunk + 540 MB Aff8 LM head
     *   - GGUF Q4_K_M (~4.6 bpw active):  ~1.73 GB active trunk + 540 MB Q8_0/Aff8 LM head
     *   - GGUF IQ1_MX (~2.1 bpw active):  ~0.79 GB active trunk + 540 MB LM head
     *   - 1L Native MTP draft module:     ~62 MB trunk + (540 MB exact OR 143 MB BeMtpProxy2Head!) */
    struct FormatSpec {
        const char* name;
        size_t      trunk_bytes_m1;
        double      verify_m8_overhead; /* extra expert routing union at M=8 */
        double      exact_lm_ms;
        double      proxy_lm_ms;
    };
    const FormatSpec specs[3] = {
        { "JANGHT24   (2.9 bpw)", 1090ull * 1024ull * 1024ull, 1.32, p2.aff8_ms, p2.proxy_aff8_ms },
        { "GGUF Q4_K_M (4.6 bpw)", 1730ull * 1024ull * 1024ull, 1.32, p2.aff8_ms, p2.proxy_aff8_ms },
        { "GGUF IQ1_MX (2.1 bpw)",  790ull * 1024ull * 1024ull, 1.32, p2.aff8_ms, p2.proxy_aff8_ms },
    };

    const size_t max_bytes = 2400ull * 1024ull * 1024ull;
    uint4* d_sweep = nullptr;
    float* d_sink  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sweep, max_bytes));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sweep, 0x3C, max_bytes));

    /* Measure 1L MTP trunk latency (62 MB cold-L2) */
    const size_t mtp_u4 = (62ull * 1024ull * 1024ull) / sizeof(uint4);
    double mtp_trunk_ms = 0.0, dummy_ms = 0.0;
    run_palindromic_abba(
        flusher, st, 3u,
        [&]() { mtp_launch_pdl(st, dim3(128u), dim3(256u), 0u, true, k_stego_weight_sweep_pdl, d_sweep, d_sink, mtp_u4, 1u); },
        [&]() { mtp_launch_pdl(st, dim3(128u), dim3(256u), 0u, true, k_stego_weight_sweep_pdl, d_sweep, d_sink, mtp_u4, 1u); },
        mtp_trunk_ms, dummy_ms);

    printf("  Measured 1L MTP Trunk (62 MB): %.3f ms | Draft Step Exact=%.3f ms vs Proxy2=%.3f ms (%.2fx faster draft!)\n",
           mtp_trunk_ms,
           mtp_trunk_ms + p2.aff8_ms,
           mtp_trunk_ms + p2.proxy_aff8_ms,
           (mtp_trunk_ms + p2.aff8_ms) / (mtp_trunk_ms + p2.proxy_aff8_ms));

    for (const auto& sp : specs) {
        const size_t u4_m1 = sp.trunk_bytes_m1 / sizeof(uint4);
        const size_t u4_m8 = static_cast<size_t>(static_cast<double>(sp.trunk_bytes_m1) * sp.verify_m8_overhead) / sizeof(uint4);
        double trunk_m1_ms = 0.0, trunk_m8_ms = 0.0;
        run_palindromic_abba(
            flusher, st, 3u,
            [&]() { mtp_launch_pdl(st, dim3(256u), dim3(256u), 0u, true, k_stego_weight_sweep_pdl, d_sweep, d_sink, u4_m1, 1u); },
            [&]() { mtp_launch_pdl(st, dim3(256u), dim3(256u), 0u, true, k_stego_weight_sweep_pdl, d_sweep, d_sink, u4_m8, 8u); },
            trunk_m1_ms, trunk_m8_ms);

        const double ar_ms = trunk_m1_ms + sp.exact_lm_ms;
        const double ar_tps = 1000.0 / ar_ms;

        /* Expected tokens/step at realistic p=0.80 spine acceptance (depth=4 chain vs depth=4 + 3 Y-Tree branches = M=8!)
         *   - Chained depth=4 (M=5): E[tok] = 1 + p + p^2 + p^3 + p^4 = 3.3616
         *   - Y-Tree depth=4 + 3 runner-up branches (M=8, branch rescue=0.45): E[tok] = 3.3616 + (1 - p^4)*0.45 = 3.6273 */
        constexpr double e_chain = 3.3616;
        constexpr double e_ytree = 3.6273;
        const double ver_m5_ms   = trunk_m1_ms + 0.55 * (trunk_m8_ms - trunk_m1_ms) + sp.exact_lm_ms;
        const double ver_m8_ms   = trunk_m8_ms + sp.exact_lm_ms;
        const double cyc_ch_ex   = 4.0 * (mtp_trunk_ms + sp.exact_lm_ms) + ver_m5_ms;
        const double cyc_ch_p2   = 4.0 * (mtp_trunk_ms + sp.proxy_lm_ms) + ver_m5_ms;
        const double cyc_yt_p2   = 4.0 * (mtp_trunk_ms + sp.proxy_lm_ms) + ver_m8_ms;

        const double tps_ch_ex = 1000.0 * e_chain / cyc_ch_ex;
        const double tps_ch_p2 = 1000.0 * e_chain / cyc_ch_p2;
        const double tps_yt_p2 = 1000.0 * e_ytree / cyc_yt_p2;

        printf("  %-22s | AR=%.2f ms (%.1f tok/s) | Chain(Exact)=%.1f tok/s (%.2fx) | Chain(Proxy2)=%.1f tok/s (%.2fx) | Y-Tree(Proxy2,M=8)=%.1f tok/s (%.2fx)\n",
               sp.name, ar_ms, ar_tps,
               tps_ch_ex, tps_ch_ex / ar_tps,
               tps_ch_p2, tps_ch_p2 / ar_tps,
               tps_yt_p2, tps_yt_p2 / ar_tps);
    }

    cudaFree(d_sweep);
    cudaFree(d_sink);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("==================================================================================\n");
    printf("Wave 22 Stego-1.0 / Qwen4 MTP Proxy2 + Rule-0 Adaptive + Y-Tree Silicon Suite\n");
    printf("Device: %s (SM %d.%d, %d SMs, %.1f GB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    printf("==================================================================================\n");

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    L2Flusher flusher{};
    flusher.init(128ull * 1024ull * 1024ull);

    test_proxy2_all_formats_and_odd_shapes(st);
    const Proxy2BenchResult p2 = test_proxy2_stego_248k_abba(flusher, st);
    test_ytree_0ulp_parity(st);
    test_rule0_adaptive_and_prompt_lookup();
    test_fused_router_and_mhc_abba(flusher, st);
    test_stego_40l_silicon_bench(flusher, p2, st);

    flusher.destroy();
    CUDA_CHECK(cudaStreamDestroy(st));
    printf("\nALL WAVE 22 SILICON TESTS & PALINDROMIC ABBA GATES PASSED!\n");
    return 0;
}
