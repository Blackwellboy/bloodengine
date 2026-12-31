/*
 * blackwell_backend.cu — DGX Station GB300 / B300 (sm_103a/sm_103f/sm_100a) + RTX PRO 6000 (sm_120a)
 * shared library (`libbloodengine_cuda_blackwell.so`).
 *
 * Explicitly supports heterogeneous multi-GPU nodes containing BOTH GB300/B300 HBM3e GPUs (sm_103a)
 * and discrete RTX PRO 6000 GDDR7 GPUs (sm_120a) via per-device selection (`device_index`),
 * and instantiates the full Wave S52 GB300 / Workstation Blackwell lossless kernel suite:
 *   - Non-volatile 128-bit streaming loads + `#pragma unroll 4` MLP + zero-cuBLAS PDL BF16 GEMV,
 *     5-way horizontal `split5` GEMV, Narrow-N prefill, and pure-SIMT 128-bit Affine GEMV (4/6/8-bit)
 *   - Ping-pong zero-barrier `hc_norm_down_bot_bf16` + 256-thread 8-ch/CTA `hc_up_mix_bf16`
 *   - 1-wave 256-thread `bf16_router_topk_plan8` (`M=1` Warp-0 register-rank fast path + `bar.sync 1, 128`
 *     fallback) + `moe_gate_up_silu_plan_shared` + 1-launch `bf16_moe_down_combine_plan`
 *   - Split-KV (`1..16`) + 4-key prefetch single-stream & batched gated SDPA (`FP8`, `Q8`, `BF16`) +
 *     8-warp cooperative `ratio == 4` Q8 sparse QSA gather (`8 KiB` SMEM burst + sigmoid gate)
 *   - 2-phase L2-resident BF16 Tensor-Core WY chunked GDN prefill (`gdn_chunk_prep_bf16` +
 *     1-wave `gdn_chunk_scan_bf16`), once-per-layer `dequant_q8_kv_pair_bf16`, `hc_stream_mix_bf16`,
 *     and zero-host-sync GPU-resident VRAM PLE 64-bit EOS-segmented hash + multi-shard gather.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "bloodengine_abi.h"
#include "blackwell_kernels.cuh"
#include "blackwell_tcgen05.cuh"

/* Explicit template instantiations for sm_100a / sm_103a / sm_103f / sm_120a ptxas zero-spill audit */
namespace bloodengine::blackwell {
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_FP8_E4M3, 64>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_FP8_E4M3, 128>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_FP8_E4M3, 256>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_Q8_INT8, 64>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_Q8_INT8, 128>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_Q8_INT8, 256>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_BF16, 64>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_BF16, 128>(const __grid_constant__ BlackwellSingleSdpa8wDesc);
template __global__ void k_blackwell_single_sdpa_gated_8w<BW_KV_BF16, 256>(const __grid_constant__ BlackwellSingleSdpa8wDesc);

template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_FP8_E4M3, 64>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_FP8_E4M3, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_FP8_E4M3, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_Q8_INT8, 64>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_Q8_INT8, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_Q8_INT8, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_BF16, 64>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_BF16, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_BF16, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);

template __global__ void k_blackwell_qsa_q8_gather_8w<64>(const __grid_constant__ BlackwellQsaQ8GatherDesc);
template __global__ void k_blackwell_qsa_q8_gather_8w<128>(const __grid_constant__ BlackwellQsaQ8GatherDesc);
template __global__ void k_blackwell_qsa_q8_gather_8w<256>(const __grid_constant__ BlackwellQsaQ8GatherDesc);

#define BW_INST_GEMV_M(M) \
    template __global__ void k_blackwell_bf16_gemv_pdl_kw1<M, 1u, false>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kw1<M, 2u, false>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kwn<M, 4u, false>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kwn<M, 8u, false>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_split5_pdl_kw1<M, 1u>(const __grid_constant__ BlackwellGemvSplit5Desc); \
    template __global__ void k_blackwell_bf16_gemv_split5_pdl_kw1<M, 2u>(const __grid_constant__ BlackwellGemvSplit5Desc); \
    template __global__ void k_blackwell_bf16_gemv_split5_pdl_kwn<M, 4u>(const __grid_constant__ BlackwellGemvSplit5Desc); \
    template __global__ void k_blackwell_bf16_gemv_split5_pdl_kwn<M, 8u>(const __grid_constant__ BlackwellGemvSplit5Desc);

BW_INST_GEMV_M(1u)
BW_INST_GEMV_M(4u)
BW_INST_GEMV_M(8u)
BW_INST_GEMV_M(16u)
#undef BW_INST_GEMV_M

#define BW_INST_GEMV_F32IO_M(M) \
    template __global__ void k_blackwell_bf16_gemv_pdl_kw1<M, 1u, true>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kw1<M, 2u, true>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kwn<M, 4u, true>(const __grid_constant__ BlackwellGemvDesc); \
    template __global__ void k_blackwell_bf16_gemv_pdl_kwn<M, 8u, true>(const __grid_constant__ BlackwellGemvDesc);

BW_INST_GEMV_F32IO_M(1u)
BW_INST_GEMV_F32IO_M(4u)
BW_INST_GEMV_F32IO_M(8u)
#undef BW_INST_GEMV_F32IO_M

#define BW_INST_AFFINE_BM(B, M) \
    template __global__ void k_blackwell_affine_gemv_pdl<B, M, 4u, 2u>(const __grid_constant__ BlackwellAffineGemvDesc); \
    template __global__ void k_blackwell_affine_gemv_pdl<B, M, 4u, 1u>(const __grid_constant__ BlackwellAffineGemvDesc); \
    template __global__ void k_blackwell_affine_gemv_pdl<B, M, 1u, 1u>(const __grid_constant__ BlackwellAffineGemvDesc);

#define BW_INST_AFFINE_B(B) \
    BW_INST_AFFINE_BM(B, 1u) \
    BW_INST_AFFINE_BM(B, 4u) \
    BW_INST_AFFINE_BM(B, 8u) \
    BW_INST_AFFINE_BM(B, 16u)

BW_INST_AFFINE_B(4u)
BW_INST_AFFINE_B(6u)
BW_INST_AFFINE_B(8u)
#undef BW_INST_AFFINE_B
#undef BW_INST_AFFINE_BM
} // namespace bloodengine::blackwell

static inline float be_host_bf16_to_f32(__nv_bfloat16 b) {
    uint16_t bits = 0;
    memcpy(&bits, &b, 2);
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

extern "C" int32_t be_cuda_blackwell_rmsnorm_f32(
    const float *x, size_t x_len,
    const float *weight, size_t weight_len,
    float eps,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe)
{
    if (!x || !weight || !out || !out_probe || x_len == 0 || x_len != weight_len || x_len != out_len) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = static_cast<uint32_t>(x_len);

    const size_t bytes = x_len * sizeof(float);
    float *dx = nullptr, *dw = nullptr, *dout = nullptr;
    if (cudaMalloc(&dx, bytes) != cudaSuccess ||
        cudaMalloc(&dw, bytes) != cudaSuccess ||
        cudaMalloc(&dout, bytes) != cudaSuccess) {
        cudaFree(dx); cudaFree(dw); cudaFree(dout);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, weight, bytes, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    bloodengine::blackwell::RmsNormDesc desc{ dx, dw, dout, static_cast<uint32_t>(x_len), eps };
    cudaEventRecord(ev0);
    bloodengine::blackwell::k_blackwell_rmsnorm_f32<<<1, 256>>>(desc);
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    if (err != cudaSuccess) {
        cudaFree(dx); cudaFree(dw); cudaFree(dout);
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    cudaMemcpy(out, dout, bytes, cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dw); cudaFree(dout);

    double ss = 0.0;
    for (size_t i = 0; i < x_len; i++) { double v = static_cast<double>(x[i]); ss += v * v; }
    double inv_rms = 1.0 / sqrt(ss / static_cast<double>(x_len) + static_cast<double>(eps));
    double max_err = 0.0;
    for (size_t i = 0; i < x_len; i++) {
        double ref = static_cast<double>(x[i]) * inv_rms * static_cast<double>(weight[i]);
        double d = fabs(static_cast<double>(out[i]) - ref);
        if (d > max_err) max_err = d;
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_fp8_splitk_sdpa_verify(
    uint32_t device_index,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    uint32_t split_k,
    be_kernel_probe_t *out_probe)
{
    if (!out_probe || num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim == 0 || (head_dim % 32) != 0 || head_dim > 256 || seq_len == 0 || split_k == 0) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = num_q_heads * head_dim;

    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    size_t q_elems = static_cast<size_t>(num_q_heads) * head_dim;
    size_t kv_elems = static_cast<size_t>(seq_len) * num_kv_heads * head_dim;
    size_t kv_groups = kv_elems / 32u;
    size_t part_o_elems = static_cast<size_t>(num_q_heads) * split_k * head_dim;
    size_t part_lse_elems = static_cast<size_t>(num_q_heads) * split_k * 2u;

    float *hq = (float *)malloc(q_elems * sizeof(float));
    float *hk = (float *)malloc(kv_elems * sizeof(float));
    float *hv = (float *)malloc(kv_elems * sizeof(float));
    float *ho = (float *)malloc(q_elems * sizeof(float));
    if (!hq || !hk || !hv || !ho) { free(hq); free(hk); free(hv); free(ho); return BE_ERR_ALLOC_FAILED; }

    for (size_t i = 0; i < q_elems; i++) hq[i] = sinf((float)i * 0.17f + 0.3f) * 0.5f;
    for (size_t i = 0; i < kv_elems; i++) {
        hk[i] = cosf((float)i * 0.11f - 0.2f) * 0.6f;
        hv[i] = sinf((float)i * 0.07f + 0.5f) * 0.8f;
    }

    float *dq = nullptr, *dk_f32 = nullptr, *dv_f32 = nullptr, *dks = nullptr, *dvs = nullptr;
    float *dpo = nullptr, *dplse = nullptr, *dout = nullptr;
    uint8_t *dk_fp8 = nullptr, *dv_fp8 = nullptr;

    if (cudaMalloc(&dq, q_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dk_f32, kv_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dv_f32, kv_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dk_fp8, kv_elems) != cudaSuccess ||
        cudaMalloc(&dv_fp8, kv_elems) != cudaSuccess ||
        cudaMalloc(&dks, kv_groups * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dvs, kv_groups * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dpo, part_o_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dplse, part_lse_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dout, q_elems * sizeof(float)) != cudaSuccess) {
        cudaFree(dq); cudaFree(dk_f32); cudaFree(dv_f32); cudaFree(dk_fp8);
        cudaFree(dv_fp8); cudaFree(dks); cudaFree(dvs); cudaFree(dpo); cudaFree(dplse); cudaFree(dout);
        free(hq); free(hk); free(hv); free(ho);
        return BE_ERR_ALLOC_FAILED;
    }

    cudaMemcpy(dq, hq, q_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dk_f32, hk, kv_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dv_f32, hv, kv_elems * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    bloodengine::blackwell::k_blackwell_fp8_kv_quantize<<<static_cast<unsigned>(kv_groups), 32>>>(
        bloodengine::blackwell::BlackwellFp8KvQuantDesc{ dk_f32, dk_fp8, dks, static_cast<uint32_t>(kv_groups) });
    bloodengine::blackwell::k_blackwell_fp8_kv_quantize<<<static_cast<unsigned>(kv_groups), 32>>>(
        bloodengine::blackwell::BlackwellFp8KvQuantDesc{ dv_f32, dv_fp8, dvs, static_cast<uint32_t>(kv_groups) });
    dim3 sk_grid(num_q_heads, split_k, 1);
    bloodengine::blackwell::k_blackwell_fp8_sdpa_splitk<<<sk_grid, 32>>>(
        bloodengine::blackwell::SplitKFp8SdpaDesc{
            dq, dk_fp8, dks, dv_fp8, dvs, dpo, dplse,
            num_q_heads, num_kv_heads, head_dim, seq_len, split_k, 1.0f / sqrtf((float)head_dim)
        });
    bloodengine::blackwell::k_blackwell_fp8_sdpa_reduce<<<num_q_heads, 32>>>(
        bloodengine::blackwell::SplitKReduceDesc{
            dpo, dplse, dout, num_q_heads, head_dim, split_k
        });
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    if (err == cudaSuccess) {
        cudaMemcpy(ho, dout, q_elems * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaFree(dq); cudaFree(dk_f32); cudaFree(dv_f32); cudaFree(dk_fp8);
    cudaFree(dv_fp8); cudaFree(dks); cudaFree(dvs); cudaFree(dpo); cudaFree(dplse); cudaFree(dout);

    if (err != cudaSuccess) {
        free(hq); free(hk); free(hv); free(ho);
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    uint32_t gqa = num_q_heads / num_kv_heads;
    double scale = 1.0 / sqrt((double)head_dim);
    double max_err = 0.0;
    double *scores = (double *)malloc(seq_len * sizeof(double));
    for (uint32_t qh = 0; qh < num_q_heads; qh++) {
        uint32_t kvh = qh / gqa;
        double m = -INFINITY;
        for (uint32_t t = 0; t < seq_len; t++) {
            double dot = 0.0;
            const float *qp = hq + (size_t)qh * head_dim;
            const float *kp = hk + ((size_t)t * num_kv_heads + kvh) * head_dim;
            for (uint32_t d = 0; d < head_dim; d++) dot += (double)qp[d] * (double)kp[d];
            scores[t] = dot * scale;
            if (scores[t] > m) m = scores[t];
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < seq_len; t++) { scores[t] = exp(scores[t] - m); denom += scores[t]; }
        for (uint32_t d = 0; d < head_dim; d++) {
            double ref = 0.0;
            for (uint32_t t = 0; t < seq_len; t++) {
                const float *vp = hv + ((size_t)t * num_kv_heads + kvh) * head_dim;
                ref += (scores[t] / denom) * (double)vp[d];
            }
            double e = fabs((double)ho[(size_t)qh * head_dim + d] - ref);
            if (e > max_err) max_err = e;
        }
    }
    free(scores); free(hq); free(hk); free(hv); free(ho);

    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_gemv_split5_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t total_n,
    uint32_t k,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || m == 0 || m > 16 || total_n < 5 || k == 0) return BE_ERR_INVALID_ARG;
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = m * total_n;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    const uint32_t w0 = total_n / 5u;
    const uint32_t w1 = total_n / 5u;
    const uint32_t w2 = total_n / 5u;
    const uint32_t w3 = total_n / 5u;
    const uint32_t w4 = total_n - (w0 + w1 + w2 + w3);

    std::vector<__nv_bfloat16> hx(static_cast<size_t>(m) * k), hw(static_cast<size_t>(total_n) * k);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.019f) * 0.5f);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16_rn_exact(cosf((float)i * 0.013f) * 0.25f);

    __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dd0 = nullptr, *dd1 = nullptr, *dd2 = nullptr, *dd3 = nullptr, *dd4 = nullptr;
    __nv_bfloat16 *d1_0 = nullptr, *d1_1 = nullptr, *d1_2 = nullptr, *d1_3 = nullptr, *d1_4 = nullptr;
    if (cudaMalloc(&dx, hx.size() * 2) != cudaSuccess ||
        cudaMalloc(&dw, hw.size() * 2) != cudaSuccess ||
        cudaMalloc(&dd0, static_cast<size_t>(m) * w0 * 2) != cudaSuccess ||
        cudaMalloc(&dd1, static_cast<size_t>(m) * w1 * 2) != cudaSuccess ||
        cudaMalloc(&dd2, static_cast<size_t>(m) * w2 * 2) != cudaSuccess ||
        cudaMalloc(&dd3, static_cast<size_t>(m) * w3 * 2) != cudaSuccess ||
        cudaMalloc(&dd4, static_cast<size_t>(m) * w4 * 2) != cudaSuccess ||
        cudaMalloc(&d1_0, w0 * 2) != cudaSuccess ||
        cudaMalloc(&d1_1, w1 * 2) != cudaSuccess ||
        cudaMalloc(&d1_2, w2 * 2) != cudaSuccess ||
        cudaMalloc(&d1_3, w3 * 2) != cudaSuccess ||
        cudaMalloc(&d1_4, w4 * 2) != cudaSuccess) {
        cudaFree(dx); cudaFree(dw); cudaFree(dd0); cudaFree(dd1); cudaFree(dd2); cudaFree(dd3); cudaFree(dd4);
        cudaFree(d1_0); cudaFree(d1_1); cudaFree(d1_2); cudaFree(d1_3); cudaFree(d1_4);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);

    BlackwellGemvSplit5Desc desc1{
        dx, dw, d1_0, d1_1, d1_2, d1_3, d1_4,
        1u, total_n, k, 5u,
        0u, w0, w0 + w1, w0 + w1 + w2, w0 + w1 + w2 + w3,
        w0, w1, w2, w3, w4
    };
    BlackwellGemvSplit5Desc descM{
        dx, dw, dd0, dd1, dd2, dd3, dd4,
        m, total_n, k, 5u,
        0u, w0, w0 + w1, w0 + w1 + w2, w0 + w1 + w2 + w3,
        w0, w1, w2, w3, w4
    };

    blackwell_launch_bf16_gemv_split5_pdl(0, true, desc1);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    blackwell_launch_bf16_gemv_split5_pdl(0, true, descM);
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    std::vector<__nv_bfloat16> h0(static_cast<size_t>(m) * w0), h1(static_cast<size_t>(m) * w1);
    std::vector<__nv_bfloat16> h2(static_cast<size_t>(m) * w2), h3(static_cast<size_t>(m) * w3), h4(static_cast<size_t>(m) * w4);
    std::vector<__nv_bfloat16> r0(w0), r1(w1), r2(w2), r3(w3), r4(w4);
    if (err == cudaSuccess) {
        cudaMemcpy(h0.data(), dd0, h0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h1.data(), dd1, h1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), dd2, h2.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h3.data(), dd3, h3.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h4.data(), dd4, h4.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r0.data(), d1_0, w0 * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r1.data(), d1_1, w1 * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r2.data(), d1_2, w2 * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r3.data(), d1_3, w3 * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(r4.data(), d1_4, w4 * 2, cudaMemcpyDeviceToHost);
    }
    cudaFree(dx); cudaFree(dw); cudaFree(dd0); cudaFree(dd1); cudaFree(dd2); cudaFree(dd3); cudaFree(dd4);
    cudaFree(d1_0); cudaFree(d1_1); cudaFree(d1_2); cudaFree(d1_3); cudaFree(d1_4);

    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }
    if (memcmp(r0.data(), h0.data(), w0 * 2) != 0 ||
        memcmp(r1.data(), h1.data(), w1 * 2) != 0 ||
        memcmp(r2.data(), h2.data(), w2 * 2) != 0 ||
        memcmp(r3.data(), h3.data(), w3 * 2) != 0 ||
        memcmp(r4.data(), h4.data(), w4 * 2) != 0) {
        out_probe->status = BE_ERR_INTERNAL;
        return BE_ERR_INTERNAL;
    }

    const uint32_t offs[5] = { 0u, w0, w0 + w1, w0 + w1 + w2, w0 + w1 + w2 + w3 };
    const uint32_t wids[5] = { w0, w1, w2, w3, w4 };
    const __nv_bfloat16* bufs[5] = { h0.data(), h1.data(), h2.data(), h3.data(), h4.data() };
    double max_err = 0.0;
    for (uint32_t row = 0; row < m; ++row) {
        for (int s = 0; s < 5; ++s) {
            for (uint32_t c = 0; c < wids[s]; ++c) {
                const uint32_t gcol = offs[s] + c;
                double acc = 0.0;
                for (uint32_t j = 0; j < k; ++j) {
                    acc += (double)be_host_bf16_to_f32(hx[(size_t)row * k + j]) *
                           (double)be_host_bf16_to_f32(hw[(size_t)gcol * k + j]);
                }
                double got = (double)be_host_bf16_to_f32(bufs[s][(size_t)row * wids[s] + c]);
                double e = fabs(got - acc);
                if (e > max_err) max_err = e;
            }
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_decode_collapse_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t hidden,
    uint32_t experts,
    uint32_t top_k,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || m == 0 || m > 16 || hidden < 8 || experts == 0 || experts > 512 ||
        top_k == 0 || top_k > 32 || top_k > experts) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = m * hidden;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    const uint32_t inter = (hidden >= 128u) ? (hidden / 2u) : hidden;
    const uint32_t routes = m * top_k;
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(m) * hidden);
    std::vector<__nv_bfloat16> hwr(static_cast<size_t>(experts) * hidden);
    std::vector<__nv_bfloat16> hwgu(static_cast<size_t>(experts) * 2u * inter * hidden);
    std::vector<__nv_bfloat16> hwdn(static_cast<size_t>(experts) * hidden * inter);
    for (size_t i = 0; i < hx.size(); ++i)   hx[i]   = f32_to_bf16_rn_exact(sinf((float)i * 0.023f) * 0.4f);
    for (size_t i = 0; i < hwr.size(); ++i)  hwr[i]  = f32_to_bf16_rn_exact(cosf((float)i * 0.017f) * 0.2f);
    for (size_t i = 0; i < hwgu.size(); ++i) hwgu[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.007f) * 0.1f);
    for (size_t i = 0; i < hwdn.size(); ++i) hwdn[i] = f32_to_bf16_rn_exact(cosf((float)i * 0.011f) * 0.1f);

    __nv_bfloat16 *dx = nullptr, *dwr = nullptr, *dwgu = nullptr, *dwdn = nullptr;
    __nv_bfloat16 *dmid1 = nullptr, *dmidM = nullptr, *dout1 = nullptr, *doutM = nullptr;
    float *dlog = nullptr, *drw1 = nullptr, *drwM = nullptr, *dtmp = nullptr;
    int32_t *dids1 = nullptr, *didsM = nullptr;
    uint32_t *drcnt = nullptr, *dccnt = nullptr;
    BlackwellMoePlanHeader *dhdr = nullptr;
    BlackwellMoePlanTile8 *dtiles = nullptr;
    const uint32_t col_blocks = (hidden + 7u) / 8u;

    if (cudaMalloc(&dx, hx.size() * 2) != cudaSuccess ||
        cudaMalloc(&dwr, hwr.size() * 2) != cudaSuccess ||
        cudaMalloc(&dwgu, hwgu.size() * 2) != cudaSuccess ||
        cudaMalloc(&dwdn, hwdn.size() * 2) != cudaSuccess ||
        cudaMalloc(&dlog, static_cast<size_t>(m) * 512u * 4) != cudaSuccess ||
        cudaMalloc(&drcnt, 4) != cudaSuccess ||
        cudaMalloc(&dccnt, col_blocks * 4) != cudaSuccess ||
        cudaMalloc(&dids1, top_k * 4) != cudaSuccess ||
        cudaMalloc(&didsM, routes * 4) != cudaSuccess ||
        cudaMalloc(&drw1, top_k * 4) != cudaSuccess ||
        cudaMalloc(&drwM, routes * 4) != cudaSuccess ||
        cudaMalloc(&dhdr, sizeof(BlackwellMoePlanHeader)) != cudaSuccess ||
        cudaMalloc(&dtiles, (routes + experts) * sizeof(BlackwellMoePlanTile8)) != cudaSuccess ||
        cudaMalloc(&dmid1, static_cast<size_t>(top_k) * inter * 2) != cudaSuccess ||
        cudaMalloc(&dmidM, static_cast<size_t>(routes) * inter * 2) != cudaSuccess ||
        cudaMalloc(&dtmp, static_cast<size_t>(routes) * hidden * 4) != cudaSuccess ||
        cudaMalloc(&dout1, hidden * 2) != cudaSuccess ||
        cudaMalloc(&doutM, static_cast<size_t>(m) * hidden * 2) != cudaSuccess) {
        cudaFree(dx); cudaFree(dwr); cudaFree(dwgu); cudaFree(dwdn); cudaFree(dlog);
        cudaFree(drcnt); cudaFree(dccnt); cudaFree(dids1); cudaFree(didsM); cudaFree(drw1); cudaFree(drwM);
        cudaFree(dhdr); cudaFree(dtiles); cudaFree(dmid1); cudaFree(dmidM); cudaFree(dtmp); cudaFree(dout1); cudaFree(doutM);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    cudaMemset(drcnt, 0, 4);
    cudaMemset(dccnt, 0, col_blocks * 4);
    cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwr, hwr.data(), hwr.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwgu, hwgu.data(), hwgu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwdn, hwdn.data(), hwdn.size() * 2, cudaMemcpyHostToDevice);

    const uint32_t router_ctas = (experts + 1u) / 2u;
    /* M=1 O(1) Warp-0 register-rank fast path */
    k_blackwell_bf16_router_topk_plan8<<<router_ctas, 256>>>(
        BlackwellRouterPlan8Desc{ dx, dwr, nullptr, nullptr, dlog, drcnt, dids1, drw1, nullptr, dhdr, dtiles,
            1u, hidden, experts, top_k, 0u, 1u, 0u, 1.0f });
    k_blackwell_bf16_moe_gate_up_silu_plan_shared<<<dim3((inter + 3u) / 4u, top_k), 128>>>(
        BlackwellMoeGateUpSharedDesc{ dx, dwgu, dhdr, dtiles, dmid1, nullptr, nullptr, hidden, inter, 0u, 0u, 1u, 0u });
    k_blackwell_bf16_moe_down_combine_plan<<<dim3(col_blocks, top_k), 128>>>(
        BlackwellMoeDownCombineDesc{ dmid1, dwdn, dhdr, dtiles, dtmp, nullptr, nullptr, nullptr,
            drw1, nullptr, dccnt, dout1, hidden, inter, experts, 0u, 0u, 0u, 1u, top_k, 0u });

    /* M=m multi-token path */
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    k_blackwell_bf16_router_topk_plan8<<<router_ctas, 256>>>(
        BlackwellRouterPlan8Desc{ dx, dwr, nullptr, nullptr, dlog, drcnt, didsM, drwM, nullptr, dhdr, dtiles,
            m, hidden, experts, top_k, 0u, 1u, 0u, 1.0f });
    k_blackwell_bf16_moe_gate_up_silu_plan_shared<<<dim3((inter + 3u) / 4u, routes), 128>>>(
        BlackwellMoeGateUpSharedDesc{ dx, dwgu, dhdr, dtiles, dmidM, nullptr, nullptr, hidden, inter, 0u, 0u, m, 0u });
    k_blackwell_bf16_moe_down_combine_plan<<<dim3(col_blocks, routes), 128>>>(
        BlackwellMoeDownCombineDesc{ dmidM, dwdn, dhdr, dtiles, dtmp, nullptr, nullptr, nullptr,
            drwM, nullptr, dccnt, doutM, hidden, inter, experts, 0u, 0u, 0u, m, top_k, 0u });
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    std::vector<__nv_bfloat16> ho1(hidden), hoM(static_cast<size_t>(m) * hidden);
    std::vector<int32_t> hidsM(routes);
    std::vector<float> hrwM(routes);
    if (err == cudaSuccess) {
        cudaMemcpy(ho1.data(), dout1, hidden * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hoM.data(), doutM, hoM.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hidsM.data(), didsM, routes * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hrwM.data(), drwM, routes * 4, cudaMemcpyDeviceToHost);
    }
    cudaFree(dx); cudaFree(dwr); cudaFree(dwgu); cudaFree(dwdn); cudaFree(dlog);
    cudaFree(drcnt); cudaFree(dccnt); cudaFree(dids1); cudaFree(didsM); cudaFree(drw1); cudaFree(drwM);
    cudaFree(dhdr); cudaFree(dtiles); cudaFree(dmid1); cudaFree(dmidM); cudaFree(dtmp); cudaFree(dout1); cudaFree(doutM);

    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }
    if (memcmp(ho1.data(), hoM.data(), hidden * 2) != 0) {
        out_probe->status = BE_ERR_INTERNAL;
        return BE_ERR_INTERNAL;
    }

    double max_err = 0.0;
    std::vector<double> mid_ref(inter);
    for (uint32_t tok = 0; tok < m; ++tok) {
        std::vector<double> out_ref(hidden, 0.0);
        for (uint32_t s = 0; s < top_k; ++s) {
            const int32_t eid = hidsM[tok * top_k + s];
            const double rw = (double)hrwM[tok * top_k + s];
            for (uint32_t r = 0; r < inter; ++r) {
                double g = 0.0, u = 0.0;
                const __nv_bfloat16* wg = &hwgu[((size_t)eid * 2u * inter + r) * hidden];
                const __nv_bfloat16* wu = &hwgu[((size_t)eid * 2u * inter + inter + r) * hidden];
                for (uint32_t c = 0; c < hidden; ++c) {
                    double xv = (double)be_host_bf16_to_f32(hx[(size_t)tok * hidden + c]);
                    g += xv * (double)be_host_bf16_to_f32(wg[c]);
                    u += xv * (double)be_host_bf16_to_f32(wu[c]);
                }
                mid_ref[r] = (g / (1.0 + exp(-g))) * u;
            }
            for (uint32_t col = 0; col < hidden; ++col) {
                const __nv_bfloat16* wd = &hwdn[((size_t)eid * hidden + col) * inter];
                double dn = 0.0;
                for (uint32_t r = 0; r < inter; ++r) dn += mid_ref[r] * (double)be_host_bf16_to_f32(wd[r]);
                out_ref[col] += rw * dn;
            }
        }
        for (uint32_t col = 0; col < hidden; ++col) {
            double got = (double)be_host_bf16_to_f32(hoM[(size_t)tok * hidden + col]);
            double e = fabs(got - out_ref[col]);
            if (e > max_err) max_err = e;
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_gdn_wy_tc_verify(
    uint32_t device_index,
    uint32_t tokens,
    uint32_t key_heads,
    uint32_t value_heads,
    uint32_t value_dim,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || tokens == 0 || key_heads == 0 || value_heads == 0 ||
        (value_heads % key_heads) != 0 || value_dim == 0) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = tokens * value_heads * value_dim;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    const uint32_t dk = 128u;
    const uint32_t n_chunks = (tokens + 15u) >> 4u;
    std::vector<__nv_bfloat16> hq((size_t)tokens * key_heads * dk), hk((size_t)tokens * key_heads * dk);
    std::vector<__nv_bfloat16> hv((size_t)tokens * value_heads * value_dim);
    std::vector<__nv_bfloat16> ha((size_t)tokens * value_heads), hb((size_t)tokens * value_heads), hdtb(value_heads);
    std::vector<float> halog(value_heads);

    for (size_t i = 0; i < hq.size(); ++i) {
        hq[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.017f) * 0.3f);
        hk[i] = f32_to_bf16_rn_exact(cosf((float)i * 0.013f) * 0.3f);
    }
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.011f) * 0.4f);
    for (size_t i = 0; i < ha.size(); ++i) {
        ha[i] = f32_to_bf16_rn_exact(-1.2f + 0.1f * sinf((float)i * 0.03f));
        hb[i] = f32_to_bf16_rn_exact(-0.8f + 0.2f * cosf((float)i * 0.02f));
    }
    for (uint32_t h = 0; h < value_heads; ++h) {
        halog[h] = -1.5f - 0.05f * (float)h;
        hdtb[h] = f32_to_bf16_rn_exact(-0.5f);
    }

    __nv_bfloat16 *dq = nullptr, *dk_d = nullptr, *dv = nullptr, *da = nullptr, *db = nullptr, *ddtb = nullptr, *dy = nullptr;
    float *dalog = nullptr, *dstate = nullptr;
    BlackwellGdnChunkRecord *drecs = nullptr;
    if (cudaMalloc(&dq, hq.size() * 2) != cudaSuccess ||
        cudaMalloc(&dk_d, hk.size() * 2) != cudaSuccess ||
        cudaMalloc(&dv, hv.size() * 2) != cudaSuccess ||
        cudaMalloc(&da, ha.size() * 2) != cudaSuccess ||
        cudaMalloc(&db, hb.size() * 2) != cudaSuccess ||
        cudaMalloc(&ddtb, hdtb.size() * 2) != cudaSuccess ||
        cudaMalloc(&dalog, halog.size() * 4) != cudaSuccess ||
        cudaMalloc(&drecs, (size_t)value_heads * n_chunks * sizeof(BlackwellGdnChunkRecord)) != cudaSuccess ||
        cudaMalloc(&dstate, (size_t)value_heads * value_dim * dk * 4) != cudaSuccess ||
        cudaMalloc(&dy, hv.size() * 2) != cudaSuccess) {
        cudaFree(dq); cudaFree(dk_d); cudaFree(dv); cudaFree(da); cudaFree(db); cudaFree(ddtb);
        cudaFree(dalog); cudaFree(drecs); cudaFree(dstate); cudaFree(dy);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    cudaMemset(dstate, 0, (size_t)value_heads * value_dim * dk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk_d, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddtb, hdtb.data(), hdtb.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dalog, halog.data(), halog.size() * 4, cudaMemcpyHostToDevice);

    const float qsc = 1.0f / sqrtf((float)dk);
    BlackwellGdnWyDesc desc{
        dq, dk_d, dv, da, db, dalog, ddtb, drecs, nullptr, dstate, dy,
        1u, tokens, key_heads, value_heads, dk, value_dim, 0u, tokens, qsc, 1.0f, 1e-6f
    };

    /* Warmup once so Event timer captures hot GPU execution rather than lazy module load */
    k_blackwell_gdn_chunk_prep_bf16<<<dim3(n_chunks, value_heads), 128>>>(desc);
    k_blackwell_gdn_chunk_scan_bf16<<<dim3((value_dim + 31u) / 32u, value_heads), 256>>>(desc);
    cudaMemset(dstate, 0, (size_t)value_heads * value_dim * dk * 4);
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    k_blackwell_gdn_chunk_prep_bf16<<<dim3(n_chunks, value_heads), 128>>>(desc);
    k_blackwell_gdn_chunk_scan_bf16<<<dim3((value_dim + 31u) / 32u, value_heads), 256>>>(desc);
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    std::vector<__nv_bfloat16> hy(hv.size());
    if (err == cudaSuccess) cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dk_d); cudaFree(dv); cudaFree(da); cudaFree(db); cudaFree(ddtb);
    cudaFree(dalog); cudaFree(drecs); cudaFree(dstate); cudaFree(dy);

    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    double max_err = 0.0;
    std::vector<double> st((size_t)value_dim * dk);
    for (uint32_t h = 0; h < value_heads; ++h) {
        std::fill(st.begin(), st.end(), 0.0);
        const uint32_t kh = h / (value_heads / key_heads);
        const double dtb = (double)be_host_bf16_to_f32(hdtb[h]);
        const double alog = (double)halog[h];
        for (uint32_t t = 0; t < tokens; ++t) {
            double qss = 0.0, kss = 0.0;
            const __nv_bfloat16* qr = &hq[((size_t)t * key_heads + kh) * dk];
            const __nv_bfloat16* kr = &hk[((size_t)t * key_heads + kh) * dk];
            for (uint32_t j = 0; j < dk; ++j) {
                double qf = (double)be_host_bf16_to_f32(qr[j]);
                double kf = (double)be_host_bf16_to_f32(kr[j]);
                qss += qf * qf;
                kss += kf * kf;
            }
            double qinv = 1.0 / sqrt(qss + 1e-6);
            double kinv = 1.0 / sqrt(kss + 1e-6);
            double qn[128], kn[128];
            for (uint32_t j = 0; j < dk; ++j) {
                qn[j] = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact(
                    be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)((double)be_host_bf16_to_f32(qr[j]) * qinv))) * qsc));
                kn[j] = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact(
                    (float)((double)be_host_bf16_to_f32(kr[j]) * kinv)));
            }
            double x = (double)be_host_bf16_to_f32(ha[(size_t)t * value_heads + h]) + dtb;
            double sp = (x > 20.0) ? x : log1p(exp(x));
            double dec = exp(-exp(alog) * sp);
            double bt = 1.0 / (1.0 + exp(-(double)be_host_bf16_to_f32(hb[(size_t)t * value_heads + h])));
            for (uint32_t d = 0; d < value_dim; ++d) {
                double mem = 0.0;
                for (uint32_t j = 0; j < dk; ++j) {
                    st[(size_t)d * dk + j] *= dec;
                    mem += st[(size_t)d * dk + j] * kn[j];
                }
                double vv = (double)be_host_bf16_to_f32(hv[((size_t)t * value_heads + h) * value_dim + d]);
                double delta = (vv - mem) * bt;
                double y_acc = 0.0;
                for (uint32_t j = 0; j < dk; ++j) {
                    st[(size_t)d * dk + j] += kn[j] * delta;
                    y_acc += st[(size_t)d * dk + j] * qn[j];
                }
                double got = (double)be_host_bf16_to_f32(hy[((size_t)t * value_heads + h) * value_dim + d]);
                double e = fabs(got - y_acc);
                if (e > max_err) max_err = e;
            }
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_ple_vram_verify(
    uint32_t device_index,
    uint32_t n_tokens,
    uint32_t ngram_n,
    uint32_t heads,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    if (!out_probe || n_tokens == 0 || ngram_n < 2 || ngram_n > 8 ||
        heads == 0 || (ngram_n - 1u) * heads > 64u) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    const uint32_t keep = ngram_n - 1u;
    const uint32_t total_rows = n_tokens * keep * heads;
    out_probe->elements = total_rows;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    const int32_t eos = 2;
    const uint32_t table_rows = 256u;
    const uint32_t row_bytes = 32u;
    std::vector<int32_t> h_ids(n_tokens), h_ssm(keep, eos);
    for (uint32_t i = 0; i < n_tokens; ++i) h_ids[i] = ((i % 29u) == 11u) ? eos : (int32_t)(100u + (i * 37u) % 997u);

    std::vector<uint8_t> h_shard0(128u * row_bytes), h_shard1(128u * row_bytes);
    for (size_t i = 0; i < h_shard0.size(); ++i) h_shard0[i] = (uint8_t)((i * 13u + 7u) & 0xffu);
    for (size_t i = 0; i < h_shard1.size(); ++i) h_shard1[i] = (uint8_t)((i * 29u + 3u) & 0xffu);

    int32_t *d_ids = nullptr, *d_ssm = nullptr;
    uint32_t *d_rows = nullptr;
    uint8_t *d_sh0 = nullptr, *d_sh1 = nullptr, *d_dst = nullptr;
    const void **d_ptrs = nullptr;
    if (cudaMalloc(&d_ids, n_tokens * 4) != cudaSuccess ||
        cudaMalloc(&d_ssm, keep * 4) != cudaSuccess ||
        cudaMalloc(&d_rows, total_rows * 4) != cudaSuccess ||
        cudaMalloc(&d_sh0, h_shard0.size()) != cudaSuccess ||
        cudaMalloc(&d_sh1, h_shard1.size()) != cudaSuccess ||
        cudaMalloc(&d_ptrs, 2 * sizeof(void*)) != cudaSuccess ||
        cudaMalloc(&d_dst, (size_t)total_rows * row_bytes) != cudaSuccess) {
        cudaFree(d_ids); cudaFree(d_ssm); cudaFree(d_rows); cudaFree(d_sh0);
        cudaFree(d_sh1); cudaFree(d_ptrs); cudaFree(d_dst);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    const void* h_ptrs[2] = { d_sh0, d_sh1 };
    cudaMemcpy(d_ids, h_ids.data(), n_tokens * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ssm, h_ssm.data(), keep * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sh0, h_shard0.data(), h_shard0.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sh1, h_shard1.data(), h_shard1.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ptrs, h_ptrs, sizeof(h_ptrs), cudaMemcpyHostToDevice);

    BlackwellPleVramHashDesc hd{};
    hd.ids = d_ids;
    hd.ssm = d_ssm;
    hd.global_rows = d_rows;
    hd.n_tokens = n_tokens;
    hd.ngram_n = ngram_n;
    hd.heads = heads;
    hd.eos = eos;
    hd.is_unsigned = 1u;
    for (uint32_t i = 0; i < 8; ++i) hd.multipliers[i] = (int64_t)(0x9E3779B97F4A7C15ULL ^ ((uint64_t)i * 0xBF58476D1CE4E5B9ULL));
    for (uint32_t h = 0; h < keep * heads; ++h) {
        hd.sizes[h] = 197;
        hd.offsets[h] = (int64_t)((h * 11u) % (table_rows - 197u));
    }

    BlackwellPleVramGatherDesc gd{
        d_rows, nullptr, nullptr, d_ptrs,
        d_dst, nullptr, nullptr, nullptr,
        total_rows, 2u, 1u, 128u, row_bytes, 0u, 0u, 0u
    };

    /* Warmup once and restore initial N-gram SSM history */
    k_blackwell_ple_vram_hash_history<<<1, 256>>>(hd);
    k_blackwell_ple_vram_gather_parts<<<dim3((total_rows < 256u) ? total_rows : 256u, 1u), 128>>>(gd);
    cudaMemcpy(d_ssm, h_ssm.data(), keep * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    k_blackwell_ple_vram_hash_history<<<1, 256>>>(hd);
    k_blackwell_ple_vram_gather_parts<<<dim3((total_rows < 256u) ? total_rows : 256u, 1u), 128>>>(gd);
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    std::vector<uint8_t> h_got((size_t)total_rows * row_bytes);
    if (err == cudaSuccess) cudaMemcpy(h_got.data(), d_dst, h_got.size(), cudaMemcpyDeviceToHost);
    cudaFree(d_ids); cudaFree(d_ssm); cudaFree(d_rows); cudaFree(d_sh0);
    cudaFree(d_sh1); cudaFree(d_ptrs); cudaFree(d_dst);

    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    auto hist = [&](uint32_t idx) -> int32_t { return (idx < keep) ? h_ssm[idx] : h_ids[idx - keep]; };
    double max_err = 0.0;
    for (uint32_t tok = 0; tok < n_tokens; ++tok) {
        const uint32_t t = keep + tok;
        uint64_t mixed = (uint64_t)(int64_t)hist(t) * (uint64_t)hd.multipliers[0];
        for (uint32_t pos = 1; pos < ngram_n; ++pos) {
            bool saw = false;
            for (uint32_t k = t - pos; k < t; ++k) if (hist(k) == eos) { saw = true; break; }
            int32_t sh = (!saw) ? hist(t - pos) : eos;
            mixed ^= (uint64_t)(int64_t)sh * (uint64_t)hd.multipliers[pos];
            for (uint32_t j = 0; j < heads; ++j) {
                const uint32_t h = (pos - 1u) * heads + j;
                const uint32_t row = (uint32_t)((mixed % (uint64_t)hd.sizes[h]) + (uint64_t)hd.offsets[h]);
                const uint32_t out_idx = tok * (keep * heads) + h;
                const uint8_t* ref = (row < 128u)
                    ? &h_shard0[(size_t)row * row_bytes]
                    : &h_shard1[(size_t)(row - 128u) * row_bytes];
                for (uint32_t b = 0; b < row_bytes; ++b) {
                    double d = fabs((double)h_got[(size_t)out_idx * row_bytes + b] - (double)ref[b]);
                    if (d > max_err) max_err = d;
                }
            }
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

static inline double be_host_fp8_e4m3(uint8_t raw) {
    __nv_fp8_e4m3 q;
    memcpy(&q, &raw, 1);
    return static_cast<double>(static_cast<float>(q));
}

static inline uint8_t be_host_f32_to_fp8_e4m3(float v) {
    float c = fminf(fmaxf(v, -448.0f), 448.0f);
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(c);
    uint8_t raw = 0;
    memcpy(&raw, &q, 1);
    return raw;
}

static inline double be_host_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0;
    if (e == 0u) return ldexp(1.0, -127);
    return ldexp(1.0, static_cast<int>(e) - 127);
}

static inline double be_host_e2m1(uint32_t nib) {
    static const double kLut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
       -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
    };
    return kLut[nib & 15u];
}

static inline double be_host_ue4m3(uint8_t b) {
    uint32_t exp = (static_cast<uint32_t>(b) >> 3u) & 15u;
    uint32_t man = static_cast<uint32_t>(b) & 7u;
    if (exp == 0u) return (static_cast<double>(man) * 0.125) * 0.015625;
    return ldexp(1.0 + static_cast<double>(man) * 0.125, static_cast<int>(exp) - 7);
}

extern "C" int32_t be_cuda_blackwell_moe_strided_zerosync_verify(
    uint32_t device_index,
    uint32_t tokens,
    uint32_t hidden,
    uint32_t experts,
    uint32_t top_k,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || tokens == 0u || hidden < 8u || experts == 0u || experts > 2048u ||
        top_k == 0u || top_k > 32u || top_k > experts) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = tokens * hidden;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    DynamicCublasTcgen05 cublas;
    if (!cublas.init() || !cublas.has_strided_batched() || !cublas.warmup_for_capture(0)) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    const uint32_t inter = ((hidden & 7u) == 0u && hidden >= 16u) ? ((hidden / 2u) & ~7u) : ((hidden + 1u) / 2u);
    const uint32_t routes = tokens * top_k;
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(tokens) * hidden);
    std::vector<__nv_bfloat16> hsh(static_cast<size_t>(tokens) * hidden);
    std::vector<__nv_bfloat16> hsg(tokens);
    std::vector<__nv_bfloat16> hwgu(static_cast<size_t>(experts) * 2ull * inter * hidden);
    std::vector<__nv_bfloat16> hwdn(static_cast<size_t>(experts) * hidden * inter);
    std::vector<int32_t> hids(routes);
    std::vector<float> hrw(routes);

    for (size_t i = 0; i < hx.size(); ++i)   hx[i]   = f32_to_bf16_rn_exact(sinf((float)i * 0.021f) * 0.4f);
    for (size_t i = 0; i < hsh.size(); ++i)  hsh[i]  = f32_to_bf16_rn_exact(cosf((float)i * 0.017f) * 0.15f);
    for (size_t i = 0; i < hsg.size(); ++i)  hsg[i]  = f32_to_bf16_rn_exact(sinf((float)i * 0.031f) * 0.5f);
    for (size_t i = 0; i < hwgu.size(); ++i) hwgu[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.007f) * 0.08f);
    for (size_t i = 0; i < hwdn.size(); ++i) hwdn[i] = f32_to_bf16_rn_exact(cosf((float)i * 0.011f) * 0.08f);

    const uint32_t hot_e = (experts < 4u) ? experts : 4u;
    for (uint32_t tok = 0; tok < tokens; ++tok) {
        float wsum = 0.0f;
        for (uint32_t s = 0; s < top_k; ++s) {
            uint32_t eid = (s == 0u) ? (tok % hot_e) : ((tok * 13u + s * 7u + hot_e) % experts);
            hids[tok * top_k + s] = static_cast<int32_t>(eid);
            float w = 1.0f / static_cast<float>(1u + s);
            hrw[tok * top_k + s] = w;
            wsum += w;
        }
        for (uint32_t s = 0; s < top_k; ++s) hrw[tok * top_k + s] /= wsum;
    }

    __nv_bfloat16 *dx = nullptr, *dsh = nullptr, *dsg = nullptr, *dwgu = nullptr, *dwdn = nullptr, *dout = nullptr;
    int32_t *dids = nullptr;
    float *drw = nullptr;
    if (cudaMalloc(&dx, hx.size() * 2) != cudaSuccess ||
        cudaMalloc(&dsh, hsh.size() * 2) != cudaSuccess ||
        cudaMalloc(&dsg, hsg.size() * 2) != cudaSuccess ||
        cudaMalloc(&dwgu, hwgu.size() * 2) != cudaSuccess ||
        cudaMalloc(&dwdn, hwdn.size() * 2) != cudaSuccess ||
        cudaMalloc(&dids, hids.size() * 4) != cudaSuccess ||
        cudaMalloc(&drw, hrw.size() * 4) != cudaSuccess ||
        cudaMalloc(&dout, hx.size() * 2) != cudaSuccess ||
        !cublas.prewarm_moe_strided_scratch(tokens, experts, top_k, hidden, inter, 8u)) {
        cudaFree(dx); cudaFree(dsh); cudaFree(dsg); cudaFree(dwgu); cudaFree(dwdn);
        cudaFree(dids); cudaFree(drw); cudaFree(dout);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dsh, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dsg, hsg.data(), hsg.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwgu, hwgu.data(), hwgu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwdn, hwdn.data(), hwdn.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drw, hrw.data(), hrw.size() * 4, cudaMemcpyHostToDevice);

    bool ok_warm = cublas.moe_bf16_strided_zerosync(
        0, dids, drw, dx, dwgu, dwdn, dsh, dsg, dout,
        tokens, experts, top_k, hidden, inter, 2u, 8u, true);
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    bool ok_run = cublas.moe_bf16_strided_zerosync(
        0, dids, drw, dx, dwgu, dwdn, dsh, dsg, dout,
        tokens, experts, top_k, hidden, inter, 2u, 8u, true);
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    std::vector<__nv_bfloat16> hout(hx.size());
    if (ok_warm && ok_run && err == cudaSuccess) {
        cudaMemcpy(hout.data(), dout, hout.size() * 2, cudaMemcpyDeviceToHost);
    }
    cudaFree(dx); cudaFree(dsh); cudaFree(dsg); cudaFree(dwgu); cudaFree(dwdn);
    cudaFree(dids); cudaFree(drw); cudaFree(dout);

    if (!ok_warm || !ok_run || err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    double max_err = 0.0;
    std::vector<double> mid_ref(inter);
    const uint32_t stride_tok = (tokens > 32u) ? (tokens / 16u) : 1u;
    for (uint32_t tok = 0; tok < tokens; tok += stride_tok) {
        const double g_sig = 1.0 / (1.0 + exp(-(double)be_host_bf16_to_f32(hsg[tok])));
        std::vector<double> out_ref(hidden);
        for (uint32_t col = 0; col < hidden; ++col) {
            out_ref[col] = (double)be_host_bf16_to_f32(hsh[(size_t)tok * hidden + col]) * g_sig;
        }
        for (uint32_t s = 0; s < top_k; ++s) {
            const uint32_t eid = static_cast<uint32_t>(hids[tok * top_k + s]);
            const double rw = (double)hrw[tok * top_k + s];
            for (uint32_t r = 0; r < inter; ++r) {
                double g = 0.0, u = 0.0;
                const __nv_bfloat16* wg = &hwgu[((size_t)eid * 2ull * inter + r) * hidden];
                const __nv_bfloat16* wu = &hwgu[((size_t)eid * 2ull * inter + inter + r) * hidden];
                for (uint32_t c = 0; c < hidden; ++c) {
                    const double xv = (double)be_host_bf16_to_f32(hx[(size_t)tok * hidden + c]);
                    g += xv * (double)be_host_bf16_to_f32(wg[c]);
                    u += xv * (double)be_host_bf16_to_f32(wu[c]);
                }
                const double gb = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)g));
                const double ub = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)u));
                mid_ref[r] = (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)((gb / (1.0 + exp(-gb))) * ub)));
            }
            for (uint32_t col = 0; col < hidden; ++col) {
                const __nv_bfloat16* wd = &hwdn[((size_t)eid * hidden + col) * inter];
                double dn = 0.0;
                for (uint32_t r = 0; r < inter; ++r) dn += mid_ref[r] * (double)be_host_bf16_to_f32(wd[r]);
                out_ref[col] += rw * (double)be_host_bf16_to_f32(f32_to_bf16_rn_exact((float)dn));
            }
        }
        double ref_linf = 1.0;
        for (uint32_t col = 0; col < hidden; ++col) ref_linf = fmax(ref_linf, fabs(out_ref[col]));
        for (uint32_t col = 0; col < hidden; ++col) {
            const double got = (double)be_host_bf16_to_f32(hout[(size_t)tok * hidden + col]);
            const double e = fabs(got - out_ref[col]) / ref_linf;
            if (e > max_err) max_err = e;
        }
    }
    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}

extern "C" int32_t be_cuda_blackwell_sm120_blockscale_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    be_kernel_probe_t *out_probe)
{
    using namespace bloodengine::blackwell;
    using namespace bloodengine::cuda_math;
    if (!out_probe || m == 0u || n == 0u || k < 64u || (k & 63u) != 0u) {
        return BE_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));
    out_probe->elements = m * n;
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        out_probe->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    const size_t a8_bytes = static_cast<size_t>(m) * k;
    const size_t b8_bytes = static_cast<size_t>(n) * k;
    const size_t sa8_bytes = static_cast<size_t>(m) * (k / 32u);
    const size_t sb8_bytes = static_cast<size_t>(n) * (k / 32u);
    const size_t a4_bytes = static_cast<size_t>(m) * (k / 2u);
    const size_t b4_bytes = static_cast<size_t>(n) * (k / 2u);
    const size_t sa4_bytes = static_cast<size_t>(m) * (k / 16u);
    const size_t sb4_bytes = static_cast<size_t>(n) * (k / 16u);

    std::vector<uint8_t> ha8(a8_bytes), hb8(b8_bytes), hsa8(sa8_bytes), hsb8(sb8_bytes);
    std::vector<uint8_t> ha4(a4_bytes), hb4(b4_bytes), hsa4(sa4_bytes), hsb4(sb4_bytes);
    for (size_t i = 0; i < a8_bytes; ++i) ha8[i] = be_host_f32_to_fp8_e4m3(sinf((float)i * 0.13f) * 1.75f);
    for (size_t i = 0; i < b8_bytes; ++i) hb8[i] = be_host_f32_to_fp8_e4m3(cosf((float)i * 0.09f) * 1.75f);
    for (size_t i = 0; i < sa8_bytes; ++i) hsa8[i] = static_cast<uint8_t>(126u + (i % 3u));
    for (size_t i = 0; i < sb8_bytes; ++i) hsb8[i] = static_cast<uint8_t>(126u + ((i + 1u) % 3u));

    for (size_t i = 0; i < a4_bytes; ++i) ha4[i] = static_cast<uint8_t>(((i * 7u + 3u) & 15u) | (((i * 11u + 5u) & 15u) << 4u));
    for (size_t i = 0; i < b4_bytes; ++i) hb4[i] = static_cast<uint8_t>(((i * 13u + 1u) & 15u) | (((i * 5u + 9u) & 15u) << 4u));
    for (size_t i = 0; i < sa4_bytes; ++i) hsa4[i] = static_cast<uint8_t>(((6u + (i % 3u)) << 3u) | (i & 7u));
    for (size_t i = 0; i < sb4_bytes; ++i) hsb4[i] = static_cast<uint8_t>(((6u + (i % 3u)) << 3u) | ((i * 3u) & 7u));

    uint8_t *da8 = nullptr, *db8 = nullptr, *dsa8 = nullptr, *dsb8 = nullptr;
    uint8_t *da4 = nullptr, *db4 = nullptr, *dsa4 = nullptr, *dsb4 = nullptr;
    float *dc8 = nullptr, *dc4 = nullptr;
    if (cudaMalloc(&da8, a8_bytes) != cudaSuccess ||
        cudaMalloc(&db8, b8_bytes) != cudaSuccess ||
        cudaMalloc(&dsa8, sa8_bytes) != cudaSuccess ||
        cudaMalloc(&dsb8, sb8_bytes) != cudaSuccess ||
        cudaMalloc(&da4, a4_bytes) != cudaSuccess ||
        cudaMalloc(&db4, b4_bytes) != cudaSuccess ||
        cudaMalloc(&dsa4, sa4_bytes) != cudaSuccess ||
        cudaMalloc(&dsb4, sb4_bytes) != cudaSuccess ||
        cudaMalloc(&dc8, static_cast<size_t>(m) * n * 4) != cudaSuccess ||
        cudaMalloc(&dc4, static_cast<size_t>(m) * n * 4) != cudaSuccess) {
        cudaFree(da8); cudaFree(db8); cudaFree(dsa8); cudaFree(dsb8);
        cudaFree(da4); cudaFree(db4); cudaFree(dsa4); cudaFree(dsb4);
        cudaFree(dc8); cudaFree(dc4);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    cudaMemcpy(da8, ha8.data(), a8_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db8, hb8.data(), b8_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dsa8, hsa8.data(), sa8_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dsb8, hsb8.data(), sb8_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(da4, ha4.data(), a4_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db4, hb4.data(), b4_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dsa4, hsa4.data(), sa4_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dsb4, hsb4.data(), sb4_bytes, cudaMemcpyHostToDevice);

    const dim3 grid((n + 63u) / 64u, (m + 63u) / 64u, 1u);
    const float gscale = 0.25f;
    BlackwellSm120Mxfp8GemmDesc d8{ da8, dsa8, db8, dsb8, dc8, nullptr, m, n, k, 1.0f };
    BlackwellSm120Nvfp4GemmDesc d4{ da4, dsa4, db4, dsb4, dc4, nullptr, m, n, k, gscale };

    k_blackwell_sm120_mxfp8_gemm<<<grid, 128>>>(d8);
    k_blackwell_sm120_nvfp4_gemm<<<grid, 128>>>(d4);
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    k_blackwell_sm120_mxfp8_gemm<<<grid, 128>>>(d8);
    k_blackwell_sm120_nvfp4_gemm<<<grid, 128>>>(d4);
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    std::vector<float> hc8(static_cast<size_t>(m) * n), hc4(static_cast<size_t>(m) * n);
    if (err == cudaSuccess) {
        cudaMemcpy(hc8.data(), dc8, hc8.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hc4.data(), dc4, hc4.size() * 4, cudaMemcpyDeviceToHost);
    }
    cudaFree(da8); cudaFree(db8); cudaFree(dsa8); cudaFree(dsb8);
    cudaFree(da4); cudaFree(db4); cudaFree(dsa4); cudaFree(dsb4);
    cudaFree(dc8); cudaFree(dc4);

    if (err != cudaSuccess) {
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    double max_err = 0.0;
    const uint32_t rm_step = (m > 32u) ? (m / 16u) : 1u;
    const uint32_t cn_step = (n > 32u) ? (n / 16u) : 1u;
    for (uint32_t r = 0; r < m; r += rm_step) {
        for (uint32_t c = 0; c < n; c += cn_step) {
            double acc8 = 0.0, acc4 = 0.0;
            for (uint32_t j = 0; j < k; ++j) {
                double va8 = be_host_fp8_e4m3(ha8[(size_t)r * k + j]) * be_host_ue8m0(hsa8[(size_t)r * (k / 32u) + (j >> 5u)]);
                double vb8 = be_host_fp8_e4m3(hb8[(size_t)c * k + j]) * be_host_ue8m0(hsb8[(size_t)c * (k / 32u) + (j >> 5u)]);
                acc8 += va8 * vb8;

                uint8_t ba4 = ha4[(size_t)r * (k / 2u) + (j >> 1u)];
                uint8_t bb4 = hb4[(size_t)c * (k / 2u) + (j >> 1u)];
                double va4 = be_host_e2m1((j & 1u) ? (ba4 >> 4u) : (ba4 & 15u)) * be_host_ue4m3(hsa4[(size_t)r * (k / 16u) + (j >> 4u)]);
                double vb4 = be_host_e2m1((j & 1u) ? (bb4 >> 4u) : (bb4 & 15u)) * be_host_ue4m3(hsb4[(size_t)c * (k / 16u) + (j >> 4u)]);
                acc4 += va4 * vb4;
            }
            double e8 = fabs((double)hc8[(size_t)r * n + c] - acc8);
            double e4 = fabs((double)hc4[(size_t)r * n + c] - acc4 * (double)gscale);
            if (e8 > max_err) max_err = e8;
            if (e4 > max_err) max_err = e4;
        }
    }

    const uint32_t m_aff = (m > 16u) ? 16u : ((m < 4u) ? 4u : m);
    const uint32_t gs = 32u, chunks = k / 32u, gpr = k / gs, wpr = chunks * 4u;
    std::vector<uint32_t> hqw(static_cast<size_t>(n) * wpr);
    std::vector<__nv_bfloat16> hsc(static_cast<size_t>(n) * gpr), hbi(static_cast<size_t>(n) * gpr), hax(static_cast<size_t>(m_aff) * k);
    for (size_t i = 0; i < hqw.size(); ++i) hqw[i] = 0x9E3779B9u ^ static_cast<uint32_t>(i * 2654435761u);
    for (size_t i = 0; i < hsc.size(); ++i) { hsc[i] = f32_to_bf16_rn_exact(0.015f); hbi[i] = f32_to_bf16_rn_exact(-0.11f); }
    for (size_t i = 0; i < hax.size(); ++i) hax[i] = f32_to_bf16_rn_exact(sinf((float)i * 0.019f) * 0.4f);

    uint32_t *dqw = nullptr;
    __nv_bfloat16 *dsc = nullptr, *dbi = nullptr, *dax = nullptr, *dao1 = nullptr, *daoM = nullptr;
    if (cudaMalloc(&dqw, hqw.size() * 4) != cudaSuccess ||
        cudaMalloc(&dsc, hsc.size() * 2) != cudaSuccess ||
        cudaMalloc(&dbi, hbi.size() * 2) != cudaSuccess ||
        cudaMalloc(&dax, hax.size() * 2) != cudaSuccess ||
        cudaMalloc(&dao1, static_cast<size_t>(n) * 2) != cudaSuccess ||
        cudaMalloc(&daoM, static_cast<size_t>(m_aff) * n * 2) != cudaSuccess) {
        cudaFree(dqw); cudaFree(dsc); cudaFree(dbi); cudaFree(dax); cudaFree(dao1); cudaFree(daoM);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }
    cudaMemcpy(dqw, hqw.data(), hqw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbi, hbi.data(), hbi.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dax, hax.data(), hax.size() * 2, cudaMemcpyHostToDevice);

    blackwell_launch_affine_gemv_pdl(0, true, 4u, BlackwellAffineGemvDesc{ dqw, dsc, dbi, dax, dao1, 1u, n, k, gs, chunks, gpr });
    blackwell_launch_affine_gemv_pdl(0, true, 4u, BlackwellAffineGemvDesc{ dqw, dsc, dbi, dax, daoM, m_aff, n, k, gs, chunks, gpr });
    cudaError_t err_aff = cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> hao1(n), haoM(n);
    if (err_aff == cudaSuccess) {
        cudaMemcpy(hao1.data(), dao1, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(haoM.data(), daoM, n * 2, cudaMemcpyDeviceToHost);
    }
    cudaFree(dqw); cudaFree(dsc); cudaFree(dbi); cudaFree(dax); cudaFree(dao1); cudaFree(daoM);
    if (err_aff != cudaSuccess || memcmp(hao1.data(), haoM.data(), n * 2) != 0) {
        out_probe->status = BE_ERR_INTERNAL;
        return BE_ERR_INTERNAL;
    }

    out_probe->status = BE_OK;
    out_probe->max_abs_err = max_err;
    out_probe->elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    return BE_OK;
}
