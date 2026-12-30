/*
 * blackwell_backend.cu — DGX Station GB300 / B300 (sm_103a/100a) + RTX PRO 6000 (sm_120a)
 * shared library (`libbloodengine_cuda_blackwell.so`).
 *
 * Explicitly supports heterogeneous multi-GPU nodes containing BOTH B300 HBM3e GPUs (sm_103a)
 * and discrete RTX PRO 6000 GDDR7 GPUs (sm_120a) via per-device selection (`device_index`),
 * and instantiates the full B300 / Workstation Blackwell single-stream AR, Native MTP, Path A/B
 * Routed MoE, 2-kernel mHC, 8-warp d=64/128/256 gated QSA/SDPA, 4-warp BV=16 GDN, and dynamic
 * `libcublas` `tcgen05` `M_PAD=8` kernel suite so `ptxas` verifies 0 spills across all targets.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "bloodengine_abi.h"
#include "blackwell_kernels.cuh"
#include "blackwell_tcgen05.cuh"
#include "../spark/spark_kernels.cuh"

/* Explicit template instantiations for sm_100a / sm_103a / sm_120a fatbin verification */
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

template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_FP8_E4M3, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_FP8_E4M3, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_Q8_INT8, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_Q8_INT8, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_BF16, 128>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
template __global__ void k_blackwell_batch_sdpa_gated_8w<BW_KV_BF16, 256>(const __grid_constant__ BlackwellBatchSdpa8wDesc);
} // namespace bloodengine::blackwell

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
    bloodengine::spark::k_spark_fp8_kv_quantize<<<static_cast<unsigned>(kv_groups), 32>>>(
        bloodengine::spark::Fp8KvQuantDesc{ dk_f32, dk_fp8, dks, static_cast<uint32_t>(kv_groups) });
    bloodengine::spark::k_spark_fp8_kv_quantize<<<static_cast<unsigned>(kv_groups), 32>>>(
        bloodengine::spark::Fp8KvQuantDesc{ dv_f32, dv_fp8, dvs, static_cast<uint32_t>(kv_groups) });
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
