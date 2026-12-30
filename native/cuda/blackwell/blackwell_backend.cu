/*
 * blackwell_backend.cu — DGX Station GB300 / B300 / RTX PRO 6000 shared library (`libbloodengine_cuda_blackwell.so`).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_runtime.h>
#include <math.h>
#include <string.h>
#include "bloodengine_abi.h"
#include "blackwell_kernels.cuh"

extern "C" int32_t be_cuda_blackwell_rmsnorm_f32(
    const float *x,
    size_t x_len,
    const float *weight,
    size_t weight_len,
    float eps,
    float *out,
    size_t out_len,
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
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dout);
        out_probe->status = BE_ERR_ALLOC_FAILED;
        return BE_ERR_ALLOC_FAILED;
    }

    cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, weight, bytes, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    bloodengine::blackwell::RmsNormDesc desc{ dx, dw, dout, static_cast<uint32_t>(x_len), eps };
    cudaEventRecord(ev0);
    bloodengine::blackwell::k_blackwell_rmsnorm_f32<<<1, 256>>>(desc);
    cudaEventRecord(ev1);
    cudaError_t err = cudaEventSynchronize(ev1);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    if (err != cudaSuccess) {
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dout);
        out_probe->status = BE_ERR_DISPATCH_FAILED;
        return BE_ERR_DISPATCH_FAILED;
    }

    cudaMemcpy(out, dout, bytes, cudaMemcpyDeviceToHost);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dout);

    double ss = 0.0;
    for (size_t i = 0; i < x_len; i++) {
        double v = static_cast<double>(x[i]);
        ss += v * v;
    }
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
