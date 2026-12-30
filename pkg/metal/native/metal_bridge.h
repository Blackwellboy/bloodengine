#ifndef BLOODENGINE_METAL_BRIDGE_H
#define BLOODENGINE_METAL_BRIDGE_H

#include "bloodengine_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

int32_t be_metal_probe(be_device_info_t *out_info);

int32_t be_metal_rmsnorm_f32(
    const float *x,
    size_t x_len,
    const float *weight,
    size_t weight_len,
    float eps,
    float *out,
    size_t out_len,
    be_kernel_probe_t *out_probe
);

int32_t be_metal_gemv_f32(
    const float *w,
    size_t w_len,
    const float *x,
    size_t x_len,
    uint32_t rows,
    uint32_t cols,
    float *y,
    size_t y_len,
    be_kernel_probe_t *out_probe
);

int32_t be_metal_swiglu_f32(
    const float *gate,
    size_t gate_len,
    const float *up,
    size_t up_len,
    float *out,
    size_t out_len,
    be_kernel_probe_t *out_probe
);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_METAL_BRIDGE_H */
