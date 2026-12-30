#include <string.h>
#include "metal_bridge.h"

int32_t be_metal_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_METAL;
    out_info->available = 0;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)x; (void)x_len; (void)weight; (void)weight_len; (void)eps; (void)out; (void)out_len;
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_gemv_f32(
    const float *w, size_t w_len, const float *x, size_t x_len,
    uint32_t rows, uint32_t cols, float *y, size_t y_len, be_kernel_probe_t *out_probe)
{
    (void)w; (void)w_len; (void)x; (void)x_len; (void)rows; (void)cols; (void)y; (void)y_len;
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_swiglu_f32(
    const float *gate, size_t gate_len, const float *up, size_t up_len,
    float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)gate; (void)gate_len; (void)up; (void)up_len; (void)out; (void)out_len;
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}
