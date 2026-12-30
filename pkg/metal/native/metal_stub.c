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
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_gemv_f32(
    const float *w, size_t w_len, const float *x, size_t x_len,
    uint32_t rows, uint32_t cols, float *y, size_t y_len, be_kernel_probe_t *out_probe)
{
    (void)w; (void)w_len; (void)x; (void)x_len; (void)rows; (void)cols; (void)y; (void)y_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_swiglu_f32(
    const float *gate, size_t gate_len, const float *up, size_t up_len,
    float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)gate; (void)gate_len; (void)up; (void)up_len; (void)out; (void)out_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_rope_f32(
    const float *x, size_t x_len, uint32_t num_heads, uint32_t head_dim,
    uint32_t pos, float theta, float yarn_scale, uint32_t interleaved,
    float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)x; (void)x_len; (void)num_heads; (void)head_dim; (void)pos; (void)theta;
    (void)yarn_scale; (void)interleaved; (void)out; (void)out_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_q8_kv_sdpa_verify(
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t seq_len,
    be_kernel_probe_t *out_probe)
{
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)seq_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_quant_gemv_verify(
    uint32_t format_id, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe)
{
    (void)format_id; (void)rows; (void)cols;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_moe_route_verify(
    uint32_t num_experts, uint32_t top_k, uint32_t use_sigmoid, be_kernel_probe_t *out_probe)
{
    (void)num_experts; (void)top_k; (void)use_sigmoid;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_arena_pread_verify(
    const uint8_t *path_bytes, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe)
{
    (void)path_bytes; (void)path_len; (void)expected_fnv1a;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_ext_op_verify(uint32_t op_id, be_kernel_probe_t *out_probe)
{
    (void)op_id;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}
