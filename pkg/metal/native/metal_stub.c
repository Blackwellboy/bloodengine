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

/* ============================================================================
 * Wave 13C-1: Non-macOS Stubs for App Nap, Phys Footprint & C ABI v2 Bridge
 * ============================================================================ */

uint64_t be_metal_app_nap_begin(const char *reason) {
    (void)reason;
    return 0ULL;
}

void be_metal_app_nap_end(uint64_t token) {
    (void)token;
}

uint64_t be_metal_phys_footprint_bytes(void) {
    return 0ULL;
}

int32_t be_metal_v2_load_dylib(const char *explicit_path) {
    (void)explicit_path;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_load(const char *path) {
    (void)path;
    return BE_ERR_UNAVAILABLE;
}

uint32_t be_metal_v2_is_loaded(void) {
    return 0u;
}

uint64_t be_metal_v2_create(
    const be_runtime_config_v2_t *cfg,
    const char *model_dir,
    const char *draft_dir,
    const char *prefix_cache_dir,
    const char *expert_ssd_dir,
    const char *engram_dir
) {
    (void)cfg; (void)model_dir; (void)draft_dir;
    (void)prefix_cache_dir; (void)expert_ssd_dir; (void)engram_dir;
    return 0ULL;
}

void be_metal_v2_destroy(uint64_t handle) {
    (void)handle;
}

int32_t be_metal_v2_prefill_ids(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)ids; (void)n;
    if (out_tok) *out_tok = -1;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_decode_next(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)last_tok; (void)temp; (void)top_p;
    (void)top_k; (void)seed; (void)out_toks; (void)max_out;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_save_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)cache_key_hex;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_load_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)cache_key_hex;
    if (out_restored_tokens) *out_restored_tokens = 0u;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_reset_session(uint64_t handle, uint64_t session_id) {
    (void)handle; (void)session_id;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_submit_step(
    uint64_t handle,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    uint64_t *out_ticket
) {
    (void)handle; (void)ring_slot; (void)desc;
    if (out_ticket) *out_ticket = 0ULL;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_await_step(
    uint64_t handle,
    uint64_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result
) {
    (void)handle; (void)ticket;
    if (out_plan) { memset(out_plan, 0, sizeof(*out_plan)); out_plan->status_code = BE_ERR_UNAVAILABLE; }
    if (out_result) { memset(out_result, 0, sizeof(*out_result)); out_result->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}
