/*
 * spark_bridge.h — Blood FFI declarations for Engine 2 (DGX Spark GB10 sm_121a/f).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_SPARK_BRIDGE_H
#define BLOODENGINE_SPARK_BRIDGE_H

#include "../../../native/include/bloodengine_abi.h"

int32_t be_spark_probe(be_device_info_t *out_info);
int32_t be_spark_rmsnorm_f32(
    const float *x, size_t x_len,
    const float *weight, size_t weight_len,
    float eps,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe);
int32_t be_spark_verify_op(uint32_t op_kind, be_kernel_probe_t *out_probe);
int32_t be_spark_verify_quant(uint32_t quant_kind, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe);
int32_t be_spark_verify_dio_arena(
    const uint8_t *path, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe);
typedef struct be_spark_infer_stats_t {
    int32_t  status;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t generated_tokens;
    uint64_t weight_bytes;
    uint64_t kv_bytes;
    double   load_ms;
    double   ttft_ms;
    double   decode_tok_s;
    double   page_cache_delta_mb;
} be_spark_infer_stats_t;

typedef struct be_spark_roce_stats_t {
    int32_t  status;
    uint32_t active_rails;
    uint32_t negotiated_mtu;
    uint32_t max_inline_bytes;
    double   small_ar_us;
    double   large_ar_gbps;
    double   mxfp8_rs_gbps;
    double   max_ulp_err;
} be_spark_roce_stats_t;

int32_t be_spark_bench_roofline(uint32_t bench_kind, be_kernel_probe_t *out_probe);
int32_t be_spark_roce_selftest(
    uint32_t rank,
    uint32_t world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t port,
    be_spark_roce_stats_t *out_stats);
int32_t be_spark_run_infer(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats);
int32_t be_spark_run_infer_cluster(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    uint32_t tp_rank,
    uint32_t tp_world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t roce_port,
    uint32_t enable_spec,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats);

/* Additive C ABI v2 entry points */
int32_t be_spark_abi_v2_layout(be_spark_abi_v2_layout_t *out_layout);
int32_t be_spark_validate_opts_v2(const be_spark_engine_opts_v2 *opts);
int32_t be_spark_run_infer_v2(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    const be_spark_engine_opts_v2 *opts_v2,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats);

#endif /* BLOODENGINE_SPARK_BRIDGE_H */
