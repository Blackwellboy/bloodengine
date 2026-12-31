#ifndef BLOODENGINE_BLACKWELL_BRIDGE_H
#define BLOODENGINE_BLACKWELL_BRIDGE_H

#include "bloodengine_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

int32_t be_blackwell_probe(be_device_info_t *out_info);
int32_t be_blackwell_probe_index(uint32_t device_index, be_device_info_t *out_info);

int32_t be_blackwell_rmsnorm_f32(
    const float *x,
    size_t x_len,
    const float *weight,
    size_t weight_len,
    float eps,
    float *out,
    size_t out_len,
    be_kernel_probe_t *out_probe
);

int32_t be_blackwell_gemv_split5_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t total_n,
    uint32_t k,
    be_kernel_probe_t *out_probe
);

int32_t be_blackwell_decode_collapse_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t hidden,
    uint32_t experts,
    uint32_t top_k,
    be_kernel_probe_t *out_probe
);

int32_t be_blackwell_gdn_wy_tc_verify(
    uint32_t device_index,
    uint32_t tokens,
    uint32_t key_heads,
    uint32_t value_heads,
    uint32_t value_dim,
    be_kernel_probe_t *out_probe
);

int32_t be_blackwell_ple_vram_verify(
    uint32_t device_index,
    uint32_t n_tokens,
    uint32_t ngram_n,
    uint32_t heads,
    be_kernel_probe_t *out_probe
);

int32_t be_blackwell_moe_strided_zerosync_verify(
    uint32_t device_index,
    uint32_t tokens,
    uint32_t hidden,
    uint32_t experts,
    uint32_t top_k,
    be_kernel_probe_t *out_probe
);

int32_t be_blackwell_sm120_blockscale_verify(
    uint32_t device_index,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    be_kernel_probe_t *out_probe
);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_BLACKWELL_BRIDGE_H */
