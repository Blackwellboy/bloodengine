#ifndef BLOODENGINE_SPARK_BRIDGE_H
#define BLOODENGINE_SPARK_BRIDGE_H

#include "bloodengine_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

int32_t be_spark_probe(be_device_info_t *out_info);

int32_t be_spark_rmsnorm_f32(
    const float *x,
    size_t x_len,
    const float *weight,
    size_t weight_len,
    float eps,
    float *out,
    size_t out_len,
    be_kernel_probe_t *out_probe
);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_SPARK_BRIDGE_H */
