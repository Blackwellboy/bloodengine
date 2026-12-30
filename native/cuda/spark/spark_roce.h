/*
 * spark_roce.h — ConnectX-7 RoCEv2 (200GbE/400GbE, 1x/2x/4x switchless 2-hop ring) collective ABI.
 *
 * Enforces deterministic fixed rank-order FP32 reduction (rank0 + rank1 + rank2 + rank3) for
 * 0-ULP greedy & speculative parity across TP=2 / TP=4 / DCP=4 DGX Spark clusters.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_SPARK_ROCE_H
#define BLOODENGINE_SPARK_ROCE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct be_roce_comm be_roce_comm_t;

typedef struct be_roce_config_t {
    uint32_t    rank;
    uint32_t    world_size;          /* 1, 2, or 4 */
    uint32_t    mtu_bytes;           /* 4096 active_mtu / 9000 L2 MTU */
    uint32_t    enable_inline_rdma;  /* 1 = inline <= 256B mailbox/AR */
    const char *peers_csv;           /* ip:port CSV */
    const char *verbs_hca_csv;       /* ConnectX-7 HCA CSV (nullable for auto-pair) */
} be_roce_config_t;

int32_t be_roce_init(const be_roce_config_t *cfg, be_roce_comm_t **out_comm);
void    be_roce_close(be_roce_comm_t *comm);
int32_t be_roce_allreduce_bf16(be_roce_comm_t *comm, void *buf, size_t elems, void *cuda_stream);
int32_t be_roce_reduce_scatter_mxfp8(be_roce_comm_t *comm, const void *in_bf16, void *out_bf16, size_t total_elems, void *cuda_stream);
int32_t be_roce_allgather_fp8(be_roce_comm_t *comm, const void *in_local, void *out_full, size_t local_bytes, void *cuda_stream);
int32_t be_roce_bcast_ctrl_64b(be_roce_comm_t *comm, void *msg_64b);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_SPARK_ROCE_H */
