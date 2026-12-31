/*
 * spark_roce.h — ConnectX-7 RoCEv2 (200GbE/400GbE/800GbE, 1x/2x/3x/4x ring) collective ABI.
 *
 * Lock-free 2-WR RDMA_WRITE + inline monotonic trailer-poll over NIC-coherent GB10 UMA
 * (`st.global.wt` / `ld.global.cv`) with 1-launch PDL mega-fused AllReduce + ResidualAdd +
 * RMSNorm (+ MXFP8 quantize) and 0-ULP deterministic rank-ordered FP32 reduction.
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
    uint32_t    world_size;          /* 1, 2, 3, or 4 */
    uint32_t    mtu_bytes;           /* 4096 active_mtu / 9000 L2 MTU */
    uint32_t    enable_inline_rdma;  /* 1 = inline <= 512B/256B mailbox/trailer */
    uint32_t    bootstrap_port;      /* TCP rendezvous port (default 29500) */
    const char *peer_host;           /* rank-0 IP/hostname for TCP rendezvous (rank 0 listens, ranks 1..W-1 connect) */
    const char *verbs_hca_csv;       /* optional explicit HCA CSV (NULL = auto-pair by /24 subnet or L3 route) */
    size_t      max_msg_bytes;       /* staging buffer bytes per slot (default 16 MiB) */
} be_roce_config_t;

typedef struct be_roce_stats_t {
    uint32_t active_rails;
    uint32_t negotiated_mtu;
    uint32_t max_inline_bytes;
    double   small_ar_us;            /* 16 KiB BF16 AllReduce median latency (us) */
    double   large_ar_gbps;          /* 8 MiB BF16 AllReduce effective bus bandwidth (GB/s) */
    double   mxfp8_rs_gbps;          /* 8 MiB MXFP8 Reduce-Scatter effective bandwidth (GB/s) */
    double   max_ulp_err;            /* 0.0 for bit-exact rank0 == rank1 == ... */
} be_roce_stats_t;

typedef struct be_roce_nic_info_t {
    char     hca_name[32];
    char     netdev_name[32];
    uint32_t ipv4_addr;              /* host byte order */
    uint32_t ipv4_net24;             /* host byte order (ipv4_addr & 0xFFFFFF00u) */
    uint32_t gid_index;              /* active RoCEv2 IPv4-mapped GID index */
    uint32_t active_mtu;             /* bytes (e.g. 4096) */
    uint32_t link_speed_gbps;        /* per-port active speed (e.g. 200) */
} be_roce_nic_info_t;

typedef struct be_roce_bench_point_t {
    size_t   payload_bytes;
    double   ar_lat_us;              /* 1-launch zero-sync BF16 AllReduce median latency (us) */
    double   ar_alg_gbps;            /* payload_bytes / ar_lat (GB/s) */
    double   ar_bus_gbps;            /* 2 * ((W-1)/W) * payload_bytes / ar_lat (GB/s, full-duplex wire for W=2: 2*N/t) */
    double   ar_ring_wire_gbps;      /* total bidirectional wire bytes per node / ar_lat (GB/s) */
    double   fused_rmsnorm_us;       /* 1-launch PDL AllReduce + ResidualAdd + RMSNorm latency (us) */
    double   fused_fp8_us;           /* 1-launch PDL AllReduce + ResidualAdd + RMSNorm + MXFP8 quant latency (us) */
    double   max_ulp_err;            /* 0.0 for bit-exact rank-ordered FP32 reduction */
} be_roce_bench_point_t;

int32_t be_roce_autodiscover(be_roce_nic_info_t *out_nics, uint32_t max_nics, uint32_t *out_count);

int32_t be_roce_init(const be_roce_config_t *cfg, be_roce_comm_t **out_comm);
void    be_roce_close(be_roce_comm_t *comm);
int32_t be_roce_allreduce_bf16(be_roce_comm_t *comm, void *d_buf, size_t elems, void *cuda_stream);
int32_t be_roce_allreduce_f32(be_roce_comm_t *comm, float *d_buf, size_t elems, void *cuda_stream);

/* 1-launch zero-CPU-sync PDL mega-fused AllReduce + [optional extra] + in-place ResidualAdd + RMSNorm */
int32_t be_roce_allreduce_rmsnorm_bf16(
    be_roce_comm_t *comm,
    const void     *d_local_bf16,
    const void     *d_extra_bf16,     /* optional (may be NULL) */
    void           *d_residual_bf16,  /* in/out residual updated in-place (may be NULL -> pure post-AR RMSNorm) */
    const void     *d_norm_w_bf16,
    void           *d_out_bf16,
    uint32_t        rows,
    uint32_t        cols,
    float           eps,
    void           *cuda_stream);

/* 1-launch zero-CPU-sync PDL mega-fused AllReduce + [optional extra] + ResidualAdd + RMSNorm + OCP MXFP8 Quantize */
int32_t be_roce_allreduce_rmsnorm_fp8(
    be_roce_comm_t *comm,
    const void     *d_local_bf16,
    const void     *d_extra_bf16,
    void           *d_residual_bf16,
    const void     *d_norm_w_bf16,
    void           *d_out_fp8_e4m3,
    void           *d_out_ue8m0_scales,
    uint32_t        rows,
    uint32_t        cols,
    float           eps,
    void           *cuda_stream);

int32_t be_roce_reduce_scatter_mxfp8(
    be_roce_comm_t *comm, const void *d_in_bf16, void *d_out_bf16, size_t total_elems, void *cuda_stream);
int32_t be_roce_allgather_fp8(
    be_roce_comm_t *comm, const void *d_in_local, void *d_out_full, size_t local_bytes, void *cuda_stream);
/* All ranks receive the same equality result for their 64-byte messages. */
int32_t be_roce_agree_ctrl_64b(be_roce_comm_t *comm, const void *msg_64b, int *agree);
int32_t be_roce_bcast_ctrl_64b(be_roce_comm_t *comm, void *msg_64b);
int32_t be_roce_selftest_tp2(const be_roce_config_t *cfg, be_roce_stats_t *out_stats);
int32_t be_roce_selftest_cluster(
    const be_roce_config_t *cfg,
    be_roce_stats_t        *out_stats,
    be_roce_bench_point_t  *out_points,
    uint32_t                max_points,
    uint32_t               *out_num_points);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_SPARK_ROCE_H */
