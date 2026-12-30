/*
 * blackwell_comm.h — Multi-GPU collective contract for Engine 3:
 *   - DGX Station GB300 (NVLink-C2C 900 GB/s coherent HBM3e + Grace LPDDR5X)
 *   - B300 / HGX B300 / B200 (NVLink 5.0 900 GB/s bi-dir / 14.4 TB/s NVSwitch P2P IPC)
 *   - RTX PRO 6000 Blackwell (PCIe Gen5 x16 P2P IPC + NCCL bulk + cudaHostAllocMapped fallback)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_BLACKWELL_COMM_H
#define BLOODENGINE_BLACKWELL_COMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum be_bw_transport_t {
    BE_BW_TRANSPORT_SINGLE      = 0,
    BE_BW_TRANSPORT_NVLINK_C2C  = 1,
    BE_BW_TRANSPORT_NVLINK5_P2P = 2,
    BE_BW_TRANSPORT_PCIE5_P2P   = 3,
    BE_BW_TRANSPORT_NCCL        = 4,
} be_bw_transport_t;

typedef struct be_bw_comm be_bw_comm_t;

typedef struct be_bw_comm_config_t {
    uint32_t        world_size;       /* 1, 2, 4, or 8 */
    be_bw_transport_t transport;
    int32_t         device_ids[8];
    uint32_t        deterministic_fp32_order; /* 1 = fixed rank0+rank1+... for 0-ULP parity */
} be_bw_comm_config_t;

int32_t be_bw_comm_init(const be_bw_comm_config_t *cfg, be_bw_comm_t **out_comm);
void    be_bw_comm_close(be_bw_comm_t *comm);
int32_t be_bw_comm_allreduce_bf16(be_bw_comm_t *comm, void *const *dev_ptrs, size_t elems, void *const *streams);
int32_t be_bw_comm_allgather_bf16(be_bw_comm_t *comm, void *const *in_ptrs, void *const *out_ptrs, size_t local_elems, void *const *streams);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_BLACKWELL_COMM_H */
