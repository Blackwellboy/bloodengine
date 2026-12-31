/*
 * spark_io_uring.h — Zero-page-cache O_DIRECT + persistent Linux io_uring loader for DGX Spark GB10 UMA.
 *
 * Guarantees 0.0 MiB Linux page-cache growth on 128 GiB UMA systems for weight shards, Engram
 * tables, Pure-SSD prefix caches, and Strata-class SSD routed expert slabs, with safe
 * IORING_OP_ASYNC_CANCEL + full CQE drain on timeout/error (zero DMA use-after-free).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_SPARK_IO_URING_H
#define BLOODENGINE_SPARK_IO_URING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BE_SPARK_DIO_ALIGN      4096u
#define BE_SPARK_MAX_RINGS      8u
#define BE_SPARK_IO_TIMEOUT_MS  15000u

typedef struct be_dio_req_t {
    int      fd;
    uint64_t file_offset; /* must be multiple of queried DIO align (typically 512 or 4096) */
    void    *dst_aligned; /* must be DIO-aligned (ideally 4096-byte pinned) */
    size_t   byte_len;    /* must be multiple of DIO align */
} be_dio_req_t;

typedef struct be_dio_ring be_dio_ring_t;

uint32_t be_spark_dio_query_align(int fd);
int32_t  be_spark_dio_open_readonly(const char *path, int *out_fd);
int32_t  be_spark_dio_ring_init(uint32_t queue_depth, be_dio_ring_t **out_ring);
int32_t  be_spark_dio_ring_register_buffers(be_dio_ring_t *ring, void *const *bufs, const size_t *lens, uint32_t count);
int32_t  be_spark_dio_ring_pread_batch(be_dio_ring_t *ring, const be_dio_req_t *reqs, size_t count);
void     be_spark_dio_ring_destroy(be_dio_ring_t *ring);
int32_t  be_spark_dio_pread_batch(const be_dio_req_t *reqs, size_t count);
void     be_spark_dio_close(int fd);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_SPARK_IO_URING_H */
