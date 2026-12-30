/*
 * spark_io_uring.h — Zero-page-cache O_DIRECT + Linux io_uring loader for DGX Spark GB10 UMA.
 *
 * Guarantees 0.0 MiB Linux page-cache growth on 128 GiB UMA systems for weight shards, Engram
 * tables, Pure-SSD prefix caches, and Strata-class SSD routed expert slabs.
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

#define BE_SPARK_DIO_ALIGN      512u
#define BE_SPARK_MAX_RINGS      8u
#define BE_SPARK_IO_TIMEOUT_MS  15000u

typedef struct be_dio_req_t {
    int      fd;
    uint64_t file_offset; /* must be multiple of 512 */
    void    *dst_aligned; /* must be 512-byte aligned (ideally 4096-byte pinned) */
    size_t   byte_len;    /* must be multiple of 512 */
} be_dio_req_t;

int32_t be_spark_dio_open_readonly(const char *path, int *out_fd);
int32_t be_spark_dio_pread_batch(const be_dio_req_t *reqs, size_t count);
void    be_spark_dio_close(int fd);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_SPARK_IO_URING_H */
