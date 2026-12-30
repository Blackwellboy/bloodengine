/*
 * spark_io_uring.c — Linux io_uring O_DIRECT batch reader with automatic O_DIRECT pread fallback.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include "bloodengine_abi.h"
#include "spark_io_uring.h"

#if defined(__linux__) && defined(__has_include)
#if __has_include(<liburing.h>)
#define BE_HAS_LIBURING 1
#include <liburing.h>
#endif
#endif

int32_t be_spark_dio_open_readonly(const char *path, int *out_fd) {
    if (!path || !out_fd) return BE_ERR_INVALID_ARG;
    int flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    flags |= O_DIRECT;
#endif
    int fd = open(path, flags);
    if (fd < 0) return BE_ERR_IO_FAILED;
#if defined(__APPLE__) && defined(F_NOCACHE)
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
    *out_fd = fd;
    return BE_OK;
}

void be_spark_dio_close(int fd) {
    if (fd >= 0) close(fd);
}

int32_t be_spark_dio_pread_batch(const be_dio_req_t *reqs, size_t count) {
    if (!reqs || count == 0) return BE_ERR_INVALID_ARG;
    for (size_t i = 0; i < count; i++) {
        if (reqs[i].fd < 0 || !reqs[i].dst_aligned || reqs[i].byte_len == 0) return BE_ERR_INVALID_ARG;
        if ((reqs[i].file_offset % BE_SPARK_DIO_ALIGN) != 0 ||
            (reqs[i].byte_len % BE_SPARK_DIO_ALIGN) != 0 ||
            (((uintptr_t)reqs[i].dst_aligned) % BE_SPARK_DIO_ALIGN) != 0) {
            return BE_ERR_INVALID_ARG;
        }
    }

#if defined(BE_HAS_LIBURING)
    struct io_uring ring;
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
#ifdef IORING_SETUP_COOP_TASKRUN
    params.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
    unsigned qd = (count < 64) ? (unsigned)count : 64u;
    if (io_uring_queue_init_params(qd, &ring, &params) == 0) {
        size_t submitted = 0;
        while (submitted < count) {
            size_t chunk = count - submitted;
            if (chunk > qd) chunk = qd;
            for (size_t i = 0; i < chunk; i++) {
                const be_dio_req_t *r = &reqs[submitted + i];
                struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
                if (!sqe) { io_uring_queue_exit(&ring); return BE_ERR_IO_FAILED; }
                io_uring_prep_read(sqe, r->fd, r->dst_aligned, (unsigned)r->byte_len, r->file_offset);
                io_uring_sqe_set_data64(sqe, (uint64_t)(submitted + i));
            }
            int sret = io_uring_submit(&ring);
            if (sret < 0) { io_uring_queue_exit(&ring); return BE_ERR_IO_FAILED; }

            struct __kernel_timespec ts;
            ts.tv_sec = BE_SPARK_IO_TIMEOUT_MS / 1000;
            ts.tv_nsec = (BE_SPARK_IO_TIMEOUT_MS % 1000) * 1000000L;

            for (size_t i = 0; i < chunk; i++) {
                struct io_uring_cqe *cqe = NULL;
                int wret = io_uring_wait_cqe_timeout(&ring, &cqe, &ts);
                if (wret != 0 || !cqe || cqe->res <= 0) {
                    if (cqe) io_uring_cqe_seen(&ring, cqe);
                    io_uring_queue_exit(&ring);
                    return BE_ERR_IO_FAILED;
                }
                io_uring_cqe_seen(&ring, cqe);
            }
            submitted += chunk;
        }
        io_uring_queue_exit(&ring);
        return BE_OK;
    }
#endif

    /* Fallback: aligned O_DIRECT / F_NOCACHE pread loop */
    for (size_t i = 0; i < count; i++) {
        const be_dio_req_t *r = &reqs[i];
        size_t done = 0;
        while (done < r->byte_len) {
            ssize_t n = pread(r->fd, (uint8_t *)r->dst_aligned + done, r->byte_len - done, (off_t)(r->file_offset + done));
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return BE_ERR_IO_FAILED;
            }
            done += (size_t)n;
        }
    }
    return BE_OK;
}
