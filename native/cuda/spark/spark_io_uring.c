/*
 * spark_io_uring.c — Persistent Linux io_uring O_DIRECT batch reader with STATX_DIOALIGN probing,
 *                    exact short-read rejection, >1 GiB chunking, and strict IORING_OP_ASYNC_CANCEL
 *                    + full CQE drain on timeout/error (preventing NVMe DMA use-after-free).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include "bloodengine_abi.h"
#include "spark_io_uring.h"

#if defined(__linux__) && defined(__has_include)
#if __has_include(<liburing.h>)
#define BE_HAS_LIBURING 1
#include <liburing.h>
#endif
#endif

#define BE_MAX_SINGLE_IO_CHUNK (1ULL << 30) /* 1 GiB cap so unsigned read len never truncates */

struct be_dio_ring {
#if defined(BE_HAS_LIBURING)
    struct io_uring ring;
    uint32_t qd;
    int initialized;
    int buffers_registered;
    struct iovec *reg_bufs;
    uint32_t reg_buf_count;
#else
    uint32_t qd;
#endif
};

uint32_t be_spark_dio_query_align(int fd) {
#if defined(__linux__) && defined(STATX_DIOALIGN)
    if (fd >= 0) {
        struct statx stx;
        memset(&stx, 0, sizeof(stx));
        if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
            (stx.stx_mask & STATX_DIOALIGN) != 0 &&
            stx.stx_dio_offset_align > 0 && stx.stx_dio_mem_align > 0) {
            uint32_t a = stx.stx_dio_offset_align;
            if (stx.stx_dio_mem_align > a) a = stx.stx_dio_mem_align;
            if ((a & (a - 1u)) == 0u && a >= 512u && a <= 65536u) return a;
        }
    }
#else
    (void)fd;
#endif
    return BE_SPARK_DIO_ALIGN;
}

int32_t be_spark_dio_open_readonly(const char *path, int *out_fd) {
    if (!path || !out_fd) return BE_ERR_INVALID_ARG;
    int flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    flags |= O_DIRECT;
#endif
    int fd = open(path, flags);
#if defined(__linux__) && defined(O_DIRECT)
    if (fd < 0 && (errno == EINVAL || errno == EPERM)) {
        fd = open(path, O_RDONLY);
    }
#endif
    if (fd < 0) return BE_ERR_IO_FAILED;
#if defined(__APPLE__) && defined(F_NOCACHE)
    (void)fcntl(fd, F_NOCACHE, 1);
    (void)fcntl(fd, F_RDAHEAD, 0);
#endif
    *out_fd = fd;
    return BE_OK;
}

void be_spark_dio_close(int fd) {
    if (fd >= 0) close(fd);
}

#if defined(BE_HAS_LIBURING)
static int be_uring_find_fixed_buf(
    const be_dio_ring_t *r, const void *ptr, size_t len, uint32_t *out_idx)
{
    if (!r || !r->buffers_registered || !r->reg_bufs || !ptr || len == 0) return 0;
    const uintptr_t p0 = (uintptr_t)ptr;
    if (p0 > UINTPTR_MAX - len) return 0;
    const uintptr_t p1 = p0 + len;
    for (uint32_t i = 0; i < r->reg_buf_count; ++i) {
        const uintptr_t b0 = (uintptr_t)r->reg_bufs[i].iov_base;
        const size_t blen = r->reg_bufs[i].iov_len;
        if (blen == 0 || b0 > UINTPTR_MAX - blen) continue;
        if (p0 >= b0 && p1 <= b0 + blen) {
            *out_idx = i;
            return 1;
        }
    }
    return 0;
}

static void be_uring_teardown_sync(be_dio_ring_t *r) {
    if (!r) return;
    if (r->initialized) {
        /* io_uring_queue_exit closes the ring fd, synchronously cancelling and draining all
         * kernel-owned DMA requests before returning so caller buffers are never touched again. */
        io_uring_queue_exit(&r->ring);
        r->initialized = 0;
        r->buffers_registered = 0;
    }
    free(r->reg_bufs);
    r->reg_bufs = NULL;
    r->reg_buf_count = 0;
}

/* Cancel every in-flight SQE and drain all remaining CQEs before returning to caller.
 * Tracks exact newly-submitted SQEs (including any unsubmitted partial-batch SQEs + cancel SQE)
 * and synchronously tears down the ring on unrecoverable non-EINTR errors so NVMe DMA can never
 * outlive the call and write into freed caller buffers. */
static void be_uring_cancel_and_drain(be_dio_ring_t *r, size_t remaining_inflight) {
    if (!r || !r->initialized) return;
    struct io_uring *ring = &r->ring;
    const unsigned pending_sq = io_uring_sq_ready(ring);
    if (remaining_inflight == 0 && pending_sq == 0) return;

    struct io_uring_sqe *csqe = io_uring_get_sqe(ring);
    if (!csqe) {
        /* SQ full: submit what is queued and reap one CQE to make room for async cancel */
        int flush_rc = 0;
        do { flush_rc = io_uring_submit(ring); } while (flush_rc == -EINTR || flush_rc == -EAGAIN || flush_rc == -EBUSY);
        if (flush_rc > 0) remaining_inflight += (size_t)flush_rc;
        else if (flush_rc < 0) { be_uring_teardown_sync(r); return; }
        csqe = io_uring_get_sqe(ring);
    }
    if (csqe) {
        /* Reads carry their index as user data. ANY cancels them all, not only number 0. */
        io_uring_prep_cancel(csqe, 0, IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL);
        io_uring_sqe_set_data64(csqe, UINT64_MAX);
    }
    int sret = 0;
    do {
        sret = io_uring_submit(ring);
    } while (sret == -EINTR || sret == -EAGAIN || sret == -EBUSY);
    if (sret < 0) {
        be_uring_teardown_sync(r);
        return;
    }
    size_t need = remaining_inflight + (size_t)sret;
    while (need > 0) {
        struct io_uring_cqe *cqe = NULL;
        int wret = io_uring_wait_cqe(ring, &cqe);
        if (wret == -EINTR || wret == -EAGAIN || wret == -EBUSY || wret == -ETIME) continue;
        if (wret != 0 || !cqe) {
            /* Fatal ring error while DMA is still in flight: tear down ring synchronously
             * instead of returning early with caller-buffer DMA use-after-free. */
            be_uring_teardown_sync(r);
            return;
        }
        io_uring_cqe_seen(ring, cqe);
        need--;
    }
}
#endif

int32_t be_spark_dio_ring_init(uint32_t queue_depth, be_dio_ring_t **out_ring) {
    if (!out_ring) return BE_ERR_INVALID_ARG;
    *out_ring = NULL;
    uint32_t qd = queue_depth ? queue_depth : 64u;
    if (qd < 4u) qd = 4u;
    if (qd > 256u) qd = 256u;

    be_dio_ring_t *r = (be_dio_ring_t *)calloc(1, sizeof(*r));
    if (!r) return BE_ERR_ALLOC_FAILED;
    r->qd = qd;

#if defined(BE_HAS_LIBURING)
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
#ifdef IORING_SETUP_COOP_TASKRUN
    params.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
    if (io_uring_queue_init_params(qd, &r->ring, &params) == 0) {
        r->initialized = 1;
    }
#endif
    *out_ring = r;
    return BE_OK;
}

int32_t be_spark_dio_ring_register_buffers(
    be_dio_ring_t *ring, void *const *bufs, const size_t *lens, uint32_t count)
{
    if (!ring || !bufs || !lens || count == 0) return BE_ERR_INVALID_ARG;
#if defined(BE_HAS_LIBURING)
    if (!ring->initialized) return BE_OK;
    if (ring->buffers_registered) {
        (void)io_uring_unregister_buffers(&ring->ring);
        ring->buffers_registered = 0;
    }
    free(ring->reg_bufs);
    ring->reg_bufs = NULL;
    ring->reg_buf_count = 0;
    struct iovec *iovs = (struct iovec *)calloc(count, sizeof(struct iovec));
    if (!iovs) return BE_ERR_ALLOC_FAILED;
    for (uint32_t i = 0; i < count; ++i) {
        iovs[i].iov_base = bufs[i];
        iovs[i].iov_len = lens[i];
    }
    int rc = io_uring_register_buffers(&ring->ring, iovs, count);
    if (rc == 0) {
        ring->buffers_registered = 1;
        ring->reg_bufs = iovs;
        ring->reg_buf_count = count;
    } else {
        free(iovs);
    }
    return (rc == 0) ? BE_OK : BE_ERR_IO_FAILED;
#else
    (void)ring; (void)bufs; (void)lens; (void)count;
    return BE_OK;
#endif
}

void be_spark_dio_ring_destroy(be_dio_ring_t *ring) {
    if (!ring) return;
#if defined(BE_HAS_LIBURING)
    if (ring->initialized) {
        if (ring->buffers_registered) {
            (void)io_uring_unregister_buffers(&ring->ring);
            ring->buffers_registered = 0;
        }
        io_uring_queue_exit(&ring->ring);
        ring->initialized = 0;
    }
    free(ring->reg_bufs);
    ring->reg_bufs = NULL;
    ring->reg_buf_count = 0;
#endif
    free(ring);
}

static int32_t be_dio_pread_fallback(const be_dio_req_t *reqs, size_t count) {
    for (size_t i = 0; i < count; i++) {
        const be_dio_req_t *r = &reqs[i];
        size_t done = 0;
        while (done < r->byte_len) {
            size_t want = r->byte_len - done;
            if (want > BE_MAX_SINGLE_IO_CHUNK) want = (size_t)BE_MAX_SINGLE_IO_CHUNK;
            ssize_t n = pread(r->fd, (uint8_t *)r->dst_aligned + done, want, (off_t)(r->file_offset + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                return BE_ERR_IO_FAILED;
            }
            if (n == 0) return BE_ERR_IO_FAILED; /* unexpected EOF / short read */
            done += (size_t)n;
        }
    }
    return BE_OK;
}

int32_t be_spark_dio_ring_pread_batch(be_dio_ring_t *ring, const be_dio_req_t *reqs, size_t count) {
    if (!reqs || count == 0) return BE_ERR_INVALID_ARG;
    int last_fd = -1;
    uint32_t last_align = BE_SPARK_DIO_ALIGN;
    for (size_t i = 0; i < count; i++) {
        if (reqs[i].fd < 0 || !reqs[i].dst_aligned || reqs[i].byte_len == 0) return BE_ERR_INVALID_ARG;
        if (reqs[i].fd != last_fd) {
            last_fd = reqs[i].fd;
            last_align = be_spark_dio_query_align(last_fd);
            if (last_align == 0u) last_align = BE_SPARK_DIO_ALIGN;
        }
        const size_t align_mask = (size_t)last_align - 1u;
        if ((reqs[i].file_offset & (uint64_t)align_mask) != 0 ||
            (reqs[i].byte_len & align_mask) != 0 ||
            (((uintptr_t)reqs[i].dst_aligned) & (uintptr_t)align_mask) != 0) {
            return BE_ERR_INVALID_ARG;
        }
    }

#if defined(BE_HAS_LIBURING)
    if (ring && ring->initialized) {
        /* Expand any >1 GiB request into safe <=1 GiB segments so unsigned io_uring len never wraps. */
        size_t seg_cap = count;
        for (size_t i = 0; i < count; ++i) {
            if (reqs[i].byte_len > BE_MAX_SINGLE_IO_CHUNK) {
                seg_cap += (reqs[i].byte_len - 1u) / BE_MAX_SINGLE_IO_CHUNK;
            }
        }
        be_dio_req_t stack_segs[64];
        be_dio_req_t *segs = (seg_cap <= 64u)
            ? stack_segs
            : (be_dio_req_t *)malloc(seg_cap * sizeof(be_dio_req_t));
        if (!segs) return BE_ERR_ALLOC_FAILED;
        size_t n_segs = 0;
        for (size_t i = 0; i < count; ++i) {
            size_t off = 0;
            while (off < reqs[i].byte_len) {
                size_t len = reqs[i].byte_len - off;
                if (len > BE_MAX_SINGLE_IO_CHUNK) len = (size_t)BE_MAX_SINGLE_IO_CHUNK;
                segs[n_segs].fd = reqs[i].fd;
                segs[n_segs].file_offset = reqs[i].file_offset + off;
                segs[n_segs].dst_aligned = (uint8_t *)reqs[i].dst_aligned + off;
                segs[n_segs].byte_len = len;
                n_segs++;
                off += len;
            }
        }

        size_t submitted = 0;
        int32_t status = BE_OK;
        struct __kernel_timespec ts;
        ts.tv_sec = BE_SPARK_IO_TIMEOUT_MS / 1000;
        ts.tv_nsec = (BE_SPARK_IO_TIMEOUT_MS % 1000) * 1000000L;

        while (submitted < n_segs && status == BE_OK) {
            size_t chunk = n_segs - submitted;
            if (chunk > ring->qd) chunk = ring->qd;
            size_t queued = 0;
            for (size_t i = 0; i < chunk; i++) {
                const be_dio_req_t *r = &segs[submitted + i];
                struct io_uring_sqe *sqe = io_uring_get_sqe(&ring->ring);
                if (!sqe) break;
                uint32_t buf_idx = 0;
                if (be_uring_find_fixed_buf(ring, r->dst_aligned, r->byte_len, &buf_idx)) {
                    io_uring_prep_read_fixed(sqe, r->fd, r->dst_aligned, (unsigned)r->byte_len, r->file_offset, (int)buf_idx);
                } else {
                    io_uring_prep_read(sqe, r->fd, r->dst_aligned, (unsigned)r->byte_len, r->file_offset);
                }
                io_uring_sqe_set_data64(sqe, (uint64_t)(submitted + i));
                queued++;
            }
            if (queued == 0) { status = BE_ERR_IO_FAILED; break; }

            /* Submit all queued SQEs cleanly even on partial submit returns! */
            size_t inflight = 0;
            while (inflight < queued) {
                int sret = io_uring_submit(&ring->ring);
                if (sret == -EINTR || sret == -EAGAIN || sret == -EBUSY) continue;
                if (sret <= 0) {
                    be_uring_cancel_and_drain(ring, inflight);
                    status = BE_ERR_IO_FAILED;
                    break;
                }
                inflight += (size_t)sret;
            }
            if (status != BE_OK) break;

            size_t completed = 0;
            while (completed < inflight) {
                struct io_uring_cqe *cqe = NULL;
                int wret = io_uring_wait_cqe_timeout(&ring->ring, &cqe, &ts);
                if (wret == -EINTR) continue;
                if (wret != 0 || !cqe) {
                    if (cqe) { io_uring_cqe_seen(&ring->ring, cqe); completed++; }
                    be_uring_cancel_and_drain(ring, inflight - completed);
                    status = BE_ERR_IO_FAILED;
                    break;
                }
                uint64_t idx = io_uring_cqe_get_data64(cqe);
                int res = cqe->res;
                io_uring_cqe_seen(&ring->ring, cqe);
                completed++;
                /* Strict exact-length check: reject short reads & negative errnos! */
                if (idx >= n_segs || res < 0 || (size_t)res != segs[idx].byte_len) {
                    be_uring_cancel_and_drain(ring, inflight - completed);
                    status = BE_ERR_IO_FAILED;
                    break;
                }
            }
            submitted += inflight;
        }
        if (segs != stack_segs) free(segs);
        return status;
    }
#else
    (void)ring;
#endif
    return be_dio_pread_fallback(reqs, count);
}

int32_t be_spark_dio_pread_batch(const be_dio_req_t *reqs, size_t count) {
    if (!reqs || count == 0) return BE_ERR_INVALID_ARG;
    be_dio_ring_t *ring = NULL;
    uint32_t qd = (count < 64u) ? (uint32_t)count : 64u;
    if (be_spark_dio_ring_init(qd, &ring) == BE_OK && ring) {
        int32_t rc = be_spark_dio_ring_pread_batch(ring, reqs, count);
        be_spark_dio_ring_destroy(ring);
        return rc;
    }
    return be_dio_pread_fallback(reqs, count);
}
