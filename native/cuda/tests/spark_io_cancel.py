"""Run the batch reader on a real io_uring with a read that never ends and with failing submits."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"
source = r'''
#include "spark_io_uring.h"
#undef BE_SPARK_IO_TIMEOUT_MS
#define BE_SPARK_IO_TIMEOUT_MS 200u
#include <liburing.h>
static int failures;
static int scripted_submit(struct io_uring* ring) { return failures && failures-- ? -ENOMEM : io_uring_submit(ring); }
#define io_uring_submit scripted_submit
#include "spark_io_uring.c"
#include <assert.h>
#include <stdio.h>
int main(int argc, char** argv) {
    enum { SIZE = 4096 };
    uint8_t* buf = aligned_alloc(SIZE, 4 * SIZE);
    int file = open(argv[1], O_RDONLY), ends[2];
    assert(argc == 2 && file >= 0 && !pipe(ends));
    be_dio_req_t good[2], stuck[2];
    for (int i = 0; i < 2; ++i) {
        good[i] = (be_dio_req_t){.fd = file, .file_offset = 0, .dst_aligned = buf + i * SIZE, .byte_len = SIZE};
        stuck[i] = good[i];
    }
    stuck[1].fd = ends[0];
    be_dio_ring_t* ring;
    assert(!be_spark_dio_ring_init(4, &ring));
    if (!ring->initialized) return 77;

    // Nothing is ever written to the pipe, so only a cancel ends this read. The ring stays usable.
    alarm(10);
    assert(be_spark_dio_ring_pread_batch(ring, stuck, 2) == BE_ERR_IO_FAILED && ring->initialized);
    assert(!be_spark_dio_ring_pread_batch(ring, good, 2) && buf[0] == 7 && buf[SIZE] == 7);

    // Reads the kernel refused must not run with the next batch, their buffers may be gone by then.
    memset(buf, 0, 4 * SIZE);
    failures = 2;
    assert(be_spark_dio_ring_pread_batch(ring, good, 2) == BE_ERR_IO_FAILED);
    memset(buf, 0, 4 * SIZE);
    be_dio_req_t next = good[0];
    next.dst_aligned = buf + 3 * SIZE;
    failures = 0;
    assert(!be_spark_dio_ring_pread_batch(ring, &next, 1) && buf[3 * SIZE] == 7);
    assert(!buf[0] && !buf[SIZE]);
    be_spark_dio_ring_destroy(ring);
}
'''
with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "file").write_bytes(bytes([7]) * 4096)
    (tmp / "ring.c").write_text(source)
    probe = subprocess.run(["cc", "-E", "-x", "c", "-"], input="#include <liburing.h>\n", text=True, capture_output=True)
    if probe.returncode:
        print("skipped: liburing is not installed")
    else:
        common = spark.parents[1] / "common"
        subprocess.run(["cc", "-std=gnu11", "-Wall", "-Werror", f"-I{spark}", f"-I{common}", f"-I{spark.parents[1] / 'include'}",
                        tmp / "ring.c", "-luring", "-o", tmp / "ring"], check=True)
        code = subprocess.run([tmp / "ring", tmp / "file"]).returncode
        assert code in (0, 77), code
        if code:
            print("skipped: this kernel gives no io_uring")
