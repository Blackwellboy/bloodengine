"""The checksum of a saved prompt must notice any change, and must not depend on how it is cut."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SOURCE = r"""
#include <assert.h>
#include <stdio.h>
#include "be_ssd_cache.h"
typedef struct { uint64_t lo, hi; } sum_t;
static sum_t sum(const uint8_t* p, size_t n) { sum_t s; be_ssd_sum_128(p, n, &s.lo, &s.hi); return s; }
static void differ(sum_t a, sum_t b) { assert(a.lo != b.lo && a.hi != b.hi); }

static void flip(const char* path, long at) {
    FILE* f = fopen(path, "r+b");
    assert(f && fseek(f, at, SEEK_SET) == 0);
    const int old = fgetc(f);
    assert(fseek(f, at, SEEK_SET) == 0 && fputc(old ^ 1, f) != EOF && fclose(f) == 0);
}

int main(int argc, char** argv) {
    static uint8_t in[70000], copy[70000];
    uint64_t x = 1;
    for (size_t i = 0; i < sizeof(in); ++i) { x = x * 6364136223846793005ULL + 1442695040888963407ULL; in[i] = (uint8_t)(x >> 56); }
    static const size_t sizes[] = {1, 7, 8, 63, 64, 65, 200, 4096};
    for (size_t k = 0; k < sizeof(sizes) / sizeof(*sizes); ++k) {
        const size_t n = sizes[k];
        uint8_t* p = (uint8_t*)malloc(n + 1); /* exact, so the sanitizer sees a read past the end */
        memcpy(p, in, n);
        const sum_t s = sum(p, n);
        assert(s.lo != s.hi);
        for (size_t bit = 0; bit < n * 8; ++bit) {
            p[bit / 8] ^= (uint8_t)(1u << (bit % 8));
            differ(s, sum(p, n));
            p[bit / 8] ^= (uint8_t)(1u << (bit % 8));
        }
        p[n] = 0;
        differ(s, sum(p, n + 1)); /* one more zero byte */
        free(p);
    }
    memcpy(copy, in, 4096); /* two words swapped, in one lane and across lanes */
    memcpy(copy, in + 64, 8); memcpy(copy + 64, in, 8);
    differ(sum(in, 4096), sum(copy, 4096));
    memcpy(copy, in, 4096);
    memcpy(copy, in + 8, 8); memcpy(copy + 8, in, 8);
    differ(sum(in, 4096), sum(copy, 4096));
    memset(copy, 0, 4096); /* zeros of different length */
    differ(sum(copy, 4096), sum(copy, 4032));

    /* The same sum however the payload is cut. */
    static const size_t cuts[] = {1, 7, 63, 64, 65, 127, 1000};
    for (size_t k = 0; k < sizeof(cuts) / sizeof(*cuts); ++k) for (size_t n = 69990; n <= sizeof(in); n += 5) {
        be_ssd_sum_state_t st;
        sum_t s;
        be_ssd_sum_128_init(&st, n);
        for (size_t at = 0, step; at < n; at += step) {
            step = cuts[(k + at) % 7];
            if (step > n - at) step = n - at;
            be_ssd_sum_128_update(&st, in + at, step);
            be_ssd_sum_128_update(&st, in, 0);
        }
        be_ssd_sum_128_final(&st, &s.lo, &s.hi);
        assert(s.lo == sum(in, n).lo && s.hi == sum(in, n).hi);
    }

    static be_ssd_cache_t c;
    size_t bytes; uint32_t tokens;
    char path[608];
    assert(argc == 2 && be_ssd_cache_init(&c, argv[1], 0, 8, 0) == 0);
    /* Saved in odd pieces, loaded in others, also across the 4 MiB window. */
    const size_t big = BE_SSD_IO_CHUNK + 12345u;
    uint8_t* a = (uint8_t*)malloc(big), *b = (uint8_t*)malloc(big);
    for (size_t i = 0; i < big; ++i) a[i] = (uint8_t)(in[i % sizeof(in)] + (i >> 16));
    const be_ssd_iov_t out[] = {{a, 13}, {a + 13, 100000}, {a + 100013, big - 100013}};
    const be_ssd_iov_t back[] = {{b, 4000001}, {b + 4000001, big - 4000001}};
    assert(be_ssd_cache_put_iov(&c, 1, 0, 5, 0, 0, 0, out, 3, 0) == 0);
    assert(be_ssd_cache_get_iov(&c, 1, 0, 0, 0, 5, back, 2, &bytes, &tokens) == 0 && bytes == big && tokens == 5 && !memcmp(a, b, big));
    be_ssd_slot_path(&c, c.head, path, sizeof(path));
    flip(path, 4200000); /* one byte changed on disk */
    assert(be_ssd_cache_get_iov(&c, 1, 0, 0, 0, 5, back, 2, &bytes, &tokens) == -4);

    memset(b, 0, big);
    assert(be_ssd_block_put_iov(&c, 7, 9, out, 3) == 0 && be_ssd_block_get_iov(&c, 7, 9, back, 2) == 0 && !memcmp(a, b, big));
    be_ssd_block_path(&c, 7, path, sizeof(path));
    flip(path, 4); /* now it has the version of an older build: refused, and replaced by the next save */
    assert(be_ssd_block_get_iov(&c, 7, 9, back, 2) == -4);
    assert(be_ssd_block_put_iov(&c, 7, 9, out, 3) == 0 && be_ssd_block_get_iov(&c, 7, 9, back, 2) == 0 && c.block_writes == 2);
    assert(be_ssd_block_put_iov(&c, 7, 9, out, 3) == 0 && c.block_writes == 2);
    /* A block that was cut short, in its header or later, is not complete: the next save replaces it. Compressed ones too. */
    for (size_t i = 0; i + 1 < big; i += 2) { a[i + 1] = (uint8_t)(0x3e | (a[i + 1] & 1)); } /* numbers of similar size, which pack well */
    static const long cuts_at[] = {24, 4096, 1100000, -1}; /* -1: only the last page is missing */
    uint64_t writes = c.block_writes;
    for (uint32_t flags = 0; flags <= BE_SSD_FLAG_EXPSPLIT_F16; ++flags) {
        const uint64_t id = 20 + flags;
        struct stat st;
        be_ssd_block_path(&c, id, path, sizeof(path));
        assert(be_ssd_block_put_iov_flags(&c, id, 9, out, 3, flags) == 0 && c.block_writes == ++writes && stat(path, &st) == 0);
        const long full = (long)st.st_size;
        assert(!flags || full < (long)big);
        assert(be_ssd_block_put_iov_flags(&c, id, 9, out, 3, flags) == 0 && c.block_writes == writes);
        for (size_t k = 0; k < sizeof(cuts_at) / sizeof(*cuts_at); ++k) {
            memset(b, 0, big);
            assert(truncate(path, cuts_at[k] < 0 ? full - 4096 : cuts_at[k]) == 0);
            assert(be_ssd_block_get_iov(&c, id, 9, back, 2) != 0);
            assert(be_ssd_block_put_iov_flags(&c, id, 9, out, 3, flags) == 0 && c.block_writes == ++writes);
            assert(be_ssd_block_get_iov(&c, id, 9, back, 2) == 0 && !memcmp(a, b, big));
        }
    }
    free(a); free(b);
    be_ssd_cache_free(&c);
}
"""

include = Path(__file__).resolve().parents[2] / "include"
with TemporaryDirectory() as d:
    for compiler, end in (("cc", "c"), ("c++", "cpp")):
        src = Path(d) / f"sum.{end}"
        src.write_text(SOURCE)
        pool = Path(d) / end
        pool.mkdir()
        subprocess.run([compiler, "-D_GNU_SOURCE", "-g", "-O1", "-Wall", "-Wno-unused-function", "-fsanitize=address,undefined",
                        "-fno-sanitize-recover=all", f"-I{include}", str(src), "-o", str(Path(d) / "sum")], check=True)
        subprocess.run([str(Path(d) / "sum"), str(pool)], check=True, env={"ASAN_OPTIONS": "detect_leaks=0"})
print("saved prompts: checksum right, also in pieces")
