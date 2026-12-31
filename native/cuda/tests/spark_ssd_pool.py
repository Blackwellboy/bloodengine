"""An older manifest beside a newer, longer slot file must miss instead of reading past the buffer."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SOURCE = r"""
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "be_ssd_cache.h"
static char in[60000], out[60000];
static int get(const char* dir, size_t want) {
    static be_ssd_cache_t c;
    size_t bytes = 0;
    uint32_t tokens = 0;
    memset(&c, 0, sizeof(c));
    memset(out, 0, sizeof(out));
    assert(be_ssd_cache_init(&c, dir, 0, 8, 0) == 0);
    int rc = be_ssd_cache_get(&c, 7, out, sizeof(out), &bytes, &tokens);
    if (rc == 0) assert(bytes == want && tokens == 1 && !memcmp(in, out, want));
    return rc;
}
int main(int argc, char** argv) {
    static be_ssd_cache_t c;
    memset(in, 71, sizeof(in));
    if (argc == 4) {
        assert(be_ssd_cache_init(&c, argv[1], 0, 8, 0) == 0);
        assert(be_ssd_cache_put(&c, 7, 0, 1, in, atoi(argv[3]), 0) == 0);
        return 0;
    }
    printf("%d\n", get(argv[1], atoi(argv[2])));
}
"""

root = Path(__file__).resolve().parents[3]
for include in (root / "native/include", root / "pkg/metal/native"):
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "pool.c").write_text(SOURCE)
        subprocess.run(["cc", "-D_GNU_SOURCE", "-g", "-fsanitize=address", "-I" + str(include),
                        tmp / "pool.c", "-o", tmp / "pool"], check=True)

        def run(*args):
            p = subprocess.run([tmp / "pool", *map(str, args)], capture_output=True, text=True,
                               env={"ASAN_OPTIONS": "detect_leaks=0"})
            assert p.returncode == 0, p.stderr
            return p.stdout.strip()

        for first, second in ((100, 60000), (60000, 100), (100, 200)):
            pool = tmp / f"{first}-{second}"
            pool.mkdir()
            run(pool, "put", first)
            assert run(pool, first) == "0"
            old = (pool / "manifest.bin").read_bytes()
            run(pool, "put", second)
            assert run(pool, second) == "0"
            # Power loss after the slot file was written and before its new manifest.
            (pool / "manifest.bin").write_bytes(old)
            assert run(pool, first) != "0"
            run(pool, "put", second)
            assert run(pool, second) == "0"
