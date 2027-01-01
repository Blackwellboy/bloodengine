"""Run python3 metal_nax_unpack.py: the 4-bit and 6-bit unpack macros for every value in every byte (needs only g++, no Mac)."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

source = (Path(__file__).resolve().parents[1] / "metal_nax_int8.h").read_text()
body = source[source.index("inline void nax_unpack32_to_int8("):]
macros = [re.search(rf"^\s*(#define {name}\(.*)$", body, re.M)[1] for name in ("NX_U4_LO", "NX_U4_HI", "NX_U6_P")]
MAIN = "#include <cstdint>\n#include <cstdio>\n#include <initializer_list>\ntypedef uint32_t uint;\n" + "\n".join(macros) + r"""
static int bad;
static void check(const char* name, uint packed, uint byte, int want) {
    int got = int8_t(packed >> (8u * byte));
    if (got != want && bad++ < 8) printf("%s byte %u: got %d, want %d\n", name, byte, got, want);
}
int main() {
    for (uint other : {0u, 0xFFFFFFFFu}) for (uint byte = 0; byte < 4; ++byte) {
        for (uint v = 0; v < 16; ++v) for (uint half = 0; half < 2; ++half) {
            uint sh = 4u * byte + 16u * half, u = (other & ~(15u << sh)) | (v << sh);
            check(half ? "4-bit high" : "4-bit low", half ? NX_U4_HI(u) : NX_U4_LO(u), byte, int(v) - 8);
        }
        for (uint v = 0; v < 64; ++v) {
            uint sh = 6u * byte, u = ((other & ~(63u << sh)) | (v << sh)) & 0xFFFFFFu;
            check("6-bit", NX_U6_P(u), byte, int(v) - 32);
        }
    }
    printf("%d wrong\n", bad);
    return bad != 0;
}
"""
with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "main.cpp").write_text(MAIN)
    subprocess.run(["g++", "-std=c++17", "-w", tmp / "main.cpp", "-o", tmp / "main"], check=True)
    raise SystemExit(subprocess.run([tmp / "main"]).returncode)
