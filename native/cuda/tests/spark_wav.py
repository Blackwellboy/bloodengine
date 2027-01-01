"""Run python3 spark_wav.py to check which WAV headers the audio loader takes (needs only g++)."""
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory

COMMON = Path(__file__).resolve().parents[2] / "common"
MAIN = r"""
#include "be_parakeet_common.h"
int main(int, char** argv) {
    BeWavAudio a;
    if (!be_load_wav_16k(argv[1], a)) return 1;
    for (float v : a.pcm) printf("%g ", v);
}
"""
GUID_TAIL = bytes.fromhex("000000001000800000aa00389b71")


def wav(tag, bits, data, sub=None, fmt_size=None):
    fmt = pack("<HHIIHH", tag, 1, 16000, 16000 * bits // 8, bits // 8, bits)
    if sub is not None:
        fmt += pack("<HHI", 22, bits, 4) + pack("<H", sub) + GUID_TAIL
    fmt = fmt[:fmt_size]
    body = b"WAVEfmt " + pack("<I", len(fmt)) + fmt + b"data" + pack("<I", len(data)) + data
    return b"RIFF" + pack("<I", len(body)) + body


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "main.cpp").write_text(MAIN)
    subprocess.run(["g++", "-std=c++17", "-fsanitize=address,undefined", "-I", COMMON, tmp / "main.cpp", "-o", tmp / "main"], check=True)

    def read(blob):
        (tmp / "a.wav").write_bytes(blob)
        run = subprocess.run([tmp / "main", tmp / "a.wav"], capture_output=True, text=True)
        assert run.returncode in (0, 1), run.stderr
        return None if run.returncode else [float(v) for v in run.stdout.split()]

    want = [0.5, -0.25, 0.0, 0.125]
    pcm = pack("<4h", *(int(v * 32768) for v in want))
    flt = pack("<4f", *want)
    assert read(wav(1, 16, pcm)) == want
    assert read(wav(3, 32, flt)) == want
    assert read(wav(0xFFFE, 16, pcm, sub=1)) == want
    assert read(wav(0xFFFE, 32, flt, sub=3)) == want
    # Still refused: other codecs, integer samples of other widths, and an extensible header cut short.
    assert read(wav(0xFFFE, 16, pcm, sub=6)) is None
    assert read(wav(0xFFFE, 32, flt, sub=1)) is None
    assert read(wav(0xFFFE, 16, pcm, sub=1, fmt_size=24)) is None
print("WAV headers: ok")
