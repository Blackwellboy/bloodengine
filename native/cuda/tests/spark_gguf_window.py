"""Exercise Spark's GGUF layer selection on the CPU with tiny F32 checkpoints."""
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

from host_loader import build_loader, gguf, load


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, """
    for (const auto& layer : e->layers) printf(" %u", layer.is_sliding ? layer.window : 0u);
    """)
    path = tmp / "test.gguf"

    def check(arch, window, expected, pattern=None):
        fields = {}
        if window is not None:
            fields[arch + ".attention.sliding_window"] = (window if isinstance(window, bytes)
                                                         else pack("<II", 4, window))
        if pattern is not None:
            fields[arch + ".attention.sliding_window_pattern"] = pattern
        gguf(path, arch, **fields)
        for result in load(tmp, path):
            actual = list(map(int, result.stdout.split()))
            assert actual == expected, (arch, window, actual, expected)

    check("gemma2", 137, [137, 0, 137, 0, 137, 0, 137])
    check("gemma3", 317, [317] * 5 + [0, 317])
    check("gemma3", 0, [0] * 7)
    check("gemma2", None, [0] * 7)
    check("mistral", 5, [5] * 7)
    check("llama", None, [0] * 7)
    check("llama", 5, [0] * 7)
    check("gemma2", pack("<IQ", 10, 2**32 + 5), [0] * 7)
    check("gemma3", pack("<IB", 7, 1), [0] * 7)
    check("qwen2", 137, [0] * 7)
    check("gemma3", 5, [5] * 5 + [0, 5], pack("<II", 4, 6))
    check("gemma3", 5, [0] * 7, pack("<II", 4, 3))
    check("gemma2", 5, [0] * 7, pack("<IIQ7B", 9, 7, 7, 0, 1, 0, 1, 0, 1, 0))
