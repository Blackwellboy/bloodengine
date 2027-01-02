"""Without a named context the engine picks one: 32,768 tokens, less if the model or the free memory holds less."""
import json
import os
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, gguf, shard

STUBS = r"""
static FILE* meminfo(const char* path, const char* mode) {
    if (strcmp(path, "/proc/meminfo")) return (fopen)(path, mode);
    FILE* f = tmpfile();
    fprintf(f, "MemFree: 1 kB\nMemAvailable: %s kB\n", getenv("FREE_KB"));
    rewind(f);
    return f;
}
#define fopen(path, mode) meminfo(path, mode)
#undef cudaDeviceGetAttribute
#undef cudaMemGetInfo
#define cudaDeviceGetAttribute(v, a, d) (*(v) = atoi(getenv("SPARK")), cudaSuccess)
#define cudaMemGetInfo(f, t) (*(f) = strtoull(getenv("CARD"), nullptr, 10), *(t) = *(f), cudaSuccess)
"""
SETUP = r"""
    opts.max_seq_len = atoi(getenv("CONTEXT"));
    opts.max_batch_size = 16;
    opts.kv_mode = atoi(getenv("KV"));
"""
CHECK = r"""
    size_t cache = 0;
    for (const auto& L : e->layers) cache += L.kv_layer_bytes;
    printf("%u %zu\n", be_engine_context_tokens(e), cache);
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, setup=SETUP, stubs=STUBS)

    def context(path, named=0, free=1 << 40, kv=0, card=None):
        env = dict(os.environ, CONTEXT=str(named), FREE_KB=str(free >> 10), KV=str(kv),
                   SPARK=str(int(card is None)), CARD=str(card or 0), BE_FAST_PAGES="0")
        p = subprocess.run([tmp / "loader", path], env=env, capture_output=True, text=True)
        assert p.returncode == 0, (p.returncode, p.stderr)
        tokens, cache = map(int, p.stdout.split())
        return tokens, cache

    for trained, want in ((None, 32768), (131072, 32768), (4096, 4096), (1024, 1024)):
        path = tmp / f"st{trained}"
        path.mkdir()
        cfg, weights = dense(3)
        if trained:
            cfg["max_position_embeddings"] = trained
        (path / "config.json").write_text(json.dumps(cfg))
        shard(path / "model.safetensors", weights)
        assert context(path)[0] == want, trained
        assert context(path, named=8192)[0] == 8192, trained

    for trained, want in ((None, 32768), (4096, 4096)):
        path = tmp / f"{trained}.gguf"
        gguf(path, "llama", layers=1, **({"llama.context_length": pack("<II", 4, trained)} if trained else {}))
        assert context(path)[0] == want, trained

    path = tmp / "stNone"
    for kv in range(3):
        full = context(path, kv=kv)[1]
        # Exactly enough, then one kB less, a fourth of it, and next to nothing.
        assert context(path, free=2 * full, kv=kv)[0] == 32768
        tokens, cache = context(path, free=2 * full - 1024, kv=kv)
        assert tokens == 32768 - 256 and cache <= full, (kv, tokens)
        tokens, cache = context(path, free=full // 2, kv=kv)
        assert tokens == 8192 and cache == full // 4, (kv, tokens)
        assert context(path, free=1 << 20, kv=kv)[0] == 2048
        # A named context stays, and so does the automatic one when the free memory is unknown.
        assert context(path, named=32768, free=1 << 20, kv=kv)[0] == 32768
        assert context(path, free=0, kv=kv)[0] == 32768
        # On a PC the card's memory counts, not the machine's.
        assert context(path, card=full // 2, kv=kv)[0] == 8192
