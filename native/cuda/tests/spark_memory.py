"""A model or a context that doesn't fit must stop the load, not answer from empty weights."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, shard

STUBS = r"""
// Fail like the device does: an error code, no pointer, and later copies that do nothing.
static size_t room = strtoull(getenv("ROOM"), nullptr, 10);
template<class T> static cudaError_t limited(T** ptr, size_t bytes) {
    if (bytes > room) return cudaErrorMemoryAllocation;
    room -= bytes;
    return allocate(ptr, bytes);
}
#undef cudaMalloc
#undef cudaMemcpy
#undef cudaMemset
#define cudaMalloc limited
#define cudaMemcpy(a,b,n,k) ((a) ? (memcpy(a,b,n), cudaSuccess) : cudaErrorInvalidValue)
#define cudaMemset(a,v,n) ((a) ? (void)memset(a,v,n) : (void)0)
"""

SETUP = r"""
    opts.max_seq_len = atoi(getenv("CONTEXT"));
    opts.kv_mode = atoi(getenv("KV"));
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, 'printf("loaded, %zu left\\n", room);', setup=SETUP, stubs=STUBS)
    cfg, weights = dense(3)
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)

    def run(room, context=317, kv=0):
        env = dict(os.environ, ROOM=str(room), CONTEXT=str(context), KV=str(kv))
        return subprocess.run([tmp / "loader", tmp], env=env, capture_output=True, text=True)

    p = run(1 << 40)
    assert p.returncode == 0, p.stderr
    # Fits, then one weight short, then no room after the first layers.
    size = sum(4 * a * (b[0] if b else 1) for a, *b in weights.values())
    for room in (20000, size // 2, size - 4000):
        p = run(room)
        assert p.returncode == 2 and "not enough memory for model." in p.stderr, (room, p.returncode, p.stdout, p.stderr)
    for kv in range(3):
        context = 1 << 20
        p = run(size + (8 << 20), context, kv)
        assert p.returncode == 2 and f"a context of {context} tokens" in p.stderr, (kv, p.returncode, p.stdout, p.stderr)
