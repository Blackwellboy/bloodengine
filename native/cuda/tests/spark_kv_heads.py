"""Check on the CPU that heads whose width isn't a multiple of 32 get a cache that holds all their values."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard

CHECK = r"""
    const auto& L = e->layers[0];
    const size_t values = size_t(e->opts.max_batch_size) * e->opts.max_seq_len * e->kv_heads_loc * e->info.head_dim;
    const bool whole = e->info.head_dim % 32 == 0;
    assert(e->opts.kv_mode == (whole ? opts.kv_mode : BE_KV_BF16));
    assert(L.d_k_cache && L.d_v_cache && (!whole || opts.kv_mode == BE_KV_BF16 || (L.d_k_scale && L.d_v_scale)));
    if (e->opts.kv_mode == BE_KV_BF16) assert(L.kv_layer_bytes == 4 * values);
"""

for mode in ("BE_KV_FP8_DEFAULT", "BE_KV_BF16", "BE_KV_TQ4"):
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp, CHECK, setup=f"opts.kv_mode = {mode};")
        for width in (12, 24, 32, 48, 64, 80):
            cfg, weights = dense()
            cfg["head_dim"] = width
            for name in weights:
                if "self_attn" in name:
                    heads = 2 if ".q_proj" in name or ".o_proj" in name else 1
                    weights[name] = [32, heads * width] if ".o_proj" in name else [heads * width, 32]
            path = tmp / str(width)
            path.mkdir()
            (path / "config.json").write_text(json.dumps(cfg))
            shard(path / "model.safetensors", weights)
            load(tmp, path)
