"""Check that Gemma 3 stretches rotary positions in its global layers only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, r'''
    for (const auto& l : e->layers)
        printf("%u %.0f %.0f ", l.is_sliding ? l.window : 0u, l.rope_theta, l.rope_scale);
    ''')
    cfg, weights = dense(7)
    cfg.update(num_attention_heads=1, sliding_window=317, rope_theta=1000000, layer_types=
               ["sliding_attention"] * 5 + ["full_attention", "sliding_attention"])
    for i in range(7):
        for proj in ("q_proj", "o_proj"):
            weights[f"model.layers.{i}.self_attn.{proj}.weight"] = [32, 32]
    shard(tmp / "model.safetensors", weights)
    # 1B has no factor. 4B and up use 8.
    for model, factor in (("gemma3_text", 1), ("gemma3_text", 8), ("gemma3", 8)):
        cfg.update(model_type=model, rope_scaling=dict(rope_type="linear", factor=factor) if factor > 1 else None)
        (tmp / "config.json").write_text(json.dumps(cfg))
        local, full = ["317", "10000", "1"], ["0", "1000000", str(factor)]
        for run in load(tmp, tmp):
            got = run.stdout.split()
            assert got == local * 5 + full + local, (model, factor, got)
