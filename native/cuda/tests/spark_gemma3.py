"""Check Gemma 3's sliding windows, rotary settings and default values."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, r'''
    for (const auto& l : e->layers)
        printf("%u %.0f %.0f ", l.is_sliding ? l.window : 0u, l.rope_theta, l.rope_scale);
    if (getenv("INFO")) printf("%u %u %u %u %g", e->info.num_q_heads, e->info.num_kv_heads, e->info.head_dim,
                               e->info.vocab_size, e->rms_eps);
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

    # Older configs specify the global attention period instead of a list.
    cfg.pop("layer_types")
    cfg["model_type"] = "gemma3_text"
    cfg["sliding_window_pattern"] = 6
    (tmp / "config.json").write_text(json.dumps({"model_type": "gemma3", "text_config": cfg}))
    for run in load(tmp, tmp):
        assert run.stdout.split() == local * 5 + full + local, run.stdout

    cfg.update(sliding_window_pattern=3, rope_scaling=None)
    for types, expected in ((None, [317, 317, 0, 317, 317, 0, 317]), (["full_attention"] * 7, [0] * 7)):
        cfg["layer_types"] = types
        (tmp / "config.json").write_text(json.dumps(cfg))
        for run in load(tmp, tmp):
            assert list(map(int, run.stdout.split()[::3])) == expected, run.stdout

    # The released 4B config has only these values. The rest are defaults in transformers.
    cfg = dict(model_type="gemma3_text", hidden_size=32, intermediate_size=317, num_hidden_layers=7,
               rope_scaling=dict(factor=8.0, rope_type="linear"), sliding_window=1024)
    weights["model.embed_tokens.weight"] = [262208, 32]
    for i in range(7):
        for proj, dims in (("q", [2048, 32]), ("k", [1024, 32]), ("v", [1024, 32]), ("o", [32, 2048])):
            weights[f"model.layers.{i}.self_attn.{proj}_proj.weight"] = dims
    shard(tmp / "model.safetensors", weights)
    (tmp / "config.json").write_text(json.dumps({"model_type": "gemma3", "text_config": cfg}))
    os.environ["INFO"] = "1"
    local = ["1024", "10000", "1"]
    for run in load(tmp, tmp):
        assert run.stdout.split() == local * 5 + ["0", "1000000", "8"] + local + "8 4 256 262208 1e-06".split(), run.stdout
