"""Load Mixtral's expert block under both of its tensor names."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, """
    const auto& layer = e->layers[0];
    printf("%d %g", layer.is_moe, *static_cast<float*>(layer.moe_router.d_w));
    for (const auto* weights : {&layer.exp_gate, &layer.exp_up, &layer.exp_down})
        for (const auto& w : *weights) printf(" %u %u %g", w.N, w.K, *static_cast<float*>(w.d_w));
    """)
    cfg, base = dense()
    cfg.update(model_type="mixtral", num_local_experts=2, num_experts_per_tok=1)
    (tmp / "config.json").write_text(json.dumps(cfg))
    for block, names in (("block_sparse_moe", ("w1", "w3", "w2")), ("mlp", ("gate_proj", "up_proj", "down_proj"))):
        prefix = f"model.layers.0.{block}."
        weights = {name: shape for name, shape in base.items() if ".mlp." not in name}
        weights[prefix + "gate.weight"] = [2, 32]
        values = {prefix + "gate.weight": 0.5}
        expected = [1, 0.5]
        for i, name in enumerate(names):
            for expert in range(2):
                key = f"{prefix}experts.{expert}.{name}.weight"
                weights[key] = [32, 317] if i == 2 else [317, 32]
                values[key] = 1 + i * 2 + expert
                expected += [*weights[key], values[key]]
        shard(tmp / "model.safetensors", weights, value=values)
        for result in load(tmp, tmp):
            assert list(map(float, result.stdout.split())) == expected, (block, result.stdout, expected)
    # Converted experts in the index, and an old file that still has the original names.
    old = tmp / "old.safetensors"
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: "model.safetensors" for k in weights})))
    block = "model.layers.0.block_sparse_moe."
    names = [f"{block}experts.{expert}.{name}.weight" for expert in range(2) for name in ("w1", "w2", "w3")]
    for left in ([block + "gate.weight"], [block + "gate.weight", *names]):
        shard(old, {k: [2, 32] if "gate" in k else [32, 317] if "w2" in k else [317, 32] for k in left}, value=9)
        for result in load(tmp, tmp):
            assert list(map(float, result.stdout.split())) == expected, (left, result.stdout, expected)
