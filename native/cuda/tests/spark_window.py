"""Check the effective window in the Spark text loader."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, """
    for (const auto& layer : e->layers) printf(" %u", layer.is_sliding ? layer.window : 0u);
    """)
    cfg, weights = dense(2)
    shard(tmp / "model.safetensors", weights)

    def check(model, window, expected, **settings):
        text = dict(cfg, model_type=model, sliding_window=window, **settings)
        (tmp / "config.json").write_text(json.dumps(text))
        for result in load(tmp, tmp):
            actual = list(map(int, result.stdout.split()))
            assert actual == expected, (model, window, actual, expected)

    check("gemma3", 137, [137, 0], layer_types=["sliding_attention", "full_attention"])
    check("mistral", 137, [0, 0], layer_types=["full_attention"] * 2)
    check("mistral", 0, [0, 0])
    check("mistral", -1, [0, 0])
    check("qwen2", 4096, [0, 0])
    check("mistral", 4096, [4096, 4096])
    check("mixtral", 137, [137, 137])
    check("phi3", 137, [137, 137])
    check("phi3", 0, [0, 0])
    check("phi3", 137, [0, 0], layer_types=["full_attention"] * 2)
