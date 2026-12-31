"""Trace Spark Q and K rotations during CPU prefill and decode."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, load, shard


def launch(match):
    if match.group().startswith("k_eng_rope_rows<<<"):
        return 'printf(" %td", &L - e->layers.data());'
    return "(void)0;"


with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, """
    int32_t ids[137] = {};
    float logits[137];
    assert(be_engine_forward_logits(e, ids, 137, 0, logits) == BE_OK);
    assert(be_engine_forward_logits(e, ids, 1, 137, logits) == BE_OK);
    """, extra=forward_source(launch))
    cfg, weights = dense(9)
    cfg.update(model_type="smollm3", rope_theta=5000000, layer_types=["full_attention"] * 9,
               no_rope_layer_interval=4)
    shard(tmp / "model.safetensors", weights)

    def check(mask, **settings):
        (tmp / "config.json").write_text(json.dumps(dict(cfg, **settings)))
        # One Q and one K rotation per enabled layer, on both calls.
        expected = [i for i, rotate in enumerate(mask) if rotate for _ in range(2)] * 2
        for result in load(tmp, tmp):
            actual = list(map(int, result.stdout.split()))
            assert actual == expected, (actual, expected)

    usual = [1, 1, 1, 0, 1, 1, 1, 0, 1]
    check(usual, no_rope_layers=usual)
    check(usual)
    check([1, 1, 0] * 3, no_rope_layers=None, no_rope_layer_interval=3)
    # An explicit mask wins over the interval, even with a frequency table.
    custom = [0, 1, 0, 1, 1, 0, 1, 1, 1]
    check(custom, no_rope_layers=custom, rope_scaling={"rope_type": "yarn", "factor": 2})
    check([1] * 9, model_type="llama", no_rope_layers=usual)
