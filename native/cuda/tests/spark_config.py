"""Run with python3 spark_config.py. No device or model download needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard


def test(tmp):
    build_loader(tmp, r"""
    printf("%.9g %.9g %.9g", e->rms_eps, e->post_norm_eps, e->output_mult);
    for (const auto& layer : e->layers) printf(" %u", layer.is_sliding ? layer.window : 0u);
    printf(" %g", e->layers.front().rope_theta);
    """)
    cfg, weights = dense(layers=3)
    shard(tmp / "model.safetensors", weights)

    def check(model, eps=1e-5, post=None, mult=1, windows=(0, 0, 0), warning="", **settings):
        text = dict(cfg, model_type=model, **settings)
        (tmp / "config.json").write_text(json.dumps({"text_config": text}))
        for result in load(tmp, tmp):
            numbers = list(map(float, result.stdout.split()))
            expected = [eps, post if post is not None else eps, mult, *windows, settings.get("rope_theta", 10000)]
            assert len(numbers) == len(expected)
            for actual, target in zip(numbers, expected):
                assert abs(actual - target) <= 1e-6 * abs(target), (model, actual, target)
            assert (warning in result.stderr if warning else not result.stderr), result.stderr

    check("llama")
    check("cohere", eps=7e-6, mult=0.0625, layer_norm_eps=7e-6, logit_scale=0.0625)
    check("cohere2", mult=0.125, logit_scale=0.125)
    check("nemotron_h", eps=3e-6, layer_norm_epsilon=3e-6)
    check("starcoder2", eps=5e-6, norm_epsilon=5e-6)
    check("granite", eps=2e-6, post=3e-6, mult=0.5, rms_norm_eps=2e-6, post_norm_eps=3e-6,
          norm_eps=4e-6, layer_norm_eps=5e-6, logits_scaling=2, output_multiplier=3)
    check("cohere", eps=9e-6, mult=3, norm_eps=9e-6, layer_norm_epsilon=8e-6,
          output_multiplier=3, logit_scale=0.25, warning="logit_scale")
    check("llama", logit_scale=0.25, warning="logit_scale")
    check("gemma2", windows=(137, 0, 137), sliding_window=137, rope_theta=5000)
    check("gemma2", windows=(0, 317, 0), sliding_window=317,
          layer_types=["full_attention", "sliding_attention", "full_attention"])
    check("gemma2", windows=(4096, 0, 4096), sliding_window=4096, layer_types=None)
    check("gemma2", sliding_window=-1)
    check("gemma2")
    check("gemma3", eps=1e-6, windows=(137, 137, 137), sliding_window=137)
    check("llama", rope_scaling={"type": "dynamic", "factor": 4}, warning="dynamic")
    check("internlm2", rope_parameters={"rope_type": "dynamic", "factor": 2}, warning="dynamic")
    check("gemma3", eps=1e-6, windows=(4096,) * 3, rope_parameters={"full_attention": {"rope_type": "dynamic", "factor": 8}},
          warning="dynamic")
    check("llama", rope_scaling={"type": "linear", "factor": 3})


with TemporaryDirectory() as directory:
    test(Path(directory))
