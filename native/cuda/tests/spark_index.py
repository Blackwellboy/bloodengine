"""Run with python3 spark_index.py. No device or model download needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, load, shard


def test(tmp):
    build_loader(tmp, """
    const auto& q = e->layers.at(0).q_proj;
    if (!q.d_w || !q.d_bias) return 2;
    printf("%g %g", *static_cast<float*>(q.d_w), *q.d_bias);
    """)
    cfg, weights = dense()
    (tmp / "config.json").write_text(json.dumps(cfg))
    prefix = "model.layers.0.self_attn.q_proj."
    query = {prefix + "weight": weights.pop(prefix + "weight"), prefix + "bias": [64]}
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    shard(tmp / first, weights)
    shard(tmp / second, query)
    index = tmp / "model.safetensors.index.json"
    mapping = {k: first for k in weights}
    mapping.update({k: second for k in query})
    index.write_text(json.dumps(dict(weight_map=mapping)))

    def check(value, fallback=False):
        for result in load(tmp, tmp):
            assert result.stdout == value, result.stdout
            assert result.stderr.count("scanning directory") == int(fallback), result.stderr

    check("0.25 0.25")
    stale = tmp / "zzz.safetensors"
    shard(stale, query, 0.75)
    check("0.25 0.25")
    stale.write_bytes(b"cut")
    check("0.25 0.25")
    stale.unlink()
    # A stale map can name an existing shard which no longer contains the query.
    index.write_text(json.dumps(dict(weight_map={key: first for key in mapping})))
    check("0.25 0.25", fallback=True)
    # A partial index can omit the query shard entirely.
    index.write_text(json.dumps(dict(weight_map={key: first for key in weights})))
    check("0.25 0.25", fallback=True)
    # Both shards hold both tensors. Select the weight and bias independently.
    shard(tmp / first, {**weights, **query}, 0.75)
    mapping[prefix + "weight"] = first
    index.write_text(json.dumps(dict(weight_map=mapping)))
    check("0.75 0.25")

    (tmp / second).rename(stale)
    check("0.25 0.25", fallback=True)  # Original sorted scan, last file wins.
    (tmp / first).unlink()
    shard(stale, {**weights, **query})  # Merged shards with the old index.
    check("0.25 0.25", fallback=True)
    for bad in ("{", "{}", '{"weight_map":{}}', '{"weight_map":{"w":2}}'):
        index.write_text(bad)
        check("0.25 0.25", fallback=True)
    index.unlink()
    check("0.25 0.25")  # Directory scan without an index.



def test_left_out(tmp):
    """The index leaves out a file. Its norms and output layer must still load."""
    build_loader(tmp, """
    printf("%g %g %g", e->d_final_norm ? *e->d_final_norm : -1, e->layers[0].d_in_norm ? *e->layers[0].d_in_norm : -1,
           e->tie_embeddings ? -1 : *static_cast<float*>(e->lm_head.d_w));
    """)
    cfg, weights = dense()
    cfg["tie_word_embeddings"] = False
    (tmp / "config.json").write_text(json.dumps(cfg))
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    name = "model-%05d-of-00002.safetensors"
    for left_out in ("model.norm.weight", "model.layers.0.input_layernorm.weight", "lm_head.weight"):
        rest = {k: v for k, v in weights.items() if k != left_out}
        shard(tmp / (name % 1), rest)
        (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: name % 1 for k in rest})))
        shard(tmp / (name % 2), {left_out: weights[left_out]})
        for result in load(tmp, tmp):
            assert result.stdout == "0.25 0.25 0.25", (left_out, result.stdout)
            assert result.stderr.count("scanning directory") == 1, result.stderr
        if "layers" not in left_out:
            # The same without shard numbers in the names.
            (tmp / (name % 2)).rename(tmp / "other.safetensors")
            for result in load(tmp, tmp):
                assert result.stdout == "0.25 0.25 0.25", (left_out, result.stdout)
            (tmp / "other.safetensors").unlink()
        else:
            (tmp / (name % 2)).unlink()
    # A tied model without an output layer, and leftovers of another format, load without a message.
    cfg.pop("tie_word_embeddings")
    (tmp / "config.json").write_text(json.dumps(cfg))
    rest = {k: v for k, v in weights.items() if k != "lm_head.weight"}
    shard(tmp / (name % 1), rest)
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: name % 1 for k in rest})))
    shard(tmp / "old.safetensors", {"model.layers.0.self_attn.q_proj.scales": [64, 1]})
    for result in load(tmp, tmp):
        assert result.stdout == "0.25 0.25 -1" and not result.stderr, (result.stdout, result.stderr)


with TemporaryDirectory() as directory:
    test(Path(directory))
with TemporaryDirectory() as directory:
    test_left_out(Path(directory))
