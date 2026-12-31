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
    # Norms, projections and a cut-off file spread over files with other names.
    rest = {k: v for k, v in weights.items() if "layers.0.mlp" in k or "embed" in k}
    shard(tmp / (name % 1), rest)
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: name % 1 for k in rest})))
    shard(tmp / "other.safetensors", {k: v for k, v in weights.items() if k not in rest})
    (tmp / "cut.safetensors").write_bytes(b"cut")
    for result in load(tmp, tmp):
        assert result.stdout == "0.25 0.25 0.25" and "cannot read cut.safetensors" in result.stderr, (result.stdout, result.stderr)
    (tmp / "cut.safetensors").unlink()
    (tmp / "other.safetensors").unlink()
    # A tied model without an output layer, and leftovers of another format, load without a message.
    cfg.pop("tie_word_embeddings")
    (tmp / "config.json").write_text(json.dumps(cfg))
    rest = {k: v for k, v in weights.items() if k != "lm_head.weight"}
    shard(tmp / (name % 1), rest)
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: name % 1 for k in rest})))
    shard(tmp / "old.safetensors", {"model.layers.0.self_attn.q_proj." + n: [64, 1] for n in ("qweight", "scales", "bias")})
    for result in load(tmp, tmp):
        assert result.stdout == "0.25 0.25 -1" and not result.stderr, (result.stdout, result.stderr)


def test_old_forms(tmp):
    """An old file with fused weights must not replace the separate ones in the index."""
    build_loader(tmp, """
    const auto& l = e->layers.at(0);
    for (auto* m : {&l.q_proj, &l.k_proj, &l.v_proj, &l.gate_proj, &l.up_proj}) printf("%g ", *static_cast<float*>(m->d_w));
    """)
    cfg, weights = dense()
    (tmp / "config.json").write_text(json.dumps(cfg))
    layer = "model.layers.0."
    rows = lambda *names: [sum(weights[layer + n + ".weight"][0] for n in names), 64]
    fused = {layer + "self_attn.qkv_proj.weight": rows("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
             layer + "mlp.gate_up_proj.weight": rows("mlp.gate_proj", "mlp.up_proj")}
    split = [layer + n + ".weight" for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj")]
    first, old = "model-00001-of-00002.safetensors", tmp / "model-00002-of-00002.safetensors"
    index = tmp / "model.safetensors.index.json"
    for lost in (None, "model.norm.weight", layer + "self_attn.q_proj.weight"):
        listed = {k: v for k, v in weights.items() if k != lost}
        shard(tmp / first, listed)
        index.write_text(json.dumps(dict(weight_map={k: first for k in listed})))
        shard(old, fused, 0.75)
        if lost: shard(tmp / "more.safetensors", {lost: weights[lost]})
        for result in load(tmp, tmp):
            assert result.stdout == "0.25 " * 5, (lost, result.stdout, result.stderr)
    # A fused model whose index leaves the fused weights out.
    (tmp / "more.safetensors").unlink()
    listed = {k: v for k, v in weights.items() if k not in split}
    shard(tmp / first, listed)
    index.write_text(json.dumps(dict(weight_map={k: first for k in listed})))
    for result in load(tmp, tmp):
        assert result.stdout == "0.75 " * 5, (result.stdout, result.stderr)


def test_missing_shard(tmp):
    """The index leaves out shard 2. An old file must not replace indexed or left-out weights."""
    build_loader(tmp, """
    const auto& l = e->layers.at(0);
    for (auto* m : {&l.q_proj, &l.gate_proj, &l.up_proj, &l.down_proj}) printf("%g ", *static_cast<float*>(m->d_w));
    printf("%g %g %g %g ", *static_cast<float*>(l.o_proj.d_w), *l.d_in_norm, *l.d_post_attn_norm, *e->d_final_norm);
    printf("%g", l.q_proj.d_bias ? *l.q_proj.d_bias : 0);
    """)
    cfg, weights = dense()
    (tmp / "config.json").write_text(json.dumps(cfg))
    query, mlp = "model.layers.0.self_attn.q_proj.", "model.layers.0.mlp."
    names = dict(gate_proj="w1", up_proj="w3", down_proj="w2")
    rest = {k: v for k, v in weights.items() if not k.startswith(mlp)}
    short = {**rest, **{mlp + new + ".weight": weights[mlp + old + ".weight"] for old, new in names.items()}}
    fused = {mlp + "gate_up_proj.weight": [2 * 317, 32]}
    norm = {"model.norm.weight": [32]}
    other = {"self_attn.o_proj": "self_attn.out_proj", "input_layernorm": "operator_norm",
             "post_attention_layernorm": "ffn_norm", "model.norm": "model.embedding_norm"}
    renamed, usual = {}, {}
    for k, v in weights.items():
        new = next((k.replace(a, b) for a, b in other.items() if a in k), k)
        renamed[new] = v
        if new != k: usual[k] = v
    weight, bias = {query + "weight": [64, 32]}, {query + "bias": [64]}
    no_query = {k: v for k, v in weights.items() if k not in weight}
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    # The indexed weights, those of shard 2, those of the old file, and the expected bias.
    for listed, left_out, old, want in (
            (short, {}, fused, 0),
            (renamed, {}, usual, 0),
            (weights, {}, {mlp + "w1.weight": [317, 32], mlp + "w3.weight": [317, 32]}, 0),
            (weights, {}, {mlp.replace("mlp", "feed_forward") + n + ".weight": [317, 32] for n in names}, 0),
            (weights, bias, {}, 0.25),
            (weights, bias, {**bias, **norm}, 0.25),
            (no_query, weight, {**weight, **norm}, 0),
            (no_query, weight, weight, 0)):
        shard(tmp / first, listed)
        (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: first for k in listed})))
        shard(tmp / second, left_out)
        shard(tmp / "zzz.safetensors", old, 0.75)
        for result in load(tmp, tmp):
            assert result.stdout == "0.25 " * 8 + str(want), (list(old), result.stdout, result.stderr)


def test_scales(tmp):
    """Scales in a file that the index leaves out load only with a weight that takes them."""
    build_loader(tmp, """
    const auto& q = e->layers.at(0).q_proj;
    printf("%d %d %d", q.kind == MAT_JANG_AFFINE, e->tie_embeddings, e->lm_head.kind == MAT_JANG_AFFINE);
    """)
    cfg, weights = dense()
    cfg.update(tie_word_embeddings=False, quantization=dict(bits=4, group_size=32))
    (tmp / "config.json").write_text(json.dumps(cfg))
    head, query = "lm_head.", "model.layers.0.self_attn.q_proj."
    weights[head + "weight"] = weights["model.embed_tokens.weight"]
    rows = weights[head + "weight"][0]
    packed = {head: {head + "weight": [rows, 4]}, query: {query + "weight": [64, 4]}}
    scales = {head: {head + n: [rows, 1] for n in ("scales", "biases")}, query: {query + n: [64, 1] for n in ("scales", "biases")}}
    no_head = {k: v for k, v in weights.items() if k != head + "weight"}
    no_query = {k: v for k, v in weights.items() if k != query + "weight"}
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    # The indexed weights, those of shard 2, those of another file, and the packed matrix.
    for listed, left_out, other, is_packed, want in (
            (weights, scales[query], {}, None, "0 0 0"),
            (weights, {}, scales[query], None, "0 0 0"),
            (no_query, scales[query], {query + "weight": [64, 32]}, None, "0 0 0"),
            ({**weights, **packed[query]}, scales[query], {}, query, "1 0 0"),
            (no_query, scales[query], packed[query], query, "1 0 0"),
            (no_head, scales[head], packed[head], head, "0 0 1"),
            (no_head, packed[head], scales[head], head, "0 0 1"),
            (no_head, scales[head], {head + "weight": weights[head + "weight"]}, None, "0 0 0")):
        for name, tensors in ((first, listed), (second, left_out), ("zzz.safetensors", other)):
            shard(tmp / name, tensors)
            if is_packed:
                plain = f'"{is_packed}weight": {{"dtype": "F32"'.encode()
                (tmp / name).write_bytes((tmp / name).read_bytes().replace(plain, plain.replace(b"F32", b"U32")))
        (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: first for k in listed})))
        for result in load(tmp, tmp):
            assert result.stdout == want, (list(left_out), list(other), want, result.stdout, result.stderr)


def test_packed_floats(tmp):
    """bitsandbytes can keep 4-bit weights in a float type. Leftovers of that beside a plain weight stay out."""
    build_loader(tmp, "const auto& q = e->layers.at(0).q_proj; printf(\"%d\", q.kind == MAT_F32 || q.kind == MAT_BF16);")
    cfg, weights = dense()
    cfg["quantization_config"] = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", quant_method="bitsandbytes")
    (tmp / "config.json").write_text(json.dumps(cfg))
    query = "model.layers.0.self_attn.q_proj.weight"
    extra = {query + ".absmax": [16], query + ".quant_map": [16]}
    packed = {query: [256, 1]}
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    no_query = {k: v for k, v in weights.items() if k != query}
    for listed, left_out, plain in (({**weights, **packed}, extra, "0"), (no_query, {**packed, **extra}, "0"), (weights, extra, "1")):
        shard(tmp / first, listed)
        shard(tmp / second, left_out)
        (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: first for k in listed})))
        for result in load(tmp, tmp):
            assert result.stdout == plain, (list(left_out), result.stdout, result.stderr)


def test_router_bias(tmp):
    """A router's expert bias in a file that the index leaves out must load. It has its own name."""
    build_loader(tmp, "const auto& l = e->layers.at(0); printf(\"%d %g\", l.is_moe, l.d_expert_bias ? *l.d_expert_bias : -1);")
    cfg, weights = dense()
    cfg.update(model_type="glm4_moe", num_experts=3, num_experts_per_tok=1, scoring_func="sigmoid")
    (tmp / "config.json").write_text(json.dumps(cfg))
    mlp = "model.layers.0.mlp."
    weights = {k: v for k, v in weights.items() if not k.startswith(mlp)}
    weights[mlp + "gate.weight"] = [3, 32]
    for i in range(3):
        for name, dims in (("gate_proj", [317, 32]), ("up_proj", [317, 32]), ("down_proj", [32, 317])):
            weights[f"{mlp}experts.{i}.{name}.weight"] = dims
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    for left_out in ({}, {mlp + "gate.weight": [3, 32]}):
        listed = {k: v for k, v in weights.items() if k not in left_out}
        shard(tmp / first, listed)
        shard(tmp / second, {**left_out, mlp + "gate.e_score_correction_bias": [3]}, 0.75)
        (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: first for k in listed})))
        for result in load(tmp, tmp):
            assert result.stdout == "1 0.75", (list(left_out), result.stdout, result.stderr)


def test_other_parts(tmp):
    """The index leaves out the embeddings of a BERT model, or the vision part of a language model."""
    build_loader(tmp, """
    if (e->is_bert) printf("%g %g %g", *e->d_bert_word, *e->d_bert_pos, *e->d_bert_emb_ln_b);
    else printf("%u", e->info.has_vision);
    """, setup="opts.load_vision = 1;")
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"

    def check(cfg, listed, left_out, want):
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / first, listed)
        shard(tmp / second, left_out)
        (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: first for k in listed})))
        for result in load(tmp, tmp):
            assert result.stdout == want, (result.stdout, result.stderr)

    layer = "encoder.layer.0."
    encoder = {layer + n + ".weight": d for n, d in {
        "attention.self.query": [32, 32], "attention.self.key": [32, 32], "attention.self.value": [32, 32],
        "attention.output.dense": [32, 32], "intermediate.dense": [64, 32], "output.dense": [32, 64]}.items()}
    embeddings = {"embeddings." + n: d for n, d in {
        "word_embeddings.weight": [137, 32], "position_embeddings.weight": [64, 32], "token_type_embeddings.weight": [2, 32],
        "LayerNorm.weight": [32], "LayerNorm.bias": [32]}.items()}
    check(dict(model_type="bert", num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=2,
               vocab_size=137), encoder, embeddings, "0.25 0.25 0.25")
    cfg, weights = dense()
    tower = "model.vision_tower.layers.0."
    vision = {tower + n + ".weight": [64, 64] for n in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2")}
    vision.update({tower + "norm1.weight": [64], tower + "norm2.weight": [64], tower + "mlp.fc1.bias": [64]})
    check(cfg, {k.replace("model.", "language_model.model.", 1): v for k, v in weights.items()}, vision, "1")


def test_lost_file(tmp):
    """The index names a file that never arrived. Stop instead of answering without its weights."""
    build_loader(tmp)
    cfg, weights = dense()
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    name = "model-%05d-of-00002.safetensors"
    for lost in (["lm_head.weight"], ["model.norm.weight", "lm_head.weight"], ["model.norm.weight"],
                 ["model.embed_tokens.weight"]):
        rest = {k: v for k, v in weights.items() if k not in lost}
        shard(tmp / (name % 1), rest)
        mapping = {k: name % (2 if k in lost else 1) for k in weights}
        (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)))
        for tied in (False, True):
            (tmp / "config.json").write_text(json.dumps({**cfg, "tie_word_embeddings": tied}))
            # A tied model never reads the output layer.
            needed = [k for k in lost if not (tied and k == "lm_head.weight")]
            load(tmp, tmp, needed[0] if needed else None)
            shard(tmp / (name % 2), {k: weights[k] for k in lost})
            load(tmp, tmp)
            (tmp / (name % 2)).unlink()
    # A shared output layer can stay in the index of a repacked model. The setting may be outside
    # text_config, or missing for Gemma.
    rest = {k: v for k, v in weights.items() if k != "lm_head.weight"}
    shard(tmp / (name % 1), rest)
    mapping = {k: name % (1 if k in rest else 2) for k in weights}
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)))
    text = {k: v for k, v in cfg.items() if k != "tie_word_embeddings"}
    for config, lost in ((dict(text_config=text, tie_word_embeddings=True), None),
                         (dict(text_config=text, tie_word_embeddings=False), "lm_head.weight"),
                         (dict(text_config={**text, "model_type": "gemma3_text"}), None)):
        (tmp / "config.json").write_text(json.dumps(config))
        load(tmp, tmp, lost)
    # LFM2 calls the final norm embedding_norm.
    renamed = {k.replace("model.norm", "model.embedding_norm"): v for k, v in weights.items()}
    shard(tmp / (name % 1), {k: v for k, v in renamed.items() if "embedding_norm" not in k})
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={
        k: name % (2 if "embedding_norm" in k else 1) for k in renamed})))
    (tmp / "config.json").write_text(json.dumps(cfg))
    load(tmp, tmp, "model.embedding_norm.weight")
    # The index of the original can outlive a repack that renamed or merged its files.
    (tmp / (name % 1)).unlink()
    shard(tmp / "merged.safetensors", weights)
    mapping["lm_head.scales"] = name % 2
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)))
    (tmp / "config.json").write_text(json.dumps({**cfg, "tie_word_embeddings": False}))
    load(tmp, tmp)


with TemporaryDirectory() as directory:
    test(Path(directory))
with TemporaryDirectory() as directory:
    test_lost_file(Path(directory))
with TemporaryDirectory() as directory:
    test_missing_shard(Path(directory))
with TemporaryDirectory() as directory:
    test_other_parts(Path(directory))
with TemporaryDirectory() as directory:
    test_old_forms(Path(directory))
with TemporaryDirectory() as directory:
    test_left_out(Path(directory))
with TemporaryDirectory() as directory:
    test_scales(Path(directory))
with TemporaryDirectory() as directory:
    test_router_bias(Path(directory))
with TemporaryDirectory() as directory:
    test_packed_floats(Path(directory))
