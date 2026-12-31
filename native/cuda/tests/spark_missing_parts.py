"""Check on the CPU that a model file without its embeddings or final norm is refused, with and without an index."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, gguf, load, shard

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp)
    for missing in (None, "model.embed_tokens.weight", "model.norm.weight"):
        for indexed in (False, True):
            cfg, weights = dense()
            path = tmp / f"{missing}-{indexed}"
            path.mkdir()
            (path / "config.json").write_text(json.dumps(cfg))
            if indexed:
                names = {name: "model.safetensors" for name in weights}
                (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
            weights.pop(missing, None)
            shard(path / "model.safetensors", weights)
            load(tmp, path, missing)
    whole = tmp / "whole.gguf"
    gguf(whole, "llama")
    load(tmp, whole)
    for name in (b"token_embd", b"output_norm"):
        path = tmp / "part.gguf"
        path.write_bytes(whole.read_bytes().replace(name + b".weight", name[:-1] + b"?.weight"))
        load(tmp, path, name.decode() + ".weight")
