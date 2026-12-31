"""Check that the Spark embedding call refuses input outside the model's tables."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import subprocess

from host_loader import build_loader, shard


engine = (Path(__file__).resolve().parents[1] / "spark/spark_engine.cu").read_text()
embed = engine[engine.index('extern "C" int32_t be_engine_embed('):]
embed = embed[:embed.index("\n}") + 3]
embed = re.sub(r"k_\w+<<<[^;]*;", "(void)0;", embed)

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, r"""
    std::vector<int32_t> ids(atoi(argv[2]), 1);
    ids.back() = atoi(argv[3]);
    std::vector<float> out(e->info.hidden_size);
    printf("%d", be_engine_embed(e, ids.data(), ids.size(), out.data(), nullptr, nullptr));
    """, extra="""
#define run_linear(...) ((void)0)
#define cudaMemcpyAsync(a,b,n,k,s) (memcpy(a,b,n),cudaSuccess)
""" + embed)
    # The config claims a larger vocabulary than the file holds.
    (tmp / "config.json").write_text(json.dumps(dict(
        model_type="bert", architectures=["BertModel"], vocab_size=150, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=1, max_position_embeddings=1024)))
    layer = "encoder.layer.0."
    weights = {"embeddings.word_embeddings.weight": [137, 32], "embeddings.position_embeddings.weight": [512, 32],
               "embeddings.token_type_embeddings.weight": [2, 32],
               layer + "intermediate.dense.weight": [64, 32], layer + "output.dense.weight": [32, 64]}
    for name in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
        weights[f"{layer}{name}.weight"] = [32, 32]
    for name in ("embeddings.LayerNorm", layer + "attention.output.LayerNorm", layer + "output.LayerNorm"):
        weights[name + ".weight"] = weights[name + ".bias"] = [32]
    shard(tmp / "model.safetensors", weights)
    for count, last, expected in ((1, 0, 0), (512, 136, 0), (513, 136, -2), (8, 137, -2), (8, -1, -2)):
        result = subprocess.check_output([tmp / "loader", tmp, str(count), str(last)], text=True)
        assert int(result) == expected, (count, last, result)
