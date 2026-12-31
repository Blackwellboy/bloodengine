"""Run python3 spark_sums.py to inject failures at each tensor parallel sum."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, load, shard

CHECK = r"""
    int32_t ids[137] = {1, 2, 0, 3, 1, 2}, tokens[8] = {};
    float logits[137] = {};
    uint32_t len;
    auto gen = [&](uint32_t spec) {
        len = 99;
        return be_engine_generate(e, ids, 6, 4, -1, spec, nullptr, tokens, &len, nullptr);
    };
    assert(gen(0) == BE_OK && len == 4 && calls == 8);
    for (unsigned rows : {16u,17u,137u}) for (unsigned i=1; i<=2; ++i) {
        calls = 0;
        fail_at = i;
        logits[0] = -1;
        int rc = be_engine_forward_logits(e, ids, rows, 0, logits);
        assert(rc == BE_ERR_COMM_FAILED && calls == i && logits[0] == -1);
        assert(elems == rows*e->info.hidden_size);
        if (rows >= 17) assert(last_sum == e->d_bf16_x);
        else assert(last_sum == (i == 1 ? e->d_o : e->d_down));
    }
    for (unsigned spec : {0u,1u}) for (unsigned i=1; i<=4; ++i) {
        calls = 0;
        fail_at = i;
        assert(gen(spec) == BE_ERR_COMM_FAILED && len == 0 && calls == i);
        assert(!e->prof_in_verify);
    }
    for (unsigned i=0; i<=8; ++i) {
        calls = 0;
        fail_at = i;
        int rc = be_engine_bench_batch(e, 3, ids, 137, 1, tokens, nullptr);
        assert(rc == (i ? BE_ERR_COMM_FAILED : BE_OK) && calls == (i ? i : 8));
        if (i > 6) assert(elems == 3*e->info.hidden_size);
    }
    // Recurrent projections are replicated. Only the sharded FFN needs summing.
    auto& layer = e->layers[0];
    for (auto kind : {LAYER_SHORTCONV, LAYER_GDN}) {
        layer.kind = kind;
        fail_at = calls = 0;
        assert(be_engine_forward_logits(e, ids, 1, 0, logits) == BE_OK);
        assert(calls == 1 && last_sum == e->d_down);
    }
    layer.kind = LAYER_SHORTCONV;
    layer.sc_k = 3;
    cudaMalloc(&layer.d_sc_state, 2*e->info.hidden_size*4);
    for (unsigned i : {2u,3u}) {  // speculative verify, then rejected draft replay
        calls = 0;
        fail_at = i;
        assert(gen(1) == BE_ERR_COMM_FAILED && len == 0 && !e->prof_in_verify);
    }
"""

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, CHECK, extra=forward_source(),
                 setup="opts.tp_world_size=2; opts.max_batch_size=3;")
    cfg, weights = dense()
    cfg.update(num_key_value_heads=2, intermediate_size=318)
    for name in weights:
        if ".mlp." in name:
            weights[name] = [318 if d == 317 else d for d in weights[name]]
        elif ".k_proj." in name or ".v_proj." in name:
            weights[name] = [64, 32]
    (tmp / "config.json").write_text(json.dumps(cfg))
    shard(tmp / "model.safetensors", weights)
    load(tmp, tmp)
