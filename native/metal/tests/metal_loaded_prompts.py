"""Chats that go on from a loaded prompt: DeepSeek V4.1 and Mistral 5 ("nemochonk").

Makes two tiny models with random weights, reads the start of a prompt, saves it, loads it in the
same process and in a new one, then reads only the words that follow. The scores must be those of
one read of the whole prompt. Needs a Mac; builds the engine library first, which takes about
half a minute, or uses the one that BLOODENGINE_ENGINE_LIB names."""
from array import array
import ctypes as C
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

METAL = Path(__file__).resolve().parents[1]
WORDS, ROOM, INVALID_ARG = 512, 512, -2
STARTS, TAILS = (137, 317), (1, 40)
D, FP4_SCALE = 256, 122  # FP4 blocks use the scale 2^-5: about 1/sqrt(256) after the codes


class Model:
    def __init__(self, seed):
        self.rng, self.tensors = random.Random(seed), {}

    def f32(self, name, *shape, size=1.0, add=0.0):
        values = array("f", (add + size * self.rng.gauss(0, 1) for _ in range(math.prod(shape))))
        self.tensors[name] = ("F32", shape, values.tobytes())

    def bf16(self, name, *shape, size=None, add=0.0):
        self.f32(name, *shape, size=size or shape[-1] ** -0.5, add=add)
        raw, half = self.tensors[name][2], bytearray(2 * math.prod(shape))
        half[0::2], half[1::2] = raw[2::4], raw[3::4]
        self.tensors[name] = ("BF16", shape, bytes(half))

    def norm(self, name, n):
        self.bf16(name, n, size=0.2, add=1.0)

    def fp4(self, name, experts, rows, cols):
        self.tensors[name + ".weight"] = ("U8", (experts, rows, cols // 2), self.rng.randbytes(experts * rows * cols // 2))
        self.tensors[name + ".scales"] = ("U8", (experts, rows, cols // 32), bytes([FP4_SCALE]) * (experts * rows * cols // 32))

    def write(self, folder, config):
        header, at = {}, 0
        for name, (dtype, shape, raw) in self.tensors.items():
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(raw)]}
            at += len(raw)
        head = json.dumps(header).encode()
        head += b" " * (-len(head) % 8)
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))
        with open(folder / "model.safetensors", "wb") as f:
            f.write(len(head).to_bytes(8, "little") + head)
            f.writelines(raw for _, _, raw in self.tensors.values())


def deepseek(folder):
    """Six layers: plain, 2:1 with an index, sharing it, then 1:1 ones that pick from layer 3."""
    ratios, kv, index = [0, 2, 2, 1, 1, 1], [1, 3], [1, 3, 5]
    heads, hd, hidden, experts = 4, 512, 128, 3  # all three experts are used, so nothing hangs on a near tie
    m = Model(1)
    m.bf16("embed.weight", WORDS, D)
    m.bf16("head.weight", WORDS, D)
    m.norm("norm.weight", D)
    for layer in range(len(ratios)):
        p = f"layers.{layer}."
        a = p + "attn."
        m.f32(a + "attn_sink", heads, size=0.5)
        m.bf16(a + "wq_a.weight", 128, D)
        m.bf16(a + "wq_b.weight", heads * hd, 128)
        m.bf16(a + "wkv.weight", hd, D)
        m.bf16(a + "wo_a.weight", 128, heads * hd // 2)
        m.bf16(a + "wo_b.weight", D, 128)
        m.norm(a + "q_norm.weight", 128)
        m.norm(a + "kv_norm.weight", hd)
        if layer in kv:
            m.norm(a + "compressor.norm.weight", hd)
            m.bf16(a + "compressor.wkv.weight", hd, D)
            if ratios[layer] > 1:
                m.bf16(a + "compressor.wgate.weight", hd, D)
        if layer in index:
            if layer in kv:
                m.norm(a + "indexer.k_norm.weight", 128)
                m.bf16(a + "indexer.wk.weight", 128, hd)
            m.bf16(a + "indexer.wq_b.weight", 32 * 128, 128)
            m.bf16(a + "indexer.weights_proj.weight", 32, D)
        m.norm(p + "attn_norm.weight", D)
        m.norm(p + "ffn_norm.weight", D)
        for part in ("attn", "ffn"):
            m.f32(p + f"hc_{part}_base", 24)
            m.f32(p + f"hc_{part}_fn", 24, 4 * D, size=0.25)
            m.f32(p + f"hc_{part}_scale", 3, size=0.2, add=1.0)
        m.bf16(p + "ffn.gate.weight", experts, D)
        m.f32(p + "ffn.gate.bias", experts, size=0.1)
        for name, short, rows, cols in (("gate_proj", "w1", hidden, D), ("down_proj", "w2", D, hidden), ("up_proj", "w3", hidden, D)):
            m.bf16(p + f"ffn.shared_experts.{short}.weight", rows, cols)
            m.fp4(p + "ffn.experts." + name, experts, rows, cols)
    m.write(folder, dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"], bos_token_id=0, eos_token_id=1, text_config=dict(
        model_type="deepseek_v41_text", vocab_size=WORDS, hidden_size=D, moe_intermediate_size=hidden, num_hidden_layers=len(ratios),
        num_attention_heads=heads, num_key_value_heads=1, head_dim=hd, qk_rope_head_dim=64, q_lora_rank=128, o_lora_rank=64, o_groups=2,
        swiglu_limit=10.0, rms_norm_eps=1e-20, max_position_embeddings=4096, rope_theta=10000, compress_rope_theta=160000,
        rope_scaling=dict(rope_type="yarn", factor=16, beta_fast=32, beta_slow=1, original_max_position_embeddings=65536),
        n_routed_experts=experts, n_shared_experts=1, num_experts_per_tok=experts, scoring_func="sqrtsoftplus", norm_topk_prob=True,
        routed_scaling_factor=1.5, sliding_window=128, compress_ratios=ratios, kv_source_layer_ids=kv, index_source_layer_ids=index,
        index_n_heads=32, index_head_dim=128, index_topk=512, candidate_source_layer_id=3, candidate_topk_blocks=2048, candidate_block_size=8,
        hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, engram_layer_ids=[], engram_num_embeddings=[], num_nextn_predict_layers=0)))


def mistral(folder):
    """Mixer + dense, attention + experts, mixer + experts."""
    pattern, heads, hd, mixer, dk, dv = "M-*EME", 16, 256, 8, 128, 64
    dense, experts, latent, hidden = 512, 10, 128, 256  # all ten experts are used
    m = Model(2)
    m.bf16("tok_embeddings.weight", WORDS, D)
    m.bf16("output.weight", WORDS, D)
    m.norm("norm.weight", D)
    m.f32("wide_residual_readout.read_logit", 3)

    def connection(name):
        m.f32(name + ".reader.read_logit", 3)
        m.f32(name + ".writer.write_logit", 3)
        m.f32(name + ".writer.discount.retention_logit", 3)

    for i in range(0, len(pattern), 2):
        p, a = f"layers.{i}.", f"layers.{i}.attention."
        connection(p + "attention_connection")
        m.norm(p + "attention_norm.weight", D)
        if pattern[i] == "M":
            for name, rows in (("q", mixer * dk), ("k", 3 * mixer * dk), ("v", 3 * mixer * dv)):
                m.bf16(a + f"w{name}.weight", rows, D)
                m.f32(a + f"{name}_conv1d.weight", rows, 1, 4, size=0.5)
            m.bf16(a + "wo.weight", D, mixer * dv)
            m.bf16(a + "wo_gate.weight", mixer * dv, D)
            m.bf16(a + "w_beta.weight", 3 * mixer, D)
            m.bf16(a + "w_decay.weight", mixer, D)
            m.f32(a + "decay.A_log", mixer, size=0.2, add=-3.0)
            m.f32(a + "decay.dt_bias", mixer, size=0.2)
            m.f32(a + "o_norm.weight", mixer * dv, size=0.2, add=1.0)
        else:
            m.bf16(a + "wq.weight", heads * hd, D)
            m.bf16(a + "wk.weight", hd, D)
            m.bf16(a + "wv.weight", hd, D)
            m.bf16(a + "wo.weight", D, heads * hd)
            m.bf16(a + "indexer.wk.weight", 128, D)
            m.bf16(a + "indexer.wq_b.weight", 4 * 128, D)
            m.bf16(a + "indexer.weights_proj.weight", 4, D)
            for name, n in (("k_norm", 128), ("q_input_norm", D)):
                m.norm(a + f"indexer.{name}.weight", n)
                m.bf16(a + f"indexer.{name}.bias", n, size=0.1)
        p = f"layers.{i + 1}."
        connection(p + "ffn_connection")
        m.norm(p + "ffn_norm.weight", D)
        if pattern[i + 1] == "-":
            m.bf16(p + "ffn.w1.weight", dense, D)
            m.bf16(p + "ffn.w2.weight", D, dense)
            continue
        m.f32(p + "shortcut_moe_reader.read_logit", 3)
        m.norm(p + "shortcut_moe_pre_norm.weight", D)
        m.bf16(p + "gate.weight", experts, D)
        m.f32(p + "router_biases", experts, size=0.1)
        m.bf16(p + "routed_expert_down_proj.weight", latent, D)
        m.bf16(p + "routed_expert_up_proj.weight", D, latent)
        m.norm(p + "routed_expert_norm.weight", latent)
        m.bf16(p + "shared_experts.w1.weight", hidden, D)
        m.bf16(p + "shared_experts.w2.weight", D, hidden)
        m.fp4(p + "experts.w1", experts, hidden, latent)
        m.fp4(p + "experts.w2", experts, latent, hidden)
    m.write(folder, dict(
        model_type="nemochonk", dim=D, n_layers=len(pattern), head_dim=hd, hidden_dim=dense, n_heads=heads, n_kv_heads=1, vocab_size=WORDS,
        max_position_embeddings=4096, norm_eps=1e-5, hybrid_layer_pattern=pattern,
        gdp=dict(n_qk_heads=mixer, n_v_heads=mixer, qk_head_dim=dk, v_head_dim=dv, conv_kernel_size=4, num_householder=3),
        wide_residual=dict(num_residuals=3, init=0.999, max_forget=0.1), dsa=dict(topk=2048, n_heads=4, head_dim=128),
        moe=dict(num_experts=experts, num_experts_per_tok=experts, num_shared_experts=1, expert_latent_dim=latent, expert_hidden_dim=hidden)))


class Config(C.Structure):  # be_runtime_config_v2_t
    _fields_ = [(n, C.c_uint32) for n in (
        "abi_version max_context max_batch kv_mode expert_offload_mode expert_offload_pct prefix_cache_mode ram_cache_mb "
        "ssd_cache_mb engram_mode ple_mode spec_mode draft_k flags reserved0 reserved1").split()] + [(n, C.c_char_p) for n in (
            "model_dir draft_dir prefix_cache_dir expert_ssd_dir engram_dir r0 r1 r2").split()]


class Engine:
    def __init__(self, library, model, cache):
        self.lib, self.at = C.CDLL(library), C.c_void_p()
        config = Config(max_context=ROOM, max_batch=1, prefix_cache_mode=3, ssd_cache_mb=256, model_dir=model.encode(), prefix_cache_dir=cache.encode())
        self.need(self.lib.be_engine_v2_create_configured(0, C.byref(config), C.byref(self.at)))

    @staticmethod
    def need(rc):
        if rc:
            raise RuntimeError(f"the engine returned {rc}")

    def call(self, name, chat, *args):
        return getattr(self.lib, "be_engine_v2_" + name)(self.at, C.c_uint64(chat), *args)

    def read(self, chat, words):
        """The scores after these words."""
        word, n, scores = C.c_int32(), C.c_uint32(), (C.c_float * WORDS)()
        self.need(self.call("prefill_ids", chat, (C.c_int32 * len(words))(*words), C.c_uint32(len(words)), C.byref(word), None))
        # The prompt's last word is not read again: this only fetches the scores after it.
        self.need(self.call("eval_logits", chat, C.c_int32(words[-1]), scores, C.c_uint32(WORDS), C.byref(n), None))
        return list(scores)

    def save(self, chat, key):
        self.need(self.call("save_prefix_ssd", chat, key, None))

    def load(self, chat, key):
        n = C.c_uint32()
        self.need(self.call("load_prefix_ssd", chat, key, C.byref(n), None))
        return n.value


def far(got, want):
    """How far apart two sets of scores are, in standard deviations of the wanted ones."""
    mean = sum(want) / len(want)
    spread = sum((x - mean) ** 2 for x in want)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(got, want)) / spread) if spread else math.inf


def check(library, model, cache, notes, step):
    rng = random.Random(3)
    text = [rng.randrange(2, WORDS) for _ in range(ROOM)]
    engine, bad, notes = Engine(library, model, cache), 0, Path(notes)
    name = Path(model).name
    known = json.loads(notes.read_text()) if step == "new" else {}

    def report(what, distance, limit, near=True):
        nonlocal bad
        ok = distance < limit if near else distance > limit  # a NaN is wrong both ways
        bad += not ok
        print(f"{'ok   ' if ok else 'WRONG'} {name}, {step} process, {what}: {distance:.4f}", flush=True)

    for start in STARTS:
        key = f"{start:032x}".encode()
        for tail in TAILS:
            whole, rest = text[:start + tail], text[start:start + tail]
            case = f"{start} + {tail} words"
            if step == "same":
                known[case] = engine.read(1, whole), engine.read(1, rest)
                report(f"{case}, the last words alone are something else", far(known[case][1], known[case][0]), 0.2, near=False)
                engine.read(1, text[:start])
                engine.save(1, key)
                engine.read(1, text[200:260])  # so that the loaded state replaces another one
            want, alone = known[case]
            found = engine.load(1, key)
            if found != start:
                report(f"{case}, loaded {found} words", math.inf, 0)
                engine.need(engine.call("reset_session", 1))
                continue
            report(f"{case}, after a load", far(engine.read(1, rest), want), 0.05)
            engine.load(1, key)
            report(f"{case}, another chat after a load", far(engine.read(2, rest), alone), 0.05)
        engine.load(1, key)
        word = C.c_int32()
        rc = engine.call("prefill_ids", 1, (C.c_int32 * (ROOM - start))(*text[start:]), C.c_uint32(ROOM - start), C.byref(word), None)
        report(f"{start} + {ROOM - start} words don't fit, the engine returned {rc}", abs(rc - INVALID_ARG), 0.5)
    if step == "same":
        notes.write_text(json.dumps(known))
    return bad


if len(sys.argv) > 1:
    wrong = check(*sys.argv[1:])
    sys.stdout.flush()
    os._exit(min(wrong, 99))

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    library = os.environ.get("BLOODENGINE_ENGINE_LIB")
    if not library:
        library = tmp / "libbloodengine_metal.dylib"
        subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-DBLOODENGINE_METAL_LIB", "-dynamiclib", METAL / "metal_engine.mm",
                        "-framework", "Metal", "-framework", "Foundation", "-framework", "Accelerate", "-o", library], check=True)
    failed = []
    for make in (deepseek, mistral):
        make(tmp / make.__name__)
        for step in ("same", "new"):
            args = [library, tmp / make.__name__, tmp / (make.__name__ + "-saved"), tmp / (make.__name__ + ".json"), step]
            if subprocess.run([sys.executable, __file__, *map(str, args)]).returncode:
                failed.append(f"{make.__name__}, {step} process")
                if not args[3].exists():
                    break
    print("wrong: " + "; ".join(failed) if failed else "0 wrong")
    raise SystemExit(bool(failed))
