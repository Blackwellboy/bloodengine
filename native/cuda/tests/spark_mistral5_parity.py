"""Mistral-5 (NemoChonk) schema parity, Tekken v15 tokenizer, and live silicon verification."""
import argparse
import base64
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path


# ASCII-compatible subset of Tekken v15 pre-tokenization pattern (zero external deps).
_TEKKEN_ASCII_RE = re.compile(
    r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+"
    r"|[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*"
    r"|[0-9]{1,3}(?=(?:[0-9]{3})*(?![0-9]))"
    r"|[0-9]{1,2}"
    r"| ?[^\sA-Za-z0-9]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class TekkenV15Tokenizer:
    """Minimal pure-stdlib Tekken v15 BPE encoder & decoder for tekken.json."""

    def __init__(self, tekken_path: Path):
        data = json.loads(tekken_path.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        self.num_special = int(cfg.get("default_num_special_tokens", 1000))
        self.vocab_size = int(cfg.get("default_vocab_size", 262144))

        self.special_to_id = {}
        self.id_to_special = {}
        for item in data.get("special_tokens", []):
            r = int(item["rank"])
            s = item["token_str"]
            self.special_to_id[s] = r
            self.id_to_special[r] = s

        self.bytes_to_rank = {}
        self.id_to_bytes = {}
        for item in data.get("vocab", []):
            r = int(item["rank"])
            b = base64.b64decode(item["token_bytes"])
            tid = r + self.num_special
            if tid < self.vocab_size:
                self.bytes_to_rank[b] = r
                self.id_to_bytes[tid] = b

    def _bpe_piece(self, piece_bytes: bytes) -> list[int]:
        if not piece_bytes:
            return []
        direct = self.bytes_to_rank.get(piece_bytes)
        if direct is not None:
            return [direct + self.num_special]

        parts = [bytes([b]) for b in piece_bytes]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                r = self.bytes_to_rank.get(parts[i] + parts[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]

        return [self.bytes_to_rank[p] + self.num_special for p in parts]

    def encode_text(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in _TEKKEN_ASCII_RE.findall(text):
            ids.extend(self._bpe_piece(piece.encode("utf-8")))
        return ids

    def encode_instruct(self, prompt: str, add_bos: bool = True) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.special_to_id.get("<s>", 1))
        ids.append(self.special_to_id.get("[INST]", 3))
        ids.extend(self.encode_text(prompt))
        ids.append(self.special_to_id.get("[/INST]", 4))
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        out = []
        buf = bytearray()

        def flush_buf():
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid in ids:
            if tid < self.num_special:
                flush_buf()
                if not skip_special:
                    out.append(self.id_to_special.get(tid, f"<SPECIAL_{tid}>"))
            else:
                b = self.id_to_bytes.get(tid)
                if b is not None:
                    buf.extend(b)
        flush_buf()
        return "".join(out)


def _check_schema_units():
    """Fast self-contained verification of NemoChonk paired-layer & math invariants."""
    # 1. Verify official 72-char hybrid_layer_pattern paired-Megatron mapping
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    assert len(pattern) == 72
    assert pattern.count("M") == 32
    assert pattern.count("*") == 8
    assert pattern.count("-") == 4
    assert pattern.count("E") == 28

    # Every 'E' follows either 'M' or '*', so paired index i-1 always has a valid mixer!
    paired_layers = set()
    for pi, ch in enumerate(pattern):
        if ch == "E":
            assert pi > 0 and pattern[pi - 1] in ("M", "*")
            paired_layers.add(pi - 1)
        else:
            paired_layers.add(pi)
    assert len(paired_layers) == 44

    # 2. Verify wide-residual NemoChonk retention & write formulas on negative retention_logits
    max_forget = 0.1
    for rl in (-5.7, -4.8, 0.0, 5.0):
        sig_neg = 1.0 / (1.0 + math.exp(rl))
        ret = 1.0 - max_forget * sig_neg
        assert 1.0 - max_forget <= ret <= 1.0
    # Negative retention_logit (-5.0) => sigmoid(+5.0) ~ 0.9933 => ret ~ 0.9007 (max_forget applied cleanly)
    assert abs((1.0 - 0.1 / (1.0 + math.exp(-5.0))) - 0.900669285) < 1e-6

    # 3. Verify clamped squared ReLU activation
    c = 16.0
    def clamped_relu2(x: float) -> float:
        if x <= 0.0:
            return 0.0
        v = c * math.tanh(x / c)
        return v * v

    assert clamped_relu2(-5.0) == 0.0
    assert clamped_relu2(0.0) == 0.0
    assert abs(clamped_relu2(2.0) - (16.0 * math.tanh(2.0 / 16.0)) ** 2) < 1e-12
    assert clamped_relu2(1e4) <= c * c + 1e-9

    # 4. Verify pure-Python Tekken mini round-trip
    mini_tekken = {
        "config": {"default_vocab_size": 1260, "default_num_special_tokens": 1000},
        "special_tokens": [
            {"rank": 1, "token_str": "<s>", "is_control": True},
            {"rank": 2, "token_str": "</s>", "is_control": True},
            {"rank": 3, "token_str": "[INST]", "is_control": True},
            {"rank": 4, "token_str": "[/INST]", "is_control": True},
        ],
        "vocab": [
            {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii")}
            for i in range(256)
        ] + [
            {"rank": 256, "token_bytes": base64.b64encode(b"th").decode("ascii")},
            {"rank": 257, "token_bytes": base64.b64encode(b"the").decode("ascii")},
            {"rank": 258, "token_bytes": base64.b64encode(b" GPU").decode("ascii")},
        ],
    }
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "tekken.json"
        tp.write_text(json.dumps(mini_tekken), encoding="utf-8")
        tok = TekkenV15Tokenizer(tp)
        sample = "the GPU works! 12345"
        ids = tok.encode_instruct(sample)
        assert ids[0] == 1 and ids[1] == 3 and ids[-1] == 4
        assert tok.decode(ids[2:-1], skip_special=True) == sample


def _run_cli(cli: str, args: list[str]) -> str:
    cmd = [cli] + args
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed rc={proc.returncode}\ncmd={' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return proc.stdout


def _parse_gen_line(stdout: str):
    gen_m = re.search(
        r"GEN\s+rank=\d+\s+prompt=(\d+)\s+hit=\d+\s+gen=(\d+)\s+ttft=([\d.]+)ms\s+"
        r"pf=([\d.]+)\s+tok/s\s+dec=([\d.]+)\s+tok/s\s+spec=(\d+)/(\d+)",
        stdout,
    )
    tok_m = re.search(r"TOKENS=([-\d,]*)", stdout)
    assert gen_m is not None, f"Missing GEN line in:\n{stdout}"
    toks = [int(x) for x in tok_m.group(1).split(",") if x] if tok_m else []
    return {
        "prompt": int(gen_m.group(1)),
        "gen": int(gen_m.group(2)),
        "ttft_ms": float(gen_m.group(3)),
        "pf_tok_s": float(gen_m.group(4)),
        "dec_tok_s": float(gen_m.group(5)),
        "spec_acc": int(gen_m.group(6)),
        "spec_draft": int(gen_m.group(7)),
        "tokens": toks,
    }


def run_live(model_dir: Path, cli: str, probes: int, gen_tokens: int):
    tok = TekkenV15Tokenizer(model_dir / "tekken.json")
    eos_id = tok.special_to_id.get("</s>", 2)

    # 1. Coherent English & coding prompt verification (real weights, real Tekken tokens!)
    prompts = [
        ("Prose", "Explain how matrix multiplication works on GPUs in two sentences."),
        ("Code",  "Write a Python function to compute the nth Fibonacci number iteratively."),
    ]
    print("=== 1. Real-Checkpoint Coherent English & Code Verification ===")
    first_prompt_ids = None
    for label, text in prompts:
        ids = tok.encode_instruct(text)
        if first_prompt_ids is None:
            first_prompt_ids = ids
        ids_csv = ",".join(str(x) for x in ids)
        out = _run_cli(cli, [
            "--model", str(model_dir),
            "--ids", ids_csv,
            "--gen", str(gen_tokens),
            "--eos", str(eos_id),
            "--max-context", "4096",
            "--cuda-graph", "on",
            "--direct-io", "off",
        ])
        res = _parse_gen_line(out)
        decoded = tok.decode(res["tokens"], skip_special=False)
        print(f"[{label}] prompt_toks={len(ids)} gen={res['gen']} dec={res['dec_tok_s']:.2f} tok/s")
        print(f"  Prompt : {text}")
        print(f"  Output : {decoded}")
        assert res["gen"] > 0 and len(decoded.strip()) > 10, f"Empty output for {label}"

    # 2. CUDA Graph ON vs OFF 0-ULP Parity + >=3-Probe Median AR Decode
    print(f"\n=== 2. AR Decode & CUDA Graph ON vs OFF 0-ULP Parity (1 warmup + {probes} probes) ===")
    bench_ids = ",".join(str(x) for x in first_prompt_ids)
    ar_graph_rates = []
    ar_nograph_rates = []
    toks_graph_ref = None
    toks_nograph_ref = None
    for i in range(probes + 1):
        out_g = _run_cli(cli, [
            "--model", str(model_dir), "--ids", bench_ids, "--gen", "64", "--eos", "-1",
            "--max-context", "4096", "--cuda-graph", "on", "--spec", "off", "--direct-io", "off",
        ])
        rg = _parse_gen_line(out_g)
        if toks_graph_ref is None:
            toks_graph_ref = rg["tokens"]
        else:
            assert rg["tokens"] == toks_graph_ref, "Graph ON non-deterministic!"
        if i > 0:
            ar_graph_rates.append(rg["dec_tok_s"])

    for i in range(probes + 1):
        out_ng = _run_cli(cli, [
            "--model", str(model_dir), "--ids", bench_ids, "--gen", "64", "--eos", "-1",
            "--max-context", "4096", "--cuda-graph", "off", "--spec", "off", "--direct-io", "off",
        ])
        rng = _parse_gen_line(out_ng)
        if toks_nograph_ref is None:
            toks_nograph_ref = rng["tokens"]
        else:
            assert rng["tokens"] == toks_nograph_ref, "Graph OFF non-deterministic!"
        if i > 0:
            ar_nograph_rates.append(rng["dec_tok_s"])

    assert toks_graph_ref == toks_nograph_ref, (
        f"CUDA Graph ON vs OFF mismatch!\nON ={toks_graph_ref[:16]}\nOFF={toks_nograph_ref[:16]}"
    )
    med_ar_g = statistics.median(ar_graph_rates)
    med_ar_ng = statistics.median(ar_nograph_rates)
    print(f"  CUDA Graph ON  median AR = {med_ar_g:.2f} tok/s (probes={ar_graph_rates})")
    print(f"  CUDA Graph OFF median AR = {med_ar_ng:.2f} tok/s (probes={ar_nograph_rates})")
    print(f"  Graph ON == Graph OFF: PASS (64/64 exact 0-ULP token parity)")

    # 3. Native MTP-3 >=3-Probe Median + Acceptance Rate + 0-ULP AR==MTP-3 Parity (Prose & Code)
    print(f"\n=== 3. Native MTP-3 Decode & 0-ULP AR == MTP-3 Parity (1 warmup + {probes} probes) ===")
    code_ids = ",".join(str(x) for x in tok.encode_instruct(prompts[1][1]))
    for bench_label, b_ids, gen_len, ref_toks in [
        ("Prose", bench_ids, 64, toks_graph_ref),
        ("Code",  code_ids, 128, None),
    ]:
        mtp_rates = []
        mtp_acc_rates = []
        ar_code_rate = med_ar_g
        for i in range(probes + 1):
            args = [
                "--model", str(model_dir), "--ids", b_ids, "--gen", str(gen_len), "--eos", "-1",
                "--max-context", "4096", "--cuda-graph", "on", "--spec", "mtp", "--draft-k", "3",
                "--direct-io", "off",
            ]
            if i == 0:
                args.append("--spec-parity")
            out_m = _run_cli(cli, args)
            rm = _parse_gen_line(out_m)
            if i == 0:
                assert "parity=PASS" in out_m, f"MTP-3 --spec-parity FAILED ({bench_label})!\n{out_m}"
                sp_m = re.search(r"ar_dec=([\d.]+)\s+tok/s", out_m)
                if sp_m:
                    ar_code_rate = float(sp_m.group(1))
            if ref_toks is not None:
                assert rm["tokens"] == ref_toks, (
                    f"MTP-3 != AR mismatch ({bench_label})!\nAR ={ref_toks[:16]}\nMTP={rm['tokens'][:16]}"
                )
            else:
                ref_toks = rm["tokens"]
            if i > 0:
                mtp_rates.append(rm["dec_tok_s"])
                acc_pct = (100.0 * rm["spec_acc"] / rm["spec_draft"]) if rm["spec_draft"] > 0 else 0.0
                mtp_acc_rates.append((rm["spec_acc"], rm["spec_draft"], acc_pct))

        med_mtp = statistics.median(mtp_rates)
        med_acc = statistics.median([x[2] for x in mtp_acc_rates])
        print(f"  [{bench_label}] Native MTP-3 median = {med_mtp:.2f} tok/s (probes={mtp_rates}, speedup={med_mtp / ar_code_rate:.2f}x vs AR {ar_code_rate:.2f})")
        print(f"  [{bench_label}] Acceptance rate     = {med_acc:.1f}% (samples={mtp_acc_rates})")
        print(f"  [{bench_label}] AR == MTP-3 parity  = PASS ({gen_len}/{gen_len} exact 0-ULP token parity)")

    # 4. PF2048 >=3-Probe Median
    print(f"\n=== 4. PF2048 Prefill Benchmark (1 warmup + {probes} probes) ===")
    pf_rates = []
    for i in range(probes + 1):
        out_pf = _run_cli(cli, [
            "--model", str(model_dir), "--ids", bench_ids, "--prompt-len", "2048", "--gen", "1",
            "--eos", "-1", "--max-context", "4096", "--cuda-graph", "on", "--spec", "off", "--direct-io", "off",
        ])
        rpf = _parse_gen_line(out_pf)
        if i > 0:
            pf_rates.append(rpf["pf_tok_s"])
    med_pf = statistics.median(pf_rates)
    print(f"  PF2048 median = {med_pf:.1f} tok/s (probes={pf_rates})")
    print("\nALL LIVE MISTRAL-5-NANO-95B-A7B SILICON CHECKS PASSED 100%!")


class M5AdaptiveMtpState:
    """Reference mirror of C++ M5AdaptiveMtpState / m5_mtp_choose_k / m5_mtp_observe (Rule-0, ZERO hard cap)."""

    def __init__(self):
        self.cur_k = 0
        self.full_streak = 0
        self.low_streak = 0
        self.ema_rate = 0.5
        self.total_steps = 0
        self.total_drafted = 0
        self.total_accepted = 0

    def reset(self):
        self.__init__()


def m5_mtp_choose_k(st: M5AdaptiveMtpState, max_depth: int, env_override_k: int = 0, seed_k: int = 0) -> int:
    if max_depth <= 0:
        return 0
    if env_override_k > 0:
        k = min(env_override_k, max_depth)
        st.cur_k = k
        return k
    if st.cur_k == 0:
        def_seed = seed_k if seed_k > 0 else (2 if max_depth >= 2 else 1)
        st.cur_k = min(def_seed, max_depth)
    st.cur_k = max(1, min(st.cur_k, max_depth))
    return st.cur_k


def m5_mtp_observe(st: M5AdaptiveMtpState, k_used: int, n_accepted: int, max_depth: int) -> None:
    if k_used <= 0 or max_depth <= 0:
        return
    n_accepted = max(0, min(n_accepted, k_used))
    st.total_steps += 1
    st.total_drafted += k_used
    st.total_accepted += n_accepted
    rate = float(n_accepted) / float(k_used)
    st.ema_rate = rate if st.total_steps == 1 else (0.65 * st.ema_rate + 0.35 * rate)

    if n_accepted == k_used:
        st.full_streak += 1
        st.low_streak = 0
        if st.full_streak >= 2 and st.cur_k < max_depth:
            st.cur_k += 1
            st.full_streak = 0
    elif n_accepted == 0:
        st.full_streak = 0
        st.low_streak += 1
        if st.cur_k > 1:
            st.cur_k = 1 if (st.cur_k > 2 and st.ema_rate < 0.35) else (st.cur_k - 1)
    elif rate < 0.45:
        st.full_streak = 0
        st.low_streak += 1
        if st.low_streak >= 2 and st.cur_k > 1:
            st.cur_k -= 1
            st.low_streak = 0
    else:
        st.full_streak = 0
        st.low_streak = 0
    st.cur_k = max(1, min(st.cur_k, max_depth))


def _check_adaptive_mtp_units():
    # 1. Seed at 2 when max_depth >= 2, seed at 1 when max_depth == 1
    st1 = M5AdaptiveMtpState()
    assert m5_mtp_choose_k(st1, 1) == 1
    st = M5AdaptiveMtpState()
    assert m5_mtp_choose_k(st, 3) == 2

    # 2. Hard prose: immediate step-down to K=1 on 0 accepted (avoids K=3 latency dip!)
    m5_mtp_observe(st, 2, 0, 3)
    assert m5_mtp_choose_k(st, 3) == 1

    # 3. Code regime: climbs dynamically 1 -> 2 -> 3 on sustained full accepts
    m5_mtp_observe(st, 1, 1, 3)
    assert m5_mtp_choose_k(st, 3) == 1
    m5_mtp_observe(st, 1, 1, 3)
    assert m5_mtp_choose_k(st, 3) == 2
    m5_mtp_observe(st, 2, 2, 3)
    m5_mtp_observe(st, 2, 2, 3)
    assert m5_mtp_choose_k(st, 3) == 3

    # 4. Sustained low partial acceptance (1/3 < 0.45) steps back down 3 -> 2
    m5_mtp_observe(st, 3, 1, 3)
    assert m5_mtp_choose_k(st, 3) == 3
    m5_mtp_observe(st, 3, 1, 3)
    assert m5_mtp_choose_k(st, 3) == 2

    # 5. Rule-0 ZERO hard cap: when mtp_depth > 3 (e.g. 8), ladder climbs freely up to 8!
    st_uncapped = M5AdaptiveMtpState()
    assert m5_mtp_choose_k(st_uncapped, 8) == 2
    for target_k in range(3, 9):
        cur = m5_mtp_choose_k(st_uncapped, 8)
        m5_mtp_observe(st_uncapped, cur, cur, 8)
        m5_mtp_observe(st_uncapped, cur, cur, 8)
        assert m5_mtp_choose_k(st_uncapped, 8) == target_k

    # 6. Explicit BE_M5_MTP_K override respected and bounded only by max_depth
    assert m5_mtp_choose_k(st_uncapped, 8, env_override_k=3) == 3
    assert m5_mtp_choose_k(st_uncapped, 3, env_override_k=5) == 3

    # 7. Seed hint only seeds starting depth, never hard-caps climb
    st_seed = M5AdaptiveMtpState()
    assert m5_mtp_choose_k(st_seed, 5, seed_k=1) == 1
    for expected in (2, 3, 4, 5):
        cur = m5_mtp_choose_k(st_seed, 5, seed_k=1)
        m5_mtp_observe(st_seed, cur, cur, 5)
        m5_mtp_observe(st_seed, cur, cur, 5)
        assert m5_mtp_choose_k(st_seed, 5, seed_k=1) == expected


def main():
    parser = argparse.ArgumentParser(description="Mistral-5 (NemoChonk) schema & live parity test.")
    parser.add_argument("--live", action="store_true", help="Run live checkpoint verification via be_infer_cli.")
    parser.add_argument("--model", type=str, default="/tmp/be_tmp_m5nano", help="Model directory.")
    parser.add_argument("--cli", type=str, default="/tmp/be_w21b_bld/be_infer_cli", help="Path to be_infer_cli.")
    parser.add_argument("--probes", type=int, default=3, help="Number of timed probes (after 1 warmup).")
    parser.add_argument("--gen", type=int, default=256, help="Tokens to generate for English/code verification.")
    args = parser.parse_args()

    _check_schema_units()
    _check_adaptive_mtp_units()
    if args.live:
        run_live(Path(args.model), args.cli, args.probes, args.gen)
    else:
        print("spark_mistral5_parity: PASS (unit)")


if __name__ == "__main__":
    main()
