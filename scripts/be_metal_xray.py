#!/usr/bin/env python3
"""BloodEngine Metal X-Ray — Apple Silicon (M1-M5) Kernel Forensics & 6-Codec Optimizer Bridge.

Adapts `jasontitus/metal-xray` (AIR LLVM-IR analyzer, live hardware PSO reflection,
Metal 4.0/4.1 NAX seam auditor, and zero-Xcode `libmetal_dispatch_prof.dylib` swizzler)
directly to BloodEngine's embedded Metal shaders (`native/metal/*.{h,mm}`), MLX
`mx.fast.metal_kernel` snippets, and standalone `.metal` files across six codec families:

  1. `gguf`   — 31-codec GGUF (`Q4_0..Q8_0`, `Q2_K..Q6_K`, `IQ1..IQ4`, `TQ1/2`, `BeIqGrids`)
  2. `janght` — Mixed 3D MoE (`JANGT` 1.0-3.0b H128 trellis + `JANGH2` H32 OddCubicV2)
  3. `jang`   — Affine 2-8b (`g32/64/128`, `JANG_4M/6M/4D/2D-CRACK`, `JANGH2/3/4`)
  4. `mlx`    — Headerless MLX `mx.fast.metal_kernel` / `vmlx` / `vmlx-swift` shaders
  5. `nvfp4`  — `NVFP4` (`E2M1 + UE4M3 g16`) & `MXFP4` (`E2M1 + UE8M0 g32`)
  6. `exl3`   — `EXL3` (`MUL1`/`MCG`/`QTIP` 16x16 trellis, `H_256` 1D embed, 128-ngram)

Zero external pip dependencies; requires Python 3.9+, CommandLineTools (`clang++`),
and a local checkout of `metal-xray` (auto-discovered via `METAL_XRAY_HOME`,
`~/.local/share/metal-xray`, or `PYTHONPATH`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any


def _ensure_metal_xray_on_path() -> Path | None:
    """Locate `metal_xray` package without requiring pip install."""
    candidates: list[Path] = []
    env_home = os.environ.get("METAL_XRAY_HOME", "").strip()
    if env_home:
        candidates.append(Path(env_home).expanduser() / "src")
        candidates.append(Path(env_home).expanduser())
    candidates.extend([
        Path.home() / ".local" / "share" / "metal-xray" / "src",
        Path("/tmp/be_w7a/metal-xray/src"),
    ])
    for cand in candidates:
        if (cand / "metal_xray" / "__init__.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            return cand
    try:
        import metal_xray  # type: ignore  # noqa: F401
        return Path(metal_xray.__file__).resolve().parent.parent
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Embedded MSL Raw-String Extractor (`R"MSL(...)MSL"`, `@R"(...)"`, etc.)
# ---------------------------------------------------------------------------

_RAW_STR_START_RE = re.compile(
    r'(?:static\s+const\s+char\s*\*\s*(?P<cname>[A-Za-z_]\w*)\s*=\s*|NSString\s*\*\s*(?P<oname>[A-Za-z_]\w*)\s*=\s*@)R"(?P<delim>[A-Za-z0-9_]*)\('
)
_KERNEL_DEF_RE = re.compile(
    r'(?:\bkernel|__kernel|\[\[\s*kernel\s*\]\])\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\('
)


def extract_embedded_msl(src_path: Path) -> list[dict[str, Any]]:
    """Extract all C++/Obj-C++ embedded MSL raw strings from `src_path`."""
    text = src_path.read_text(encoding="utf-8", errors="replace")
    blocks: list[dict[str, Any]] = []
    pos = 0
    while True:
        m = _RAW_STR_START_RE.search(text, pos)
        if not m:
            break
        name = m.group("cname") or m.group("oname") or f"block_{len(blocks)}"
        delim = m.group("delim") or ""
        end_tok = f'){delim}"'
        body_start = m.end()
        body_end = text.find(end_tok, body_start)
        if body_end < 0:
            break
        start_line = text.count("\n", 0, body_start) + 1
        body = text[body_start:body_end]
        kernels = _KERNEL_DEF_RE.findall(body)
        uses_m4 = bool(
            re.search(r"\b(?:matmul2d|cooperative_tensor|tensor_inline|MetalPerformancePrimitives)\b", body)
        )
        blocks.append({
            "name": name,
            "source_file": str(src_path),
            "start_line": start_line,
            "kernels": kernels,
            "uses_metal4": uses_m4,
            "metal_std": "metal4.0" if uses_m4 else "metal3.2",
            "msl": body,
        })
        pos = body_end + len(end_tok)
    return blocks


def extract_repo_msl(metal_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Extract all BloodEngine Metal shader translation units to `out_dir/*.metal`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    src_files = sorted(p for p in metal_dir.iterdir() if p.is_file() and p.suffix in (".h", ".mm"))
    for fp in src_files:
        for blk in extract_embedded_msl(fp):
            if not blk["kernels"]:
                continue
            out_file = out_dir / f"{fp.stem}__{blk['name']}.metal"
            msl_src = blk["msl"]
            if "#include <metal_stdlib>" not in msl_src:
                msl_src = "#include <metal_stdlib>\nusing namespace metal;\n" + msl_src
            out_file.write_text(msl_src, encoding="utf-8")
            rec = dict(blk)
            rec.pop("msl", None)
            rec["metal_path"] = str(out_file)
            manifest.append(rec)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 6-Codec Classifier & Custom BloodEngine Silicon Forensic Rules
# ---------------------------------------------------------------------------

CODEC_PATTERNS: dict[str, re.Pattern[str]] = {
    "gguf": re.compile(r"(?:gguf|q4_0|q4_1|q5_0|q5_1|q8_0|q2_k|q3_k|q4_k|q5_k|q6_k|iq1|iq2|iq3|iq4|tq1|tq2|be_iq)", re.I),
    "janght": re.compile(r"(?:jangt|_jt\b|_jt_|_jh\b|_jh_|jangh|fwht32|rot128|moe_r1_gu_jt|moe_r1_dn_jh|moe_dedup_gu_jt|moe_dedup_dn_jh)", re.I),
    "jang": re.compile(r"(?:_aff\b|_aff_|affine|qmm_aff|qmm_simd|moe_r1_.*aff|moe_dedup_.*aff|moe_bat_.*aff|hc_bm16_down_aff)", re.I),
    "mlx": re.compile(r"(?:mlx_|vmlx_|metal_kernel)", re.I),
    "nvfp4": re.compile(r"(?:nvfp4|mxfp4|fp4|e2m1|nf4|mxfp8)", re.I),
    "exl3": re.compile(r"(?:exl3|trellis|mul1|mcg)", re.I),
}

SUBSYSTEM_PATTERNS: dict[str, re.Pattern[str]] = {
    "gdn_ssm": re.compile(r"(?:gdn|ssm|conv1d|wy32|recur|shortconv|kda|mamba)", re.I),
    "sdpa_qsa": re.compile(r"(?:sdpa|attn|qsa|mla|kv_|qknorm|rope)", re.I),
    "mhc_norm": re.compile(r"(?:_hc_|mhc|rmsnorm|norm_ubar|hc_bm16|hc_prep)", re.I),
    "dflash2_mtp": re.compile(r"(?:df2|dflash|mtp|markov_tree|gather_taps|top16)", re.I),
    "dense_bf16": re.compile(r"(?:gemm_bf16|bf16_bm16|matvec_bf16)", re.I),
}


def classify_kernel(name: str) -> tuple[str, str]:
    """Return `(codec_family, subsystem)` for a kernel symbol name."""
    codec = "other"
    for cname, pat in CODEC_PATTERNS.items():
        if pat.search(name):
            codec = cname
            break
    subsys = "other"
    for sname, pat in SUBSYSTEM_PATTERNS.items():
        if pat.search(name):
            subsys = sname
            break
    return codec, subsys


def extract_kernel_body(msl_source: str, func_name: str) -> str:
    """Slice a single kernel function definition from a multi-kernel `.metal` source."""
    pat = re.compile(
        rf"(?:\bkernel|__kernel|\[\[\s*kernel\s*\]\])\s+void\s+{re.escape(func_name)}\s*\("
    )
    m = pat.search(msl_source)
    if not m:
        return ""
    brace_open = msl_source.find("{", m.end())
    if brace_open < 0:
        return ""
    depth = 0
    i = brace_open
    n = len(msl_source)
    while i < n:
        ch = msl_source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return msl_source[m.start() : i + 1]
        i += 1
    return msl_source[m.start() :]


def run_bloodengine_codec_lints(
    func_name: str,
    kernel_body: str,
    air_dict: dict[str, Any],
    chip_family: str,
) -> list[dict[str, str]]:
    """BloodEngine-specific Apple Silicon codec lints layered over `metal-xray` AIR & PSO facts."""
    flags: list[dict[str, str]] = []
    codec, _ = classify_kernel(func_name)

    alloca_b = int(air_dict.get("private_alloca_bytes") or 0)
    if alloca_b > 0:
        flags.append({
            "code": "ALLOCA_ARRAY_DRAM_SPILL",
            "severity": "error",
            "detail": (
                f"private_alloca_bytes={alloca_b} B (runtime-indexed thread-private array spills to uncoalesced DRAM; "
                "specialize bounds constexpr + #pragma clang loop unroll(full) or use scalar registers)."
            ),
        })

    pso_tg = air_dict.get("pso_static_tg_bytes")
    static_tg = pso_tg if pso_tg is not None else int(air_dict.get("static_tg_bytes") or 0)
    if static_tg > 16384:
        flags.append({
            "code": "TG_SRAM_16K_OCCUPANCY_CLIFF",
            "severity": "warning",
            "detail": (
                f"TG SRAM={static_tg:,} B > 16,384 B: drops Apple7/8 to 1 TG/core and shrinks Apple9/10 Dynamic Caching "
                "register/L1 residency. Alias disjoint phases or replace +8 row padding with XOR swizzle."
            ),
        })

    pso_max_t = air_dict.get("pso_max_threads_per_tg")
    if pso_max_t is not None and int(pso_max_t) < 1024:
        flags.append({
            "code": "PSO_REGISTER_THREAD_CAP",
            "severity": "warning",
            "detail": (
                f"pso_max_threads_per_tg={pso_max_t} < 1024: register pressure cap. "
                "On Apple7/8 consider dual-PSO unroll(disable) via `metal-xray pick`; never ship unroll(disable) blindly to M4/M5!"
            ),
        })

    const_lut_b = int(air_dict.get("static_const_lut_bytes") or 0)
    if const_lut_b > 4096 and codec in ("gguf", "exl3", "nvfp4"):
        flags.append({
            "code": "APPLE7_CONST_CACHE_CLIFF",
            "severity": "warning",
            "detail": (
                f"static_const_lut_bytes={const_lut_b:,} B > 4,096 B in `{codec}` kernel: thrashes M1 Apple7 8 KiB constant cache "
                "under divergent lane gather. Keep constant LUTs <= 4 KiB or unpack bitwise in registers."
            ),
        })

    # Wave-7 M5 silicon bug: ct_a + dynamic threadgroup B pointer non-determinism
    if "get_left_input_cooperative_tensor" in kernel_body:
        flags.append({
            "code": "M5_CTA_NONDETERMINISM_BAN",
            "severity": "error",
            "detail": (
                "Uses `get_left_input_cooperative_tensor` (`ct_a`): Wave-7 M5 silicon showed silent non-deterministic "
                "matmul2d outputs with dynamic TG pointers (`unique=3/4`). Use direct `tensor_inline` + `mode::multiply`!"
            ),
        })

    # Codec-specific numerical & performance traps
    if codec == "janght" and re.search(r"\bhalf[24]?\s+acc", kernel_body):
        flags.append({
            "code": "JANGT_FP16_LATTICE_CANCELLATION",
            "severity": "error",
            "detail": "JANGT shifted-lattice weights live in [2.0, 4.0) (+3.0 mean): MUST accumulate in FP32 (`float`), never `half`!",
        })

    if codec == "nvfp4" and ("ue8m0" in kernel_body.lower() or "e8m0" in kernel_body.lower()):
        if re.search(r"\bhalf\s*\([^)]*scale", kernel_body):
            flags.append({
                "code": "MXFP4_UE8M0_FP16_SCALE_OVERFLOW",
                "severity": "error",
                "detail": "MXFP4 `UE8M0` covers 2^-127..2^127 (overflows/underflows FP16!). Multiply in `float` before `bfloat` RNE cast.",
            })

    if codec in ("gguf", "jang", "janght", "nvfp4", "exl3"):
        max_vec = int(air_dict.get("max_vec_load_bytes") or 0)
        strided = int(air_dict.get("loop_strided_or_gather_loads") or 0)
        if 0 < max_vec < 8 and strided > 0:
            flags.append({
                "code": "SUB_64B_COALESCED_LOAD_RISK",
                "severity": "info",
                "detail": f"max_vec_load_bytes={max_vec} B with {strided} strided/gather loop loads; consider uint2/uint4 or packed_uint2 vector loads.",
            })

    if "atomic_fetch_add" in kernel_body and re.search(r"(?:topk|sparse|qsa|dsa|index)", func_name, re.I):
        flags.append({
            "code": "ATOMIC_INDEX_NONDETERMINISM",
            "severity": "warning",
            "detail": "Global/TG atomic index scatter in sparse/top-k path can break 0-ULP SpecDec parity; post-sort indices or use simd_prefix_exclusive_sum.",
        })

    return flags


# ---------------------------------------------------------------------------
# Subcommand: `audit` (AIR Forensics + Hardware PSO Reflection + Metal 4 Audit)
# ---------------------------------------------------------------------------

def cmd_audit(args: argparse.Namespace) -> int:
    if not os.environ.get("DEVELOPER_DIR") and Path("/Applications/Xcode.app/Contents/Developer").is_dir():
        os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
    mx_root = _ensure_metal_xray_on_path()
    if mx_root is None:
        print("Error: metal-xray package not found. Set METAL_XRAY_HOME or install to ~/.local/share/metal-xray.", file=sys.stderr)
        return 2

    from metal_xray.air_analyzer import compile_msl_to_air, parse_air_llvm_ir
    from metal_xray.autotuner import reflect_pso_local
    from metal_xray.chip_profiles import resolve_chip_profile
    from metal_xray.metal4_audit import audit_metal4_kernel_seams

    chip = resolve_chip_profile(args.chip)
    metal_dir = Path(args.metal_dir).expanduser().resolve()
    work_dir = Path(args.extract_dir).expanduser().resolve() if args.extract_dir else Path(tempfile.mkdtemp(prefix="be_metal_xray_"))
    manifest = extract_repo_msl(metal_dir, work_dir)

    name_re = re.compile(args.match, re.I) if args.match else None
    codec_filter = args.codec.lower()
    rows: list[dict[str, Any]] = []

    for unit in manifest:
        metal_path = Path(unit["metal_path"])
        msl_src = metal_path.read_text(encoding="utf-8")
        selected = []
        for kname in unit["kernels"]:
            codec, subsys = classify_kernel(kname)
            if codec_filter != "all" and codec != codec_filter and subsys != codec_filter:
                continue
            if name_re and not name_re.search(kname):
                continue
            selected.append((kname, codec, subsys))
        if not selected:
            continue

        metal_std = "metal4.0" if unit["uses_metal4"] else "metal3.2"
        # Compile the translation unit to AIR IR once!
        air_text, backend_tag, air_err = compile_msl_to_air(
            msl_src,
            metal_std=metal_std,
            fast_math=True,
        )

        # Reflect ALL selected kernels in this translation unit in one hardware compile!
        pso_by_name: dict[str, dict[str, Any]] = {}
        if args.reflect_pso:
            try:
                _DEFAULT_FC: dict[str, list[dict[str, Any]]] = {
                    "be_m_exl3_fused_gemv_m1": [
                        {"index": 0, "type": "uint", "value": 4},
                        {"index": 1, "type": "uint", "value": 2},
                    ],
                    "be_m_exl3_trellis_gemv_m1": [
                        {"index": 0, "type": "uint", "value": 4},
                        {"index": 1, "type": "uint", "value": 2},
                    ],
                    "be_m_exl3_trellis_gemv_bm8": [
                        {"index": 0, "type": "uint", "value": 8},
                        {"index": 1, "type": "uint", "value": 2},
                    ],
                    "be_m_exl3_deq_tile_bf16": [
                        {"index": 0, "type": "uint", "value": 8},
                        {"index": 1, "type": "uint", "value": 2},
                    ],
                    "be_m_exl3_deq_row_i8": [
                        {"index": 0, "type": "uint", "value": 8},
                        {"index": 1, "type": "uint", "value": 2},
                    ],
                    "be_m5_deq_gguf_row_i8": [
                        {"index": 0, "type": "uint", "value": 8},
                    ],
                    "be_m3_qmm_aff_h8x8_32x64": [
                        {"index": 0, "type": "uint", "value": 4},
                    ],
                    "be_m3_moe_gu_aff_h8x8": [
                        {"index": 0, "type": "uint", "value": 4},
                    ],
                    "be_m3_moe_dn_aff_h8x8": [
                        {"index": 0, "type": "uint", "value": 4},
                    ],
                }
                cands = []
                for kn, _, _ in selected:
                    cand: dict[str, Any] = {"label": kn, "function_name": kn}
                    if kn in _DEFAULT_FC:
                        cand["constants"] = _DEFAULT_FC[kn]
                    cands.append(cand)
                pso_batch = reflect_pso_local(
                    msl_src,
                    cands,
                    function_name=selected[0][0],
                    metal_std=metal_std,
                    fast_math=True,
                )
                for rec in (pso_batch.get("results") or []):
                    if isinstance(rec, dict) and rec.get("label"):
                        pso_by_name[str(rec["label"])] = rec
            except Exception as exc:
                pso_by_name["_batch_error"] = {"ok": False, "error": str(exc)}

        for kname, codec, subsys in selected:
            kbody = extract_kernel_body(msl_src, kname)
            air_d: dict[str, Any] = {}
            if air_text:
                prof = parse_air_llvm_ir(
                    air_text,
                    function_name=kname,
                    backend_tag=backend_tag,
                    metal_std=metal_std,
                    original_msl=msl_src,
                )
                air_d = prof.to_dict()
            else:
                air_d = {"error": air_err}

            pso_res = pso_by_name.get(kname) or pso_by_name.get("_batch_error") or {}
            if isinstance(pso_res, dict) and pso_res.get("ok"):
                air_d["pso_max_threads_per_tg"] = pso_res.get("pso_max_threads_per_tg", pso_res.get("max_threads_per_tg"))
                air_d["pso_static_tg_bytes"] = pso_res.get("pso_static_tg_bytes", pso_res.get("static_tg_bytes"))
                air_d["pso_simd_width"] = pso_res.get("pso_thread_execution_width", pso_res.get("simd_width"))

            inc_lines = "\n".join(ln for ln in msl_src.splitlines()[:20] if ln.lstrip().startswith(("#include", "using namespace")))
            m4_src = (inc_lines + "\n" + kbody) if kbody else msl_src
            m4_audit = audit_metal4_kernel_seams(
                m4_src,
                metal_std=metal_std,
                chip=chip.chip_id,
            )
            be_flags = run_bloodengine_codec_lints(kname, kbody, air_d, chip.gpu_family)

            rows.append({
                "kernel": kname,
                "unit": f"{Path(unit['source_file']).name}:{unit['name']}",
                "codec": codec,
                "subsystem": subsys,
                "metal_std": metal_std,
                "pso_max_threads": air_d.get("pso_max_threads_per_tg"),
                "pso_tg_bytes": air_d.get("pso_static_tg_bytes", air_d.get("static_tg_bytes", 0)),
                "live_regs_32b": air_d.get("est_live_regs_32b", 0),
                "alloca_bytes": air_d.get("private_alloca_bytes", 0),
                "barriers_loop": air_d.get("barriers_in_loop", 0),
                "max_vec_B": air_d.get("max_vec_load_bytes", 0),
                "strided_loads": air_d.get("loop_strided_or_gather_loads", 0),
                "bank_conflicts": air_d.get("bank_conflict_arrays", []),
                "disjoint_reclaim_B": air_d.get("disjoint_tg_reclaimable_bytes", 0),
                "mma_ops": air_d.get("mma_ops", 0),
                "m4_tensor_ops": air_d.get("metal4_tensor_ops", 0),
                "m4_issues": [i["code"] for i in m4_audit.get("issues", [])],
                "m4_hints": [h["code"] for h in m4_audit.get("optimization_hints", [])],
                "be_flags": be_flags,
                "air_error": air_d.get("error"),
                "pso_error": pso_res.get("error") if pso_res and not pso_res.get("ok") else None,
            })

    if args.format == "json":
        print(json.dumps({"chip": chip.chip_id, "gpu_family": chip.gpu_family, "count": len(rows), "kernels": rows}, indent=2))
    else:
        print(f"# BloodEngine Metal X-Ray Audit — `{chip.display_name}` (`{chip.gpu_family}`, codec=`{codec_filter}`, kernels={len(rows)})\n")
        print("| Kernel | Codec/Sub | Std | PSO MaxT | TG SRAM | LiveRegs | Alloca | LoopBar | VecB | BankConf | Flags / Hints |")
        print("|---|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        for r in rows:
            maxt = str(r["pso_max_threads"]) if r["pso_max_threads"] is not None else "-"
            tg = f"{int(r['pso_tg_bytes'] or 0):,} B"
            bc = ",".join(r["bank_conflicts"]) if r["bank_conflicts"] else "0"
            all_flags = [f["code"] for f in r["be_flags"]] + r["m4_issues"] + r["m4_hints"]
            if r["disjoint_reclaim_B"]:
                all_flags.append(f"DISJOINT_TG_ALIAS({r['disjoint_reclaim_B']}B)")
            fstr = ", ".join(all_flags) if all_flags else "CLEAN"
            print(
                f"| `{r['kernel']}` | `{r['codec']}/{r['subsystem']}` | `{r['metal_std']}` | "
                f"{maxt} | {tg} | {r['live_regs_32b']} | {r['alloca_bytes']} B | "
                f"{r['barriers_loop']} | {r['max_vec_B']} B | {bc} | {fstr} |"
            )
        # Emit detailed flag explanations for any warnings/errors
        flagged = [r for r in rows if r["be_flags"] or r["m4_issues"] or r["m4_hints"]]
        if flagged:
            print("\n## Actionable Findings\n")
            for r in flagged:
                for f in r["be_flags"]:
                    print(f"- **[{f['severity'].upper()}] `{r['kernel']}` (`{f['code']}`)**: {f['detail']}")
                for code in r["m4_issues"] + r["m4_hints"]:
                    print(f"- **[METAL4] `{r['kernel']}` (`{code}`)**")

    return 0


# ---------------------------------------------------------------------------
# Subcommand: `profile` (Zero-Xcode `libmetal_dispatch_prof.dylib` Live Run)
# ---------------------------------------------------------------------------

def cmd_profile(args: argparse.Namespace) -> int:
    if not os.environ.get("DEVELOPER_DIR") and Path("/Applications/Xcode.app/Contents/Developer").is_dir():
        os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
    mx_root = _ensure_metal_xray_on_path()
    if mx_root is None:
        print("Error: metal-xray package not found.", file=sys.stderr)
        return 2

    from metal_xray.dispatch_profile import build_dispatch_profiler_dylib

    dylib = build_dispatch_profiler_dylib()
    with tempfile.TemporaryDirectory(prefix="be_mxray_prof_") as td:
        out_base = Path(td) / "dispatch.json"
        env = os.environ.copy()
        prev_dyld = env.get("DYLD_INSERT_LIBRARIES", "")
        env["DYLD_INSERT_LIBRARIES"] = f"{dylib}:{prev_dyld}" if prev_dyld else str(dylib)
        env["METAL_XRAY_DISPATCH_OUT"] = str(out_base)
        if args.per_op:
            env["MLX_MAX_OPS_PER_BUFFER"] = "1"
        cmd = args.cmd
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            print("Error: provide a command after `--` to profile.", file=sys.stderr)
            return 2
        proc = subprocess.run(cmd, env=env, check=False)
        files = sorted(Path(td).glob("dispatch.json.*"))
        if not files:
            print(f"Error: profiler produced no output (child exit={proc.returncode}).", file=sys.stderr)
            return proc.returncode or 1

        # Aggregate across matching PID JSONs (usually 1)
        merged: dict[str, dict[str, Any]] = {}
        total_gpu_ms = 0.0
        total_dispatches = 0
        dev_name = ""
        for fp in files:
            data = json.loads(fp.read_text(encoding="utf-8"))
            dev_name = dev_name or str(data.get("device_name", ""))
            total_gpu_ms += float(data.get("total_gpu_ms", 0.0))
            total_dispatches += int(data.get("dispatch_count", 0))
            for k in data.get("kernels", []):
                name = str(k.get("name", "<unnamed>"))
                cur = merged.setdefault(name, {
                    "name": name,
                    "calls": 0,
                    "gpu_ms": 0.0,
                    "total_tgs": 0,
                    "has_indirect": False,
                    "max_threads": int(k.get("max_threads_per_tg") or k.get("max_threads") or 0),
                    "static_tg": int(k.get("static_tg_bytes") or k.get("static_tg") or 0),
                    "sample_grid": k.get("sample_grid", [0, 0, 0]),
                    "sample_tg": k.get("sample_tg", [0, 0, 0]),
                })
                cur["calls"] += int(k.get("calls") or 0)
                cur["gpu_ms"] += float(k.get("gpu_ms") or 0.0)
                tgs_val = k.get("total_tgs")
                if tgs_val is None:
                    cur["has_indirect"] = True
                else:
                    cur["total_tgs"] += int(tgs_val)

        ranked = sorted(merged.values(), key=lambda x: x["gpu_ms"], reverse=True)
        by_codec: dict[str, float] = defaultdict(float)
        by_subsys: dict[str, float] = defaultdict(float)
        for r in ranked:
            c, s = classify_kernel(r["name"])
            r["codec"] = c
            r["subsystem"] = s
            by_codec[c] += r["gpu_ms"]
            by_subsys[s] += r["gpu_ms"]

        summary = {
            "device": dev_name,
            "child_exit": proc.returncode,
            "total_gpu_ms": round(total_gpu_ms, 3),
            "total_dispatches": total_dispatches,
            "by_codec_ms": {k: round(v, 3) for k, v in sorted(by_codec.items(), key=lambda kv: -kv[1])},
            "by_subsystem_ms": {k: round(v, 3) for k, v in sorted(by_subsys.items(), key=lambda kv: -kv[1])},
            "top_kernels": ranked[: args.top],
        }
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"\n# BloodEngine Live Metal X-Ray Dispatch Profile (`{dev_name}`, total_gpu={total_gpu_ms:.2f} ms, dispatches={total_dispatches:,})\n")
        print("| Rank | Kernel | Codec/Sub | Calls | GPU ms | Share | MaxT | TG SRAM | Sample Grid x TG |")
        print("|---:|---|---|---:|---:|---:|---:|---:|---|")
        for idx, r in enumerate(ranked[: args.top], 1):
            share = (100.0 * r["gpu_ms"] / total_gpu_ms) if total_gpu_ms > 0 else 0.0
            print(
                f"| {idx} | `{r['name']}` | `{r['codec']}/{r['subsystem']}` | {r['calls']:,} | "
                f"{r['gpu_ms']:.3f} | {share:.1f}% | {r['max_threads']} | {r['static_tg']:,} B | "
                f"{r['sample_grid']} x {r['sample_tg']} |"
            )
        return proc.returncode


# ---------------------------------------------------------------------------
# Subcommand: `extract` (Dump embedded MSL blocks for direct `metal-xray` use)
# ---------------------------------------------------------------------------

def cmd_extract(args: argparse.Namespace) -> int:
    manifest = extract_repo_msl(Path(args.metal_dir).expanduser().resolve(), Path(args.out_dir).expanduser().resolve())
    print(json.dumps({"units": len(manifest), "total_kernels": sum(len(u["kernels"]) for u in manifest), "manifest": manifest}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="BloodEngine Metal X-Ray adapter (GGUF/JANGHT/JANG/MLX/NVFP4/EXL3)")
    sub = p.add_subparsers(dest="subcmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract embedded MSL translation units from native/metal/*.{h,mm}")
    p_ext.add_argument("--metal-dir", default="native/metal")
    p_ext.add_argument("--out-dir", required=True)
    p_ext.set_defaults(func=cmd_extract)

    p_aud = sub.add_parser("audit", help="Run metal-xray AIR + PSO reflection + Metal 4 + 6-codec BloodEngine lints")
    p_aud.add_argument("--metal-dir", default="native/metal")
    p_aud.add_argument("--extract-dir", default="")
    p_aud.add_argument("--chip", default="local")
    p_aud.add_argument("--codec", default="all", choices=("all", "gguf", "janght", "jang", "mlx", "nvfp4", "exl3", "gdn_ssm", "sdpa_qsa", "mhc_norm", "dflash2_mtp", "dense_bf16"))
    p_aud.add_argument("--match", default="", help="Regex substring filter on kernel names")
    p_aud.add_argument("--reflect-pso", action="store_true", help="Reflect live hardware PSO caps on local Mac")
    p_aud.add_argument("--format", default="markdown", choices=("markdown", "json"))
    p_aud.set_defaults(func=cmd_audit)

    p_prof = sub.add_parser("profile", help="Run zero-Xcode DYLD dispatch-profile over any BloodEngine/MLX command")
    p_prof.add_argument("--per-op", action="store_true", help="Set MLX_MAX_OPS_PER_BUFFER=1 for exact single-op MLX CB timing")
    p_prof.add_argument("--top", type=int, default=25)
    p_prof.add_argument("--json-out", default="")
    p_prof.add_argument("cmd", nargs=argparse.REMAINDER)
    p_prof.set_defaults(func=cmd_profile)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
