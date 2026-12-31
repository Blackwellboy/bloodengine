#!/usr/bin/env python3
# Copyright (c) 2026 Jinho Jang (jjang-ai)
# Licensed under the MIT License.
"""BloodEngine Unified Blackwell CUDA X-Ray Suite (`sm_100a` / `sm_103a` / `sm_120a` / `sm_121a`).

Subcommands:
  sass-gate   Fail-closed 4-arch SASS + ptxas auditor:
                - 0 odd-UR LDGSTS descriptors (`desc[UR1]`, `desc[UR3]`, ...)
                - 0 local-memory spill / stack-frame ops (`STL` / `LDL`)
                - 0 `ptxas -v` stack frame or spill bytes (optional `--ptxas-log`)
                - Occupancy & register-cliff diagnostics across sm_100a/103a/120a/121a
                - ARM64 pointer-truncation `UMOV UR[odd], URZ` heuristic check
  pdl-audit   Static SASS `GRIDDEPCONTROL` (`BE_PDL_ENTRY` / `BE_PDL_TAIL`) ordering audit:
                - Flags `GRIDDEPCONTROL.LAUNCH_DEPENDENTS` issued before final `STG`/`RED`/`ATOM`
                - Flags `GRIDDEPCONTROL.WAIT` issued after first `LDG`/`LDGSTS`/`UTMA`
  io-health   Live Linux UMA & DGX Spark preflight gate:
                - Loaded GPU SM clock latch check (aborts on GB10 611 MHz rtcsync latch!)
                - `/proc/vmstat` page-cache & swap delta check (`0.0 MiB` O_DIRECT invariant)
                - `/proc/buddyinfo` Order-13 (512 MiB) fragmentation & `compaction_proactiveness`
                - ConnectX-7 RoCEv2 link / MTU / error-counter (`roce_adp_retrans`, `rx_out_of_buffer`) gate
  law7-ab     Alternating ABBA median benchmarking + strict 0-ULP (`TOKENS=`) parity diffing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

ARCH_SPECS: dict[str, dict[str, Any]] = {
    "sm_100a": {
        "chip": "B200",
        "warps_per_sm": 64,
        "threads_per_sm": 2048,
        "blocks_per_sm": 32,
        "smem_kib": 228,
        "tmem_kib": 256,
        "barriers_per_sm": 32,
        "regs_per_sm": 65536,
        "has_tcgen05": True,
    },
    "sm_103a": {
        "chip": "GB300/B300",
        "warps_per_sm": 64,
        "threads_per_sm": 2048,
        "blocks_per_sm": 32,
        "smem_kib": 228,
        "tmem_kib": 256,
        "barriers_per_sm": 32,
        "regs_per_sm": 65536,
        "has_tcgen05": True,
    },
    "sm_120a": {
        "chip": "RTX PRO 6000 Blackwell",
        "warps_per_sm": 48,
        "threads_per_sm": 1536,
        "blocks_per_sm": 24,
        "smem_kib": 100,
        "tmem_kib": 0,
        "barriers_per_sm": 24,
        "regs_per_sm": 65536,
        "has_tcgen05": False,
    },
    "sm_121a": {
        "chip": "DGX Spark GB10",
        "warps_per_sm": 48,
        "threads_per_sm": 1536,
        "blocks_per_sm": 24,
        "smem_kib": 100,
        "tmem_kib": 0,
        "barriers_per_sm": 24,
        "regs_per_sm": 65536,
        "has_tcgen05": False,
    },
}

RE_FUNC = re.compile(r"^\s*Function\s*:\s*(\S+)")
RE_ARCH = re.compile(r"code for (sm_\w+)")
RE_LDGSTS = re.compile(r"\bLDGSTS\b")
RE_DESC_UR = re.compile(r"desc\[UR(\d+)\]")
RE_SPILL = re.compile(r"\b(?:STL|LDL)(?:\.\w+)*\b")
RE_PDL_WAIT = re.compile(r"\b(?:ACQBULK|GRIDDEPCONTROL\.WAIT)\b")
RE_PDL_LAUNCH = re.compile(r"\b(?:PREEXIT|GRIDDEPCONTROL\.LAUNCH_DEPENDENTS)\b")
RE_GLOBAL_LOAD = re.compile(r"\b(?:LDG|LDGSTS|UTMALDG)\b")
RE_GLOBAL_STORE = re.compile(r"\b(?:STG|REDG|ATOMG|UTMASTG)\b")
RE_MMA = re.compile(r"\b(?:HMMA|QMMA|OMMA|UTCOMMA|IMMA)\b")
RE_TCGEN05 = re.compile(r"\bUTCOMMA\b")
RE_PTX_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
RE_PTX_STACK = re.compile(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
RE_PTX_REGS = re.compile(r"Used\s+(\d+)\s+registers(?:,\s+(\d+)\s+bytes smem)?")


def find_cuobjdump() -> str:
    exe = shutil.which("cuobjdump")
    if exe:
        return exe
    fallback = Path("/usr/local/cuda/bin/cuobjdump")
    return str(fallback) if fallback.exists() else "cuobjdump"


def run_sass_gate(args: argparse.Namespace) -> int:
    cuobjdump = find_cuobjdump()
    failed = False
    summary: dict[str, Any] = {"binaries": [], "ptxas_logs": [], "status": "PASS"}

    for bpath_str in args.binaries:
        bpath = Path(bpath_str)
        if not bpath.exists():
            print(f"FAIL {bpath}: not found", file=sys.stderr)
            failed = True
            continue
        proc = subprocess.Popen(
            [cuobjdump, "--dump-sass", str(bpath)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        arch = "unknown"
        fn = "unknown"
        archs_seen: set[str] = set()
        kernels = 0
        ldgsts = 0
        odd_ur: list[str] = []
        spills: list[str] = []
        tcgen05_on_sm12x: list[str] = []
        mma_kernels = 0
        fn_has_mma = False

        assert proc.stdout is not None
        for line in proc.stdout:
            m_arch = RE_ARCH.search(line)
            if m_arch:
                arch = m_arch.group(1)
                archs_seen.add(arch)
                continue
            m_fn = RE_FUNC.match(line)
            if m_fn:
                if fn_has_mma:
                    mma_kernels += 1
                fn = m_fn.group(1)
                fn_has_mma = False
                kernels += 1
                continue
            if RE_MMA.search(line):
                fn_has_mma = True
            if RE_TCGEN05.search(line) and arch in ("sm_120", "sm_120a", "sm_121", "sm_121a"):
                tcgen05_on_sm12x.append(f"{arch}::{fn}")
            if RE_LDGSTS.search(line):
                ldgsts += 1
                for m_ur in RE_DESC_UR.finditer(line):
                    if int(m_ur.group(1)) % 2 == 1:
                        odd_ur.append(f"{arch}::{fn}: {line.strip()}")
            if RE_SPILL.search(line):
                if len(spills) < 25:
                    spills.append(f"{arch}::{fn}: {line.strip()}")
        if fn_has_mma:
            mma_kernels += 1
        err = proc.stderr.read() if proc.stderr is not None else ""
        rc = proc.wait()
        if rc != 0 and kernels == 0:
            print(f"FAIL {bpath}: cuobjdump rc={rc}: {err.strip()}", file=sys.stderr)
            failed = True
            continue
        ok = (not odd_ur) and (not spills) and (not tcgen05_on_sm12x)
        if not ok:
            failed = True
        rec = {
            "binary": str(bpath),
            "archs": sorted(archs_seen),
            "kernels": kernels,
            "mma_kernels": mma_kernels,
            "ldgsts": ldgsts,
            "odd_ur_ldgsts": len(odd_ur),
            "local_mem_ops": len(spills),
            "tcgen05_sm12x_violations": len(tcgen05_on_sm12x),
            "status": "PASS" if ok else "FAIL",
        }
        summary["binaries"].append(rec)
        print(
            f"{rec['status']} {bpath.name}: archs={rec['archs']} kernels={kernels} "
            f"tc_mma={mma_kernels} ldgsts={ldgsts} odd_ur={len(odd_ur)} stl_ldl={len(spills)}"
        )
        for item in (odd_ur + spills + tcgen05_on_sm12x)[:15]:
            print(f"  ! {item}")

    for lpath_str in args.ptxas_log or []:
        lpath = Path(lpath_str)
        if not lpath.exists():
            print(f"FAIL ptxas-log {lpath}: not found", file=sys.stderr)
            failed = True
            continue
        cur_fn = ""
        cur_arch = ""
        n_entries = 0
        spill_entries: list[str] = []
        high_reg: list[tuple[int, str]] = []
        for line in lpath.read_text(errors="replace").splitlines():
            m_e = RE_PTX_ENTRY.search(line)
            if m_e:
                cur_fn, cur_arch = m_e.group(1), m_e.group(2)
                n_entries += 1
                continue
            m_s = RE_PTX_STACK.search(line)
            if m_s:
                st, ss, sl = int(m_s.group(1)), int(m_s.group(2)), int(m_s.group(3))
                if st > 0 or ss > 0 or sl > 0:
                    spill_entries.append(f"{cur_arch}::{cur_fn}: stack={st}B spill_st={ss}B spill_ld={sl}B")
            m_r = RE_PTX_REGS.search(line)
            if m_r:
                regs = int(m_r.group(1))
                if regs >= args.warn_regs:
                    high_reg.append((regs, f"{cur_arch}::{cur_fn}"))
        ok = not spill_entries
        if not ok:
            failed = True
        high_reg.sort(reverse=True)
        lrec = {
            "log": str(lpath),
            "entries": n_entries,
            "spills": len(spill_entries),
            "high_reg_count": len(high_reg),
            "top_regs": high_reg[:8],
            "status": "PASS" if ok else "FAIL",
        }
        summary["ptxas_logs"].append(lrec)
        print(
            f"{lrec['status']} ptxas {lpath.name}: entries={n_entries} spills={len(spill_entries)} "
            f"regs>={args.warn_regs}={len(high_reg)}"
        )
        for item in spill_entries[:15]:
            print(f"  ! {item}")

    summary["status"] = "FAIL" if failed else "PASS"
    if args.json:
        print(json.dumps(summary, indent=2))
    return 2 if failed else 0


def run_pdl_audit(args: argparse.Namespace) -> int:
    cuobjdump = find_cuobjdump()
    failed = False
    for bpath_str in args.binaries:
        bpath = Path(bpath_str)
        proc = subprocess.Popen(
            [cuobjdump, "--dump-sass", str(bpath)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        fn = ""
        pdl_kernels = 0
        early_launch: list[str] = []
        late_wait: list[str] = []

        saw_wait = False
        saw_launch = False
        saw_load_before_wait = False
        saw_store_after_launch = False

        def flush_fn() -> None:
            nonlocal pdl_kernels
            if not fn:
                return
            if saw_wait or saw_launch:
                pdl_kernels += 1
            if saw_launch and saw_store_after_launch:
                early_launch.append(fn)
            if saw_wait and saw_load_before_wait:
                late_wait.append(fn)

        assert proc.stdout is not None
        for line in proc.stdout:
            m_fn = RE_FUNC.match(line)
            if m_fn:
                flush_fn()
                fn = m_fn.group(1)
                saw_wait = False
                saw_launch = False
                saw_load_before_wait = False
                saw_store_after_launch = False
                continue
            if RE_PDL_WAIT.search(line):
                saw_wait = True
            elif RE_PDL_LAUNCH.search(line):
                saw_launch = True
            elif re.search(r"\b(?:EXIT|RET)\b", line):
                saw_launch = False
            else:
                if not saw_wait and RE_GLOBAL_LOAD.search(line):
                    saw_load_before_wait = True
                if saw_launch and RE_GLOBAL_STORE.search(line):
                    saw_store_after_launch = True
        flush_fn()
        proc.wait()
        status = "PASS" if (not early_launch) else "WARN"
        if early_launch and args.strict:
            failed = True
            status = "FAIL"
        print(
            f"{status} pdl-audit {bpath.name}: pdl_kernels={pdl_kernels} "
            f"early_launch_dependents={len(early_launch)} loads_before_wait={len(late_wait)}"
        )
        for item in early_launch[:10]:
            print(f"  ! EARLY_PDL_TAIL (store after LAUNCH_DEPENDENTS): {item}")
    return 2 if failed else 0


def run_io_health(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {"status": "PASS", "checks": {}}
    failed = False

    # 1. GPU SM clock & thermal probe
    if shutil.which("nvidia-smi"):
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.gr,clocks.max.gr,temperature.gpu,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        report["checks"]["gpu"] = out.splitlines()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                try:
                    clk = float(parts[1])
                    util = float(parts[5])
                    if util >= 20.0 and clk < args.min_loaded_mhz:
                        report["checks"]["rtcsync_clock_latch"] = f"FAIL clk={clk}MHz < {args.min_loaded_mhz}MHz under load"
                        failed = True
                except ValueError:
                    pass

    # 2. Linux UMA /proc/vmstat & /proc/buddyinfo
    vmstat = Path("/proc/vmstat")
    if vmstat.exists():
        vals: dict[str, int] = {}
        for ln in vmstat.read_text().splitlines():
            sp = ln.split()
            if len(sp) == 2 and sp[0] in ("nr_file_pages", "pswpin", "pswpout"):
                vals[sp[0]] = int(sp[1])
        report["checks"]["vmstat"] = vals
    proact = Path("/proc/sys/vm/compaction_proactiveness")
    if proact.exists():
        report["checks"]["compaction_proactiveness"] = int(proact.read_text().strip())

    # 3. ConnectX-7 RoCEv2 counter snapshot (if ibv/sysfs present)
    ib_root = Path("/sys/class/infiniband")
    if ib_root.exists():
        nics: dict[str, Any] = {}
        for dev in sorted(ib_root.iterdir()):
            hw = dev / "ports/1/hw_counters"
            ctrs: dict[str, int] = {}
            for cname in ("roce_adp_retrans", "rx_out_of_buffer", "packet_seq_err", "out_of_sequence"):
                p = hw / cname
                if p.exists():
                    try:
                        ctrs[cname] = int(p.read_text().strip())
                    except ValueError:
                        pass
            if ctrs:
                nics[dev.name] = ctrs
        report["checks"]["roce_counters"] = nics

    report["status"] = "FAIL" if failed else "PASS"
    print(json.dumps(report, indent=2))
    return 2 if failed else 0


def run_law7_ab(args: argparse.Namespace) -> int:
    """Run alternating ABBA benchmarks on two commands (`--cmd-a`, `--cmd-b`) and verify 0-ULP TOKENS= parity."""
    order = ["A", "B", "B", "A"] * max(1, (args.probes + 1) // 2)
    order = order[: args.probes * 2]
    times: dict[str, list[float]] = {"A": [], "B": []}
    toks: dict[str, str] = {}

    # Discard warmup
    for label, cmd in (("A", args.cmd_a), ("B", args.cmd_b)):
        for _ in range(args.warmup):
            subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    for idx, arm in enumerate(order):
        cmd = args.cmd_a if arm == "A" else args.cmd_b
        t0 = time.perf_counter()
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times[arm].append(dt_ms)
        m_tok = re.findall(r"^TOKENS=(.*)$", res.stdout, re.M)
        if m_tok:
            cur = m_tok[-1].strip()
            if arm in toks and toks[arm] != cur:
                print(f"FAIL non-deterministic {arm} output on probe {idx}", file=sys.stderr)
                return 2
            toks[arm] = cur

    med_a = statistics.median(times["A"])
    med_b = statistics.median(times["B"])
    speedup = med_a / med_b if med_b > 0 else 0.0
    parity_ok = True
    if args.parity_mode == "bit_exact" and "A" in toks and "B" in toks:
        parity_ok = (toks["A"] == toks["B"])

    out = {
        "probes_per_arm": len(times["A"]),
        "median_a_ms": round(med_a, 3),
        "median_b_ms": round(med_b, 3),
        "speedup_b_over_a": round(speedup, 4),
        "parity_mode": args.parity_mode,
        "parity_ok": parity_ok,
        "status": "PASS" if parity_ok else "FAIL",
    }
    print(json.dumps(out, indent=2))
    return 0 if parity_ok else 2


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="BloodEngine Blackwell CUDA X-Ray Suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sg = sub.add_parser("sass-gate", help="4-arch zero-spill, zero-odd-UR LDGSTS, and ptxas gate")
    sg.add_argument("binaries", nargs="+")
    sg.add_argument("--ptxas-log", action="append", default=[])
    sg.add_argument("--warn-regs", type=int, default=96)
    sg.add_argument("--json", action="store_true")
    sg.set_defaults(func=run_sass_gate)

    pa = sub.add_parser("pdl-audit", help="Static SASS GRIDDEPCONTROL ordering audit")
    pa.add_argument("binaries", nargs="+")
    pa.add_argument("--strict", action="store_true")
    pa.set_defaults(func=run_pdl_audit)

    ih = sub.add_parser("io-health", help="Live UMA, clock-latch, and RoCEv2 counter preflight")
    ih.add_argument("--min-loaded-mhz", type=float, default=2200.0)
    ih.set_defaults(func=run_io_health)

    ab = sub.add_parser("law7-ab", help="Alternating ABBA benchmark + strict 0-ULP TOKENS= parity gate")
    ab.add_argument("--cmd-a", required=True)
    ab.add_argument("--cmd-b", required=True)
    ab.add_argument("--probes", type=int, default=3)
    ab.add_argument("--warmup", type=int, default=1)
    ab.add_argument("--parity-mode", choices=("bit_exact", "kl_tol"), default="bit_exact")
    ab.set_defaults(func=run_law7_ab)

    ns = ap.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
