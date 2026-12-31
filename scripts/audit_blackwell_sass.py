#!/usr/bin/env python3
# Copyright (c) 2026 Jinho Jang (jjang-ai)
# Licensed under the MIT License.
"""Blackwell (sm_100a / sm_103a / sm_120a / sm_121a) SASS verifier for BloodEngine.

Inspects compiled CUDA ELF/cubin/fatbin binaries with `cuobjdump --dump-sass` and enforces:
  1. Zero odd uniform-register descriptor operands (`desc[UR1]`, `desc[UR3]`, ...) on
     `LDGSTS` instructions (a CUDA 13.0 ptxas codegen hazard on Blackwell that traps
     with `cudaErrorIllegalInstruction` at runtime).
  2. Zero local-memory register spills or stack-frame stores/loads (`STL` / `LDL`).
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys

RE_FUNC = re.compile(r"^\s*Function\s*:\s*(\S+)")
RE_ARCH = re.compile(r"code for (sm_\w+)")
RE_LDGSTS = re.compile(r"\bLDGSTS\b")
RE_DESC_UR = re.compile(r"desc\[UR(\d+)\]")
RE_SPILL = re.compile(r"\b(?:STL|LDL)(?:\.\w+)*\b")


def find_cuobjdump() -> str:
    exe = shutil.which("cuobjdump")
    if exe:
        return exe
    fallback = Path("/usr/local/cuda/bin/cuobjdump")
    if fallback.exists():
        return str(fallback)
    return "cuobjdump"


def audit_binary(cuobjdump: str, path: Path) -> tuple[int, int, int, list[str], set[str]]:
    proc = subprocess.Popen(
        [cuobjdump, "--dump-sass", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    arch = "unknown"
    archs_seen: set[str] = set()
    fn = "unknown"
    kernels = 0
    ldgsts_total = 0
    odd_ur: list[str] = []
    spill_count = 0
    spills_sample: list[str] = []

    assert proc.stdout is not None
    for line in proc.stdout:
        m_arch = RE_ARCH.search(line)
        if m_arch:
            arch = m_arch.group(1)
            archs_seen.add(arch)
            continue
        m_fn = RE_FUNC.match(line)
        if m_fn:
            fn = m_fn.group(1)
            kernels += 1
            continue
        if RE_LDGSTS.search(line):
            ldgsts_total += 1
            for m_ur in RE_DESC_UR.finditer(line):
                ur = int(m_ur.group(1))
                if ur % 2 == 1:
                    odd_ur.append(f"{arch}::{fn}: {line.strip()}")
        if RE_SPILL.search(line):
            spill_count += 1
            if len(spills_sample) < 15:
                spills_sample.append(f"{arch}::{fn}: {line.strip()}")

    err = proc.stderr.read() if proc.stderr is not None else ""
    rc = proc.wait()
    if rc != 0:
        if kernels == 0 and ("does not contain device code" in err or rc == 255):
            return 0, 0, 0, [], set()
        raise subprocess.CalledProcessError(rc, [cuobjdump, "--dump-sass", str(path)], stderr=err)

    return kernels, ldgsts_total, spill_count, odd_ur + spills_sample, archs_seen


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(f"Usage: {argv[0]} <binary.so|exe> [...]", file=sys.stderr)
        return 2
    cuobjdump = find_cuobjdump()
    failed = False
    tot_kernels = 0
    tot_ldgsts = 0
    tot_odd = 0
    tot_spills = 0
    for arg in argv[1:]:
        p = Path(arg)
        if not p.exists():
            print(f"FAIL {p}: file not found", file=sys.stderr)
            failed = True
            continue
        kernels, ldgsts_total, spill_count, issues, archs = audit_binary(cuobjdump, p)
        odd_issues = [x for x in issues if "LDGSTS" in x]
        tot_kernels += kernels
        tot_ldgsts += ldgsts_total
        tot_odd += len(odd_issues)
        tot_spills += spill_count
        status = "PASS" if (not odd_issues and spill_count == 0) else "FAIL"
        arch_str = ",".join(sorted(archs)) if archs else "none"
        print(
            f"{status} {p.name}: archs=[{arch_str}] kernels={kernels} "
            f"ldgsts={ldgsts_total} odd_ur_ldgsts={len(odd_issues)} local_mem_ops={spill_count}"
        )
        if status == "FAIL":
            failed = True
            for item in issues[:20]:
                print(f"  ! {item}")
    print(
        f"SASS_AUDIT_TOTAL status={'PASS' if not failed else 'FAIL'} "
        f"kernels={tot_kernels} ldgsts={tot_ldgsts} odd_ur_ldgsts={tot_odd} local_mem_ops={tot_spills}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
