#!/usr/bin/env python3
"""Lockstep differential runner: one user-mode ELF, risky vs QEMU.

Runs the same user-mode ELF under `rv64-emu` (user mode) and under
`qemu-riscv64`, and compares exit code, stdout, and stderr byte for
byte. A mismatch is a real divergence to triage, not a harness bug:
both emulators run the same static ELF with the same arguments.

Usage:
    diff.py [--timeout SECS] [--qemu PATH] [--emu PATH] <elf> [guest args...]

Exit codes: 0 = match, 3 = mismatch, 2 = QEMU (or rv64-emu) not
available, 1 = usage/runner error.

QEMU is not installed in this sandbox, so here the runner reports
QEMU as owed on the host machine instead of faking a comparison. The QEMU
version to use is QEMU 11.1.0 (the version the Stage 2 research
cites; see tests/differential/README.md). The risky side still runs,
so the script also serves as a smoke check of the ELF under risky.
"""

import argparse
import shutil
import subprocess
import sys


def find_emu(explicit):
    if explicit:
        return explicit
    env = shutil.which("rv64-emu")
    if env:
        return env
    import os

    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    cand = os.path.join(here, "target", "debug", "rv64-emu")
    if os.path.isfile(cand):
        return cand
    return None


def run(cmd, timeout):
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--qemu", default=None, help="path to qemu-riscv64")
    ap.add_argument("--emu", default=None, help="path to rv64-emu")
    ap.add_argument("elf")
    ap.add_argument("args", nargs="*", help="guest arguments")
    ns = ap.parse_args()

    emu = find_emu(ns.emu)
    if emu is None:
        print("diff.py: rv64-emu not found (set --emu, or build with cargo build -p rv-cli)",
              file=sys.stderr)
        return 2
    qemu = ns.qemu or shutil.which("qemu-riscv64")
    if qemu is None:
        print("diff.py: qemu-riscv64 not found on PATH.")
        print("diff.py: QEMU comparison is owed on the host machine (QEMU 11.1.0;"
              " see tests/differential/README.md). Running the risky side only:")
        res = run([emu, ns.elf] + ns.args, ns.timeout)
        if res is None:
            print(f"diff.py: risky timed out after {ns.timeout}s", file=sys.stderr)
            return 1
        print(f"diff.py: risky exit={res.returncode} stdout={res.stdout!r} "
              f"stderr={res.stderr!r}")
        return 2

    risky = run([emu, ns.elf] + ns.args, ns.timeout)
    other = run([qemu, ns.elf] + ns.args, ns.timeout)
    if risky is None or other is None:
        who = "risky" if risky is None else "qemu"
        print(f"diff.py: {who} timed out after {ns.timeout}s", file=sys.stderr)
        return 1

    ok = (risky.returncode == other.returncode
          and risky.stdout == other.stdout
          and risky.stderr == other.stderr)
    if ok:
        print(f"diff.py: MATCH {ns.elf} exit={risky.returncode} "
              f"stdout={len(risky.stdout)} bytes stderr={len(risky.stderr)} bytes")
        return 0
    print(f"diff.py: MISMATCH {ns.elf}")
    if risky.returncode != other.returncode:
        print(f"  exit: risky={risky.returncode} qemu={other.returncode}")
    if risky.stdout != other.stdout:
        print(f"  stdout: risky={risky.stdout!r} qemu={other.stdout!r}")
    if risky.stderr != other.stderr:
        print(f"  stderr: risky={risky.stderr!r} qemu={other.stderr!r}")
    return 3


if __name__ == "__main__":
    sys.exit(main())
