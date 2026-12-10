#!/usr/bin/env bash
# Run the riscv-tests `rv64*-p-*` suite on risky and report pass/fail.
#
# Usage:
#   tests/differential/run-riscv-tests.sh [PATTERN] [SUITE_DIR]
#
#   PATTERN    shell glob matched against the test name, e.g.
#              "rv64uzba-p-*" or "rv64ui-p-add". Default: "rv64*-p-*".
#   SUITE_DIR  directory holding the built test ELFs (the `isa/`
#              directory of a riscv-tests build). Default:
#              tests/differential/suites/riscv-tests/isa
#
# How it works: each test ELF is a bare-metal program that ends by
# writing to its `tohost` word (1 = pass, (n << 1) | 1 = test n
# failed, TESTNUM | 1337 = unhandled exception). The runner finds
# the tohost address with `riscv-none-elf-nm` (xPack toolchain, see
# fetch-toolchain.sh) and runs the test under
# `rv64-emu --system --tohost <addr>` (see --tohost in the CLI help
# and the Stage 2 ROUNDLOG entry). The `-v-` (Spike) variants are
# not run: they expect Spike's HTIF, not the proxy-kernel tohost
# protocol. Hypervisor tests are excluded by default: H is not
# implemented yet, so they cannot pass.
#
# Prerequisites (see tests/differential/README.md):
#   * riscv-tests built (fetch-suites.sh, or build it yourself)
#   * the xPack riscv-none-elf toolchain on PATH (for `nm`), or
#     RISCV_NM pointing at an `nm` that understands RISC-V ELFs
#   * rv64-emu built (`cargo build -p rv-cli`, or set RV64_EMU)
#
# Exit code: 0 when every selected test passes, 1 otherwise (also
# 1 when a test times out or the runner itself cannot run).
set -u
cd "$(dirname "$0")/../.." || exit 1

PATTERN="${1:-rv64*-p-*}"
SUITE_DIR="${2:-tests/differential/suites/riscv-tests/isa}"
EMU="${RV64_EMU:-target/debug/rv64-emu}"
NM="${RISCV_NM:-}"
if [ -z "$NM" ]; then
    for cand in riscv-none-elf-nm riscv64-unknown-elf-nm; do
        if command -v "$cand" >/dev/null 2>&1; then NM="$cand"; break; fi
    done
fi
if [ ! -x "$EMU" ]; then
    echo "run-riscv-tests: rv64-emu not found at $EMU (cargo build -p rv-cli, or set RV64_EMU)" >&2
    exit 1
fi
if [ -z "$NM" ]; then
    echo "run-riscv-tests: no riscv nm found (need riscv-none-elf-nm from the xPack toolchain; see fetch-toolchain.sh, or set RISCV_NM)" >&2
    exit 1
fi
if [ ! -d "$SUITE_DIR" ]; then
    echo "run-riscv-tests: suite dir not found: $SUITE_DIR (see fetch-suites.sh)" >&2
    exit 1
fi

pass=0; fail=0; error=0; skipped=0
results="$(mktemp)"
trap 'rm -f "$results"' EXIT

# Shellcheck: glob is unquoted on purpose (PATTERN is a glob).
# shellcheck disable=SC2086
for elf in "$SUITE_DIR"/$PATTERN; do
    [ -e "$elf" ] || continue
    name="$(basename "$elf")"
    case "$name" in
        *.dump|*.o|Makefile*|Makefrag) continue ;;
        hypervisor-*) skipped=$((skipped + 1)); echo "SKIP  $name (H not implemented)" >> "$results"; continue ;;
    esac
    tohost="$("$NM" "$elf" 2>/dev/null | awk '$3 == "tohost" {print $1}')"
    if [ -z "$tohost" ]; then
        error=$((error + 1)); echo "ERROR $name (no tohost symbol)" >> "$results"; continue
    fi
    out="$(timeout 120 "$EMU" --system --tohost "0x$tohost" --max-instructions 10000000 "$elf" 2>&1)"
    code=$?
    if [ $code -eq 0 ]; then
        pass=$((pass + 1)); echo "PASS  $name" >> "$results"
    elif [ $code -eq 124 ]; then
        error=$((error + 1)); echo "ERROR $name (step budget exhausted)" >> "$results"
    else
        fail=$((fail + 1)); echo "FAIL  $name :: $(echo "$out" | head -1)" >> "$results"
    fi
done

sort "$results"
total=$((pass + fail + error))
echo "----"
echo "riscv-tests: $pass passed, $fail failed, $error errors, $skipped skipped, $total run"
[ $fail -eq 0 ] && [ $error -eq 0 ]
