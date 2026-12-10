#!/usr/bin/env bash
# Build and run the Stage 3 vector validation program (vtest.s)
# on risky, and report pass/fail.
#
# Usage: tests/differential/vector/run-vtest.sh
#
# Prerequisites: xPack riscv-none-elf toolchain on PATH (see
# tests/differential/fetch-toolchain.sh), rv64-emu built
# (cargo build -p rv-cli, or set RV64_EMU). The script finds the
# tohost address with riscv-none-elf-nm and runs
#   rv64-emu --system --tohost <addr> vtest.elf
# Exit 0 when the program writes 1 (pass) to tohost.
set -u
cd "$(dirname "$0")/../../.." || exit 1

TCBIN="${TCBIN:-$HOME/workspace/scratch/xpack-riscv-none-elf-gcc-15.2.0-1/bin}"
if [ ! -x "$TCBIN/riscv-none-elf-gcc" ] && [ -d "$HOME/workspace/scratch/tcbin" ]; then
    TCBIN="$HOME/workspace/scratch/tcbin"
fi
export PATH="$TCBIN:$PATH"
EMU="${RV64_EMU:-target/debug/rv64-emu}"
DIR="tests/differential/vector"

if ! command -v riscv-none-elf-gcc >/dev/null 2>&1; then
    echo "run-vtest: riscv-none-elf-gcc not found (set TCBIN)" >&2
    exit 1
fi
if [ ! -x "$EMU" ]; then
    echo "run-vtest: building rv64-emu..." >&2
    cargo build -p rv-cli || exit 1
fi

riscv-none-elf-gcc -march=rv64gcv -mabi=lp64 -nostdlib -T "$DIR/link.ld" \
    -o "$DIR/vtest.elf" "$DIR/vtest.s" || exit 1
TOHOST="$(riscv-none-elf-nm "$DIR/vtest.elf" | awk '$3 == "tohost" { print $1 }')"
if [ -z "$TOHOST" ]; then
    echo "run-vtest: tohost symbol not found" >&2
    exit 1
fi
echo "run-vtest: tohost = 0x$TOHOST"
timeout 30 "$EMU" --system --tohost "0x$TOHOST" "$DIR/vtest.elf"
