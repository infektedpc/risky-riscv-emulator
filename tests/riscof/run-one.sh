#!/bin/sh
# Run one compiled RISCOF test ELF under rv64-emu and dump its
# signature. Used by riscof_risky.py (and runnable by hand).
#
# usage: run-one.sh <rv64-emu> <elf> <signature-out>
#
# Finds `tohost`, `begin_signature`, and `end_signature` in the ELF
# with nm, then runs:
#   rv64-emu --system --tohost <tohost> \
#            --sig-dump <begin>,<end>,<signature-out> \
#            --max-instructions 10000000 <elf>
# The exit code is rv64-emu's: 0 when the test wrote tohost 1
# (pass), 1 otherwise. Requires the xPack toolchain's nm on PATH
# (tests/differential/fetch-toolchain.sh).
set -eu

EMU="$1"
ELF="$2"
SIG="$3"

tohost=$(riscv64-unknown-elf-nm "$ELF" | awk '$3 == "tohost" {print "0x"$1}')
begin=$(riscv64-unknown-elf-nm "$ELF" | awk '$3 == "begin_signature" {print "0x"$1}')
end=$(riscv64-unknown-elf-nm "$ELF" | awk '$3 == "end_signature" {print "0x"$1}')

if [ -z "$tohost" ] || [ -z "$begin" ] || [ -z "$end" ]; then
    echo "run-one.sh: $ELF is missing tohost/begin_signature/end_signature" >&2
    exit 1
fi

"$EMU" --system --tohost "$tohost" --sig-dump "${begin},${end},${SIG}" \
    --max-instructions 10000000 "$ELF"
