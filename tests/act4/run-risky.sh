#!/bin/sh
# ACT4 run wrapper for risky. The framework appends the ELF path
# to run_cmd.txt, so this script receives the ELF as $1.
#
# Finds the `tohost` symbol in the ELF with nm, then runs it under
# rv64-emu in system mode. ACT4 tests are self-checking: the test
# compares its runtime signature against the expected signature
# embedded in the ELF and halts with tohost 1 (pass) or 3 (fail)
# via RVMODEL_HALT_PASS / RVMODEL_HALT_FAIL, so no --sig-dump is
# needed. The test also prints "RVCP-SUMMARY: TEST PASSED" to the
# UART, which the framework reads from this script's stdout.
#
# Exit code is rv64-emu's: 0 on tohost pass, 1 on fail.
# Requires: rv64-emu on PATH (cargo build -p rv-cli) and the
# xPack toolchain's nm on PATH (tests/differential/fetch-toolchain.sh).
# RV64_EMU overrides the emulator path.
set -eu

ELF="$1"
EMU="${RV64_EMU:-rv64-emu}"

tohost=$(riscv64-unknown-elf-nm "$ELF" | awk '$3 == "tohost" {print "0x"$1}')
if [ -z "$tohost" ]; then
    echo "run-risky.sh: $ELF has no tohost symbol" >&2
    exit 1
fi

"$EMU" --system --tohost "$tohost" --max-instructions 10000000 "$ELF"
