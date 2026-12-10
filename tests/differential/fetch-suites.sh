#!/bin/sh
# Fetch the test suites the differential harness runs against.
#
# Clones into $RISKY_SCRATCH (default ~/workspace/scratch) — the
# suites are not part of the repo:
#   riscv-tests   (riscv/riscv-tests): the classic riscv-test
#                 environment suite; the runner uses its `isa/`
#                 ELFs. Includes the `env` submodule (riscv-test-env),
#                 which the build needs.
#   riscv-arch-test (riscv-non-isa/riscv-arch-test, branch act4):
#                 the ACT4 framework; the RISCOF-era layout is gone,
#                 so this is the ACT4 source, not a RISCOF suite.
# Then builds riscv-tests (`make -j4 isa`).
#
# Idempotent: skips clones that already exist, pulls nothing.
set -eu

SCRATCH="${RISKY_SCRATCH:-$HOME/workspace/scratch}"
TCBIN="${SCRATCH}/tcbin"

mkdir -p "$SCRATCH"

if [ ! -d "${SCRATCH}/riscv-tests" ]; then
    echo "fetch-suites: cloning riscv-tests"
    git clone --depth 1 https://github.com/riscv/riscv-tests.git "${SCRATCH}/riscv-tests"
    (cd "${SCRATCH}/riscv-tests" && git submodule update --init env)
else
    echo "fetch-suites: riscv-tests already present, skipping clone"
fi

if [ ! -d "${SCRATCH}/riscv-arch-test" ]; then
    echo "fetch-suites: cloning riscv-arch-test (act4)"
    git clone --depth 1 --branch act4 https://github.com/riscv-non-isa/riscv-arch-test.git "${SCRATCH}/riscv-arch-test"
else
    echo "fetch-suites: riscv-arch-test already present, skipping clone"
fi

if [ ! -x "${SCRATCH}/riscv-tests/isa/rv64ui-p-add" ]; then
    echo "fetch-suites: building riscv-tests (needs the toolchain on PATH)"
    if [ ! -d "$TCBIN" ]; then
        echo "fetch-suites: no toolchain symlinks at $TCBIN — run fetch-toolchain.sh first" >&2
        exit 1
    fi
    (cd "${SCRATCH}/riscv-tests" && export PATH="$TCBIN:$PATH" && ./configure --prefix="$SCRATCH/riscv-tests-install" && make -j4 isa)
    echo "fetch-suites: riscv-tests built under ${SCRATCH}/riscv-tests/isa"
else
    echo "fetch-suites: riscv-tests already built, skipping"
fi
