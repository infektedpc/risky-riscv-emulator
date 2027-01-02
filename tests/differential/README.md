# Differential testing for risky

Two harnesses live here, plus the fetch scripts that provision
them. Everything runs locally; nothing in this directory is part
of the emulator's behaviour.

## riscv-tests (`run-riscv-tests.sh`) — the working harness

Runs the classic riscv-tests suite (`rv64*-p-*`) under
`rv64-emu --system --tohost`. Each test ELF writes 1 (pass) or
`(n << 1) | 1` (test n failed) to its `tohost` word; the runner
reports PASS/FAIL/ERROR/SKIP per test and a summary line.

    # Toolchain bin dir on PATH for `nm`:
    export PATH=~/workspace/scratch/xpack-riscv-none-elf-gcc-15.2.0-1/bin:$PATH
    ./tests/differential/run-riscv-tests.sh 'rv64*-p-*' ~/workspace/scratch/riscv-tests/isa

Latest result (Stage 2, 2026-12-10; re-verified unchanged in
Stage 3): **210 passed, 27 failed, 0 errors, 0 skipped, 237 run.**
The JIT stage later observed 208/28/1: `rv64ssvnapot-p-napot`
and `rv64si-p-dirty` had regressed on an MPRV fetch-privilege
bug (fixed 2026-12-12, see ROUNDLOG "riscv-tests drifts
diagnosed"); `rv64mi-p-breakpoint` was unchanged. A suite
re-run confirming the return to 210/27/0 is still owed.
The 27 failures are all expected:
26 unimplemented extensions (Zbc clmul/clmulh/clmulr, Zbkb
brev8/pack/packh/packw, Zbkx xperm4/xperm8, Zknh sha256/512
sig/sum, full Zfh fadd/fclass/fcmp/fcvt/fcvt_w/fdiv/fmadd/fmin/
move — risky implements Zfhmin only) and 1 Sdtrig test
(`rv64mi-p-breakpoint`, out of scope for Stage 2). See the Stage 2
ROUNDLOG entry for the bugs this harness found and fixed.

Prerequisites (see `fetch-toolchain.sh`, `fetch-suites.sh`):
the xPack RISC-V GCC 15.2.0-1 and the riscv-tests checkout with
its `env` submodule, built (`make -j4 isa`). Both live under
`$RISKY_SCRATCH` (default `~/workspace/scratch`) and are not
committed.

## Lockstep vs QEMU (`diff.py`) — runner written, comparison owed

Runs one user-mode ELF under `rv64-emu` (user mode) and under
`qemu-riscv64`, comparing exit code, stdout, and stderr byte for
byte. Exit codes: 0 match, 3 mismatch, 2 QEMU/rv64-emu not
available, 1 usage error.

    python3 tests/differential/diff.py <elf> [guest args...]

QEMU is **not installed in this sandbox**, so here the script
reports QEMU as owed and runs the risky side only (a smoke check:
a static hello-world ELF runs under risky with exit 42 and the
expected stdout). The QEMU comparison is owed on the host machine.

QEMU version to use: **QEMU 11.1.0** (11 Aug 2026, the version
the Stage 2 research cites for the RISC-V target). Verify the
release is still current when the comparison is run; any QEMU
>= 10 with `qemu-riscv64` (user mode) and `qemu-system-riscv64`
(system mode) will do for the comparison itself.

## Vector vtest (`vector/run-vtest.sh`) — the RVV 1.0 harness

There is **no vector suite in riscv-tests** (0 `rv64uv` files),
so Stage 3 added its own bare-metal program:
`tests/differential/vector/vtest.s` (+ `link.ld`,
`run-vtest.sh`). It runs 51 numbered checks under
`rv64-emu --system --tohost` (`.` per passed check, `F` +
number on failure), covering vsetvli/vsetvl/vsetivli, unit /
strided / indexed / segment loads and stores, integer and FP
ops, reductions, widening, slides, gathers, masks, vstart
resume, vlm/vsm, vcompress, e16/e8/mf2, vlenb, and the
corrected M-class / shift / FMA / vfsgnj / vfmv / widening-FP
ops. Latest result (Stage 3, 2026-12-10): **51 checks, all
passing** ("tohost pass after 2623 instructions"). Rebuild
`rv64-emu` first (`cargo build -p rv-cli`) — the script only
builds it when the binary is missing, so a stale binary will
silently run old code.

    export PATH=~/workspace/scratch/xpack-riscv-none-elf-gcc-15.2.0-1/bin:$PATH
    ./tests/differential/vector/run-vtest.sh

## Fetch scripts

- `fetch-toolchain.sh` — downloads xPack GNU RISC-V Embedded GCC
  15.2.0-1, extracts it under `$RISKY_SCRATCH`, and creates the
  `riscv64-unknown-elf-*` symlinks in `$RISKY_SCRATCH/tcbin`.
  Idempotent.
- `fetch-suites.sh` — clones `riscv-tests` (+ `env` submodule)
  and `riscv-arch-test` (branch `act4`) under `$RISKY_SCRATCH`
  and builds riscv-tests (`make -j4 isa`). Idempotent.

## Related harnesses

- `tests/riscof/` — the RISCOF DUT plugin (written, not run
  end-to-end; the suite has moved to ACT4).
- `tests/act4/` — the ACT4 DUT files (the forward path; UDB
  config is a draft, Sail is not installed here).
- `crates/rv-linux-user/tests/corpus.rs` — the Rust corpus
  (toolchain-independent, runs in `cargo test`): 14/14, including
  the Stage 2 B and Zacas programs.
