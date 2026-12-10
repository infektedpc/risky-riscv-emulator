# ACT4 harness for risky (the forward path)

Upstream riscv-arch-test has moved to the ACT4 Framework, which
replaces the deprecated RISCOF tool. ACT4 generates self-checking
ELFs and needs a UDB configuration file, an `rvmodel_macros.h`,
and a linker script; expected results are computed with the Sail
reference model. This directory holds risky's ACT4 DUT files.

## Files

- `risky-rv64-m/test_config.yaml` — the ACT4 config: compiler,
  UDB config, linker script, DUT include dir, reference model.
- `risky-rv64-m/rvmodel_macros.h` — DUT macros adapted from the
  Spike config: tohost halt (pass 1 / fail 3), NS16550 UART at
  0x10000000, CLINT/PLIC addresses matching risky's map.
- `risky-rv64-m/link.ld` — RAM 128 MiB at 0x80000000, matching the
  emulator; `.text.rvmodel` after `.data` as ACT4 requires.
- `risky-rv64-m/risky-rv64-m.yaml` — **DRAFT, NOT VALIDATED.** UDB
  config adapted from spike-rv64-max.yaml (49 extensions kept,
  93 dropped, 159 params kept, 136 dropped). It needs the UDB
  toolchain (mise/uv/Ruby + `act`) to validate; see the header
  comment in the file for what is verified and what needs audit.
- `risky-rv64-m/run_cmd.txt` + `run-risky.sh` — the run command.
  The framework appends the ELF path; the wrapper finds `tohost`
  with `nm` and runs `rv64-emu --system --tohost`. ACT4 tests are
  self-checking, so no `--sig-dump` is needed; the test prints
  `RVCP-SUMMARY: TEST PASSED` to the UART, which the framework
  reads from the wrapper's stdout.

## Status: written, not run end-to-end

What is verified:

- The run mechanics: `run-risky.sh` + `rv64-emu --system
  --tohost` run a bare-metal ELF and report pass/fail — the same
  path the riscv-tests runner uses (210/237), and the UART
  macros match risky's NS16550 (THRE always set).
- `sail.json` is **not** included: it describes the reference
  model, and the Sail simulator (`sail_riscv_sim`) is not
  installed in this sandbox. It is owed, along with the UDB
  validation, on a machine with the ACT4 toolchain.

What is owed (Joel's box, or any machine with mise/uv/Ruby):

1. `mise` + `uv` (the ACT4 repo pins them in `.mise.toml`),
   Ruby + Bundler for the UDB.
2. Sail (`sail_riscv_sim`) — the reference model; without it the
   framework cannot compute expected signatures, so no ACT4 ELF
   can be built self-checking.
3. Validate the UDB draft:
   `CONFIG_FILES=config/risky/risky-rv64-m/test_config.yaml make`
   (from a riscv-arch-test checkout with this directory copied
   under its `config/`), then run one suite, e.g.
   `EXTENSIONS=I make -k risky-rv64-m`.
4. `sail.json` for the reference model, with the memory map
   matching `link.ld` (RAM 0x80000000, 128 MiB).

Until then, the working harness is the riscv-tests runner in
`tests/differential/` (210/237) and the Rust corpus
(`cargo test -p rv-linux-user --test corpus`, 14/14).
