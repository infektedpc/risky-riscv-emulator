# RISCOF harness for risky

A RISCOF DUT plugin for `rv64-emu`, written in Stage 2 from the
RISCOF `pluginTemplate`. It compiles each architectural test with
the RISC-V GCC and runs it under `rv64-emu --system --tohost`
plus `--sig-dump` (the signature region is dumped to the
`.signature` file RISCOF compares against the reference model).

## Files

- `riscof_risky.py` — the DUT plugin (`riscof test` loads it by
  the `DUTPlugin`/`DUTPluginPath` entries in `config.ini`).
- `run-one.sh` — runs one compiled test ELF under rv64-emu: finds
  `tohost` / `begin_signature` / `end_signature` with `nm`, then
  invokes rv64-emu with `--tohost` and `--sig-dump`. Used by the
  plugin; runnable by hand.
- `env/link.ld`, `env/rvmodel_macros.h` — the DUT env: linker
  script (RAM 128 MiB at 0x80000000, matching the emulator) and the
  halt macros (write 1/3 to `tohost` and spin; rv64-emu stops on
  the tohost write).
- `risky-rv64imc.yaml`, `risky-platform.yaml` — the riscv-config
  ISA and platform specs for the DUT. The ISA string lists what
  risky implements as of Stage 2; `crates/rv-core/src/versions.rs`
  is the source of truth if they disagree.
- `config.ini` — the RISCOF config (edit the PATH entries).

## Status: written, not run end-to-end

The two mechanisms the plugin relies on are verified:

- `--tohost` — the riscv-tests runner
  (`tests/differential/run-riscv-tests.sh`) uses it: 210/237 pass.
- `--sig-dump` — a probe ELF that writes a known 16-byte pattern
  to RAM and a tohost word dumps byte-exact (see Stage 2 ROUNDLOG).

A full `riscof test` run has **not** been exercised, because
upstream riscv-arch-test has moved to the ACT4 Framework and no
longer ships a RISCOF-era suite (no `testlist.yaml`, no
`model_test.h`), and the Sail reference model is not installed in
this sandbox. To run this plugin you need:

1. a pre-ACT4 `riscv-arch-test` checkout (or the old
   `riscv-test-suite`) as `--suite`/`--env`,
2. the Sail C simulator (`riscv_sim_RV64`) as the reference plugin,
3. the xPack toolchain on PATH
   (`tests/differential/fetch-toolchain.sh`),
4. `cargo build -p rv-cli` for `rv64-emu`.

The forward path is ACT4, not RISCOF — see `tests/act4/`.
