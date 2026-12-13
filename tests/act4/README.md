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
  0x10000000 on PLIC source 10 (risky's wiring, QEMU-virt
  numbering — Spike uses source 1), CLINT/PLIC addresses
  matching risky's map.
- `risky-rv64-m/link.ld` — RAM 128 MiB at 0x80000000, matching
  the emulator; `.text.rvmodel` after `.data` as ACT4 requires.
- `risky-rv64-m/risky-rv64-m.yaml` — **DRAFT, NOT VALIDATED**
  against the UDB schema or Sail (see Status). UDB config
  adapted from spike-rv64-max.yaml. V and H are implemented in
  risky but deliberately not yet in this config (their UDB
  params were dropped from the draft and not re-audited), so
  ACT4 would not generate V/H tests from it. Sdtrig, Zbc,
  Zbkb, Zbkx, Zknh, and full Zfh are unimplemented and absent.
- `risky-rv64-m/run_cmd.txt` + `run-risky.sh` — the run command.
  The framework appends the ELF path; the wrapper finds `tohost`
  with `nm` and runs `rv64-emu --system --tohost`. ACT4 tests
  are self-checking, so no `--sig-dump` is needed; the test
  prints `RVCP-SUMMARY: TEST PASSED` to the UART, which the
  framework reads from the wrapper's stdout.

## Status: DUT side proven offline; framework run blocked on downloads

Surveyed 2026-12-12 (ACT4 stage, Erin's chosen order):

- riscv-arch-test clone: `0d4a90a` (2026-12-10), ACT4
  framework, `.mise.toml` pins uv 0.13.12, Ruby 3.4.13,
  Bundler 4.1.1. Compatible Sail version: **0.17.1**.
- Present in this sandbox: `uv` (0.13.13, in a venv), the
  xPack riscv64 GCC toolchain, Python 3, clang, make, git.
- **Missing, and each is a hard dependency:** `sail_riscv_sim`
  (computes expected signatures — without it no self-checking
  ELF can be built), Ruby + Bundler (the UDB gem validates the
  config and derives test parameters), `mise`, and the
  framework's Python packages (not installed; `uv sync`
  downloads them). Obtaining any of these means external
  downloads, which were not done in this stage. That is the
  only blocker to an end-to-end run; nothing in risky or in
  this config is known to block it.

What was done and verified offline instead:

- Config factual corrections: PMP 16 entries NA4/NAPOT/TOR
  (draft predated PMP and said 0), Smepmp added, trigger CSRs
  marked absent (Sdtrig unimplemented; `tselect`/`tdata*` trap
  illegal), UART interrupt source fixed 1 -> 10 in
  `rvmodel_macros.h`. The YAML parses (50 extensions,
  159 params); schema validation still needs the UDB gem.
- DUT-side proof: an ACT4-style self-checking ELF assembled
  with this directory's `rvmodel_macros.h` and `link.ld`
  (xPack GCC, rv64imafdc) and run through `run-risky.sh`
  prints `RVCP-SUMMARY: TEST PASSED` on the UART and exits 0
  via tohost pass; a deliberately failing variant exits 1 via
  tohost fail. So macros, linker script, wrapper, and
  `rv64-emu --system --tohost` agree. This is **not** an ACT4
  run: no framework-generated test, no Sail signature.

## To run end-to-end (Joel's box, or any machine with the downloads)

1. Install `mise` (https://mise.jdx.dev), then in the
   riscv-arch-test checkout: `mise trust .mise.toml` and
   `mise install` (uv, Ruby, Bundler per `.mise.toml`).
2. Install Sail 0.17.1:
   `curl --location https://github.com/riscv/sail-riscv/releases/download/0.17.1/sail-riscv-$(uname)-$(arch).tar.gz | tar xvz --directory=$HOME/riscv --strip-components=1`
   and put `$HOME/riscv/bin` on PATH. Verify:
   `sail_riscv_sim --version`.
3. Put `riscv64-unknown-elf-gcc`/`-nm`/`-objdump` and a built
   `rv64-emu` on PATH.
4. Copy this directory's `risky-rv64-m/` into the checkout as
   `config/cores/risky/risky-rv64-m/`, add a `sail.json` for
   the reference model with the memory map matching `link.ld`
   (RAM 0x80000000, 128 MiB; start from
   `config/spike/spike-rv64-m/sail.json` and audit every field
   against risky — extensions, PMP entries, mtvec modes), and
   fix `run_cmd.txt` to point at `run-risky.sh`.
5. Validate and run one suite first:
   `EXTENSIONS=I CONFIG_FILES=config/cores/risky/risky-rv64-m/test_config.yaml make -k`
   then the run target for the config. Expect config/UDB
   audit findings on the first pass (params copied from Spike
   are marked in the YAML header); triage in the order: UDB
   config, sail.json, generated test, then risky behaviour.
6. Only remove the NOT VALIDATED markers for suites that
   actually ran, and record per-extension counts here.

Until then, the working harness is the riscv-tests runner in
`tests/differential/` (210 passed / 27 failed / 0 errors; the
27 are the known unimplemented set).
