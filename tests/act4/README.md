# ACT4 harness for risky

Upstream riscv-arch-test has moved to the ACT4 Framework, which
replaces the deprecated RISCOF tool. ACT4 generates self-checking
ELFs and needs a UDB configuration file, an `rvmodel_macros.h`,
a linker script, and a Sail reference-model config; expected
results are computed with Sail. This directory holds risky's
ACT4 DUT files. The config was validated and run end-to-end on
2026-12-13 (the chosen project order, stage 3, downloads approved).

## Files

- `risky-rv64-m/test_config.yaml` — the ACT4 config: compiler,
  UDB config, linker script, DUT include dir, reference model.
- `risky-rv64-m/risky-rv64-m.yaml` — UDB configuration, schema-
  validated (udb gem 0.1.18). 49 extensions. V and H are
  implemented in risky but not yet in this config (params not
  audited), so ACT4 does not generate V/H tests. Sdtrig, Zbc,
  Zbkb, Zbkx, Zknh, full Zfh, Sstvala, and Sscofpmf are absent
  (Sscofpmf: UDB requires a counting HPM counter; risky's are
  non-counting storage). See the YAML header for corrections.
- `risky-rv64-m/sail.json` — Sail 0.17.1 reference config,
  adapted from spike-rv64-max and audited against risky:
  extensions risky does not implement are disabled (Zbc/Zbkb/
  Zbkc/Zbkx/Zknd/Zkne/Zknh/Zkr/Zksed/Zksh/Zkt, full Zfh,
  Zfbfmin, Zicfilp/Zicfiss, vector crypto, Sdtrig, Svadu,
  Sv57, Ssqosid, Svvptc, csrind, Ssccfg, dbltrp, Smcdeleg,
  Smnpm/Smmpm, Sstvala, Sscofpmf), PMLEN 16 off, medeleg/
  mideleg delegatable bits set to the no-H sets. RAM/CLINT/
  PLIC addresses match `link.ld` and `rvmodel_macros.h`
  (CLINT 0x02000000, interrupt generator at PLIC 0x0c000000).
- `risky-rv64-m/rvmodel_macros.h` — DUT macros: tohost halt
  (pass 1 / fail 3), NS16550 UART at 0x10000000 on PLIC
  source 10 (risky's wiring, QEMU-virt numbering), CLINT/PLIC
  addresses matching risky's map.
- `risky-rv64-m/link.ld` — RAM 128 MiB at 0x80000000;
  `.text.rvmodel` after `.data` as ACT4 requires.
- `risky-rv64-m/run_cmd.txt` + `../run-risky.sh` — the run
  command, resolved from the riscv-arch-test checkout root
  after copying (below). The wrapper finds `tohost` with `nm`
  and runs `rv64-emu --system --tohost`; tests print
  `RVCP-SUMMARY: TEST PASSED/FAILED` to the UART.

## Setup (as run 2026-12-13, sandbox)

Versions: riscv-arch-test clone `0d4a90a` (2026-12-10),
mise 2026.12.6, Ruby 3.4.13, uv 0.13.12, Bundler 4.1.1,
udb gem 0.1.18 / udb-gen 0.1.17, Sail 0.17.1, xPack
riscv64 GCC 15.2.0.

1. Install mise (https://mise.run) and Sail 0.17.1
   (`https://github.com/riscv/sail-riscv/releases/download/0.17.1/sail-riscv-Linux-x86_64.tar.gz`).
2. In the riscv-arch-test checkout: `mise trust .mise.toml`
   and `mise install` (uv, Ruby, Bundler per `.mise.toml`),
   then `uv sync`.
   Sandbox note: Ruby's gem cannot use this sandbox's egress
   proxy (rubygems.org open-times-out from Ruby while curl
   works), so Bundler and the 74 UDB gems were fetched as
   `.gem` files with curl into
   `framework/src/act/data/vendor/cache/` and installed with
   `bundle install --local`. On a normal machine plain
   `mise install` + first ACT run does this itself.
   Also keep `mise` off PATH for make runs here (its
   auto-install retries the bundler gem); put uv, ruby/bundle,
   sail, the xPack toolchain, and `rv64-emu` on PATH and pass
   `MISE=` empty so the Makefile uses uv directly.
3. Copy `risky-rv64-m/` into the checkout as
   `config/cores/risky/risky-rv64-m/` and `run-risky.sh` to
   `config/cores/risky/run-risky.sh` (chmod +x).
4. Build and run, e.g.:
   `EXTENSIONS=I make -k risky-rv64-m`
   (builds self-checking ELFs via Sail, then runs them).
   Summaries land in `work/risky-rv64-m/summary.log`, logs in
   `work/risky-rv64-m/logs/`.

## Results (2026-12-13, after the fixes below)

858 tests with summary lines: **594 passed, 264 failed.**
Every unprivileged integer suite is clean; failures cluster
in FP rounding, privileged CSR/trap details, Sv, and
Interrupts. Per suite (pass/fail):

| Suite | Pass | Fail | Suite | Pass | Fail |
|---|---:|---:|---|---:|---:|
| I | 51 | 0 | Zba | 8 | 0 |
| M | 13 | 0 | Zbb | 24 | 0 |
| Zmmul | 5 | 0 | Zbs | 8 | 0 |
| Zaamo | 18 | 0 | Zicond | 2 | 0 |
| Zalrsc | 4 | 0 | Zicbom | 3 | 0 |
| Zabha | 18 | 0 | Zicbop | 3 | 0 |
| Zacas | 5 | 0 | Zicboz | 1 | 0 |
| Zca | 31 | 1 | Zicclsm | 20 | 0 |
| Zcb | 12 | 0 | Zicntr | 2 | 0 |
| Zcd | 3 | 1 | Zicsr | 6 | 0 |
| Zcmop | 8 | 0 | Zifencei | 1 | 0 |
| Zfa | 26 | 0 | Zihpm | 2 | 0 |
| Zfhmin | 12 | 2 | Zimop | 40 | 0 |
| F | 15 | 69 | Ssccptr | 1 | 0 |
| D | 48 | 68 | Sscounterenw | 1 | 0 |
| Sm | 16 | 14 | Sstc | 1 | 1 |
| S | 5 | 5 | Sstvecd | 1 | 0 |
| U | 8 | 2 | Svade | 2 | 2 |
| PMP | 96 | 14 | Svinval | 2 | 1 |
| Sv | 52 | 44 | Svnapot | 6 | 2 |
| Svpbmt | 0 | 8 | Interrupts | 14 | 29 |
| ZicsrF | 0 | 1 | | | |

Not run: Ssnpm (Sail signature generation itself overflows
the trap signature on the bare-mode PMM edge-case tests —
sail.json envcfg/PMM audit owed), V/H suites (not in config),
and suites for unclaimed extensions.

## Failure classification

- **FP rounding (F 69, D 68, Zfhmin 2, ZicsrF 1):** at the
  2026-12-13 run risky implemented RNE everywhere and RTZ
  only on conversions. Full five-mode rounding (scalar +
  vector) landed locally 2026-12-26; this cluster is
  expected to collapse on re-run, which is still owed (no
  arch-test checkout in the sandbox that landed it).
- **Counters (Sm/S/U Zicntr cases):** at the 2026-12-13 run
  minstret/mcycle were dead storage (disconnected from the
  live cycle/instret shadows) and mcountinhibit was plain
  storage. Fixed locally 2026-12-27: mcycle/minstret alias
  the live counters, guest writes move them, and
  mcountinhibit CY/IR freeze them (TM read-only zero).
  HPM counters remain non-counting storage (same root as
  Sscofpmf above), so HPM increment cases still fail;
  mcycle/minstret cases are expected to collapse on re-run,
  which is still owed.
- **CSR WARL walks (Sm/S/U):** mstatus/sstatus/senvcfg/sepc
  writable-bit mismatches vs UDB params (e.g. senvcfg.FIOM
  writable in risky, read-only-zero in config), misa (V/H
  bits present in risky, absent from config), medeleg/
  mideleg H bits (config is no-H), dcsr (0x7b0) access.
  Mixed config-scope and genuine masking gaps; per-CSR audit
  owed. Locally fixed since (2026-12-29, unpushed, re-run
  owed): mie/mip/hideleg/tvec WARL + sip.SSIP alias, then
  hedeleg/hgeie (GEILEN=31) + mstatus reserved-bit masking
  + sstatus/vsstatus UXL read-only, then envcfg WARL
  (menvcfg/senvcfg/henvcfg masked to implemented fields,
  CBIE=0b10 legalizes to 0b00, PMM sticks only at 00/10 —
  PMLEN 0/7; the senvcfg.FIOM writable-vs-config mismatch
  above remains a config question: sail.json has
  `writable_fiom: true`, risky follows Sail), then
  pointer-masking privilege selection (senvcfg.PMM masks
  U/VU only, henvcfg.PMM masks VS, fetch/HLVX/MXR exempt)
  and `hstatus`.HUPMM (2026-12-30: WARL 00/10, governs
  U-mode HLV/HSV at VU in place of senvcfg.PMM).
- **Sv (44) / Svpbmt (8) / Svnapot / Svade / Svinval:**
  trap-cause and PTE-reserved-field mismatches (e.g.
  misaligned AMO through translation: risky cause 6, Sail
  cause 7; CBO/PMP causes partly fixed below). Needs
  case-by-case triage against the spec — some will be
  config params, some risky bugs.
- **Interrupts (29):** priority/enable/trigger/WFI cases
  (e.g. MEI vs MTI priority order). Triage owed; the
  framework drives interrupts via CLINT/PLIC addresses in
  rvmodel_macros.h, so wiring vs priority logic must be
  separated first.
- **PMP (14):** remaining CBO/Zicbo and cfg cases after the
  store-fault fix below.
- **Zca c.lui / Zcd c.fldsp (1 each):** trap-signature
  overflow — reserved-encoding trap count differs from Sail.

## Bugs found and fixed in this stage

- `medeleg`/`mideleg` writes were unmasked (ecall-from-M and
  reserved bits writable). Now masked to delegatable causes
  (`MEDELEG_MASK`/`MIDELEG_MASK` in csr.rs) with a regression
  test.
- `mstatus`/`sstatus`/`vsstatus` SD bit was stored, not
  derived. Now computed on read from FS/VS/XS Dirty.
- `mepc`/`sepc`/`vsepc` bit 0 was writable; IALIGN=16 makes
  it read-only zero. Now masked on write.
- CBO.INVAL/CLEAN/FLUSH faulted as loads. Now probed as
  stores (`MemoryBus::probe_store`), raising store/AMO
  access/page faults per Zicbom.
- Config: UART IRQ source 10 (earlier stage), PMLEN 16
  over-claim removed, Sscofpmf dropped, delegatable lists
  corrected, undefined params removed (see YAML header).

Baselines after fixes: rv-core 297/0, rv-devices lib 177/2
(known hello.elf false positives), rv64-emu-gui 170/0,
riscv-tests 210 passed / 27 failed / 0 errors, fmt clean.

## Still owed

- Ssnpm sail.json audit so its 25 tests can generate.
- V and H UDB params + suites; medeleg/mideleg/misa config
  alignment follows from that.
- ACT4 re-run after FP rounding modes; counting counters (then Sscofpmf).
- Per-failure triage of Sv/Interrupts/PMP/CSR-walk lists
  above, in that order: UDB config, sail.json, generated
  test, then risky behaviour.
