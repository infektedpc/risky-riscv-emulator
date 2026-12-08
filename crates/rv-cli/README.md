# rv64-emu

> Note: this file was written for the old four-repo layout
> (`infektedpc/rv-core`, `infektedpc/rv-devices`,
> `infektedpc/rv64-emu`, `infektedpc/rv64-emu-gui`). The emulator
> now lives in ONE repo, `infektedpc/risky-ricv-emulator`, with
> all four crates under `crates/`. See the root `README.md` for
> the current clone/build/run commands. The history below is kept
> verbatim.

A fresh Rust RISC-V emulator for Linux, built in small rounds.

**Approach:** user-mode first (run riscv64 Linux binaries via a
syscall bridge, no kernel/MMU at first), then full-system (Sv39,
traps, MMIO). The CPU core is seeded from the proven `rv64emu` core
(`riscv-emulator-android/crates/rv64emu/` — RV64IMAFDC + Sv39 +
devices + ELF + kernel boot already verified there), restructured
around a `MemoryBus` trait — not a from-scratch CPU rewrite. The
genuinely new work is the user-mode syscalls, the CLI runner, and a
differential harness built on recorded expectations (there is no
QEMU, cross-gcc, or riscv-tests oracle offline — expectations are
recorded files, not a second emulator).

## Layout

| Crate | What it is | Repo |
| --- | --- | --- |
| `rv-core/` | RV64 CPU core: decoder, CSR file, bus trait, CPU | `infektedpc/rv-core` |
| `rv-devices/` | Memory-mapped devices (UART, CLINT, PLIC, virtio-MMIO) | `infektedpc/rv-devices` |
| `rv-linux-user/` | ELF loader + Linux user-mode syscall bridge | `infektedpc/rv64-emu` |
| `rv-cli/` | Command-line runner (`rv64-emu` binary) | `infektedpc/rv64-emu` |

Each crate is self-contained (its own `Cargo.toml`, `src/`,
`README` where applicable) so it pushes cleanly as its own repo.
Everything is UTF-8 text only — no binaries, no generated files.

## Checkout layout

The four repos are siblings under one parent directory — the
crates find each other through relative path dependencies
(`../../rv-core`, `../../rv-devices`, `../rv64-emu/rv-linux-user`),
so do **not** nest one repo inside another:

```
<parent>/
  rv-core/        # infektedpc/rv-core
  rv-devices/     # infektedpc/rv-devices
  rv64-emu/       # infektedpc/rv64-emu (rv-linux-user + rv-cli only)
  rv64-emu-gui/   # infektedpc/rv64-emu-gui
```

```sh
git clone https://github.com/infektedpc/rv-core.git
git clone https://github.com/infektedpc/rv-devices.git
git clone https://github.com/infektedpc/rv64-emu.git
git clone https://github.com/infektedpc/rv64-emu-gui.git
```

## Round status

See [ROUNDLOG.md](ROUNDLOG.md). Round 1 (skeleton + RV64I core)
and Round 2 (user-mode hello world: ELF loader, syscall bridge,
`rv64-emu` runner) are done, and Round 5 added the differential
harness below plus a hand-assembled test-program corpus and a
seeded fuzz/invariant runner. The GUI (`rv64-emu-gui`, libcosmic,
Wayland only, no X11) comes later.

## Differential mode

`rv64-emu --expect-stdout <file> --expect-stderr <file>
--expect-exit <code> <program>` runs the guest, captures its
stdout/stderr, and compares them (and the exit code) against the
given files. A match exits 0 silently; a mismatch prints a diff
(first differing byte/line) to stderr and exits 3. A guest that
traps, hits `EBREAK`, or exhausts its step budget never satisfies
an expectation. Missing expectation files and out-of-range exit
codes are usage errors (exit 2). See `rv-cli/tests/differential.rs`
and the corpus in `rv-linux-user/tests/corpus.rs` for examples.

## Build

Clone the four repos side by side first (see "Checkout layout"
above — `rv-core` and `rv-devices` are siblings of this repo, not
inside it), then:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --workspace
cargo clippy --workspace
cargo fmt --check
```

No QEMU or riscv64 cross-gcc is needed (or present) in the sandbox;
verification is via the in-crate test suites.
