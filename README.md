# Risky — risky-riscv-emulator

A RISC-V 64 emulator entirely in Rust, for Linux.

[![Licence: GPL-3.0-or-later](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue.svg)](LICENSE)

## Overview

RV64GC + M/S/U
privilege modes + Sv39 + SBI + virtio (block / GPU / input / net /
rng / sound), UART, CLINT, PLIC. Boots RustOS; Linux 7.4.0-rc6
reaches early init — an early-boot panic (suspected vector
`vsetvli` AVL=0 bug, fix landed) is awaiting on-box boot proof
before a full Linux boot is claimed.
CLI + libcosmic GUI (Wayland only).

One repo, one workspace — this replaces the old four-repo split
(`rv-core`, `rv-devices`, `rv64-emu`, `rv64-emu-gui`). The old
`add-emulator-repos.sh` / `update-emulator-repos.sh` four-repo
scripts are superseded: there is only one repo to clone and pull
now.

## Features

- RV64GC plus vector (RVV 1.0), B, hypervisor (H) and the
  extensions listed under Spec versions; M/S/U privilege modes,
  Sv39 paging, PMP with Smepmp.
- Full system machine: RAM, 16550 UART, CLINT, PLIC, virtio-MMIO
  and virtio-PCI (block, GPU, input, net, RNG, sound, console),
  SBI firmware handoff and a generated device tree.
- Linux user-mode runner for static riscv64 ELF programs, with
  a syscall bridge and differential expectation checks.
- Optional x86-64 JIT with a lockstep diff mode against the
  interpreter; the interpreter is always the fallback.
- Snapshots/checkpoints, a GDB remote stub, and parallel harts
  (one host thread per hart, opt-in).
- Two front ends over the same crates: the `rv64-emu` command
  line and a libcosmic GUI machine manager (Wayland only).

## Status

- Multithreaded: one thread per hart, lock-free RAM, devices
  behind one mutex. Parallel smp4 ~7.14M instr/s vs sequential
  smp4 ~5.56M (~1.28x); a boot is mostly one hart working, so
  don't expect more from threads on boot workloads.
- Speed: software TLB for Sv39 + decode cache (Tier 1 speed,
  2.2-2.7x) + decoded-block table with block chaining
  (Stage 6) + optional x86-64 JIT (Stage 9, `--jit`, off by
  default): a block is up
  to 32 decoded instructions, cached by PC, and a block
  ending in a control transfer jumps straight to its
  successor block; up to 128 instructions retire per
  `step()` call. On a synthetic 100M-instruction loop
  (8 addi + bne, release build): Sv39-bare 37.4M instr/s
  before -> 55.9-61.6M after (~1.5x); FlatMemory 11.7M ->
  55-63M (it had no decode cache before, so most of that
  gain is the block cache replacing per-instruction decode).
  A real kernel boot will gain less than the synthetic
  loop — the loop is almost all hot code. See `ROUNDLOG.md`
  Stage 6.
- JIT (Stage 9, optional backend, interpreter kept):
  `--jit` (system mode only) runs pure-integer blocks as
  native x86-64 code, Linux x86-64 only, behind the `jit`
  Cargo feature (on by default in rv-core). The IR is
  lowered from the Stage 6 decoded blocks; RV64IM core
  plus every implemented B/Zicond integer op is compiled
  (loads, stores, AMOs, CSRs, fences, FP, vector, traps
  and MULHSU fall back to the interpreter, whole-block).
  Code generation uses only baseline x86-64 instructions
  (no host-feature detection): CLZ/CTZ are BSR/BSF with an
  explicit zero case and CPOP is SWAR, so nothing needs
  ABM/BMI/POPCNT. Compiled blocks are validated
  against the raw instruction words on every use, so a code
  write, FENCE.I, satp change or snapshot restore can never
  run stale native code; execution is budget-capped exactly
  like the interpreter (128/step). On the same synthetic
  loop (FlatMemory, release): interpreter 53.6M instr/s ->
  JIT 294.3M instr/s (5.49x; an earlier run measured 45.8M
  -> 236.1M, 5.15x — run-to-run variance on this box).
  The riscv-tests suite currently runs 210 passed / 27
  failed / 0 errors; the 27 are exactly the known
  unimplemented set (Zbc/Zbkb/Zbkx/Zknh/full-Zfh plus
  Sdtrig).
  `--stats` prints JIT counters (`jit_compiled`,
  `jit_hits`, `jit_blocks_run`, `jit_instrs_run`,
  `jit_fallbacks`). Tracing and single-stepping never use
  the JIT (blocks are off there). See `ROUNDLOG.md`
  Stage 9.
- JIT + diff (`--jit-diff`, implies `--jit`; system/kernel/
  snapshot loads only, Linux x86-64 only): every native
  instruction is checked in lockstep against the
  interpreter executing the same instruction from the same
  state, comparing exit PC and all 32 GPRs (lowered
  integer ALU/control cannot write FPRs/CSRs, so those are
  not compared). Granularity is per instruction. Only
  JIT-lowered instructions are checked: a block containing
  a load/store/AMO/CSR/FP/vector/trap op (or MULHSU) falls
  back whole-block to the interpreter in both engines,
  cannot
  diverge, and is unchecked. Diff mode therefore catches
  JIT bugs — including a JIT-built bad pointer — but not
  bugs shared with the interpreter or in fallback ops. It
  runs at interpreter speed or slower. On the first
  disagreement the guest stops with the divergent
  instruction uncommitted, a report prints (hart, step,
  checked count, PC, encoding, decoded instruction,
  JIT vs interpreter PC and differing registers), and the
  CLI exits 70. `--stats` adds `jit_diff_checked`.
  `--jit-diff` refuses `--trace`, `--gdb-port`, user mode,
  and hosts with no native backend rather than running
  unchecked. The GUI Engine dropdown offers the same mode
  as Interpreter / JIT / JIT + diff, with the Performance
  differential card showing the checked count and last
  divergence.
- Hosts (three-host programme, stage 1, 2026-12-17): the
  interpreter is portable Rust and builds for x86-64, arm64
  (`aarch64-unknown-linux-gnu`) and riscv64
  (`riscv64gc-unknown-linux-gnu`) Linux hosts — the
  zero-dependency core crates are `cargo check`-proven for
  all three, and CI (`.github/workflows/hosts.yml`) keeps
  them that way. The JIT backend is x86-64-only today; on
  arm64/riscv64 hosts it cfg-gates out, the interpreter
  runs, and the GUI Engine dropdown / CLI say so honestly
  (`--jit-diff` refuses rather than running unchecked).
  Roadmap, in order: arm64 JIT backend next, riscv64 JIT
  backend after (risky emulating RISC-V natively on RISC-V
  hardware), each proven with JIT + diff lockstep against
  the interpreter before it is trusted. The libcosmic GUI
  type-checks for arm64/riscv64 (check-only, host pkg-config
  answers); linking/running it there needs a target Wayland
  sysroot and real-hardware proof, both still owed.
- Snapshots / checkpoints (Stage 2): full CPU + RAM + device
  state to a versioned file (`--snapshot-at` /
  `--snapshot-save` / `--snapshot-load`); the TLB and decode
  cache are dropped on restore and rebuild from the restored
  RAM and page tables; the disk is referenced by path.
- ISA baseline (Tier 1 / Stage 4, RVA22 + RVA23 small items,
  plus Stage 6 closing the RVA22 gaps, plus Stage 3 vector,
  plus Stage 4 hypervisor): H (v1.0: HS/VS/VU modes,
  two-stage translation, HLV/HSV, HFENCE.VVMA/GVMA, virtual
  interrupts), V (RVV 1.0, VLEN 128, ELEN 64, `zvl128b`), Zba/Zbb/Zbs (B),
  Zicond, Zfhmin, Zfa, Zcb, Zimop, Zcmop, Zawrs,
  Zicbom/Zicbop/Zicboz (64-byte blocks), Sstc (`stimecmp`),
  Sv48 (opt-in via satp, default Sv39), Svnapot (64 KiB
  level-0 pages), Svpbmt, Svinval, Supm/Ssnpm (pointer
  masking via `senvcfg`.PMM), Svade (a clear A bit faults on
  any access, a clear D bit on a store — the old Svadu
  writeback is gone), Sscounterenw (`scounteren` writable in
  S-mode), Zihpm (HPM counters 3-31 as non-counting storage,
  with counter-enable gating), Zacas (AMOCAS.W/D/Q), Zabha
  (byte/halfword AMOs, AMOCAS.B/H), Ssccptr, Sstvecd. The
  DTB's `riscv,isa-extensions` lists exactly this set —
  nothing unimplemented is advertised. See `ROUNDLOG.md`
  Stages 4, 6, 3 and 4.
- PMP (Stage 8) + Smepmp: 16 entries (`pmpcfg0` +
  `pmpcfg2`, `pmpaddr0-15`), TOR/NA4/NAPOT matching, locked
  entries enforced for M-mode, page-table-walk PTE reads
  PMP-checked at effective privilege S (first-stage,
  G-stage and VS PTE reads; denial is an access fault for
  the original access type). Smepmp `mseccfg` MML/MMWP/RLB
  is implemented (sticky MML/MMWP, RLB lockout, MML truth
  table with M-only / S/U-only / Shared-Region rules) and
  `smepmp` is advertised in the DTB; `mseccfg` resets to 0,
  so guests that never touch it see the legacy rules. The
  firmware handoff grants S/U access to all memory with one
  unlocked NAPOT RWX entry. See `ROUNDLOG.md` Stage 8 and
  the PMP/Smepmp stage.
- Virtio-net + virtio-rng (Stage 5): virtio-net (device 1,
  slot 3, IRQ 4) with RX/TX queues, MAC 52:54:00:12:34:56,
  link up, MTU 1500 — default backend is a slirp-style
  gateway peer answering ARP / ICMP echo for 10.0.2.2
  (`--net-backend gateway`, `--net-mac` to change the MAC);
  `--net-backend loopback` echoes every frame back instead.
  No IP connectivity beyond the gateway peer, no DHCP/DNS/NAT
  to the outside. virtio-rng (device 4, slot 4, IRQ 5)
  fills guest buffers from host `/dev/urandom`. Both are
  in the DTB. See `ROUNDLOG.md` Stage 5.
- Virtio-snd (Stage 4): virtio-sound (device 25, slot 5,
  IRQ 6) with control / event / TX / RX queues, 1 jack
  (output, connected), 1 PCM output stream (1-2 channels,
  S8/U8/S16/U16/S24_3/U24_3/S32/U32/FLOAT, 8 kHz-192 kHz),
  1 channel map (FL/FR). Default backend is a sink
  (guest PCM is counted and dropped); `--sound-backend
  wav:<path>` writes guest PCM to a .wav file instead.
  No capture backend exists (no input stream is
  advertised, the RX queue is never completed) and no
  real audio hardware is ever touched. How a real
  PipeWire/PulseAudio backend would attach: the host
  backend is the single seam — `VirtioSndState.backend`
  in `crates/rv-devices/src/virtio.rs`, next to the sink
  and WAV backends. A real backend would be a third
  `SoundBackend` variant holding a PipeWire (or PulseAudio)
  stream opened at stream START, fed from the TX drain
  (same place the WAV backend appends), and closed at
  stream RELEASE; the device side (queues, control
  requests, stream lifecycle, snapshot) would not change.
  It needs a host audio server at runtime, so it belongs
  on the host machine, not in this sandbox — and it must never
  be a default: the sink stays the default so a guest
  that plays audio without a server still boots and runs.
  See `ROUNDLOG.md` Stage 4.
- GDB stub (Stage 7): target description split into
  `target.xml` + `riscv-64bit-cpu.xml` / `-fpu.xml` /
  `-csr.xml` (34 CSRs as registers 66..99), `Z2` hardware
  breakpoints (pc-checked), `Z3`/`Z4` read/write watchpoints
  in the memory-access path with `T05rwatch:`/`T05watch:`
  stop reasons, and `vCont` `c`/`s`/`t` with optional
  threads. Still not implemented: non-stop mode, reverse
  execution, detach-keep-running. See `ROUNDLOG.md` Stage 7.
- PCI / virtio-pci (Stage 10): ECAM host bridge at
  0x30000000 (QEMU `virt` addresses, bus 0 only) with
  virtio-pci net (bus 0 dev 1, PLIC IRQ 32) and virtio-pci
  blk (bus 0 dev 2, PLIC IRQ 33), reusing the existing
  virtio device implementations behind the PCI transport —
  virtio-MMIO stays the default. BARs are 64-bit in the high
  MMIO window (0x4_0000_0000; the 32-bit window is the
  framebuffer), with size probing, MSI/MSI-X capability
  registers with masking honoured, and the DTB's
  `pci@30000000` node (ranges + interrupt-map, no
  `msi-parent`). Honest limit: this machine has no
  IMSIC/APLIC, so there is no MSI target — MSI/MSI-X are
  delivered via the PLIC INTx line and Linux will use INTx;
  real MSI delivery is owed pending an IMSIC/APLIC. The
  PLIC now models 96 sources (was 31) and snapshots are
  format version 7 (v1-v6 files still decode). See
  `ROUNDLOG.md` Stage 10.
- Gaps vs the field: no snapshots of the GDB stub
  itself (it re-listens fresh on restore), no userspace-NAT
  backend for virtio-net beyond the gateway peer (ARP /
  ICMP echo for 10.0.2.2 only), no Sv57, no Zkt
  (a hardware timing property, not claimed), no Sstvala in
  the DTB yet (see Spec versions), no real MSI delivery
  (no IMSIC/APLIC — PCI interrupts go via the PLIC). The
  JIT (Stage 9) is integer-only so far: FP, vector, AMO,
  CSR, traps and MULHSU still run on the interpreter
  (RV64IM + B/Zicond integer ops compile).
## Installation

```bash
git clone https://github.com/infektedpc/risky-riscv-emulator.git
cd risky-riscv-emulator
```

```bash
cargo build --release
```

Rust 1.99+. The GUI needs a Wayland session (Plasma Wayland);
it does not build against X11.
## Usage

CLI — boot a kernel (RustOS needs `--kernel`, not bare-metal
`--system`):

```bash
./target/release/rv64-emu --kernel --disk disk-riscv.img \
  --max-instructions 2000000000 rustos-kernel
```

Threaded (one OS thread per hart; single-threaded stays the
default):

```bash
./target/release/rv64-emu --kernel --parallel --smp 4 \
  --disk disk-riscv.img --max-instructions 2000000000 rustos-kernel
```

Linux kernel boot (bootargs baked into the DTB at load time):

```bash
./target/release/rv64-emu --kernel --bootargs "console=ttyS0 root=/dev/vda rw" \
  --disk riscv_rootfs.img --max-instructions 2000000000 vmlinux
```

Snapshots / checkpoints: save the full machine state mid-boot
and resume it later in a fresh process. `--snapshot-at N`
saves after N retired instructions and stops (exit 0);
`--snapshot-load` restores instead of booting a kernel. The
disk image is referenced by path, not embedded — restore with
the same `--disk` file. The GDB stub is not part of a snapshot:
restoring with `--gdb-port` re-listens fresh, detached.

```bash
./target/release/rv64-emu --kernel --disk disk-riscv.img \
  --max-instructions 2000000000 --snapshot-at 100000000 \
  --snapshot-save snap.bin rustos-kernel
./target/release/rv64-emu --snapshot-load snap.bin \
  --disk disk-riscv.img --max-instructions 1899999999
```

Snapshots are local test artifacts (never pushed). Format:
`RV64SNAP` magic + version 7 header, payload, FNV-1a
checksum; a version mismatch or corrupt file fails loudly
instead of misloading. Version 1–6 files still decode
(v4 adds the net/rng virtio slots and the net pending-RX
list, v5 widens the PLIC and appends PCI, v6 adds the
net MAC + backend per slot, v7 adds the snd slot and the
sound state per slot). See `crates/rv-devices/src/snapshot.rs`.

GDB remote stub (Stage 1, plus Stage 3 `X` binary writes,
plus Stage 7 FP/CSR XML and watchpoints):
`--gdb-port PORT` listens on 127.0.0.1 for a GDB client; the
run starts stopped and the client drives continue / step /
breakpoints. `X` writes memory through Sv39 translation like
`M`, with GDB's escaped binary payload. `qXfer:features:read`
serves `target.xml` (which includes `riscv-64bit-cpu.xml`,
`riscv-64bit-fpu.xml`, and `riscv-64bit-csr.xml`), so a GDB
client can read the FP registers and 34 CSRs (`p`/`P`/`g`/`G`,
registers 66..99) as well as the GPRs. `Z2` hardware
breakpoints stop on pc like `Z0`/`Z1`; `Z3`/`Z4` read/write
watchpoints are checked on every successful guest data
access in the translating bus and stop with
`T05rwatch:`/`T05watch:`. `vCont` supports `c`/`s` (with an
optional thread, `vCont;s:1`) and `t`; range stepping, non-stop
mode, reverse execution, and detach-keep-running are not
implemented. See `crates/rv-devices/src/gdb.rs`.

GUI:

```bash
cargo run --release -p rv64-emu-gui
```

Load a kernel with the Browse button (Linux-kernel mode), pick a
disk, set Speed to `0` + Apply for unpaced, then Run.
## Configuration

The command line is the configuration surface; `rv64-emu --help`
is the authoritative option list. The options most runs use:

| Option | Default | Effect |
| --- | --- | --- |
| `--kernel` / `--system` | user mode | Boot a Linux kernel or a bare-metal ELF on the full machine |
| `--disk FILE` | none | Disk image for virtio-blk |
| `--initrd FILE` | none | Initrd image for `--kernel` |
| `--smp N` | 1 | Hart count (max 16) |
| `--ram-mb MB` | 128 | Guest RAM in MiB (16..65536) |
| `--max-instructions N` | 10000000 | Step budget |
| `--jit` / `--jit-diff` | off | Native x86-64 blocks, optionally lockstep-checked |
| `--parallel` | off | One host thread per hart |
| `--gdb-port PORT` | off | GDB remote stub on 127.0.0.1 |
| `--snapshot-save/load FILE` | off | Save or restore full machine state |

In the GUI, the same settings live on each machine's Hardware
pane and persist as JSON under the XDG config directory.

## Architecture

| Crate | What it is |
| --- | --- |
| `crates/rv-core/` | RV64 CPU core: decoder, CSR file, bus trait, CPU. Pure Rust, zero dependencies. |
| `crates/rv-devices/` | Memory-mapped devices (UART, CLINT, PLIC, virtio-MMIO) + SBI + DTB builder + system runner. |
| `crates/rv-linux-user/` | ELF loader + Linux user-mode syscall bridge. |
| `crates/rv-cli/` | Command-line runner (`rv64-emu` binary). |
| `crates/rv64-emu-gui/` | libcosmic GUI frontend (Wayland only, no X11). |

`DESIGN.md` is the parallel-harts design doc; `ROUNDLOG.md` is the
round-by-round build record. Everything is UTF-8 text only — no
binaries, no generated files (the GUI's demo `hello.elf` is decoded
at startup from `crates/rv64-emu-gui/assets/hello.elf.b64`).

How the parts link: the GUI shell and the CLI both drive the
system runner in `rv-devices` (or the user-mode runner in
`rv-linux-user`), which owns the `rv-core` CPUs. Guest output
reaches the GUI as events — UART/console bytes to the Serial
and Console panes, scanout frames to the Display pane, status
snapshots to the title bar, status bar, Debug and Performance
panes — and UI input returns as serial bytes, virtio-input
events and power keys. The emulator runs on a background
thread; the UI never blocks on emulation.
## Spec versions

`rv64-emu --version` prints this; the single source of truth
is `crates/rv-core/src/versions.rs`. Do not read more into
these labels than they say.

- **Emulator:** rv64-emu 0.1.0.
- **Unprivileged ISA:** RV64GCVH (`rv64imafdcvh`, `misa` bits
  A/C/D/F/H/I/M/S/U/V) plus V (RVV 1.0, VLEN 128, ELEN 64,
  `zvl128b`), Zba/Zbb/Zbs (B), Zicond, Zfhmin,
  Zfa, Zcb, Zimop, Zcmop, Zawrs, Zicbom/Zicbop/Zicboz,
  Zacas, Zabha, H (hypervisor extension v1.0: HS/VS/VU modes,
  two-stage translation, HLV/HSV, HFENCE.VVMA/GVMA, virtual
  interrupts).
- **Privileged spec:** 1.12 core, with selected features
  that became mandatory in 1.13 (Sstc, Svnapot, Supm/Ssnpm, H).
  This is **not** full privileged 1.13: no Sv57, and
  the HPM counters are non-counting storage (Zihpm — they
  hold what software writes and never increment, so
  `scountovf` reads 0 and the LCOF interrupt never fires).
  Svade, Sscounterenw and Zihpm are implemented (Stage 6).
  OpenSBI and Linux read the privileged behaviour (not a
  version number — there is no standard DTB property for
  it), so the version is stated here and in `--version`
  instead of in the DTB.
- **PMP:** 16 entries (`pmpcfg0` + `pmpcfg2` — the RV64
  even-only layout — `pmpaddr0-15`), TOR/NA4/NAPOT matching,
  locked entries enforced for M-mode, unlocked entries
  bypassed by M-mode (Stage 8). Smepmp is implemented:
  `mseccfg` (0x747) MML/MMWP/RLB with sticky MML/MMWP, RLB
  lockout once any entry locks, rule 4b write rejection and
  rule 4c M-fetch denial; `smepmp` is in the DTB's
  `riscv,isa-extensions`. `mseccfg` resets to 0 (legacy
  rules), and `mseccfg.USEED` reads 0 (no Zkr).
  Page-table-walk PTE reads are PMP-checked at effective
  privilege S. The firmware handoff installs one unlocked
  NAPOT RWX entry over all memory before entering S-mode,
  like OpenSBI — without it, S/U accesses (and page-table
  walks) with no matching entry fault. There is no standard
  DTB property for the entry count, so firmware discovers
  the 16 entries by probing the CSRs.
- **Zkt:** not claimed. It is a hardware timing property
  (data-independent timing of certain instructions), not an
  ISA feature a software emulator can implement — host
  timing varies. Sstvala is also not advertised in the DTB
  yet: `*tval` is written on every trap path, but a
  CSR-caused illegal instruction reports the CSR address as
  tval instead of the faulting instruction, which the Sstvala
  wording does not allow. Satisfied by the flat-RAM machine
  model (not separate features, not in the DTB list):
  Ssccptr, Zic64b (64-byte CBO blocks), Za64rs (the LR/SC
  reservation names one exact address), Ziccif / Ziccrse /
  Ziccamoa / Zicclsm (aligned accesses atomic by
  construction; no caches, no speculation).
- **SBI:** BASE `get_spec_version` reports 2.0, but only a
  subset of SBI 2.0 is implemented: BASE, TIME, DBCN, HSM,
  IPI, RFNC, SRST, SUSP, plus legacy putchar/getchar. Not
  implemented: PMU, NACL, STA, CPPC, and none of SBI 3.0
  (MPXY, SSE, DBTR, FWFT). This is not SBI 2.0 compliance
  and not SBI 3.0.
- **Profiles:** RVA22 is complete except Zkt (a hardware
  timing property, not claimed) — every implementable RVA22
  item is done. RVA23 is complete except Zkt as well (H
  landed in Stage 4). See `ROUNDLOG.md` Stages 4, 6, 3
  and 4 for the per-extension status.
- **Ubuntu 26.04 / RVA23:** secondary sources agree Ubuntu
  26.04 LTS is an RVA23 port, but that exact release mapping
  was **not** verified against Ubuntu's own release notes in
  the research behind this repo — do not cite it as verified
  fact. RV64GC itself was retroactively standardised as
  RVA20; RVA23 v1.0 was ratified in October 2024, and the
  privileged manual is now at 1.13.
## Development

```bash
cargo test --workspace
```

Differential / architectural testing lives in `tests/` (Stage 2):

- `tests/differential/run-riscv-tests.sh` — the riscv-tests
  suite under `rv64-emu --system --tohost` (210/237 pass; the 27
  failures are unimplemented extensions + one Sdtrig test — see
  `tests/differential/README.md` and the Stage 2 ROUNDLOG).
- `tests/differential/diff.py` — lockstep user-mode comparison
  vs `qemu-riscv64` (QEMU not installed in this sandbox; the
  comparison is owed on the host machine, QEMU 11.1.0).
- `tests/differential/fetch-toolchain.sh`,
  `fetch-suites.sh` — provision the xPack GCC 15.2.0-1 toolchain
  and the suites under `$RISKY_SCRATCH` (not committed).
- `tests/riscof/` — the RISCOF DUT plugin (written, not run
  end-to-end; upstream moved to ACT4).
- `tests/act4/` — the ACT4 DUT files (forward path; UDB config
  is a draft, Sail not installed here).
- `crates/rv-linux-user/tests/corpus.rs` — the Rust corpus,
  including Stage 2 B and Zacas programs (14/14).

`rv64-emu --sig-dump BEGIN,END,FILE` (system mode) dumps a RAM
range when the run ends — the RISCOF/ACT signature dump.
## Documentation

- [`docs/STYLE.md`](docs/STYLE.md) — design, documentation and
  coding style for this project family.
- [`DESIGN.md`](DESIGN.md) — parallel-harts design.
- [`ROUNDLOG.md`](ROUNDLOG.md) — round-by-round build record.
- Crate guides: [`crates/rv-core/README.md`](crates/rv-core/README.md),
  [`crates/rv-devices/README.md`](crates/rv-devices/README.md),
  [`crates/rv-cli/README.md`](crates/rv-cli/README.md),
  [`crates/rv64-emu-gui/README.md`](crates/rv64-emu-gui/README.md).

## Licence

GPL-3.0-or-later. See [`LICENSE`](LICENSE).
