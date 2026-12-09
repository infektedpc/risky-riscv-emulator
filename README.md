# risky-ricv-emulator

A RISC-V 64 emulator entirely in Rust, for Linux. RV64GC + M/S/U
privilege modes + Sv39 + SBI + virtio (block / GPU / input), UART,
CLINT, PLIC. Boots Linux 7.4.0-rc6 and RustOS. CLI + libcosmic GUI
(Wayland only).

One repo, one workspace — this replaces the old four-repo split
(`rv-core`, `rv-devices`, `rv64-emu`, `rv64-emu-gui`). The old
`add-emulator-repos.sh` / `update-emulator-repos.sh` four-repo
scripts are superseded: there is only one repo to clone and pull
now.

## Layout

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

## Clone

```bash
git clone https://github.com/infektedpc/risky-ricv-emulator.git
cd risky-ricv-emulator
```

## Build

```bash
cargo build --release
```

Rust 1.99+. The GUI needs a Wayland session (Plasma Wayland);
it does not build against X11.

## Run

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
`RV64SNAP` magic + version 1 header, payload, FNV-1a
checksum; a version mismatch or corrupt file fails loudly
instead of misloading. See `crates/rv-devices/src/snapshot.rs`.

GDB remote stub (Stage 1): `--gdb-port PORT` listens on
127.0.0.1 for a GDB client; the run starts stopped and the
client drives continue / step / breakpoints.

GUI:

```bash
cargo run --release -p rv64-emu-gui
```

Load a kernel with the Browse button (Linux-kernel mode), pick a
disk, set Speed to `0` + Apply for unpaced, then Run.

## Tests

```bash
cargo test --workspace
```

## Status

- Multithreaded: one thread per hart, lock-free RAM, devices
  behind one mutex. Parallel smp4 ~7.14M instr/s vs sequential
  smp4 ~5.56M (~1.28x); a boot is mostly one hart working, so
  don't expect more from threads on boot workloads.
- Speed work in progress: software TLB for Sv39 + decode cache
  (see `DESIGN.md` and the research notes).
- Snapshots / checkpoints (Stage 2): full CPU + RAM + device
  state to a versioned file (`--snapshot-at` /
  `--snapshot-save` / `--snapshot-load`); the TLB and decode
  cache are dropped on restore and rebuild from the restored
  RAM and page tables; the disk is referenced by path.
- Gaps vs the field: no JIT, no snapshots of the GDB stub
  itself (it re-listens fresh on restore), no virtio-net, no
  V/B/H, no Sv48.
