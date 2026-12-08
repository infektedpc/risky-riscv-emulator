# rv64-emu-gui

A libcosmic GUI frontend for `rv64-emu`, the Rust RISC-V emulator for
Linux. Wayland only (no X11) — same libcosmic pin as Pluto, minus the
`"x11"` feature.

## Status

Steps 1–5 are done (see `ROUNDLOG.md`): app shell, emulator thread
with Run / Pause / Step / Reset + speed + instruction budget + status
line, UART terminal with input, guest display (framebuffer /
virtio-gpu scanout) with touch + keyboard in its own window (see
below), registers panel, demo
hello, and file loading via path fields with a **Browse...** button
in every load section that opens the system file dialog
(libcosmic xdg-portal chooser — the native KDE dialog on
Plasma/Wayland), and a matching **Browse...** button for a disk
image in the system-mode load sections. On-box 2026-12-07 Joel confirmed the GUI builds
and runs; the dialog click itself is his check.

## Use

- **Load demo hello** loads the embedded bare-metal `hello.elf`
  (system mode) and prints its three lines in the terminal.
- **User ELF / Bare-metal ELF / Linux kernel** switch the loader;
  press **Browse...** to pick the file in the system dialog —
  picking fills the field and loads it; or type a path and press
  **Enter** (kernel: also initrd + bootargs). Cancelling the dialog
  changes nothing.
- **Disk** (bare-metal ELF and Linux kernel): type a disk image
  path or press **Browse...** to pick one — it attaches to
  virtio-blk when the program is loaded (boot-time only: the guest probes
  the disk at boot, so it cannot be hot-swapped into a running
  guest). Empty means no disk, exactly as before.
- **Run / Pause / Step / Reset / Stop** drive the guest; **Speed** is the
  approximate instructions-per-second target (0 = unpaced);
  **Budget** auto-pauses after that many retired instructions.
  **Stop** halts the guest and clears everything back to a clean
  slate — fields, terminal, display, registers, memory — so
  another program can be tried. Safe with nothing loaded and
  safe twice.
- Terminal input goes to the guest UART in system mode. In user
  mode guest stdin is not wired (the syscall bridge reads host
  stdin directly) — input is dropped with a note.
- The guest display lives in its own window (opened at startup,
  like QEMU's separate display window): the live framebuffer /
  virtio-gpu scanout, 1024×768 by default, movable and resizable.
  The main window shows the display resolution and a **Show /
  Hide display** button — closing the display window (button or
  WM close) leaves the emulator running, and the button reopens
  it. With nothing loaded, or in user mode, the display window
  shows the no-frame state.
- Click the display to send touch; drag to send relative motion.
  **Keyboard → guest** arms host-key forwarding to virtio-input
  (letters, digits, Enter, Esc, Tab, Backspace, arrows, Space).

## Build

Clone the four repos side by side first — this GUI depends on
them through relative paths (`../rv-core`, `../rv-devices`,
`../rv64-emu/rv-linux-user`), so they must be siblings of this
repo, not nested inside it:

```sh
git clone https://github.com/infektedpc/rv-core.git
git clone https://github.com/infektedpc/rv-devices.git
git clone https://github.com/infektedpc/rv64-emu.git
git clone https://github.com/infektedpc/rv64-emu-gui.git
```

Then:

```sh
cargo build
cargo test
cargo clippy
cargo fmt --check
```

The sandbox has no display and no Wayland compositor, so the GUI cannot
be run or screenshotted here. Verification in the sandbox is `cargo
build` / `cargo test` / `cargo clippy` / `cargo fmt --check` plus
headless smoke tests of the emulator wiring behind the UI. Joel's
on-box run is the real visual verification.

## Layout

- `src/main.rs` — entry point (`cosmic::app::run`).
- `src/app.rs` — the libcosmic `Application` (state, messages, view).
- `src/emu_thread.rs` — the background emulator thread: command /
  event protocol, user + system emulators, output deltas, frame
  snapshots, status snapshots; headless tests live here.
- `assets/hello.elf.b64` — the demo hello ELF from the proven core's
  sample (`riscv-emulator-android/sample/hello/hello.elf`), base64
  text, decoded at runtime by a hand-written decoder in `src/app.rs`
  (no new dependencies). The binary `assets/hello.elf` itself is
  **not** pushed to GitHub — the snapshot-push route is UTF-8 only —
  which is why the demo is stored this way (a fresh clone used to
  fail to compile on the missing file). Regenerate the binary with
  `base64 -d assets/hello.elf.b64 > assets/hello.elf`, or rebuild it
  from the Android emulator's sample; the app does not need the
  binary file present to build.

## Emulator crates

Path dependencies on the sibling repos (all checked out side by
side — see "Build" above):

- `rv-core` — CPU, decoder, CSR file, memory buses.
- `rv-devices` — system bus, UART, CLINT, PLIC, framebuffer,
  virtio-MMIO, `SystemEmulator`.
- `rv-linux-user` — user-mode ELF loader + syscall bridge,
  `UserEmulator`.
