# rv64-emu-gui

A libcosmic GUI frontend for the Risky RISC-V emulator. Wayland only
(no X11) — same libcosmic pin as Pluto, minus the `"x11"` feature.
Part of the `risky-riscv-emulator` monorepo workspace.

## Status

Stages 1–6 of the Risky GUI rebuild (spec: `risky-gui-mockup.html`
in the emulator goal folder; the project order 2026-12-11: "build it
start stage one do it in order that does much less rewriting as
possible"). The window is a machine manager:

- **Left rail:** saved machines with live state (running / paused /
  powered off / finished), **+ New machine**. One machine instance
  runs at a time; switching is refused while a guest is loaded
  (Stop first) — a guest is never silently killed to switch.
- **Title-bar tabs:** Console, Display, Serial / UART, Emulator
  Log, Debug — in the very top title bar row, same row as the
  window title (`risky — <machine> (<state>)`, left) and the
  mode pill + window controls (right). Each detachable into its
  own window (drag the tab down out of the tab bar, double-click
  it, or its ↗ button) and dockable back (⇥ Dock back button,
  double-click the detached title bar, or close the window —
  close docks, a pane is never lost). Detached windows are
  client-decorated: the pane's tab label, machine, Dock back
  button and window controls sit in their title bar row itself,
  not in a strip below a server-drawn title bar. State
  survives both ways; a detached pane stays live and follows the
  active machine. (Tabs are data-driven.) Dragging a detached
  window back onto the tab bar is not possible on Wayland (the
  compositor owns window moves; no global pointer or window
  positions reach the app), so docking is button/double-click/
  close.
- **Main area:** Hardware (device tree, stage 3), Snapshots
  (named checkpoints in a branching tree, stage 5), and
  Performance (measured throughput chart, per-hart shares,
  host CPU, stage 6). None of them detach.
- **Toolbar:** one Run/Pause toggle whose label and color follow
  state, Step, Reset, Stop, the Engine dropdown
  (Interpreter / JIT / JIT + diff), Speed + Budget + Apply.
- **Status bar:** state, real MIPS from instret deltas (total
  across harts; the same tracker feeds Performance, so the
  two always agree), hart / privilege / paging / satp, device
  indicators (UART GPU NET BLK KBD SND) showing real attached
  state, and the note line.

Machine configs persist as JSON under the XDG config dir
(`$XDG_CONFIG_HOME/rv64-emu-gui/machines.json`, fallback
`~/.config/...`), versioned and tolerant of unknown/missing fields.
The schema is complete now — name, load kind (user ELF / bare-metal
ELF / Linux kernel), ELF path, kernel path, initrd path, disk path,
bootargs, RAM MiB, hart count, engine
(interpreter/JIT/JIT + diff, saved as `jit-diff`; old
interpreter/JIT configs still load), net
backend + MAC, sound backend — and **every field is honored at
load**. Stage 7 (console + power states) slots in without
migrating the file or rewriting the panes: panes are
self-contained modules with their own state and message types.

## Use

- **+ New machine** opens a stepped wizard (name → kernel file
  picker → storage: existing image or create a new one → harts +
  RAM → Save). Steps after the name skip cleanly; everything stays
  editable in **Hardware**, then **Run**. A disk image created in
  the wizard lands in `<config dir>/disks/` and is deleted again
  if you cancel or choose different storage. Rename/Delete live in
  the Hardware Machine section. The last machine cannot be
  deleted, and a loaded machine must be Stopped before delete or
  switch.
- **Hardware** edits the active machine: paths with **Browse...**
  pickers (native KDE dialog on Plasma/Wayland), bootargs, RAM
  slider (steps capped by host RAM with a reserve), hart count,
  engine, net backend + MAC, sound backend. Settings apply at next
  load — except picking a disk or releasing the RAM slider reloads
  a loaded system-mode guest immediately, as before the rebuild,
  and the engine switches live (below).
  Picking a file fills the field and loads staged halted; **Run**
  starts it. **Load demo hello** (Hardware, Machine section) loads
  the embedded bare-metal hello into the active machine's slot.
- **Run/Pause** is one toggle: Pause while running, Run to resume,
  boot fresh when powered off or finished. **Step** single-steps
  (from powered off it loads staged and steps once). **Reset**
  reloads the machine's config fresh, staged. **Stop** halts and
  unloads the guest and clears terminal/display — the
  configuration persists; Run boots it fresh. Safe with nothing
  loaded and safe twice.
- **Speed** is the approximate instructions-per-second target
  (0 = unpaced); **Budget** auto-pauses after that many retired
  instructions. Both fields do nothing until **Apply**.
- **Engine** (Interpreter / JIT / JIT + diff dropdown, toolbar
  or Hardware → Harts) persists to the machine config and
  switches live on a loaded system-mode guest, guest state
  carried over; with nothing loaded it applies at load, and
  user mode always interprets. JIT + diff checks every native
  instruction against the interpreter (exit PC + all GPRs,
  per instruction) and stops on the first disagreement with
  a report; it runs at interpreter speed or slower, and only
  JIT-lowered integer (RV64IM + B/Zicond) instructions are
  checked —
  fallback blocks run the identical interpreter path and are
  unchecked, so bugs shared with the interpreter are not
  caught. Armed breakpoints/watchpoints/run-until or a GDB
  session force exact stepping (interpreter, no checking)
  regardless, and on a host with no native JIT backend
  (non-Linux-x86-64) JIT/JIT + diff execute as the
  interpreter — the Performance tab shows the effective
  engine and why it differs from the config, and its
  differential card shows the since-load checked count or
  the last divergence report. (The project chose diff-vs-interpreter
  first on 2026-12-12, changing the mockup's "JIT + diff vs
  QEMU" label; QEMU diff is deferred. CLI parity: `--jit-diff`.)
- **Performance** shows measured numbers only: throughput MIPS
  (total all-hart retired deltas over wall time, the same value
  as the status bar), a last-minute chart of one bar per
  completed second (paused seconds read 0), instructions
  retired since load (a checkpoint restore counts from the
  restore), host CPU as this process's percent of one core
  from `/proc/self/stat` (parallel harts can exceed 100%) next
  to guest RAM, and per-hart bars labeled as each hart's share
  of instructions retired over the trailing 5 seconds.
  Samples reset on load, Stop, restore, and machine switch —
  two machines' throughput never blends into one chart.
- **Serial / UART** is the guest UART terminal; input goes to the
  guest in system mode. In user mode guest stdin is not wired (the
  syscall bridge reads host stdin directly) — input is dropped
  with a note.
- **Display** shows the framebuffer / virtio-gpu scanout. It starts
  detached in its own window (like QEMU's separate display
  window, 1024×768, movable and resizable); ⇥ Dock back — or
  closing the window — returns it to the Display tab, and
  detaching the tab brings the window back. One Display pane,
  one home at a time. Click the display to send touch; drag for
  relative motion; **Keyboard → guest** arms host-key forwarding
  to virtio-input; **Send Ctrl+Alt+Del** sends that sequence.
- **Emulator Log** records load/run/pause/fault/machine events
  with a level filter, Clear, and a typed monitor line (`help`,
  `info registers`, `pte`, `phys`, `watch`, `savevm <name>`,
  `checkpoints`). **Debug** is four synced panes (registers,
  disassembly, memory, breakpoints/watchpoints) tracking a
  selected hart, plus GDB stub attach (stage 4).
- **Snapshots** is the checkpoint tree: named checkpoints with
  timestamps, sizes and parent/branch structure; the node the
  guest descends from is marked. **+ Take checkpoint** (or
  monitor `savevm <name>`) branches from the current node;
  running guests pause → save → resume, paused/finished guests
  save in place. **Restore** validates disk identity, RAM,
  harts and file integrity before touching the guest, lands
  paused, and adopts the checkpoint's RAM/hart settings into
  the machine config; diverged state asks first. Delete
  re-parents children; rename is in place. Checkpoints are
  whole-RAM and uncompressed (about RAM size each; sizes and
  total are shown). Storage:
  `$XDG_CONFIG_HOME/rv64-emu-gui/snapshots/<machine-id>/`
  (`index.json` + one `.snap` per checkpoint), keyed by the
  machine's stable id so renames never orphan them; stage-4
  `savevm` directories migrate in. A hand-deleted `.snap` shows
  as a missing node, never a crash; a hand-copied `.snap`
  imports as a root on refresh. Deleting a machine keeps its
  checkpoints on disk unless the dialog box says delete them
  too. Armed breakpoints/watchpoints persist and re-arm across
  a restore; a one-shot run-until is cleared.

## Build

From the monorepo root:

```sh
cargo build --release -p rv64-emu-gui
cargo test --workspace
cargo clippy --workspace --all-targets
```

The sandbox has no display and no Wayland compositor, so the GUI
cannot be run or screenshotted there. Verification in the sandbox
is build / test / clippy / fmt plus headless tests driving the app
and emulator thread. the on-box run is the real visual
verification.

## Layout

- `src/main.rs` — entry point (`cosmic::app::run`).
- `src/app.rs` — the libcosmic `Application`: shell composition
  (rail, tab strips, toolbar, status bar, dialogs), message
  routing, machine operations, event application.
- `src/machine.rs` — machine config schema, runtime state,
  persistence (XDG JSON, versioned, tolerant).
- `src/theme.rs` — the mockup palette, custom libcosmic theme,
  shell style helpers.
- `src/checkpoints.rs` — checkpoint index/tree storage:
  per-machine `index.json` + `.snap` files, reconciliation with
  the directory (missing/imported/corrupt handling), stage-4
  legacy migration.
- `src/perf.rs` — the performance sampler (MIPS EMA, last-minute
  chart ring, retired-since-load, per-hart shares, host CPU
  from `/proc/self/stat`) feeding both the status bar and the
  Performance pane.
- `src/panes/` — self-contained panes (Display, Serial, Log,
  Debug, Hardware, Snapshots, Performance) with their own
  state/message types; detach/
  dock moves only which window renders a pane. Tab strips and
  the `PaneHomes` detach/dock state model are data in
  `src/panes/mod.rs`.
- `src/emu_thread.rs` — the background emulator thread: command /
  event protocol, user + system emulators, output deltas, frame
  snapshots, status snapshots (hart, satp, device state); headless
  tests live here.
- `src/host_ram.rs` — host RAM detection and the guest RAM slider
  steps/reserve rule.
- `assets/hello.elf.b64` — the demo hello ELF, base64 text decoded
  at runtime (the snapshot-push route is UTF-8 only, so the binary
  is never pushed). Regenerate with
  `base64 -d assets/hello.elf.b64 > assets/hello.elf`; the app does
  not need the binary present to build.

GUI-only dependencies: `serde` + `serde_json` for machine config
and checkpoint index persistence, and `libc` for
`sysconf(_SC_CLK_TCK)` host-CPU accounting (all already in the
workspace lockfile via libcosmic). The core crates stay
zero-dependency.
