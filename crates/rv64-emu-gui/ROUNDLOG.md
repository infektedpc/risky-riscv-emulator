# rv64-emu-gui ROUNDLOG

One entry per step: what landed, what was verified (exact commands and
results), known limits.

**Verification limits (apply to every step):** the sandbox has NO
display and NO Wayland compositor, so the GUI cannot be run or
screenshotted here. Verification is `cargo build` / `cargo test` /
`cargo clippy` / `cargo fmt --check` plus headless smoke tests of the
emulator wiring behind the UI. the on-box run is the real visual
verification.

**Push note (applies to every step):** pushes go to
`infektedpc/rv64-emu-gui` via the GitHub snapshot-push route
(UTF-8 files only). `assets/hello.elf` is a binary and is NEVER in a
push manifest; it is regenerable from
`riscv-emulator-android/sample/hello/hello.elf`. `target/` is never
pushed.

## Engine dropdown + JIT + diff vs interpreter (2026-12-12)

The project chose "Diff vs interpreter first" — an explicit
change to her mockup spec, which labelled the third
Engine option "JIT + diff vs QEMU"; QEMU diff is
deferred. Local only, uncommitted, on top of `702f462`.
Core harness/CLI details are in the root ROUNDLOG entry
of the same date; this entry covers the GUI surface.

- Engine is the mockup's 3-option dropdown
  (Interpreter / JIT / JIT + diff) in the toolbar and
  Hardware → Harts, replacing the JIT/Interpreter toggle
  buttons. Order/index/labels come from
  `Engine::ALL`; both dropdowns share the shell's
  `set_engine`, so switching stays live on a loaded
  system guest (thread applies it between chunks, guest
  state carried over, stored load spec updated so Reset
  keeps the engine).
- Config: `Engine::JitDiff` persists as `"jit-diff"`;
  old saved configs with `"interpreter"`/`"jit"` still
  load (round-trip test covers both). Machine settings
  carry the full engine to the emulator thread instead
  of a `jit: bool`.
- Effective-engine honesty extended: user mode, armed
  breakpoints/watchpoints/run-until, and GDB sessions
  force exact stepping (interpreter, no checking); a
  host/build with no native JIT backend (non-Linux-
  x86-64) executes JIT/JIT + diff as the interpreter and
  says so in the note, the Hardware blurb, and
  Performance. Selecting JIT + diff notes that checking
  runs at interpreter speed or slower and fallback ops
  are unchecked. The dropdown stays usable during
  GDB/debug (selection noted, takes effect after);
  a checkpoint in flight still refuses the change.
- Performance differential card is live (was the honest
  "no live harness" placeholder): since-load checked
  count + "in sync" while JIT + diff is effective,
  `DIVERGED` + the full last-divergence report (GUI
  disassembly line, then the core report), "not
  checking" when JIT + diff is configured but not
  effective, and "off" otherwise. Status snapshots carry
  engine + checked count + divergence from the thread;
  a divergence finish is surfaced as an error note.
  Card states are a pure helper with unit tests.
- Tests: config round-trip incl. old configs, dropdown
  index/order/system mapping, effective-engine truth
  table extended (JitDiff × user/debug/GDB/no-backend/
  nothing-loaded), live dropdown switching
  Interpreter→JIT→JIT + diff→Interpreter on a loaded
  guest with persistence and honest notes, emu-thread
  live switch to JIT + diff on a pure-integer loop guest
  asserting a checked count in status (demo hello's
  blocks all fall back and would check nothing), and
  diff-card state tests.
- Verification (sandbox, no display): baseline
  `cargo test -p rv64-emu-gui` 168 passed / 0 failed →
  170 passed / 0 failed. `cargo build -p rv64-emu-gui`
  clean, `cargo fmt --check` clean, clippy clean for
  this crate. Core/devices/CLI counts are in the root
  ROUNDLOG entry.
- Owed on the host machine (Wayland visual proof): dropdown
  renders and switches, a real guest in JIT + diff with
  the Performance checked count growing, divergence
  card/report if one ever fires. Nothing pushed,
  nothing committed; pushes require maintainer approval.

## Full serial/console output, follow-the-tail scroll, earlycon defaults (2026-12-12)

the follow-ups ("Show the full serial output", "Add
earlycon as well"), local only (uncommitted, on top of
`5e1d014`):

- Serial and Console panes retained only the last 8,000
  chars, so the start of every Linux boot log scrolled
  away irretrievably even though the core keeps the full
  UART output. Retention bound is now 4 MiB
  (`serial::TERMINAL_CAP_BYTES`, shared by Console):
  any realistic boot plus a long session (~50k lines),
  still bounded against a guest flooding forever.
  Trimming is chunked (cut back to the cap only once a
  cap/4 slack has accumulated) so appends stay amortized
  O(1) at the bound instead of memmoving the whole tail
  per batch. Save already wrote the retained text, so
  it now writes the full output; regression tests push
  >200k streamed in batches and assert first line,
  whole text, and Save payload all survive. The view
  also borrows the terminal string instead of cloning
  megabytes per redraw.
- Scroll: new output force-snapped Serial, Console and
  Log to the bottom on every poll, yanking the view
  away from anyone scrolled up reading. Each pane now
  tracks pinned-to-bottom from `on_scroll` (shared
  `panes::viewport_at_bottom`, 4 px epsilon) and the
  shell snaps only while pinned; scrolling back to the
  bottom, clearing, or a fresh load repins. (Log's
  500-entry retention cap is unchanged — separate
  question, not asked.)
- Default bootargs gain earlycon:
  `earlycon=uart8250,mmio,0x10000000 console=ttyS0
  console=hvc0` (`machine::DEFAULT_BOOTARGS`), so the
  kernel prints to the Serial tab from the earliest
  moment and an early panic (like the current
  `shmem_init` one) is visible there instead of only in
  the log buffer via GDB. Explicit MMIO form because
  the DTB `chosen` node has no `stdout-path` for bare
  `earlycon` to self-configure from; the address is
  risky's 16550 UART (byte-wide registers, LSR THRE
  always set, so the earlycon poll never blocks).
  `earlycon=sbi` would work too (legacy putchar lands
  in the same UART output) but MMIO is the standard
  QEMU-virt form with no firmware in the per-char path.
  Normal Linux behaviour, not a bug: the earliest lines
  may print twice on Serial (earlycon, then replayed
  when `ttyS0` registers) before earlycon hands over.
  Saved machine configs are NOT rewritten — existing
  machines need the earlycon added under Hardware →
  Boot, or a new machine.
- CLI default also gains earlycon
  (`earlycon=uart8250,mmio,0x10000000 console=ttyS0`):
  it writes to the same UART the CLI already echoes to
  stdout, so early panics become visible there too; the
  earlier CLI reasoning against `console=hvc0` (two
  devices echoing to one stdout, dead `/dev/console`
  login) does not apply to earlycon, whose only cost
  is the transient duplicated early lines. Help text
  and the reasoning comment updated.
- Verification (sandbox, no display): baseline
  `cargo test -p rv64-emu-gui` 163 passed / 0 failed →
  168 passed / 0 failed after (+5: large-output
  retention + Save-whole and scroll-pin tests for
  Serial and Console, scroll-pin for Log; cap tests
  updated for the new bound). `cargo build
  -p rv64-emu-gui` and `-p rv-cli` clean;
  `cargo fmt --check` clean on both crates; clippy
  shows only the pre-existing rv-core/rv-devices
  warnings, none in touched code. `cargo test -p
  rv-cli`: 3 passed / 2 failed, the known hello.elf
  false positives. On-box proof still owed on the host machine: boot Linux and see early messages (and the
  panic, until it is fixed) on the Serial tab, scroll
  up mid-boot without being yanked down, and scroll
  back through the whole boot log.

## Console lights up by default, Display starts attached, Display path fixed (2026-12-12)

the three follow-ups after the stage-7 audit, local only
(uncommitted, on top of `8f6376e`):

- Default bootargs for new/default machines are now
  `console=ttyS0 console=hvc0` (`machine::DEFAULT_BOOTARGS`),
  so a default Linux boot talks to both the Serial/UART tab
  and the Console tab instead of leaving Console dark.
  `hvc0` is last on purpose: Linux treats the last
  `console=` as `/dev/console`, so the Console pane is
  primary once the virtio-console driver registers, while
  `ttyS0` still gets everything including early boot. A
  guest with no virtio-console driver is unaffected.
  Saved machine configs are NOT rewritten — an existing
  machine keeps its bootargs until edited under
  Hardware → Boot. The CLI default deliberately stays
  `console=ttyS0` only: both devices echo to the same host
  stdout there (naming both would double every kernel
  message) and host stdin feeds the UART only, so
  `/dev/console` on hvc0 would wait for input the CLI
  never sends. Hardware/Console hints and the bootargs
  placeholder updated to match.
- Startup opens only the main window, with the Display
  attached in its title-bar tab like every other pane
  (on-box report: "only opens up main with display attached
  already"). `PaneHomes::startup` is all-docked and
  `App::init` no longer spawns a Display window. Manual
  detach/dock afterwards is unchanged.
- Display path ("never seen display work yet"): the
  standard create→scanout→transfer sequence worked, but
  three guest sequences silently produced a black frame,
  each now fixed in `rv-devices` with a regression test
  that failed before and passes after: page-flip
  (transfer into the back buffer, then SET_SCANOUT —
  which zeroed the frame instead of presenting the
  resource's pixels), flush-only redraw (RESOURCE_FLUSH
  was a no-op; it now refreshes from backing and presents
  the rect), and fenced commands (the response zeroed
  the fence flag/id, leaving the guest's fence
  unsignalled). The cursor queue (queue 1) also never
  completed commands; it now drains. SET_SCANOUT honours
  the rect origin, and resource 0 disables the scanout.
  Headless end-to-end proof:
  `guest_gpu_scanout_reaches_display_pane_screenshot`
  drives the GPU through its MMIO registers as a guest
  driver would and asserts the emitted frame and the
  Display pane's screenshot PPM contain the drawn pixels.

Verification: `cargo test -p rv64-emu-gui` 163 passed /
0 failed; `cargo test -p rv-devices --lib` 176 passed /
2 failed (the same known hello.elf false positives);
`cargo build -p rv64-emu-gui` and `cargo check -p rv-cli`
clean; `cargo fmt --check` clean on all three touched
crates; clippy on the touched crates shows only
pre-existing warnings in untouched code. Still owed on
The host machine: the Wayland visual check — launch shows one
window with the Display tab present, a Linux guest's
Console tab lights up, and a guest picture actually
appears in the Display pane (Screenshot button is the
discriminator: picture in the PPM but not on screen =
presentation; black PPM = guest/device side).

## Risky GUI rebuild stage 7 — Console tab + power states (2026-12-12)

Final stage. Base: wizard pushed at `e440f7bb` (remote
re-verified before starting; local tree matched plus the
local-only haystack test, untouched and verified
byte-identical after). Unlike stages 1–6 this round also
touches the core, because the Console tab and honest
power states need real machinery: `rv-devices`
(virtio-console, SBI SRST/SUSP/HSM hart_suspend, power
state, snapshot v8), `rv-core` (version strings), and
`rv-cli` (power outcomes, console echo). Gate:
`cargo test --workspace` 680 passed / 0 failed (baseline
652 at `e440f7bb`); `cargo clippy --workspace
--all-targets` 0 errors, remaining warnings pre-existing
in untouched code; `rustfmt --edition 2021 --check`
clean on every touched file.

- virtio-console: slot 6, `0x10007000`, PLIC IRQ 7,
  device ID 3, single port (receiveq/transmitq, no
  control queue; honest features — no SIZE/MULTIPORT/
  EMERG_WRITE, config reads 0). DTB node added; default
  bootargs stay `console=ttyS0` (guest opts into
  `console=hvc0` or a getty; needs
  `CONFIG_VIRTIO_CONSOLE`). RX queue bounded 64 KiB,
  TX history 64 KiB, reset keeps host-side queues like
  net. Snapshot format v8 carries console pending/
  history + power state; v1–v7 still decode.
- Console title tab first in mockup order, detachable,
  own scrollback/input/Clear/Save, state survives
  detach/dock. CON indicator in the status bar;
  Hardware Overview/Serial name the device.
- Power Off / Sleep buttons send virtio-input
  KEY_POWER (116) / KEY_SLEEP (142); the guest decides
  (logind powers off / suspends; no handler = ignored,
  narrated; Stop remains the plug-pull). Nothing is
  killed and called graceful.
- Guest powering itself off (SBI SRST shutdown, legacy
  shutdown) lands powered-off but still loaded and
  inspectable; Run boots fresh, never resumes past the
  shutdown. SRST reboot reloads the machine config
  fresh (the thread holds no boot image for a restored
  checkpoint) and re-runs if it was running. CLI
  reloads its boot image the same way; RAM is rewritten
  where the image loads, not power-cycle zeroed.
- Guest suspend-to-RAM (SBI SUSP; HSM hart_suspend
  retentive + non-retentive too) parks harts with RAM
  preserved; state shows sleeping, toggle reads Wake;
  wake by Wake, Display click/keyboard, Serial or
  Console typing, or timer expiry, source narrated.
  Sleeping guest time advances at the run pacing rate.
  Step/run-until/debug-step refuse while sleeping;
  checkpoint of a sleeping guest saves and restores
  sleeping; machine switch/create/delete guard on the
  loaded guest, so sleeping and powered-off-but-loaded
  are never silently discarded. Reset reloads fresh
  staged; Stop unloads. SBI error codes corrected to
  spec (ALREADY_STARTED -7, was -5).
- Leftovers: Serial/Console/Log Save via the save
  picker (log saves all entries regardless of filter);
  Display Screenshot writes PPM (P6, no image crate);
  Display Fullscreen toggles its window mode (detached
  window if out, else main). Ctrl+Alt+Del verified
  unchanged (existing test).
- Headless proof: console queue protocol + DTB +
  snapshot round-trip incl. console/power; synthetic
  S-mode guests for SUSP sleep/wake (timer, UART,
  console, host), SRST poweroff/reboot, HSM
  hart_suspend both kinds; thread tests for
  sleep/wake/poweroff/reboot/checkpoint-sleeping;
  app state-transition tests.
- Not proven (the host machine is the verdict): everything
  visual; real Linux hvc0, poweroff, suspend (needs
  `CONFIG_SUSPEND` + SBI SUSP + wake sources; power/
  sleep keys need evdev + logind handling — BusyBox
  init likely ignores them); save-picker portal;
  fullscreen under KWin.

## New Machine wizard — stepped create flow (2026-12-12)

The project spec, verbatim: "in the create machine dialogs after
name machine should then ask and use a file picker for the
kernel then next the storage and a file picker or to create
a disk image then next there should be options to select
harts and ram then save". Queued after stage 6, before
stage 7. Base: stage 6 pushed at `eb52da78` (remote
re-verified before starting; local tree matched plus the
local-only haystack test, untouched). GUI-crate only; no
config schema change.

`+ New machine` is now a four-step wizard in exactly that
order — Name, Kernel, Storage, Harts and RAM — with a step
indicator, Back (preserves everything entered), Continue,
Cancel, and Save on the last step. Steps 2–4 are skippable:
Continue with nothing picked creates the machine bare, and
everything remains editable in Hardware. The wizard is
kernel-centric as specified: the new machine defaults to
the Linux kernel kind, and no kind selector was added to
the flow — user/bare-metal kinds stay reachable in
Hardware → Boot after creation, as before. Duplicate and
empty names are refused on step 1 (and re-checked at Save)
with the wizard staying open.

- Kernel step: path field + the existing xdg-portal Browse
  picker, with file facts (size, or amber not-found). A
  wizard pick fills the draft only — separate messages from
  the Hardware pickers, so it never loads into the active
  machine, and a pick arriving after the wizard closed is
  ignored.
- Storage step: No disk / Existing image (field + Browse,
  disk facts) / Create new image. Create takes a file name
  (defaulted from the machine name, sanitized) and a size
  (64 MiB – 8 GiB, default 512 MiB) and makes a real raw
  image in `<config dir>/disks/`: parent created,
  `create_new` so an existing file is refused and never
  overwritten, `set_len` sizing (sparse where the
  filesystem supports it, reads as zeros), final size
  verified, partial file removed on failure. The created
  image is tracked: cancel deletes it, choosing different
  storage deletes it at Save, creating again replaces it —
  it survives only as the saved machine's disk, and the
  step says so in the UI. Never silently orphaned.
- Harts + RAM step: hart spin button (1–16) and the RAM
  slider with the host-RAM reserve rule and
  preserved-for-host readout (same `host_ram` logic as
  Hardware → Memory; the draft follows the thumb directly
  since no guest sits behind the wizard), plus a summary
  line of all choices so Save is informed.
- Save creates the machine with exactly the chosen
  settings, persists it, and selects it — unless a guest
  is loaded, in which case it is created but not switched
  to (stage-1 rule, note says so). A checkpoint in flight
  keeps the wizard open with the refusal visible.

State machine + disk creation live in the new
`src/wizard.rs`, headless-tested; rendering/routing in
`app.rs` reusing the Browse task, `host_ram`, and the
Hardware disk-facts helper. One test replaced:
`new_machine_dialog_validates_name` tested the old
one-screen dialog and became the wizard flow tests;
`create_machine` now takes a complete `MachineConfig`
(test call sites updated mechanically).

**Verification:** `cargo test --workspace` — see the gate
counts in the round report (baseline 636 at `eb52da78`).
Clippy 0 errors, pre-existing warnings only; rustfmt clean
on touched files. No visual proof claimed — sandbox has no
display; the on-box run is the verdict.

## Risky GUI rebuild stage 6 — Performance tab + engine toggle (2026-12-12)

Stage 6 of the staged project order: the mockup's Performance
tab and toolbar engine toggle, with every number measured
and the differential-test proposal handled honestly. Base:
stage 5 pushed at `bff3e3b8` (remote re-verified before
starting; local tree matched plus the local-only haystack
test, untouched). GUI-crate only; no rv-core/rv-devices
changes. One new GUI-only dependency, `libc` (already in
the workspace lockfile via libcosmic), for
`sysconf(_SC_CLK_TCK)`.

What landed:

- **Performance pane** (`src/panes/performance.rs`, main
  strip next to Hardware and Snapshots, never detaches;
  stateless, no controls): the mockup's four stat cards —
  Throughput (live MIPS + effective engine), Instructions
  retired, Differential test, Host — then "MIPS, last
  minute" (one bar per completed second) and "Per-hart
  utilisation" bars.
- **Sampler** (new `src/perf.rs`, replaces the stage-1
  status-bar `MipsTracker`): one tracker feeds the status
  bar and Performance with the same label string, so they
  cannot disagree. MIPS is the EMA of total all-hart
  retired-instruction deltas over wall time (multi-hart
  status-bar MIPS is now total machine throughput, not
  hart 0 only; single-hart unchanged). The chart is a
  60-bucket ring of completed one-second buckets; paused
  seconds close as honest 0, and a stalled UI spreads the
  measured instructions evenly over the elapsed seconds
  instead of spiking one bucket. Instructions retired is
  since load (base = first status after load; a checkpoint
  restore counts from the restore), reset on load, Stop,
  restore, machine switch, and delete — samples never
  blend two machines. Per-hart utilisation is each hart's
  share of instructions retired over a trailing 5-second
  window, labeled as exactly that (not a busy fraction;
  the core exposes no per-hart busy time). Host CPU is
  this process from `/proc/self/stat` (utime+stime over
  wall time, percent of one core — parallel harts can
  exceed 100%), labeled as such, next to the machine's
  guest RAM.
- **Differential test**: there is no live JIT-vs-QEMU
  lockstep harness, so the card is present but says
  plainly "no live harness" with no sync state, and the
  toolbar toggle ships only JIT / Interpreter (mockup
  order) — no "JIT + diff vs QEMU" option until a harness
  exists. Nothing is faked.
- **Engine toggle** (toolbar segmented control after the
  run controls, and the Hardware Harts editor, sharing one
  `set_engine` path): persists to the machine config and
  switches live on a loaded system guest via a new
  `Command::SetEngine` — rv-devices `set_jit` only sets a
  flag the next bulk `run()` consumes, so the switch lands
  between chunks with guest state carried over, and Reset
  keeps the engine. Nothing loaded: applies at load. User
  mode: config only, always interprets. The UI shows the
  effective engine, not just the config: armed
  breakpoints/watchpoints/run-until or a GDB session force
  exact stepping (interpreter), and Performance says so
  ("config JIT — breakpoints armed force exact stepping").
  The toggle is disabled while the GDB stub owns execution
  (like the run controls) and during a checkpoint
  take/restore. Status snapshots now carry per-hart
  retired counters and the thread's own jit flag (the
  shell's source of truth for the loaded guest's engine);
  the old hart-0-only `instret` field is gone.

Verification (headless; sandbox has no display): perf
tests (MIPS only while running, all-hart summing, chart
bucket closing incl. paused zeros and stall spreading,
60-second cap, retired-since-load base, per-hart shares
and window sliding, reset, `/proc/self/stat` parsing with
a parenthesised comm, CPU-percent math, live self-read,
count formatting); thread tests (live engine switch on a
loaded guest survives Reset, per-hart status counters);
app tests (effective-engine truth table, toggle persists
+ honest notes incl. armed run-until, sampler fed from
status events and reset on switch). `cargo test
--workspace` — **636 passed, 0 failed** (baseline 621 at
`bff3e3b8`; +15 net). `cargo clippy --workspace
--all-targets` — 0 errors, only pre-existing warnings
(rv-core/rv-devices, and the GUI large-enum-variant),
none new. `rustfmt --check` clean on touched files.
Visual proof is the on-box run.

## Risky GUI rebuild stage 5 — Snapshots tab + checkpoint tree (2026-12-12)

Stage 5 of the staged project order: named checkpoints in a
branching tree, exactly the mockup workflow — restore one,
run, take a new checkpoint, and it branches from the
restored node. Base: stage 4 pushed at `873bf23a` (remote
re-verified before starting and again before reporting;
local tree matched plus the local-only haystack test,
untouched). GUI-crate only; no rv-core/rv-devices changes.

What landed:

- **Storage/index** (new `src/checkpoints.rs`):
  `<config dir>/snapshots/<stable machine id>/index.json` +
  one `<checkpoint-id>.snap` per node. Machines gained a
  stable `id` in `machines.json` (older configs derive a
  deterministic legacy id on load; duplicate ids are
  repaired with a warning), so renaming a machine never
  orphans its checkpoints. Index records name, parent,
  timestamp, file, RAM, harts, disk path + capacity, size,
  steps at save, mode, and the current-lineage marker.
  Reconciliation on open/refresh: hand-copied `.snap` files
  import as roots, hand-deleted files stay as missing nodes
  (never crash, never silently vanish), a corrupt index is
  moved aside and rebuilt from the files with a warning,
  stage-4 `snapshots/<machine-name>/` directories migrate
  into the stable-id directory (duplicates stay put with a
  warning, never overwritten).
- **Snapshots pane** (`src/panes/snapshots.rs`, main strip
  next to Hardware, never detaches): mockup header, count +
  total size + whole-RAM/uncompressed honesty note, name
  entry with timestamped default, tree rows (indent, branch
  glyph, timestamp, size, RAM/harts, missing/orphan badges,
  current-lineage/diverged/last-lineage markers), selected
  details, Restore/Rename/Delete, Refresh from disk.
- **Take**: GUI and monitor `savevm <name>` share one path
  and one name grammar; duplicates/invalid names, no guest,
  user-mode guest, and GDB-listening are refused visibly.
  Running guest pauses → saves → resumes (also on failure);
  paused/finished saves in place. The file lands via temp
  sibling + rename; the index record is inserted only after
  the save event returns real metadata.
- **Restore**: shell pre-validates (missing file, header vs
  index, RAM/hart adoptability, exact disk path + capacity
  for known checkpoints); the thread then builds a fresh
  candidate emulator and restores into it, swapping only on
  full success — corrupt/truncated/mismatched restores leave
  the current guest untouched and resumed if it was running.
  **RAM/harts are adopted** from the checkpoint into the
  machine config (stated in pane, log, and note); the disk
  must match exactly. Diverged guest state asks for
  confirmation first (after validation). Guest lands paused;
  Serial pane shows the restored UART history; armed
  breakpoints/watchpoints persist and re-arm; one-shot
  run-until clears (logged).
- **Delete/rename**: confirm dialog; children re-parent to
  the deleted node's parent; current marker follows.
  Deleting a machine keeps checkpoints on disk by default
  (dialog shows count/size/location, checkbox deletes them
  too; failure aborts the machine deletion).
- **Monitor**: `savevm <name>` creates a tree node under the
  current parent; `checkpoints` / `info checkpoints` lists
  the same tree the tab shows.
- One take/restore at a time: while pending, run/step/
  reset/stop/switch/create/rename/delete/load/config edits/
  guest input are refused visibly so a completion can never
  land on the wrong machine.

Verification (headless; sandbox has no display): checkpoint
store tests (branch/reopen, duplicate/rename, delete
re-parenting, missing file, unknown-file import, legacy
migration + rename safety, corrupt-index rebuild, name
grammar, usage/delete); thread tests (take → run → restore
rewinds pc/register/memory and re-arms a breakpoint;
corrupt/truncated/RAM-mismatched restore leaves a running
guest untouched and resumed; save-while-running resumes);
app tests (monitor+GUI branching agreement, validation
refusals + RAM/hart adoption, take refusals, delete
re-parenting through the dialog, rename/switch/delete
disposition). `cargo test --workspace` — **621 passed, 0
failed** (baseline 603 at `873bf23a`; +18 new).
`cargo clippy --workspace --all-targets` — 0 errors, only
pre-existing warnings (rv-core/rv-devices, and the GUI
large-enum-variant), none new. `rustfmt --check` clean on
touched files. Visual proof is the on-box run.

## Risky GUI rebuild stage 4 — Debug tab + monitor line (2026-12-12)

Stage 4 of the staged project order: the Debug pane is the
mockup's four synced panes, and the Emulator Log gets its
typed `(risky)` monitor line. Base: stage 3 pushed at
`36217dbe` (remote re-verified before starting and again
before reporting; local tree matched plus the local-only
haystack test, untouched).

What landed:

- **Debug pane** (`src/panes/debug.rs`, rewritten; shared
  types in new `src/debug.rs`): hart picker (pc, privilege,
  stopped marker per hart) retargeting all four panes;
  Registers (x0–x31 ABI names, f0–f31, fcsr, CSRs grouped
  Counters/Supervisor/Machine, changed values amber versus
  the previous snapshot of the same hart); Disassembly
  (window around pc, `▶` current instruction, gutter
  `●`/`○` click toggles a breakpoint, Go to PC / Prev /
  Next); Memory (address entry, Go to sp / Go to pc,
  virtual-through-translation vs physical toggle, follow
  manual/pc/sp, unreadable bytes `??` never zeros, MMIO
  side-effect warning on physical); Breakpoints +
  watchpoints (add/remove/enable-disable, read/write/access
  kind, length, hit counts). Freshness is labeled from the
  snapshot itself — captured-while-running says so, paused
  says current. State survives detach/dock (stage 2).
  User mode keeps registers/disassembly/memory and says
  plainly that breakpoints/watchpoints need system mode.
- **Exact stops** (`src/emu_thread.rs`): while any
  breakpoint, watchpoint, or run-until is armed in system
  mode the thread bypasses bulk run, turns block chaining
  and JIT off on every hart, and steps one instruction per
  hart per round through the GDB target machinery
  (`gdb_step_round`), checking the watchpoint latch then
  breakpoint/run-until pc after every round — so a
  breakpoint mid-block cannot be retired through unseen.
  The pane states this. A breakpoint at the current pc
  steps over on Run (GDB continue semantics); run-until
  likewise; breakpoint beats run-until at the same pc;
  one-shot run-until clears on any stop/finish/load/Stop.
  Armed lists persist across reloads and machine switches
  (switching logs a warning); watchpoints reinstall on
  load. Watchpoints ride the core's translating-bus data
  path (same coverage as the stub's Z2/Z3/Z4: guest data
  accesses through translation; not instruction fetch, not
  DMA/device writes). Hits pause the guest and the log
  narrates which breakpoint/watchpoint fired and where.
- **Disassembler** (new `src/disasm.rs`, GUI crate — none
  existed in the tree): compact formatter over
  `rv_core::decode`/`expand_compressed`. RV64I/M/A/F/D
  plus the B, Zicond, Zba/Zbb/Zbs, Zacas, Zabha,
  Zicbom/Zicboz, and H forms the core decodes; compressed
  instructions print expanded (`addi a0, a0, 1`, not
  `c.addi`). Vector loads/stores get `vle`/`vse` family
  names; vector arithmetic prints structured
  `vop funct6=…` rather than guessed mnemonics.
  Unknown/reserved encodings print `.word`/`.half`,
  unreadable bytes `<unreadable>` — never guessed.
- **Attach GDB…**: starts the existing stub from the GUI
  (port field, 0 = ephemeral; exact
  `target remote :<port>` shown). Semantics, stated in the
  pane: guest pauses while listening; on connect the stub
  takes over execution and the toolbar run controls
  disable; blocks/JIT are forced off for the session so
  stub breakpoints are exact; GUI watchpoints clear during
  the session (stub Z3/Z4 govern) and re-arm after.
  Detach from the pane, client detach/disconnect, and
  listen-cancel all return the guest paused under GUI
  control; GDB kill finishes the guest. Host detach uses a
  shared atomic flag — the thread is inside the stub's
  serve loop and cannot read GUI commands there.
- **Monitor line** (`src/panes/log.rs` foot): `(risky)`
  prompt, Enter submits, output lands in the log. Real
  commands: `help`, `info`, `info registers`, `satp`,
  `pte`/`walk <va>`, `phys <addr> <len>`, `mem <va> <len>`
  (GUI dumps capped at 4096 bytes, error points at Attach
  GDB for bulk), `watch`, and `savevm <name>` wired to the
  existing snapshot save (small enough to do now; files
  land in `<config dir>/snapshots/<machine>/<name>.snap`,
  ready for stage 5's tree). Unknown commands error
  visibly. Monitor reads target the Debug pane's selected
  hart.
- **Non-GUI files touched** (flagged for the push):
  `crates/rv-devices/src/system.rs` (new
  `debug_hart_summaries()` + `set_debug_execution()`;
  haystack test byte-identical), `crates/rv-devices/src/lib.rs`
  (export), `crates/rv-devices/src/gdb.rs`
  (`serve_interruptible` + timeout-vs-EOF packet reads for
  host detach; existing `serve()` unchanged in behavior).
  `StatusSnapshot` lost its now-dead regs/cycles/halted/
  exit_code fields — register reads moved to debug
  snapshots.

**Test changes:** none removed or weakened (one step test
now reads a1 through a debug snapshot). 16 new tests
(GUI crate 86 → 102), including headless machinery proof
against a synthetic bare-metal guest: breakpoint stops at
the exact pc with a1/disassembly/memory verified at the
stop and resume steps over without re-firing; watchpoint
stops on a known store with the post-store pc; run-until
stops at target; monitor commands return real bytes and
unknown commands error; Attach GDB over a real socket
(`?` packet answered, host detach returns control,
run-until works after); savevm writes a real snapshot
file. Plus disassembler known/unknown/compressed cases,
parser/hexdump, pane state (gutter toggle, watchpoint
validation, change highlighting, follow refresh), and
monitor-submit.

**Verification:** baseline `cargo test --workspace` 587
passed / 0 failed at `36217dbe`. After stage 4: **603
passed / 0 failed**. `cargo clippy --workspace
--all-targets`: 0 errors, warnings exactly the stage-3
pre-existing set (rv-devices 3 lib + 2 test, rv-core 1,
GUI large-enum 1), none new. `rustfmt --check` clean on
touched files. Nothing pushed — the on-box run is the
visual verdict, and the push waits for his tap.

## Risky GUI rebuild stage 3 — Hardware as a device tree (2026-12-11)

Stage 3 of the staged project order: the Hardware pane is the
mockup's device tree — Overview, Harts, Memory, Storage,
Network, Display, Serial, Boot on the left, the selected
node's editor on the right, curated to risky's actual
platform. Presentation and editor completeness only: the
config schema did not change, every stage-1 field is still
honored at load, and the disk-pick / RAM-release reload
behaviors are preserved exactly. Base: stage 2 pushed at
`475c4a49` (remote re-verified before starting; local tree
matched plus the local-only haystack test, untouched).

What landed:

- **Tree + editor** (`src/panes/hardware.rs`, rewritten):
  nodes are data (`HwNode::ALL`) with a live value caption
  under each label (hart count + engine, RAM size, disk
  name, backend, …) read from the config. The stage-1
  settings form's sections became the node editors; the
  apply-at-load hint line stays on top, with per-node hints
  where they matter. Hardware still never detaches.
- **Sound node added** between Display and Serial: the
  mockup tree names no home for virtio-snd's backend
  setting, so one curated node was added and stated.
  virtio-rng (nothing to configure) appears in the Overview
  platform inventory; virtio-input sits under Display,
  where it is used. No node exists without something real
  behind it.
- **Overview:** name + Rename/Delete, state, load kind,
  configured-hardware summary, live loaded-guest line (hart
  count, hart 0 mode/pc/satp, attached devices from the
  status snapshot), and the fixed platform inventory
  (virtio slots 0–5 with addresses/IRQs, UART, PLIC/CLINT,
  framebuffer) as facts.
- **Harts:** count editor + engine selector (the toolbar
  toggle is stage 6; editing here is correct), live
  loaded-guest hart line, and an honest note when the
  loaded guest's count differs from the config.
- **Memory:** the stage-1 slider with identical semantics,
  plus the mockup readout — guest size, host total,
  preserved-for-host (follows the thumb while dragging;
  `host_ram::preserved_for_host_mb`, equals the reserve at
  max guest), max guest, RAM placement/DTB facts. Unknown
  host RAM says so and shows no invented numbers.
- **Storage:** disk path + Browse (pick reloads a loaded
  guest, preserved), real image facts (exact bytes, whole
  512-byte sectors), honest no-disk and file-not-found
  states, slot fact, attached-in-loaded-guest line.
- **Network:** backend selector + MAC editor with
  validation. An invalid MAC is refused with a visible
  error and never stored — the pane holds it as a draft,
  the config keeps the last valid address (stage 1 stored
  every keystroke and failed at load). Drafts reset on
  machine switch/create/delete.
- **Display / Serial:** fixed platform facts only (gpu
  slot, 1024×768 scanout fixed in the core, framebuffer,
  input slot; 16550 UART address/IRQ) — no fake controls.
  Bootargs stay under Boot; Serial points there.
- **Boot:** kind selector, ELF/kernel/initrd paths with
  Browse pickers (pick = fill + load staged, preserved),
  bootargs, and the demo-hello entry point.
- **User mode:** the tree shape never changes; system-only
  nodes show their kept config values with the reason they
  do not apply, instead of editors that would silently do
  nothing. Overview/Boot work for every kind.

**Test changes:** none removed or weakened. 9 new tests
(GUI crate 77 → 86): tree node order/labels/system-only
split; node summaries; disk facts none/missing/present;
MAC draft validation transitions; preserved-for-host math
(incl. reserve equality at max guest); node selection
routing + every editor builds headless for every load kind;
MAC refused/stored through the shell incl. persistence and
draft reset on switch; edits from every node persist and
`settings()` carries them; disk-pick and RAM-release reload
semantics intact through the tree layout.

**Verification:** baseline `cargo test --workspace` 578
passed / 0 failed at `475c4a49`. After stage 3: **587
passed / 0 failed**. `cargo clippy --workspace
--all-targets`: 0 errors, pre-existing warnings only
(rv-devices 3 lib + 2 test, rv-core 1, GUI large-enum 1 in
untouched `emu_thread.rs`), none new. `rustfmt --check`
clean on touched files. GUI-crate-only change
(`panes/hardware.rs`, `host_ram.rs`, `app.rs` wiring +
tests); zero rv-devices/core changes. Nothing pushed —
The on-box run is the visual verdict (tree, editors,
readouts), and the push waits for his tap.

## Risky GUI rebuild stage 2 — detachable title-bar tabs (2026-12-11)

Stage 2 of the staged project order: the four title-bar panes
(Display, Serial / UART, Emulator Log, Debug) tear off into
their own windows and dock back, keeping all state. Window
management only — no pane internals were rewritten; the same
pane `view` renders in either home and the same messages
route, exactly as stage 1 architected. Base: stage 1 pushed
at `7b2b5c3e` (remote re-verified before starting; local tree
matched plus the local-only haystack test, untouched).

What landed:

- **State model** (`src/panes/mod.rs`): `PaneHomes` — which
  title panes are out in windows. One pane, one home:
  detach-when-detached and dock-when-docked are no-ops
  reporting false, main-strip panes never detach, a detached
  pane leaves the tab strip and docking returns it to its
  natural place, fallback view is the first docked title tab
  or Hardware when all four are out (mockup rules).
- **Detach routes (all real):** drag a tab down out of the
  tab bar (>40 px down from the press; sideways drags never
  detach), double-click the tab, or its ↗ pop-out button
  (mockup `.popout`). Tabs are mouse areas, not buttons — a
  button captures the press and would hide it from drag
  tracking — with shell-tracked hover styling in the same
  palette. Drag tracking uses `event::listen_with` (window
  id + capture status): keyboard still forwards ignored
  events only (text fields keep their keys, virtio-input
  arming unchanged), mouse moves/releases are followed in
  the main window under Wayland's implicit pointer grab.
- **Dock routes:** ⇥ Dock back button in the detached
  window's header strip (mockup float-head: pane label,
  `risky — <machine>`, amber dock button), double-click that
  strip, or close the window — close docks, a pane is never
  lost, the emulator keeps running. Docking shows the pane.
- **Drag-window-back-to-dock: not possible on Wayland, not
  faked.** Evidence from the pinned libcosmic/iced
  (`ecc5fe4`): detached windows are server-decorated, so the
  compositor owns the move grab and the app receives no
  pointer events during it; `window::Event::Opened` position
  is documented "Not available in Wayland" and there is no
  global-pointer or window-position feed to detect overlap
  with the tab bar. So no "Release to dock" hint exists;
  docking is button / double-click / close. (Client-side
  decorations with `window::drag` would not change this —
  still a compositor grab with no position feedback.)
- **Display unified:** one Display pane, two homes. It
  starts detached in its own 1024×768 window, as before
  stage 2 (the reference QEMU-style display window is the default);
  its tab is absent while detached and returns on dock.
  The old Show/Hide window button is gone — detach/dock
  replaces it. Detaching an already-detached pane focuses
  its window instead of opening a second one. Display
  keyboard disarms on any home change.
- **Live detached panes:** guest output keeps flowing into a
  detached Serial window (scroll snap by widget id; only one
  home renders at a time so ids stay unique), registers keep
  updating in detached Debug, keyboard input works in
  detached Serial (its input line) and detached Display
  (armed forwarding, any window). Machine switching, Stop,
  Reset, Run/Pause keep stage-1 semantics with panes out; a
  detached pane follows the active machine, and window
  titles (`risky — <machine> · <pane>`) re-title on switch/
  rename. The Emulator Log narrates detach/dock with the
  mockup's lines.
- **Quit/persistence:** detached layout is session state
  only, never written to `machines.json`; quitting with
  panes detached cannot corrupt machine configs (persisted
  on every mutation as before). Next launch: Display
  detached, the rest docked.

**Test changes:** none removed or weakened. 13 new tests
(GUI crate 64 → 77): `PaneHomes` transitions/strip contents/
startup/fallback/Hardware-never-detaches; detach-dock
round-trip preserving serial scrollback + input + log filter
with narration asserted; close-window-docks (+ unknown-window
close ignored); display single-window invariant; all-four-
detached fallback + headless view construction; tab drag
down detaches / release cancels / sideways never detaches;
detached pane follows machine switch + titles; detach/dock
never touches the config file; display keyboard disarms on
home change.

**Verification:** baseline `cargo test --workspace` 565
passed / 0 failed at `7b2b5c3e`. After stage 2: **578 passed
/ 0 failed**. `cargo clippy --workspace --all-targets`: 0
errors, pre-existing warnings only (rv-devices 3 lib + 2
test, rv-core 1, GUI large-enum 1 in untouched
`emu_thread.rs`), none new. `rustfmt --check` clean on
touched files. GUI-crate-only change; zero rv-devices/core
changes. Nothing pushed — the on-box run is the visual
verdict (drag feel, tab strip, detached windows), and the
push waits for his tap.

## Risky GUI rebuild stage 1 — shell + machine list (2026-12-11)

The maintainer sent the Risky GUI mockup (interactive HTML + rationale,
`risky-gui-mockup.html` in the emulator goal folder) and ordered:
"build it start stage one do it in order that does much less
rewriting as possible". Staged order: (1) shell + machine list,
(2) detachable tabs, (3) Hardware device tree, (4) Debug tab,
(5) Snapshots/checkpoint tree, (6) Performance + engine toggle,
(7) Console (virtio-console core device) + power states
(Sleep/Power Off). This entry is stage 1, architected so stages
2–7 slot in: panes are self-contained modules with own state and
message types, tab strips / machine list / toolbar are
data-driven, the config schema is complete now, and the
emu_thread channel was extended, not replaced.

What landed:

- **Shell** (`src/app.rs` rewritten, `src/theme.rs` new): left
  machine rail, title-bar tabs (Display, Serial / UART, Emulator
  Log, Debug — no Console until virtio-console exists, stage 7),
  main-area strip (Hardware only; Snapshots/Performance append in
  stages 5–6), toolbar, status bar. Mockup palette (dark
  blue-grey #0d1218/#17202a family, teal #35c9a7/#7fe3c8, amber
  #e8a33d, light text #dbe4ee) as a custom libcosmic theme plus
  exact-color shell styles. Header title `risky — <machine>
  (<state>)`; mode pill (privilege · paging) at header end.
- **Machines** (`src/machine.rs` new): saved configs with live
  state (running / paused / powered off / finished — finished is
  the halted-but-loaded state, registers stay inspectable),
  + New machine dialog (name + load kind), rename dialog, delete
  with confirm. One instance at a time; the model is a list with
  an active one. **Switch semantics:** selecting another machine
  while a guest is loaded (running, paused, or finished) is
  refused with a note — Stop first; a guest is never silently
  killed. Create is allowed anytime and selects only when
  switching is allowed. Delete is refused for the last machine
  and for a loaded machine.
- **Config schema complete now:** name, load kind (user ELF /
  bare-metal ELF / Linux kernel), ELF path and kernel path
  (separate fields, switching kind preserves both), initrd path,
  disk path, bootargs, RAM MiB, hart count, engine
  (interpreter/JIT), net backend + MAC, sound backend (sink /
  WAV path). Persisted as one versioned JSON file under the XDG
  config dir, tolerant of unknown/missing fields; corrupt files
  are moved aside to `machines.json.corrupt` and a seed machine
  used. **Every field is honored at load** — hart count, engine,
  net backend/MAC and sound backend were wired through
  `MachineSettings` into the existing rv-devices API
  (`with_harts`, `set_jit`, `set_net_mac`, `set_net_backend`,
  `set_sound_backend`); zero rv-devices changes. GUI-only deps
  added: `serde` + `serde_json` (already in the workspace
  lockfile via libcosmic); core crates stay zero-dependency.
- **Panes** (`src/panes/` new): Display (frame, touch/drag,
  keyboard arm, Send Ctrl+Alt+Del, show/hide window — same view
  in tab and display window), Serial / UART (terminal + input +
  Clear; tail-cap UTF-8 boundary panic from the old shell fixed),
  Emulator Log (real events, level filter all/info+/warn+,
  Clear, cap 500), Debug (registers view moved unchanged; hart
  picker/disassembly/memory/breakpoints are stage 4), Hardware
  (settings form; sections named after the stage-3 tree nodes).
- **Toolbar:** Run/Pause ONE toggle (label + color follow state:
  teal Run, amber Pause), Step, Reset, Stop, Speed + Budget +
  Apply with the exact old semantics (fields inert until Apply,
  Speed 0 = unpaced; Budget kept next to Speed though the mockup
  doesn't draw it — dropping a working auto-pause feature was
  judged worse). No Sleep/Power Off yet (stage 7); no dead
  controls anywhere.
- **Status bar:** state dot + label, real MIPS from instret
  deltas, hart/privilege/paging/satp (emu_thread status event
  extended with hart, harts, satp via `gdb_satp`, and real
  device attached state read from the bus), device indicators
  UART/GPU/NET/BLK/KBD/SND as plain indicators (BLK only when a
  disk is attached; click-to-disconnect is a later stage), note
  line at the right (mirrored into the Emulator Log).
- **Semantics changes, deliberate:** Stop halts + unloads and
  **keeps the configuration** (old Stop cleared the path fields);
  Reset reloads the machine's config fresh (old Reset reloaded
  the thread's last-load bytes — so Reset after demo hello loads
  the config program, not the demo); Run from powered off /
  finished loads the config and runs it; Step from powered off
  loads staged and steps once. Preserved exactly: demo hello,
  Browse pickers in every mode (pick = fill + load staged; new
  initrd picker too), disk pick reloads a loaded system-mode
  guest, RAM slider steps/reserve/release-reload/survives-Stop,
  Speed/Apply, display second window with shell background,
  terminal input, registers, pause-on-fault. Config edits apply
  at next load except the disk-pick and RAM-release reloads; the
  Hardware form says so in a hint line. Persistence happens on
  every mutation including per-keystroke text fields (the file
  is a few KB).
- **Deliberately omitted from the mockup in stage 1:** Console
  tab (stage 7), Sleep/Power Off (stage 7), Snapshots and
  Performance tabs (stages 5–6), engine toggle in the toolbar
  (stage 6; engine lives in Hardware), monitor line in the Log
  (needs real monitor commands — Debug stage), Serial/Log Save
  buttons, Display Screenshot/Fullscreen, diff indicator (no
  live harness), reverse step (waits for checkpoints).

**Test changes (legitimate structure changes):** Stop tests now
assert config persistence instead of field clearing; RAM slider
tests drive Hardware messages; pick tests assert on the machine
config; `set_ram_size_applies_at_next_load` removed because RAM
moved from thread state into the config (the two remaining
`set_ram_size_*` tests cover reload + no-load); the stale-disk
hazard test was rewritten — the disk belongs to the machine now,
so Stop keeping it is the design, not a hazard.

**Verification:** baseline at head `34a43f11` was
`cargo test --workspace` 557 passed / 0 failed (GUI crate 56).
After stage 1: **565 passed / 0 failed** (GUI crate 64: machine
config round-trip/corrupt/clamp, state transitions,
select-while-loaded refusal, create/delete/rename rules,
Run/Pause label logic, tab-strip data model, MIPS tracker, plus
adapted pick/disk/RAM/Stop/demo tests). `cargo clippy
--workspace --all-targets`: 0 errors; pre-existing warnings only
(rv-devices 3 lib + 2 test, rv-core 1, GUI large-enum 1), none
new. `rustfmt --check` clean on every touched file. Remote head
re-verified `34a43f11` before starting; nothing pushed — the on-box run is the visual verdict, and the push waits for his tap.

## Stop button — halt + clean slate (2026-12-07)

The maintainer asked: "can we add a stop button to the gui and it stops the
emulation but also clears all the fields in memory so i can try
another one?" — yes. **Stop** sits next to Run / Pause / Step /
Reset and does both halves:

- `src/emu_thread.rs`: new `Command::Stop` / `Event::Stopped`.
  Stop halts the guest (`running = false`), drops the loaded
  emulator — which frees the guest's RAM, so the next load starts
  from fresh/zeroed memory — and forgets the last load spec, so
  Reset has nothing to reload afterwards; the thread is back to
  its startup state. It always replies with `Event::Stopped`,
  even with nothing loaded, so Stop twice (or Stop with nothing
  loaded) is a safe no-op and never errors. The reply is sent
  after any output already queued, so in FIFO order it wipes
  stale output that was in flight when Stop was pressed.
- `src/app.rs`: new `Message::Stop` + `stop_cleanup()`. Clicking
  Stop sends the command, then clears the UI to the startup
  slate immediately: loaded program forgotten, status back to
  unloaded, terminal + terminal input + display frame wiped, and
  every program path field emptied — ELF, kernel, initrd, disk —
  so no stale disk attaches to the next load; bootargs resets to
  the startup default (`console=ttyS0`) and the display keyboard
  disarms. The thread's `Event::Stopped` reply clears the
  terminal / frame / loaded state again on arrival. It does NOT
  clear the path fields on arrival — the user may have typed a
  new path while the reply was in flight, and wiping it would be
  wrong (pinned by a test). Speed / budget (settings) and the
  load-kind selection survive a Stop. Run / Pause / Step / Reset,
  the Browse dialogs, the disk picker's boot-time-only behavior,
  Enter-to-load, and demo hello are all unchanged.
- Tests (headless): 9 new, 33 total. Thread level — Stop with
  nothing loaded replies and stays unloaded; Stop twice is safe;
  Stop after a finished run unloads, makes Reset report "nothing
  to reset", and a fresh load prints the same three demo-hello
  lines and exits 0; a disk loaded, then Stop, then a fresh load
  without a disk sees an empty block device (no stale attach).
  App level — Stop clears fields, terminal, terminal input,
  frame, registers/pc, and loaded state and reports stopped;
  Stop with nothing loaded and Stop twice are safe; a fresh load
  after Stop does not trip on a cleared-away stale disk; the
  `Stopped` event wipes in-flight stale output but leaves a
  newly typed path alone. (Count note: the Load→Browse entry
  said 25 tests; the suite actually held 24 before this round —
  33 now, 24 existing + 9 new.)

**Verification:** `cargo build --offline` — OK.
`cargo test --offline` — **33 passed, 0 failed**.
`cargo clippy --all-targets --offline` — 0 warnings.
`cargo fmt --check` — clean (after one `cargo fmt` reformat
pass on the new tests). The button itself cannot be clicked in
the sandbox (no display/compositor) — the on-box check is
On-box check: load a program, Run it, hit Stop, confirm everything
clears, then load another program fresh.

Push (staged, not pushed): `src/app.rs`, `src/emu_thread.rs`,
`README.md`, `ROUNDLOG.md` to `infektedpc/rv64-emu-gui` (main).

## Load button → Browse button in every mode (2026-12-07)

The maintainer clicked Load and nothing visibly happened: Load only stages
the program (Run starts it) and the only feedback is the small
note line — and the kernel picker only showed in Linux-kernel
mode, so in the ELF modes there was no picker at all. Now every
load section has a **Browse...** button instead of Load.

- `src/app.rs`: the "Load" button is gone from the ELF row
  (user + bare-metal) and from the kernel bootargs row. In its
  place, the ELF row has a **Browse...** button (`Message::BrowseElf`,
  new) that opens the same async libcosmic xdg-portal chooser
  (title "Choose an ELF program", filters "ELF files" (`*.elf`,
  `*.bin`, the default) and "All files" (`*`)). Picking fills
  the ELF field and loads immediately via the new
  `apply_elf_path` — same validation, same error note, same load
  `Command` as a typed path — and never switches modes (the kind
  row's User/System selection stands). The kernel mode keeps its
  existing Browse... button (fill + load, unchanged). Cancelling
  changes nothing; a dialog failure reports in the note.
- The typed path fields stay editable, and pressing **Enter** in
  any of them now loads the typed path (`Message::Load`, new —
  `on_submit` on the ELF, kernel, initrd, bootargs, and disk
  fields), so a typed path still has a way to load with no Load
  button. The old `Message::LoadFromPaths` variant is removed
  (nothing else used it); the one test that drove it directly
  now drives `Message::Load`.
- Unchanged: **Load demo hello** stays as-is; the disk picker
  stays fill-only (boot-time attach — its note now says
  "attaches when the program is loaded" instead of "on the next
  Load", since there is no Load button anymore); Browse+pick
  still only stages the program halted — Run still starts it.
- Tests (headless): 6 new, 25 total. ELF pick fills the field
  and loads (readable temp file, no error note); picked missing
  file fills the field and reports `Error: cannot read …`;
  cancel changes neither field nor note; picking in user mode
  keeps the user kind; `Message::Load` with a readable ELF loads
  with no error and with a missing ELF reports the read error.
  The disk-note wording test was updated to the new text.

**Verification:** `cargo build --offline` — OK.
`cargo test --offline` — **25 passed, 0 failed** (19 existing + 6
new). `cargo clippy --all-targets --offline` — 0 warnings.
`cargo fmt --check` — clean. The dialog itself cannot be clicked
in the sandbox (no display/compositor) — the on-box check is
On-box check: Browse in each mode, pick a file, confirm it loads and
Run starts it.

Push (staged, not pushed): `src/app.rs`, `README.md`,
`ROUNDLOG.md` to `infektedpc/rv64-emu-gui` (main).

## Browse button — kernel file dialog (2026-12-07)

The maintainer asked for an open-file dialog to pick a kernel instead of
typing its path.

- Mechanism: libcosmic's **own** file chooser, not a new crate.
  The pinned libcosmic (`ecc5fe4`) already ships
  `cosmic::dialog::file_chooser::open::Dialog`; enabling the
  `xdg-portal` feature in `Cargo.toml` turns on its ashpd portal
  backend — the native KDE file dialog on Plasma/Wayland, which is
  what the maintainer runs. No `rfd` dependency was added, no second toolkit,
  still libcosmic only. The `ashpd`/`zbus` deps were already in
  `Cargo.lock`, so the build resolved fully offline.
- `src/app.rs`: a **Browse...** button next to the kernel path
  field (kernel mode only). Clicking it runs
  `cosmic::task::future` with the async portal dialog
  (`Dialog::new().title("Choose a Linux kernel")`, filters
  "Kernel files" (`*vmlinux*`, `*.elf`, `*.bin`, `Image*`, the
  default) and "All files" (`*`), so a deliberate non-ELF pick is
  never blocked) — the UI and the emulator thread keep running
  while the dialog is open. Picking a file sends
  `Message::KernelFilePicked(Some(path))`, which calls the new
  `apply_kernel_path`: fills the kernel field and loads exactly as
  if the path had been typed and Load pressed (same read, same
  error note, same `Command::LoadKernel`). Cancelling sends
  `KernelFilePicked(None)` and changes nothing; a dialog failure
  reports `Error: file dialog failed: …` in the note. The typed
  path field is untouched.
- Tests (headless, real `App` via `Core::default()` +
  `spawn_emulator()`): picked file fills the field and loads
  (readable temp file, no error note); picked missing file fills
  the field and reports `Error: cannot read …`; cancel changes
  neither field nor note.
- `README.md`: Browse button noted in the intro and the Use
  section (also corrected the stale "GUI has not been run anywhere
  yet" — the maintainer confirmed on-box 2026-12-07 that the GUI builds and
  runs).

**Verification:** `cargo build --offline` — OK (Finished dev
profile in 8m 22s; the `xdg-portal` feature pulls in ashpd/zbus).
`cargo test --offline` — **13 passed, 0 failed** (10 existing + 3
new). `cargo clippy --all-targets --offline` — 0 warnings.
`cargo fmt --check` — clean. The dialog itself cannot be clicked
in the sandbox (no display/compositor) — the on-box click is
The on-box check: Browse, pick a kernel, confirm it loads.

Push: landed on `main`, head `acf51808` ("Add Browse button:
kernel file dialog via libcosmic xdg-portal chooser"), verified on
GitHub: `Cargo.toml`, `Cargo.lock`, `src/app.rs`, `README.md`,
`ROUNDLOG.md`.

## Step 1 — Skeleton (2026-12-04)

- Package `rv64-emu-gui` 0.1.0, edition 2021, own `[workspace]`.
- `src/main.rs`: `cosmic::app::run::<App>` with client decorations.
- `src/app.rs`: libcosmic `Application` shell — `APP_ID`
  `org.rv64emu.Rv64EmuGui`, header title "RV64 Emulator", dark theme
  forced via `core.set_theme(Theme::dark())`, placeholder body.
- `libcosmic` pinned exactly like Pluto
  (`rev ecc5fe4164e1c9024b932382d24ea41f24147e75`,
  `default-features = false`, features `wgpu`, `tokio`, `wayland`)
  — **no `"x11"`** (Wayland only, per project policy).
- Path deps on the sibling workspace: `rv-core`, `rv-devices`,
  `rv-linux-user` from `../rv64-emu/<crate>`.
- `assets/hello.elf` copied in from
  `riscv-emulator-android/sample/hello/hello.elf`
  (sha256 `c6aa5f0d304c3a661df10028b4006b4dc4cbadcffede2ab945a7078aa671082f`)
  for later steps; excluded from pushes (binary).
- `README.md` written.

Verification:
- `cargo build --offline` — OK (Finished dev profile in 50.18s).
  **Offline path worked**, but only after seeding `Cargo.lock` from
  Pluto's lock: a fresh offline resolve failed because every cached
  `pin-project-lite` (0.2.13/0.2.17/0.2.18) is yanked in the index,
  and tokio 1.54.1 requires `^0.2.11`. Pluto's lock pins 0.2.18, so
  the seeded lock resolves offline. No online fallback was needed.
  libcosmic itself compiled fine in the sandbox (Wayland dev libs,
  xkbcommon, udev, fontconfig, freetype all present).
- `cargo clippy --offline --all-targets` — no errors, 1 warning only
  (dead-code `Message::None` placeholder, replaced in step 2).
- `cargo fmt --check` — clean (after one `cargo fmt` import-order fix).
- `cargo test --offline` — 0 tests, ok.
- Two API fixes vs the plan, both from reading the pinned sources:
  `Core::set_theme` does not exist — theme is applied with
  `cosmic::command::set_theme(cosmic::Theme::dark())` returned from
  `init` (as Pluto does in `apply_theme_pref`); `widget::column()`
  takes its children as an argument in this iced rev.
- GUI NOT run: no display / Wayland compositor in the sandbox.
  The on-box run is the real visual verification.

Push: landed on `main`, head `1dca35f473c79a3150312fbd7eb73df94f2dc5a4`
(verified via `list_commits`; README.md confirmed readable on GitHub).
Note: the provider also created its own "Initial commit"
`a346197c4e1b2f17aa7c70b56fcab56868c65aa6` just before the snapshot, as
the snapshot-push doc warns. Pushed paths: Cargo.toml, Cargo.lock,
README.md, ROUNDLOG.md, src/main.rs, src/app.rs. `assets/hello.elf`
excluded (binary); sync record saved at
`~/workspace/rv64-emu-gui.muse-github-snapshot-sync.json`.

Next: step 2 — emulator thread + Run/Pause/Step/Reset + status line.

## Step 2 — Emulator thread + Run/Pause/Step/Reset + status line (2026-12-04)

- New `src/emu_thread.rs`: `spawn_emulator()` starts a background
  thread owning the emulator. UI → thread `Command`s
  (LoadUser / LoadSystem / LoadKernel / Run / Pause / Step / Reset /
  SetSpeed / SetBudget / InputBytes / InputEvent / RequestStatus /
  RequestFrame); thread → UI `Event`s (Loaded / Status / Output /
  Frame / Error / Note / Finished) over `std::sync::mpsc`
  channels. The UI polls the channel on a 50 ms timer subscription.
- Run loop: one chunk per ~50 ms tick, chunk = speed/20
  instructions (min 1,000; speed 0 = unpaced 1M/tick), sleeps the
  remainder so the pace approximates the speed target. Step runs
  exactly 1 instruction. Reset reloads the last load spec.
- Status snapshot: pc, privilege, cycles, instret, halted, exit
  code, x0–x31; the status line shows
  `pc=… mode=… cycles=… instret=… running/paused/halted [exit=…]`.
- Instruction budget auto-pauses at the limit with a Note.
- UI: Run / Pause / Step / Reset buttons, speed + budget text
  fields with Apply, status line.

Verification:
- `cargo build --offline` — OK, 0 warnings.
- `cargo test --offline` — 8 passed (see steps 3–5 for the
  per-step tests; the protocol tests here:
  `user_hello_runs_to_exit_zero_via_thread`,
  `step_advances_one_instruction_and_reports_status` (pc +4,
  instret 1, a1 = entry after the auipc),
  `pause_stops_progress` (instret frozen across two polls after
  Pause), `reset_reloads_the_program`,
  `bad_elf_reports_error_and_keeps_idle_state`).
- `cargo clippy --offline --all-targets` — 0 warnings (large
  enum variants boxed: `Event::Status`, `Message::IcedEvent`).
- `cargo fmt --check` — clean.

## Step 3 — UART terminal + input (2026-12-04)

- Thread drains output deltas each tick: user mode from the
  syscall bridge capture (`captured_stdout` / `captured_stderr`,
  `enable_capture` at load); system mode from `uart_output()`.
  Deltas arrive as `Event::Output`.
- UI: monospace scrollable terminal (tail-capped at 8,000 chars,
  snaps to the bottom on new output), text input + Send (appends
  `\n`), on-screen Enter (`\r`), Esc, Tab, and arrow keys (ANSI
  `ESC [ A/B/C/D`). Input goes to the guest UART in system mode
  (`SystemEmulator::push_input`).
- **Known limit — user-mode stdin is NOT wired:** the syscall
  bridge reads host stdin directly and `rv-linux-user` has no
  input-injection API, so terminal input in user mode is dropped
  with an `Event::Note` (and a hint under the terminal). The demo
  hello does not read stdin, so this does not affect it.

Verification:
- Headless test `system_demo_hello_prints_three_lines_via_thread`:
  demo hello via the thread, all three lines arrive via the
  channel exactly —
  `hello from rv64emu\r\nsbi: hello\r\ndbcn: hello\r\n` — and the
  run finishes with exit code 0.
- Headless test `user_hello_runs_to_exit_zero_via_thread`: the
  synthetic user-mode hello prints `hello from rv64-emu\n` via
  the channel and exits 0.

## Step 4 — Display view + input (2026-12-04)

- Thread snapshots the guest display: virtio-gpu scanout
  (`virtio[1].gpu.scanout_pixels`, when `has_scanout`) preferred,
  else the memory-mapped framebuffer (`SystemBus.fb.pixels`,
  both XRGB8888), converted to RGBA (`[B,G,R,X]` → `[R,G,B,255]`)
  and sent as `Event::Frame` (throttled to ~200 ms while running,
  plus on load / step / request). User mode has no framebuffer —
  no frames are sent.
- UI: `widget::image` with an `iced` RGBA `Handle::from_rgba`
  (verified in the pinned iced 0.14 sources), `ContentFit::Contain`
  (aspect-fit), in a fixed-height container. Click sends
  virtio-input touch press/release + SYN; drag sends relative
  mouse motion (`rel_x` / `rel_y` + SYN) — relative deltas, since
  the widget's on-screen size is not known to the message handler.
  Host keyboard → virtio-input (evdev codes for letters, digits,
  Enter 28, Esc 1, Tab 15, Backspace 14, arrows 103–108, Space 57)
  only while armed: clicking the display or the
  "Keyboard → guest" toggle arms it, so typing in text fields
  never leaks keys into the guest.

Verification:
- Headless test `system_frame_arrives_with_sane_dimensions`:
  `RequestFrame` after loading the demo hello returns a frame of
  1024×768 with `1024*768*4` RGBA bytes (the default framebuffer,
  all zeroes — the hello draws nothing).
- Headless test `xrgb_to_rgba_converts_channels`: `[0x11, 0x22,
  0x33, 0x44]` → `[0x33, 0x22, 0x11, 255]`.
- `cargo build --offline` — OK, 0 warnings.

## Step 5 — Registers view + demo hello + file loading (2026-12-04)

- Registers panel: pc + privilege + cycles + instret + halted +
  exit code, then x0–x31 in rows of 4 with ABI names, from the
  `StatusSnapshot` the thread streams (20/s while running).
- **Load demo hello** button: the embedded `assets/hello.elf`
  via `include_bytes!` (no runtime reference to the Android
  emulator's path), loaded as a bare-metal system ELF.
- File loading via path text fields + Load button (no chooser:
  `xdg-portal` / `rfd` features are not in this libcosmic pin):
  User ELF and Bare-metal ELF take an ELF path; Linux kernel takes
  kernel path + optional initrd path + bootargs (default
  `console=ttyS0`), wired to `load_elf` /
  `load_linux_kernel` through the thread's `LoadUser` /
  `LoadSystem` / `LoadKernel` commands. Load failures surface as
  `Event::Error` in the note line; the previous state is kept.

Verification:
- `cargo test --offline` — 8 passed, 0 failed (full suite:
  user hello exit 0, system demo hello three lines + exit 0,
  step/status, pause freeze, reset re-run exit 0, bad-ELF error,
  frame dimensions, XRGB→RGBA).
- `cargo build --offline` — OK, 0 warnings.
- `cargo clippy --offline --all-targets` — 0 warnings.
- `cargo fmt --check` — clean.
- Headless end-to-end for this step: the embedded demo hello
  loads via the thread and runs to halt with exit 0
  (`system_demo_hello_prints_three_lines_via_thread`).

Push: steps 2–5 landed in a single snapshot (they were built and
verified as one unit — the thread, terminal, display, registers,
and loader share `emu_thread.rs` / `app.rs` and cannot be split
into per-step snapshots retroactively). **Push NOT landed yet:**
the snapshot-push attempt 2026-12-04 ~22:05 MST hit
`approval_expired` — the approval card timed out before approval
tapped it, so nothing was written and the sync record is
unchanged (head still `1dca35f4…`). Coordinator retry 2026-12-04
~23:00 MST: first attempt died in a service restart mid-flight
(head re-checked afterwards, still `1dca35f4…` — nothing was
written); the `/tmp` manifest was wiped by the restart, so the
manifest was recreated at
`~/workspace/rv64-emu-gui-manifest.nul` (same 7 UTF-8 paths,
verified UTF-8, binary `assets/hello.elf` excluded); second
attempt also hit `approval_expired`. Exact retry command (head
still `1dca35f4…`):

```
/opt/hatch/bin/github push-files --owner infektedpc --repo rv64-emu-gui --branch main --message "Steps 2-5: emulator thread + Run/Pause/Step/Reset, UART terminal, display, registers + demo hello + file loading" --source-dir <workspace>/rv64-emu-gui --paths-file <workspace>/rv64-emu-gui-manifest.nul
```

Re-verify the head still matches `1dca35f4…` before retrying;
on success append the confirmed SHA to
`~/workspace/rv64-emu-gui.muse-github-snapshot-sync.json` and
update this entry. The push needs an approval tap on the approval
card — it expires if not tapped in time, so retry only while
he is around to tap it.

Next: the on-box run — the real visual verification (window,
terminal, display, registers, demo hello, file loading).

**Push update 2026-12-04 ~16:35 MST:** Steps 2–5 push LANDED after two earlier approval timeouts — head `788536f9` ("Steps 2-5: emulator thread + Run/Pause/Step/Reset, UART terminal, display, registers + demo hello + file loading"), verified on GitHub; sync record updated (2 entries).

## Fix round — sibling-clone layout (2026-12-04)

The maintainer hit this on his box: `cargo build --release` failed with
`failed to read /home/<user>/rv64-emu/rv-core/Cargo.toml — No
such file or directory`, because every crate still assumed the old
local combined layout where `rv-core`/`rv-devices` lived INSIDE
`rv64-emu/` — but on GitHub they are separate repos.

- `Cargo.toml`: deps are now `rv-core = { path = "../rv-core" }`,
  `rv-devices = { path = "../rv-devices" }`,
  `rv-linux-user = { path = "../rv64-emu/rv-linux-user" }`.
  The canonical layout is four siblings: `rv-core/`,
  `rv-devices/`, `rv64-emu/`, `rv64-emu-gui/` under one parent.
- The same fix landed in `rv64-emu` (workspace members now only
  `rv-linux-user` + `rv-cli`; their core/devices deps are
  `../../rv-core` / `../../rv-devices`).
- Found by verifying the sibling layout: `rv-devices`
  `system.rs` test helper read the hello ELF via
  `../../riscv-emulator-android/...`, which only worked from the
  nested layout. Fixed to `../riscv-emulator-android/...` in the
  sibling `rv-devices` copy (2 tests were failing on that path
  alone). The nested `rv64-emu/rv-core` + `rv64-emu/rv-devices`
  copies are now stale duplicates — remove them once the sibling
  layout is confirmed on the host machine.
- `README.md` now documents the sibling layout with the four
  `git clone` commands.

Verification:
- `cargo build --offline` in `rv64-emu-gui` — OK, 0 warnings.
- `cargo test --offline` in `rv64-emu-gui` — 8 passed, 0 failed.
- `cargo test --workspace --offline` in `rv64-emu` — 55 passed,
  0 failed; `cargo test --offline` in sibling `rv-core` — 122
  passed; in sibling `rv-devices` — 47 passed (after the path
  fix above). `cargo clippy` 0 warnings and `cargo fmt --check`
  clean in all four checkouts.

Push: `Cargo.toml`, `README.md`, `ROUNDLOG.md` to
`infektedpc/rv64-emu-gui` (main) via snapshot-push; the matching
`rv64-emu` files (`Cargo.toml`, `rv-linux-user/Cargo.toml`,
`rv-cli/Cargo.toml`, `README.md`) and the `rv-devices`
`src/system.rs` path fix go to their repos in the same round.

## Fix round — demo hello as base64 text (2026-12-04)

a fresh clone failed to compile: `couldn't read
src/../assets/hello.elf` — the snapshot-push route is UTF-8 only, so
the binary never reached GitHub and `include_bytes!` broke the build.

- `assets/hello.elf.b64` (8,300 B, single line): base64 of the demo
  hello ELF (6,224 B, md5 `f79572efca651c57ea1c4c061bd84713`, verified
  before encoding). The text file goes to GitHub; the binary stays
  local-only.
- `src/app.rs`: `include_bytes!("../assets/hello.elf")` replaced with
  `include_str!("../assets/hello.elf.b64")` + a hand-written strict
  base64 decoder (~30 lines, no new dependencies); a decode failure
  is reported in the UI note instead of crashing. The second
  `include_bytes!` in the `emu_thread.rs` test helper was fixed the
  same way (it now calls the shared `demo_hello()`).
- New tests: the decoded bytes are the original ELF (6,224 B, ELF64
  LE, EM_RISCV) and the decoder rejects bad length/characters/
  padding.

**Verification:** with `assets/hello.elf` moved away to /tmp,
`cargo build --offline` passes and `cargo test --offline` passes
(10 tests, including the headless demo-hello three-lines test) —
the exact failure the maintainer hit is gone. Binary restored afterwards
(md5 re-checked) and tests re-run: 10 passed, 0 failed; `cargo
clippy --all-targets` 0 warnings; `cargo fmt --check` clean.

Push: `src/app.rs`, `src/emu_thread.rs`, `assets/hello.elf.b64`,
`README.md`, `ROUNDLOG.md` to `infektedpc/rv64-emu-gui` (main) via
snapshot-push; the binary `assets/hello.elf` is never pushed.

## Disk picker (2026-12-07)

The maintainer asked: "can i choose a disk?" — yes now. Same Browse-button
pattern as the kernel file dialog, unblocked by Round 8's `--disk`
API (pushed: rv-core `deaa675a`, rv-devices `f07587f6`, rv64-emu
`f23bae40`).

- `src/emu_thread.rs`: `Command::LoadSystem` / `LoadKernel` and
  the `LoadSpec` they carry gained `disk: Option<Vec<u8>>`;
  `do_load` calls `SystemEmulator::load_disk` before loading the
  program — the CLI `--disk` order, so the guest probes the disk
  at boot. `Reset` reloads the spec, so a disk set at load time
  is re-attached on reset. No disk (`None`) behaves exactly as
  before.
- `src/app.rs`: a Disk field + **Browse...** button in both
  system-mode load sections (bare-metal ELF and Linux kernel;
  user mode has no bus, so the field is hidden there). The dialog
  is the same async libcosmic xdg-portal chooser (title "Choose
  a disk image", filters "Disk images" (`*.img`, `*.raw`, `*.bin`,
  the default) and "All files" (`*`)). Picking fills the field
  only and notes "attaches on the next Load (boot-time only)" —
  it does NOT reload, because the disk cannot be hot-swapped into
  a running guest and reloading unprompted would destroy guest
  state. Cancelling changes nothing; a dialog failure reports in
  the note. A missing disk path at Load reports `Error: cannot
  read …` through the same validation as the other path fields.
  The typed field stays, and the demo hello loads with no disk.
- Tests (headless): 6 new, 19 total. Thread level — a 2 KiB image
  lands on virtio-blk slot 0 with capacity 4 sectors; no disk
  leaves capacity 0; the demo hello still prints its three lines
  and exits 0 with a disk attached. App level — picked file fills
  the field and notes the boot-time attach without loading or
  switching modes; cancel changes nothing; a missing disk at Load
  reports the read error.

**Verification:** `cargo build --offline` — OK.
`cargo test --offline` — **19 passed, 0 failed** (13 existing + 6
new). `cargo clippy --all-targets --offline` — 0 warnings.
`cargo fmt --check` — clean. The dialog itself cannot be clicked
in the sandbox (no display/compositor) — the on-box check is
On-box check: Browse, pick a disk image (e.g. RustOS `disk-riscv.img`),
Load a kernel, confirm the guest sees the disk.

Push (staged, not pushed): `src/app.rs`, `src/emu_thread.rs`,
`README.md`, `ROUNDLOG.md` to `infektedpc/rv64-emu-gui` (main).

## Display window (2026-12-07)

The maintainer asked: "can we make the display part its own window?" — yes
now, as a real second window, not a fake. libcosmic at this pin
does support true multi-window (`Application::view_window`,
`window::open` / `window::close`, `close_events` — the pattern
from libcosmic's own `examples/multi-window`); it just needs the
`"multi-window"` feature, which the GUI now enables
(`default-features = false` had left it off).

- `Cargo.toml`: libcosmic features gained `"multi-window"`.
- `src/app.rs`: the display moved out of the main window into its
  own server-decorated window (`window::Settings` 1024×768,
  min 320×240, resizable, KWin draws the frame on Plasma/Wayland,
  so it moves, resizes and closes like QEMU's GTK display
  window). It opens automatically at startup (`init`); the main
  window keeps the controls, speed/budget, load sections,
  terminal + input, and registers, and shows a Display row with
  the resolution and a **Show / Hide display** button. The
  display window renders the LIVE framebuffer (same frames the
  embedded panel showed, filling the window, `ContentFit::Contain`)
  with the same click/drag touch and **Keyboard → guest** toggle,
  in all three modes — including the no-frame placeholder text
  with nothing loaded or in user mode. Closing it (button or WM
  close) never touches the emulator: the guest keeps running, the
  keyboard disarms, and the button flips back to "Show display"
  for a fresh reopen (tracked via the `close_events`
  subscription; a close for any other window is ignored). The
  title is set on open ("RV64 Emulator — Display"). Stop still
  wipes the frame but leaves the window open. No fake controls:
  the button really opens/closes a window, and the window really
  shows the guest's frames.
- Tests (headless): 7 new, 40 total. Toggle opens then closes
  then reopens with a fresh id; the opened/closed messages set /
  clear state; a close for another window is ignored; closing
  (either path) disarms the keyboard and releases the press; Stop
  keeps the window open while clearing the frame; both views
  build headless in the frame and no-frame branches.

**Verification:** `cargo build --offline` — OK.
`cargo test --offline` — **40 passed, 0 failed** (33 existing + 7
new). `cargo clippy --all-targets --offline` — 0 warnings.
`cargo fmt --check` — clean (after one `cargo fmt` reformat
pass on the new tests). The window itself cannot be seen in
the sandbox (no display/compositor) — the on-box check is On-box check:
launch the GUI, confirm a second Display window appears, move /
resize / close it, reopen it with Show display, confirm the
guest's frames keep updating in it.

Push (staged, not pushed): `Cargo.toml`, `src/app.rs`,
`README.md`, `ROUNDLOG.md` to `infektedpc/rv64-emu-gui` (main).

## Display window background — same as the emulator (2026-12-07)

The on-box screenshot: the separate "RV64 Emulator — Display" window
showed his bright-blue desktop wallpaper through it, while the main
window was dark. Root cause, traced in libcosmic at this pin
(`ecc5fe4`): the main window gets its dark background from the
template (`view_main`, `content_container: true` by default), which
wraps the app view in a container painted with
`theme.cosmic().background(theme.transparent).base`. The display
window bypasses the template — `Cosmic::view` returns
`app.view_window(id)` directly — and `display_view()` was a bare
column, so nothing painted a background there. (iced does clear
every window with the style background color, but on the host machine
that evidently does not make the display window opaque — the
screenshot proves it; the template container is the difference
between the two windows, so matching it is the fix.)

- `src/app.rs`: `display_view()` now wraps its column in a
  full-window (`Length::Fill` × `Length::Fill`) container styled
  with the new `display_background_style()`, which paints exactly
  the template's color — `theme.cosmic().background(theme.transparent).base`
  — so it follows the theme in light and dark, never a hardcoded
  color. Square and borderless, unlike the template's rounded
  window container: the display window is server-decorated, so a
  rounded container would leave transparent slivers in the
  corners. The column itself is now explicitly Fill × Fill so the
  frame area still stretches to the window exactly as before. The
  background covers the whole window, so it also shows around a
  frame smaller than the window (letterboxed image) and behind the
  "No frame yet" placeholder.
- Tests (headless): 1 new, 41 total.
  `display_background_style_uses_theme_window_background` pins the
  style function against the theme in both dark and light: the
  background must equal the theme's window background, and the
  border must be default (square, borderless). No headless
  assertion on the rendered window is possible — the element tree
  is opaque to tests and the sandbox has no display — so the
  visual proof is the on-box check.

**Verification:** `cargo test --offline` — **41 passed, 0 failed**
(40 existing + 1 new). `cargo build --offline` — OK.
`cargo fmt --check` — clean. `cargo clippy --all-targets
--offline` — 1 warning, NOT from this round:
`clippy::large_enum_variant` on `Loaded` in `src/emu_thread.rs`
(a file this round did not touch). It appeared with the in-flight
multi-hart work in `rv-devices` — `SystemEmulator` grew an
`extra_cpus` field, pushing the enum variants past the lint
threshold — and `emu_thread.rs` currently carries that agent's
uncommitted `.borrow()` changes (3 lines differ from pushed head
`dc0f75ce`), so it was left alone. On-box check is On-box check:
launch the GUI, confirm the Display window's background is the
same dark as the main window (no wallpaper showing through),
with no frame loaded and with a frame running.

Push (staged, not pushed): `src/app.rs`, `ROUNDLOG.md` to
`infektedpc/rv64-emu-gui` (main).
