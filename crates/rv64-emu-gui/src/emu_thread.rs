//! Emulator thread (steps 2-5).
//!
//! The emulator runs on a background thread; the UI thread never
//! blocks on emulation. The UI sends [`Command`]s over an
//! [`mpsc::Sender`] and receives [`Event`]s over an
//! [`mpsc::Receiver`], which the UI polls on a timer subscription.
//!
//! Two emulator kinds live behind one state machine:
//!
//! * **User mode** — [`UserEmulator`]: a Linux user-mode ELF, stdout
//!   / stderr captured in memory (`enable_capture`), so output
//!   arrives here as [`Event::Output`] deltas.
//! * **System mode** — [`SystemEmulator`]: a bare-metal ELF
//!   (`LoadSystem`) or a Linux kernel (`LoadKernel`, ELF vmlinux or
//!   flat Image, optional initrd + bootargs). UART output arrives as
//!   [`Event::Output`] deltas; the framebuffer / virtio-gpu scanout
//!   arrives as [`Event::Frame`].
//!
//! Known limits (see also ROUNDLOG):
//!
//! * User-mode stdin is NOT wired: the syscall bridge reads host
//!   stdin directly (`rv-linux-user` has no input-injection API),
//!   so [`Command::InputBytes`] in user mode produces an
//!   [`Event::Note`] and is otherwise dropped. Terminal input works
//!   in system mode (UART push).
//! * Speed is an approximate instructions-per-second target: the
//!   thread runs one chunk per ~50 ms tick and sleeps the remainder.
//! * Parallel mode ([`Command::SetParallel`]) runs one OS thread per
//!   hart instead of stepping round-robin on this thread; it is off
//!   by default until the threaded path proves itself faster AND
//!   correct. The mode applies at load time to system-mode guests.
//! * The frame is a snapshot of the guest framebuffer (preferred:
//!   virtio-gpu scanout when a scanout is active, else the
//!   memory-mapped framebuffer), converted XRGB8888 -> RGBA.
//! * Power (stage 7): a guest that powers itself off (SBI SRST
//!   shutdown) lands powered-off but still loaded/inspectable;
//!   a reboot request is reported to the shell, which reloads
//!   the machine config fresh (this thread cannot reboot a
//!   restored checkpoint — it has no boot image); a system
//!   suspend (SBI SUSP) parks the thread in a sleeping loop
//!   that advances guest time at the run pacing rate and polls
//!   wake sources (timer, UART/console/input arrivals, the
//!   shell's Wake command). Sleep/Power Off buttons send the
//!   guest virtio-input KEY_SLEEP / KEY_POWER events — the
//!   guest decides what they mean; nothing here kills a guest
//!   and calls it graceful.

use std::collections::HashSet;
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rv_core::{MemoryBus, Watchpoint};
use rv_devices::gdb::{format_pte_walk, GdbServer, CSR_REGS};
use rv_devices::{InputEvent, SystemEmulator, SystemOutcome, SystemRunOptions};
use rv_linux_user::{RunOptions, RunOutcome, UserEmulator};

use crate::checkpoints::CheckpointMode;
use crate::debug::{
    hexdump, parse_addr, parse_len, BreakpointCfg, DebugSnapshot, DebugStop, HartDebug,
    HartSummary, MemoryWindow, SnapshotRequest, WatchpointCfg,
};
use crate::disasm::{disassemble, format_instr};
use crate::machine::{Engine, MachineSettings};

/// Which kind of guest is loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmuMode {
    /// Linux user-mode ELF.
    User,
    /// Bare-metal ELF on the full machine.
    System,
    /// Linux kernel on the full machine.
    Kernel,
}

impl EmuMode {
    pub fn label(self) -> &'static str {
        match self {
            EmuMode::User => "user",
            EmuMode::System => "system",
            EmuMode::Kernel => "kernel",
        }
    }
}

/// Which devices are attached to the guest bus, for the status
/// bar indicators. Real state read from the device model, not
/// decoration: in system mode the platform is fixed (UART plus
/// virtio gpu/input/net/snd always present), so the one that
/// varies is `blk` — true only when a disk image is attached.
/// User mode and nothing-loaded report all false.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceState {
    pub uart: bool,
    pub gpu: bool,
    pub net: bool,
    pub blk: bool,
    pub kbd: bool,
    pub snd: bool,
    pub console: bool,
}

/// A snapshot of the guest CPU for the status line (step 2) and the
/// registers panel (step 5). Cheap to clone: 32 registers + scalars.
/// `hart` is the hart the snapshot describes (hart 0 until the
/// Debug stage adds a hart picker); `harts` is the machine's
/// total. `satp` is that hart's satp CSR (0 in user mode).
/// `hart_instret` carries every hart's retired count (stage 6
/// Performance: total throughput and per-hart shares are
/// sums/deltas of these). `engine` is the engine the next
/// bulk run will use — armed debug stops and GDB sessions
/// force exact stepping regardless, which the shell derives
/// from its own state. `jit_diff_checked` /
/// `jit_diff_divergence` are the since-load JIT + diff
/// evidence for the Performance card.
#[derive(Debug, Clone)]
pub struct StatusSnapshot {
    pub loaded: bool,
    pub running: bool,
    /// Guest system-suspended (SBI SUSP): parked, RAM kept.
    pub sleeping: bool,
    /// Guest powered itself off (SBI SRST shutdown): still
    /// loaded and inspectable, Run boots fresh.
    pub powered_off: bool,
    pub pc: u64,
    pub privilege: String,
    pub hart_instret: Vec<u64>,
    pub engine: Engine,
    pub jit_diff_checked: u64,
    pub jit_diff_divergence: Option<String>,
    pub hart: usize,
    pub harts: usize,
    pub satp: u64,
    pub devices: DeviceState,
}

impl StatusSnapshot {
    /// The status snapshot the UI shows when no guest is
    /// loaded (title bar, status bar and panes all render
    /// their empty state from this).
    pub fn unloaded() -> Self {
        Self {
            loaded: false,
            running: false,
            sleeping: false,
            powered_off: false,
            pc: 0,
            privilege: "—".to_string(),
            hart_instret: Vec::new(),
            engine: Engine::Interpreter,
            jit_diff_checked: 0,
            jit_diff_divergence: None,
            hart: 0,
            harts: 0,
            satp: 0,
            devices: DeviceState::default(),
        }
    }

    /// Retired instructions across all harts.
    #[cfg(test)]
    pub fn total_instret(&self) -> u64 {
        self.hart_instret.iter().sum()
    }
}

/// Where a display frame came from. The pane labels it
/// honestly: a framebuffer-fallback frame is not a gpu
/// scanout, and a scanout the guest never presented to is
/// not a guest-drawn black screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameSource {
    /// Virtio-gpu scanout. `presented` is false until the
    /// guest's first transfer/flush.
    GpuScanout { presented: bool },
    /// Memory-mapped framebuffer fallback (no gpu scanout).
    Framebuffer,
}

/// One guest display frame: RGBA pixels, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` RGBA bytes.
    pub rgba: Vec<u8>,
    pub source: FrameSource,
}

/// Commands from the UI thread to the emulator thread.
#[derive(Debug)]
pub enum Command {
    /// Load a Linux user-mode ELF. `argv[0]` should be the program
    /// name; `envp` entries are `KEY=VALUE`. Bytes variants are
    /// kept for tests / protocol symmetry; the shell sends the
    /// path variants below.
    #[allow(dead_code)]
    LoadUser {
        bytes: Vec<u8>,
        argv: Vec<String>,
    },
    /// Load a bare-metal ELF on the full machine. `disk`, when
    /// present, is a raw disk image attached to virtio-blk (slot 0)
    /// before the load — exactly the CLI `--disk` path. The guest
    /// probes the disk at boot, so a disk only ever takes effect at
    /// load time, never hot-swapped into a running guest.
    /// `settings` is the complete machine definition (RAM, harts,
    /// engine, net, sound) from the machine config.
    LoadSystem {
        bytes: Vec<u8>,
        disk: Option<Vec<u8>>,
        settings: MachineSettings,
    },
    /// Load a Linux kernel (ELF vmlinux or flat Image), optional
    /// initrd, kernel command line. `disk` is the same boot-time
    /// virtio-blk image as in [`Command::LoadSystem`].
    #[allow(dead_code)]
    LoadKernel {
        kernel: Vec<u8>,
        initrd: Option<Vec<u8>>,
        bootargs: String,
        disk: Option<Vec<u8>>,
        settings: MachineSettings,
    },
    /// Path-based loads: the emulator thread reads the files, so
    /// a multi-GB disk image never blocks the UI thread (the
    /// standalone GUI's load-freeze fix, ported). Read order is
    /// disk, then program/kernel, then initrd — the order the
    /// shell used to read them — and the first failure replies
    /// `Event::Error("cannot read <path>: ...")` with nothing
    /// loaded and no load spec stored. Success feeds the same
    /// bytes-based load spec, so Reset reloads from memory.
    LoadUserPath {
        path: String,
    },
    LoadSystemPath {
        path: String,
        disk_path: Option<String>,
        settings: MachineSettings,
    },
    LoadKernelPath {
        kernel_path: String,
        initrd_path: Option<String>,
        bootargs: String,
        disk_path: Option<String>,
        settings: MachineSettings,
    },
    Run,
    Pause,
    /// Execute exactly one instruction.
    Step,
    /// Reload the last successfully loaded program from scratch.
    /// The shell's Reset reloads the machine config instead
    /// (fresh files, current settings); this stays as thread
    /// API and is exercised by the thread tests.
    #[allow(dead_code)]
    Reset,
    /// Halt the guest and unload it completely: drop the loaded
    /// emulator (fresh/zeroed RAM on the next load), forget the
    /// last load spec so Reset has nothing to reload, and stop
    /// stepping. Always replies with `Event::Stopped`, even when
    /// nothing was loaded, so pressing Stop twice (or Stop with
    /// nothing loaded) is a safe no-op.
    Stop,
    /// Target instructions per second (0 = unpaced). Default 1M.
    SetSpeed(u64),
    /// Guest RAM size in bytes (the Hardware slider's release).
    /// Applies at load time: a system-mode program already
    /// loaded is reloaded with the new size (a running guest
    /// restarts, like Reset) and the stored load spec is updated
    /// so a later Reset keeps the size. With nothing loaded —
    /// or a user-mode program, which has no bus — this is a
    /// no-op: the machine config owns the size and the next
    /// load command carries it. RAM is never hot-swapped under
    /// a running guest.
    SetRamSize(u64),
    /// Run one OS thread per hart instead of stepping round-robin
    /// on this thread. Off by default; applies at load time to
    /// system-mode guests (bare-metal ELF and Linux kernel). No UI
    /// button wires it yet — it exists for tests and a future toggle.
    #[allow(dead_code)]
    SetParallel(bool),
    /// Execution engine (toolbar dropdown / Hardware
    /// editor): Interpreter, JIT, or JIT + diff. Live on a
    /// loaded system-mode guest: `set_engine` takes effect
    /// in the next chunk's `run()`, so the switch lands
    /// between chunks with guest state carried over. Armed
    /// debug stops keep forcing exact stepping (blocks/JIT/
    /// diff off) until disarmed — this only changes what
    /// bulk runs use. The stored load spec is updated so
    /// Reset/reload keeps the engine. User mode has no JIT
    /// and nothing-loaded has no guest: the machine config
    /// owns the choice and the next load carries it.
    /// Replies with a status event.
    SetEngine {
        engine: Engine,
    },
    /// Auto-pause after this many retired instructions (None = no
    /// budget). Default None.
    SetBudget(Option<u64>),
    /// Terminal input bytes. System mode: pushed to the UART.
    /// User mode: not wired (see module docs) — yields a Note.
    /// Typing wakes a sleeping guest.
    InputBytes(Vec<u8>),
    /// Stage 7: Console pane input bytes. System mode: pushed
    /// to the virtio-console (hvc0). User mode has no console
    /// device — yields a Note. Typing wakes a sleeping guest.
    ConsoleInput(Vec<u8>),
    /// A virtio-input event (keyboard / touch). System mode only.
    /// A click/keypress wakes a sleeping guest.
    InputEvent(InputEvent),
    /// Stage 7: the Sleep / Power Off toolbar buttons. Sends
    /// the guest a virtio-input power/sleep key press; the
    /// guest decides what it means (logind suspends/powers
    /// off, a guest with no handler ignores it). Never a
    /// host-side kill dressed as graceful.
    PowerKey(PowerKeyKind),
    /// Stage 7: wake a sleeping guest (the Run/Pause toggle
    /// reading Wake). A no-op note when not sleeping.
    Wake,
    /// These two are protocol affordances exercised by the tests
    /// (and available to future UI buttons); the UI currently gets
    /// status/frames streamed, so it does not construct them.
    #[allow(dead_code)]
    RequestStatus,
    #[allow(dead_code)]
    RequestFrame,
    /// Stage 4: the Debug pane's breakpoint / watchpoint
    /// lists (the pane owns them; this replaces the thread's
    /// armed copies). While any enabled breakpoint or
    /// watchpoint is armed, system-mode runs step one
    /// instruction per hart per round with blocks and the JIT
    /// off, checking pc and the watchpoint latch after every
    /// round — exact stops, at interpreter single-step speed.
    DebugArm {
        breakpoints: Vec<BreakpointCfg>,
        watchpoints: Vec<WatchpointCfg>,
    },
    /// Stage 4: run and pause when any hart's pc reaches the
    /// address (one-shot; cleared by any debug stop).
    /// System mode only.
    DebugRunUntil(u64),
    /// Stage 4: step exactly one instruction on `hart`
    /// (system mode; user mode steps its one hart).
    DebugStep {
        hart: usize,
    },
    /// Stage 4: capture the Debug pane's snapshot (registers,
    /// disassembly window, memory window) between chunks.
    DebugSnapshot(SnapshotRequest),
    /// Stage 4: one Emulator Log monitor line. Answered with
    /// `Event::MonitorOutput`. (`savevm` and `checkpoints`
    /// are routed by the shell — they need the machine's
    /// checkpoint index, which the thread does not know.)
    Monitor {
        hart: usize,
        text: String,
    },
    /// Stage 5: write a checkpoint file of the loaded
    /// system-mode guest. A running guest is paused for the
    /// capture and resumed afterwards (also on failure, so a
    /// refused save never changes execution); the reply
    /// carries the metadata the shell indexes.
    SaveCheckpoint {
        path: String,
    },
    /// Stage 5: restore a checkpoint file. The candidate
    /// emulator is built and fully validated beside the
    /// current guest and swapped in only on success, so a
    /// corrupt file or a disk/RAM/hart mismatch leaves the
    /// current guest untouched (and resumed if it was
    /// running). Success lands paused at the restored state.
    /// The disk image is read on this thread from `disk_path`
    /// (never on the UI thread — load-freeze parity).
    RestoreCheckpoint {
        path: String,
        disk_path: Option<String>,
        settings: MachineSettings,
        mode: CheckpointMode,
    },
    /// Stage 4: listen for a GDB client on 127.0.0.1:`port`
    /// (0 = ephemeral). The guest pauses; when a client
    /// connects the stub takes over execution until the
    /// client detaches or the shell sets the detach flag.
    AttachGdb {
        port: u16,
    },
    /// Stage 4: cancel a pending GDB listen. (Detaching a
    /// connected client goes through the shared detach flag,
    /// because this thread is inside the stub's serve loop
    /// then and cannot read commands.)
    DetachGdb,
}

/// Which power key the toolbar sends (stage 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerKeyKind {
    /// evdev KEY_POWER (116): graceful shutdown request.
    Power,
    /// evdev KEY_SLEEP (142): suspend request.
    Sleep,
}

impl PowerKeyKind {
    pub fn key_code(self) -> u16 {
        match self {
            PowerKeyKind::Power => 116,
            PowerKeyKind::Sleep => 142,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PowerKeyKind::Power => "power",
            PowerKeyKind::Sleep => "sleep",
        }
    }
}

/// Stage 5: what a checkpoint save captured, for the shell's
/// index record.
#[derive(Debug, Clone)]
pub struct CheckpointSaveInfo {
    pub path: String,
    pub size_bytes: u64,
    pub ram_size: u64,
    pub harts: usize,
    pub disk_capacity_sectors: u64,
    pub steps_at_save: u64,
    pub mode: CheckpointMode,
    /// The guest was running and has been resumed.
    pub resumed: bool,
    /// The guest was sleeping and stays sleeping (stage 7:
    /// checkpoints of a sleeping guest restore sleeping).
    pub sleeping: bool,
}

/// Stage 5: what a checkpoint restore landed, for the shell.
#[derive(Debug, Clone)]
pub struct CheckpointRestoreInfo {
    pub mode: EmuMode,
    pub entry: u64,
    pub ram_size: u64,
    pub harts: usize,
    pub disk_capacity_sectors: u64,
    pub steps_at_save: u64,
    /// Restored UART output history, so the Serial pane shows
    /// the guest as of the checkpoint, not the abandoned
    /// timeline.
    pub uart_output: Vec<u8>,
    /// Restored virtio-console output history, likewise for
    /// the Console pane (stage 7).
    pub console_output: Vec<u8>,
    /// The checkpoint was taken sleeping: the restore lands
    /// sleeping, not paused (stage 7).
    pub sleeping: bool,
}

/// Events from the emulator thread to the UI thread.
#[derive(Debug, Clone)]
pub enum Event {
    Loaded {
        mode: EmuMode,
        entry: u64,
    },
    /// Boxed: the snapshot (32 registers) dwarfs the other variants.
    Status(Box<StatusSnapshot>),
    /// New guest output bytes (user stdout/stderr, system UART).
    Output(Vec<u8>),
    /// Stage 7: new guest virtio-console output bytes.
    ConsoleOutput(Vec<u8>),
    Frame(Frame),
    /// A load or command failed; the previous state is kept.
    Error(String),
    /// Informational note (e.g. user-mode input not wired).
    Note(String),
    /// The guest finished: exited / halted / trapped / failed.
    /// `code` is the guest exit code when it has one.
    Finished {
        code: Option<i64>,
        reason: String,
    },
    /// Stage 7: the guest powered itself off (SBI SRST
    /// shutdown). Still loaded/inspectable; Run boots fresh.
    PoweredOff,
    /// Stage 7: the guest asked to reboot (SBI SRST). The
    /// shell reloads the machine config fresh and re-runs if
    /// it was running — this thread holds no boot image for
    /// a restored checkpoint, so it never fakes the reboot.
    Rebooted {
        cold: bool,
        was_running: bool,
    },
    /// Stage 7: the guest suspended to RAM (SBI SUSP).
    Sleeping,
    /// Stage 7: the sleeping guest woke; execution resumed.
    Woke {
        source: String,
    },
    /// Reply to `Command::Stop`: the guest is halted and unloaded.
    /// The UI clears its terminal / frame / loaded state when it
    /// sees this. It is sent after any output already queued, so
    /// in FIFO order it wipes stale output that was in flight
    /// when Stop was pressed.
    Stopped,
    /// Stage 4: a breakpoint / watchpoint / run-until stopped
    /// the guest; it is paused.
    DebugStopped(DebugStop),
    /// Stage 4: reply to `Command::DebugSnapshot`.
    DebugSnapshot(Box<DebugSnapshot>),
    /// Stage 4: monitor output lines for the Emulator Log.
    MonitorOutput(Vec<String>),
    /// Stage 5: checkpoint file written; index it.
    CheckpointSaved(Box<CheckpointSaveInfo>),
    /// Stage 5: checkpoint save refused/failed. `resumed`
    /// says a running guest was put back to running.
    CheckpointSaveFailed {
        message: String,
        resumed: bool,
    },
    /// Stage 5: checkpoint restored; guest paused there.
    CheckpointRestored(Box<CheckpointRestoreInfo>),
    /// Stage 5: restore refused/failed before any swap; the
    /// previous guest is untouched (`resumed` when it was
    /// running and has been put back to running).
    CheckpointRestoreFailed {
        message: String,
        resumed: bool,
    },
    /// Stage 4: the GDB stub is listening; the shell shows
    /// the connect command.
    GdbListening {
        port: u16,
    },
    /// Stage 4: a GDB client connected; the stub has taken
    /// over execution.
    GdbAttached {
        port: u16,
    },
    /// Stage 4: the stub is gone (client detached, host
    /// detached, listen cancelled, or bind/accept failed);
    /// the guest is paused and the GUI is back in control.
    GdbDetached {
        reason: String,
    },
}

/// What was last loaded, kept so [`Command::Reset`] can reload it.
#[derive(Debug, Clone)]
enum LoadSpec {
    User {
        bytes: Vec<u8>,
        argv: Vec<String>,
    },
    System {
        bytes: Vec<u8>,
        disk: Option<Vec<u8>>,
        settings: MachineSettings,
    },
    Kernel {
        kernel: Vec<u8>,
        initrd: Option<Vec<u8>>,
        bootargs: String,
        disk: Option<Vec<u8>>,
        settings: MachineSettings,
    },
    /// Stage 5: a restored checkpoint. Kept as the load spec
    /// so thread-level Reset restores the same checkpoint
    /// again (the shell's Reset still boots the config fresh).
    Checkpoint {
        path: String,
        disk: Option<Vec<u8>>,
        disk_path: Option<String>,
        settings: MachineSettings,
        mode: CheckpointMode,
    },
}

impl LoadSpec {
    fn mode(&self) -> EmuMode {
        match self {
            LoadSpec::User { .. } => EmuMode::User,
            LoadSpec::System { .. } => EmuMode::System,
            LoadSpec::Kernel { .. } => EmuMode::Kernel,
            LoadSpec::Checkpoint { mode, .. } => match mode {
                CheckpointMode::Kernel => EmuMode::Kernel,
                CheckpointMode::System | CheckpointMode::Unknown => EmuMode::System,
            },
        }
    }

    /// The machine settings this load carries (system kinds).
    fn settings_mut(&mut self) -> Option<&mut MachineSettings> {
        match self {
            LoadSpec::User { .. } => None,
            LoadSpec::System { settings, .. } => Some(settings),
            LoadSpec::Kernel { settings, .. } => Some(settings),
            LoadSpec::Checkpoint { settings, .. } => Some(settings),
        }
    }
}

// One Loaded exists at a time on the emulator thread; boxing
// the system variant would churn every match for no gain.
#[allow(clippy::large_enum_variant)]
enum Loaded {
    User(UserEmulator),
    System(SystemEmulator),
}

/// How one run chunk ended (stage 7 adds the power outcomes
/// beside the old finished/still-running pair).
enum ChunkOutcome {
    Running,
    Finished(Option<i64>, String),
    PoweredOff,
    Reboot { cold: bool },
    Suspended,
}

/// Full JIT + diff divergence report for the log and the
/// Performance card: GUI disassembly first (the core report
/// carries the expanded encoding for compressed
/// instructions, so `format_instr` renders those correctly),
/// then the structured core report.
fn format_jit_diff_divergence(report: &rv_core::JitDiffDivergence) -> String {
    format!(
        "{} at {:#x}\n{}",
        format_instr(report.pc, report.raw),
        report.pc,
        report
    )
}

impl Loaded {
    /// Entry pc after the load.
    fn entry_pc(&self) -> u64 {
        match self {
            Loaded::User(e) => e.cpu.pc,
            Loaded::System(e) => e.cpu.pc,
        }
    }

    fn status(&mut self, running: bool, sleeping: bool, powered_off: bool) -> StatusSnapshot {
        match self {
            Loaded::User(e) => StatusSnapshot {
                loaded: true,
                running,
                sleeping: false,
                powered_off: false,
                pc: e.cpu.pc,
                privilege: format!("{:?}", e.cpu.privilege),
                hart_instret: vec![e.cpu.instret],
                engine: Engine::Interpreter,
                jit_diff_checked: 0,
                jit_diff_divergence: None,
                hart: 0,
                harts: 1,
                satp: 0,
                devices: DeviceState::default(),
            },
            Loaded::System(e) => {
                let stats = e.perf_stats();
                StatusSnapshot {
                    loaded: true,
                    running,
                    sleeping,
                    powered_off,
                    pc: e.cpu.pc,
                    privilege: format!("{:?}", e.cpu.privilege),
                    hart_instret: std::iter::once(e.cpu.instret)
                        .chain(e.extra_cpus.iter().map(|c| c.instret))
                        .collect(),
                    engine: Engine::from_system(e.engine()),
                    jit_diff_checked: stats.jit_diff_checked,
                    jit_diff_divergence: stats
                        .jit_diff_divergence
                        .as_ref()
                        .map(format_jit_diff_divergence),
                    hart: 0,
                    harts: e.hart_count(),
                    satp: e.gdb_satp(0),
                    devices: device_state(e),
                }
            }
        }
    }

    /// Run at most `max_steps` instructions.
    fn run_chunk(&mut self, max_steps: u64) -> ChunkOutcome {
        match self {
            Loaded::User(e) => {
                let r = e.run(RunOptions {
                    max_steps,
                    trace: false,
                });
                match r.outcome {
                    RunOutcome::Exited(code) => {
                        ChunkOutcome::Finished(Some(code as i64), format!("exited ({code})"))
                    }
                    RunOutcome::Trapped(t) => ChunkOutcome::Finished(
                        None,
                        format!("trapped: {:?} at {:#x}", t.kind, t.tval),
                    ),
                    RunOutcome::Ebreak => ChunkOutcome::Finished(None, "ebreak".to_string()),
                    RunOutcome::MaxSteps => ChunkOutcome::Running,
                }
            }
            Loaded::System(e) => {
                let r = e.run(SystemRunOptions {
                    max_steps,
                    trace: false,
                });
                match r.outcome {
                    SystemOutcome::Halted(code) => {
                        ChunkOutcome::Finished(Some(code), format!("halted ({code})"))
                    }
                    SystemOutcome::Failed(msg) => {
                        ChunkOutcome::Finished(None, format!("failed: {msg}"))
                    }
                    SystemOutcome::PoweredOff => ChunkOutcome::PoweredOff,
                    SystemOutcome::Reboot { cold } => ChunkOutcome::Reboot { cold },
                    SystemOutcome::Suspended => ChunkOutcome::Suspended,
                    SystemOutcome::JitDiffDiverged(report) => ChunkOutcome::Finished(
                        None,
                        format!(
                            "JIT + diff diverged: {}",
                            format_jit_diff_divergence(&report)
                        ),
                    ),
                    SystemOutcome::MaxSteps => ChunkOutcome::Running,
                    // The GUI never arms a snapshot checkpoint, so
                    // this cannot happen; treat it as still running.
                    SystemOutcome::Snapshotted => ChunkOutcome::Running,
                    // The GUI never arms a tohost watchpoint either;
                    // treat it the same way.
                    SystemOutcome::Tohost(_) => ChunkOutcome::Running,
                }
            }
        }
    }

    /// New output bytes since the last drain. The caller keeps the
    /// cursors; each stream is drained independently.
    fn drain_output(&mut self, out_cursor: &mut usize, err_cursor: &mut usize) -> Vec<u8> {
        let mut fresh = Vec::new();
        match self {
            Loaded::User(e) => {
                let stdout = e.captured_stdout();
                if stdout.len() > *out_cursor {
                    fresh.extend_from_slice(&stdout[*out_cursor..]);
                    *out_cursor = stdout.len();
                }
                let stderr = e.captured_stderr();
                if stderr.len() > *err_cursor {
                    fresh.extend_from_slice(&stderr[*err_cursor..]);
                    *err_cursor = stderr.len();
                }
            }
            Loaded::System(e) => {
                let uart = e.uart_output();
                if uart.len() > *out_cursor {
                    fresh.extend_from_slice(&uart[*out_cursor..]);
                    *out_cursor = uart.len();
                }
            }
        }
        fresh
    }

    /// Snapshot the guest display, if this is a system-mode guest.
    /// Prefers the virtio-gpu scanout when one is active, else the
    /// memory-mapped framebuffer. Returns `None` in user mode.
    fn frame(&mut self) -> Option<Frame> {
        let Loaded::System(e) = self else {
            return None;
        };
        let bus = e.cpu.bus.inner();
        // Virtio-gpu scanout (slot 1) wins when active.
        if let Some((w, h, pixels, presented)) = bus.gpu_scanout_snapshot() {
            return Some(xrgb_to_rgba(
                w,
                h,
                &pixels,
                FrameSource::GpuScanout { presented },
            ));
        }
        let (w, h, pixels) = bus.framebuffer_snapshot();
        // The pixel buffer is preallocated even when the display
        // was never enabled: only show it when the guest turned
        // the framebuffer on.
        let enabled = bus.with_devices(|d| d.fb.enabled);
        if enabled && !pixels.is_empty() {
            return Some(xrgb_to_rgba(w, h, &pixels, FrameSource::Framebuffer));
        }
        None
    }
}

/// Attached-device state read from the bus (see [`DeviceState`]).
/// Slots: 0 blk, 1 gpu, 2 input, 3 net, 4 rng, 5 snd, 6 console.
fn device_state(emu: &mut SystemEmulator) -> DeviceState {
    emu.cpu.bus.inner().with_devices(|d| DeviceState {
        uart: true,
        gpu: d.virtio.get(1).is_some_and(|v| v.gpu.is_some()),
        net: d.virtio.get(3).is_some_and(|v| v.net.is_some()),
        blk: d
            .virtio
            .first()
            .and_then(|v| v.blk.as_ref())
            .is_some_and(|b| b.capacity_sectors > 0),
        kbd: d.virtio.get(2).is_some_and(|v| v.input.is_some()),
        snd: d.virtio.get(5).is_some_and(|v| v.snd.is_some()),
        console: d.virtio.get(6).is_some_and(|v| v.console.is_some()),
    })
}

/// Convert an XRGB8888 buffer (`[B, G, R, X]` per pixel, little
/// endian) to RGBA (`[R, G, B, 255]`). Short buffers are zero-padded.
fn xrgb_to_rgba(width: u32, height: u32, xrgb: &[u8], source: FrameSource) -> Frame {
    let n = (width as usize) * (height as usize);
    let mut rgba = vec![0u8; n * 4];
    for i in 0..n {
        let src = i * 4;
        if src + 3 >= xrgb.len() {
            break;
        }
        // XRGB8888 in memory: byte0 = B, byte1 = G, byte2 = R.
        rgba[src] = xrgb[src + 2];
        rgba[src + 1] = xrgb[src + 1];
        rgba[src + 2] = xrgb[src];
        rgba[src + 3] = 255;
    }
    Frame {
        width,
        height,
        rgba,
        source,
    }
}

/// Spawn the emulator thread. Returns the command sender and the
/// event receiver. The thread exits when all command senders drop.
#[cfg(test)]
pub fn spawn_emulator() -> (Sender<Command>, Receiver<Event>) {
    let (tx, rx, _detach) = spawn_emulator_with_detach();
    (tx, rx)
}

/// Like [`spawn_emulator`], plus the GDB detach flag: the
/// shell sets it to end a connected stub session (the thread
/// is inside the stub's serve loop then and cannot read
/// commands, so the flag is the only channel that reaches
/// it). The thread clears it when the session ends.
pub fn spawn_emulator_with_detach() -> (Sender<Command>, Receiver<Event>, Arc<AtomicBool>) {
    let (cmd_tx, cmd_rx) = mpsc::channel::<Command>();
    let (evt_tx, evt_rx) = mpsc::channel::<Event>();
    let detach = Arc::new(AtomicBool::new(false));
    let thread_detach = detach.clone();
    std::thread::Builder::new()
        .name("rv64-emu".to_string())
        .spawn(move || thread_main(cmd_rx, evt_tx, thread_detach))
        .expect("spawn emulator thread");
    (cmd_tx, evt_rx, detach)
}

struct ThreadState {
    loaded: Option<Loaded>,
    last_load: Option<LoadSpec>,
    running: bool,
    /// Stage 7: guest system-suspended; the thread loop
    /// advances guest time and polls wake sources.
    sleeping: bool,
    /// Stage 7: guest powered itself off; still loaded.
    powered_off: bool,
    speed: u64,
    parallel: bool,
    budget: Option<u64>,
    out_cursor: usize,
    err_cursor: usize,
    last_frame: Instant,
    /// Last frame sent to the pane. The periodic path
    /// suppresses an identical re-send: each arrival minted
    /// a fresh image handle in the pane, and re-uploading an
    /// unchanged 1024x768 texture at 5 Hz flashed the panel
    /// background between uploads (on-box report, 2026-12-16).
    last_sent_frame: Option<Frame>,
    /// Stage 4 armed debug stops (the pane owns the lists;
    /// these are the thread's copies, replaced wholesale by
    /// `Command::DebugArm`).
    breakpoints: Vec<BreakpointCfg>,
    watchpoints: Vec<WatchpointCfg>,
    run_until: Option<u64>,
    /// Stage 4 GDB attach: pending listener + its port, and
    /// the shell's detach flag.
    gdb_listener: Option<TcpListener>,
    gdb_port: Option<u16>,
    gdb_detach: Arc<AtomicBool>,
}

impl ThreadState {
    fn new(gdb_detach: Arc<AtomicBool>) -> Self {
        Self {
            loaded: None,
            last_load: None,
            running: false,
            sleeping: false,
            powered_off: false,
            speed: 1_000_000,
            parallel: false,
            budget: None,
            out_cursor: 0,
            err_cursor: 0,
            last_frame: Instant::now() - Duration::from_secs(1),
            last_sent_frame: None,
            breakpoints: Vec::new(),
            watchpoints: Vec::new(),
            run_until: None,
            gdb_listener: None,
            gdb_port: None,
            gdb_detach,
        }
    }

    fn send_status(&mut self, tx: &Sender<Event>) {
        let snap = match &mut self.loaded {
            Some(e) => e.status(self.running, self.sleeping, self.powered_off),
            None => StatusSnapshot::unloaded(),
        };
        let _ = tx.send(Event::Status(Box::new(snap)));
    }

    fn drain_output(&mut self, tx: &Sender<Event>) {
        if let Some(e) = &mut self.loaded {
            let fresh = e.drain_output(&mut self.out_cursor, &mut self.err_cursor);
            if !fresh.is_empty() {
                let _ = tx.send(Event::Output(fresh));
            }
            if let Loaded::System(emu) = e {
                let console = emu.drain_console_output();
                if !console.is_empty() {
                    let _ = tx.send(Event::ConsoleOutput(console));
                }
            }
        }
    }

    /// Stage 7: if the guest is sleeping and a wake source
    /// has fired, resume it and tell the shell. Returns true
    /// when it woke. Called after input arrivals, on the
    /// Wake command, and from the sleeping loop after
    /// advancing guest time.
    fn poll_wake_now(&mut self, tx: &Sender<Event>) -> bool {
        if !self.sleeping {
            return false;
        }
        let Some(Loaded::System(emu)) = &mut self.loaded else {
            self.sleeping = false;
            return false;
        };
        match emu.poll_wake() {
            Some(source) => {
                self.sleeping = false;
                self.running = true;
                self.drain_output(tx);
                self.send_status(tx);
                self.maybe_frame(tx, true);
                let _ = tx.send(Event::Woke {
                    source: source.label().to_string(),
                });
                true
            }
            None => false,
        }
    }

    /// Stage 7: land a power outcome from any run path
    /// (bulk, debug-armed, single-step, GDB). `was_running`
    /// is the execution state the chunk started in, for the
    /// reboot report. Returns true when the guest is no
    /// longer executing normally.
    fn land_chunk_outcome(
        &mut self,
        outcome: ChunkOutcome,
        was_running: bool,
        tx: &Sender<Event>,
    ) -> bool {
        match outcome {
            ChunkOutcome::Running => false,
            ChunkOutcome::Finished(code, reason) => {
                self.finish(code, reason, tx);
                true
            }
            ChunkOutcome::PoweredOff => {
                self.running = false;
                self.sleeping = false;
                self.powered_off = true;
                self.run_until = None;
                self.drain_output(tx);
                self.send_status(tx);
                self.maybe_frame(tx, true);
                let _ = tx.send(Event::PoweredOff);
                true
            }
            ChunkOutcome::Suspended => {
                self.running = false;
                self.sleeping = true;
                self.powered_off = false;
                self.run_until = None;
                self.drain_output(tx);
                self.send_status(tx);
                self.maybe_frame(tx, true);
                let _ = tx.send(Event::Sleeping);
                true
            }
            ChunkOutcome::Reboot { cold } => {
                self.running = false;
                self.sleeping = false;
                self.powered_off = true;
                self.run_until = None;
                self.drain_output(tx);
                self.send_status(tx);
                self.maybe_frame(tx, true);
                let _ = tx.send(Event::Rebooted { cold, was_running });
                true
            }
        }
    }

    /// Emit a frame if one is available and either forced or the
    /// throttle (200 ms) has elapsed. The periodic path
    /// suppresses a frame identical to the last one sent (an
    /// undrawn guest's black screen must not re-upload its
    /// texture at 5 Hz); a forced frame always goes out, so a
    /// pane cleared by load/stop refills.
    fn maybe_frame(&mut self, tx: &Sender<Event>, force: bool) {
        if !force && self.last_frame.elapsed() < Duration::from_millis(200) {
            return;
        }
        if let Some(e) = &mut self.loaded {
            if let Some(frame) = e.frame() {
                self.last_frame = Instant::now();
                if !force && self.last_sent_frame.as_ref() == Some(&frame) {
                    return;
                }
                self.last_sent_frame = Some(frame.clone());
                let _ = tx.send(Event::Frame(frame));
            }
        }
    }

    /// Build a system-mode emulator from the machine settings:
    /// RAM + harts size the machine; engine, net and sound are
    /// set before the guest loads, so its boot-time probes see
    /// the configured devices (the CLI flag order).
    fn build_system(&self, settings: &MachineSettings, disk: &Option<Vec<u8>>) -> SystemEmulator {
        let mut emu = SystemEmulator::with_harts(settings.ram_size, settings.harts);
        emu.set_parallel(self.parallel);
        emu.set_engine(settings.engine.to_system());
        if let Some(image) = disk {
            emu.load_disk(image.clone());
        }
        emu.set_net_mac(settings.net_mac);
        emu.set_net_backend(settings.net_backend);
        emu.set_sound_backend(settings.sound_backend.clone());
        emu
    }

    /// Build and fully restore a checkpoint into a candidate
    /// emulator, without touching the current guest. Only a
    /// candidate that survives header, checksum, payload, disk
    /// capacity and device-shape validation is ever swapped in
    /// by the caller — that is what makes a refused restore
    /// leave the running guest exactly as it was.
    fn build_checkpoint(
        &self,
        path: &str,
        disk: &Option<Vec<u8>>,
        disk_path: &Option<String>,
        settings: &MachineSettings,
        mode: CheckpointMode,
    ) -> Result<(Loaded, CheckpointRestoreInfo), String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("cannot read checkpoint {path}: {e}"))?;
        let header = rv_devices::snapshot::peek_header(&bytes)
            .map_err(|e| format!("checkpoint {path}: {e}"))?;
        if header.ram_size != settings.ram_size {
            return Err(format!(
                "checkpoint RAM size is {} bytes, restore was prepared for {} bytes",
                header.ram_size, settings.ram_size
            ));
        }
        if header.harts != settings.harts {
            return Err(format!(
                "checkpoint has {} hart(s), restore was prepared for {}",
                header.harts, settings.harts
            ));
        }
        let mut emu = self.build_system(settings, disk);
        if let Some(disk_path) = disk_path {
            emu.set_disk_path(disk_path.clone());
        }
        let info = emu
            .restore_snapshot_bytes(&bytes, disk_path.as_deref())
            .map_err(|e| format!("checkpoint {path}: {e}"))?;
        let disk_capacity_sectors = emu.cpu.bus.inner().with_devices(|d| {
            d.virtio[0]
                .blk
                .as_ref()
                .map(|b| b.capacity_sectors)
                .unwrap_or(0)
        });
        let restore = CheckpointRestoreInfo {
            mode: match mode {
                CheckpointMode::Kernel => EmuMode::Kernel,
                CheckpointMode::System | CheckpointMode::Unknown => EmuMode::System,
            },
            entry: emu.cpu.pc,
            ram_size: info.ram_size,
            harts: info.harts,
            disk_capacity_sectors,
            steps_at_save: info.steps_at_save,
            uart_output: emu.uart_output(),
            console_output: emu.console_output(),
            sleeping: emu.is_system_suspended(),
        };
        Ok((Loaded::System(emu), restore))
    }

    /// Stage 5 checkpoint save. The thread only ever handles
    /// this between run chunks, so the capture is at a clean
    /// instruction boundary; a running guest is explicitly
    /// paused for the write and resumed after it, success or
    /// failure. The file lands via a temp sibling + rename, so
    /// a failed write never leaves a truncated `.snap` that
    /// reconciliation would import as a broken checkpoint.
    fn save_checkpoint(&mut self, path: String, tx: &Sender<Event>) {
        let was_running = self.running;
        self.running = false;
        let result = (|| -> Result<CheckpointSaveInfo, String> {
            if self.gdb_listener.is_some() {
                return Err(
                    "GDB stub is listening — detach it before taking a checkpoint".to_string(),
                );
            }
            let Some(Loaded::System(emu)) = &mut self.loaded else {
                return Err(match &self.loaded {
                    Some(Loaded::User(_)) => "checkpoints need a system-mode guest".to_string(),
                    _ => "nothing loaded — nothing to checkpoint".to_string(),
                });
            };
            if std::path::Path::new(&path).exists() {
                return Err(format!("checkpoint file {path} already exists"));
            }
            let bytes = emu.save_snapshot_bytes();
            let disk_capacity_sectors = emu.cpu.bus.inner().with_devices(|d| {
                d.virtio[0]
                    .blk
                    .as_ref()
                    .map(|b| b.capacity_sectors)
                    .unwrap_or(0)
            });
            let steps_at_save =
                emu.cpu.instret + emu.extra_cpus.iter().map(|c| c.instret).sum::<u64>();
            let mode = match self.last_load.as_ref().map(|spec| spec.mode()) {
                Some(EmuMode::Kernel) => CheckpointMode::Kernel,
                _ => CheckpointMode::System,
            };
            let tmp = format!("{path}.tmp-{}", std::process::id());
            let write = std::fs::write(&tmp, &bytes).and_then(|()| std::fs::rename(&tmp, &path));
            if let Err(e) = write {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("cannot write checkpoint {path}: {e}"));
            }
            Ok(CheckpointSaveInfo {
                path,
                size_bytes: bytes.len() as u64,
                ram_size: emu.ram_size,
                harts: emu.hart_count(),
                disk_capacity_sectors,
                steps_at_save,
                mode,
                resumed: was_running,
                sleeping: self.sleeping,
            })
        })();
        self.running = was_running && self.loaded.is_some();
        self.send_status(tx);
        match result {
            Ok(info) => {
                let _ = tx.send(Event::CheckpointSaved(Box::new(info)));
            }
            Err(message) => {
                let _ = tx.send(Event::CheckpointSaveFailed {
                    message,
                    resumed: self.running,
                });
            }
        }
    }

    /// Stage 5 checkpoint restore. Validation happens in a
    /// candidate emulator (see `build_checkpoint`); the swap
    /// is the last step and cannot fail. Armed breakpoints and
    /// watchpoints persist and re-arm on the restored guest —
    /// their addresses are how you debug the timeline you just
    /// rewound to — while a one-shot run-until from the old
    /// timeline is cleared.
    fn restore_checkpoint(
        &mut self,
        path: String,
        disk_path: Option<String>,
        settings: MachineSettings,
        mode: CheckpointMode,
        tx: &Sender<Event>,
    ) {
        let was_running = self.running;
        self.running = false;
        if self.gdb_listener.is_some() {
            self.running = was_running && self.loaded.is_some();
            self.send_status(tx);
            let _ = tx.send(Event::CheckpointRestoreFailed {
                message: "GDB stub is listening — detach it before restoring a checkpoint"
                    .to_string(),
                resumed: self.running,
            });
            return;
        }
        // Read the disk image here, not on the UI thread.
        let disk = match &disk_path {
            None => None,
            Some(p) => match std::fs::read(p) {
                Ok(bytes) => Some(bytes),
                Err(e) => {
                    self.running = was_running && self.loaded.is_some();
                    self.send_status(tx);
                    let _ = tx.send(Event::CheckpointRestoreFailed {
                        message: format!("cannot read disk {p}: {e}"),
                        resumed: self.running,
                    });
                    return;
                }
            },
        };
        match self.build_checkpoint(&path, &disk, &disk_path, &settings, mode) {
            Ok((loaded, info)) => {
                self.loaded = Some(loaded);
                self.last_load = Some(LoadSpec::Checkpoint {
                    path,
                    disk,
                    disk_path,
                    settings,
                    mode,
                });
                self.running = false;
                // A checkpoint taken sleeping restores
                // sleeping (stage 7), never silently awake.
                self.sleeping = info.sleeping;
                self.powered_off = false;
                self.run_until = None;
                // The shell replaces the Serial pane with the
                // restored UART history; the drain cursor starts
                // after it so it is not emitted twice.
                self.out_cursor = info.uart_output.len();
                self.err_cursor = 0;
                self.install_watchpoints();
                self.send_status(tx);
                self.maybe_frame(tx, true);
                let _ = tx.send(Event::CheckpointRestored(Box::new(info)));
            }
            Err(message) => {
                self.running = was_running && self.loaded.is_some();
                self.send_status(tx);
                let _ = tx.send(Event::CheckpointRestoreFailed {
                    message,
                    resumed: self.running,
                });
            }
        }
    }

    fn do_load(&mut self, spec: LoadSpec, tx: &Sender<Event>) {
        let mode = spec.mode();
        let mut checkpoint_info: Option<CheckpointRestoreInfo> = None;
        let loaded = match &spec {
            LoadSpec::User { bytes, argv } => {
                let mut emu = UserEmulator::new();
                emu.enable_capture();
                match emu.load_elf(bytes, argv, &[]) {
                    Ok(_) => Some(Loaded::User(emu)),
                    Err(e) => {
                        let _ = tx.send(Event::Error(format!("cannot load ELF: {e}")));
                        None
                    }
                }
            }
            LoadSpec::System {
                bytes,
                disk,
                settings,
            } => {
                let mut emu = self.build_system(settings, disk);
                match emu.load_elf(bytes) {
                    Ok(_) => Some(Loaded::System(emu)),
                    Err(e) => {
                        let _ = tx.send(Event::Error(format!("cannot load bare-metal ELF: {e}")));
                        None
                    }
                }
            }
            LoadSpec::Kernel {
                kernel,
                initrd,
                bootargs,
                disk,
                settings,
            } => {
                let mut emu = self.build_system(settings, disk);
                match emu.load_linux_kernel(kernel, initrd.as_deref(), bootargs) {
                    Ok(_) => Some(Loaded::System(emu)),
                    Err(e) => {
                        let _ = tx.send(Event::Error(format!("cannot load kernel: {e}")));
                        None
                    }
                }
            }
            LoadSpec::Checkpoint {
                path,
                disk,
                disk_path,
                settings,
                mode,
            } => match self.build_checkpoint(path, disk, disk_path, settings, *mode) {
                Ok((loaded, info)) => {
                    checkpoint_info = Some(info);
                    Some(loaded)
                }
                Err(e) => {
                    let _ = tx.send(Event::Error(e));
                    None
                }
            },
        };
        if let Some(loaded) = loaded {
            let entry = loaded.entry_pc();
            self.loaded = Some(loaded);
            self.last_load = Some(spec);
            self.running = false;
            self.sleeping = checkpoint_info.as_ref().is_some_and(|info| info.sleeping);
            self.powered_off = false;
            self.run_until = None;
            self.out_cursor = 0;
            self.err_cursor = 0;
            // Armed watchpoints survive a (re)load: breakpoint
            // addresses are how you debug a reboot.
            self.install_watchpoints();
            let _ = tx.send(Event::Loaded { mode, entry });
            if let Some(info) = checkpoint_info {
                // A checkpoint load shows the restored UART /
                // console history (the shell cleared both
                // panes on Loaded) and drains past it.
                self.out_cursor = info.uart_output.len();
                if !info.uart_output.is_empty() {
                    let _ = tx.send(Event::Output(info.uart_output));
                }
                if !info.console_output.is_empty() {
                    let _ = tx.send(Event::ConsoleOutput(info.console_output));
                }
                if info.sleeping {
                    let _ = tx.send(Event::Sleeping);
                }
            }
            self.send_status(tx);
            self.maybe_frame(tx, true);
        }
    }

    /// Any enabled breakpoint / watchpoint / run-until armed?
    fn debug_armed(&self) -> bool {
        self.run_until.is_some()
            || self.breakpoints.iter().any(|b| b.enabled)
            || self.watchpoints.iter().any(|w| w.enabled)
    }

    /// Install the enabled watchpoints on the loaded system
    /// guest's buses (clears any latched hit).
    fn install_watchpoints(&mut self) {
        let wps: Vec<Watchpoint> = self
            .watchpoints
            .iter()
            .filter(|w| w.enabled)
            .map(|w| Watchpoint {
                addr: w.addr,
                len: w.len,
                kind: w.kind,
            })
            .collect();
        if let Some(Loaded::System(e)) = &mut self.loaded {
            e.gdb_set_watchpoints(&wps);
        }
    }

    /// The guest finished: shared tail of every run path.
    fn finish(&mut self, code: Option<i64>, reason: String, tx: &Sender<Event>) {
        self.running = false;
        self.sleeping = false;
        self.run_until = None;
        self.drain_output(tx);
        self.send_status(tx);
        self.maybe_frame(tx, true);
        let _ = tx.send(Event::Finished { code, reason });
    }

    /// Instruction budget: auto-pause at the limit.
    fn budget_pause(&mut self, tx: &Sender<Event>) {
        if let Some(budget) = self.budget {
            if let Some(e) = &self.loaded {
                let instret = match e {
                    Loaded::User(u) => u.cpu.instret,
                    Loaded::System(s) => s.cpu.instret,
                };
                if instret >= budget {
                    self.running = false;
                    let _ = tx.send(Event::Note(format!(
                        "instruction budget reached ({budget} instret) — paused"
                    )));
                    self.send_status(tx);
                }
            }
        }
    }

    /// Run one chunk (or a single step) and emit the follow-up
    /// events. Returns true when the guest finished.
    fn run_some(&mut self, max_steps: u64, tx: &Sender<Event>) -> bool {
        // Stage 4: armed debug stops need exact per-instruction
        // checks, which the bulk runner (blocks / JIT /
        // parallel) cannot give.
        if self.debug_armed() && matches!(self.loaded, Some(Loaded::System(_))) {
            return self.debug_run_chunk(max_steps, tx);
        }
        let was_running = self.running;
        let Some(loaded) = &mut self.loaded else {
            return false;
        };
        let outcome = loaded.run_chunk(max_steps);
        if self.land_chunk_outcome(outcome, was_running, tx) {
            true
        } else {
            self.drain_output(tx);
            self.send_status(tx);
            self.maybe_frame(tx, false);
            self.budget_pause(tx);
            false
        }
    }

    /// One chunk with debug stops armed (system mode): blocks
    /// and the JIT off, one instruction per hart per round,
    /// watchpoint latch and breakpoint pcs checked after
    /// every round. The chunk is time-boxed so Pause stays
    /// responsive even at unpaced speed. Returns true when
    /// the guest finished.
    fn debug_run_chunk(&mut self, max_steps: u64, tx: &Sender<Event>) -> bool {
        let Some(Loaded::System(emu)) = &mut self.loaded else {
            return false;
        };
        emu.set_debug_execution(false, false);
        self.install_watchpoints();
        let Some(Loaded::System(emu)) = &mut self.loaded else {
            return false;
        };
        let mut bp_addrs: HashSet<u64> = self
            .breakpoints
            .iter()
            .filter(|b| b.enabled)
            .map(|b| b.addr)
            .collect();
        if let Some(addr) = self.run_until {
            bp_addrs.insert(addr);
        }
        let started = Instant::now();
        let mut retired_total: u64 = 0;
        loop {
            let (outcome, retired) = emu.gdb_step_round();
            // Waiting rounds retire nothing on some harts; the
            // max(1) keeps an all-WFI guest from spinning this
            // chunk forever (time still advances per round).
            retired_total += retired.max(1);
            if let Some(outcome) = outcome {
                let chunk = match outcome {
                    SystemOutcome::Halted(code) => {
                        ChunkOutcome::Finished(Some(code), format!("halted ({code})"))
                    }
                    SystemOutcome::Failed(msg) => {
                        ChunkOutcome::Finished(None, format!("failed: {msg}"))
                    }
                    SystemOutcome::PoweredOff => ChunkOutcome::PoweredOff,
                    SystemOutcome::Reboot { cold } => ChunkOutcome::Reboot { cold },
                    SystemOutcome::Suspended => ChunkOutcome::Suspended,
                    SystemOutcome::JitDiffDiverged(report) => ChunkOutcome::Finished(
                        None,
                        format!(
                            "JIT + diff diverged: {}",
                            format_jit_diff_divergence(&report)
                        ),
                    ),
                    _ => ChunkOutcome::Finished(None, "finished".to_string()),
                };
                let was_running = self.running;
                self.land_chunk_outcome(chunk, was_running, tx);
                return true;
            }
            if let Some((hart, hit)) = emu.gdb_watch_hit() {
                let pc = emu.hart_pcs().get(hart).copied().unwrap_or(0);
                let id = self
                    .watchpoints
                    .iter()
                    .find(|w| w.enabled && w.addr == hit.addr && w.kind == hit.kind)
                    .or_else(|| {
                        self.watchpoints
                            .iter()
                            .find(|w| w.enabled && w.addr == hit.addr)
                    })
                    .map(|w| w.id)
                    .unwrap_or(0);
                self.running = false;
                self.run_until = None;
                // Re-installing clears the latched hit.
                self.install_watchpoints();
                self.drain_output(tx);
                self.send_status(tx);
                self.maybe_frame(tx, true);
                let _ = tx.send(Event::DebugStopped(DebugStop::Watchpoint {
                    id,
                    addr: hit.addr,
                    kind: hit.kind,
                    hart,
                    pc,
                }));
                return false;
            }
            if let Some(hart) = emu.gdb_breakpoint_hit(&bp_addrs) {
                let pc = emu.hart_pcs().get(hart).copied().unwrap_or(0);
                self.running = false;
                let stop = match self.breakpoints.iter().find(|b| b.enabled && b.addr == pc) {
                    Some(bp) => DebugStop::Breakpoint {
                        id: bp.id,
                        addr: pc,
                        hart,
                    },
                    None => DebugStop::RunUntil { addr: pc, hart },
                };
                self.run_until = None;
                self.drain_output(tx);
                self.send_status(tx);
                self.maybe_frame(tx, true);
                let _ = tx.send(Event::DebugStopped(stop));
                return false;
            }
            if retired_total >= max_steps {
                break;
            }
            if retired_total.is_multiple_of(4096) && started.elapsed() > Duration::from_millis(40) {
                break;
            }
        }
        self.drain_output(tx);
        self.send_status(tx);
        self.maybe_frame(tx, false);
        self.budget_pause(tx);
        false
    }

    /// Capture the Debug pane's snapshot between chunks.
    fn debug_snapshot(&mut self, req: SnapshotRequest) -> DebugSnapshot {
        const DISASM_BYTES: usize = 192;
        const MEM_BYTES: usize = 256;
        match &mut self.loaded {
            None => DebugSnapshot {
                loaded: false,
                system_mode: false,
                running: false,
                harts: Vec::new(),
                selected: None,
                disasm: Vec::new(),
                disasm_anchor: req.disasm_anchor.unwrap_or(0),
                memory: None,
            },
            Some(Loaded::User(e)) => {
                let cpu = &mut e.cpu;
                let mut regs: Vec<u64> = cpu.regs.to_vec();
                regs.push(cpu.pc);
                regs.extend_from_slice(&cpu.fregs);
                regs.push(cpu.fcsr());
                for &(_, addr) in CSR_REGS {
                    regs.push(
                        cpu.csrs
                            .read(addr, cpu.cycles, cpu.instret, cpu.time_value()),
                    );
                }
                let anchor = req.disasm_anchor.unwrap_or(cpu.pc);
                let read = |bus: &mut rv_core::FlatMemory, addr: u64, len: usize| {
                    (0..len as u64)
                        .map(|i| bus.read_u8(addr.wrapping_add(i)).ok())
                        .collect::<Vec<Option<u8>>>()
                };
                let disasm_bytes = read(&mut cpu.bus, anchor, DISASM_BYTES);
                let mem_bytes = read(&mut cpu.bus, req.mem_addr, MEM_BYTES);
                DebugSnapshot {
                    loaded: true,
                    system_mode: false,
                    running: self.running,
                    harts: vec![HartSummary {
                        hart: 0,
                        pc: cpu.pc,
                        privilege: format!("{:?}", cpu.privilege),
                        halted: cpu.halted,
                        stopped: false,
                    }],
                    selected: Some(HartDebug {
                        hart: 0,
                        pc: cpu.pc,
                        privilege: format!("{:?}", cpu.privilege),
                        cycles: cpu.cycles,
                        instret: cpu.instret,
                        halted: cpu.halted,
                        regs,
                    }),
                    disasm: disassemble(anchor, &disasm_bytes),
                    disasm_anchor: anchor,
                    memory: Some(MemoryWindow {
                        addr: req.mem_addr,
                        physical: false,
                        bytes: mem_bytes,
                    }),
                }
            }
            Some(Loaded::System(emu)) => {
                let hart = req.hart.min(emu.hart_count().saturating_sub(1));
                let summaries: Vec<HartSummary> = emu
                    .debug_hart_summaries()
                    .into_iter()
                    .map(|s| HartSummary {
                        hart: s.hart,
                        pc: s.pc,
                        privilege: s.privilege,
                        halted: s.halted,
                        stopped: s.stopped,
                    })
                    .collect();
                let pc = summaries.get(hart).map(|s| s.pc).unwrap_or(0);
                let anchor = req.disasm_anchor.unwrap_or(pc);
                // Per-byte partial reads: unreadable bytes are
                // None in the view, never zeros. Debugger reads
                // do not trip watchpoints (the gdb_read_* path
                // suppresses recording).
                let disasm_bytes: Vec<Option<u8>> = (0..DISASM_BYTES as u64)
                    .map(|i| {
                        emu.gdb_read_va(hart, anchor.wrapping_add(i), 1)
                            .ok()
                            .and_then(|b| b.first().copied())
                    })
                    .collect();
                let mem_bytes: Vec<Option<u8>> = (0..MEM_BYTES as u64)
                    .map(|i| {
                        let at = req.mem_addr.wrapping_add(i);
                        let read = if req.mem_physical {
                            emu.gdb_read_pa(hart, at, 1)
                        } else {
                            emu.gdb_read_va(hart, at, 1)
                        };
                        read.ok().and_then(|b| b.first().copied())
                    })
                    .collect();
                let summary = summaries.get(hart);
                // cycle / instret CSRs ride in the register
                // snapshot (indices 66 / 68), so every hart
                // reports its own counters.
                let regs = emu.gdb_regs(hart).unwrap_or_default();
                DebugSnapshot {
                    loaded: true,
                    system_mode: true,
                    running: self.running,
                    selected: Some(HartDebug {
                        hart,
                        pc,
                        privilege: summary
                            .map(|s| s.privilege.clone())
                            .unwrap_or_else(|| "—".to_string()),
                        cycles: regs.get(66).copied().unwrap_or(0),
                        instret: regs.get(68).copied().unwrap_or(0),
                        halted: summary.is_some_and(|s| s.halted),
                        regs,
                    }),
                    harts: summaries,
                    disasm: disassemble(anchor, &disasm_bytes),
                    disasm_anchor: anchor,
                    memory: Some(MemoryWindow {
                        addr: req.mem_addr,
                        physical: req.mem_physical,
                        bytes: mem_bytes,
                    }),
                }
            }
        }
    }

    /// Execute one monitor line; returns output lines for the
    /// log. Errors are lines starting with `error:` — visible,
    /// never silent.
    fn monitor(&mut self, hart: usize, text: &str) -> Vec<String> {
        let parts: Vec<&str> = text.split_whitespace().collect();
        let err = |msg: String| vec![format!("error: {msg}")];
        match parts.as_slice() {
            [] => err("empty monitor command (try: help)".to_string()),
            ["help"] => vec![
                "monitor commands (addresses are hex, optional 0x; lengths decimal):".to_string(),
                "  help — this list".to_string(),
                "  info — harts and pcs".to_string(),
                "  info registers — registers of the selected hart".to_string(),
                "  satp — selected hart's satp".to_string(),
                "  pte <va> | walk <va> — Sv39 PTE chain for a virtual address".to_string(),
                "  phys <addr> <len> — physical memory hexdump (len <= 4096)".to_string(),
                "  mem <va> <len> — virtual memory hexdump (len <= 4096)".to_string(),
                "  watch — list armed breakpoints and watchpoints".to_string(),
                "  savevm <name> — take a named checkpoint in the Snapshots tree".to_string(),
                "  checkpoints — list the machine's checkpoint tree".to_string(),
            ],
            ["watch"] => {
                let mut out = Vec::new();
                for bp in &self.breakpoints {
                    out.push(format!(
                        "breakpoint {:#x}{} ({} hits)",
                        bp.addr,
                        if bp.enabled { "" } else { " [disabled]" },
                        bp.hits
                    ));
                }
                for wp in &self.watchpoints {
                    out.push(format!(
                        "watchpoint {} {:#x} len {}{} ({} hits)",
                        wp.kind_label(),
                        wp.addr,
                        wp.len,
                        if wp.enabled { "" } else { " [disabled]" },
                        wp.hits
                    ));
                }
                if out.is_empty() {
                    out.push("no breakpoints or watchpoints".to_string());
                }
                out
            }
            ["info"] => match &self.loaded {
                None => err("nothing loaded".to_string()),
                Some(Loaded::User(e)) => vec![
                    "harts 1 (user mode)".to_string(),
                    format!("hart 0 pc {:#x} {:?}", e.cpu.pc, e.cpu.privilege),
                ],
                Some(Loaded::System(emu)) => {
                    let mut out = vec![format!("harts {}", emu.hart_count())];
                    for s in emu.debug_hart_summaries() {
                        out.push(format!(
                            "hart {} pc {:#x} {}{}{}",
                            s.hart,
                            s.pc,
                            s.privilege,
                            if s.stopped { " (stopped)" } else { "" },
                            if s.halted { " (halted)" } else { "" }
                        ));
                    }
                    out
                }
            },
            ["info", "registers"] => {
                let snap = self.debug_snapshot(SnapshotRequest {
                    hart,
                    disasm_anchor: Some(0),
                    mem_addr: 0,
                    mem_physical: false,
                });
                match snap.selected {
                    None => err("nothing loaded".to_string()),
                    Some(sel) => {
                        let mut out = vec![format!(
                            "hart {} pc {:#x} {} cycles={} instret={}",
                            sel.hart, sel.pc, sel.privilege, sel.cycles, sel.instret
                        )];
                        for (i, chunk) in sel.regs[..32].chunks(4).enumerate() {
                            let cells: Vec<String> = chunk
                                .iter()
                                .enumerate()
                                .map(|(j, v)| {
                                    format!("{}={:#018x}", crate::disasm::REG_NAMES[i * 4 + j], v)
                                })
                                .collect();
                            out.push(cells.join("  "));
                        }
                        out
                    }
                }
            }
            ["satp"] => match &self.loaded {
                Some(Loaded::System(emu)) => {
                    vec![format!("hart {hart} satp {:#x}", emu.gdb_satp(hart))]
                }
                Some(Loaded::User(_)) => {
                    err("user mode has no satp (no guest page tables)".to_string())
                }
                None => err("nothing loaded".to_string()),
            },
            ["pte", va] | ["walk", va] => {
                let Some(va) = parse_addr(va) else {
                    return err("usage: pte <hex-va>".to_string());
                };
                match &mut self.loaded {
                    Some(Loaded::System(emu)) => format_pte_walk(&emu.gdb_walk(hart, va))
                        .lines()
                        .map(str::to_string)
                        .collect(),
                    Some(Loaded::User(_)) => {
                        err("user mode has no guest page tables to walk".to_string())
                    }
                    None => err("nothing loaded".to_string()),
                }
            }
            ["phys", addr, len] | ["mem", addr, len] => {
                let physical = parts[0] == "phys";
                let (Some(addr), Some(len)) = (parse_addr(addr), parse_len(len)) else {
                    return err(format!(
                        "usage: {} <hex-addr> <len>",
                        if physical { "phys" } else { "mem" }
                    ));
                };
                if len > 4096 {
                    return err(format!(
                        "{}: len > 4096 refused in the GUI monitor (attach GDB for bulk dumps)",
                        if physical { "phys" } else { "mem" }
                    ));
                }
                match &mut self.loaded {
                    Some(Loaded::System(emu)) => {
                        let bytes: Vec<Option<u8>> = (0..len as u64)
                            .map(|i| {
                                let at = addr.wrapping_add(i);
                                let read = if physical {
                                    emu.gdb_read_pa(hart, at, 1)
                                } else {
                                    emu.gdb_read_va(hart, at, 1)
                                };
                                read.ok().and_then(|b| b.first().copied())
                            })
                            .collect();
                        if bytes.iter().all(|b| b.is_none()) && len > 0 {
                            err(format!(
                                "{} read failed at {addr:#x} (unmapped / fault)",
                                if physical { "phys" } else { "mem" }
                            ))
                        } else {
                            hexdump(addr, &bytes)
                        }
                    }
                    Some(Loaded::User(e)) => {
                        if physical {
                            err("user mode has no physical bus; use mem".to_string())
                        } else {
                            let bytes: Vec<Option<u8>> = (0..len as u64)
                                .map(|i| e.cpu.bus.read_u8(addr.wrapping_add(i)).ok())
                                .collect();
                            hexdump(addr, &bytes)
                        }
                    }
                    None => err("nothing loaded".to_string()),
                }
            }
            ["savevm", ..] | ["checkpoints"] | ["info", "checkpoints"] => err(
                "checkpoint commands are routed by the shell; if you see this, the command was invalid"
                    .to_string(),
            ),
            _ => err(format!(
                "unknown monitor command: {} (try: help)",
                parts.join(" ")
            )),
        }
    }

    /// A GDB client connected: the stub takes over execution
    /// until the client detaches/kills/disconnects or the
    /// shell sets the detach flag. Blocks and the JIT stay
    /// off for the whole session so stub breakpoints are
    /// exact (a chained block can retire through a
    /// breakpoint pc unobserved). The GUI's armed watchpoints
    /// are cleared from the bus for the session — the stub's
    /// own Z3/Z4 govern — and re-armed on the way out.
    fn serve_gdb(&mut self, stream: std::net::TcpStream, tx: &Sender<Event>) {
        let port = self.gdb_port.unwrap_or(0);
        self.running = false;
        self.run_until = None;
        let Some(Loaded::System(emu)) = &mut self.loaded else {
            let _ = tx.send(Event::GdbDetached {
                reason: "no system-mode guest loaded — GDB stub not started".to_string(),
            });
            self.gdb_port = None;
            return;
        };
        emu.gdb_set_watchpoints(&[]);
        emu.set_debug_execution(false, false);
        let _ = tx.send(Event::GdbAttached { port });
        self.send_status(tx);
        let Some(Loaded::System(emu)) = &mut self.loaded else {
            return;
        };
        let mut server = GdbServer::from_stream(stream);
        let result = server.serve_interruptible(emu, u64::MAX, false, Some(&self.gdb_detach));
        let host_detached = self.gdb_detach.swap(false, Ordering::SeqCst);
        self.gdb_port = None;
        self.install_watchpoints();
        let reason = if host_detached {
            "detached from the GUI — guest paused, GUI back in control".to_string()
        } else {
            match &result.outcome {
                SystemOutcome::MaxSteps => {
                    "GDB client detached — guest paused, GUI back in control".to_string()
                }
                SystemOutcome::Failed(msg) => format!("GDB session ended: {msg}"),
                SystemOutcome::Halted(code) => format!("guest halted ({code}) under GDB"),
                SystemOutcome::PoweredOff => "guest powered itself off under GDB".to_string(),
                SystemOutcome::Suspended => {
                    "guest suspended to RAM under GDB — Wake to resume".to_string()
                }
                SystemOutcome::Reboot { .. } => "guest requested a reboot under GDB".to_string(),
                SystemOutcome::JitDiffDiverged(report) => format!(
                    "JIT + diff diverged under GDB: {}",
                    format_jit_diff_divergence(report)
                ),
                _ => "GDB session ended".to_string(),
            }
        };
        match result.outcome {
            SystemOutcome::Halted(code) => {
                self.finish(Some(code), format!("halted ({code})"), tx);
            }
            SystemOutcome::Failed(msg) if !host_detached && msg.contains("killed") => {
                self.finish(None, format!("failed: {msg}"), tx);
            }
            SystemOutcome::PoweredOff => {
                self.land_chunk_outcome(ChunkOutcome::PoweredOff, false, tx);
            }
            SystemOutcome::Suspended => {
                self.land_chunk_outcome(ChunkOutcome::Suspended, false, tx);
            }
            SystemOutcome::Reboot { cold } => {
                self.land_chunk_outcome(ChunkOutcome::Reboot { cold }, false, tx);
            }
            SystemOutcome::JitDiffDiverged(report) => {
                self.finish(
                    None,
                    format!(
                        "JIT + diff diverged: {}",
                        format_jit_diff_divergence(&report)
                    ),
                    tx,
                );
            }
            _ => {
                self.drain_output(tx);
                self.send_status(tx);
                self.maybe_frame(tx, true);
            }
        }
        let _ = tx.send(Event::GdbDetached { reason });
    }

    /// Poll the pending GDB listener for a client (called
    /// from the idle loop; the guest is paused while
    /// listening).
    fn poll_gdb_accept(&mut self, tx: &Sender<Event>) {
        let Some(listener) = &self.gdb_listener else {
            return;
        };
        match listener.accept() {
            Ok((stream, _peer)) => {
                self.gdb_listener = None;
                self.serve_gdb(stream, tx);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => {
                self.gdb_listener = None;
                self.gdb_port = None;
                let _ = tx.send(Event::GdbDetached {
                    reason: format!("GDB accept failed: {e}"),
                });
            }
        }
    }

    fn handle(&mut self, cmd: Command, tx: &Sender<Event>) -> bool {
        match cmd {
            Command::LoadUser { bytes, argv } => {
                self.do_load(LoadSpec::User { bytes, argv }, tx);
            }
            Command::LoadSystem {
                bytes,
                disk,
                settings,
            } => {
                self.do_load(
                    LoadSpec::System {
                        bytes,
                        disk,
                        settings,
                    },
                    tx,
                );
            }
            Command::LoadKernel {
                kernel,
                initrd,
                bootargs,
                disk,
                settings,
            } => self.do_load(
                LoadSpec::Kernel {
                    kernel,
                    initrd,
                    bootargs,
                    disk,
                    settings,
                },
                tx,
            ),
            Command::LoadUserPath { path } => {
                if let Some(bytes) = read_load_file(&path, tx) {
                    self.do_load(
                        LoadSpec::User {
                            bytes,
                            argv: vec![path],
                        },
                        tx,
                    );
                }
            }
            Command::LoadSystemPath {
                path,
                disk_path,
                settings,
            } => {
                let disk = match read_opt_load_file(disk_path.as_deref(), tx) {
                    Some(d) => d,
                    None => return true,
                };
                if let Some(bytes) = read_load_file(&path, tx) {
                    self.do_load(
                        LoadSpec::System {
                            bytes,
                            disk,
                            settings,
                        },
                        tx,
                    );
                }
            }
            Command::LoadKernelPath {
                kernel_path,
                initrd_path,
                bootargs,
                disk_path,
                settings,
            } => {
                let disk = match read_opt_load_file(disk_path.as_deref(), tx) {
                    Some(d) => d,
                    None => return true,
                };
                let Some(kernel) = read_load_file(&kernel_path, tx) else {
                    return true;
                };
                let initrd = match read_opt_load_file(initrd_path.as_deref(), tx) {
                    Some(i) => i,
                    None => return true,
                };
                self.do_load(
                    LoadSpec::Kernel {
                        kernel,
                        initrd,
                        bootargs,
                        disk,
                        settings,
                    },
                    tx,
                );
            }
            Command::Run => {
                if self.gdb_listener.is_some() {
                    let _ = tx.send(Event::Error(
                        "GDB stub is listening — detach it before running from the GUI".into(),
                    ));
                } else if self.sleeping {
                    // Run while sleeping is Wake.
                    if let Some(Loaded::System(emu)) = &mut self.loaded {
                        emu.request_wake();
                    }
                    self.poll_wake_now(tx);
                } else if self.powered_off {
                    let _ = tx.send(Event::Error(
                        "guest powered itself off — boot it fresh to run again".into(),
                    ));
                } else if self.loaded.is_some() {
                    self.running = true;
                    self.send_status(tx);
                } else {
                    let _ = tx.send(Event::Error("nothing loaded — load a program first".into()));
                }
            }
            Command::Pause => {
                if self.sleeping {
                    let _ = tx.send(Event::Note(
                        "guest is sleeping (suspended to RAM), not paused — Wake resumes it"
                            .to_string(),
                    ));
                }
                self.running = false;
                self.send_status(tx);
            }
            Command::Step => {
                if self.sleeping {
                    let _ = tx.send(Event::Error(
                        "guest is sleeping — Wake it before stepping".into(),
                    ));
                } else if self.powered_off {
                    let _ = tx.send(Event::Error(
                        "guest powered itself off — boot it fresh to step".into(),
                    ));
                } else if self.loaded.is_some() {
                    self.running = false;
                    self.run_some(1, tx);
                } else {
                    let _ = tx.send(Event::Error("nothing loaded — load a program first".into()));
                }
            }
            Command::Reset => match self.last_load.clone() {
                Some(spec) => self.do_load(spec, tx),
                None => {
                    let _ = tx.send(Event::Error(
                        "nothing to reset — no program loaded yet".into(),
                    ));
                }
            },
            Command::Stop => {
                // Halt and unload: dropping `loaded` frees the
                // guest's RAM (fresh/zeroed on the next load) and
                // forgetting `last_load` means Reset has nothing to
                // reload — the thread is back to its startup state.
                // Always replies, even with nothing loaded, so a
                // second Stop is a safe no-op.
                self.running = false;
                self.sleeping = false;
                self.powered_off = false;
                self.loaded = None;
                self.last_load = None;
                self.run_until = None;
                self.out_cursor = 0;
                self.err_cursor = 0;
                if self.gdb_listener.take().is_some() {
                    self.gdb_port = None;
                    let _ = tx.send(Event::GdbDetached {
                        reason: "GDB listen cancelled by Stop".to_string(),
                    });
                }
                let _ = tx.send(Event::Stopped);
                self.send_status(tx);
            }
            Command::SetSpeed(v) => {
                self.speed = v;
            }
            Command::SetRamSize(v) => {
                // Applies at load time: a system-mode program
                // already loaded is reloaded with the new size
                // (a running guest restarts, like Reset), and
                // the stored spec keeps the size for Reset.
                // With nothing loaded — or a user-mode program,
                // which has no bus — there is nothing to reload:
                // the machine config owns the size and the next
                // load command carries it.
                if let Some(mut spec) = self.last_load.clone() {
                    if let Some(settings) = spec.settings_mut() {
                        settings.ram_size = v;
                        self.do_load(spec, tx);
                    }
                }
            }
            Command::SetParallel(v) => {
                self.parallel = v;
                // Takes effect on the next chunk: chunks run one at
                // a time on this thread, so flipping the flag
                // between chunks is safe; `load_program` also
                // applies it to a freshly loaded guest.
                if let Some(Loaded::System(e)) = &mut self.loaded {
                    e.set_parallel(v);
                }
            }
            Command::SetEngine { engine } => {
                if let Some(Loaded::System(e)) = &mut self.loaded {
                    e.set_engine(engine.to_system());
                }
                if let Some(spec) = &mut self.last_load {
                    if let Some(settings) = spec.settings_mut() {
                        settings.engine = engine;
                    }
                }
                self.send_status(tx);
            }
            Command::SetBudget(v) => {
                self.budget = v;
            }
            Command::InputBytes(bytes) => match &mut self.loaded {
                Some(Loaded::System(e)) => {
                    for b in bytes {
                        e.push_input(b);
                    }
                    self.poll_wake_now(tx);
                }
                Some(Loaded::User(_)) => {
                    let _ = tx.send(Event::Note(
                        "user-mode stdin is not wired: the syscall bridge reads host stdin \
                         directly and rv-linux-user has no input-injection API"
                            .to_string(),
                    ));
                }
                None => {
                    let _ = tx.send(Event::Error("nothing loaded — input dropped".into()));
                }
            },
            Command::ConsoleInput(bytes) => match &mut self.loaded {
                Some(Loaded::System(e)) => {
                    let accepted = e.push_console_input(&bytes);
                    if accepted < bytes.len() {
                        let _ = tx.send(Event::Note(format!(
                            "console input queue full — {} of {} bytes accepted",
                            accepted,
                            bytes.len()
                        )));
                    }
                    self.poll_wake_now(tx);
                }
                Some(Loaded::User(_)) => {
                    let _ = tx.send(Event::Note(
                        "virtio-console only exists in system mode — input dropped".to_string(),
                    ));
                }
                None => {
                    let _ = tx.send(Event::Error("nothing loaded — input dropped".into()));
                }
            },
            Command::PowerKey(kind) => match &mut self.loaded {
                Some(Loaded::System(e)) => {
                    if self.powered_off {
                        let _ = tx.send(Event::Note(
                            "guest is powered off — Run boots it fresh".to_string(),
                        ));
                    } else {
                        for ev in [
                            InputEvent::key(kind.key_code(), true),
                            InputEvent::key(kind.key_code(), false),
                            InputEvent::syn(),
                        ] {
                            e.cpu.bus.inner().push_input_event(ev);
                        }
                        let _ = tx.send(Event::Note(format!(
                            "{} key sent to the guest (virtio-input) — the guest decides                              what it means; Stop is the plug-pull if it ignores it",
                            kind.label()
                        )));
                        self.poll_wake_now(tx);
                    }
                }
                Some(Loaded::User(_)) => {
                    let _ = tx.send(Event::Note(
                        "power keys need a system-mode guest — request dropped".to_string(),
                    ));
                }
                None => {
                    let _ = tx.send(Event::Error(
                        "nothing loaded — power request dropped".into(),
                    ));
                }
            },
            Command::Wake => {
                if self.sleeping {
                    if let Some(Loaded::System(emu)) = &mut self.loaded {
                        emu.request_wake();
                    }
                    self.poll_wake_now(tx);
                } else {
                    let _ = tx.send(Event::Note(
                        "guest is not sleeping — nothing to wake".to_string(),
                    ));
                }
            }
            Command::InputEvent(ev) => match &mut self.loaded {
                Some(Loaded::System(e)) => {
                    e.cpu.bus.inner().push_input_event(ev);
                    self.poll_wake_now(tx);
                }
                Some(Loaded::User(_)) => {
                    let _ = tx.send(Event::Note(
                        "virtio-input only exists in system mode — event dropped".to_string(),
                    ));
                }
                None => {
                    let _ = tx.send(Event::Error("nothing loaded — input dropped".into()));
                }
            },
            Command::RequestStatus => self.send_status(tx),
            Command::RequestFrame => self.maybe_frame(tx, true),
            Command::DebugArm {
                breakpoints,
                watchpoints,
            } => {
                self.breakpoints = breakpoints;
                self.watchpoints = watchpoints;
                self.install_watchpoints();
            }
            Command::DebugRunUntil(addr) => match &self.loaded {
                Some(Loaded::System(_)) => {
                    if self.sleeping {
                        let _ = tx.send(Event::Error(
                            "guest is sleeping — Wake it before running".into(),
                        ));
                    } else if self.powered_off {
                        let _ = tx.send(Event::Error(
                            "guest powered itself off — boot it fresh to run".into(),
                        ));
                    } else if self.gdb_listener.is_some() {
                        let _ = tx.send(Event::Error(
                            "GDB stub is listening — detach it before running from the GUI".into(),
                        ));
                    } else {
                        self.run_until = Some(addr);
                        self.running = true;
                        self.send_status(tx);
                    }
                }
                Some(Loaded::User(_)) => {
                    let _ = tx.send(Event::Error(
                        "run-until needs a system-mode guest (breakpoints are a machine debugger feature)"
                            .into(),
                    ));
                }
                None => {
                    let _ = tx.send(Event::Error("nothing loaded — load a program first".into()));
                }
            },
            Command::DebugStep { hart } => match &mut self.loaded {
                Some(Loaded::System(emu)) => {
                    if self.sleeping {
                        let _ = tx.send(Event::Error(
                            "guest is sleeping — Wake it before stepping".into(),
                        ));
                    } else if self.powered_off {
                        let _ = tx.send(Event::Error(
                            "guest powered itself off — boot it fresh to step".into(),
                        ));
                    } else if self.gdb_listener.is_some() {
                        let _ = tx.send(Event::Error(
                            "GDB stub is listening — detach it before stepping from the GUI".into(),
                        ));
                    } else {
                        self.running = false;
                        emu.set_debug_execution(false, false);
                        self.install_watchpoints();
                        let Some(Loaded::System(emu)) = &mut self.loaded else {
                            return true;
                        };
                        let (outcome, _retired) = emu.gdb_step_single(hart, false);
                        // Capture everything needed from the
                        // guest before the &mut self calls below.
                        let watch = if outcome.is_none() {
                            emu.gdb_watch_hit().map(|(hit_hart, hit)| {
                                let pc = emu.hart_pcs().get(hit_hart).copied().unwrap_or(0);
                                (hit_hart, hit, pc)
                            })
                        } else {
                            None
                        };
                        if let Some(outcome) = outcome {
                            let chunk = match outcome {
                                SystemOutcome::Halted(code) => {
                                    ChunkOutcome::Finished(Some(code), format!("halted ({code})"))
                                }
                                SystemOutcome::Failed(msg) => {
                                    ChunkOutcome::Finished(None, format!("failed: {msg}"))
                                }
                                SystemOutcome::PoweredOff => ChunkOutcome::PoweredOff,
                                SystemOutcome::Reboot { cold } => ChunkOutcome::Reboot { cold },
                                SystemOutcome::Suspended => ChunkOutcome::Suspended,
                                SystemOutcome::JitDiffDiverged(report) => ChunkOutcome::Finished(
                                    None,
                                    format!(
                                        "JIT + diff diverged: {}",
                                        format_jit_diff_divergence(&report)
                                    ),
                                ),
                                _ => ChunkOutcome::Finished(None, "finished".to_string()),
                            };
                            self.land_chunk_outcome(chunk, false, tx);
                        } else {
                            self.drain_output(tx);
                            self.send_status(tx);
                            self.maybe_frame(tx, true);
                            if let Some((hit_hart, hit, pc)) = watch {
                                let id = self
                                    .watchpoints
                                    .iter()
                                    .find(|w| w.enabled && w.addr == hit.addr && w.kind == hit.kind)
                                    .map(|w| w.id)
                                    .unwrap_or(0);
                                self.install_watchpoints();
                                let _ = tx.send(Event::DebugStopped(DebugStop::Watchpoint {
                                    id,
                                    addr: hit.addr,
                                    kind: hit.kind,
                                    hart: hit_hart,
                                    pc,
                                }));
                            }
                        }
                    }
                }
                Some(Loaded::User(_)) => {
                    self.running = false;
                    self.run_some(1, tx);
                }
                None => {
                    let _ = tx.send(Event::Error("nothing loaded — load a program first".into()));
                }
            },
            Command::DebugSnapshot(req) => {
                let snap = self.debug_snapshot(req);
                let _ = tx.send(Event::DebugSnapshot(Box::new(snap)));
            }
            Command::Monitor { hart, text } => {
                let lines = self.monitor(hart, &text);
                let _ = tx.send(Event::MonitorOutput(lines));
            }
            Command::SaveCheckpoint { path } => self.save_checkpoint(path, tx),
            Command::RestoreCheckpoint {
                path,
                disk_path,
                settings,
                mode,
            } => self.restore_checkpoint(path, disk_path, settings, mode, tx),
            Command::AttachGdb { port } => match &self.loaded {
                Some(Loaded::System(_)) => {
                    if self.gdb_listener.is_some() {
                        let _ = tx.send(Event::Error("GDB stub is already listening".into()));
                    } else {
                        match TcpListener::bind(("127.0.0.1", port)) {
                            Ok(listener) => {
                                let actual =
                                    listener.local_addr().map(|a| a.port()).unwrap_or(port);
                                let _ = listener.set_nonblocking(true);
                                self.gdb_listener = Some(listener);
                                self.gdb_port = Some(actual);
                                self.gdb_detach.store(false, Ordering::SeqCst);
                                self.running = false;
                                self.send_status(tx);
                                let _ = tx.send(Event::GdbListening { port: actual });
                            }
                            Err(e) => {
                                let _ = tx.send(Event::Error(format!(
                                    "GDB listen on 127.0.0.1:{port} failed: {e}"
                                )));
                            }
                        }
                    }
                }
                Some(Loaded::User(_)) => {
                    let _ = tx.send(Event::Error(
                        "the GDB stub needs a system-mode guest".into(),
                    ));
                }
                None => {
                    let _ = tx.send(Event::Error(
                        "nothing loaded — load a system-mode guest before attaching GDB".into(),
                    ));
                }
            },
            Command::DetachGdb => {
                if self.gdb_listener.take().is_some() {
                    self.gdb_port = None;
                    let _ = tx.send(Event::GdbDetached {
                        reason: "GDB listen cancelled before a client connected".to_string(),
                    });
                }
                // A connected session ends via the detach flag;
                // serve_gdb sends GdbDetached when it returns.
            }
        }
        true
    }
}

/// Read one load file on the emulator thread; on failure send
/// the same `cannot read <path>: ...` error the shell used to
/// note synchronously and return `None`.
fn read_load_file(path: &str, tx: &Sender<Event>) -> Option<Vec<u8>> {
    match std::fs::read(path) {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            let _ = tx.send(Event::Error(format!("cannot read {path}: {e}")));
            None
        }
    }
}

/// Optional variant: outer `None` = read failed (error already
/// sent), `Some(None)` = no file configured.
fn read_opt_load_file(path: Option<&str>, tx: &Sender<Event>) -> Option<Option<Vec<u8>>> {
    match path {
        None => Some(None),
        Some(p) => read_load_file(p, tx).map(Some),
    }
}

fn thread_main(cmd_rx: Receiver<Command>, evt_tx: Sender<Event>, gdb_detach: Arc<AtomicBool>) {
    let mut state = ThreadState::new(gdb_detach);
    loop {
        if state.running {
            // Running: poll commands briefly, then run one chunk.
            match cmd_rx.recv_timeout(Duration::from_millis(20)) {
                Ok(cmd) => {
                    if !state.handle(cmd, &evt_tx) {
                        return;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            if state.running {
                // One chunk per ~50 ms tick; sleep the remainder so
                // the pace approximates the speed target.
                let chunk = if state.speed == 0 {
                    1_000_000
                } else {
                    (state.speed / 20).max(1_000)
                };
                let tick = Instant::now();
                state.run_some(chunk, &evt_tx);
                let elapsed = tick.elapsed();
                if elapsed < Duration::from_millis(50) {
                    std::thread::sleep(Duration::from_millis(50) - elapsed);
                }
            }
        } else if state.sleeping {
            // Sleeping: poll commands, advance guest time at
            // the run pacing rate so a timer wake deadline
            // expires in step with the speed setting, and
            // check wake sources (input arrivals also wake
            // immediately in the command handlers).
            match cmd_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(cmd) => {
                    if !state.handle(cmd, &evt_tx) {
                        return;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            if state.sleeping {
                let ticks = if state.speed == 0 {
                    1_000_000
                } else {
                    (state.speed / 20).max(1_000)
                };
                if let Some(Loaded::System(emu)) = &mut state.loaded {
                    emu.advance_time(ticks);
                }
                state.poll_wake_now(&evt_tx);
            }
        } else if state.gdb_listener.is_some() {
            // Paused with the GDB stub listening: poll commands
            // and the listener so a client connect (or a
            // detach) is noticed promptly.
            match cmd_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(cmd) => {
                    if !state.handle(cmd, &evt_tx) {
                        return;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            state.poll_gdb_accept(&evt_tx);
        } else {
            // Paused / idle: block on the next command.
            match cmd_rx.recv() {
                Ok(cmd) => {
                    if !state.handle(cmd, &evt_tx) {
                        return;
                    }
                }
                Err(_) => return, // all senders dropped
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rv_linux_user::testelf;

    /// The embedded demo hello ELF (bare-metal, system mode),
    /// decoded from the base64 text asset (see `crate::app`).
    fn demo_hello_bytes() -> Vec<u8> {
        crate::app::demo_hello().expect("embedded demo hello must decode")
    }

    /// A bare-metal load command with default machine settings
    /// (128 MiB, 1 hart, interpreter, gateway net, sink sound).
    fn system_cmd(bytes: Vec<u8>, disk: Option<Vec<u8>>) -> Command {
        Command::LoadSystem {
            bytes,
            disk,
            settings: MachineSettings::default(),
        }
    }

    /// The same as a load spec, for driving `do_load` directly.
    fn system_spec(bytes: Vec<u8>, disk: Option<Vec<u8>>) -> LoadSpec {
        LoadSpec::System {
            bytes,
            disk,
            settings: MachineSettings::default(),
        }
    }

    /// Collect events until `pred` matches one of them or the
    /// timeout fires. Returns all events seen.
    fn collect_until(
        rx: &Receiver<Event>,
        timeout: Duration,
        mut pred: impl FnMut(&Event) -> bool,
    ) -> Vec<Event> {
        let deadline = Instant::now() + timeout;
        let mut seen = Vec::new();
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match rx.recv_timeout(remaining) {
                Ok(ev) => {
                    let done = pred(&ev);
                    seen.push(ev);
                    if done {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        seen
    }

    fn has_finished_with_code(events: &[Event], code: i64) -> bool {
        events.iter().any(|e| {
            matches!(
                e,
                Event::Finished {
                    code: Some(c),
                    ..
                } if *c == code
            )
        })
    }

    fn output_text(events: &[Event]) -> Vec<u8> {
        let mut out = Vec::new();
        for e in events {
            if let Event::Output(b) = e {
                out.extend_from_slice(b);
            }
        }
        out
    }

    #[test]
    fn user_hello_runs_to_exit_zero_via_thread() {
        let (tx, rx) = spawn_emulator();
        let elf = testelf::hello_elf(0, 1);
        tx.send(Command::LoadUser {
            bytes: elf,
            argv: vec!["hello".to_string()],
        })
        .unwrap();
        let loaded = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        assert!(
            loaded.iter().any(|e| matches!(
                e,
                Event::Loaded {
                    mode: EmuMode::User,
                    ..
                }
            )),
            "expected Loaded(user), got {loaded:?}"
        );
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Finished { .. })
        });
        assert!(
            has_finished_with_code(&events, 0),
            "expected Finished(0), got {events:?}"
        );
        assert_eq!(
            output_text(&events),
            b"hello from rv64-emu\n",
            "user hello output must arrive via the channel"
        );
    }

    #[test]
    fn system_demo_hello_prints_three_lines_via_thread() {
        let (tx, rx) = spawn_emulator();
        tx.send(system_cmd(demo_hello_bytes(), None)).unwrap();
        let loaded = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        assert!(
            loaded.iter().any(|e| matches!(
                e,
                Event::Loaded {
                    mode: EmuMode::System,
                    ..
                }
            )),
            "expected Loaded(system), got {loaded:?}"
        );
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Finished { .. })
        });
        assert!(
            has_finished_with_code(&events, 0),
            "expected Finished(0), got {events:?}"
        );
        assert_eq!(
            output_text(&events),
            b"hello from rv64emu\r\nsbi: hello\r\ndbcn: hello\r\n",
            "all three demo hello lines must arrive via the channel"
        );
    }

    #[test]
    fn step_advances_one_instruction_and_reports_status() {
        let (tx, rx) = spawn_emulator();
        tx.send(Command::LoadUser {
            bytes: testelf::hello_elf(0, 1),
            argv: vec!["hello".to_string()],
        })
        .unwrap();
        let loaded = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        let entry = loaded.iter().find_map(|e| match e {
            Event::Loaded { entry, .. } => Some(*entry),
            _ => None,
        });
        assert!(entry.is_some(), "no Loaded event: {loaded:?}");
        tx.send(Command::Step).unwrap();
        let events = collect_until(
            &rx,
            Duration::from_secs(5),
            |e| matches!(e, Event::Status(s) if s.total_instret() == 1),
        );
        let status = events.iter().find_map(|e| match e {
            Event::Status(s) if s.total_instret() == 1 => Some(s.clone()),
            _ => None,
        });
        let status = status.expect("no status with instret == 1");
        assert_eq!(status.pc, entry.unwrap() + 4, "one step = one instruction");
        assert!(!status.running);
        // a1 (x11) through the Debug snapshot path (stage 4
        // moved register reads off the status snapshot).
        tx.send(Command::DebugSnapshot(
            crate::debug::SnapshotRequest::default(),
        ))
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::DebugSnapshot(_))
        });
        let snap = events.iter().find_map(|e| match e {
            Event::DebugSnapshot(s) => Some(s.clone()),
            _ => None,
        });
        let snap = snap.expect("no debug snapshot");
        assert_eq!(
            snap.selected.expect("selected hart").regs[11],
            entry.unwrap(),
            "auipc wrote pc into a1 (x11)"
        );
    }

    #[test]
    fn bad_elf_reports_error_and_keeps_idle_state() {
        let (tx, rx) = spawn_emulator();
        tx.send(Command::LoadUser {
            bytes: b"not an elf".to_vec(),
            argv: vec!["x".to_string()],
        })
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Error(_))
        });
        assert!(
            events.iter().any(|e| matches!(e, Event::Error(_))),
            "expected an Error event, got {events:?}"
        );
        tx.send(Command::RequestStatus).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Status(_))
        });
        let status = events.iter().find_map(|e| match e {
            Event::Status(s) => Some(s.clone()),
            _ => None,
        });
        assert!(
            status.is_some_and(|s| !s.loaded),
            "failed load must stay unloaded"
        );
    }

    #[test]
    fn pause_stops_progress() {
        // `j .` spin loop: instret climbs while running, freezes on pause.
        let elf = testelf::build_elf(
            0x10000 + testelf::header_size(1),
            &[testelf::SegmentSpec {
                vaddr: 0x10000,
                flags: rv_linux_user::elf::PF_R | rv_linux_user::elf::PF_X,
                data: 0x0000_006fu32.to_le_bytes().to_vec(),
                memsz: 4,
            }],
        );
        let (tx, rx) = spawn_emulator();
        tx.send(Command::LoadUser {
            bytes: elf,
            argv: vec!["spin".to_string()],
        })
        .unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        tx.send(Command::Run).unwrap();
        // Let it run at least one chunk, then pause.
        let running = collect_until(
            &rx,
            Duration::from_secs(5),
            |e| matches!(e, Event::Status(s) if s.running && s.total_instret() > 0),
        );
        assert!(
            running
                .iter()
                .any(|e| matches!(e, Event::Status(s) if s.total_instret() > 0)),
            "spin loop never advanced: {running:?}"
        );
        tx.send(Command::Pause).unwrap();
        let paused = collect_until(
            &rx,
            Duration::from_secs(5),
            |e| matches!(e, Event::Status(s) if !s.running),
        );
        let first = paused
            .iter()
            .find_map(|e| match e {
                Event::Status(s) if !s.running => Some(s.total_instret()),
                _ => None,
            })
            .expect("no paused status");
        // Two later polls must show the same instret: the thread is stopped.
        tx.send(Command::RequestStatus).unwrap();
        let a = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Status(_))
        });
        std::thread::sleep(Duration::from_millis(120));
        tx.send(Command::RequestStatus).unwrap();
        let b = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Status(_))
        });
        let instret = |evs: &[Event]| {
            evs.iter().find_map(|e| match e {
                Event::Status(s) => Some(s.total_instret()),
                _ => None,
            })
        };
        assert_eq!(instret(&a), Some(first));
        assert_eq!(instret(&b), Some(first), "instret moved after pause");
    }

    #[test]
    fn reset_reloads_the_program() {
        let (tx, rx) = spawn_emulator();
        tx.send(Command::LoadUser {
            bytes: testelf::hello_elf(0, 1),
            argv: vec!["hello".to_string()],
        })
        .unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        tx.send(Command::Run).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Finished { .. })
        });
        tx.send(Command::Reset).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        assert!(
            events.iter().any(|e| matches!(e, Event::Loaded { .. })),
            "reset must reload: {events:?}"
        );
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Finished { .. })
        });
        assert!(has_finished_with_code(&events, 0), "re-run must exit 0");
    }

    #[test]
    fn system_frame_arrives_with_sane_dimensions() {
        let (tx, rx) = spawn_emulator();
        tx.send(system_cmd(demo_hello_bytes(), None)).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        tx.send(Command::RequestFrame).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Frame(_))
        });
        let frame = events.iter().find_map(|e| match e {
            Event::Frame(f) => Some(f.clone()),
            _ => None,
        });
        let frame = frame.expect("no Frame event after RequestFrame");
        assert_eq!((frame.width, frame.height), (1024, 768));
        assert_eq!(frame.rgba.len(), 1024 * 768 * 4);
    }

    #[test]
    fn unchanged_frame_is_not_resent_every_200ms() {
        // On-box report, 2026-12-16: Display flashing black/grey while
        // RustV's compositor never drew. maybe_frame re-sent
        // the identical black frame at 5 Hz; each arrival
        // minted a fresh image handle in the pane and the
        // renderer flashed the panel background between
        // texture uploads. The periodic path must suppress
        // unchanged frames; a forced frame (load/reset/
        // RequestFrame) still goes out so a cleared pane
        // refills.
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        state.loaded = Some(Loaded::System(SystemEmulator::with_harts(
            128 * 1024 * 1024,
            1,
        )));
        let count_frames = |rx: &Receiver<Event>| {
            let mut n = 0;
            while let Ok(ev) = rx.try_recv() {
                if matches!(ev, Event::Frame(_)) {
                    n += 1;
                }
            }
            n
        };
        state.maybe_frame(&tx, false);
        assert_eq!(count_frames(&rx), 1, "first frame goes out");
        state.last_frame = Instant::now() - Duration::from_secs(1);
        state.maybe_frame(&tx, false);
        assert_eq!(count_frames(&rx), 0, "identical frame is suppressed");
        state.maybe_frame(&tx, true);
        assert_eq!(count_frames(&rx), 1, "forced frame still goes out");
    }

    #[test]
    fn guest_gpu_scanout_reaches_display_pane_screenshot() {
        // Headless end-to-end Display proof (on-box report, 2026-12-12:
        // never seen it work): drive the virtio-gpu through
        // its MMIO registers exactly as a guest driver does
        // (legacy transport, queue notify), then assert the
        // frame the emu thread emits and the Display pane's
        // screenshot contain the drawn pixels. Only the
        // Wayland presentation of that frame is unproven here.
        use crate::panes::display::{
            Action as DisplayAction, DisplayPane, Message as DisplayMessage,
        };
        const RAM: u64 = 0x8000_0000;
        const GPU: u64 = 0x1000_2000; // slot 1, per the DTB
        let mut emu = SystemEmulator::with_harts(128 * 1024 * 1024, 1);
        let mut bus = emu.cpu.bus.inner().clone();
        let queue = RAM + 0x10_0000;
        let req_buf = RAM + 0x20_0000;
        let resp_buf = RAM + 0x21_0000;
        let backing = RAM + 0x22_0000;
        let entries = RAM + 0x23_0000;
        let mmio = |bus: &mut rv_devices::SharedBus, off: u64, val: u32| {
            bus.write_u32(GPU + off, val).unwrap();
        };
        // Legacy queue setup: GuestPageSize, QueueSel/Num/
        // Align, QueuePFN activates queue 0 (num = 8).
        mmio(&mut bus, 0x028, 4096);
        mmio(&mut bus, 0x030, 0);
        mmio(&mut bus, 0x038, 8);
        mmio(&mut bus, 0x03c, 4096);
        mmio(&mut bus, 0x040, (queue >> 12) as u32);
        let mut avail_next: u16 = 0;
        let mut submit = |bus: &mut rv_devices::SharedBus, descs: &[(u64, u32, bool)]| {
            for (i, (addr, len, writable)) in descs.iter().enumerate() {
                let at = queue + i as u64 * 16;
                let flags: u16 =
                    (if i + 1 < descs.len() { 1 } else { 0 }) | if *writable { 2 } else { 0 };
                assert!(bus.write_ram(at, &addr.to_le_bytes()));
                assert!(bus.write_ram(at + 8, &len.to_le_bytes()));
                assert!(bus.write_ram(at + 12, &flags.to_le_bytes()));
                assert!(bus.write_ram(at + 14, &((i as u16 + 1).to_le_bytes())));
            }
            let avail = queue + 8 * 16;
            assert!(bus.write_ram(avail + 4 + (avail_next as u64 % 8) * 2, &0u16.to_le_bytes()));
            avail_next += 1;
            assert!(bus.write_ram(avail + 2, &avail_next.to_le_bytes()));
            bus.write_u32(GPU + 0x050, 0).unwrap(); // QueueNotify
            let resp = bus.ram_snapshot(resp_buf, 4).unwrap();
            assert_eq!(
                u32::from_le_bytes(resp.try_into().unwrap()),
                0x1100, // RESP_OK_NODATA
                "gpu command must succeed"
            );
        };
        let hdr = |cmd: u32| -> Vec<u8> {
            let mut b = vec![0u8; 24];
            b[0..4].copy_from_slice(&cmd.to_le_bytes());
            b
        };
        type Submit<'a> = dyn FnMut(&mut rv_devices::SharedBus, &[(u64, u32, bool)]) + 'a;
        let cmd = |bus: &mut rv_devices::SharedBus, submit: &mut Submit<'_>, req: &[u8]| {
            assert!(bus.write_ram(req_buf, req));
            submit(
                bus,
                &[(req_buf, req.len() as u32, false), (resp_buf, 24, true)],
            );
        };
        // CREATE_2D resource 1, B8G8R8X8, 2x1.
        let mut req = hdr(0x101);
        for v in [1u32, 2, 2, 1] {
            req.extend_from_slice(&v.to_le_bytes());
        }
        cmd(&mut bus, &mut submit, &req);
        // Backing: red pixel, blue pixel (B,G,R,X byte order).
        assert!(bus.write_ram(backing, &[0, 0, 255, 0, 255, 0, 0, 0]));
        assert!(bus.write_ram(entries, &backing.to_le_bytes()));
        assert!(bus.write_ram(entries + 8, &8u32.to_le_bytes()));
        let mut req = hdr(0x106); // ATTACH_BACKING
        req.extend_from_slice(&1u32.to_le_bytes());
        req.extend_from_slice(&1u32.to_le_bytes());
        assert!(bus.write_ram(req_buf, &req));
        submit(
            &mut bus,
            &[
                (req_buf, req.len() as u32, false),
                (entries, 16, false),
                (resp_buf, 24, true),
            ],
        );
        // SET_SCANOUT, TRANSFER_TO_HOST_2D, RESOURCE_FLUSH.
        let mut req = hdr(0x103);
        for v in [0u32, 0, 2, 1, 0, 1] {
            req.extend_from_slice(&v.to_le_bytes());
        }
        cmd(&mut bus, &mut submit, &req);
        let mut req = hdr(0x105);
        for v in [0u32, 0, 2, 1] {
            req.extend_from_slice(&v.to_le_bytes());
        }
        req.extend_from_slice(&0u64.to_le_bytes());
        req.extend_from_slice(&1u32.to_le_bytes());
        req.extend_from_slice(&0u32.to_le_bytes());
        cmd(&mut bus, &mut submit, &req);
        let mut req = hdr(0x104);
        for v in [0u32, 0, 2, 1, 1, 0] {
            req.extend_from_slice(&v.to_le_bytes());
        }
        cmd(&mut bus, &mut submit, &req);
        // The frame the emu thread would emit.
        let mut loaded = Loaded::System(emu);
        let frame = loaded.frame().expect("scanout frame must exist");
        assert_eq!((frame.width, frame.height), (2, 1));
        assert_eq!(frame.rgba, vec![255, 0, 0, 255, 0, 0, 255, 255]);
        assert_eq!(
            frame.source,
            FrameSource::GpuScanout { presented: true },
            "transfer+flush means the guest presented"
        );
        // And the Display pane's screenshot of that frame.
        let mut pane = DisplayPane::new();
        pane.set_frame(frame);
        match pane.update(DisplayMessage::Screenshot) {
            Some(DisplayAction::SaveScreenshot(bytes)) => {
                assert_eq!(bytes, b"P6\n2 1\n255\n\xff\x00\x00\x00\x00\xff");
            }
            other => panic!("expected screenshot bytes, got {other:?}"),
        }
    }

    #[test]
    fn xrgb_to_rgba_converts_channels() {
        // One pixel: B=0x11, G=0x22, R=0x33, X=0x44 -> R=0x33, G=0x22, B=0x11, A=255.
        let frame = xrgb_to_rgba(1, 1, &[0x11, 0x22, 0x33, 0x44], FrameSource::Framebuffer);
        assert_eq!(frame.rgba, vec![0x33, 0x22, 0x11, 255]);
    }

    /// Drive `do_load` directly (same-module test) so the blk
    /// device state can be inspected: a disk image must land on
    /// virtio-blk slot 0 with capacity = image bytes / 512.
    fn load_state(spec: LoadSpec) -> (ThreadState, Vec<Event>) {
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        state.do_load(spec, &tx);
        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        (state, events)
    }

    fn blk_state(state: &mut ThreadState) -> (u64, usize) {
        let Loaded::System(emu) = state.loaded.as_mut().expect("guest must be loaded") else {
            panic!("expected a system-mode guest");
        };
        emu.cpu.bus.inner().with_devices(|d| {
            let blk = d.virtio[0]
                .blk
                .as_ref()
                .expect("slot 0 must be a virtio-blk device");
            (blk.capacity_sectors, blk.disk.len())
        })
    }

    #[test]
    fn load_system_with_disk_attaches_virtio_blk() {
        let image = vec![0xabu8; 2048];
        let (mut state, events) = load_state(system_spec(demo_hello_bytes(), Some(image)));
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Loaded {
                    mode: EmuMode::System,
                    ..
                }
            )),
            "expected Loaded(system), got {events:?}"
        );
        assert_eq!(blk_state(&mut state), (4, 2048), "2 KiB image = 4 sectors");
    }

    #[test]
    fn load_system_without_disk_leaves_blk_empty() {
        let (mut state, events) = load_state(system_spec(demo_hello_bytes(), None));
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Loaded {
                    mode: EmuMode::System,
                    ..
                }
            )),
            "expected Loaded(system), got {events:?}"
        );
        assert_eq!(blk_state(&mut state), (0, 0), "no disk = zero capacity");
    }

    #[test]
    fn stop_with_nothing_loaded_is_noop() {
        let (tx, rx) = spawn_emulator();
        tx.send(Command::Stop).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| matches!(e, Event::Stopped));
        assert!(
            events.iter().any(|e| matches!(e, Event::Stopped)),
            "Stop must always reply, even with nothing loaded: {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, Event::Error(_))),
            "Stop with nothing loaded must not error: {events:?}"
        );
        tx.send(Command::RequestStatus).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Status(_))
        });
        let status = events.iter().find_map(|e| match e {
            Event::Status(s) => Some(s.clone()),
            _ => None,
        });
        assert!(
            status.is_some_and(|s| !s.loaded),
            "status after Stop must be unloaded"
        );
    }

    #[test]
    fn stop_twice_is_safe() {
        let (tx, rx) = spawn_emulator();
        tx.send(system_cmd(demo_hello_bytes(), None)).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        tx.send(Command::Run).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Finished { .. })
        });
        tx.send(Command::Stop).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| matches!(e, Event::Stopped));
        tx.send(Command::Stop).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| matches!(e, Event::Stopped));
        assert!(
            events.iter().any(|e| matches!(e, Event::Stopped)),
            "second Stop must also reply: {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, Event::Error(_))),
            "second Stop must not error: {events:?}"
        );
        tx.send(Command::RequestStatus).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Status(_))
        });
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Status(s) if !s.loaded)),
            "status after double Stop must be unloaded"
        );
    }

    #[test]
    fn stop_unloads_and_fresh_load_works() {
        let (tx, rx) = spawn_emulator();
        tx.send(system_cmd(demo_hello_bytes(), None)).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        tx.send(Command::Run).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Finished { .. })
        });
        tx.send(Command::Stop).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| matches!(e, Event::Stopped));
        assert!(
            events.iter().any(|e| matches!(e, Event::Stopped)),
            "expected Stopped after Stop: {events:?}"
        );
        // The slate is clean: Reset has nothing to reload.
        tx.send(Command::Reset).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Error(_))
        });
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Error(m) if m.contains("nothing to reset")
            )),
            "Reset after Stop must report nothing to reset: {events:?}"
        );
        // And a fresh load works exactly like the first one: same
        // three lines, same exit 0, no leftover state.
        tx.send(system_cmd(demo_hello_bytes(), None)).unwrap();
        let loaded = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        assert!(
            loaded.iter().any(|e| matches!(
                e,
                Event::Loaded {
                    mode: EmuMode::System,
                    ..
                }
            )),
            "fresh load after Stop must load: {loaded:?}"
        );
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Finished { .. })
        });
        assert!(
            has_finished_with_code(&events, 0),
            "fresh run after Stop must exit 0: {events:?}"
        );
        assert_eq!(
            output_text(&events),
            b"hello from rv64emu\r\nsbi: hello\r\ndbcn: hello\r\n",
            "fresh run after Stop must print the same three lines"
        );
    }

    #[test]
    fn stop_drops_disk_so_next_load_has_empty_blk() {
        // Thread level, via `handle` directly: load with a disk,
        // Stop, then load without one — the second guest must see
        // an empty block device (no stale disk attachment).
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        state.do_load(
            system_spec(demo_hello_bytes(), Some(vec![0xabu8; 2048])),
            &tx,
        );
        assert_eq!(blk_state(&mut state), (4, 2048));
        state.handle(Command::Stop, &tx);
        assert!(state.loaded.is_none(), "Stop must drop the guest");
        assert!(state.last_load.is_none(), "Stop must forget the load");
        assert!(!state.running, "Stop must halt the guest");
        state.do_load(system_spec(demo_hello_bytes(), None), &tx);
        assert_eq!(
            blk_state(&mut state),
            (0, 0),
            "fresh load after Stop must see an empty blk device"
        );
        // Drain so the unused receiver does not trip warnings in
        // the test harness; the Stopped reply was already asserted
        // at the spawn level above.
        let _ = rx.try_recv();
    }

    #[test]
    fn path_load_reads_files_on_thread_and_reports_missing() {
        // Load-freeze parity: the shell sends paths, the thread
        // reads. Success attaches the disk; a missing disk or
        // ELF reports `cannot read <path>` and loads nothing.
        let dir =
            std::env::temp_dir().join(format!("rv64-emu-gui-path-load-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let elf = dir.join("hello.elf");
        let disk = dir.join("disk.img");
        std::fs::write(&elf, demo_hello_bytes()).unwrap();
        std::fs::write(&disk, vec![0xabu8; 2048]).unwrap();
        let settings = MachineSettings::default();

        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        state.handle(
            Command::LoadSystemPath {
                path: elf.to_string_lossy().into_owned(),
                disk_path: Some(disk.to_string_lossy().into_owned()),
                settings: settings.clone(),
            },
            &tx,
        );
        assert!(state.loaded.is_some(), "path load must load");
        assert_eq!(blk_state(&mut state), (4, 2048));
        while rx.try_recv().is_ok() {}

        // Missing disk: error names the disk, previous guest and
        // load spec stay exactly as they were.
        let missing_disk = dir.join("nope.img").to_string_lossy().into_owned();
        state.handle(
            Command::LoadSystemPath {
                path: elf.to_string_lossy().into_owned(),
                disk_path: Some(missing_disk.clone()),
                settings: settings.clone(),
            },
            &tx,
        );
        let events: Vec<Event> = rx.try_iter().collect();
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Error(m) if m.contains("cannot read") && m.contains(&missing_disk)
            )),
            "missing disk must report cannot read: {events:?}"
        );
        assert_eq!(blk_state(&mut state), (4, 2048));

        // Missing ELF on a fresh state: nothing loaded, no spec.
        let mut fresh = ThreadState::new(Arc::new(AtomicBool::new(false)));
        let missing_elf = dir.join("nope.elf").to_string_lossy().into_owned();
        fresh.handle(
            Command::LoadSystemPath {
                path: missing_elf.clone(),
                disk_path: None,
                settings,
            },
            &tx,
        );
        let events: Vec<Event> = rx.try_iter().collect();
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Error(m) if m.contains("cannot read") && m.contains(&missing_elf)
            )),
            "missing ELF must report cannot read: {events:?}"
        );
        assert!(fresh.loaded.is_none());
        assert!(fresh.last_load.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// RAM size of the loaded system-mode guest, if any.
    fn loaded_ram_size(state: &ThreadState) -> Option<u64> {
        match state.loaded.as_ref() {
            Some(Loaded::System(emu)) => Some(emu.ram_size),
            _ => None,
        }
    }

    #[test]
    fn load_settings_size_the_machine() {
        // Stage 1: the load command carries the complete machine
        // definition from the config — RAM, harts, engine, net
        // and sound all land on the built emulator.
        let (tx, _rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        let settings = MachineSettings {
            ram_size: 512 * 1024 * 1024,
            harts: 4,
            engine: Engine::Jit,
            net_backend: rv_devices::NetBackend::Loopback,
            net_mac: [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc],
            sound_backend: rv_devices::SoundBackend::Wav("/tmp/stage1.wav".to_string()),
        };
        state.do_load(
            LoadSpec::System {
                bytes: demo_hello_bytes(),
                disk: None,
                settings,
            },
            &tx,
        );
        assert_eq!(loaded_ram_size(&state), Some(512 * 1024 * 1024));
        let Loaded::System(emu) = state.loaded.as_mut().expect("guest must be loaded") else {
            panic!("expected a system-mode guest");
        };
        assert_eq!(emu.hart_count(), 4, "hart count from settings");
        assert!(emu.is_jit(), "engine from settings");
        assert_eq!(emu.net_mac(), [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        let (net_backend, sound_backend) = emu.cpu.bus.inner().with_devices(|d| {
            (
                d.virtio[3].net.as_ref().map(|n| n.backend),
                d.virtio[5].snd.as_ref().map(|s| s.backend.clone()),
            )
        });
        assert_eq!(net_backend, Some(rv_devices::NetBackend::Loopback));
        assert_eq!(
            sound_backend,
            Some(rv_devices::SoundBackend::Wav("/tmp/stage1.wav".to_string()))
        );
    }

    #[test]
    fn status_snapshot_carries_hart_satp_and_devices() {
        // The status bar reads hart/harts/satp/device state from
        // the snapshot; all of it is real device-model state.
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        // Nothing loaded: unloaded snapshot, no devices.
        state.send_status(&tx);
        let ev = rx.try_recv().expect("status event");
        let Event::Status(s) = ev else {
            panic!("expected Status, got {ev:?}");
        };
        assert!(!s.loaded);
        assert_eq!(s.devices, DeviceState::default());
        // System guest with a disk: fixed platform attached,
        // blk present because a disk image is on the slot.
        state.do_load(system_spec(demo_hello_bytes(), Some(vec![0u8; 2048])), &tx);
        while rx.try_recv().is_ok() {}
        state.send_status(&tx);
        let ev = rx.try_recv().expect("status event");
        let Event::Status(s) = ev else {
            panic!("expected Status, got {ev:?}");
        };
        assert!(s.loaded);
        assert_eq!(s.hart, 0);
        assert_eq!(s.harts, 1);
        assert_eq!(
            s.devices,
            DeviceState {
                uart: true,
                gpu: true,
                net: true,
                blk: true,
                kbd: true,
                snd: true,
                console: true,
            }
        );
        // Without a disk the blk indicator is off; the rest of
        // the fixed platform is still attached.
        state.do_load(system_spec(demo_hello_bytes(), None), &tx);
        while rx.try_recv().is_ok() {}
        state.send_status(&tx);
        let ev = rx.try_recv().expect("status event");
        let Event::Status(s) = ev else {
            panic!("expected Status, got {ev:?}");
        };
        assert!(!s.devices.blk, "no disk = blk indicator off");
        assert!(s.devices.uart && s.devices.gpu && s.devices.net);
        assert!(s.devices.kbd && s.devices.snd && s.devices.console);
    }

    #[test]
    fn set_engine_switches_live_and_survives_reset() {
        // The toolbar Engine dropdown is live on a loaded
        // system guest — set_engine lands between chunks,
        // guest state carries over, and the stored load spec
        // keeps the engine across Reset. All three engines
        // (Interpreter / JIT / JIT + diff) switch this way.
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        state.do_load(system_spec(demo_hello_bytes(), None), &tx);
        while rx.try_recv().is_ok() {}
        let engine_of = |state: &mut ThreadState| match state.loaded.as_mut() {
            Some(Loaded::System(emu)) => Engine::from_system(emu.engine()),
            _ => panic!("expected a system-mode guest"),
        };
        assert_eq!(
            engine_of(&mut state),
            Engine::Interpreter,
            "default settings: interpreter"
        );

        // Switch to JIT live; the status reply carries it.
        state.handle(
            Command::SetEngine {
                engine: Engine::Jit,
            },
            &tx,
        );
        assert_eq!(engine_of(&mut state), Engine::Jit, "live switch to JIT");
        let ev = rx.try_recv().expect("status reply");
        let Event::Status(s) = ev else {
            panic!("expected Status, got {ev:?}");
        };
        assert_eq!(s.engine, Engine::Jit, "status reports the engine");

        // The guest still runs to completion under the JIT
        // (interpreter fallback covers what it cannot compile).
        let mut finished = false;
        for _ in 0..200 {
            if state.run_some(1_000_000, &tx) {
                finished = true;
                break;
            }
        }
        assert!(finished, "demo hello finishes after live JIT switch");
        while rx.try_recv().is_ok() {}

        // Reset reloads from the stored spec: engine kept.
        state.handle(Command::Reset, &tx);
        assert_eq!(engine_of(&mut state), Engine::Jit, "Reset keeps engine");
        while rx.try_recv().is_ok() {}

        // Load a pure-integer loop guest (demo hello's blocks
        // all fall back, so it would check nothing), switch
        // to JIT + diff live and run: agreement, with a
        // checked count in status on a native-backend host.
        state.handle(Command::Stop, &tx);
        while rx.try_recv().is_ok() {}
        let mut words = vec![
            testelf::addi(5, 0, 50),
            testelf::addi(6, 0, 0),
            testelf::addi(6, 6, 1),
            0x0063_83b3, // add x7, x7, x6
            0xfe53_1ce3, // bne x6, x5, -8
        ];
        words.extend(halt_words(0));
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let elf = testelf::build_elf(
            0x8000_0000 + testelf::header_size(1),
            &[testelf::SegmentSpec {
                vaddr: 0x8000_0000,
                flags: 7,
                memsz: testelf::header_size(1) + code.len() as u64,
                data: code,
            }],
        );
        state.do_load(system_spec(elf, None), &tx);
        while rx.try_recv().is_ok() {}
        state.handle(
            Command::SetEngine {
                engine: Engine::JitDiff,
            },
            &tx,
        );
        assert_eq!(engine_of(&mut state), Engine::JitDiff);
        while rx.try_recv().is_ok() {}
        let mut finished = false;
        for _ in 0..200 {
            if state.run_some(1_000_000, &tx) {
                finished = true;
                break;
            }
        }
        assert!(finished, "integer loop finishes under JIT + diff");
        while rx.try_recv().is_ok() {}
        state.send_status(&tx);
        let ev = rx.try_recv().expect("status after diff run");
        let Event::Status(s) = ev else {
            panic!("expected Status, got {ev:?}");
        };
        assert_eq!(s.engine, Engine::JitDiff);
        assert!(
            s.jit_diff_divergence.is_none(),
            "{:?}",
            s.jit_diff_divergence
        );
        if rv_core::jit_backend_available() {
            assert!(
                s.jit_diff_checked > 100,
                "checked={} pc={:#x} instret={:?} loaded={}",
                s.jit_diff_checked,
                s.pc,
                s.hart_instret,
                s.loaded
            );
        } else {
            assert_eq!(s.jit_diff_checked, 0);
        }

        // And back to the interpreter, live again.
        state.handle(
            Command::SetEngine {
                engine: Engine::Interpreter,
            },
            &tx,
        );
        assert_eq!(
            engine_of(&mut state),
            Engine::Interpreter,
            "live switch back to interpreter"
        );
        while rx.try_recv().is_ok() {}

        // Nothing loaded: a safe no-op that still replies.
        state.handle(Command::Stop, &tx);
        while rx.try_recv().is_ok() {}
        state.handle(
            Command::SetEngine {
                engine: Engine::JitDiff,
            },
            &tx,
        );
        let ev = rx.try_recv().expect("status reply with nothing loaded");
        let Event::Status(s) = ev else {
            panic!("expected Status, got {ev:?}");
        };
        assert!(!s.loaded && s.engine == Engine::Interpreter);
        assert_eq!(s.jit_diff_checked, 0);
        assert!(s.jit_diff_divergence.is_none());
    }

    #[test]
    fn status_snapshot_carries_per_hart_instret() {
        // Stage 6 Performance: total throughput and per-hart
        // shares come from per-hart retired counters in the
        // status event.
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        let settings = MachineSettings {
            harts: 4,
            ..MachineSettings::default()
        };
        state.do_load(
            LoadSpec::System {
                bytes: demo_hello_bytes(),
                disk: None,
                settings,
            },
            &tx,
        );
        while rx.try_recv().is_ok() {}
        state.run_some(100_000, &tx);
        while rx.try_recv().is_ok() {}
        state.send_status(&tx);
        let ev = rx.try_recv().expect("status event");
        let Event::Status(s) = ev else {
            panic!("expected Status, got {ev:?}");
        };
        assert_eq!(s.harts, 4);
        assert_eq!(s.hart_instret.len(), 4, "one counter per hart");
        assert_eq!(
            s.hart_instret[0],
            s.total_instret() - s.hart_instret[1..].iter().sum::<u64>()
        );
        assert!(
            s.total_instret() >= s.hart_instret[0],
            "total is at least hart 0"
        );
    }

    #[test]
    fn set_ram_size_reloads_loaded_system_program() {
        // A loaded system-mode guest is reloaded with the new
        // size (a running guest restarts, like Reset): the thread
        // reports a fresh Loaded event and the new guest has the
        // new RAM size. The stored spec keeps the size, so a
        // later Reset reloads at the new size too.
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        state.do_load(system_spec(demo_hello_bytes(), None), &tx);
        assert_eq!(loaded_ram_size(&state), Some(128 * 1024 * 1024));
        // Drain the first load's events so only the reload's
        // Loaded event is visible below.
        while rx.try_recv().is_ok() {}
        state.handle(Command::SetRamSize(512 * 1024 * 1024), &tx);
        let mut reloaded = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(
                ev,
                Event::Loaded {
                    mode: EmuMode::System,
                    ..
                }
            ) {
                reloaded = true;
            }
        }
        assert!(reloaded, "SetRamSize must reload the loaded program");
        assert_eq!(loaded_ram_size(&state), Some(512 * 1024 * 1024));
        // Reset keeps the slider's size (the spec was updated).
        state.handle(Command::Reset, &tx);
        assert_eq!(loaded_ram_size(&state), Some(512 * 1024 * 1024));
    }

    #[test]
    fn set_ram_size_without_load_does_not_reload() {
        // Nothing loaded: no reload happens now. The machine
        // config owns the size and the next load command carries
        // it (stage 1: RAM moved from thread state into the
        // config), so the thread remembers nothing.
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new(Arc::new(AtomicBool::new(false)));
        state.handle(Command::SetRamSize(1024 * 1024 * 1024), &tx);
        assert!(
            !matches!(rx.try_recv(), Ok(Event::Loaded { .. })),
            "no load must happen with nothing loaded"
        );
        assert!(state.loaded.is_none());
        // The next load's settings decide the size.
        let settings = MachineSettings {
            ram_size: 1024 * 1024 * 1024,
            ..Default::default()
        };
        state.do_load(
            LoadSpec::System {
                bytes: demo_hello_bytes(),
                disk: None,
                settings,
            },
            &tx,
        );
        assert_eq!(loaded_ram_size(&state), Some(1024 * 1024 * 1024));
    }

    // ---- Stage 4 debug machinery (headless) ----

    /// Synthetic bare-metal guest:
    ///   entry+0x00  auipc a0, 1           ; a0 = entry+0x1000
    ///   entry+0x04  addi a1, zero, 42
    ///   entry+0x08  sd   a1, 0(a0)        ; known store
    ///   entry+0x0c  addi a1, a1, 1        ; stop target
    ///   entry+0x10  jal  zero, 0          ; spin
    fn synthetic_guest() -> (Vec<u8>, u64) {
        let base = 0x8000_0000u64;
        let entry = base + testelf::header_size(1);
        let code: Vec<u8> = [
            testelf::auipc(testelf::A0, 1),
            testelf::addi(testelf::A1, 0, 42),
            testelf::sd(testelf::A1, testelf::A0, 0),
            testelf::addi(testelf::A1, testelf::A1, 1),
            testelf::jal(0, 0),
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        let elf = testelf::build_elf(
            entry,
            &[testelf::SegmentSpec {
                vaddr: base,
                flags: 7,
                data: code,
                memsz: 0x2000,
            }],
        );
        (elf, entry)
    }

    fn load_synthetic(tx: &Sender<Command>, rx: &Receiver<Event>) -> u64 {
        let (elf, entry) = synthetic_guest();
        // Small RAM: the savevm test writes the whole guest
        // memory, and 128 MiB in a debug build is slow.
        tx.send(Command::LoadSystem {
            bytes: elf,
            disk: None,
            settings: MachineSettings {
                ram_size: 16 * 1024 * 1024,
                ..Default::default()
            },
        })
        .unwrap();
        let loaded = collect_until(rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. } | Event::Error(_))
        });
        assert!(
            loaded.iter().any(|e| matches!(e, Event::Loaded { .. })),
            "synthetic guest must load: {loaded:?}"
        );
        entry
    }

    fn wait_debug_stop(rx: &Receiver<Event>) -> DebugStop {
        let events = collect_until(rx, Duration::from_secs(10), |e| {
            matches!(
                e,
                Event::DebugStopped(_) | Event::Finished { .. } | Event::Error(_)
            )
        });
        events
            .iter()
            .find_map(|e| match e {
                Event::DebugStopped(stop) => Some(stop.clone()),
                _ => None,
            })
            .unwrap_or_else(|| {
                let kinds: Vec<&str> = events
                    .iter()
                    .map(|e| match e {
                        Event::Finished { .. } => "Finished",
                        Event::Error(_) => "Error",
                        Event::Frame(_) => "Frame",
                        _ => "other",
                    })
                    .collect();
                panic!("expected a debug stop, got {kinds:?}")
            })
    }

    #[test]
    fn breakpoint_stops_at_exact_pc_then_resumes_past_it() {
        let (tx, rx) = spawn_emulator();
        let entry = load_synthetic(&tx, &rx);
        let target = entry + 0xc;
        tx.send(Command::DebugArm {
            breakpoints: vec![BreakpointCfg {
                id: 7,
                addr: target,
                enabled: true,
                hits: 0,
            }],
            watchpoints: Vec::new(),
        })
        .unwrap();
        tx.send(Command::Run).unwrap();
        assert_eq!(
            wait_debug_stop(&rx),
            DebugStop::Breakpoint {
                id: 7,
                addr: target,
                hart: 0
            }
        );
        // Snapshot at the stop: a1 still 42 (the addi has not
        // run), disassembly marks the target, memory holds the
        // stored 42.
        tx.send(Command::DebugSnapshot(SnapshotRequest {
            hart: 0,
            disasm_anchor: None,
            mem_addr: entry + 0x1000,
            mem_physical: false,
        }))
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::DebugSnapshot(_))
        });
        let snap = events
            .iter()
            .find_map(|e| match e {
                Event::DebugSnapshot(s) => Some(s.clone()),
                _ => None,
            })
            .expect("debug snapshot");
        let sel = snap.selected.expect("selected hart");
        assert_eq!(sel.pc, target);
        assert_eq!(sel.regs[11], 42, "a1 before the stopped addi");
        assert!(
            snap.disasm
                .iter()
                .any(|l| l.addr == target && l.text.contains("addi")),
            "disassembly must show the stopped instruction: {:?}",
            snap.disasm
        );
        let mem = snap.memory.expect("memory window");
        assert_eq!(mem.bytes[0], Some(42));
        assert_eq!(mem.bytes[1], Some(0));
        // Run again: steps over the breakpoint, spins in the
        // jal loop, no second stop.
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_millis(400), |e| {
            matches!(e, Event::DebugStopped(_))
        });
        assert!(
            !events.iter().any(|e| matches!(e, Event::DebugStopped(_))),
            "breakpoint must not re-fire on resume: {events:?}"
        );
        tx.send(Command::Pause).unwrap();
    }

    #[test]
    fn watchpoint_stops_on_known_store() {
        let (tx, rx) = spawn_emulator();
        let entry = load_synthetic(&tx, &rx);
        tx.send(Command::DebugArm {
            breakpoints: Vec::new(),
            watchpoints: vec![WatchpointCfg {
                id: 3,
                addr: entry + 0x1000,
                kind: rv_core::WatchpointKind::Write,
                len: 8,
                enabled: true,
                hits: 0,
            }],
        })
        .unwrap();
        tx.send(Command::Run).unwrap();
        assert_eq!(
            wait_debug_stop(&rx),
            DebugStop::Watchpoint {
                id: 3,
                addr: entry + 0x1000,
                kind: rv_core::WatchpointKind::Write,
                hart: 0,
                pc: entry + 0xc,
            },
            "stop pc is the instruction after the store"
        );
    }

    #[test]
    fn run_until_stops_at_target_pc() {
        let (tx, rx) = spawn_emulator();
        let entry = load_synthetic(&tx, &rx);
        tx.send(Command::DebugRunUntil(entry + 0xc)).unwrap();
        assert_eq!(
            wait_debug_stop(&rx),
            DebugStop::RunUntil {
                addr: entry + 0xc,
                hart: 0
            }
        );
    }

    #[test]
    fn monitor_commands_produce_real_output() {
        let (tx, rx) = spawn_emulator();
        let entry = load_synthetic(&tx, &rx);
        let ask = |text: &str| -> Vec<String> {
            tx.send(Command::Monitor {
                hart: 0,
                text: text.to_string(),
            })
            .unwrap();
            let events = collect_until(&rx, Duration::from_secs(5), |e| {
                matches!(e, Event::MonitorOutput(_))
            });
            events
                .iter()
                .find_map(|e| match e {
                    Event::MonitorOutput(lines) => Some(lines.clone()),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("no monitor output for {text:?}: {events:?}"))
        };
        let help = ask("help").join("\n");
        assert!(help.contains("phys") && help.contains("savevm"), "{help}");
        let regs = ask("info registers").join("\n");
        assert!(regs.contains("a1") && regs.contains("pc"), "{regs}");
        let phys = ask(&format!("phys {entry:#x} 4")).join("\n");
        // auipc a0, 1 encoding, little-endian bytes.
        let lui = testelf::auipc(testelf::A0, 1).to_le_bytes();
        assert!(
            phys.contains(&format!("{:02x}", lui[0])),
            "phys must dump the real bytes: {phys}"
        );
        assert!(ask("satp").join("\n").contains("satp"));
        assert!(
            ask(&format!("pte {entry:#x}")).join("\n").contains("pte")
                || ask("info").join("\n").contains("hart")
        );
        let err = ask("frobnicate").join("\n");
        assert!(err.starts_with("error:"), "{err}");
        let err = ask("savevm boot-ok").join("\n");
        assert!(err.starts_with("error:"), "thread refuses savevm: {err}");
    }

    #[test]
    fn attach_gdb_host_detach_returns_control() {
        use std::io::{Read, Write};
        let (tx, rx, detach) = spawn_emulator_with_detach();
        let entry = load_synthetic(&tx, &rx);
        tx.send(Command::AttachGdb { port: 0 }).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::GdbListening { .. } | Event::Error(_))
        });
        let port = events
            .iter()
            .find_map(|e| match e {
                Event::GdbListening { port } => Some(*port),
                _ => None,
            })
            .unwrap_or_else(|| panic!("stub must listen: {events:?}"));
        assert_ne!(port, 0);
        let mut client =
            std::net::TcpStream::connect(("127.0.0.1", port)).expect("connect to stub");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::GdbAttached { .. })
        });
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::GdbAttached { .. })),
            "attach event: {events:?}"
        );
        // '?' packet: why did it stop. Expect a T/S reply.
        client.write_all(b"$?#3f").unwrap();
        let mut buf = [0u8; 256];
        let n = client.read(&mut buf).expect("stub reply");
        let reply = String::from_utf8_lossy(&buf[..n]).to_string();
        assert!(
            reply.contains('T') || reply.contains('S'),
            "stop reply expected: {reply:?}"
        );
        // Host detach: flag + command, exactly as the shell does.
        detach.store(true, Ordering::SeqCst);
        tx.send(Command::DetachGdb).unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::GdbDetached { .. })
        });
        let reason = events
            .iter()
            .find_map(|e| match e {
                Event::GdbDetached { reason } => Some(reason.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("detach event: {events:?}"));
        assert!(reason.contains("GUI"), "{reason}");
        drop(client);
        // GUI control is back: run-until works.
        tx.send(Command::DebugRunUntil(entry + 0xc)).unwrap();
        assert_eq!(
            wait_debug_stop(&rx),
            DebugStop::RunUntil {
                addr: entry + 0xc,
                hart: 0
            }
        );
    }

    #[test]
    fn save_snapshot_command_writes_a_file() {
        let (tx, rx) = spawn_emulator();
        load_synthetic(&tx, &rx);
        let path = std::env::temp_dir().join(format!(
            "rv64-emu-gui-savevm-test-{}.snap",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        tx.send(Command::SaveCheckpoint {
            path: path.display().to_string(),
        })
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::CheckpointSaved(_))
                || matches!(e, Event::CheckpointSaveFailed { .. })
        });
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::CheckpointSaved(_))),
            "save must narrate ({} events)",
            events.len()
        );
        let meta = std::fs::metadata(&path).expect("snapshot file exists");
        assert!(meta.len() > 0);
        let _ = std::fs::remove_file(&path);
    }
    fn debug_snapshot_at(
        tx: &Sender<Command>,
        rx: &Receiver<Event>,
        mem_addr: u64,
    ) -> DebugSnapshot {
        tx.send(Command::DebugSnapshot(SnapshotRequest {
            hart: 0,
            disasm_anchor: None,
            mem_addr,
            mem_physical: false,
        }))
        .unwrap();
        let events = collect_until(rx, Duration::from_secs(5), |e| {
            matches!(e, Event::DebugSnapshot(_))
        });
        events
            .iter()
            .find_map(|e| match e {
                Event::DebugSnapshot(s) => Some((**s).clone()),
                _ => None,
            })
            .expect("debug snapshot")
    }

    #[test]
    fn checkpoint_round_trip_rewinds_guest_and_rearms_breakpoints() {
        let (tx, rx) = spawn_emulator();
        let entry = load_synthetic(&tx, &rx);
        // Run to the addi: a1=42 stored, pc at entry+0xc.
        tx.send(Command::DebugRunUntil(entry + 0xc)).unwrap();
        assert_eq!(
            wait_debug_stop(&rx),
            DebugStop::RunUntil {
                addr: entry + 0xc,
                hart: 0
            }
        );
        let path = std::env::temp_dir().join(format!(
            "rv64-emu-gui-checkpoint-roundtrip-{}.snap",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        tx.send(Command::SaveCheckpoint {
            path: path.display().to_string(),
        })
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::CheckpointSaved(_))
                || matches!(e, Event::CheckpointSaveFailed { .. })
        });
        let saved = events
            .iter()
            .find_map(|e| match e {
                Event::CheckpointSaved(info) => Some((**info).clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("checkpoint must save: {events:?}"));
        assert_eq!(saved.ram_size, 16 * 1024 * 1024);
        assert_eq!(saved.harts, 1);
        assert!(!saved.resumed, "paused guest stays paused");
        // Run on: a1 becomes 43, pc spins at entry+0x10.
        tx.send(Command::Run).unwrap();
        std::thread::sleep(Duration::from_millis(150));
        tx.send(Command::Pause).unwrap();
        let snap = debug_snapshot_at(&tx, &rx, entry + 0x1000);
        let sel = snap.selected.expect("selected hart");
        assert_eq!(sel.pc, entry + 0x10);
        assert_eq!(sel.regs[11], 43, "a1 ran on past the checkpoint");
        // Arm a breakpoint on the spin loop, then restore:
        // breakpoints persist and re-arm on the rewound guest.
        tx.send(Command::DebugArm {
            breakpoints: vec![BreakpointCfg {
                id: 9,
                addr: entry + 0x10,
                enabled: true,
                hits: 0,
            }],
            watchpoints: Vec::new(),
        })
        .unwrap();
        tx.send(Command::RestoreCheckpoint {
            path: path.display().to_string(),
            disk_path: None,
            settings: MachineSettings {
                ram_size: 16 * 1024 * 1024,
                ..Default::default()
            },
            mode: CheckpointMode::System,
        })
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::CheckpointRestored(_))
                || matches!(e, Event::CheckpointRestoreFailed { .. })
        });
        let restored = events
            .iter()
            .find_map(|e| match e {
                Event::CheckpointRestored(info) => Some((**info).clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("checkpoint must restore: {events:?}"));
        assert_eq!(restored.entry, entry + 0xc, "pc rewound");
        assert_eq!(restored.steps_at_save, saved.steps_at_save);
        let snap = debug_snapshot_at(&tx, &rx, entry + 0x1000);
        let sel = snap.selected.expect("selected hart");
        assert_eq!(sel.pc, entry + 0xc);
        assert_eq!(sel.regs[11], 42, "a1 rewound");
        assert_eq!(
            snap.memory.expect("memory window").bytes[0],
            Some(42),
            "stored value rewound"
        );
        // The armed breakpoint fires on the restored timeline.
        tx.send(Command::Run).unwrap();
        assert_eq!(
            wait_debug_stop(&rx),
            DebugStop::Breakpoint {
                id: 9,
                addr: entry + 0x10,
                hart: 0
            }
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn corrupt_or_mismatched_restore_leaves_running_guest_untouched() {
        let (tx, rx) = spawn_emulator();
        let entry = load_synthetic(&tx, &rx);
        tx.send(Command::DebugRunUntil(entry + 0xc)).unwrap();
        let _ = wait_debug_stop(&rx);
        let dir = std::env::temp_dir().join(format!(
            "rv64-emu-gui-checkpoint-corrupt-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.snap");
        // Save while running: pause -> save -> resume.
        tx.send(Command::Run).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        tx.send(Command::SaveCheckpoint {
            path: good.display().to_string(),
        })
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::CheckpointSaved(_))
                || matches!(e, Event::CheckpointSaveFailed { .. })
        });
        let saved = events
            .iter()
            .find_map(|e| match e {
                Event::CheckpointSaved(info) => Some((**info).clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("running save must succeed: {events:?}"));
        assert!(saved.resumed, "running guest resumed after save");
        // Corrupt copy: flip a payload byte (checksum catches
        // it) and a truncated copy.
        let mut bytes = std::fs::read(&good).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xff;
        let corrupt = dir.join("corrupt.snap");
        std::fs::write(&corrupt, &bytes).unwrap();
        let truncated = dir.join("truncated.snap");
        std::fs::write(&truncated, &bytes[..64]).unwrap();
        for (path, settings, needle) in [
            (
                corrupt.clone(),
                MachineSettings {
                    ram_size: 16 * 1024 * 1024,
                    ..Default::default()
                },
                "checkpoint",
            ),
            (
                truncated.clone(),
                MachineSettings {
                    ram_size: 16 * 1024 * 1024,
                    ..Default::default()
                },
                "checkpoint",
            ),
            (
                good.clone(),
                MachineSettings {
                    ram_size: 32 * 1024 * 1024,
                    ..Default::default()
                },
                "RAM size",
            ),
        ] {
            // Guest is running (spin loop, a1=43); a refused
            // restore must leave it running and untouched.
            tx.send(Command::RestoreCheckpoint {
                path: path.display().to_string(),
                disk_path: None,
                settings,
                mode: CheckpointMode::System,
            })
            .unwrap();
            let events = collect_until(&rx, Duration::from_secs(10), |e| {
                matches!(e, Event::CheckpointRestoreFailed { .. })
                    || matches!(e, Event::CheckpointRestored(_))
            });
            let (message, resumed) = events
                .iter()
                .find_map(|e| match e {
                    Event::CheckpointRestoreFailed { message, resumed } => {
                        Some((message.clone(), *resumed))
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("restore must refuse: {events:?}"));
            assert!(message.contains(needle), "{message}");
            assert!(resumed, "running guest resumed after refusal");
        }
        tx.send(Command::Pause).unwrap();
        let snap = debug_snapshot_at(&tx, &rx, entry + 0x1000);
        let sel = snap.selected.expect("selected hart");
        assert_eq!(sel.pc, entry + 0x10, "guest never rewound");
        assert_eq!(sel.regs[11], 43, "guest state untouched");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage 7 synthetic power guest: M-mode setup drops to
    /// S-mode (mideleg + PMP grant, like a firmware handoff),
    /// then `s_body` runs in S-mode so its ECALLs reach the
    /// SBI layer. `resume_body` is placed after the S body;
    /// the suspend body points resume_addr at it.
    fn power_guest_elf(s_body: &[u32], resume_body: &[u32]) -> Vec<u8> {
        use testelf::{addi, auipc, csrrw, lui, A0, A1, A2, A6, A7, T0, T1};
        let base = 0x8000_0000u64;
        let entry = base + testelf::header_size(1);
        // M setup is 13 words; S entry follows it.
        let s_off = 13 * 4;
        let mut words: Vec<u32> = vec![
            auipc(T0, 0),
            addi(T0, T0, s_off),
            csrrw(0, 0x341, T0), // mepc
            addi(T0, 0, 2047),
            addi(T0, T0, 1), // mstatus.MPP = S (0x800)
            csrrw(0, 0x300, T0),
            addi(T0, 0, 0x222), // mideleg SSIP/STIP/SEIP
            csrrw(0, 0x303, T0),
            addi(T0, 0, -1),
            csrrw(0, 0x3b0, T0), // pmpaddr0 = all
            addi(T0, 0, 0x1f),   // pmpcfg0 NAPOT RWX
            csrrw(0, 0x3a0, T0),
            0x3020_0073, // mret
        ];
        assert_eq!(words.len() * 4, s_off as usize);
        words.extend_from_slice(s_body);
        words.extend_from_slice(resume_body);
        let _ = (lui, A0, A1, A2, A6, A7, T1);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        testelf::build_elf(
            entry,
            &[testelf::SegmentSpec {
                vaddr: base,
                flags: 7,
                data: code,
                memsz: 0x4000,
            }],
        )
    }

    fn halt_words(code: i32) -> Vec<u32> {
        use testelf::{addi, lui, A0, A1};
        vec![
            lui(A0, 0xe),
            addi(A0, A0, -0x153), // a0 = 0xdead
            addi(A1, 0, code),
            0x0010_0073, // ebreak
        ]
    }

    /// S body: arm mtimecmp far away, SBI SUSP suspend-to-RAM
    /// resuming at the resume body, halt(3) if it returns.
    /// Resume body: UART 'W', halt(0).
    fn suspend_guest_elf() -> Vec<u8> {
        use testelf::{addi, auipc, lui, s_type, A0, A1, A2, A6, A7, T0, T1};
        // Resume body offset from the auipc below: count the
        // words between it and the resume body.
        let mut s_body: Vec<u32> = vec![
            lui(T1, 0x2004), // t1 = CLINT mtimecmp hart 0
            addi(T0, 0, -1),
            testelf::sd(T0, T1, 0), // far-future deadline
        ];
        s_body.extend(testelf::li32(A7, 0x5355_5350)); // SUSP
        s_body.push(addi(A6, 0, 0)); // fid 0
        s_body.push(addi(A0, 0, 0)); // sleep_type 0 = suspend to RAM
        let auipc_at = s_body.len();
        s_body.push(auipc(A1, 0));
        s_body.push(addi(A1, A1, 0)); // patched below
        s_body.push(addi(A2, 0, 0x77)); // opaque
        s_body.push(testelf::ecall());
        s_body.extend(halt_words(3));
        let resume_at = s_body.len();
        let delta = ((resume_at - auipc_at) * 4) as i32;
        s_body[auipc_at + 1] = addi(A1, A1, delta);
        let mut resume: Vec<u32> = vec![
            lui(T0, 0x10000), // UART
            addi(T1, 0, b'W' as i32),
            s_type(0, T1, T0, 0, 0x23), // sb t1, 0(t0)
        ];
        resume.extend(halt_words(0));
        power_guest_elf(&s_body, &resume)
    }

    /// S body: SBI SRST with the given reset type, halt(3)
    /// if it ever returns.
    fn srst_guest_elf(reset_type: i32) -> Vec<u8> {
        use testelf::{addi, A0, A1, A6, A7};
        let mut s_body: Vec<u32> = testelf::li32(A7, 0x5352_5354); // SRST
        s_body.push(addi(A6, 0, 0));
        s_body.push(addi(A0, 0, reset_type));
        s_body.push(addi(A1, 0, 0)); // reason: no reason
        s_body.push(testelf::ecall());
        s_body.extend(halt_words(3));
        power_guest_elf(&s_body, &[])
    }

    fn load_power_guest(tx: &Sender<Command>, rx: &Receiver<Event>, elf: Vec<u8>) {
        tx.send(Command::LoadSystem {
            bytes: elf,
            disk: None,
            settings: MachineSettings {
                ram_size: 16 * 1024 * 1024,
                ..Default::default()
            },
        })
        .unwrap();
        let loaded = collect_until(rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. } | Event::Error(_))
        });
        assert!(
            loaded.iter().any(|e| matches!(e, Event::Loaded { .. })),
            "power guest must load: {loaded:?}"
        );
    }

    #[test]
    fn suspend_guest_sleeps_wakes_and_halts() {
        let (tx, rx) = spawn_emulator();
        load_power_guest(&tx, &rx, suspend_guest_elf());
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(
                e,
                Event::Sleeping | Event::Finished { .. } | Event::Error(_)
            )
        });
        assert!(
            events.iter().any(|e| matches!(e, Event::Sleeping)),
            "guest must suspend: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Status(s) if s.sleeping && !s.running)),
            "status must report sleeping: {events:?}"
        );
        // Stepping a sleeping guest is refused, not faked.
        tx.send(Command::Step).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Error(_))
        });
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Error(m) if m.contains("sleeping")
            )),
            "step while sleeping must refuse: {events:?}"
        );
        // Wake resumes where it left off: 'W' then halt(0).
        tx.send(Command::Wake).unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::Finished { .. })
        });
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Woke { source } if source.contains("host")
            )),
            "wake source must narrate: {events:?}"
        );
        assert!(has_finished_with_code(&events, 0), "{events:?}");
        assert!(output_text(&events).contains(&b'W'), "{events:?}");
    }

    #[test]
    fn poweroff_guest_lands_powered_off_and_run_refused() {
        let (tx, rx) = spawn_emulator();
        load_power_guest(&tx, &rx, srst_guest_elf(0));
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::PoweredOff | Event::Finished { .. })
        });
        assert!(
            events.iter().any(|e| matches!(e, Event::PoweredOff)),
            "SRST shutdown must land powered-off: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Status(s) if s.powered_off && s.loaded)),
            "powered-off guest stays loaded/inspectable: {events:?}"
        );
        // Run must not resume past the shutdown.
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Error(_))
        });
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Error(m) if m.contains("powered itself off")
            )),
            "{events:?}"
        );
    }

    #[test]
    fn reboot_guest_reports_rebooted() {
        let (tx, rx) = spawn_emulator();
        load_power_guest(&tx, &rx, srst_guest_elf(1));
        tx.send(Command::Run).unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::Rebooted { .. } | Event::Finished { .. })
        });
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Rebooted {
                    cold: true,
                    was_running: true
                }
            )),
            "SRST cold reboot must report: {events:?}"
        );
    }

    #[test]
    fn console_input_queues_and_power_key_notes() {
        let (tx, rx) = spawn_emulator();
        tx.send(system_cmd(demo_hello_bytes(), None)).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| {
            matches!(e, Event::Loaded { .. })
        });
        // No console driver in the demo guest: input queues
        // in the device, no error, no fake consumption.
        tx.send(Command::ConsoleInput(b"hi\n".to_vec())).unwrap();
        tx.send(Command::PowerKey(PowerKeyKind::Sleep)).unwrap();
        let events = collect_until(&rx, Duration::from_secs(5), |e| matches!(e, Event::Note(_)));
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Note(m) if m.contains("sleep key sent")
            )),
            "power key must narrate the honest request: {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, Event::Error(_))),
            "{events:?}"
        );
    }

    #[test]
    fn checkpoint_of_sleeping_guest_restores_sleeping() {
        let (tx, rx) = spawn_emulator();
        load_power_guest(&tx, &rx, suspend_guest_elf());
        tx.send(Command::Run).unwrap();
        collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::Sleeping)
        });
        let dir =
            std::env::temp_dir().join(format!("rv64-emu-gui-sleep-ckpt-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("sleeping.snap");
        tx.send(Command::SaveCheckpoint {
            path: path.display().to_string(),
        })
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(
                e,
                Event::CheckpointSaved(_) | Event::CheckpointSaveFailed { .. }
            )
        });
        let info = events
            .iter()
            .find_map(|e| match e {
                Event::CheckpointSaved(info) => Some(info.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("sleeping checkpoint must save: {events:?}"));
        assert!(info.sleeping, "save info must say sleeping");
        assert!(!info.resumed, "sleeping guest is not resumed by saving");
        tx.send(Command::Stop).unwrap();
        collect_until(&rx, Duration::from_secs(5), |e| matches!(e, Event::Stopped));
        tx.send(Command::RestoreCheckpoint {
            path: path.display().to_string(),
            disk_path: None,
            settings: MachineSettings {
                ram_size: 16 * 1024 * 1024,
                ..Default::default()
            },
            mode: CheckpointMode::System,
        })
        .unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(
                e,
                Event::CheckpointRestored(_) | Event::CheckpointRestoreFailed { .. }
            )
        });
        let info = events
            .iter()
            .find_map(|e| match e {
                Event::CheckpointRestored(info) => Some(info.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("sleeping checkpoint must restore: {events:?}"));
        assert!(
            info.sleeping,
            "restore must land sleeping, never silently awake"
        );
        // And it wakes and finishes from the checkpoint.
        tx.send(Command::Wake).unwrap();
        let events = collect_until(&rx, Duration::from_secs(10), |e| {
            matches!(e, Event::Finished { .. })
        });
        assert!(has_finished_with_code(&events, 0), "{events:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
