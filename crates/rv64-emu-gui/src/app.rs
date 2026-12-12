//! libcosmic app shell for the RV64 emulator GUI.
//!
//! Stage 1 of the Risky GUI rebuild (spec:
//! `risky-gui-mockup.html` in the emulator goal folder): the
//! window is a machine manager now.
//!
//! * Title bar: `risky — <machine> (<state>)`, the detachable
//!   pane tabs in the center (Display, Serial / UART, Emulator
//!   Log, Debug — Console joins in stage 7), and a mode pill
//!   (privilege · paging) at the end.
//! * Toolbar: one Run/Pause toggle whose label and color follow
//!   the machine state, Step, Reset, Stop, speed + budget +
//!   Apply (the fields do nothing until Apply; Speed 0 is
//!   unpaced — unchanged semantics).
//! * Left rail: the machine list with live states and
//!   `+ New machine`. One machine instance runs at a time;
//!   switching is refused while a guest is loaded (Stop first)
//!   so a running guest is never silently killed.
//! * Main area: the Hardware device tree (stage 3; Snapshots
//!   and Performance tabs append in stages 5–6) sharing the
//!   panel area with the title-bar panes.
//! * Status bar: state, real MIPS from instret deltas, hart /
//!   mode / satp, device indicators showing real attached
//!   state, and the note line.
//!
//! Machines persist as JSON under the XDG config dir
//! ([`crate::machine`]); every config field is honored at load
//! by the emulator thread. Stop unloads the guest and keeps the
//! configuration — Run boots it fresh. Picking a file fills the
//! field and loads staged halted; picking a disk or releasing
//! the RAM slider reloads a loaded system-mode guest, exactly
//! as before the rebuild.
//!
//! The emulator runs on a background thread
//! ([`crate::emu_thread`]); this UI polls its event channel on
//! a 50 ms timer subscription. Panes are self-contained
//! modules ([`crate::panes`]).
//!
//! Stage 2: the four title-bar panes detach into their own
//! windows and dock back, keeping all state (the pane structs
//! never move — only which window renders them). Tear off by
//! dragging a tab down out of the tab bar, double-clicking
//! it, or its ↗ pop-out button; dock back with the detached
//! window's "⇥ Dock back" button, double-clicking its header
//! strip, or closing the window (close = dock, a pane is
//! never lost). Dragging a detached window back onto the tab
//! bar is not possible on Wayland — the compositor owns
//! window moves and gives the app neither global pointer
//! positions nor window positions — so docking is the button
//! / double-click / close routes. The Display pane starts
//! detached, as its window did before stage 2; docking it
//! brings its tab back. One pane, one home, never two
//! windows for the same pane. Detached layout is session
//! state only: it is not persisted, and quitting with panes
//! detached cannot corrupt the machine configs (they are
//! saved on every mutation, homes never enter the file).
//!
//! The GUI cannot run in the sandbox (no display / Wayland
//! compositor); verification there is build / test / clippy /
//! fmt plus the headless tests. Joel's on-box run is the
//! verdict on everything visual.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use cosmic::app::{ApplicationExt, Core, Task};
use cosmic::iced::widget::scrollable::{snap_to, RelativeOffset};
use cosmic::iced::{event, keyboard, mouse, window, Length, Point};
use cosmic::widget::{self, Id as WidgetId};
use cosmic::{Application, Element};

use crate::emu_thread::{spawn_emulator_with_detach, Command, EmuMode, Event, StatusSnapshot};
use crate::host_ram;
use crate::machine::{
    self, Engine, LoadKind, Machine, MachineConfig, MachineState, NetBackendCfg, SoundBackendCfg,
};
use crate::panes::{self, PaneHomes, PaneId};
use crate::panes::{
    debug::DebugPane, display::DisplayPane, hardware::HardwarePane, log::LogPane,
    serial::SerialPane,
};
use crate::theme;

/// Messages the UI handles.
#[derive(Debug, Clone)]
pub enum Message {
    /// Timer tick: drain the emulator event channel.
    Poll,
    /// A raw iced event with its window: keyboard for
    /// virtio-input (ignored events only, so text fields keep
    /// their keys) and mouse moves/releases for tab drag
    /// tracking. Boxed: the event type is far larger than the
    /// other variants.
    IcedEvent(window::Id, Box<cosmic::iced::Event>),
    /// The one Run/Pause toggle: Pause while running, Run
    /// (resume or fresh boot) otherwise.
    RunPauseToggle,
    Step,
    /// Boot the active machine's config fresh, staged halted.
    Reset,
    /// Halt and unload the guest; the configuration persists.
    Stop,
    SpeedChanged(String),
    BudgetChanged(String),
    ApplySpeedBudget,
    /// Select a machine in the rail (refused while a guest is
    /// loaded — see `select_machine`).
    SelectMachine(usize),
    /// Open the new-machine dialog.
    NewMachine,
    /// Switch the visible pane (either tab strip).
    SelectView(PaneId),
    // Dialogs (new machine / rename / delete confirm).
    DialogNameChanged(String),
    DialogKindSelected(LoadKind),
    DialogConfirm,
    DialogCancel,
    // Pane messages.
    Display(crate::panes::display::Message),
    Serial(crate::panes::serial::Message),
    Log(crate::panes::log::Message),
    Debug(crate::panes::debug::Message),
    Hardware(crate::panes::hardware::Message),
    // File dialogs (Browse pickers). Picked = fill the config
    // field and load; cancelled = change nothing; failed = note.
    ElfFilePicked(Option<String>),
    ElfDialogFailed(String),
    KernelFilePicked(Option<String>),
    KernelDialogFailed(String),
    InitrdFilePicked(Option<String>),
    InitrdDialogFailed(String),
    DiskFilePicked(Option<String>),
    DiskDialogFailed(String),
    /// Tear a title-bar pane off into its own window (↗
    /// button, double-click, or drag down out of the tab bar).
    DetachPane(PaneId),
    /// Dock a detached pane back into the tab bar (Dock back
    /// button or double-click on the detached header strip).
    DockPane(PaneId),
    /// A press on a title-bar tab: select it and arm the
    /// drag-to-detach tracking.
    TabPressed(PaneId),
    /// A double-press on a title-bar tab: detach it.
    TabDoublePressed(PaneId),
    /// Pointer entered/left a title-bar tab (hover styling).
    TabHover(PaneId, bool),
    /// A detached pane window finished opening; set its title.
    PaneWindowOpened(PaneId, window::Id),
    /// A window closed. Closing a detached pane window docks
    /// the pane back — a pane is never lost.
    PaneWindowClosed(window::Id),
}

/// How far down (logical px from the press) a tab drag must
/// travel to tear the pane off. The header bar is ~40 px
/// tall, so this is "clearly out of the tab bar", matching
/// the mockup's drag-down gesture; sideways drags along the
/// bar never detach.
const TAB_DRAG_DETACH_DY: f32 = 40.0;

/// A tab press being tracked for drag-to-detach. `press_y`
/// is the main-window cursor y at the press, when known and
/// inside the header bar; otherwise the first move anchors
/// it, so a stale cursor position can never tear a tab off
/// by itself.
#[derive(Debug, Clone, Copy)]
struct TabDrag {
    pane: PaneId,
    press_y: Option<f32>,
}

/// Which dialog is open, if any.
#[derive(Debug, Clone)]
enum DialogState {
    NewMachine {
        name: String,
        kind: LoadKind,
        error: Option<String>,
    },
    Rename {
        name: String,
        error: Option<String>,
    },
    DeleteConfirm,
}

/// Real MIPS from instret deltas between status snapshots,
/// exponentially smoothed (status arrives ~20×/s while running
/// and raw deltas are noisy).
#[derive(Debug)]
struct MipsTracker {
    last_instret: u64,
    last_at: Instant,
    mips: f64,
    primed: bool,
}

impl MipsTracker {
    fn new() -> Self {
        Self {
            last_instret: 0,
            last_at: Instant::now(),
            mips: 0.0,
            primed: false,
        }
    }

    fn reset(&mut self) {
        self.primed = false;
        self.mips = 0.0;
    }

    fn on_status(&mut self, instret: u64, running: bool) {
        let now = Instant::now();
        if running && self.primed && instret >= self.last_instret {
            let dt = now.duration_since(self.last_at).as_secs_f64();
            if dt > 0.0 {
                let instant = (instret - self.last_instret) as f64 / dt / 1.0e6;
                self.mips = if self.mips == 0.0 {
                    instant
                } else {
                    self.mips * 0.7 + instant * 0.3
                };
            }
        }
        if !running || (self.primed && instret < self.last_instret) {
            // Paused, or the counter went backwards (fresh
            // load): no live rate to show.
            self.mips = 0.0;
        }
        self.last_instret = instret;
        self.last_at = now;
        self.primed = true;
    }

    fn label(&self, running: bool) -> String {
        if running && self.mips > 0.0 {
            format!("{:.1} MIPS", self.mips)
        } else {
            "— MIPS".to_string()
        }
    }
}

/// The Run/Pause toggle's label for a machine state (mockup:
/// Pause while running, Run when paused, stopped or powered
/// off; Wake arrives with Sleep in stage 7).
fn run_pause_label(state: MachineState) -> &'static str {
    match state {
        MachineState::Running => "Pause",
        _ => "Run",
    }
}

/// Short privilege letter for the mode pill / status bar.
fn priv_short(privilege: &str) -> &str {
    match privilege {
        "Machine" => "M",
        "Supervisor" => "S",
        "User" => "U",
        other => other,
    }
}

/// Paging mode name from satp's MODE field.
fn paging_label(satp: u64) -> String {
    match satp >> 60 {
        0 => "Bare".to_string(),
        8 => "Sv39".to_string(),
        9 => "Sv48".to_string(),
        10 => "Sv57".to_string(),
        mode => format!("mode {mode}"),
    }
}

/// The embedded demo hello ELF (bare-metal, system mode), stored as
/// base64 text: the GitHub snapshot-push route is UTF-8 only, so the
/// binary `assets/hello.elf` itself never reaches the repo (a fresh
/// clone used to fail to compile on the missing file). Decoded at
/// runtime by `decode_base64` below; no external crates.
const DEMO_HELLO_B64: &str = include_str!("../assets/hello.elf.b64");

/// Minimal strict base64 decoder (standard alphabet, `=` padding).
/// Whitespace is ignored; anything else is an error.
fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    fn value(b: u8) -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 character '{}'", b as char)),
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err(format!("invalid base64 length {}", clean.len()));
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    let (chunks, _) = clean.as_chunks::<4>();
    for chunk in chunks {
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || chunk[..4 - pad].contains(&b'=') {
            return Err("invalid base64 padding".to_string());
        }
        let mut n: u32 = 0;
        for (i, &b) in chunk.iter().enumerate() {
            if b == b'=' {
                continue;
            }
            n |= (value(b)? as u32) << (18 - 6 * i);
        }
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Ok(out)
}

/// The demo hello ELF bytes, decoded from the embedded base64 text.
pub(crate) fn demo_hello() -> Result<Vec<u8>, String> {
    decode_base64(DEMO_HELLO_B64)
}

pub struct App {
    core: Core,
    cmd_tx: Sender<Command>,
    evt_rx: Receiver<Event>,
    machines: Vec<Machine>,
    active: usize,
    config_path: PathBuf,
    status: StatusSnapshot,
    /// Mode of the guest currently loaded in the thread, if any.
    /// May differ from the active config's kind after edits —
    /// disk/RAM reloads reproduce this kind, as before.
    loaded_mode: Option<EmuMode>,
    note: String,
    speed_text: String,
    budget_text: String,
    /// Guest RAM steps the slider offers, in MiB, capped by the
    /// host (see `host_ram`).
    ram_steps: Vec<u64>,
    /// Host total RAM in MiB, if it could be read.
    host_ram_mb: Option<u64>,
    view: PaneId,
    display: DisplayPane,
    serial: SerialPane,
    log: LogPane,
    debug: DebugPane,
    hardware: HardwarePane,
    dialog: Option<DialogState>,
    /// Run was pressed while powered off / finished: start the
    /// guest as soon as its load lands.
    pending_run: bool,
    /// Step was pressed while powered off: step once loaded.
    pending_step: bool,
    /// Run-until was pressed while powered off: arm it once
    /// the load lands (stage 4).
    pending_run_until: Option<u64>,
    /// Debug Step-hart was pressed while powered off.
    pending_debug_step: Option<usize>,
    /// GDB detach flag shared with the emulator thread: the
    /// only channel that reaches it inside the stub's serve
    /// loop (stage 4).
    gdb_detach: std::sync::Arc<std::sync::atomic::AtomicBool>,
    mips: MipsTracker,
    /// Which title-bar panes are out in their own windows
    /// (stage 2 state model; see `panes::PaneHomes`).
    homes: PaneHomes,
    /// Window id per detached pane. Invariant: a pane is in
    /// `homes.detached_panes()` exactly when it has an entry
    /// here — one pane, one window, never two.
    pane_windows: Vec<(PaneId, window::Id)>,
    /// Title-bar tab under the pointer (hover styling; the
    /// tabs are mouse areas, not buttons, so the shell
    /// tracks hover itself).
    hovered_tab: Option<PaneId>,
    /// Tab press being tracked for drag-to-detach.
    tab_drag: Option<TabDrag>,
    /// Last cursor position seen in the main window.
    main_cursor: Option<Point>,
    /// Last title pushed to the header bar (avoid churn).
    header_title: String,
    /// Machine name the detached window titles were last set
    /// for (avoid churn; rename/switch re-titles them).
    titles_machine: String,
}

impl App {
    fn send(&self, cmd: Command) {
        if let Err(e) = self.cmd_tx.send(cmd) {
            eprintln!("rv64-emu-gui: emulator thread gone: {e}");
        }
    }

    fn active_machine(&self) -> &Machine {
        &self.machines[self.active]
    }

    fn active_config(&self) -> &MachineConfig {
        &self.machines[self.active].config
    }

    fn active_state(&self) -> MachineState {
        self.machines[self.active].state
    }

    fn set_active_state(&mut self, state: MachineState) {
        self.machines[self.active].state = state;
    }

    /// Persist the machine list. Failure is logged, never fatal:
    /// the in-memory list stays authoritative for the session.
    fn persist(&mut self) {
        match machine::save_machines(&self.config_path, &self.machines, self.active) {
            Ok(()) => self
                .log
                .debug(format!("saved machines to {}", self.config_path.display())),
            Err(e) => self.log.warn(format!("cannot save machines: {e}")),
        }
    }

    /// Set the note line and mirror it into the log.
    fn note_info(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.log.info(text.clone());
        self.note = text;
    }

    fn note_warn(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.log.warn(text.clone());
        self.note = text;
    }

    fn note_error(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.log.error(text.clone());
        self.note = format!("Error: {text}");
    }
}

/// What a drained batch of events needs from the UI: scroll
/// snaps for panes that grew.
#[derive(Default)]
struct DrainEffects {
    serial_grew: bool,
    log_grew: bool,
}

impl App {
    /// Apply one drained emulator event.
    fn apply_event(&mut self, event: Event, effects: &mut DrainEffects) {
        match event {
            Event::Loaded { mode, entry } => {
                self.loaded_mode = Some(mode);
                self.set_active_state(MachineState::Paused);
                self.serial.clear_output();
                self.display.clear();
                self.mips.reset();
                let name = self.active_config().name.clone();
                self.note_info(format!(
                    "Loaded {name} ({} program), entry {entry:#x}.",
                    mode.label()
                ));
                effects.log_grew = true;
                if self.pending_run {
                    self.pending_run = false;
                    self.send(Command::Run);
                } else if let Some(addr) = self.pending_run_until.take() {
                    self.send(Command::DebugRunUntil(addr));
                } else if let Some(hart) = self.pending_debug_step.take() {
                    self.send(Command::DebugStep { hart });
                    self.request_debug_snapshot();
                } else if self.pending_step {
                    self.pending_step = false;
                    self.send(Command::Step);
                    self.request_debug_snapshot();
                } else {
                    self.request_debug_snapshot();
                }
            }
            Event::Status(s) => {
                let was_running = self.status.running;
                self.mips.on_status(s.instret, s.running);
                if s.loaded && self.active_state() != MachineState::Finished {
                    self.set_active_state(if s.running {
                        MachineState::Running
                    } else {
                        MachineState::Paused
                    });
                }
                let now_running = s.running;
                self.status = *s;
                if was_running && !now_running {
                    // Just paused (toggle, budget, fault): the
                    // Debug panes refresh to the stopped state.
                    self.request_debug_snapshot();
                }
            }
            Event::Output(bytes) => {
                if self.serial.push_output(&bytes) {
                    effects.serial_grew = true;
                }
            }
            Event::Frame(frame) => {
                self.display.set_frame(frame);
            }
            Event::Error(msg) => {
                self.pending_run = false;
                self.pending_step = false;
                self.pending_run_until = None;
                self.pending_debug_step = None;
                self.note_error(msg);
                effects.log_grew = true;
            }
            Event::Note(msg) => {
                self.note_info(msg);
                effects.log_grew = true;
            }
            Event::Finished { code, reason } => {
                self.pending_run = false;
                self.pending_step = false;
                self.pending_run_until = None;
                self.pending_debug_step = None;
                self.set_active_state(MachineState::Finished);
                let text = match code {
                    Some(c) => format!("Finished: {reason} (exit {c})"),
                    None => format!("Finished: {reason}"),
                };
                // Faults and traps are errors; clean exits info.
                if reason.starts_with("failed") || reason.starts_with("trapped") {
                    self.log.error(text.clone());
                    self.note = text;
                } else {
                    self.note_info(text);
                }
                effects.log_grew = true;
                self.request_debug_snapshot();
            }
            Event::Stopped => {
                // The thread's reply to Command::Stop. It arrives
                // after any output already queued, so clearing here
                // wipes stale output that was in flight when Stop
                // was pressed. The note and the config are NOT
                // touched: stop() already set the note, and the
                // configuration persists by design.
                self.loaded_mode = None;
                self.status = StatusSnapshot::unloaded();
                self.serial.clear();
                self.display.clear();
                self.mips.reset();
                if self.active_state().is_loaded() {
                    self.set_active_state(MachineState::PoweredOff);
                }
                self.request_debug_snapshot();
            }
            Event::DebugStopped(stop) => {
                self.set_active_state(MachineState::Paused);
                self.debug.note_stop(&stop);
                self.note_info(stop.describe());
                effects.log_grew = true;
                self.request_debug_snapshot();
            }
            Event::DebugSnapshot(snap) => {
                if self.debug.on_snapshot(*snap)
                    == Some(crate::panes::debug::Action::RequestSnapshot)
                {
                    self.request_debug_snapshot();
                }
            }
            Event::MonitorOutput(lines) => {
                for line in lines {
                    if line.starts_with("error:") {
                        self.log.error(line);
                    } else {
                        self.log.info(line);
                    }
                }
                effects.log_grew = true;
            }
            Event::GdbListening { port } => {
                self.debug
                    .set_gdb_state(crate::panes::debug::GdbUiState::Listening(port));
                self.note_info(format!(
                    "GDB stub listening on 127.0.0.1:{port} — connect with: gdb-multiarch -ex 'target remote :{port}'"
                ));
                effects.log_grew = true;
            }
            Event::GdbAttached { port } => {
                self.debug
                    .set_gdb_state(crate::panes::debug::GdbUiState::Attached(port));
                self.note_info(format!(
                    "GDB client attached on :{port} — the stub has execution; detach from the Debug pane or the client."
                ));
                effects.log_grew = true;
            }
            Event::GdbDetached { reason } => {
                self.debug
                    .set_gdb_state(crate::panes::debug::GdbUiState::Off);
                self.note_info(reason);
                effects.log_grew = true;
                self.request_debug_snapshot();
            }
        }
    }

    /// Ask the thread for a Debug pane snapshot (queued FIFO,
    /// so it captures after any command already sent).
    fn request_debug_snapshot(&self) {
        self.send(Command::DebugSnapshot(self.debug.snapshot_request()));
    }

    /// Drain the emulator event channel.
    fn drain_events(&mut self) -> DrainEffects {
        let mut effects = DrainEffects::default();
        while let Ok(event) = self.evt_rx.try_recv() {
            self.apply_event(event, &mut effects);
        }
        effects
    }

    /// Load the active machine's config, staged halted.
    /// `kind_override` reloads the loaded guest's kind (disk
    /// pick after a kind edit), exactly as the old shell did.
    /// Returns true when a load command was sent; file and
    /// settings errors note + log and send nothing.
    fn load_active(&mut self, kind_override: Option<LoadKind>) -> bool {
        let cfg = self.active_config().clone();
        let kind = kind_override.unwrap_or(cfg.kind);
        let read = |path: &str| -> Result<Vec<u8>, String> {
            std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))
        };
        // Disk image for system-mode guests: read once here,
        // attached at load time by the thread — the CLI `--disk`
        // path. Empty field = no disk. User mode has no bus.
        let disk = match kind {
            LoadKind::System | LoadKind::Kernel if !cfg.disk_path.trim().is_empty() => {
                match read(cfg.disk_path.trim()) {
                    Ok(b) => Some(b),
                    Err(e) => {
                        self.note_error(e);
                        return false;
                    }
                }
            }
            _ => None,
        };
        let settings = match cfg.settings() {
            Ok(s) => s,
            Err(e) => {
                self.note_error(e);
                return false;
            }
        };
        match kind {
            LoadKind::User => match read(cfg.elf_path.trim()) {
                Ok(bytes) => {
                    let name = cfg.elf_path.trim().to_string();
                    self.send(Command::LoadUser {
                        bytes,
                        argv: vec![name],
                    });
                    true
                }
                Err(e) => {
                    self.note_error(e);
                    false
                }
            },
            LoadKind::System => match read(cfg.elf_path.trim()) {
                Ok(bytes) => {
                    self.send(Command::LoadSystem {
                        bytes,
                        disk,
                        settings,
                    });
                    true
                }
                Err(e) => {
                    self.note_error(e);
                    false
                }
            },
            LoadKind::Kernel => {
                let kernel = match read(cfg.kernel_path.trim()) {
                    Ok(b) => b,
                    Err(e) => {
                        self.note_error(e);
                        return false;
                    }
                };
                let initrd = if cfg.initrd_path.trim().is_empty() {
                    None
                } else {
                    match read(cfg.initrd_path.trim()) {
                        Ok(b) => Some(b),
                        Err(e) => {
                            self.note_error(e);
                            return false;
                        }
                    }
                };
                self.send(Command::LoadKernel {
                    kernel,
                    initrd,
                    bootargs: cfg.bootargs.clone(),
                    disk,
                    settings,
                });
                true
            }
        }
    }

    /// Apply a disk path chosen in the Browse dialog: fill the
    /// config field and persist. When a system-mode program is
    /// already loaded, reload it with the disk attached: the
    /// disk only takes effect at load time, and picking the
    /// kernel first and the disk second used to leave the loaded
    /// guest with no disk at all — Linux then failed every read
    /// with EIO and panicked at mount_root, RustOS reported
    /// Disk(OutOfRange) — silently, because the note only said
    /// the disk "attaches when the program is loaded". The
    /// kernel/ELF pickers already load immediately; the disk
    /// picker does the same when there is a program to reload
    /// (a running guest restarts, like Reset). With nothing
    /// loaded — or a user-mode program, which has no bus — it
    /// still just fills the field.
    fn apply_disk_path(&mut self, path: String) {
        self.machines[self.active].config.disk_path = path.clone();
        self.persist();
        match self.loaded_mode {
            Some(EmuMode::System) | Some(EmuMode::Kernel) => {
                // Reload the same kind of program that is loaded,
                // even if the config kind was switched since.
                let kind = match self.loaded_mode {
                    Some(EmuMode::System) => LoadKind::System,
                    _ => LoadKind::Kernel,
                };
                self.note_info(format!(
                    "Disk set: {path} — reloading program with the disk attached."
                ));
                self.load_active(Some(kind));
            }
            _ => {
                self.note_info(format!(
                    "Disk set: {path} — attaches when the program is loaded (boot-time only)."
                ));
            }
        }
    }

    /// Apply a kernel path chosen in the Browse dialog: fill the
    /// field, select the kernel kind, and load exactly as if
    /// the path had been typed and Enter pressed.
    fn apply_kernel_path(&mut self, path: String) {
        self.machines[self.active].config.kind = LoadKind::Kernel;
        self.machines[self.active].config.kernel_path = path;
        self.persist();
        self.load_active(None);
    }

    /// Apply an ELF path chosen in the Browse dialog: fill the
    /// field and load. The load kind (user vs bare-metal) is
    /// whatever the config currently selects; the picker never
    /// switches modes.
    fn apply_elf_path(&mut self, path: String) {
        self.machines[self.active].config.elf_path = path;
        self.persist();
        self.load_active(None);
    }

    /// Apply an initrd path chosen in the Browse dialog: fill
    /// the field and load, like the other pickers.
    fn apply_initrd_path(&mut self, path: String) {
        self.machines[self.active].config.initrd_path = path;
        self.persist();
        self.load_active(None);
    }

    /// Load the embedded demo hello into the active machine's
    /// slot, staged, with the machine's settings. Replaces any
    /// loaded guest, as the old Load demo hello button did; the
    /// config itself is untouched.
    fn load_demo_hello(&mut self) {
        let settings = match self.active_config().settings() {
            Ok(s) => s,
            Err(e) => {
                self.note_error(e);
                return;
            }
        };
        match demo_hello() {
            Ok(bytes) => {
                let name = self.active_config().name.clone();
                if self.active_state().is_loaded() {
                    self.log
                        .warn(format!("demo hello replaces the loaded guest in {name}"));
                }
                self.send(Command::LoadSystem {
                    bytes,
                    disk: None,
                    settings,
                });
                self.note_info(format!("Loading demo hello into {name} (staged)."));
            }
            Err(e) => self.note_error(format!("demo hello is corrupt: {e}")),
        }
    }

    /// The Run/Pause toggle. Running → Pause (emulator freeze,
    /// guest unaware). Paused → Run (resume). Powered off or
    /// finished → load the config and run it (fresh boot).
    fn run_pause_toggle(&mut self) {
        let name = self.active_config().name.clone();
        match self.active_state() {
            MachineState::Running => {
                self.send(Command::Pause);
                self.note_info(format!("Paused {name}."));
            }
            MachineState::Paused => {
                self.send(Command::Run);
                self.note_info(format!("Running {name}."));
            }
            MachineState::PoweredOff | MachineState::Finished => {
                if self.load_active(None) {
                    self.pending_run = true;
                    self.note_info(format!("Booting {name}…"));
                }
            }
        }
    }

    fn step(&mut self) {
        match self.active_state() {
            MachineState::Paused | MachineState::Running => {
                self.send(Command::Step);
            }
            MachineState::PoweredOff => {
                if self.load_active(None) {
                    self.pending_step = true;
                }
            }
            MachineState::Finished => {
                self.note_warn("Guest finished — Reset or Run to boot fresh before stepping.");
            }
        }
    }

    /// Reset: boot the active machine's config fresh, staged
    /// halted. (The old shell's Reset reloaded the last load
    /// spec from thread memory; with machines, Reset means the
    /// machine as configured now — fresh files, current
    /// settings.)
    fn reset(&mut self) {
        let name = self.active_config().name.clone();
        if self.load_active(None) {
            self.note_info(format!("Reset {name} — loaded fresh, staged."));
        }
    }

    /// Stop: halt and unload the guest. The configuration
    /// persists in the list and on disk; Run boots it fresh.
    /// Safe with nothing loaded and safe twice.
    fn stop(&mut self) {
        let name = self.active_config().name.clone();
        self.send(Command::Stop);
        self.loaded_mode = None;
        self.status = StatusSnapshot::unloaded();
        self.serial.clear();
        self.display.clear();
        self.display.disarm_keyboard();
        self.pending_run = false;
        self.pending_step = false;
        self.mips.reset();
        self.set_active_state(MachineState::PoweredOff);
        self.note_info(format!(
            "Stopped {name}. Configuration kept — Run boots it fresh."
        ));
    }

    /// Select a machine in the rail. Refused while a guest is
    /// loaded (running, paused, or finished-but-inspectable):
    /// one machine instance runs at a time in stage 1, and a
    /// guest is never silently killed to switch. Stop first.
    fn select_machine(&mut self, index: usize) {
        if index == self.active || index >= self.machines.len() {
            return;
        }
        if self.active_state().is_loaded() {
            let current = self.active_config().name.clone();
            self.note_warn(format!(
                "Stop {current} before switching machines — one machine runs at a time."
            ));
            return;
        }
        self.active = index;
        self.persist();
        self.serial.clear();
        self.display.clear();
        self.hardware.reset_transient();
        self.status = StatusSnapshot::unloaded();
        self.loaded_mode = None;
        self.mips.reset();
        let (bps, wps) = self.debug.armed_count();
        if bps + wps > 0 {
            self.log.warn(format!(
                "{bps} breakpoint(s) and {wps} watchpoint(s) stay armed across the machine switch"
            ));
        }
        let machine = self.active_machine();
        self.note_info(format!(
            "Selected {} ({}).",
            machine.config.name,
            machine.state.label()
        ));
    }

    /// Create a machine from the dialog. It becomes active when
    /// switching is allowed; while a guest is loaded it is
    /// created but not selected (same rule as the rail).
    fn create_machine(&mut self, name: String, kind: LoadKind) {
        let name = name.trim().to_string();
        self.machines
            .push(Machine::new(MachineConfig::new(name.clone(), kind)));
        let index = self.machines.len() - 1;
        if self.active_state().is_loaded() {
            self.persist();
            self.note_info(format!(
                "Created {name}. Stop {} to switch to it.",
                self.active_config().name
            ));
        } else {
            self.active = index;
            self.persist();
            self.hardware.reset_transient();
            self.view = PaneId::Hardware;
            self.note_info(format!("Created {name} — set it up in Hardware, then Run."));
        }
        self.log
            .info(format!("machine created: {name} ({})", kind.label()));
    }

    fn rename_active(&mut self, name: String) {
        let name = name.trim().to_string();
        let old = self.active_config().name.clone();
        self.machines[self.active].config.name = name.clone();
        self.persist();
        self.note_info(format!("Renamed {old} to {name}."));
    }

    /// Delete the active machine (dialog already confirmed;
    /// the refusals happen before the dialog opens).
    fn delete_active(&mut self) {
        let removed = self.machines.remove(self.active);
        if self.active >= self.machines.len() {
            self.active = self.machines.len() - 1;
        }
        self.persist();
        self.serial.clear();
        self.display.clear();
        self.hardware.reset_transient();
        self.status = StatusSnapshot::unloaded();
        self.loaded_mode = None;
        self.mips.reset();
        self.note_info(format!("Deleted machine {}.", removed.config.name));
    }

    /// Why the active machine cannot be deleted right now, if
    /// it cannot: the last machine stays, and a loaded guest's
    /// machine stays until Stop.
    fn delete_refusal(&self) -> Option<String> {
        if self.machines.len() == 1 {
            return Some("The last machine cannot be deleted.".to_string());
        }
        if self.active_state().is_loaded() {
            return Some(format!(
                "Stop {} before deleting it.",
                self.active_config().name
            ));
        }
        None
    }

    /// Keep the header-bar title in sync: `risky — <machine>
    /// (<state>)`, as the mockup draws it.
    fn sync_header_title(&mut self) {
        let title = format!(
            "risky — {} ({})",
            self.active_config().name,
            self.active_state().label()
        );
        if title != self.header_title {
            self.header_title = title.clone();
            self.set_header_title(title);
        }
    }

    /// Settings for a detached pane window: a real
    /// server-decorated window (KWin draws the frame on
    /// Plasma/Wayland, so it moves, resizes and closes like
    /// QEMU's GTK display window), resizable. Sizes follow
    /// the mockup's floating windows; the Display keeps its
    /// 1024×768 guest-frame size from before stage 2.
    /// `exit_on_close_request` stays true (the default):
    /// closing it closes only that window, never the app —
    /// and the close docks the pane back.
    fn pane_window_settings(pane: PaneId) -> window::Settings {
        let (size, min_size) = match pane {
            PaneId::Display => ((1024.0, 768.0), (320.0, 240.0)),
            PaneId::Debug => ((900.0, 560.0), (480.0, 300.0)),
            _ => ((720.0, 520.0), (400.0, 280.0)),
        };
        window::Settings {
            size: cosmic::iced::Size::new(size.0, size.1),
            min_size: Some(cosmic::iced::Size::new(min_size.0, min_size.1)),
            ..Default::default()
        }
    }

    /// The detached window id for a pane, if it is out.
    fn window_for(&self, pane: PaneId) -> Option<window::Id> {
        self.pane_windows
            .iter()
            .find(|(id, _)| *id == pane)
            .map(|(_, window)| *window)
    }

    /// The pane a detached window belongs to, if any.
    fn pane_for_window(&self, window: window::Id) -> Option<PaneId> {
        self.pane_windows
            .iter()
            .find(|(_, id)| *id == window)
            .map(|(pane, _)| *pane)
    }

    /// Detached window title: machine + pane, so a window on
    /// another monitor still says what it belongs to. Follows
    /// the active machine, like the pane contents do.
    fn pane_window_title(&self, pane: PaneId) -> String {
        format!("risky — {} · {}", self.active_config().name, pane.label())
    }

    /// The pane the main area actually shows: `view`, unless
    /// that pane is detached (its window is its home), in
    /// which case the fallback docked pane. Detach/dock keep
    /// `view` valid; this is the belt-and-braces guard that
    /// a detached pane is never also rendered in the main
    /// window (one pane, one home).
    fn effective_view(&self) -> PaneId {
        if self.homes.is_detached(self.view) {
            self.homes.fallback_view()
        } else {
            self.view
        }
    }

    /// Tear a title-bar pane off into its own window, keeping
    /// all its state (the pane struct does not move; only
    /// the rendering window changes, so serial scrollback,
    /// log contents/filter, registers and the display frame
    /// all survive, and guest output keeps flowing into the
    /// detached window). Already detached: focus the
    /// existing window instead of opening a second one.
    fn detach_pane(&mut self, pane: PaneId) -> Task<Message> {
        if !self.homes.detach(pane) {
            return match self.window_for(pane) {
                Some(id) => window::gain_focus(id),
                None => Task::none(),
            };
        }
        let (id, spawn) = window::open(Self::pane_window_settings(pane));
        self.pane_windows.push((pane, id));
        if pane == PaneId::Debug {
            self.request_debug_snapshot();
        }
        debug_assert_eq!(
            self.homes.detached_panes().len(),
            self.pane_windows.len(),
            "one window per detached pane"
        );
        if pane == PaneId::Display {
            // Focus is moving to a new window; host keys must
            // not keep flowing to the guest unnoticed.
            self.display.disarm_keyboard();
        }
        if self.view == pane {
            self.view = self.homes.fallback_view();
        }
        self.hovered_tab = None;
        self.tab_drag = None;
        self.note_info(format!("{} detached into its own window", pane.label()));
        spawn.map(move |id| cosmic::Action::App(Message::PaneWindowOpened(pane, id)))
    }

    /// Dock a detached pane back into the tab bar and show
    /// it (mockup `dockTab`). `close_window` is true when
    /// docking from the Dock back button / header
    /// double-click (the window still exists and must be
    /// closed) and false when the window already closed
    /// (the close event is the dock). State is untouched.
    fn dock_pane(&mut self, pane: PaneId, close_window: bool) -> Task<Message> {
        if !self.homes.dock(pane) {
            return Task::none();
        }
        let window = self
            .pane_windows
            .iter()
            .position(|(id, _)| *id == pane)
            .map(|at| self.pane_windows.remove(at).1);
        if pane == PaneId::Display {
            self.display.disarm_keyboard();
        }
        self.view = pane;
        self.note_info(format!("{} docked back into the main window", pane.label()));
        match (close_window, window) {
            (true, Some(id)) => window::close(id),
            _ => Task::none(),
        }
    }

    /// A window closed. A detached pane window closing docks
    /// its pane back into the tab bar — a pane is never
    /// lost, and the emulator keeps running. Any other
    /// window (the main window included) is ignored here;
    /// quitting is libcosmic's exit-on-main-close, and the
    /// machine configs are already persisted.
    fn pane_window_closed(&mut self, window: window::Id) -> Task<Message> {
        match self.pane_for_window(window) {
            Some(pane) => self.dock_pane(pane, false),
            None => Task::none(),
        }
    }

    /// Re-title detached windows when the active machine
    /// changes (switch, rename, create, delete): they follow
    /// the active machine like their contents do.
    fn sync_window_titles(&mut self) -> Task<Message> {
        let name = self.active_config().name.clone();
        if name == self.titles_machine {
            return Task::none();
        }
        self.titles_machine = name;
        let tasks: Vec<Task<Message>> = self
            .pane_windows
            .clone()
            .into_iter()
            .map(|(pane, id)| self.set_window_title(self.pane_window_title(pane), id))
            .collect();
        Task::batch(tasks)
    }
}

/// Background style for detached pane windows: the mockup's
/// dark shell color, so they match the main window. Square,
/// borderless: detached windows are server-decorated, so a
/// rounded container would leave transparent slivers in the
/// corners. (The old shell used the theme window
/// background; with the custom Risky theme the palette color
/// is the match.)
fn display_background_style(
    _theme: &cosmic::theme::Theme,
) -> cosmic::iced::widget::container::Style {
    cosmic::iced::widget::container::Style {
        background: Some(cosmic::iced::Background::Color(theme::APP)),
        ..Default::default()
    }
}

/// A Browse file-dialog task: the native dialog via the
/// xdg-portal file chooser (KDE dialog on Plasma/Wayland),
/// async so the UI and emulator thread keep running while it
/// is open. The filter only suggests matching files; "All
/// files" is always available.
fn browse_task(
    title: &'static str,
    filter_name: &'static str,
    globs: &'static [&'static str],
    picked: fn(Option<String>) -> Message,
    failed: fn(String) -> Message,
) -> Task<Message> {
    cosmic::task::future(async move {
        use cosmic::dialog::file_chooser::{self, FileFilter};
        let mut filter = FileFilter::new(filter_name);
        for glob in globs {
            filter = filter.glob(glob);
        }
        let dialog = file_chooser::open::Dialog::new()
            .title(title)
            .filter(filter.clone())
            .filter(FileFilter::new("All files").glob("*"))
            .current_filter(filter);
        match dialog.open_file().await {
            Ok(response) => match response.url().to_file_path() {
                Ok(path) => picked(Some(path.to_string_lossy().into_owned())),
                Err(()) => failed(format!("{} is not a local file", response.url())),
            },
            Err(file_chooser::Error::Cancelled) => picked(None),
            Err(why) => failed(format!("{why}")),
        }
    })
}

impl Application for App {
    type Executor = cosmic::executor::Default;
    type Flags = ();
    type Message = Message;

    const APP_ID: &'static str = "org.rv64emu.Rv64EmuGui";

    fn core(&self) -> &Core {
        &self.core
    }

    fn core_mut(&mut self) -> &mut Core {
        &mut self.core
    }

    fn init(mut core: Core, _flags: Self::Flags) -> (Self, Task<Self::Message>) {
        core.window.show_headerbar = true;
        let config_path = machine::config_path();
        let first_run = !config_path.exists();
        let loaded = machine::load_machines(&config_path);
        let (cmd_tx, evt_rx, gdb_detach) = spawn_emulator_with_detach();
        // Guest RAM steps are capped by the host's RAM, leaving a
        // reserve for the host OS (see `host_ram`).
        let host_ram_mb = host_ram::host_total_mb();
        let ram_steps = host_ram::steps_for_host(host_ram_mb);
        // The Display pane starts detached in its own window,
        // like QEMU's separate display window and as before
        // stage 2; its tab returns when it docks. The id is
        // known as soon as `window::open` returns, so it is
        // stored right away; the task reports back when the
        // window actually opens, and the title is set then
        // (see `PaneWindowOpened`).
        let (display_id, spawn_display) = window::open(Self::pane_window_settings(PaneId::Display));
        let mut app = Self {
            core,
            cmd_tx,
            evt_rx,
            machines: loaded.machines,
            active: loaded.active,
            config_path,
            status: StatusSnapshot::unloaded(),
            loaded_mode: None,
            note: "No program loaded. Pick a machine, set it up in Hardware, then Run.".to_string(),
            speed_text: "1000000".to_string(),
            budget_text: String::new(),
            ram_steps,
            host_ram_mb,
            // First run lands on Hardware (there is a machine to
            // configure); later runs on Serial, where Linux
            // mostly lives.
            view: if first_run {
                PaneId::Hardware
            } else {
                PaneId::Serial
            },
            display: DisplayPane::new(),
            serial: SerialPane::new(),
            log: LogPane::new(),
            debug: DebugPane::new(),
            hardware: HardwarePane::new(),
            dialog: None,
            pending_run: false,
            pending_step: false,
            pending_run_until: None,
            pending_debug_step: None,
            gdb_detach,
            mips: MipsTracker::new(),
            homes: PaneHomes::startup(),
            pane_windows: vec![(PaneId::Display, display_id)],
            hovered_tab: None,
            tab_drag: None,
            main_cursor: None,
            header_title: String::new(),
            titles_machine: String::new(),
        };
        if let Some(warning) = loaded.warning {
            app.note_warn(warning);
        }
        app.log.info(format!(
            "machines loaded from {} ({} machine(s), active: {})",
            app.config_path.display(),
            app.machines.len(),
            app.active_config().name
        ));
        app.log.info(
            "Display starts in its own window — ⇥ Dock back (or closing it)              returns it to the tab bar",
        );
        app.sync_header_title();
        app.titles_machine = app.active_config().name.clone();
        (
            app,
            Task::batch(vec![
                cosmic::command::set_theme(theme::risky_theme()),
                spawn_display
                    .map(|id| cosmic::Action::App(Message::PaneWindowOpened(PaneId::Display, id))),
            ]),
        )
    }

    fn subscription(&self) -> cosmic::iced::Subscription<Self::Message> {
        cosmic::iced::Subscription::batch(vec![
            cosmic::iced::time::every(Duration::from_millis(50)).map(|_| Message::Poll),
            // Raw events with their window. Keyboard: ignored
            // events only, exactly as `event::listen` behaved,
            // so keys captured by text fields never reach the
            // virtio-input forwarding. Mouse moves and left
            // releases: any status, for tab drag-to-detach
            // tracking (a tab press is captured by the tab's
            // mouse area, and the drag must still be followed
            // once the pointer leaves the tab).
            event::listen_with(|ev, status, window| match &ev {
                cosmic::iced::Event::Keyboard(_) if status == event::Status::Ignored => {
                    Some(Message::IcedEvent(window, Box::new(ev)))
                }
                cosmic::iced::Event::Mouse(mouse::Event::CursorMoved { .. })
                | cosmic::iced::Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                    Some(Message::IcedEvent(window, Box::new(ev)))
                }
                _ => None,
            }),
            // Reports when any window closes — detached pane
            // windows included, whether the user closed them
            // from the WM or the app did. Closing one docks
            // its pane back (see `PaneWindowClosed`).
            window::close_events().map(Message::PaneWindowClosed),
        ])
    }

    fn update(&mut self, message: Self::Message) -> Task<Self::Message> {
        let task = self.update_inner(message);
        self.sync_header_title();
        let titles = self.sync_window_titles();
        Task::batch(vec![task, titles])
    }

    /// Title-bar tabs: the docked title panes, each
    /// detachable (drag down, double-click, or ↗).
    fn header_center(&self) -> Vec<Element<'_, Self::Message>> {
        vec![self.title_tab_strip()]
    }

    /// Mode pill: privilege · paging of the current hart.
    fn header_end(&self) -> Vec<Element<'_, Self::Message>> {
        let text = if self.status.loaded {
            format!(
                "{} · {}",
                priv_short(&self.status.privilege),
                paging_label(self.status.satp)
            )
        } else {
            "powered off".to_string()
        };
        vec![widget::container(
            widget::text(text)
                .size(12)
                .class(theme::text_color(theme::APP_INK)),
        )
        .class(theme::panel(theme::PANEL))
        .padding([2, 10])
        .into()]
    }

    /// Status bar: state, MIPS, hart/mode/satp, device
    /// indicators (real attached state, plain indicators —
    /// click-to-disconnect is a later stage), note line.
    fn footer(&self) -> Option<Element<'_, Self::Message>> {
        let state = self.active_state();
        let devices = self.status.devices;
        let indicator = |label: &'static str, attached: bool| -> Element<'_, Message> {
            widget::text(label)
                .size(12)
                .font(cosmic::iced::Font::MONOSPACE)
                .class(theme::text_color(if attached {
                    theme::TEAL
                } else {
                    theme::APP_MUTED
                }))
                .into()
        };
        let cpu_text = if self.status.loaded {
            format!(
                "hart {}/{} · {} · {} · satp {:#x}",
                self.status.hart,
                self.status.harts.max(1),
                priv_short(&self.status.privilege),
                paging_label(self.status.satp),
                self.status.satp
            )
        } else {
            "no guest loaded".to_string()
        };
        Some(
            widget::container(
                widget::row(vec![
                    widget::container(widget::text(""))
                        .class(theme::dot_class(theme::state_color(state)))
                        .width(Length::Fixed(8.0))
                        .height(Length::Fixed(8.0))
                        .into(),
                    widget::text(state.label()).size(13).into(),
                    widget::text(self.mips.label(state == MachineState::Running))
                        .size(13)
                        .font(cosmic::iced::Font::MONOSPACE)
                        .into(),
                    widget::text(cpu_text)
                        .size(12)
                        .font(cosmic::iced::Font::MONOSPACE)
                        .class(theme::text_color(theme::APP_MUTED))
                        .into(),
                    indicator("UART", devices.uart),
                    indicator("GPU", devices.gpu),
                    indicator("NET", devices.net),
                    indicator("BLK", devices.blk),
                    indicator("KBD", devices.kbd),
                    indicator("SND", devices.snd),
                    widget::space::horizontal().into(),
                    widget::text(self.note.clone())
                        .size(12)
                        .class(theme::text_color(theme::APP_MUTED))
                        .into(),
                ])
                .spacing(12)
                .align_y(cosmic::iced::Alignment::Center)
                .padding([6, 12]),
            )
            .class(theme::flat(theme::TITLEBAR))
            .width(Length::Fill)
            .into(),
        )
    }

    fn dialog(&self) -> Option<Element<'_, Self::Message>> {
        match &self.dialog {
            None => None,
            Some(DialogState::NewMachine { name, kind, error }) => {
                let mut controls: Vec<Element<'_, Message>> = vec![
                    widget::text_input("machine name", name.as_str())
                        .on_input(Message::DialogNameChanged)
                        .on_submit(|_| Message::DialogConfirm)
                        .into(),
                    widget::row(
                        [LoadKind::User, LoadKind::System, LoadKind::Kernel]
                            .iter()
                            .map(|&k| {
                                widget::button::text(k.short_label())
                                    .class(theme::tab_class(*kind == k))
                                    .on_press(Message::DialogKindSelected(k))
                                    .into()
                            })
                            .collect::<Vec<Element<'_, Message>>>(),
                    )
                    .spacing(6)
                    .into(),
                ];
                if let Some(error) = error {
                    controls.push(
                        widget::text(error.clone())
                            .class(theme::text_color(theme::RED))
                            .into(),
                    );
                }
                let mut dialog = widget::dialog()
                    .title("New machine")
                    .body("Name your machine and pick what it loads. Settings live in Hardware.")
                    .primary_action(
                        widget::button::text("Create machine")
                            .class(cosmic::theme::Button::Suggested)
                            .on_press(Message::DialogConfirm),
                    )
                    .secondary_action(
                        widget::button::text("Cancel").on_press(Message::DialogCancel),
                    );
                for control in controls {
                    dialog = dialog.control(control);
                }
                Some(dialog.into())
            }
            Some(DialogState::Rename { name, error }) => {
                let mut dialog = widget::dialog()
                    .title("Rename machine")
                    .body(
                        "The new name appears everywhere — machine list, window title, \
                         Hardware and logs.",
                    )
                    .control(
                        widget::text_input("machine name", name.as_str())
                            .on_input(Message::DialogNameChanged)
                            .on_submit(|_| Message::DialogConfirm),
                    )
                    .primary_action(
                        widget::button::text("Rename")
                            .class(cosmic::theme::Button::Suggested)
                            .on_press(Message::DialogConfirm),
                    )
                    .secondary_action(
                        widget::button::text("Cancel").on_press(Message::DialogCancel),
                    );
                if let Some(error) = error {
                    dialog = dialog
                        .control(widget::text(error.clone()).class(theme::text_color(theme::RED)));
                }
                Some(dialog.into())
            }
            Some(DialogState::DeleteConfirm) => Some(
                widget::dialog()
                    .title(format!("Delete {}?", self.active_config().name))
                    .body(
                        "The machine configuration is removed from the list. \
                         Disk images and kernel files on disk are not touched.",
                    )
                    .primary_action(
                        widget::button::text("Delete machine")
                            .class(cosmic::theme::Button::Destructive)
                            .on_press(Message::DialogConfirm),
                    )
                    .secondary_action(
                        widget::button::text("Cancel").on_press(Message::DialogCancel),
                    )
                    .into(),
            ),
        }
    }

    fn view(&self) -> Element<'_, Self::Message> {
        widget::column(vec![
            self.toolbar_view(),
            widget::row(vec![self.rail_view(), self.main_view()])
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
        ])
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    /// Constructs the view for a detached pane window.
    /// libcosmic calls this for every window that is not the
    /// main one; the only such windows this app opens are
    /// detached panes, so anything else gets a plain label
    /// instead of the default panic. The pane renders the
    /// same view as its tab, under a header strip with the
    /// Dock back button (mockup float-head).
    fn view_window(&self, id: window::Id) -> Element<'_, Self::Message> {
        match self.pane_for_window(id) {
            Some(pane) => widget::container(self.detached_view(pane))
                .width(Length::Fill)
                .height(Length::Fill)
                .class(cosmic::theme::Container::custom(display_background_style))
                .into(),
            None => widget::text("Unknown window").into(),
        }
    }
}

/// A tab strip rendered from its data definition (the
/// main-area strip; its panes never detach, so plain buttons
/// are right there).
fn tab_strip(tabs: &[panes::TabDef], active: PaneId) -> Element<'_, Message> {
    widget::row(
        tabs.iter()
            .map(|tab| {
                widget::button::text(tab.id.label())
                    .class(theme::tab_class(active == tab.id))
                    .on_press(Message::SelectView(tab.id))
                    .into()
            })
            .collect::<Vec<Element<'_, Message>>>(),
    )
    .spacing(2)
    .into()
}

impl App {
    fn update_inner(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Poll => {
                let effects = self.drain_events();
                let mut tasks = Vec::new();
                if effects.serial_grew {
                    tasks.push(snap_to(
                        WidgetId::new(crate::panes::serial::SCROLL_ID),
                        RelativeOffset::END.into(),
                    ));
                }
                if effects.log_grew {
                    tasks.push(snap_to(
                        WidgetId::new(crate::panes::log::SCROLL_ID),
                        RelativeOffset::END.into(),
                    ));
                }
                Task::batch(tasks)
            }
            Message::IcedEvent(window, ev) => self.iced_event(window, *ev),
            Message::RunPauseToggle => {
                self.run_pause_toggle();
                Task::none()
            }
            Message::Step => {
                self.step();
                Task::none()
            }
            Message::Reset => {
                self.reset();
                Task::none()
            }
            Message::Stop => {
                self.stop();
                Task::none()
            }
            Message::SpeedChanged(v) => {
                self.speed_text = v;
                Task::none()
            }
            Message::BudgetChanged(v) => {
                self.budget_text = v;
                Task::none()
            }
            Message::ApplySpeedBudget => {
                match self.speed_text.trim().parse::<u64>() {
                    Ok(v) => self.send(Command::SetSpeed(v)),
                    Err(_) => self.note_error("speed must be a number (0 = unpaced)"),
                }
                let budget = self.budget_text.trim();
                if budget.is_empty() {
                    self.send(Command::SetBudget(None));
                } else {
                    match budget.parse::<u64>() {
                        Ok(v) => self.send(Command::SetBudget(Some(v))),
                        Err(_) => self.note_error("budget must be a number (empty = none)"),
                    }
                }
                Task::none()
            }
            Message::SelectMachine(index) => {
                self.select_machine(index);
                Task::none()
            }
            Message::NewMachine => {
                self.dialog = Some(DialogState::NewMachine {
                    name: machine::suggested_name(&self.machines),
                    kind: LoadKind::Kernel,
                    error: None,
                });
                Task::none()
            }
            Message::SelectView(pane) => {
                if self.homes.is_detached(pane) {
                    // Selecting a detached pane focuses its
                    // window (mockup showTab bring-to-front);
                    // the main area keeps its docked pane.
                    match self.window_for(pane) {
                        Some(id) => window::gain_focus(id),
                        None => Task::none(),
                    }
                } else {
                    self.view = pane;
                    if pane == PaneId::Debug {
                        self.request_debug_snapshot();
                    }
                    Task::none()
                }
            }
            Message::DetachPane(pane) => self.detach_pane(pane),
            Message::DockPane(pane) => self.dock_pane(pane, true),
            Message::TabPressed(pane) => {
                // Select on press (browser-tab behavior) and
                // arm drag-to-detach. The press y comes from
                // the last main-window cursor position; it is
                // only trusted inside the header bar.
                self.view = pane;
                self.tab_drag = Some(TabDrag {
                    pane,
                    press_y: self.main_cursor.map(|pos| pos.y).filter(|y| *y <= 80.0),
                });
                Task::none()
            }
            Message::TabDoublePressed(pane) => self.detach_pane(pane),
            Message::TabHover(pane, entered) => {
                if entered {
                    self.hovered_tab = Some(pane);
                } else if self.hovered_tab == Some(pane) {
                    self.hovered_tab = None;
                }
                Task::none()
            }
            Message::PaneWindowOpened(pane, id) => {
                self.set_window_title(self.pane_window_title(pane), id)
            }
            Message::PaneWindowClosed(id) => self.pane_window_closed(id),
            Message::DialogNameChanged(name) => {
                match &mut self.dialog {
                    Some(DialogState::NewMachine { name: n, error, .. })
                    | Some(DialogState::Rename { name: n, error }) => {
                        *n = name;
                        *error = None;
                    }
                    _ => {}
                }
                Task::none()
            }
            Message::DialogKindSelected(kind) => {
                if let Some(DialogState::NewMachine { kind: k, .. }) = &mut self.dialog {
                    *k = kind;
                }
                Task::none()
            }
            Message::DialogConfirm => {
                match self.dialog.clone() {
                    Some(DialogState::NewMachine { name, kind, .. }) => {
                        match machine::validate_name(&self.machines, &name, None) {
                            Ok(()) => {
                                self.dialog = None;
                                self.create_machine(name, kind);
                            }
                            Err(e) => {
                                if let Some(DialogState::NewMachine { error, .. }) =
                                    &mut self.dialog
                                {
                                    *error = Some(e);
                                }
                            }
                        }
                    }
                    Some(DialogState::Rename { name, .. }) => {
                        match machine::validate_name(&self.machines, &name, Some(self.active)) {
                            Ok(()) => {
                                self.dialog = None;
                                self.rename_active(name);
                            }
                            Err(e) => {
                                if let Some(DialogState::Rename { error, .. }) = &mut self.dialog {
                                    *error = Some(e);
                                }
                            }
                        }
                    }
                    Some(DialogState::DeleteConfirm) => {
                        self.dialog = None;
                        self.delete_active();
                    }
                    None => {}
                }
                Task::none()
            }
            Message::DialogCancel => {
                self.dialog = None;
                Task::none()
            }
            Message::Display(msg) => match self.display.update(msg) {
                Some(crate::panes::display::Action::InputEvents(events)) => {
                    for event in events {
                        self.send(Command::InputEvent(event));
                    }
                    Task::none()
                }
                Some(crate::panes::display::Action::KeyboardArmed(armed)) => {
                    self.note_info(if armed {
                        "Display keyboard armed: host keys go to virtio-input."
                    } else {
                        "Display keyboard disarmed."
                    });
                    Task::none()
                }
                None => Task::none(),
            },
            Message::Serial(msg) => {
                if let Some(crate::panes::serial::Action::SendBytes(bytes)) =
                    self.serial.update(msg)
                {
                    self.send(Command::InputBytes(bytes));
                }
                Task::none()
            }
            Message::Log(msg) => {
                if let Some(crate::panes::log::Action::Monitor(text)) = self.log.update(msg) {
                    self.monitor_line(text);
                }
                Task::none()
            }
            Message::Debug(msg) => {
                self.debug_message(msg);
                Task::none()
            }
            Message::Hardware(msg) => self.hardware_message(msg),
            Message::ElfFilePicked(picked) => {
                if let Some(path) = picked {
                    self.apply_elf_path(path);
                }
                Task::none()
            }
            Message::ElfDialogFailed(why) => {
                self.note_error(format!("file dialog failed: {why}"));
                Task::none()
            }
            Message::KernelFilePicked(picked) => {
                if let Some(path) = picked {
                    self.apply_kernel_path(path);
                }
                Task::none()
            }
            Message::KernelDialogFailed(why) => {
                self.note_error(format!("file dialog failed: {why}"));
                Task::none()
            }
            Message::InitrdFilePicked(picked) => {
                if let Some(path) = picked {
                    self.apply_initrd_path(path);
                }
                Task::none()
            }
            Message::InitrdDialogFailed(why) => {
                self.note_error(format!("file dialog failed: {why}"));
                Task::none()
            }
            Message::DiskFilePicked(picked) => {
                if let Some(path) = picked {
                    self.apply_disk_path(path);
                }
                Task::none()
            }
            Message::DiskDialogFailed(why) => {
                self.note_error(format!("file dialog failed: {why}"));
                Task::none()
            }
        }
    }

    /// Raw iced events (see the subscription filter):
    /// keyboard for virtio-input, mouse for tab drag.
    fn iced_event(&mut self, window: window::Id, ev: cosmic::iced::Event) -> Task<Message> {
        match ev {
            cosmic::iced::Event::Keyboard(key_ev) => {
                // Keyboard -> virtio-input, only while armed
                // (arming is a deliberate click on the display
                // or the toggle button, so typing in text
                // fields never leaks keys into the guest; the
                // subscription only forwards ignored key
                // events, so captured field keys never land
                // here). Works from the main window and from a
                // detached Display window alike.
                if !self.display.keyboard_armed() {
                    return Task::none();
                }
                let (key, pressed) = match key_ev {
                    keyboard::Event::KeyPressed { key, .. } => (key, true),
                    keyboard::Event::KeyReleased { key, .. } => (key, false),
                    _ => return Task::none(),
                };
                if let Some(code) = DisplayPane::key_code(&key) {
                    self.send(Command::InputEvent(rv_devices::InputEvent::key(
                        code, pressed,
                    )));
                    self.send(Command::InputEvent(rv_devices::InputEvent::syn()));
                }
                Task::none()
            }
            cosmic::iced::Event::Mouse(mouse::Event::CursorMoved { position }) => {
                // Only main-window moves drive tab drag: the
                // tabs live there, and Wayland's implicit
                // pointer grab keeps delivering moves to the
                // main window while the button is held, even
                // outside the tab bar.
                let is_main = self.core.main_window_id().is_none_or(|main| main == window)
                    && self.pane_for_window(window).is_none();
                if !is_main {
                    return Task::none();
                }
                self.main_cursor = Some(position);
                if let Some(drag) = &mut self.tab_drag {
                    match drag.press_y {
                        None => drag.press_y = Some(position.y),
                        Some(press_y) if position.y - press_y > TAB_DRAG_DETACH_DY => {
                            let pane = drag.pane;
                            self.tab_drag = None;
                            return self.detach_pane(pane);
                        }
                        _ => {}
                    }
                }
                Task::none()
            }
            cosmic::iced::Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                self.tab_drag = None;
                Task::none()
            }
            _ => Task::none(),
        }
    }

    /// Debug pane actions (stage 4).
    fn debug_message(&mut self, msg: crate::panes::debug::Message) {
        use crate::panes::debug::Action;
        match self.debug.update(msg) {
            Some(Action::Arm) => {
                let (bps, wps) = self.debug.armed_count();
                self.send(Command::DebugArm {
                    breakpoints: self.debug.breakpoints().to_vec(),
                    watchpoints: self.debug.watchpoints().to_vec(),
                });
                self.log.debug(format!(
                    "debug stops armed: {bps} breakpoint(s), {wps} watchpoint(s)"
                ));
            }
            Some(Action::RunUntil(addr)) => match self.active_state() {
                MachineState::Paused | MachineState::Running => {
                    self.send(Command::DebugRunUntil(addr));
                    self.note_info(format!("Running until {addr:#x}…"));
                }
                MachineState::PoweredOff => {
                    if self.load_active(None) {
                        self.pending_run_until = Some(addr);
                        self.note_info(format!("Booting, then running until {addr:#x}…"));
                    }
                }
                MachineState::Finished => {
                    self.note_warn("Guest finished — Reset or Run to boot fresh first.");
                }
            },
            Some(Action::StepHart(hart)) => match self.active_state() {
                MachineState::Paused | MachineState::Running => {
                    self.send(Command::DebugStep { hart });
                    self.request_debug_snapshot();
                }
                MachineState::PoweredOff => {
                    if self.load_active(None) {
                        self.pending_debug_step = Some(hart);
                    }
                }
                MachineState::Finished => {
                    self.note_warn("Guest finished — Reset or Run to boot fresh before stepping.");
                }
            },
            Some(Action::RequestSnapshot) => self.request_debug_snapshot(),
            Some(Action::AttachGdb(port)) => {
                if self.active_state().is_loaded() {
                    self.send(Command::AttachGdb { port });
                } else {
                    self.note_warn("Load a system-mode guest before attaching GDB.");
                }
            }
            Some(Action::DetachGdb) => {
                // The flag reaches a connected session inside
                // the stub's serve loop; the command cancels a
                // pending listen.
                self.gdb_detach
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                self.send(Command::DetachGdb);
            }
            None => {}
        }
    }

    /// One Emulator Log monitor line (stage 4). `savevm` is
    /// routed here because it needs the machine's snapshot
    /// directory; everything else goes to the thread.
    fn monitor_line(&mut self, text: String) {
        self.log.info(format!("(risky) {text}"));
        let parts: Vec<&str> = text.split_whitespace().collect();
        if parts.first() == Some(&"savevm") {
            match parts.as_slice() {
                ["savevm", name]
                    if !name.is_empty()
                        && name
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
                        && !name.contains("..") =>
                {
                    let machine = self.active_config().name.replace(['/', '\\'], "_");
                    let dir = self
                        .config_path
                        .parent()
                        .map(|p| p.join("snapshots").join(machine))
                        .unwrap_or_else(|| PathBuf::from("snapshots"));
                    match std::fs::create_dir_all(&dir) {
                        Ok(()) => {
                            let path = dir.join(format!("{name}.snap"));
                            self.send(Command::SaveSnapshot {
                                path: path.display().to_string(),
                            });
                        }
                        Err(e) => self.note_error(format!(
                            "cannot create snapshot directory {}: {e}",
                            dir.display()
                        )),
                    }
                }
                _ => self
                    .log
                    .error("error: usage: savevm <name> (letters, digits, - _ .)"),
            }
            return;
        }
        self.send(Command::Monitor {
            hart: self.debug.hart(),
            text,
        });
    }

    /// Hardware form edits: apply to the active config and
    /// persist. Settings apply at next load, except the disk
    /// pick and RAM release reload behaviors (preserved).
    fn hardware_message(&mut self, msg: crate::panes::hardware::Message) -> Task<Message> {
        use crate::panes::hardware::Message as Hw;
        match msg {
            Hw::NodeSelected(node) => {
                self.hardware.select_node(node);
                Task::none()
            }
            Hw::KindSelected(kind) => {
                self.machines[self.active].config.kind = kind;
                self.persist();
                Task::none()
            }
            Hw::ElfPathChanged(v) => {
                self.machines[self.active].config.elf_path = v;
                self.persist();
                Task::none()
            }
            Hw::KernelPathChanged(v) => {
                self.machines[self.active].config.kernel_path = v;
                self.persist();
                Task::none()
            }
            Hw::InitrdPathChanged(v) => {
                self.machines[self.active].config.initrd_path = v;
                self.persist();
                Task::none()
            }
            Hw::DiskPathChanged(v) => {
                self.machines[self.active].config.disk_path = v;
                self.persist();
                Task::none()
            }
            Hw::BootargsChanged(v) => {
                self.machines[self.active].config.bootargs = v;
                self.persist();
                Task::none()
            }
            Hw::BrowseElf => browse_task(
                "Choose an ELF program",
                "ELF files",
                &["*.elf", "*.bin"],
                Message::ElfFilePicked,
                Message::ElfDialogFailed,
            ),
            Hw::BrowseKernel => browse_task(
                "Choose a Linux kernel",
                "Kernel files",
                &["*vmlinux*", "*.elf", "*.bin", "Image*"],
                Message::KernelFilePicked,
                Message::KernelDialogFailed,
            ),
            Hw::BrowseInitrd => browse_task(
                "Choose an initrd",
                "Initrd files",
                &["*.img", "*.gz", "*.cpio", "*.bin"],
                Message::InitrdFilePicked,
                Message::InitrdDialogFailed,
            ),
            Hw::BrowseDisk => browse_task(
                "Choose a disk image",
                "Disk images",
                &["*.img", "*.raw", "*.bin"],
                Message::DiskFilePicked,
                Message::DiskDialogFailed,
            ),
            Hw::LoadFromPaths => {
                self.load_active(None);
                Task::none()
            }
            Hw::RamSliderChanged(idx) => {
                // Dragging only moves the selection; the size is
                // applied on release, so a drag does not reload
                // the guest once per tick.
                let max = self.ram_steps.len().saturating_sub(1) as u32;
                self.hardware.set_ram_drag(Some(idx.min(max)));
                Task::none()
            }
            Hw::RamSliderReleased => {
                let index = self.hardware.ram_drag().unwrap_or_else(|| {
                    HardwarePane::ram_index_for(&self.ram_steps, self.active_config().ram_mb)
                });
                self.hardware.set_ram_drag(None);
                let Some(&mb) = self.ram_steps.get(index as usize) else {
                    return Task::none();
                };
                self.machines[self.active].config.ram_mb = mb;
                self.persist();
                self.send(Command::SetRamSize(mb * 1024 * 1024));
                match self.loaded_mode {
                    Some(EmuMode::System) | Some(EmuMode::Kernel) => {
                        self.note_info(format!(
                            "RAM size set to {} — reloading program with the new RAM size.",
                            host_ram::ram_label(mb)
                        ));
                    }
                    _ => {
                        self.note_info(format!(
                            "RAM size set to {} — applies when the program is loaded (boot-time only).",
                            host_ram::ram_label(mb)
                        ));
                    }
                }
                Task::none()
            }
            Hw::HartsChanged(harts) => {
                self.machines[self.active].config.harts = harts.clamp(1, 16);
                self.persist();
                Task::none()
            }
            Hw::EngineSelected(index) => {
                self.machines[self.active].config.engine = match index {
                    1 => Engine::Jit,
                    _ => Engine::Interpreter,
                };
                self.persist();
                Task::none()
            }
            Hw::NetBackendSelected(index) => {
                self.machines[self.active].config.net_backend = match index {
                    1 => NetBackendCfg::Loopback,
                    _ => NetBackendCfg::Gateway,
                };
                self.persist();
                Task::none()
            }
            Hw::NetMacChanged(v) => {
                // The pane validates: an invalid MAC stays a
                // draft with a visible error and is never
                // stored; the config keeps the last valid one.
                if let Some(mac) = self.hardware.mac_edit(v) {
                    self.machines[self.active].config.net_mac = mac;
                    self.persist();
                }
                Task::none()
            }
            Hw::SoundBackendSelected(index) => {
                let cfg = &mut self.machines[self.active].config;
                cfg.sound_backend = match (index, &cfg.sound_backend) {
                    (1, SoundBackendCfg::Wav(path)) => SoundBackendCfg::Wav(path.clone()),
                    (1, _) => SoundBackendCfg::Wav(String::new()),
                    _ => SoundBackendCfg::Sink,
                };
                self.persist();
                Task::none()
            }
            Hw::SoundWavPathChanged(v) => {
                self.machines[self.active].config.sound_backend = SoundBackendCfg::Wav(v);
                self.persist();
                Task::none()
            }
            Hw::RenameMachine => {
                self.dialog = Some(DialogState::Rename {
                    name: self.active_config().name.clone(),
                    error: None,
                });
                Task::none()
            }
            Hw::DeleteMachine => {
                match self.delete_refusal() {
                    Some(why) => self.note_warn(why),
                    None => self.dialog = Some(DialogState::DeleteConfirm),
                }
                Task::none()
            }
            Hw::LoadDemoHello => {
                self.load_demo_hello();
                Task::none()
            }
        }
    }

    /// The title-bar tab strip: docked title panes only (a
    /// detached pane's tab leaves the strip until it docks
    /// back). Each tab is a mouse area, not a button — a
    /// button captures the press, hiding it from drag
    /// tracking — with press-to-select, double-press and ↗
    /// to detach, and drag-down-to-detach tracked in the
    /// `IcedEvent` handler. The ↗ pop-out is a real button
    /// inside the mouse area; its press is captured by the
    /// button, so it never starts a tab drag.
    fn title_tab_strip(&self) -> Element<'_, Message> {
        let active = self.effective_view();
        widget::row(
            self.homes
                .docked_title_tabs()
                .into_iter()
                .map(|pane| {
                    let selected = active == pane;
                    let body = widget::container(
                        widget::row(vec![
                            widget::text(pane.label()).size(14).into(),
                            widget::button::text("↗")
                                .class(theme::tab_class(selected))
                                .padding([0, 4])
                                .on_press(Message::DetachPane(pane))
                                .into(),
                        ])
                        .spacing(2)
                        .align_y(cosmic::iced::Alignment::Center),
                    )
                    .class(theme::tab_container_class(
                        selected,
                        self.hovered_tab == Some(pane),
                    ))
                    .padding([4, 6]);
                    widget::mouse_area(body)
                        .on_press(Message::TabPressed(pane))
                        .on_double_press(Message::TabDoublePressed(pane))
                        .on_enter(Message::TabHover(pane, true))
                        .on_exit(Message::TabHover(pane, false))
                        .interaction(mouse::Interaction::Grab)
                        .into()
                })
                .collect::<Vec<Element<'_, Message>>>(),
        )
        .spacing(2)
        .into()
    }

    /// One pane's view, whichever home it is in. The same
    /// element renders in the main area and in a detached
    /// window; state lives in the pane structs, so nothing
    /// resets when the home changes.
    fn pane_view(&self, pane: PaneId) -> Element<'_, Message> {
        match pane {
            PaneId::Display => self.display.view(self.loaded_mode).map(Message::Display),
            PaneId::Serial => self
                .serial
                .view(self.loaded_mode == Some(EmuMode::User))
                .map(Message::Serial),
            PaneId::Log => self.log.view().map(Message::Log),
            PaneId::Debug => self
                .debug
                .view(crate::panes::debug::Ctx {
                    loaded: self.status.loaded,
                    system_mode: self.loaded_mode != Some(EmuMode::User),
                })
                .map(Message::Debug),
            PaneId::Hardware => self
                .hardware
                .view(crate::panes::hardware::Ctx {
                    config: self.active_config(),
                    state: self.active_state(),
                    ram_steps: &self.ram_steps,
                    host_ram_mb: self.host_ram_mb,
                    status: &self.status,
                })
                .map(Message::Hardware),
        }
    }

    /// A detached pane window's contents: header strip
    /// (pane label, machine, ⇥ Dock back — the mockup's
    /// float-head; double-clicking the strip also docks)
    /// over the pane itself. Closing the window docks too.
    fn detached_view(&self, pane: PaneId) -> Element<'_, Message> {
        let head = widget::mouse_area(
            widget::container(
                widget::row(vec![
                    widget::text(pane.label()).size(14).into(),
                    widget::text(format!("risky — {}", self.active_config().name))
                        .size(12)
                        .font(cosmic::iced::Font::MONOSPACE)
                        .class(theme::text_color(theme::APP_MUTED))
                        .into(),
                    widget::space::horizontal().into(),
                    widget::button::text("⇥ Dock back")
                        .class(theme::dock_class())
                        .on_press(Message::DockPane(pane))
                        .into(),
                ])
                .spacing(10)
                .align_y(cosmic::iced::Alignment::Center),
            )
            .class(theme::flat(theme::TITLEBAR))
            .padding([6, 12])
            .width(Length::Fill),
        )
        .on_double_press(Message::DockPane(pane));
        widget::column(vec![
            head.into(),
            widget::container(self.pane_view(pane))
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
        ])
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    fn toolbar_view(&self) -> Element<'_, Message> {
        let state = self.active_state();
        // While the GDB stub owns execution the run controls
        // are disabled, not silently queued (stage 4).
        let gdb_active = self.debug.gdb_state() != crate::panes::debug::GdbUiState::Off;
        let mut items: Vec<Element<'_, Message>> = Vec::new();
        let mut run_pause = widget::button::text(run_pause_label(state))
            .class(theme::run_pause_class(state == MachineState::Running));
        if !gdb_active {
            run_pause = run_pause.on_press(Message::RunPauseToggle);
        }
        items.push(run_pause.into());
        for (label, message) in [
            ("Step", Message::Step),
            ("Reset", Message::Reset),
            ("Stop", Message::Stop),
        ] {
            let mut button = widget::button::text(label);
            if !gdb_active {
                button = button.on_press(message);
            }
            items.push(button.into());
        }
        if gdb_active {
            items.push(
                widget::text("GDB stub has execution — detach in Debug")
                    .size(13)
                    .class(theme::text_color(theme::AMBER))
                    .into(),
            );
        }
        items.extend([
            widget::text("Speed (instr/s):").size(13).into(),
            widget::text_input("1000000", self.speed_text.as_str())
                .on_input(Message::SpeedChanged)
                .width(Length::Fixed(110.0))
                .into(),
            widget::text("Budget (instr):").size(13).into(),
            widget::text_input("empty = none", self.budget_text.as_str())
                .on_input(Message::BudgetChanged)
                .width(Length::Fixed(110.0))
                .into(),
            widget::button::text("Apply")
                .on_press(Message::ApplySpeedBudget)
                .into(),
        ]);
        widget::container(
            widget::row(items)
                .spacing(8)
                .align_y(cosmic::iced::Alignment::Center)
                .padding([8, 12]),
        )
        .class(theme::flat(theme::PANEL))
        .width(Length::Fill)
        .into()
    }

    fn rail_view(&self) -> Element<'_, Message> {
        let mut items: Vec<Element<'_, Message>> = Vec::new();
        for (index, machine) in self.machines.iter().enumerate() {
            let selected = index == self.active;
            let content = widget::column(vec![
                widget::row(vec![
                    widget::container(widget::text(""))
                        .class(theme::dot_class(theme::state_color(machine.state)))
                        .width(Length::Fixed(8.0))
                        .height(Length::Fixed(8.0))
                        .into(),
                    widget::text(machine.config.name.clone()).size(14).into(),
                ])
                .spacing(8)
                .align_y(cosmic::iced::Alignment::Center)
                .into(),
                widget::text(machine.config.meta_line())
                    .size(11)
                    .font(cosmic::iced::Font::MONOSPACE)
                    .class(theme::text_color(theme::APP_MUTED))
                    .into(),
                widget::text(machine.state.label())
                    .size(11)
                    .font(cosmic::iced::Font::MONOSPACE)
                    .class(theme::text_color(theme::state_color(machine.state)))
                    .into(),
            ])
            .spacing(2)
            .width(Length::Fill);
            items.push(
                widget::button::custom(content)
                    .class(theme::machine_class(selected))
                    .on_press(Message::SelectMachine(index))
                    .width(Length::Fill)
                    .into(),
            );
        }
        widget::container(
            widget::column(vec![
                widget::text("MACHINES")
                    .size(11)
                    .class(theme::text_color(theme::APP_MUTED))
                    .into(),
                widget::scrollable(widget::column(items).spacing(4).width(Length::Fill))
                    .height(Length::Fill)
                    .width(Length::Fill)
                    .into(),
                widget::button::text("+ New machine")
                    .on_press(Message::NewMachine)
                    .width(Length::Fill)
                    .into(),
            ])
            .spacing(8)
            .padding(10)
            .width(Length::Fill)
            .height(Length::Fill),
        )
        .class(theme::flat(theme::RAIL))
        .width(Length::Fixed(230.0))
        .height(Length::Fill)
        .into()
    }

    fn main_view(&self) -> Element<'_, Message> {
        let pane = self.pane_view(self.effective_view());
        widget::column(vec![
            widget::container(tab_strip(panes::MAIN_TABS, self.effective_view()))
                .class(theme::flat(theme::PANEL))
                .padding([4, 8])
                .width(Length::Fill)
                .into(),
            widget::container(pane)
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
        ])
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emu_thread::{DeviceState, Frame};
    use crate::panes::hardware::{HwNode, Message as Hw};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        std::env::temp_dir().join(format!(
            "rv64-emu-gui-app-test-{}-{n}-{tag}",
            std::process::id()
        ))
    }

    /// An App with a real emulator thread, one seeded machine,
    /// and a temp config path — tests never touch the real
    /// config file.
    fn test_app() -> App {
        let (cmd_tx, evt_rx, gdb_detach) = spawn_emulator_with_detach();
        App {
            core: Core::default(),
            cmd_tx,
            evt_rx,
            machines: vec![Machine::new(MachineConfig::new(
                "machine-1".to_string(),
                LoadKind::Kernel,
            ))],
            active: 0,
            config_path: temp_path("machines.json"),
            status: StatusSnapshot::unloaded(),
            loaded_mode: None,
            note: String::new(),
            speed_text: "1000000".to_string(),
            budget_text: String::new(),
            ram_steps: vec![128, 256, 512, 1024, 2048, 4096],
            host_ram_mb: Some(16384),
            view: PaneId::Hardware,
            display: DisplayPane::new(),
            serial: SerialPane::new(),
            log: LogPane::new(),
            debug: DebugPane::new(),
            hardware: HardwarePane::new(),
            dialog: None,
            pending_run: false,
            pending_step: false,
            pending_run_until: None,
            pending_debug_step: None,
            gdb_detach,
            mips: MipsTracker::new(),
            // Tests start all-docked; the startup Display
            // detach is exercised explicitly where it matters.
            homes: PaneHomes::new(),
            pane_windows: Vec::new(),
            hovered_tab: None,
            tab_drag: None,
            main_cursor: None,
            header_title: String::new(),
            titles_machine: "machine-1".to_string(),
        }
    }

    /// Drain events until `pred` holds or 10 s pass.
    fn wait_for(app: &mut App, mut pred: impl FnMut(&App) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.drain_events();
            if pred(app) {
                return;
            }
            assert!(Instant::now() < deadline, "timed out waiting for event");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn write_temp(tag: &str, bytes: &[u8]) -> String {
        let path = temp_path(tag);
        std::fs::write(&path, bytes).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn run_pause_label_follows_state() {
        assert_eq!(run_pause_label(MachineState::Running), "Pause");
        assert_eq!(run_pause_label(MachineState::Paused), "Run");
        assert_eq!(run_pause_label(MachineState::PoweredOff), "Run");
        assert_eq!(run_pause_label(MachineState::Finished), "Run");
    }

    #[test]
    fn mips_tracker_reports_rate_only_while_running() {
        let mut mips = MipsTracker::new();
        assert_eq!(mips.label(false), "— MIPS");
        mips.on_status(1_000_000, true);
        assert_eq!(mips.label(true), "— MIPS"); // one sample: no rate yet
        std::thread::sleep(Duration::from_millis(20));
        mips.on_status(2_000_000, true);
        let label = mips.label(true);
        assert!(
            label.ends_with("MIPS") && !label.starts_with('—'),
            "{label}"
        );
        // Paused: the rate is not shown as if it were live.
        assert_eq!(mips.label(false), "— MIPS");
        // A counter going backwards (reload) resets the tracker.
        mips.on_status(5, true);
        assert_eq!(mips.label(true), "— MIPS");
    }

    #[test]
    fn demo_hello_decodes_to_an_elf() {
        let bytes = demo_hello().expect("embedded demo hello decodes");
        assert_eq!(&bytes[..4], b"\x7fELF");
    }

    #[test]
    fn display_background_is_the_shell_color_square() {
        let style = display_background_style(&cosmic::theme::Theme::dark());
        assert_eq!(
            style.background,
            Some(cosmic::iced::Background::Color(theme::APP))
        );
        assert_eq!(style.border.radius, cosmic::iced::border::Radius::from(0.0));
    }

    #[test]
    fn select_machine_refused_while_loaded() {
        let mut app = test_app();
        app.machines.push(Machine::new(MachineConfig::new(
            "second".to_string(),
            LoadKind::System,
        )));
        // Paused guest loaded: switching is refused, with a note.
        app.set_active_state(MachineState::Paused);
        app.select_machine(1);
        assert_eq!(app.active, 0);
        assert!(app.note.contains("Stop machine-1"), "{}", app.note);
        // Finished-but-loaded also refuses (registers inspectable).
        app.set_active_state(MachineState::Finished);
        app.select_machine(1);
        assert_eq!(app.active, 0);
        // Powered off: switching works.
        app.set_active_state(MachineState::PoweredOff);
        app.select_machine(1);
        assert_eq!(app.active, 1);
        assert!(app.note.contains("Selected second"), "{}", app.note);
        // Selecting the active machine is a no-op.
        app.select_machine(1);
        assert_eq!(app.active, 1);
    }

    #[test]
    fn create_machine_selection_follows_switch_rule() {
        let mut app = test_app();
        // Powered off: the new machine becomes active.
        app.create_machine("alpha".to_string(), LoadKind::System);
        assert_eq!(app.machines.len(), 2);
        assert_eq!(app.active_config().name, "alpha");
        // Guest loaded: created, but not selected.
        app.set_active_state(MachineState::Running);
        app.create_machine("beta".to_string(), LoadKind::Kernel);
        assert_eq!(app.machines.len(), 3);
        assert_eq!(app.active_config().name, "alpha");
        assert!(app.note.contains("Stop alpha"), "{}", app.note);
    }

    #[test]
    fn delete_refusals_and_delete() {
        let mut app = test_app();
        // The last machine cannot be deleted.
        assert!(app.delete_refusal().is_some());
        app.create_machine("alpha".to_string(), LoadKind::System);
        // Loaded guest: refused until Stop.
        app.set_active_state(MachineState::Paused);
        assert!(app.delete_refusal().is_some());
        app.set_active_state(MachineState::PoweredOff);
        assert!(app.delete_refusal().is_none());
        app.delete_active();
        assert_eq!(app.machines.len(), 1);
        assert_eq!(app.active_config().name, "machine-1");
        assert!(app.note.contains("Deleted machine alpha"), "{}", app.note);
    }

    #[test]
    fn new_machine_dialog_validates_name() {
        let mut app = test_app();
        let _ = app.update(Message::NewMachine);
        assert!(app.dialog.is_some());
        // Duplicate name: dialog stays open with an error.
        let _ = app.update(Message::DialogNameChanged("machine-1".to_string()));
        let _ = app.update(Message::DialogConfirm);
        assert_eq!(app.machines.len(), 1);
        match &app.dialog {
            Some(DialogState::NewMachine { error, .. }) => {
                assert!(error.is_some(), "duplicate name must error");
            }
            _ => panic!("dialog should stay open"),
        }
        // Valid name + kind: created and selected.
        let _ = app.update(Message::DialogNameChanged("linux-virt".to_string()));
        let _ = app.update(Message::DialogKindSelected(LoadKind::Kernel));
        let _ = app.update(Message::DialogConfirm);
        assert!(app.dialog.is_none());
        assert_eq!(app.machines.len(), 2);
        assert_eq!(app.active_config().name, "linux-virt");
    }

    #[test]
    fn rename_dialog_renames_active() {
        let mut app = test_app();
        let _ = app.update(Message::Hardware(Hw::RenameMachine));
        let _ = app.update(Message::DialogNameChanged("rustos".to_string()));
        let _ = app.update(Message::DialogConfirm);
        assert_eq!(app.active_config().name, "rustos");
        assert!(
            app.note.contains("Renamed machine-1 to rustos"),
            "{}",
            app.note
        );
        assert_eq!(app.header_title, "risky — rustos (powered off)");
    }

    #[test]
    fn mutations_persist_to_config_file() {
        let mut app = test_app();
        app.create_machine("alpha".to_string(), LoadKind::System);
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines.len(), 2);
        assert_eq!(loaded.active, 1);
        assert_eq!(loaded.machines[1].config.name, "alpha");
        assert_eq!(loaded.machines[1].config.kind, LoadKind::System);
    }

    fn status(loaded: bool, running: bool) -> StatusSnapshot {
        StatusSnapshot {
            loaded,
            running,
            pc: 0x8000_0000,
            privilege: "Supervisor".to_string(),
            instret: 0,
            hart: 0,
            harts: 1,
            satp: 0,
            devices: DeviceState::default(),
        }
    }

    #[test]
    fn state_transitions_via_events() {
        let mut app = test_app();
        let mut effects = DrainEffects::default();
        app.apply_event(
            Event::Loaded {
                mode: EmuMode::Kernel,
                entry: 0x8020_0000,
            },
            &mut effects,
        );
        assert_eq!(app.active_state(), MachineState::Paused);
        assert_eq!(app.loaded_mode, Some(EmuMode::Kernel));
        app.apply_event(Event::Status(Box::new(status(true, true))), &mut effects);
        assert_eq!(app.active_state(), MachineState::Running);
        app.apply_event(
            Event::Finished {
                code: Some(0),
                reason: "exited".to_string(),
            },
            &mut effects,
        );
        assert_eq!(app.active_state(), MachineState::Finished);
        // A late status event must not downgrade Finished.
        app.apply_event(Event::Status(Box::new(status(true, false))), &mut effects);
        assert_eq!(app.active_state(), MachineState::Finished);
        app.stop();
        assert_eq!(app.active_state(), MachineState::PoweredOff);
        assert_eq!(app.loaded_mode, None);
    }

    #[test]
    fn stop_keeps_config_clears_guest() {
        let mut app = test_app();
        {
            let cfg = &mut app.machines[0].config;
            cfg.kernel_path = "/tmp/vmlinux".to_string();
            cfg.disk_path = "/tmp/rootfs.img".to_string();
            cfg.bootargs = "console=ttyS0 root=/dev/vda rw".to_string();
            cfg.ram_mb = 512;
        }
        app.set_active_state(MachineState::Paused);
        app.loaded_mode = Some(EmuMode::Kernel);
        app.serial.push_output(b"guest output");
        app.display.set_frame(Frame {
            width: 2,
            height: 2,
            rgba: vec![0; 16],
        });
        app.speed_text = "0".to_string();
        app.stop();
        // Config persists untouched (the old shell cleared the
        // path fields; machines keep their configuration).
        let cfg = app.active_config();
        assert_eq!(cfg.kernel_path, "/tmp/vmlinux");
        assert_eq!(cfg.disk_path, "/tmp/rootfs.img");
        assert_eq!(cfg.bootargs, "console=ttyS0 root=/dev/vda rw");
        assert_eq!(cfg.ram_mb, 512);
        // Guest state cleared.
        assert_eq!(app.active_state(), MachineState::PoweredOff);
        assert_eq!(app.loaded_mode, None);
        assert!(app.serial.terminal().is_empty());
        assert!(!app.display.has_frame());
        assert_eq!(app.speed_text, "0");
        assert!(app.note.contains("Configuration kept"), "{}", app.note);
    }

    #[test]
    fn run_pause_toggle_boots_when_off() {
        let mut app = test_app();
        let hello = write_temp("hello.elf", &demo_hello().unwrap());
        {
            let cfg = &mut app.machines[0].config;
            cfg.kind = LoadKind::System;
            cfg.elf_path = hello;
        }
        app.run_pause_toggle();
        assert!(app.pending_run);
        // Load lands, pending run fires; the demo may finish
        // quickly, so accept any loaded state.
        wait_for(&mut app, |a| a.loaded_mode.is_some() && !a.pending_run);
        assert!(app.active_state().is_loaded());
        app.stop();
        assert_eq!(app.active_state(), MachineState::PoweredOff);
    }

    #[test]
    fn step_when_finished_notes_instead() {
        let mut app = test_app();
        app.set_active_state(MachineState::Finished);
        app.step();
        assert!(app.note.contains("finished"), "{}", app.note);
    }

    #[test]
    fn elf_pick_fills_and_loads_staged() {
        let mut app = test_app();
        app.machines[0].config.kind = LoadKind::System;
        let hello = write_temp("hello.elf", &demo_hello().unwrap());
        app.apply_elf_path(hello.clone());
        assert_eq!(app.active_config().elf_path, hello);
        wait_for(&mut app, |a| a.active_state() == MachineState::Paused);
        assert_eq!(app.loaded_mode, Some(EmuMode::System));
        assert!(app.note.contains("Loaded machine-1"), "{}", app.note);
    }

    #[test]
    fn kernel_pick_sets_kind_and_reports_read_error() {
        let mut app = test_app();
        app.machines[0].config.kind = LoadKind::System;
        app.apply_kernel_path("/nonexistent/vmlinux".to_string());
        assert_eq!(app.active_config().kind, LoadKind::Kernel);
        assert_eq!(app.active_config().kernel_path, "/nonexistent/vmlinux");
        assert!(app.note.contains("cannot read"), "{}", app.note);
    }

    #[test]
    fn disk_pick_reloads_loaded_program() {
        let mut app = test_app();
        let hello = write_temp("hello.elf", &demo_hello().unwrap());
        {
            let cfg = &mut app.machines[0].config;
            cfg.kind = LoadKind::System;
            cfg.elf_path = hello;
        }
        app.apply_elf_path(app.active_config().elf_path.clone());
        wait_for(&mut app, |a| a.active_state() == MachineState::Paused);
        let disk = write_temp("disk.img", &vec![0u8; 512 * 8]);
        app.apply_disk_path(disk.clone());
        assert_eq!(app.active_config().disk_path, disk);
        assert!(app.note.contains("reloading"), "{}", app.note);
        // The reload lands staged with the disk attached.
        wait_for(&mut app, |a| {
            a.active_state() == MachineState::Paused && a.status.devices.blk
        });
    }

    #[test]
    fn disk_pick_without_load_just_fills() {
        let mut app = test_app();
        app.apply_disk_path("/tmp/rootfs.img".to_string());
        assert_eq!(app.active_config().disk_path, "/tmp/rootfs.img");
        assert!(app.note.contains("attaches when"), "{}", app.note);
    }

    #[test]
    fn ram_slider_drag_then_release_reloads() {
        let mut app = test_app();
        let hello = write_temp("hello.elf", &demo_hello().unwrap());
        {
            let cfg = &mut app.machines[0].config;
            cfg.kind = LoadKind::System;
            cfg.elf_path = hello;
        }
        app.apply_elf_path(app.active_config().elf_path.clone());
        wait_for(&mut app, |a| a.active_state() == MachineState::Paused);
        // Dragging moves only the selection.
        let _ = app.update(Message::Hardware(Hw::RamSliderChanged(2)));
        assert_eq!(app.active_config().ram_mb, 128);
        // Release applies (512 MiB) and reloads the guest.
        let _ = app.update(Message::Hardware(Hw::RamSliderReleased));
        assert_eq!(app.active_config().ram_mb, 512);
        assert!(app.note.contains("reloading"), "{}", app.note);
        wait_for(&mut app, |a| a.active_state() == MachineState::Paused);
        // And it persisted.
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines[0].config.ram_mb, 512);
    }

    #[test]
    fn ram_slider_release_without_load_applies_only() {
        let mut app = test_app();
        let _ = app.update(Message::Hardware(Hw::RamSliderChanged(1)));
        let _ = app.update(Message::Hardware(Hw::RamSliderReleased));
        assert_eq!(app.active_config().ram_mb, 256);
        assert!(app.note.contains("applies when"), "{}", app.note);
    }

    #[test]
    fn hardware_tree_selection_routes_and_every_editor_builds() {
        let mut app = test_app();
        // Every node selects through the shell message, and
        // every editor builds headless for every load kind
        // (system nodes show kept values in user mode).
        for kind in [LoadKind::Kernel, LoadKind::System, LoadKind::User] {
            app.machines[0].config.kind = kind;
            for &node in HwNode::ALL {
                let _ = app.update(Message::Hardware(Hw::NodeSelected(node)));
                assert_eq!(app.hardware.node(), node);
                let _ = app.pane_view(PaneId::Hardware);
            }
        }
        // Selection is pane state, not config: the file still
        // holds the untouched machine.
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines[0].config.name, "machine-1");
    }

    #[test]
    fn mac_edit_invalid_is_refused_valid_is_stored() {
        let mut app = test_app();
        let before = app.active_config().net_mac.clone();
        // Invalid: config and file keep the last valid MAC,
        // the pane shows why.
        let _ = app.update(Message::Hardware(Hw::NetMacChanged(
            "52:54:00:12:34".to_string(),
        )));
        assert_eq!(app.active_config().net_mac, before);
        assert!(app.hardware.mac_error().is_some());
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines[0].config.net_mac, before);
        // Valid: stored, persisted, error cleared.
        let _ = app.update(Message::Hardware(Hw::NetMacChanged(
            "52:54:00:aa:bb:cc".to_string(),
        )));
        assert_eq!(app.active_config().net_mac, "52:54:00:aa:bb:cc");
        assert!(app.hardware.mac_error().is_none());
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines[0].config.net_mac, "52:54:00:aa:bb:cc");
        // A bad draft does not leak across a machine switch.
        let _ = app.update(Message::Hardware(Hw::NetMacChanged("nope".to_string())));
        assert!(app.hardware.mac_error().is_some());
        app.create_machine("alpha".to_string(), LoadKind::System);
        assert_eq!(app.active_config().name, "alpha");
        assert!(app.hardware.mac_error().is_none());
    }

    #[test]
    fn hardware_edits_from_each_node_persist_and_are_honored() {
        let mut app = test_app();
        // Boot node edits.
        let _ = app.update(Message::Hardware(Hw::NodeSelected(HwNode::Boot)));
        let _ = app.update(Message::Hardware(Hw::KernelPathChanged(
            "/path/Image".to_string(),
        )));
        let _ = app.update(Message::Hardware(Hw::InitrdPathChanged(
            "/path/initrd".to_string(),
        )));
        let _ = app.update(Message::Hardware(Hw::BootargsChanged(
            "console=ttyS0 root=/dev/vda rw".to_string(),
        )));
        // Harts node: count + engine.
        let _ = app.update(Message::Hardware(Hw::NodeSelected(HwNode::Harts)));
        let _ = app.update(Message::Hardware(Hw::HartsChanged(4)));
        let _ = app.update(Message::Hardware(Hw::EngineSelected(1)));
        // Memory node: slider release.
        let _ = app.update(Message::Hardware(Hw::NodeSelected(HwNode::Memory)));
        let _ = app.update(Message::Hardware(Hw::RamSliderChanged(2)));
        let _ = app.update(Message::Hardware(Hw::RamSliderReleased));
        // Storage node: typed disk path.
        let _ = app.update(Message::Hardware(Hw::NodeSelected(HwNode::Storage)));
        let _ = app.update(Message::Hardware(Hw::DiskPathChanged(
            "/path/rootfs.img".to_string(),
        )));
        // Network node: backend + MAC.
        let _ = app.update(Message::Hardware(Hw::NodeSelected(HwNode::Network)));
        let _ = app.update(Message::Hardware(Hw::NetBackendSelected(1)));
        let _ = app.update(Message::Hardware(Hw::NetMacChanged(
            "52:54:00:aa:bb:cc".to_string(),
        )));
        // Sound node: WAV backend + path.
        let _ = app.update(Message::Hardware(Hw::NodeSelected(HwNode::Sound)));
        let _ = app.update(Message::Hardware(Hw::SoundBackendSelected(1)));
        let _ = app.update(Message::Hardware(Hw::SoundWavPathChanged(
            "/tmp/out.wav".to_string(),
        )));
        // Everything persisted, and settings() carries it all
        // to the emulator thread unchanged.
        let loaded = machine::load_machines(&app.config_path);
        let cfg = &loaded.machines[0].config;
        assert_eq!(cfg.kernel_path, "/path/Image");
        assert_eq!(cfg.initrd_path, "/path/initrd");
        assert_eq!(cfg.bootargs, "console=ttyS0 root=/dev/vda rw");
        assert_eq!(cfg.harts, 4);
        assert_eq!(cfg.engine, Engine::Jit);
        assert_eq!(cfg.ram_mb, 512);
        assert_eq!(cfg.disk_path, "/path/rootfs.img");
        assert_eq!(cfg.net_backend, NetBackendCfg::Loopback);
        assert_eq!(cfg.net_mac, "52:54:00:aa:bb:cc");
        assert_eq!(
            cfg.sound_backend,
            SoundBackendCfg::Wav("/tmp/out.wav".to_string())
        );
        let settings = cfg.settings().expect("edited config is loadable");
        assert_eq!(settings.ram_size, 512 * 1024 * 1024);
        assert_eq!(settings.harts, 4);
        assert!(settings.jit);
        assert_eq!(settings.net_mac, [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
    }

    #[test]
    fn tree_selection_keeps_disk_and_ram_reload_semantics() {
        let mut app = test_app();
        let hello = write_temp("hello.elf", &demo_hello().unwrap());
        {
            let cfg = &mut app.machines[0].config;
            cfg.kind = LoadKind::System;
            cfg.elf_path = hello;
        }
        app.apply_elf_path(app.active_config().elf_path.clone());
        wait_for(&mut app, |a| a.active_state() == MachineState::Paused);
        // RAM release from the Memory node reloads, as before.
        let _ = app.update(Message::Hardware(Hw::NodeSelected(HwNode::Memory)));
        let _ = app.update(Message::Hardware(Hw::RamSliderChanged(1)));
        let _ = app.update(Message::Hardware(Hw::RamSliderReleased));
        assert_eq!(app.active_config().ram_mb, 256);
        assert!(app.note.contains("reloading"), "{}", app.note);
        wait_for(&mut app, |a| a.active_state() == MachineState::Paused);
        // Disk pick from the Storage node reloads with the
        // disk attached, as before.
        let _ = app.update(Message::Hardware(Hw::NodeSelected(HwNode::Storage)));
        let disk = write_temp("disk.img", &vec![0u8; 512 * 8]);
        app.apply_disk_path(disk);
        assert!(app.note.contains("reloading"), "{}", app.note);
        wait_for(&mut app, |a| {
            a.active_state() == MachineState::Paused && a.status.devices.blk
        });
    }

    #[test]
    fn demo_hello_loads_into_active_machine() {
        let mut app = test_app();
        app.load_demo_hello();
        wait_for(&mut app, |a| a.active_state() == MachineState::Paused);
        assert_eq!(app.loaded_mode, Some(EmuMode::System));
        // Config untouched by the demo.
        assert_eq!(app.active_config().kind, LoadKind::Kernel);
        assert!(app.active_config().elf_path.is_empty());
    }
    fn log_texts(app: &App) -> Vec<String> {
        app.log.entries().iter().map(|e| e.text.clone()).collect()
    }

    #[test]
    fn detach_dock_roundtrip_preserves_pane_state() {
        let mut app = test_app();
        app.serial.push_output(b"guest boot log");
        app.serial
            .update(crate::panes::serial::Message::InputChanged(
                "half typed".to_string(),
            ));
        app.log.update(crate::panes::log::Message::SetFilter(
            crate::panes::log::LevelFilter::WarnPlus,
        ));
        app.view = PaneId::Serial;
        let _ = app.update(Message::DetachPane(PaneId::Serial));
        // Out in its own window; tab gone; main area fell back.
        assert!(app.homes.is_detached(PaneId::Serial));
        assert!(app.window_for(PaneId::Serial).is_some());
        assert!(!app.homes.docked_title_tabs().contains(&PaneId::Serial));
        assert_eq!(app.effective_view(), PaneId::Display);
        // State untouched, and guest output keeps flowing in.
        assert_eq!(app.serial.terminal(), "guest boot log");
        assert_eq!(app.serial.input(), "half typed");
        app.serial.push_output(b" more");
        assert_eq!(app.serial.terminal(), "guest boot log more");
        // Narration landed in the log.
        assert!(
            log_texts(&app)
                .iter()
                .any(|t| t == "Serial / UART detached into its own window"),
            "{:?}",
            log_texts(&app)
        );
        // Dock back: tab returns, pane shown, state intact.
        let _ = app.update(Message::DockPane(PaneId::Serial));
        assert!(!app.homes.is_detached(PaneId::Serial));
        assert!(app.window_for(PaneId::Serial).is_none());
        assert_eq!(app.view, PaneId::Serial);
        assert_eq!(app.serial.terminal(), "guest boot log more");
        assert_eq!(app.serial.input(), "half typed");
        assert_eq!(
            app.log.filter(),
            crate::panes::log::LevelFilter::WarnPlus,
            "log filter survives detach/dock"
        );
        assert!(
            log_texts(&app)
                .iter()
                .any(|t| t == "Serial / UART docked back into the main window"),
            "{:?}",
            log_texts(&app)
        );
    }

    #[test]
    fn closing_detached_window_docks_the_pane() {
        let mut app = test_app();
        let _ = app.update(Message::DetachPane(PaneId::Debug));
        let id = app.window_for(PaneId::Debug).expect("debug window");
        // The WM close arrives as PaneWindowClosed: dock, show.
        let _ = app.update(Message::PaneWindowClosed(id));
        assert!(!app.homes.is_detached(PaneId::Debug));
        assert!(app.window_for(PaneId::Debug).is_none());
        assert_eq!(app.view, PaneId::Debug);
        // A close for an unknown window (e.g. the main window)
        // changes nothing.
        let _ = app.update(Message::PaneWindowClosed(id));
        assert_eq!(app.view, PaneId::Debug);
        assert!(app.pane_windows.is_empty());
    }

    #[test]
    fn display_has_one_home_never_two_windows() {
        let mut app = test_app();
        // Detach twice: still one window entry.
        let _ = app.update(Message::DetachPane(PaneId::Display));
        let first = app.window_for(PaneId::Display).expect("display window");
        let _ = app.update(Message::DetachPane(PaneId::Display));
        assert_eq!(app.pane_windows.len(), 1);
        assert_eq!(app.window_for(PaneId::Display), Some(first));
        // The main area never renders the detached display.
        app.view = PaneId::Display;
        assert_ne!(app.effective_view(), PaneId::Display);
        // Close docks it; the tab is back and shown.
        let _ = app.update(Message::PaneWindowClosed(first));
        assert!(!app.homes.is_detached(PaneId::Display));
        assert_eq!(app.view, PaneId::Display);
        assert!(app.homes.docked_title_tabs().contains(&PaneId::Display));
        // Detach again after docking: one fresh window.
        let _ = app.update(Message::DetachPane(PaneId::Display));
        assert_eq!(app.pane_windows.len(), 1);
        assert!(app.homes.is_detached(PaneId::Display));
    }

    #[test]
    fn hardware_never_detaches_and_dock_noops_when_docked() {
        let mut app = test_app();
        let _ = app.update(Message::DetachPane(PaneId::Hardware));
        assert!(!app.homes.is_detached(PaneId::Hardware));
        assert!(app.pane_windows.is_empty());
        let _ = app.update(Message::DockPane(PaneId::Serial));
        assert!(!app.homes.is_detached(PaneId::Serial));
        assert!(app.pane_windows.is_empty());
    }

    #[test]
    fn all_title_panes_detached_falls_back_to_hardware() {
        let mut app = test_app();
        for pane in [PaneId::Display, PaneId::Serial, PaneId::Log, PaneId::Debug] {
            let _ = app.update(Message::DetachPane(pane));
        }
        assert_eq!(app.pane_windows.len(), 4);
        assert!(app.homes.docked_title_tabs().is_empty());
        assert_eq!(app.effective_view(), PaneId::Hardware);
        // Every detached view and the main view build headless.
        for (_, id) in app.pane_windows.clone() {
            let _ = app.view_window(id);
        }
        let _ = app.view();
        let _ = app.header_center();
        // Docking one shows it again.
        let _ = app.update(Message::DockPane(PaneId::Log));
        assert_eq!(app.view, PaneId::Log);
        assert_eq!(app.homes.docked_title_tabs(), vec![PaneId::Log]);
    }

    #[test]
    fn tab_drag_down_detaches_release_cancels() {
        let mut app = test_app();
        let main = window::Id::unique();
        let moved = |y: f32| {
            Message::IcedEvent(
                main,
                Box::new(cosmic::iced::Event::Mouse(mouse::Event::CursorMoved {
                    position: Point::new(300.0, y),
                })),
            )
        };
        // Press on the Serial tab (cursor in the header bar).
        let _ = app.update(moved(20.0));
        let _ = app.update(Message::TabPressed(PaneId::Serial));
        assert_eq!(app.view, PaneId::Serial, "press selects");
        // Small downward move: still docked.
        let _ = app.update(moved(45.0));
        assert!(!app.homes.is_detached(PaneId::Serial));
        // Dragged clearly out of the tab bar: tears off.
        let _ = app.update(moved(75.0));
        assert!(app.homes.is_detached(PaneId::Serial));
        assert!(app.window_for(PaneId::Serial).is_some());
        // Release cancels a fresh drag candidate.
        let _ = app.update(moved(20.0));
        let _ = app.update(Message::TabPressed(PaneId::Log));
        let _ = app.update(Message::IcedEvent(
            main,
            Box::new(cosmic::iced::Event::Mouse(mouse::Event::ButtonReleased(
                mouse::Button::Left,
            ))),
        ));
        let _ = app.update(moved(120.0));
        assert!(!app.homes.is_detached(PaneId::Log), "released drag is dead");
        // Sideways drag along the bar never detaches.
        let _ = app.update(moved(20.0));
        let _ = app.update(Message::TabPressed(PaneId::Debug));
        let _ = app.update(Message::IcedEvent(
            main,
            Box::new(cosmic::iced::Event::Mouse(mouse::Event::CursorMoved {
                position: Point::new(900.0, 24.0),
            })),
        ));
        assert!(!app.homes.is_detached(PaneId::Debug));
    }

    #[test]
    fn detached_panes_follow_machine_switch_and_titles() {
        let mut app = test_app();
        app.create_machine("second".to_string(), LoadKind::System);
        app.select_machine(0);
        let _ = app.update(Message::DetachPane(PaneId::Serial));
        assert_eq!(
            app.pane_window_title(PaneId::Serial),
            "risky — machine-1 · Serial / UART"
        );
        // Switch machines (powered off): the detached pane
        // stays out and follows the active machine.
        app.select_machine(1);
        assert!(app.homes.is_detached(PaneId::Serial));
        assert_eq!(
            app.pane_window_title(PaneId::Serial),
            "risky — second · Serial / UART"
        );
        // Stop/Reset machinery is unaffected by detached panes.
        app.stop();
        assert!(app.homes.is_detached(PaneId::Serial));
        assert_eq!(app.active_state(), MachineState::PoweredOff);
    }

    #[test]
    fn detach_dock_never_touches_machine_config_file() {
        let mut app = test_app();
        app.persist();
        let before = std::fs::read(&app.config_path).unwrap();
        // Detach everything, dock some back: homes are session
        // state and never enter the persisted config, so
        // quitting with panes detached cannot corrupt it.
        for pane in [PaneId::Display, PaneId::Serial, PaneId::Log, PaneId::Debug] {
            let _ = app.update(Message::DetachPane(pane));
        }
        let _ = app.update(Message::DockPane(PaneId::Serial));
        let after = std::fs::read(&app.config_path).unwrap();
        assert_eq!(before, after);
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines.len(), 1);
        assert_eq!(loaded.machines[0].config.name, "machine-1");
    }

    #[test]
    fn detached_display_disarms_keyboard_on_home_change() {
        let mut app = test_app();
        app.display.update(crate::panes::display::Message::Pressed);
        assert!(app.display.keyboard_armed());
        let _ = app.update(Message::DetachPane(PaneId::Display));
        assert!(!app.display.keyboard_armed(), "detach disarms");
        app.display.update(crate::panes::display::Message::Pressed);
        assert!(app.display.keyboard_armed());
        let _ = app.update(Message::DockPane(PaneId::Display));
        assert!(!app.display.keyboard_armed(), "dock disarms");
    }
}
