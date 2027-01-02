//! libcosmic app shell for the RV64 emulator GUI.
//!
//! Stage 1 of the Risky GUI rebuild (spec:
//! `risky-gui-mockup.html` in the emulator goal folder): the
//! window is a machine manager now.
//!
//! * Title bar: `risky — <machine> (<state>)`, the detachable
//!   pane tabs in the center (Console, Display, Serial / UART,
//!   Emulator Log, Debug), and a mode pill (privilege ·
//!   paging) at the end.
//! * Toolbar: one Run/Pause toggle whose label and color follow
//!   the machine state (Wake while sleeping), Step, Reset,
//!   Stop, Sleep, Power Off, the Engine dropdown
//!   (Interpreter / JIT / JIT + diff — live on a loaded
//!   system guest), speed + budget + Apply (the fields do nothing
//!   until Apply; Speed 0 is unpaced — unchanged semantics).
//! * Left rail: the machine list with live states and
//!   `+ New machine`. One machine instance runs at a time;
//!   switching is refused while a guest is loaded (Stop first)
//!   so a running guest is never silently killed.
//! * Main area: the Hardware device tree (stage 3), the
//!   Snapshots checkpoint tree (stage 5) and Performance
//!   (stage 6) sharing the panel area with the title-bar
//!   panes.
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
//! Stage 7: Console tab (virtio-console hvc0, typeable,
//! detachable like its siblings) and power states. Pause is
//! the emulator freeze; Sleep/Power Off send the guest
//! virtio-input KEY_SLEEP / KEY_POWER and the guest decides
//! (logind suspends / powers off; a guest with no handler
//! ignores them — Stop remains the plug-pull). A guest that
//! powers itself off (SBI SRST) lands powered-off but still
//! loaded/inspectable, Run boots fresh; a guest suspend
//! (SBI SUSP) shows sleeping with the toggle reading Wake,
//! and Display clicks, Serial/Console typing, or the timer
//! wake it where it left off. Serial/Console/Log Save and
//! Display Screenshot (PPM) write through the save picker;
//! Display Fullscreen toggles its window's mode.
//!
//! Stage 2: the title-bar panes detach into their own
//! windows and dock back, keeping all state (the pane structs
//! never move — only which window renders them). Tear off by
//! dragging a tab down out of the tab bar, double-clicking
//! it, or its ↗ pop-out button; dock back with the detached
//! window's "⇥ Dock back" button, double-clicking its title
//! bar, or closing the window (close = dock, a pane is
//! never lost). Detached windows are client-decorated: the
//! pane's tab label, machine, Dock back button and window
//! controls sit in the title bar row itself, not in a strip
//! below a server-drawn title bar (on-box report, 2026-12-16). The
//! main window's title bar row carries the window title
//! heading, the five tabs, and the mode pill + window
//! controls. Dragging a detached window back onto the tab
//! bar is not possible on Wayland — the compositor owns
//! window moves and gives the app neither global pointer
//! positions nor window positions — so docking is the button
//! / double-click / close routes. Startup opens only the
//! main window, Display attached in its tab like the rest
//! (on-box report, 2026-12-12). One pane, one home, never two
//! windows for the same pane. Detached layout is session
//! state only: it is not persisted, and quitting with panes
//! detached cannot corrupt the machine configs (they are
//! saved on every mutation, homes never enter the file).
//!
//! Stage 6: Performance tab + toolbar Engine dropdown. One
//! sampler ([`crate::perf`]) feeds the status bar and the
//! Performance cards, so their MIPS can never disagree:
//! throughput is total (all-hart) retired deltas over wall
//! time, the chart is completed one-second buckets, per-hart
//! bars are shares of retired instructions, host CPU is this
//! process from `/proc/self/stat`. The Engine dropdown
//! switches live on a loaded system guest (`set_engine`
//! lands between chunks); armed breakpoints and GDB
//! sessions still force exact stepping, and the UI shows
//! the effective engine honestly when it differs from the
//! config (including a host with no native JIT backend).
//! JIT + diff checks native instructions against the
//! interpreter (The project chose diff-vs-interpreter first on
//! 2026-12-12, changing the mockup's "JIT + diff vs QEMU"
//! label); the Performance diff card shows the checked
//! count and last divergence. Fallback ops are unchecked.
//!
//! Stage 5: named checkpoints in a branching tree
//! ([`crate::checkpoints`]), keyed by each machine's stable
//! id so renames never orphan them. Taking pauses a running
//! guest, saves, and resumes it; restoring validates disk,
//! RAM, harts and file integrity in a candidate emulator
//! before any swap, lands paused, and adopts the
//! checkpoint's RAM/hart settings into the machine config.
//! The monitor's `savevm`/`checkpoints` and the Snapshots
//! tab share the one index.
//!
//! The GUI cannot run in the sandbox (no display / Wayland
//! compositor); verification there is build / test / clippy /
//! fmt plus the headless tests. the on-box run is the
//! verdict on everything visual.
//!
//! New Machine wizard (the project spec, 2026-12-12): `+ New
//! machine` is a stepped flow — name, kernel file picker,
//! storage (existing image or create a new one), harts + RAM,
//! then Save ([`crate::wizard`]). Steps 2–4 skip cleanly; a
//! disk image created in the storage step is deleted again
//! on cancel or if different storage wins, never orphaned.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use cosmic::app::{ApplicationExt, Core, Task};
use cosmic::iced::widget::scrollable::{snap_to, RelativeOffset};
use cosmic::iced::{event, keyboard, mouse, window, Length, Point};
use cosmic::widget::{self, Id as WidgetId};
use cosmic::{Application, Element};

use crate::checkpoints::{
    checkpoint_disk_usage, delete_machine_checkpoints, format_size, format_timestamp_utc,
    legacy_dir_name, machine_checkpoint_dir, now_unix_ms, read_snapshot_header,
    validate_checkpoint_name, CheckpointMode, CheckpointRecord, CheckpointStore, FileState,
};
use crate::emu_thread::{
    spawn_emulator_with_detach, Command, EmuMode, Event, PowerKeyKind, StatusSnapshot,
};
use crate::host_ram;
use crate::machine::{
    self, Engine, LoadKind, Machine, MachineConfig, MachineState, NetBackendCfg, SoundBackendCfg,
};
use crate::panes::{self, PaneHomes, PaneId};
use crate::panes::{
    console::ConsolePane, debug::DebugPane, display::DisplayPane, hardware::HardwarePane,
    log::LogPane, performance::PerformancePane, serial::SerialPane, snapshots::SnapshotsPane,
};
use crate::perf::PerfTracker;
use crate::theme;
use crate::wizard::{StorageMode, Wizard, WizardStep};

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
    /// Stage 7: ask the guest to suspend (virtio-input
    /// KEY_SLEEP). The guest decides; nothing is faked.
    SleepRequest,
    /// Stage 7: ask the guest to shut down gracefully
    /// (virtio-input KEY_POWER). The guest decides.
    PowerOffRequest,
    SpeedChanged(String),
    BudgetChanged(String),
    ApplySpeedBudget,
    /// Toolbar Engine dropdown: set the active machine's
    /// engine by dropdown index, live when a system guest
    /// is loaded.
    EngineSelected(usize),
    /// Select a machine in the rail (refused while a guest is
    /// loaded — see `select_machine`).
    SelectMachine(usize),
    /// Open the new-machine wizard (name → kernel → storage
    /// → harts + RAM → Save; see `crate::wizard`).
    NewMachine,
    /// Switch the visible pane (either tab strip).
    SelectView(PaneId),
    // Dialogs (rename / delete confirm; the wizard has its
    // own messages below).
    DialogNameChanged(String),
    DialogConfirm,
    DialogCancel,
    /// Delete-machine dialog: also delete its checkpoints?
    /// Default off — checkpoints are kept on disk.
    DialogDeleteCheckpoints(bool),
    // New Machine wizard. Picked messages are separate from
    // the Hardware Browse ones: a wizard pick fills the
    // draft only and never loads into the active machine.
    WizardBack,
    WizardNext,
    WizardSave,
    WizardKernelPathChanged(String),
    WizardBrowseKernel,
    WizardKernelPicked(Option<String>),
    WizardKernelDialogFailed(String),
    WizardStorageMode(StorageMode),
    WizardDiskPathChanged(String),
    WizardBrowseDisk,
    WizardDiskPicked(Option<String>),
    WizardDiskDialogFailed(String),
    WizardDiskNameChanged(String),
    WizardDiskSizeSelected(usize),
    WizardCreateDisk,
    WizardHartsChanged(u32),
    WizardRamSliderChanged(u32),
    // Pane messages.
    Console(crate::panes::console::Message),
    Display(crate::panes::display::Message),
    Serial(crate::panes::serial::Message),
    Log(crate::panes::log::Message),
    Debug(crate::panes::debug::Message),
    Hardware(crate::panes::hardware::Message),
    Snapshots(crate::panes::snapshots::Message),
    Performance(crate::panes::performance::Message),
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
    /// A Save picker finished: what was saved, where (None =
    /// cancelled), or why it failed (stage 7).
    SavePicked {
        what: &'static str,
        path: Option<String>,
    },
    SaveFailed {
        what: &'static str,
        why: String,
    },
    /// Tear a title-bar pane off into its own window (↗
    /// button, double-click, or drag down out of the tab bar).
    DetachPane(PaneId),
    /// Dock a detached pane back into the tab bar (Dock back
    /// button, double-click on the detached title bar, or
    /// its close button).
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
    /// Detached pane window title-bar controls. The window is
    /// client-decorated, so its `header_bar()` row IS the
    /// title bar (the project spec, 2026-12-16): dragging the row
    /// moves the window, the maximise/minimise buttons act on
    /// that pane's window only, and close docks the pane back
    /// (`DockPane`) like the Dock back button.
    PaneWindowDrag(PaneId),
    PaneWindowToggleMaximize(PaneId),
    PaneWindowMinimize(PaneId),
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
    /// The stepped New Machine wizard (name → kernel →
    /// storage → harts + RAM → Save).
    NewMachine(Wizard),
    Rename {
        name: String,
        error: Option<String>,
    },
    /// Delete the active machine. Checkpoints are kept on
    /// disk unless `delete_checkpoints` is checked — never
    /// silent data loss either way; the dialog states the
    /// count and size.
    DeleteConfirm {
        delete_checkpoints: bool,
        checkpoint_count: usize,
        checkpoint_bytes: u64,
    },
    /// Delete one checkpoint (children re-parent).
    CheckpointDelete {
        id: String,
        name: String,
        children: usize,
    },
    /// Restore over a diverged guest state.
    CheckpointRestore {
        id: String,
        name: String,
    },
}

/// A checkpoint take/restore in flight on the emulator
/// thread. While one is pending, anything that could change
/// the machine/guest underneath it is refused visibly, so
/// the completion can never land on the wrong machine.
#[derive(Debug, Clone)]
enum PendingCheckpoint {
    Take {
        name: String,
        parent: Option<String>,
        disk_path: Option<String>,
        via_monitor: bool,
    },
    Restore {
        id: String,
        name: String,
        disk_path: Option<String>,
        adopt_ram_mb: Option<u64>,
        adopt_harts: Option<u32>,
    },
}

impl PendingCheckpoint {
    fn label(&self) -> String {
        match self {
            PendingCheckpoint::Take { name, .. } => format!("taking checkpoint '{name}'"),
            PendingCheckpoint::Restore { name, .. } => {
                format!("restoring checkpoint '{name}'")
            }
        }
    }
}

/// Why the effective engine differs from the config engine
/// (or when the config engine takes effect). The toolbar
/// dropdown shows the config; Performance shows the
/// effective engine with this note — the dropdown must
/// never claim JIT / JIT + diff is executing while
/// something forces exact stepping or the host has no
/// native backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngineNote {
    /// No guest loaded: the config engine applies at load.
    AppliesAtLoad,
    /// User-mode guests always interpret (no JIT there).
    UserMode,
    /// Armed breakpoints/watchpoints/run-until force exact
    /// stepping (blocks/JIT/diff off) until disarmed.
    DebugArmed,
    /// A GDB stub session owns execution and forces exact
    /// stepping.
    GdbSession,
    /// JIT / JIT + diff configured, but this host/build has
    /// no native JIT backend (Linux x86-64 only), so the
    /// interpreter executes and nothing is checked.
    NoNativeBackend,
}

impl EngineNote {
    /// Parenthetical for the Performance engine line, given
    /// the config engine it may differ from.
    fn describe(self, config: Engine) -> String {
        match self {
            EngineNote::AppliesAtLoad => "applies at load".to_string(),
            EngineNote::UserMode => {
                format!("config {} — user mode has no JIT", config.label())
            }
            EngineNote::DebugArmed => format!(
                "config {} — breakpoints armed force exact stepping",
                config.label()
            ),
            EngineNote::GdbSession => format!(
                "config {} — GDB session forces exact stepping",
                config.label()
            ),
            EngineNote::NoNativeBackend => format!(
                "config {} — native JIT backend unavailable on this host",
                config.label()
            ),
        }
    }
}

/// The engine actually executing, from the config engine and
/// what is loaded. Pure, so the truth table is testable:
/// nothing loaded → config (applies at load), unless JIT is
/// configured on a host with no native backend; user mode →
/// interpreter; GDB session or armed debug stops → forced
/// interpreter; no native backend → interpreter; otherwise
/// the config engine, which the dropdown switches live.
fn effective_engine(
    config: Engine,
    loaded: Option<EmuMode>,
    debug_armed: bool,
    gdb_active: bool,
    backend_available: bool,
) -> (Engine, Option<EngineNote>) {
    let no_backend = config.is_jit() && !backend_available;
    match loaded {
        None => {
            if no_backend {
                (Engine::Interpreter, Some(EngineNote::NoNativeBackend))
            } else {
                (config, Some(EngineNote::AppliesAtLoad))
            }
        }
        Some(EmuMode::User) => (Engine::Interpreter, Some(EngineNote::UserMode)),
        Some(EmuMode::System) | Some(EmuMode::Kernel) => {
            if gdb_active {
                (Engine::Interpreter, Some(EngineNote::GdbSession))
            } else if debug_armed {
                (Engine::Interpreter, Some(EngineNote::DebugArmed))
            } else if no_backend {
                (Engine::Interpreter, Some(EngineNote::NoNativeBackend))
            } else {
                (config, None)
            }
        }
    }
}

/// The Run/Pause toggle's label for a machine state (mockup:
/// Pause while running, Wake while sleeping, Run when
/// paused, stopped, finished or powered off).
fn run_pause_label(state: MachineState) -> &'static str {
    match state {
        MachineState::Running => "Pause",
        MachineState::Sleeping => "Wake",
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
    console: ConsolePane,
    display: DisplayPane,
    /// Stage 7: the Display window (detached or main) is
    /// fullscreen, as far as the shell asked. Reset when
    /// the Display docks/detaches/closes.
    display_fullscreen: bool,
    serial: SerialPane,
    log: LogPane,
    debug: DebugPane,
    hardware: HardwarePane,
    snapshots: SnapshotsPane,
    performance: PerformancePane,
    /// Active machine's checkpoint index + tree (stage 5).
    checkpoint_store: CheckpointStore,
    /// Checkpoint the loaded guest descends from, if any.
    checkpoint_current: Option<String>,
    /// Loaded guest state is not exactly at
    /// `checkpoint_current` (it has run on, or never came
    /// from a checkpoint).
    checkpoint_dirty: bool,
    pending_checkpoint: Option<PendingCheckpoint>,
    /// Disk path the loaded guest actually booted with (the
    /// config field may have been edited since); recorded
    /// into checkpoints so restore can demand the same disk.
    loaded_disk_path: Option<String>,
    /// Disk path of the load command most recently sent,
    /// applied to `loaded_disk_path` when it lands.
    pending_loaded_disk_path: Option<String>,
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
    /// Stage 6 sampler: one tracker feeds the status bar
    /// and the Performance tab.
    perf: PerfTracker,
    /// A one-shot run-until is armed in the thread (stage 4):
    /// like breakpoints it forces exact stepping, so the
    /// effective-engine derivation needs to know. Cleared by
    /// the events that clear it thread-side (debug stop,
    /// finish, stop, load, restore).
    run_until_armed: bool,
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
    /// Send a command to the emulator thread. The UI never
    /// blocks on emulation: a dead thread is logged, not fatal.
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

    /// Set the status-bar note line at warning level and
    /// mirror it into the Emulator Log pane.
    fn note_warn(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.log.warn(text.clone());
        self.note = text;
    }

    /// Set the status-bar note line at error level (prefixed
    /// in the bar) and mirror it into the Emulator Log pane.
    fn note_error(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.log.error(text.clone());
        self.note = format!("Error: {text}");
    }

    /// Directory holding machines.json and snapshots/.
    fn config_dir(&self) -> PathBuf {
        self.config_path
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."))
    }

    /// Open the active machine's checkpoint store (machine
    /// switch / create / delete / startup): tree follows the
    /// selected machine, current marker is its last lineage,
    /// no guest is loaded for it under the one-instance rule.
    fn open_checkpoint_store(&mut self) {
        let config_dir = self.config_dir();
        let config = self.active_config().clone();
        self.checkpoint_store = CheckpointStore::open(&config_dir, &config);
        self.checkpoint_current = self.checkpoint_store.current_id().map(str::to_string);
        self.checkpoint_dirty = false;
        self.snapshots.set_notice(None);
        self.snapshots
            .set_name_draft(self.checkpoint_store.suggested_name(now_unix_ms()));
        self.snapshots.sync_selection(&self.checkpoint_store);
        if let Some(warning) = self.checkpoint_store.warning().map(str::to_string) {
            self.log.warn(format!("checkpoints: {warning}"));
        }
    }

    /// Refuse an action while a checkpoint take/restore is in
    /// flight. Returns true when refused (note + log + pane).
    fn refuse_if_checkpoint_pending(&mut self, action: &str) -> bool {
        let Some(pending) = &self.pending_checkpoint else {
            return false;
        };
        let msg = format!(
            "Cannot {action} while {} — wait for it to finish.",
            pending.label()
        );
        self.snapshots.set_notice(Some(msg.clone()));
        self.note_warn(msg);
        true
    }

    /// Mark the loaded guest as diverged from its checkpoint
    /// lineage, so the Snapshots pane stops claiming the
    /// current checkpoint is the live state.
    fn mark_checkpoint_dirty(&mut self) {
        if self.loaded_mode.is_some() {
            self.checkpoint_dirty = true;
        }
    }

    /// The guest-state summary the Snapshots pane gates its
    /// Take/Restore buttons on (GDB session, loaded mode and
    /// machine state, in that precedence order).
    fn snapshots_guest_state(&self) -> crate::panes::snapshots::GuestState {
        use crate::panes::snapshots::GuestState;
        if self.debug.gdb_state() != crate::panes::debug::GdbUiState::Off {
            return GuestState::Gdb;
        }
        match self.loaded_mode {
            None => GuestState::None,
            Some(EmuMode::User) => GuestState::User,
            Some(EmuMode::System) | Some(EmuMode::Kernel) => match self.active_state() {
                MachineState::Running => GuestState::Running,
                MachineState::Sleeping => GuestState::Sleeping,
                MachineState::Finished => GuestState::Finished,
                // PoweredOff here means powered-off-but-loaded
                // (loaded_mode is Some): checkpointing the
                // final state works like Finished.
                MachineState::Paused | MachineState::PoweredOff => GuestState::Paused,
            },
        }
    }

    /// Take a checkpoint of the loaded guest under `name`
    /// (Snapshots tab and monitor `savevm` share this path, so
    /// both land in the same tree under the same parent).
    /// Running guests pause → save → resume in the thread;
    /// paused/finished guests save in place.
    fn take_checkpoint(&mut self, name: String, via_monitor: bool) {
        use crate::panes::snapshots::GuestState;
        let refuse = |app: &mut App, msg: String| {
            app.snapshots.set_notice(Some(msg.clone()));
            if via_monitor {
                app.log.error(format!("error: {msg}"));
            }
            app.note_warn(msg);
        };
        if self.pending_checkpoint.is_some() {
            let label = self.pending_checkpoint.as_ref().unwrap().label();
            refuse(self, format!("cannot take a checkpoint while {label}"));
            return;
        }
        // Reconcile first: a hand-copied .snap or a savevm
        // from another session must be seen before duplicate
        // checks run.
        self.checkpoint_store.refresh();
        self.snapshots.sync_selection(&self.checkpoint_store);
        let name = match validate_checkpoint_name(&name) {
            Ok(name) => name,
            Err(e) => {
                refuse(self, format!("checkpoint name refused: {e}"));
                return;
            }
        };
        if self.checkpoint_store.name_exists(&name, None) {
            refuse(
                self,
                format!(
                    "checkpoint '{name}' already exists for {} — pick another name",
                    self.active_config().name
                ),
            );
            return;
        }
        match self.snapshots_guest_state() {
            GuestState::None => {
                refuse(
                    self,
                    "no guest loaded — nothing to checkpoint. Load the machine first.".to_string(),
                );
                return;
            }
            GuestState::User => {
                refuse(
                    self,
                    "checkpoints need a system-mode guest; the loaded guest is user-mode."
                        .to_string(),
                );
                return;
            }
            GuestState::Gdb => {
                refuse(
                    self,
                    "GDB stub is listening — detach it before taking a checkpoint.".to_string(),
                );
                return;
            }
            GuestState::Running
            | GuestState::Paused
            | GuestState::Finished
            | GuestState::Sleeping => {}
        }
        let created = now_unix_ms();
        let id = self.checkpoint_store.allocate_id(&name, created);
        let file = format!("{id}.snap");
        let path = self.checkpoint_store.dir().join(&file);
        if let Some(parent) = path.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                refuse(
                    self,
                    format!(
                        "cannot create checkpoint directory {}: {e}",
                        parent.display()
                    ),
                );
                return;
            }
        }
        let parent = self.checkpoint_current.clone();
        let parent_name = parent
            .as_deref()
            .and_then(|id| self.checkpoint_store.record(id))
            .map(|r| r.name.clone());
        let running = self.active_state() == MachineState::Running;
        self.pending_checkpoint = Some(PendingCheckpoint::Take {
            name: name.clone(),
            parent,
            disk_path: self.loaded_disk_path.clone(),
            via_monitor,
        });
        let msg = if self.active_state() == MachineState::Sleeping {
            format!(
                "Taking checkpoint '{name}'{} — the guest is sleeping; the checkpoint                  restores sleeping…",
                parent_name
                    .map(|p| format!(" (branching from '{p}')"))
                    .unwrap_or_default()
            )
        } else if running {
            format!(
                "Taking checkpoint '{name}'{} — pausing the guest, saving, then resuming it…",
                parent_name
                    .map(|p| format!(" (branching from '{p}')"))
                    .unwrap_or_default()
            )
        } else {
            format!(
                "Taking checkpoint '{name}'{}…",
                parent_name
                    .map(|p| format!(" (branching from '{p}')"))
                    .unwrap_or_default()
            )
        };
        self.snapshots.set_notice(Some(msg.clone()));
        self.note_info(msg);
        self.send(Command::SaveCheckpoint {
            path: path.display().to_string(),
        });
    }

    /// Validate a restore against the machine config and the
    /// file on disk, before anything touches the guest.
    /// RAM/harts are adopted from the checkpoint (the
    /// friendlier choice; the UI and log say so); the disk
    /// must match exactly, because disk bytes are not in the
    /// snapshot. Imported files with unknown disk metadata
    /// are prepared with the configured disk and validated
    /// for real in the candidate emulator.
    fn prepare_restore(&self, record: &CheckpointRecord) -> Result<PreparedRestore, String> {
        if self.checkpoint_store.file_state(record) == FileState::Missing {
            return Err(format!(
                "checkpoint '{}' file {} is missing from {} — restore refused; \
                 the node stays in the tree until you delete it",
                record.name,
                record.file,
                self.checkpoint_store.dir().display()
            ));
        }
        let path = self.checkpoint_store.path_for(record);
        let header = read_snapshot_header(&path)
            .map_err(|e| format!("checkpoint '{}': {e}", record.name))?;
        if header.ram_size != record.ram_size || header.harts != record.harts {
            return Err(format!(
                "checkpoint '{}' index says {} bytes RAM / {} hart(s) but the file \
                 header says {} bytes / {} — refusing to guess which is right",
                record.name, record.ram_size, record.harts, header.ram_size, header.harts
            ));
        }
        let mib = 1024 * 1024;
        if header.ram_size % mib != 0 {
            return Err(format!(
                "checkpoint '{}' RAM size {} bytes is not a whole number of MiB; \
                 the machine config cannot adopt it",
                record.name, header.ram_size
            ));
        }
        let ram_mb = header.ram_size / mib;
        if !(16..=65536).contains(&ram_mb) {
            return Err(format!(
                "checkpoint '{}' RAM size {ram_mb} MiB is outside the supported \
                 16..=65536 MiB range",
                record.name
            ));
        }
        if !(1..=16).contains(&header.harts) {
            return Err(format!(
                "checkpoint '{}' has {} hart(s), outside the supported 1..=16 range",
                record.name, header.harts
            ));
        }
        let cfg = self.active_config();
        let mut settings = cfg.settings()?;
        settings.ram_size = header.ram_size;
        settings.harts = header.harts;
        let cfg_disk = cfg.disk_path.trim().to_string();
        // Disk bytes are read on the emulator thread; here we
        // only check metadata (capacity), never the image.
        let disk_path = if record.mode == CheckpointMode::Unknown {
            // Imported file: disk metadata unknown. Prepare
            // with the configured disk (if any); the candidate
            // restore checks the real capacity and refuses
            // specifically, guest untouched.
            if cfg_disk.is_empty() {
                None
            } else {
                std::fs::metadata(&cfg_disk)
                    .map_err(|e| format!("cannot read disk {cfg_disk}: {e}"))?;
                Some(cfg_disk)
            }
        } else if record.disk_capacity_sectors > 0 {
            let Some(expected) = &record.disk_path else {
                return Err(format!(
                    "checkpoint '{}' was taken with a {}-sector disk but its path \
                     was not recorded — restore refused",
                    record.name, record.disk_capacity_sectors
                ));
            };
            if cfg_disk != *expected {
                return Err(format!(
                    "checkpoint '{}' needs disk {expected}; the machine config disk \
                     is {} — set the Hardware disk to the checkpoint's disk first",
                    record.name,
                    if cfg_disk.is_empty() {
                        "(none)".to_string()
                    } else {
                        cfg_disk.clone()
                    }
                ));
            }
            let len = std::fs::metadata(expected)
                .map_err(|e| format!("cannot read disk {expected}: {e}"))?
                .len();
            let capacity = len / 512;
            if capacity != record.disk_capacity_sectors {
                return Err(format!(
                    "disk {expected} is now {capacity} sectors; checkpoint '{}' was \
                     taken with {} sectors — restore refused",
                    record.name, record.disk_capacity_sectors
                ));
            }
            Some(expected.clone())
        } else {
            if !cfg_disk.is_empty() {
                return Err(format!(
                    "checkpoint '{}' was taken with no disk; the machine config disk \
                     is {cfg_disk} — clear the Hardware disk first",
                    record.name
                ));
            }
            None
        };
        Ok(PreparedRestore {
            settings,
            disk_path,
            adopt_ram_mb: (cfg.ram_mb != ram_mb).then_some(ram_mb),
            adopt_harts: (cfg.harts as usize != header.harts).then_some(header.harts as u32),
        })
    }

    /// Restore checkpoint `id`. Validation first (an
    /// impossible restore never asks for confirmation), then
    /// a confirm when the loaded guest has diverged from its
    /// parent checkpoint, then the thread builds and
    /// validates a candidate before swapping.
    fn restore_checkpoint(&mut self, id: String, confirmed: bool) {
        if self.pending_checkpoint.is_some() {
            let label = self.pending_checkpoint.as_ref().unwrap().label();
            let msg = format!("cannot restore while {label}");
            self.snapshots.set_notice(Some(msg.clone()));
            self.note_warn(msg);
            return;
        }
        if self.debug.gdb_state() != crate::panes::debug::GdbUiState::Off {
            let msg =
                "GDB stub is listening — detach it before restoring a checkpoint.".to_string();
            self.snapshots.set_notice(Some(msg.clone()));
            self.note_warn(msg);
            return;
        }
        self.checkpoint_store.refresh();
        self.snapshots.sync_selection(&self.checkpoint_store);
        let Some(record) = self.checkpoint_store.record(&id).cloned() else {
            let msg = "that checkpoint no longer exists in the index".to_string();
            self.snapshots.set_notice(Some(msg.clone()));
            self.note_warn(msg);
            return;
        };
        let prepared = match self.prepare_restore(&record) {
            Ok(prepared) => prepared,
            Err(e) => {
                self.snapshots.set_notice(Some(e.clone()));
                self.note_error(e);
                return;
            }
        };
        if self.loaded_mode.is_some() && self.checkpoint_dirty && !confirmed {
            self.dialog = Some(DialogState::CheckpointRestore {
                id: record.id.clone(),
                name: record.name.clone(),
            });
            return;
        }
        let path = self.checkpoint_store.path_for(&record);
        let running = self.active_state() == MachineState::Running;
        let mut msg = format!(
            "Restoring checkpoint '{}'{} — guest lands paused at the checkpoint              (sleeping, if it was taken sleeping)…",
            record.name,
            if running {
                " (pausing the running guest first)"
            } else {
                ""
            }
        );
        if prepared.adopt_ram_mb.is_some() || prepared.adopt_harts.is_some() {
            msg.push_str(" RAM/hart settings will be adopted from the checkpoint.");
        }
        self.pending_checkpoint = Some(PendingCheckpoint::Restore {
            id: record.id.clone(),
            name: record.name.clone(),
            disk_path: prepared.disk_path.clone(),
            adopt_ram_mb: prepared.adopt_ram_mb,
            adopt_harts: prepared.adopt_harts,
        });
        self.snapshots.set_notice(Some(msg.clone()));
        self.note_info(msg);
        self.send(Command::RestoreCheckpoint {
            path: path.display().to_string(),
            disk_path: prepared.disk_path,
            settings: prepared.settings,
            mode: record.mode,
        });
    }

    /// Snapshots pane actions.
    fn snapshots_message(&mut self, msg: crate::panes::snapshots::Message) {
        use crate::panes::snapshots::Action;
        // Clone-free borrow dance: update needs the store.
        let action = {
            let store = &self.checkpoint_store;
            self.snapshots.update(msg, store)
        };
        match action {
            Some(Action::Take(name)) => self.take_checkpoint(name, false),
            Some(Action::Restore(id)) => self.restore_checkpoint(id, false),
            Some(Action::Rename { id, name }) => {
                if self.refuse_if_checkpoint_pending("rename a checkpoint") {
                    return;
                }
                match self.checkpoint_store.rename(&id, &name) {
                    Ok(()) => {
                        self.snapshots.sync_selection(&self.checkpoint_store);
                        self.snapshots.select(&self.checkpoint_store, &id);
                        let msg = format!("Checkpoint renamed to '{name}'.");
                        self.snapshots.set_notice(Some(msg.clone()));
                        self.note_info(msg);
                    }
                    Err(e) => {
                        self.snapshots.set_notice(Some(e.clone()));
                        self.note_warn(e);
                    }
                }
            }
            Some(Action::Delete(id)) => {
                if self.refuse_if_checkpoint_pending("delete a checkpoint") {
                    return;
                }
                if let Some(record) = self.checkpoint_store.record(&id).cloned() {
                    let children = self
                        .checkpoint_store
                        .records()
                        .iter()
                        .filter(|r| r.parent.as_deref() == Some(id.as_str()))
                        .count();
                    self.dialog = Some(DialogState::CheckpointDelete {
                        id,
                        name: record.name,
                        children,
                    });
                }
            }
            Some(Action::Refresh) => {
                if self.refuse_if_checkpoint_pending("refresh checkpoints") {
                    return;
                }
                self.checkpoint_store.refresh();
                self.snapshots.sync_selection(&self.checkpoint_store);
                let msg = match self.checkpoint_store.warning() {
                    Some(w) => format!("Checkpoints refreshed: {w}"),
                    None => format!(
                        "Checkpoints refreshed: {} checkpoint(s), {} on disk.",
                        self.checkpoint_store.records().len(),
                        format_size(self.checkpoint_store.total_size_bytes())
                    ),
                };
                self.snapshots.set_notice(Some(msg.clone()));
                self.note_info(msg);
            }
            None => {}
        }
    }

    /// Monitor `checkpoints` listing: the same tree the tab
    /// shows, current lineage marked.
    fn checkpoint_list_lines(&mut self) -> Vec<String> {
        self.checkpoint_store.refresh();
        self.snapshots.sync_selection(&self.checkpoint_store);
        let mut lines = vec![format!(
            "checkpoints for {} ({} total, {} on disk):",
            self.active_config().name,
            self.checkpoint_store.records().len(),
            format_size(self.checkpoint_store.total_size_bytes())
        )];
        if let Some(warning) = self.checkpoint_store.warning() {
            lines.push(format!("warning: {warning}"));
        }
        for node in self.checkpoint_store.flattened() {
            let record = &node.record;
            let marker = if self.checkpoint_current.as_deref() == Some(record.id.as_str()) {
                if self.loaded_mode.is_some() {
                    if self.checkpoint_dirty {
                        " * current lineage (guest has run on)"
                    } else {
                        " * current guest state"
                    }
                } else {
                    " * last lineage"
                }
            } else {
                ""
            };
            let missing = if node.file_state == FileState::Missing {
                " [file missing]"
            } else {
                ""
            };
            lines.push(format!(
                "{}{}{} — {} · {}{}{}",
                "  ".repeat(node.depth),
                if node.depth > 0 { "↳ " } else { "" },
                record.name,
                format_timestamp_utc(record.created_unix_ms),
                format_size(record.size_bytes),
                missing,
                marker
            ));
        }
        if self.checkpoint_store.records().is_empty() {
            lines.push("  (none — savevm <name> takes one)".to_string());
        }
        lines
    }

    /// Whether another machine sanitizes to the same stage-4
    /// legacy snapshot directory as `config` — then the
    /// legacy directory is shared and must not be deleted
    /// with this machine.
    fn legacy_dir_shared(&self, config: &MachineConfig) -> bool {
        let mine = legacy_dir_name(&config.name);
        self.machines
            .iter()
            .any(|m| m.config.id != config.id && legacy_dir_name(&m.config.name) == mine)
    }
}

/// A restore that passed shell-side validation, ready for
/// the thread's candidate build.
struct PreparedRestore {
    settings: crate::machine::MachineSettings,
    disk_path: Option<String>,
    adopt_ram_mb: Option<u64>,
    adopt_harts: Option<u32>,
}

/// What a drained batch of events needs from the UI: scroll
/// snaps for panes that grew.
#[derive(Default)]
struct DrainEffects {
    serial_grew: bool,
    console_grew: bool,
    log_grew: bool,
}

impl App {
    /// Apply one drained emulator event.
    fn apply_event(&mut self, event: Event, effects: &mut DrainEffects) {
        match event {
            Event::Loaded { mode, entry } => {
                self.loaded_mode = Some(mode);
                self.run_until_armed = false;
                // A fresh boot descends from no checkpoint.
                self.checkpoint_current = None;
                self.checkpoint_dirty = true;
                let _ = self.checkpoint_store.set_current(None);
                self.loaded_disk_path = self.pending_loaded_disk_path.take();
                self.set_active_state(MachineState::Paused);
                self.serial.clear_output();
                self.console.clear_output();
                self.display.clear();
                self.perf.reset(Instant::now());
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
                    self.run_until_armed = true;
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
                if s.loaded {
                    self.perf
                        .on_status(Instant::now(), &s.hart_instret, s.running);
                }
                if s.loaded && self.active_state() != MachineState::Finished {
                    // Sleeping and powered-off-but-loaded are
                    // real states from the thread (stage 7);
                    // a plain status must never flip them to
                    // Paused.
                    self.set_active_state(if s.sleeping {
                        MachineState::Sleeping
                    } else if s.powered_off {
                        MachineState::PoweredOff
                    } else if s.running {
                        MachineState::Running
                    } else {
                        MachineState::Paused
                    });
                }
                let now_running = s.running;
                if now_running {
                    self.checkpoint_dirty = true;
                }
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
            Event::ConsoleOutput(bytes) => {
                if self.console.push_output(&bytes) {
                    effects.console_grew = true;
                }
            }
            Event::Sleeping => {
                self.run_until_armed = false;
                self.set_active_state(MachineState::Sleeping);
                self.checkpoint_dirty = true;
                let name = self.active_config().name.clone();
                self.note_info(format!(
                    "{name} is sleeping — guest suspended to RAM. Wake, a Display                      click, Serial/Console typing, or its timer wakes it."
                ));
                effects.log_grew = true;
                self.request_debug_snapshot();
            }
            Event::Woke { source } => {
                self.set_active_state(MachineState::Running);
                self.checkpoint_dirty = true;
                let name = self.active_config().name.clone();
                self.note_info(format!(
                    "{name} woke ({source}) — resumed where it left off."
                ));
                effects.log_grew = true;
            }
            Event::PoweredOff => {
                self.run_until_armed = false;
                self.pending_run = false;
                self.pending_step = false;
                self.pending_run_until = None;
                self.pending_debug_step = None;
                // Still loaded and inspectable; Run boots fresh.
                self.set_active_state(MachineState::PoweredOff);
                self.checkpoint_dirty = true;
                let name = self.active_config().name.clone();
                self.note_info(format!(
                    "{name} powered itself off (guest shutdown). Registers stay                      inspectable; Run boots it fresh, Stop unloads it."
                ));
                effects.log_grew = true;
                self.request_debug_snapshot();
            }
            Event::Rebooted { cold, was_running } => {
                self.run_until_armed = false;
                self.checkpoint_dirty = true;
                let name = self.active_config().name.clone();
                self.note_info(format!(
                    "{name} requested a {} reboot — reloading the machine config fresh{}.",
                    if cold { "cold" } else { "warm" },
                    if was_running {
                        " and running"
                    } else {
                        ", staged"
                    }
                ));
                effects.log_grew = true;
                // The thread holds no boot image for a restored
                // checkpoint, so the shell reloads the config.
                if self.load_active(None) {
                    self.pending_run = was_running;
                } else {
                    self.set_active_state(MachineState::PoweredOff);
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
                self.run_until_armed = false;
                self.pending_run = false;
                self.pending_step = false;
                self.pending_run_until = None;
                self.pending_debug_step = None;
                self.set_active_state(MachineState::Finished);
                self.checkpoint_dirty = true;
                let text = match code {
                    Some(c) => format!("Finished: {reason} (exit {c})"),
                    None => format!("Finished: {reason}"),
                };
                // Faults and traps are errors; clean exits info.
                if reason.starts_with("failed")
                    || reason.starts_with("trapped")
                    || reason.starts_with("JIT + diff diverged")
                {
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
                self.loaded_disk_path = None;
                self.run_until_armed = false;
                self.checkpoint_current = self.checkpoint_store.current_id().map(str::to_string);
                self.checkpoint_dirty = false;
                self.status = StatusSnapshot::unloaded();
                self.serial.clear();
                self.console.clear();
                self.display.clear();
                self.perf.reset(Instant::now());
                if self.active_state().is_loaded() || self.loaded_mode.is_some() {
                    self.set_active_state(MachineState::PoweredOff);
                }
                self.request_debug_snapshot();
            }
            Event::DebugStopped(stop) => {
                self.run_until_armed = false;
                self.checkpoint_dirty = true;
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
                self.checkpoint_dirty = true;
                self.debug
                    .set_gdb_state(crate::panes::debug::GdbUiState::Attached(port));
                self.note_info(format!(
                    "GDB client attached on :{port} — the stub has execution; detach from the Debug pane or the client."
                ));
                effects.log_grew = true;
            }
            Event::GdbDetached { reason } => {
                self.checkpoint_dirty = true;
                self.debug
                    .set_gdb_state(crate::panes::debug::GdbUiState::Off);
                self.note_info(reason);
                effects.log_grew = true;
                self.request_debug_snapshot();
            }
            Event::CheckpointSaved(info) => {
                let Some(PendingCheckpoint::Take {
                    name,
                    parent,
                    disk_path,
                    via_monitor,
                }) = self.pending_checkpoint.take()
                else {
                    self.log
                        .warn("checkpoint saved with no pending take — refreshing the tree");
                    self.checkpoint_store.refresh();
                    self.snapshots.sync_selection(&self.checkpoint_store);
                    return;
                };
                let file = std::path::Path::new(&info.path)
                    .file_name()
                    .map(|f| f.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let id = file.trim_end_matches(".snap").to_string();
                let parent_name = parent
                    .as_deref()
                    .and_then(|pid| self.checkpoint_store.record(pid))
                    .map(|r| r.name.clone());
                let record = CheckpointRecord {
                    id: id.clone(),
                    name: name.clone(),
                    parent,
                    created_unix_ms: now_unix_ms(),
                    file,
                    ram_size: info.ram_size,
                    harts: info.harts,
                    disk_path: if info.disk_capacity_sectors > 0 {
                        disk_path
                    } else {
                        None
                    },
                    disk_capacity_sectors: info.disk_capacity_sectors,
                    size_bytes: info.size_bytes,
                    steps_at_save: info.steps_at_save,
                    mode: info.mode,
                };
                match self.checkpoint_store.insert(record) {
                    Ok(()) => {
                        let _ = self.checkpoint_store.set_current(Some(id.clone()));
                        self.checkpoint_current = Some(id.clone());
                        // Resumed guests run on from the
                        // checkpoint; paused/finished guests
                        // sit exactly on it.
                        self.checkpoint_dirty = info.resumed;
                        self.snapshots.select(&self.checkpoint_store, &id);
                        self.snapshots
                            .set_name_draft(self.checkpoint_store.suggested_name(now_unix_ms()));
                        let msg = format!(
                            "Checkpoint '{name}' saved{} — {} on disk ({} total){}.",
                            parent_name
                                .map(|p| format!(" branching from '{p}'"))
                                .unwrap_or_default(),
                            format_size(info.size_bytes),
                            format_size(self.checkpoint_store.total_size_bytes()),
                            if info.resumed {
                                "; guest resumed"
                            } else if info.sleeping {
                                "; guest stays sleeping (restores sleeping)"
                            } else if self.active_state() == MachineState::Finished {
                                "; guest stays finished"
                            } else {
                                "; guest stays paused"
                            }
                        );
                        self.snapshots.set_notice(Some(msg.clone()));
                        if via_monitor {
                            self.log.info(msg.clone());
                        }
                        self.note_info(msg);
                    }
                    Err(e) => {
                        // The .snap file exists; reconciliation
                        // imports it as a root rather than
                        // losing it.
                        self.checkpoint_store.refresh();
                        self.snapshots.sync_selection(&self.checkpoint_store);
                        let msg = format!(
                            "checkpoint '{name}' file saved but indexing failed: {e} \
                             (the file was imported into the tree by refresh)"
                        );
                        self.snapshots.set_notice(Some(msg.clone()));
                        self.note_error(msg);
                    }
                }
                effects.log_grew = true;
            }
            Event::CheckpointSaveFailed { message, resumed } => {
                self.pending_checkpoint = None;
                let msg = format!(
                    "checkpoint save failed: {message}{}",
                    if resumed {
                        " (guest resumed, untouched)"
                    } else {
                        ""
                    }
                );
                self.snapshots.set_notice(Some(msg.clone()));
                self.note_error(msg);
                effects.log_grew = true;
            }
            Event::CheckpointRestored(info) => {
                let Some(PendingCheckpoint::Restore {
                    id,
                    name,
                    disk_path,
                    adopt_ram_mb,
                    adopt_harts,
                }) = self.pending_checkpoint.take()
                else {
                    self.log.warn("checkpoint restored with no pending restore");
                    return;
                };
                // Adopt the checkpoint's RAM/harts into the
                // config, as the pane promised.
                let mut adopted = Vec::new();
                if let Some(ram_mb) = adopt_ram_mb {
                    self.machines[self.active].config.ram_mb = ram_mb;
                    adopted.push(format!("RAM {} MiB", ram_mb));
                }
                if let Some(harts) = adopt_harts {
                    self.machines[self.active].config.harts = harts;
                    adopted.push(format!("{harts} hart(s)"));
                }
                if !adopted.is_empty() {
                    self.persist();
                }
                self.loaded_mode = Some(info.mode);
                self.loaded_disk_path = disk_path;
                self.set_active_state(if info.sleeping {
                    MachineState::Sleeping
                } else {
                    MachineState::Paused
                });
                let _ = self.checkpoint_store.set_current(Some(id.clone()));
                self.checkpoint_current = Some(id.clone());
                self.checkpoint_dirty = false;
                self.snapshots.select(&self.checkpoint_store, &id);
                self.serial.replace_output(&info.uart_output);
                self.console.replace_output(&info.console_output);
                self.display.clear();
                self.run_until_armed = false;
                self.perf.reset(Instant::now());
                let (bps, wps) = self.debug.armed_count();
                if bps + wps > 0 {
                    self.log.info(format!(
                        "{bps} breakpoint(s) and {wps} watchpoint(s) persist and re-arm on the restored guest; any one-shot run-until was cleared"
                    ));
                }
                let msg = format!(
                    "Restored checkpoint '{name}' — guest {} at pc {:#x}, {} RAM, {} hart(s), {} steps at save{}{}.",
                    if info.sleeping {
                        "sleeping (Wake resumes it)"
                    } else {
                        "paused"
                    },
                    info.entry,
                    format_size(info.ram_size),
                    info.harts,
                    info.steps_at_save,
                    if adopted.is_empty() {
                        String::new()
                    } else {
                        format!("; adopted {} into the machine config", adopted.join(" and "))
                    },
                    if info.disk_capacity_sectors > 0 {
                        format!("; disk {} sectors", info.disk_capacity_sectors)
                    } else {
                        String::new()
                    }
                );
                self.snapshots.set_notice(Some(msg.clone()));
                self.note_info(msg);
                effects.serial_grew = true;
                effects.console_grew = true;
                effects.log_grew = true;
                self.request_debug_snapshot();
            }
            Event::CheckpointRestoreFailed { message, resumed } => {
                self.pending_checkpoint = None;
                let msg = format!(
                    "restore refused: {message} — current guest untouched{}",
                    if resumed { " and resumed" } else { "" }
                );
                self.snapshots.set_notice(Some(msg.clone()));
                self.note_error(msg);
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
    /// Returns true when a load command was sent. Settings
    /// errors note + log and send nothing; file reads happen
    /// on the emulator thread (path commands), so a multi-GB
    /// disk image never freezes the UI — a read failure comes
    /// back as an error event noting `cannot read <path>: ...`.
    fn load_active(&mut self, kind_override: Option<LoadKind>) -> bool {
        if self.refuse_if_checkpoint_pending("load a program") {
            return false;
        }
        let cfg = self.active_config().clone();
        let kind = kind_override.unwrap_or(cfg.kind);
        let settings = match cfg.settings() {
            Ok(s) => s,
            Err(e) => {
                self.note_error(e);
                return false;
            }
        };
        // Disk image for system-mode guests: attached at load
        // time by the thread — the CLI `--disk` path. Empty
        // field = no disk. User mode has no bus.
        let disk_path = match kind {
            LoadKind::System | LoadKind::Kernel if !cfg.disk_path.trim().is_empty() => {
                Some(cfg.disk_path.trim().to_string())
            }
            _ => None,
        };
        match kind {
            LoadKind::User => {
                self.pending_loaded_disk_path = None;
                let path = cfg.elf_path.trim().to_string();
                self.note_info(format!("Loading {path}..."));
                self.send(Command::LoadUserPath { path });
                true
            }
            LoadKind::System => {
                self.pending_loaded_disk_path = disk_path.clone();
                let path = cfg.elf_path.trim().to_string();
                self.note_info(format!("Loading {path}..."));
                self.send(Command::LoadSystemPath {
                    path,
                    disk_path,
                    settings,
                });
                true
            }
            LoadKind::Kernel => {
                self.pending_loaded_disk_path = disk_path.clone();
                let kernel_path = cfg.kernel_path.trim().to_string();
                let initrd_path = if cfg.initrd_path.trim().is_empty() {
                    None
                } else {
                    Some(cfg.initrd_path.trim().to_string())
                };
                self.note_info(format!("Loading {kernel_path}..."));
                self.send(Command::LoadKernelPath {
                    kernel_path,
                    initrd_path,
                    bootargs: cfg.bootargs.clone(),
                    disk_path,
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
        if self.refuse_if_checkpoint_pending("change the disk") {
            return;
        }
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
                // Note after load_active: its "Loading..." note
                // would otherwise overwrite this one.
                if self.load_active(Some(kind)) {
                    self.note_info(format!(
                        "Disk set: {path} — reloading program with the disk attached."
                    ));
                }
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
        if self.refuse_if_checkpoint_pending("load a kernel") {
            return;
        }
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
        if self.refuse_if_checkpoint_pending("load an ELF") {
            return;
        }
        self.machines[self.active].config.elf_path = path;
        self.persist();
        self.load_active(None);
    }

    /// Apply an initrd path chosen in the Browse dialog: fill
    /// the field and load, like the other pickers.
    fn apply_initrd_path(&mut self, path: String) {
        if self.refuse_if_checkpoint_pending("load an initrd") {
            return;
        }
        self.machines[self.active].config.initrd_path = path;
        self.persist();
        self.load_active(None);
    }

    /// Load the embedded demo hello into the active machine's
    /// slot, staged, with the machine's settings. Replaces any
    /// loaded guest, as the old Load demo hello button did; the
    /// config itself is untouched.
    fn load_demo_hello(&mut self) {
        if self.refuse_if_checkpoint_pending("load demo hello") {
            return;
        }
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
                if self.loaded_mode.is_some() {
                    self.log
                        .warn(format!("demo hello replaces the loaded guest in {name}"));
                }
                self.pending_loaded_disk_path = None;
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
    /// guest unaware). Paused → Run (resume). Sleeping → Wake
    /// (stage 7). Powered off or finished → load the config
    /// and run it (fresh boot).
    fn run_pause_toggle(&mut self) {
        if self.refuse_if_checkpoint_pending("run or pause") {
            return;
        }
        let name = self.active_config().name.clone();
        match self.active_state() {
            MachineState::Running => {
                self.send(Command::Pause);
                self.note_info(format!("Paused {name}."));
            }
            MachineState::Paused => {
                self.mark_checkpoint_dirty();
                self.send(Command::Run);
                self.note_info(format!("Running {name}."));
            }
            MachineState::Sleeping => {
                self.mark_checkpoint_dirty();
                self.send(Command::Wake);
                self.note_info(format!("Waking {name}…"));
            }
            MachineState::PoweredOff | MachineState::Finished => {
                if self.load_active(None) {
                    self.pending_run = true;
                    self.note_info(format!("Booting {name}…"));
                }
            }
        }
    }

    /// Toolbar Step: single-step a paused/running guest via
    /// the emulator thread, boot-then-step a powered-off one,
    /// and explain (note line) when stepping is not possible.
    fn step(&mut self) {
        if self.refuse_if_checkpoint_pending("step") {
            return;
        }
        match self.active_state() {
            MachineState::Paused | MachineState::Running => {
                self.mark_checkpoint_dirty();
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
            MachineState::Sleeping => {
                self.note_warn("Guest is sleeping — Wake it before stepping.");
            }
        }
    }

    /// Stage 7: Sleep / Power Off toolbar buttons. Sends the
    /// guest a virtio-input power/sleep key; the guest
    /// decides what it means (logind suspends / powers off,
    /// a guest with no handler ignores it). Never a host
    /// kill dressed as graceful — Stop is the plug-pull.
    fn power_request(&mut self, kind: PowerKeyKind) {
        if self.refuse_if_checkpoint_pending("send a power request") {
            return;
        }
        let name = self.active_config().name.clone();
        match self.loaded_mode {
            Some(EmuMode::System) | Some(EmuMode::Kernel) => {
                if kind == PowerKeyKind::Sleep && self.active_state() == MachineState::Sleeping {
                    self.note_info(format!("{name} is already sleeping — Wake resumes it."));
                    return;
                }
                if self.active_state() == MachineState::PoweredOff {
                    self.note_info(format!("{name} is powered off — Run boots it fresh."));
                    return;
                }
                self.mark_checkpoint_dirty();
                self.send(Command::PowerKey(kind));
                self.note_info(format!(
                    "{} requested for {name} — {} key sent to the guest; it decides \
                     (a guest with no handler ignores it; Stop is the plug-pull).",
                    match kind {
                        PowerKeyKind::Sleep => "Sleep",
                        PowerKeyKind::Power => "Power Off",
                    },
                    kind.label()
                ));
            }
            Some(EmuMode::User) => {
                self.note_warn(
                    "Power requests need a system-mode guest; the loaded guest is user-mode.",
                );
            }
            None => {
                self.note_warn(format!("{name} has no guest loaded — Run boots it first."));
            }
        }
    }

    /// Reset: boot the active machine's config fresh, staged
    /// halted. (The old shell's Reset reloaded the last load
    /// spec from thread memory; with machines, Reset means the
    /// machine as configured now — fresh files, current
    /// settings.)
    fn reset(&mut self) {
        if self.refuse_if_checkpoint_pending("reset") {
            return;
        }
        let name = self.active_config().name.clone();
        if self.load_active(None) {
            self.note_info(format!("Reset {name} — loaded fresh, staged."));
        }
    }

    /// Stop: halt and unload the guest. The configuration
    /// persists in the list and on disk; Run boots it fresh.
    /// Any debug stop armed (breakpoints, watchpoints, or a
    /// one-shot run-until)? While armed, system-mode runs
    /// step exactly with blocks/JIT off (stage 4).
    fn debug_armed(&self) -> bool {
        let (bps, wps) = self.debug.armed_count();
        bps + wps > 0 || self.run_until_armed
    }

    /// Config engine, effective engine, and why they differ
    /// — the one derivation the toolbar and Performance
    /// both read.
    fn engine_state(&self) -> (Engine, Engine, Option<EngineNote>) {
        let config = self.active_config().engine;
        let gdb_active = self.debug.gdb_state() != crate::panes::debug::GdbUiState::Off;
        // For a loaded system guest the thread's own engine
        // is the truth for what bulk runs use (it can lag
        // the config by one status round-trip after a
        // switch); otherwise the config is the base.
        let base = match self.loaded_mode {
            Some(EmuMode::System) | Some(EmuMode::Kernel) if self.status.loaded => {
                self.status.engine
            }
            _ => config,
        };
        let (effective, note) = effective_engine(
            base,
            self.loaded_mode,
            self.debug_armed(),
            gdb_active,
            rv_core::jit_backend_available(),
        );
        (config, effective, note)
    }

    /// Set the active machine's engine (toolbar dropdown and
    /// Hardware editor share this). Persists to the config
    /// and switches live on a loaded system guest — the
    /// thread applies `set_engine` between chunks, guest
    /// state carried over. The note states exactly what the
    /// switch does in the current state; it never claims
    /// JIT / JIT + diff is executing while breakpoints, a
    /// GDB session, user mode, or a missing native backend
    /// force the interpreter.
    fn set_engine(&mut self, engine: Engine) {
        if self.refuse_if_checkpoint_pending("change the engine") {
            return;
        }
        if self.active_config().engine == engine {
            return;
        }
        self.machines[self.active].config.engine = engine;
        self.persist();
        self.send(Command::SetEngine { engine });
        let gdb_active = self.debug.gdb_state() != crate::panes::debug::GdbUiState::Off;
        let mut note = match self.loaded_mode {
            None => format!(
                "Engine set to {} — applies when the machine loads.",
                engine.label()
            ),
            Some(EmuMode::User) => format!(
                "Engine set to {} — user mode always interprets; this applies to system-mode loads.",
                engine.label()
            ),
            Some(EmuMode::System) | Some(EmuMode::Kernel) => {
                if gdb_active {
                    format!(
                        "Engine set to {} — takes effect when the GDB session ends (exact stepping until then).",
                        engine.label()
                    )
                } else if self.debug_armed() {
                    format!(
                        "Engine set to {} — breakpoints armed keep exact stepping (interpreter) until disarmed.",
                        engine.label()
                    )
                } else {
                    format!(
                        "Engine switched to {} live — guest state carried over.",
                        engine.label()
                    )
                }
            }
        };
        if engine.is_diff() {
            note.push_str(
                " Diff checking runs at interpreter speed or slower;                  only JIT-compiled integer instructions are checked, fallback ops are not.",
            );
        }
        if engine.is_jit() && !rv_core::jit_backend_available() {
            note.push_str(
                " Native JIT backend is unavailable on this host, so the interpreter will execute.",
            );
        }
        self.note_info(note);
    }

    /// Safe with nothing loaded and safe twice.
    fn stop(&mut self) {
        if self.refuse_if_checkpoint_pending("stop") {
            return;
        }
        let name = self.active_config().name.clone();
        self.send(Command::Stop);
        self.loaded_mode = None;
        self.loaded_disk_path = None;
        self.checkpoint_current = self.checkpoint_store.current_id().map(str::to_string);
        self.checkpoint_dirty = false;
        self.status = StatusSnapshot::unloaded();
        self.serial.clear();
        self.console.clear();
        self.display.clear();
        self.display.disarm_keyboard();
        self.pending_run = false;
        self.pending_step = false;
        self.perf.reset(Instant::now());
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
        if self.refuse_if_checkpoint_pending("switch machines") {
            return;
        }
        if self.loaded_mode.is_some() {
            let current = self.active_config().name.clone();
            self.note_warn(format!(
                "Stop {current} before switching machines — one machine runs at a time."
            ));
            return;
        }
        self.active = index;
        self.persist();
        self.serial.clear();
        self.console.clear();
        self.display.clear();
        self.hardware.reset_transient();
        self.status = StatusSnapshot::unloaded();
        self.loaded_mode = None;
        self.loaded_disk_path = None;
        self.open_checkpoint_store();
        self.perf.reset(Instant::now());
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

    /// Create a machine from a complete config (the wizard's
    /// Save). It becomes active when switching is allowed;
    /// while a guest is loaded it is created but not selected
    /// (same rule as the rail).
    fn create_machine(&mut self, config: MachineConfig) {
        if self.refuse_if_checkpoint_pending("create a machine") {
            return;
        }
        let name = config.name.clone();
        let kind = config.kind;
        let has_program =
            !config.kernel_path.trim().is_empty() || !config.elf_path.trim().is_empty();
        self.machines.push(Machine::new(config));
        let index = self.machines.len() - 1;
        if self.loaded_mode.is_some() {
            self.persist();
            self.note_info(format!(
                "Created {name}. Stop {} to switch to it.",
                self.active_config().name
            ));
        } else {
            self.active = index;
            self.persist();
            self.hardware.reset_transient();
            self.open_checkpoint_store();
            self.view = PaneId::Hardware;
            self.note_info(if has_program {
                format!("Created {name} — Run boots it fresh.")
            } else {
                format!("Created {name} — set it up in Hardware, then Run.")
            });
        }
        self.log
            .info(format!("machine created: {name} ({})", kind.label()));
    }

    /// Save the wizard: validate the name once more (it was
    /// checked leaving step 1, but the list could only have
    /// changed via this dialog), delete a wizard-created disk
    /// image that different storage superseded, then create
    /// the machine with exactly the chosen settings. A
    /// checkpoint in flight keeps the wizard open with the
    /// refusal visible instead of losing the draft.
    fn wizard_save(&mut self) {
        let Some(DialogState::NewMachine(wizard)) = self.dialog.clone() else {
            return;
        };
        if let Some(pending) = &self.pending_checkpoint {
            if let Some(DialogState::NewMachine(w)) = &mut self.dialog {
                w.error = Some(format!(
                    "Cannot create a machine while {}.",
                    pending.label()
                ));
            }
            return;
        }
        if let Err(e) = machine::validate_name(&self.machines, &wizard.name, None) {
            if let Some(DialogState::NewMachine(w)) = &mut self.dialog {
                w.step = WizardStep::Name;
                w.error = Some(e);
            }
            return;
        }
        if let Some(path) = wizard.disk_to_delete(true) {
            match std::fs::remove_file(&path) {
                Ok(()) => self.log.info(format!(
                    "deleted wizard-created disk image {} — different storage was chosen",
                    path.display()
                )),
                Err(e) => self.log.warn(format!(
                    "cannot delete wizard-created disk image {}: {e}",
                    path.display()
                )),
            }
        }
        self.dialog = None;
        self.create_machine(wizard.config());
    }

    /// Cancel the wizard: creates nothing, and a disk image
    /// created in the storage step is deleted again (the
    /// storage step states this) so cancel leaves no files
    /// behind.
    fn wizard_cancel(&mut self) {
        if let Some(DialogState::NewMachine(wizard)) = self.dialog.take() {
            if let Some(path) = wizard.disk_to_delete(false) {
                match std::fs::remove_file(&path) {
                    Ok(()) => self.note_info(format!(
                        "New machine cancelled; created disk image {} deleted.",
                        path.display()
                    )),
                    Err(e) => self.note_warn(format!(
                        "New machine cancelled, but the created disk image {} \
                         could not be deleted: {e}",
                        path.display()
                    )),
                }
            }
        }
    }

    /// Rename the active machine and persist the list. The
    /// left rail, window titles and Hardware pane read the
    /// new name from the config; checkpoints follow the
    /// machine's stable id, so the tree is untouched.
    fn rename_active(&mut self, name: String) {
        if self.refuse_if_checkpoint_pending("rename the machine") {
            return;
        }
        let name = name.trim().to_string();
        let old = self.active_config().name.clone();
        self.machines[self.active].config.name = name.clone();
        self.persist();
        // Checkpoints are keyed by the machine's stable id,
        // not its name: the tree follows the rename untouched.
        self.note_info(format!(
            "Renamed {old} to {name}. Its {} checkpoint(s) stay with it.",
            self.checkpoint_store.records().len()
        ));
    }

    /// Delete the active machine, keeping its checkpoints on
    /// disk (the dialog default; the dialog path calls the
    /// disposition form directly).
    #[cfg(test)]
    fn delete_active(&mut self) {
        self.delete_active_with_checkpoints(false);
    }

    /// Delete the active machine (dialog already confirmed;
    /// the refusals happen before the dialog opens).
    /// Checkpoints are kept on disk unless the dialog's
    /// delete-checkpoints box was checked — either way the
    /// note states the count, size and location, so nothing
    /// vanishes silently. If checkpoint deletion fails, the
    /// machine deletion aborts with the error visible.
    fn delete_active_with_checkpoints(&mut self, delete_checkpoints: bool) {
        if self.refuse_if_checkpoint_pending("delete the machine") {
            return;
        }
        let config = self.active_config().clone();
        let include_legacy = !self.legacy_dir_shared(&config);
        let (count, bytes) = checkpoint_disk_usage(&self.config_dir(), &config, include_legacy);
        let checkpoint_dir = machine_checkpoint_dir(&self.config_dir(), &config);
        let disposition = if delete_checkpoints {
            match delete_machine_checkpoints(&self.config_dir(), &config, include_legacy) {
                Ok((deleted, deleted_bytes)) => format!(
                    " Its {deleted} checkpoint file(s) ({}) were deleted too.",
                    format_size(deleted_bytes)
                ),
                Err(e) => {
                    self.note_error(format!(
                        "cannot delete checkpoints for {}: {e} — machine not deleted",
                        config.name
                    ));
                    return;
                }
            }
        } else if count > 0 {
            format!(
                " Its {count} checkpoint file(s) ({}) are kept on disk in {} \
                 (not attached to any machine).",
                format_size(bytes),
                checkpoint_dir.display()
            )
        } else {
            " It had no checkpoints.".to_string()
        };
        let removed = self.machines.remove(self.active);
        if self.active >= self.machines.len() {
            self.active = self.machines.len() - 1;
        }
        self.persist();
        self.serial.clear();
        self.console.clear();
        self.display.clear();
        self.hardware.reset_transient();
        self.status = StatusSnapshot::unloaded();
        self.loaded_mode = None;
        self.loaded_disk_path = None;
        self.open_checkpoint_store();
        self.perf.reset(Instant::now());
        self.note_info(format!(
            "Deleted machine {}.{}",
            removed.config.name, disposition
        ));
    }

    /// Why the active machine cannot be deleted right now, if
    /// it cannot: the last machine stays, and a loaded guest's
    /// machine stays until Stop.
    fn delete_refusal(&self) -> Option<String> {
        if let Some(pending) = &self.pending_checkpoint {
            return Some(format!(
                "Cannot delete the machine while {}.",
                pending.label()
            ));
        }
        if self.machines.len() == 1 {
            return Some("The last machine cannot be deleted.".to_string());
        }
        if self.loaded_mode.is_some() {
            return Some(format!(
                "Stop {} before deleting it.",
                self.active_config().name
            ));
        }
        None
    }

    /// The window title text: `risky — <machine> (<state>)`,
    /// as the mockup draws it. One source for the WM title
    /// (`sync_header_title`) and the heading rendered in the
    /// title bar row itself (`header_start`).
    fn header_title_text(&self) -> String {
        format!(
            "risky — {} ({})",
            self.active_config().name,
            self.active_state().label()
        )
    }

    /// Keep the header-bar title in sync with
    /// `header_title_text`.
    fn sync_header_title(&mut self) {
        let title = self.header_title_text();
        if title != self.header_title {
            self.header_title = title.clone();
            self.set_header_title(title);
        }
    }

    /// Settings for a detached pane window: client-decorated
    /// (`decorations: false`, the project spec 2026-12-16) so the
    /// `widget::header_bar()` row in `detached_view` IS the
    /// title bar — the pane's tab label, machine, Dock back
    /// button and window controls sit in the title bar row
    /// itself, not in a strip below a server-drawn (KWin)
    /// title bar. Resizable; sizes follow the mockup's
    /// floating windows; the Display keeps its 1024×768
    /// guest-frame size from before stage 2.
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
            decorations: false,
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
            self.display_fullscreen = false;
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
            self.display_fullscreen = false;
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
/// borderless: detached windows are client-decorated with
/// their own `header_bar()` title bar, and a rounded
/// container would leave transparent slivers in the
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

/// A Save file-dialog task (stage 7): the native save
/// picker via the xdg-portal file chooser, then the bytes
/// are written async. Cancelled = nothing written, noted;
/// failed = noted with the reason. The dialog never
/// overwrites silently — the portal's own replace prompt
/// is the guard, same as any desktop save.
fn save_task(
    what: &'static str,
    title: &'static str,
    file_name: &'static str,
    filter_name: &'static str,
    globs: &'static [&'static str],
    bytes: Vec<u8>,
) -> Task<Message> {
    cosmic::task::future(async move {
        use cosmic::dialog::file_chooser::{self, FileFilter};
        let mut filter = FileFilter::new(filter_name);
        for glob in globs {
            filter = filter.glob(glob);
        }
        let dialog = file_chooser::save::Dialog::new()
            .title(title.to_string())
            .file_name(file_name.to_string())
            .filter(filter)
            .filter(FileFilter::new("All files").glob("*"));
        match dialog.save_file().await {
            Ok(response) => match response.url() {
                Some(url) => match url.to_file_path() {
                    // std write: pane text / one PPM frame,
                    // small enough not to need a tokio dep.
                    Ok(path) => match std::fs::write(&path, &bytes) {
                        Ok(()) => Message::SavePicked {
                            what,
                            path: Some(path.to_string_lossy().into_owned()),
                        },
                        Err(e) => Message::SaveFailed {
                            what,
                            why: format!("cannot write {}: {e}", path.display()),
                        },
                    },
                    Err(()) => Message::SaveFailed {
                        what,
                        why: format!("{url} is not a local file"),
                    },
                },
                None => Message::SavePicked { what, path: None },
            },
            Err(file_chooser::Error::Cancelled) => Message::SavePicked { what, path: None },
            Err(why) => Message::SaveFailed {
                what,
                why: format!("{why}"),
            },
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
        // Only the main window opens at startup, with the
        // Display attached in its title-bar tab like every
        // other pane (on-box report, 2026-12-12 — it used to start
        // detached QEMU-style). No pane window is spawned
        // here; detaching by hand opens one later through
        // the usual path.
        // Stage 5: the active machine's checkpoint tree.
        let checkpoint_store = CheckpointStore::open(
            config_path
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".")),
            &loaded.machines[loaded.active].config,
        );
        let checkpoint_current = checkpoint_store.current_id().map(str::to_string);
        let mut snapshots = SnapshotsPane::new();
        snapshots.set_name_draft(checkpoint_store.suggested_name(now_unix_ms()));
        snapshots.sync_selection(&checkpoint_store);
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
            console: ConsolePane::console(),
            display: DisplayPane::new(),
            display_fullscreen: false,
            serial: SerialPane::serial(),
            log: LogPane::new(),
            debug: DebugPane::new(),
            hardware: HardwarePane::new(),
            snapshots,
            performance: PerformancePane::new(),
            checkpoint_store,
            checkpoint_current,
            checkpoint_dirty: false,
            pending_checkpoint: None,
            loaded_disk_path: None,
            pending_loaded_disk_path: None,
            dialog: None,
            pending_run: false,
            pending_step: false,
            pending_run_until: None,
            pending_debug_step: None,
            gdb_detach,
            perf: PerfTracker::new(Instant::now()),
            run_until_armed: false,
            homes: PaneHomes::startup(),
            pane_windows: Vec::new(),
            hovered_tab: None,
            tab_drag: None,
            main_cursor: None,
            header_title: String::new(),
            titles_machine: String::new(),
        };
        if let Some(warning) = loaded.warning {
            app.note_warn(warning);
        }
        if let Some(warning) = app.checkpoint_store.warning().map(str::to_string) {
            app.log.warn(format!("checkpoints: {warning}"));
        }
        app.log.info(format!(
            "machines loaded from {} ({} machine(s), active: {})",
            app.config_path.display(),
            app.machines.len(),
            app.active_config().name
        ));
        app.sync_header_title();
        app.titles_machine = app.active_config().name.clone();
        (app, cosmic::command::set_theme(theme::risky_theme()))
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

    /// Window title in the title bar row itself, left of the
    /// tabs (the project spec, 2026-12-16: tabs in the very top
    /// title bar, same row as the window title and close
    /// button). libcosmic's header bar renders its centre
    /// title only when the centre region is empty — with the
    /// tab strip in `header_center` the title text never
    /// appeared in the row at all — so the title is drawn
    /// here as a heading, like RustyIDE's title bar.
    fn header_start(&self) -> Vec<Element<'_, Self::Message>> {
        vec![widget::text::heading(self.header_title_text()).into()]
    }

    /// Title-bar tabs: the docked title panes, each
    /// detachable (drag down, double-click, or ↗), in the
    /// title bar row between the window title
    /// (`header_start`) and the mode pill + window controls
    /// (`header_end`).
    fn header_center(&self) -> Vec<Element<'_, Self::Message>> {
        vec![self.title_tab_strip()]
    }

    /// Mode pill: privilege · paging of the current hart;
    /// sleeping / powered-off say so plainly (stage 7).
    fn header_end(&self) -> Vec<Element<'_, Self::Message>> {
        let text = if self.active_state() == MachineState::Sleeping {
            "sleeping · suspended to RAM".to_string()
        } else if self.status.loaded && self.status.powered_off {
            "powered off · guest shutdown".to_string()
        } else if self.status.loaded {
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
                    widget::text(self.perf.mips_label(state == MachineState::Running))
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
                    indicator("CON", devices.console),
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
            Some(DialogState::NewMachine(wizard)) => Some(self.wizard_dialog(wizard)),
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
            Some(DialogState::DeleteConfirm {
                delete_checkpoints,
                checkpoint_count,
                checkpoint_bytes,
            }) => {
                let body = if *checkpoint_count > 0 {
                    format!(
                        "The machine configuration is removed from the list. \
                         Disk images and kernel files on disk are not touched. \
                         Its {checkpoint_count} checkpoint file(s) ({}) are kept \
                         on disk in {} unless you check the box below — kept \
                         checkpoints are not attached to any machine afterwards.",
                        format_size(*checkpoint_bytes),
                        self.checkpoint_store.dir().display()
                    )
                } else {
                    "The machine configuration is removed from the list. \
                     Disk images and kernel files on disk are not touched. \
                     It has no checkpoints."
                        .to_string()
                };
                let mut dialog = widget::dialog()
                    .title(format!("Delete {}?", self.active_config().name))
                    .body(body)
                    .primary_action(
                        widget::button::text("Delete machine")
                            .class(cosmic::theme::Button::Destructive)
                            .on_press(Message::DialogConfirm),
                    )
                    .secondary_action(
                        widget::button::text("Cancel").on_press(Message::DialogCancel),
                    );
                if *checkpoint_count > 0 {
                    dialog = dialog.control(
                        widget::row(vec![
                            widget::checkbox(*delete_checkpoints)
                                .on_toggle(Message::DialogDeleteCheckpoints)
                                .into(),
                            widget::text("Also delete its checkpoints").into(),
                        ])
                        .spacing(8),
                    );
                }
                Some(dialog.into())
            }
            Some(DialogState::CheckpointDelete { name, children, .. }) => Some(
                widget::dialog()
                    .title(format!("Delete checkpoint '{name}'?"))
                    .body(format!(
                        "The checkpoint node and its .snap file are removed.{} \
                         This cannot be undone.",
                        if *children > 0 {
                            format!(
                                " Its {children} child checkpoint(s) re-parent to \
                                 this checkpoint's parent, so the tree stays valid."
                            )
                        } else {
                            String::new()
                        }
                    ))
                    .primary_action(
                        widget::button::text("Delete checkpoint")
                            .class(cosmic::theme::Button::Destructive)
                            .on_press(Message::DialogConfirm),
                    )
                    .secondary_action(
                        widget::button::text("Cancel").on_press(Message::DialogCancel),
                    )
                    .into(),
            ),
            Some(DialogState::CheckpointRestore { name, .. }) => Some(
                widget::dialog()
                    .title(format!("Restore checkpoint '{name}'?"))
                    .body(
                        "The loaded guest has run on from its parent checkpoint; \
                         that diverged state is not saved anywhere and will be \
                         gone. Take a checkpoint first if you want to keep it. \
                         The guest lands paused at the checkpoint.",
                    )
                    .primary_action(
                        widget::button::text("Restore checkpoint")
                            .class(cosmic::theme::Button::Suggested)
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
    /// same view as its tab, under its own title bar row
    /// (tab label, machine, Dock back, window controls).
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
    /// The New Machine wizard dialog: the project's stepped flow —
    /// name, kernel picker, storage (existing or create),
    /// harts + RAM, Save. Step indicator and Back ride in
    /// the controls; Continue/Save and Cancel are the dialog
    /// actions. Steps 2–4 skip cleanly (Continue with
    /// nothing picked); everything stays editable later in
    /// Hardware.
    fn wizard_dialog<'a>(&'a self, wizard: &'a Wizard) -> Element<'a, Message> {
        use crate::panes::hardware::{disk_facts, DiskFacts};

        fn hint<'a>(text: &str) -> Element<'a, Message> {
            widget::text(text.to_string())
                .size(12)
                .class(theme::text_color(theme::APP_MUTED))
                .into()
        }
        fn labeled<'a>(label: &'static str, field: Element<'a, Message>) -> Element<'a, Message> {
            widget::row(vec![
                widget::text(label)
                    .size(13)
                    .class(theme::text_color(theme::APP_MUTED))
                    .width(Length::Fixed(110.0))
                    .into(),
                field,
            ])
            .spacing(8)
            .align_y(cosmic::iced::Alignment::Center)
            .into()
        }
        fn file_facts_line<'a>(path: &str, what: &str) -> Option<Element<'a, Message>> {
            match disk_facts(path) {
                DiskFacts::None => None,
                DiskFacts::Missing => Some(
                    widget::text(format!(
                        "File not found — the load will fail until the {what} path is fixed."
                    ))
                    .size(12)
                    .class(theme::text_color(theme::AMBER_TEXT))
                    .into(),
                ),
                DiskFacts::Present { bytes, sectors } => {
                    Some(hint(&format!("{bytes} bytes · {sectors} sectors (512 B)")))
                }
            }
        }

        let step = wizard.step;
        let mut header: Vec<Element<'_, Message>> = vec![widget::text(format!(
            "Step {} of {} — {}",
            step.number(),
            WizardStep::ALL.len(),
            step.title()
        ))
        .size(13)
        .class(theme::text_color(theme::MINT))
        .into()];
        if step.back().is_some() {
            header.push(
                widget::button::text("← Back")
                    .on_press(Message::WizardBack)
                    .into(),
            );
        }
        let mut controls: Vec<Element<'_, Message>> = vec![widget::row(header)
            .spacing(12)
            .align_y(cosmic::iced::Alignment::Center)
            .into()];

        let body = match step {
            WizardStep::Name => {
                controls.push(
                    widget::text_input("machine name", wizard.name.as_str())
                        .on_input(Message::DialogNameChanged)
                        .on_submit(|_| Message::WizardNext)
                        .into(),
                );
                controls.push(hint(
                    "The name appears in the machine list, window title, Hardware and logs.",
                ));
                "Name your machine."
            }
            WizardStep::Kernel => {
                controls.push(labeled(
                    "Kernel:",
                    widget::row(vec![
                        widget::text_input(
                            "optional /path/to/vmlinux or Image",
                            wizard.kernel_path.as_str(),
                        )
                        .on_input(Message::WizardKernelPathChanged)
                        .width(Length::Fill)
                        .into(),
                        widget::button::text("Browse...")
                            .on_press(Message::WizardBrowseKernel)
                            .into(),
                    ])
                    .spacing(8)
                    .into(),
                ));
                if let Some(line) = file_facts_line(&wizard.kernel_path, "kernel") {
                    controls.push(line);
                }
                controls.push(hint(
                    "Linux kernel (vmlinux or flat Image) — RustOS and RustV load this way \
                     too. Skip to set it later in Hardware → Boot, where the load kind \
                     (user / bare-metal ELF) can also change.",
                ));
                "Pick the kernel this machine boots."
            }
            WizardStep::Storage => {
                controls.push(
                    widget::row(
                        StorageMode::ALL
                            .iter()
                            .map(|&mode| {
                                widget::button::text(mode.label())
                                    .class(theme::tab_class(wizard.storage_mode == mode))
                                    .on_press(Message::WizardStorageMode(mode))
                                    .into()
                            })
                            .collect::<Vec<Element<'_, Message>>>(),
                    )
                    .spacing(6)
                    .into(),
                );
                match wizard.storage_mode {
                    StorageMode::None => {
                        controls.push(hint(
                            "No disk — the virtio-blk slot stays empty and guest reads \
                             fail. You can add one later in Hardware → Storage.",
                        ));
                    }
                    StorageMode::Existing => {
                        controls.push(labeled(
                            "Disk image:",
                            widget::row(vec![
                                widget::text_input("/path/to/disk.img", wizard.disk_path.as_str())
                                    .on_input(Message::WizardDiskPathChanged)
                                    .width(Length::Fill)
                                    .into(),
                                widget::button::text("Browse...")
                                    .on_press(Message::WizardBrowseDisk)
                                    .into(),
                            ])
                            .spacing(8)
                            .into(),
                        ));
                        if let Some(line) = file_facts_line(&wizard.disk_path, "disk") {
                            controls.push(line);
                        }
                    }
                    StorageMode::Create => {
                        let size_index = crate::wizard::DISK_SIZE_STEPS_MB
                            .iter()
                            .position(|&mb| mb == wizard.disk_size_mb)
                            .unwrap_or(3);
                        controls.push(labeled(
                            "New image:",
                            widget::row(vec![
                                widget::text_input("disk.img", wizard.disk_name.as_str())
                                    .on_input(Message::WizardDiskNameChanged)
                                    .width(Length::Fill)
                                    .into(),
                                widget::dropdown(
                                    crate::wizard::DISK_SIZE_LABELS,
                                    Some(size_index),
                                    Message::WizardDiskSizeSelected,
                                )
                                .width(Length::Fixed(110.0))
                                .into(),
                                widget::button::text("Create")
                                    .on_press(Message::WizardCreateDisk)
                                    .into(),
                            ])
                            .spacing(8)
                            .align_y(cosmic::iced::Alignment::Center)
                            .into(),
                        ));
                        controls.push(hint(&format!(
                            "Created in {} as a fresh raw image (all zeros). An existing \
                             file is never overwritten.",
                            self.config_dir().join("disks").display()
                        )));
                        match &wizard.created_disk {
                            Some(created) => controls.push(
                                widget::text(format!(
                                    "Created {} ({}). It is deleted again if you cancel \
                                     or choose different storage.",
                                    created.path.display(),
                                    crate::wizard::size_label(created.size_mb)
                                ))
                                .size(12)
                                .class(theme::text_color(theme::MINT))
                                .into(),
                            ),
                            None => controls.push(hint(
                                "Nothing is created until you press Create; Continue \
                                 without creating saves the machine with no disk.",
                            )),
                        }
                    }
                }
                "Give the machine a disk, or skip."
            }
            WizardStep::HartsRam => {
                controls.push(labeled(
                    "Hart count:",
                    widget::row(vec![
                        widget::spin_button(
                            wizard.harts.to_string(),
                            wizard.harts,
                            1,
                            1,
                            16,
                            Message::WizardHartsChanged,
                        )
                        .into(),
                        widget::text("1–16; secondary harts start via SBI HSM")
                            .size(12)
                            .class(theme::text_color(theme::APP_MUTED))
                            .into(),
                    ])
                    .spacing(8)
                    .align_y(cosmic::iced::Alignment::Center)
                    .into(),
                ));
                let max_idx = self.ram_steps.len().saturating_sub(1) as u32;
                let index =
                    HardwarePane::ram_index_for(&self.ram_steps, wizard.ram_mb).min(max_idx);
                controls.push(labeled(
                    "Guest RAM:",
                    widget::row(vec![
                        widget::slider(0..=max_idx, index, Message::WizardRamSliderChanged)
                            .step(1u32)
                            .width(Length::Fixed(220.0))
                            .into(),
                        widget::text(host_ram::ram_label(wizard.ram_mb)).into(),
                    ])
                    .spacing(8)
                    .align_y(cosmic::iced::Alignment::Center)
                    .into(),
                ));
                match self.host_ram_mb {
                    Some(total) => {
                        let preserved = host_ram::preserved_for_host_mb(total, wizard.ram_mb);
                        controls.push(hint(&format!(
                            "Host total {} · preserved {} for the host (keeps at least \
                             {} — max(2 GiB, 25%)) · max guest {}",
                            host_ram::ram_label(total),
                            host_ram::ram_label(preserved),
                            host_ram::ram_label(host_ram::reserve_mb(total)),
                            host_ram::ram_label(host_ram::max_guest_mb(total))
                        )));
                    }
                    None => controls.push(hint("Host total unknown — slider capped at 4 GiB.")),
                }
                controls.push(hint(&wizard.summary()));
                "How big is the machine? Save creates it with exactly these settings."
            }
        };

        if let Some(error) = &wizard.error {
            controls.push(
                widget::text(error.clone())
                    .class(theme::text_color(theme::RED))
                    .into(),
            );
        }
        let primary = if step.is_last() {
            widget::button::text("Save")
                .class(cosmic::theme::Button::Suggested)
                .on_press(Message::WizardSave)
        } else {
            widget::button::text("Continue")
                .class(cosmic::theme::Button::Suggested)
                .on_press(Message::WizardNext)
        };
        let mut dialog = widget::dialog()
            .title("New machine")
            .body(body)
            .primary_action(primary)
            .secondary_action(widget::button::text("Cancel").on_press(Message::DialogCancel));
        for control in controls {
            dialog = dialog.control(control);
        }
        dialog.into()
    }

    fn update_inner(&mut self, message: Message) -> Task<Message> {
        if self.pending_checkpoint.is_some()
            && matches!(
                message,
                Message::RunPauseToggle
                    | Message::Step
                    | Message::Reset
                    | Message::Stop
                    | Message::SleepRequest
                    | Message::PowerOffRequest
                    | Message::SelectMachine(_)
                    | Message::NewMachine
                    | Message::ElfFilePicked(_)
                    | Message::KernelFilePicked(_)
                    | Message::InitrdFilePicked(_)
                    | Message::DiskFilePicked(_)
                    | Message::EngineSelected(_)
            )
        {
            self.refuse_if_checkpoint_pending("do that");
            return Task::none();
        }
        match message {
            Message::Poll => {
                self.perf.tick(Instant::now());
                let effects = self.drain_events();
                let mut tasks = Vec::new();
                // Follow the tail only while the pane is
                // pinned to the bottom: a user who scrolled
                // up to read earlier output must not be
                // yanked back down by new output.
                if effects.serial_grew && self.serial.pinned_to_bottom() {
                    tasks.push(snap_to(
                        WidgetId::new(crate::panes::serial::SCROLL_ID),
                        RelativeOffset::END.into(),
                    ));
                }
                if effects.console_grew && self.console.pinned_to_bottom() {
                    tasks.push(snap_to(
                        WidgetId::new(crate::panes::console::SCROLL_ID),
                        RelativeOffset::END.into(),
                    ));
                }
                if effects.log_grew && self.log.pinned_to_bottom() {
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
            Message::SleepRequest => {
                self.power_request(PowerKeyKind::Sleep);
                Task::none()
            }
            Message::PowerOffRequest => {
                self.power_request(PowerKeyKind::Power);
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
            Message::EngineSelected(index) => {
                self.set_engine(Engine::from_index(index));
                Task::none()
            }
            Message::SelectMachine(index) => {
                self.select_machine(index);
                Task::none()
            }
            Message::NewMachine => {
                self.dialog = Some(DialogState::NewMachine(Wizard::new(&self.machines)));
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
                    if pane == PaneId::Snapshots && self.pending_checkpoint.is_none() {
                        self.checkpoint_store.refresh();
                        self.snapshots.sync_selection(&self.checkpoint_store);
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
            // Title-bar controls of a detached pane window act
            // on that window only; a stale message for a pane
            // that already docked is a no-op, never a main
            // window action.
            Message::PaneWindowDrag(pane) => match self.window_for(pane) {
                Some(id) => window::drag(id),
                None => Task::none(),
            },
            Message::PaneWindowToggleMaximize(pane) => match self.window_for(pane) {
                Some(id) => window::toggle_maximize(id),
                None => Task::none(),
            },
            Message::PaneWindowMinimize(pane) => match self.window_for(pane) {
                Some(id) => window::minimize(id, true),
                None => Task::none(),
            },
            Message::DialogNameChanged(name) => {
                match &mut self.dialog {
                    Some(DialogState::NewMachine(wizard)) => {
                        wizard.name = name;
                        wizard.error = None;
                    }
                    Some(DialogState::Rename { name: n, error }) => {
                        *n = name;
                        *error = None;
                    }
                    _ => {}
                }
                Task::none()
            }
            Message::WizardBack => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    wizard.back();
                }
                Task::none()
            }
            Message::WizardNext => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    let _ = wizard.advance(&self.machines);
                }
                Task::none()
            }
            Message::WizardSave => {
                self.wizard_save();
                Task::none()
            }
            Message::WizardKernelPathChanged(v) => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    wizard.kernel_path = v;
                }
                Task::none()
            }
            Message::WizardBrowseKernel => browse_task(
                "Choose a Linux kernel",
                "Kernel files",
                &["*vmlinux*", "*.elf", "*.bin", "Image*"],
                Message::WizardKernelPicked,
                Message::WizardKernelDialogFailed,
            ),
            Message::WizardKernelPicked(picked) => {
                // Draft only — never loads into the active
                // machine; ignored if the wizard closed while
                // the picker was open.
                if let (Some(path), Some(DialogState::NewMachine(wizard))) =
                    (picked, &mut self.dialog)
                {
                    wizard.kernel_path = path;
                }
                Task::none()
            }
            Message::WizardKernelDialogFailed(why) => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    wizard.error = Some(format!("file dialog failed: {why}"));
                }
                Task::none()
            }
            Message::WizardStorageMode(mode) => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    wizard.storage_mode = mode;
                    wizard.error = None;
                }
                Task::none()
            }
            Message::WizardDiskPathChanged(v) => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    wizard.disk_path = v;
                }
                Task::none()
            }
            Message::WizardBrowseDisk => browse_task(
                "Choose a disk image",
                "Disk images",
                &["*.img", "*.raw", "*.bin"],
                Message::WizardDiskPicked,
                Message::WizardDiskDialogFailed,
            ),
            Message::WizardDiskPicked(picked) => {
                if let (Some(path), Some(DialogState::NewMachine(wizard))) =
                    (picked, &mut self.dialog)
                {
                    wizard.disk_path = path;
                }
                Task::none()
            }
            Message::WizardDiskDialogFailed(why) => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    wizard.error = Some(format!("file dialog failed: {why}"));
                }
                Task::none()
            }
            Message::WizardDiskNameChanged(v) => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    wizard.disk_name = v;
                    wizard.disk_name_edited = true;
                    wizard.error = None;
                }
                Task::none()
            }
            Message::WizardDiskSizeSelected(index) => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    if let Some(&mb) = crate::wizard::DISK_SIZE_STEPS_MB.get(index) {
                        wizard.disk_size_mb = mb;
                    }
                }
                Task::none()
            }
            Message::WizardCreateDisk => {
                let disks_dir = self.config_dir().join("disks");
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    match wizard.create_disk(&disks_dir) {
                        Ok(created) => self.log.info(format!(
                            "created disk image {} ({}) for the new machine",
                            created.path.display(),
                            crate::wizard::size_label(created.size_mb)
                        )),
                        Err(e) => self.log.warn(format!("disk image not created: {e}")),
                    }
                }
                Task::none()
            }
            Message::WizardHartsChanged(harts) => {
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    wizard.harts = harts.clamp(1, 16);
                }
                Task::none()
            }
            Message::WizardRamSliderChanged(idx) => {
                // No guest behind the wizard: the draft size
                // follows the thumb directly (Hardware writes
                // on release only because release reloads).
                let max = self.ram_steps.len().saturating_sub(1) as u32;
                if let Some(DialogState::NewMachine(wizard)) = &mut self.dialog {
                    if let Some(&mb) = self.ram_steps.get(idx.min(max) as usize) {
                        wizard.ram_mb = mb;
                    }
                }
                Task::none()
            }
            Message::DialogConfirm => {
                match self.dialog.clone() {
                    // The wizard has its own Next/Save messages;
                    // DialogConfirm never creates a machine.
                    Some(DialogState::NewMachine(_)) => {}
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
                    Some(DialogState::DeleteConfirm {
                        delete_checkpoints, ..
                    }) => {
                        self.dialog = None;
                        self.delete_active_with_checkpoints(delete_checkpoints);
                    }
                    Some(DialogState::CheckpointDelete { id, name, .. }) => {
                        self.dialog = None;
                        match self.checkpoint_store.delete(&id) {
                            Ok(_) => {
                                if self.checkpoint_current.as_deref() == Some(id.as_str()) {
                                    self.checkpoint_current =
                                        self.checkpoint_store.current_id().map(str::to_string);
                                    // The guest no longer sits on
                                    // a checkpoint node.
                                    self.checkpoint_dirty = self.loaded_mode.is_some();
                                }
                                self.snapshots.sync_selection(&self.checkpoint_store);
                                let msg = format!(
                                    "Checkpoint '{name}' deleted; children re-parented. {} checkpoint(s), {} on disk.",
                                    self.checkpoint_store.records().len(),
                                    format_size(self.checkpoint_store.total_size_bytes())
                                );
                                self.snapshots.set_notice(Some(msg.clone()));
                                self.note_info(msg);
                            }
                            Err(e) => {
                                self.snapshots.set_notice(Some(e.clone()));
                                self.note_error(e);
                            }
                        }
                    }
                    Some(DialogState::CheckpointRestore { id, .. }) => {
                        self.dialog = None;
                        self.restore_checkpoint(id, true);
                    }
                    None => {}
                }
                Task::none()
            }
            Message::DialogCancel => {
                if matches!(self.dialog, Some(DialogState::NewMachine(_))) {
                    self.wizard_cancel();
                } else {
                    self.dialog = None;
                }
                Task::none()
            }
            Message::DialogDeleteCheckpoints(delete) => {
                if let Some(DialogState::DeleteConfirm {
                    delete_checkpoints, ..
                }) = &mut self.dialog
                {
                    *delete_checkpoints = delete;
                }
                Task::none()
            }
            Message::Display(msg) => match self.display.update(msg) {
                Some(crate::panes::display::Action::InputEvents(events)) => {
                    if self.refuse_if_checkpoint_pending("send guest input") {
                        return Task::none();
                    }
                    self.mark_checkpoint_dirty();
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
                Some(crate::panes::display::Action::SaveScreenshot(ppm)) => save_task(
                    "screenshot (PPM)",
                    "Save screenshot",
                    "screenshot.ppm",
                    "PPM images",
                    &["*.ppm"],
                    ppm,
                ),
                Some(crate::panes::display::Action::ScreenshotUnavailable) => {
                    self.note_warn(
                        "No frame to screenshot yet — load a guest and let it paint first.",
                    );
                    Task::none()
                }
                Some(crate::panes::display::Action::ToggleFullscreen) => {
                    self.toggle_display_fullscreen()
                }
                None => Task::none(),
            },
            Message::Console(msg) => match self.console.update(msg) {
                Some(crate::panes::console::Action::SendBytes(bytes)) => {
                    if !self.refuse_if_checkpoint_pending("send guest input") {
                        self.mark_checkpoint_dirty();
                        self.send(Command::ConsoleInput(bytes));
                    }
                    Task::none()
                }
                Some(crate::panes::console::Action::Save(text)) => save_task(
                    "console output",
                    "Save console output",
                    "console.txt",
                    "Text files",
                    &["*.txt", "*.log"],
                    text.into_bytes(),
                ),
                None => Task::none(),
            },
            Message::Serial(msg) => match self.serial.update(msg) {
                Some(crate::panes::serial::Action::SendBytes(bytes)) => {
                    if !self.refuse_if_checkpoint_pending("send guest input") {
                        self.mark_checkpoint_dirty();
                        self.send(Command::InputBytes(bytes));
                    }
                    Task::none()
                }
                Some(crate::panes::serial::Action::Save(text)) => save_task(
                    "serial output",
                    "Save serial output",
                    "serial.txt",
                    "Text files",
                    &["*.txt", "*.log"],
                    text.into_bytes(),
                ),
                None => Task::none(),
            },
            Message::Log(msg) => match self.log.update(msg) {
                Some(crate::panes::log::Action::Monitor(text)) => {
                    self.monitor_line(text);
                    Task::none()
                }
                Some(crate::panes::log::Action::Save(text)) => save_task(
                    "emulator log",
                    "Save emulator log",
                    "emulator-log.txt",
                    "Text files",
                    &["*.txt", "*.log"],
                    text.into_bytes(),
                ),
                None => Task::none(),
            },
            Message::Debug(msg) => {
                self.debug_message(msg);
                Task::none()
            }
            Message::Hardware(msg) => self.hardware_message(msg),
            Message::Performance(msg) => match msg {},
            Message::Snapshots(msg) => {
                self.snapshots_message(msg);
                Task::none()
            }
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
            Message::SavePicked { what, path } => {
                match path {
                    Some(path) => self.note_info(format!("Saved {what} to {path}.")),
                    None => self.note_info(format!("Save {what} cancelled — nothing written.")),
                }
                Task::none()
            }
            Message::SaveFailed { what, why } => {
                self.note_error(format!("save {what} failed: {why}"));
                Task::none()
            }
        }
    }

    /// Stage 7: Display fullscreen toggle. Targets the
    /// detached Display window when it is out, else the
    /// main window. The compositor has the final say on
    /// Wayland; the shell tracks what it asked for and the
    /// button label follows that.
    fn toggle_display_fullscreen(&mut self) -> Task<Message> {
        let target = self
            .window_for(PaneId::Display)
            .or_else(|| self.core.main_window_id());
        match target {
            Some(id) => {
                self.display_fullscreen = !self.display_fullscreen;
                let mode = if self.display_fullscreen {
                    window::Mode::Fullscreen
                } else {
                    window::Mode::Windowed
                };
                self.note_info(if self.display_fullscreen {
                    "Display fullscreen — the Fullscreen button (or docking) exits."
                } else {
                    "Display windowed."
                });
                window::set_mode(id, mode)
            }
            None => {
                self.note_warn("No Display window to fullscreen yet.");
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
                    if self.pending_checkpoint.is_some() {
                        return Task::none();
                    }
                    self.mark_checkpoint_dirty();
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
                    if self.refuse_if_checkpoint_pending("run until") {
                        return;
                    }
                    self.mark_checkpoint_dirty();
                    self.run_until_armed = true;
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
                MachineState::Sleeping => {
                    self.note_warn("Guest is sleeping — Wake it before running.");
                }
            },
            Some(Action::StepHart(hart)) => match self.active_state() {
                MachineState::Paused | MachineState::Running => {
                    if self.refuse_if_checkpoint_pending("step a hart") {
                        return;
                    }
                    self.mark_checkpoint_dirty();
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
                MachineState::Sleeping => {
                    self.note_warn("Guest is sleeping — Wake it before stepping.");
                }
            },
            Some(Action::RequestSnapshot) => self.request_debug_snapshot(),
            Some(Action::AttachGdb(port)) => {
                if self.refuse_if_checkpoint_pending("attach GDB") {
                    return;
                }
                if self.loaded_mode.is_some() {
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

    /// One Emulator Log monitor line (stage 4). `savevm` and
    /// `checkpoints` are routed here because they need the
    /// machine's checkpoint index; they share the Snapshots
    /// tab's exact take/list paths, so monitor and GUI always
    /// agree. Everything else goes to the thread.
    fn monitor_line(&mut self, text: String) {
        self.log.info(format!("(risky) {text}"));
        let parts: Vec<&str> = text.split_whitespace().collect();
        match parts.as_slice() {
            ["savevm", name] => {
                self.take_checkpoint((*name).to_string(), true);
            }
            ["savevm", ..] => {
                self.log
                    .error("error: usage: savevm <name> (letters, digits, - _ .)");
            }
            ["checkpoints"] | ["info", "checkpoints"] => {
                for line in self.checkpoint_list_lines() {
                    self.log.info(line);
                }
            }
            _ => {
                self.send(Command::Monitor {
                    hart: self.debug.hart(),
                    text,
                });
            }
        }
    }

    /// Hardware form edits: apply to the active config and
    /// persist. Settings apply at next load, except the disk
    /// pick and RAM release reload behaviors (preserved).
    fn hardware_message(&mut self, msg: crate::panes::hardware::Message) -> Task<Message> {
        use crate::panes::hardware::Message as Hw;
        // Config edits wait for an in-flight checkpoint: the
        // completion adopts/records against this config.
        if !matches!(msg, Hw::NodeSelected(_))
            && self.refuse_if_checkpoint_pending("edit the machine")
        {
            return Task::none();
        }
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
                // Same live switch as the toolbar dropdown.
                self.set_engine(Engine::from_index(index));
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
                    None => {
                        let config = self.active_config().clone();
                        let include_legacy = !self.legacy_dir_shared(&config);
                        let (checkpoint_count, checkpoint_bytes) =
                            checkpoint_disk_usage(&self.config_dir(), &config, include_legacy);
                        self.dialog = Some(DialogState::DeleteConfirm {
                            delete_checkpoints: false,
                            checkpoint_count,
                            checkpoint_bytes,
                        });
                    }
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
            PaneId::Console => self.console.view(false).map(Message::Console),
            PaneId::Display => self
                .display
                .view(self.loaded_mode, self.display_fullscreen)
                .map(Message::Display),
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
            PaneId::Snapshots => {
                let pending = self.pending_checkpoint.as_ref().map(|p| p.label());
                self.snapshots
                    .view(
                        &self.active_config().name.clone(),
                        &self.checkpoint_store,
                        self.snapshots_guest_state(),
                        self.checkpoint_current.as_deref(),
                        self.checkpoint_dirty,
                        self.loaded_mode.is_some(),
                        pending.as_deref(),
                    )
                    .map(Message::Snapshots)
            }
            PaneId::Performance => {
                let (config_engine, effective_engine, note) = self.engine_state();
                let (hart_shares, share_window_secs) = self.perf.hart_shares(Instant::now());
                self.performance
                    .view(crate::panes::performance::Ctx {
                        machine_name: self.active_config().name.clone(),
                        state: self.active_state(),
                        loaded: self.loaded_mode.is_some(),
                        // The exact string the status bar shows:
                        // one tracker, one value.
                        mips_label: self
                            .perf
                            .mips_label(self.active_state() == MachineState::Running),
                        chart: self.perf.chart(),
                        chart_peak: self.perf.chart_peak(),
                        retired_since_load: self.perf.retired_since_load(),
                        config_engine,
                        effective_engine,
                        engine_note: note.map(|n| n.describe(config_engine)),
                        jit_diff_checked: self.status.jit_diff_checked,
                        jit_diff_divergence: self.status.jit_diff_divergence.clone(),
                        host_cpu_percent: self.perf.host_cpu_percent(),
                        guest_ram_mb: self.active_config().ram_mb,
                        hart_shares,
                        share_window_secs,
                    })
                    .map(Message::Performance)
            }
        }
    }

    /// A detached pane window's contents: its title bar over
    /// the pane itself. The window is client-decorated
    /// (`pane_window_settings`), so this `header_bar()` row
    /// IS the title bar (the project spec, 2026-12-16): the
    /// pane's tab label and machine at the start, ⇥ Dock
    /// back at the end, and the window controls the header
    /// bar appends (minimise / maximise / close) in the same
    /// row — no strip below a server-drawn title bar.
    /// Dragging the row moves the window; double-clicking it
    /// docks back, as the old header strip did; close docks
    /// too, so a pane is never lost. The WM/taskbar title
    /// stays `risky — <machine> · <pane>`
    /// (`pane_window_title`).
    fn detached_view(&self, pane: PaneId) -> Element<'_, Message> {
        let head = widget::header_bar()
            .focused(true)
            .start(widget::text(pane.label()).size(14))
            .start(
                widget::text(format!("risky — {}", self.active_config().name))
                    .size(12)
                    .font(cosmic::iced::Font::MONOSPACE)
                    .class(theme::text_color(theme::APP_MUTED)),
            )
            .end(
                widget::button::text("⇥ Dock back")
                    .class(theme::dock_class())
                    .on_press(Message::DockPane(pane)),
            )
            .on_close(Message::DockPane(pane))
            .on_drag(Message::PaneWindowDrag(pane))
            .on_maximize(Message::PaneWindowToggleMaximize(pane))
            .on_minimize(Message::PaneWindowMinimize(pane))
            .on_double_click(Message::DockPane(pane));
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
        let checkpoint_pending = self.pending_checkpoint.is_some();
        let mut items: Vec<Element<'_, Message>> = Vec::new();
        let mut run_pause = widget::button::text(run_pause_label(state))
            .class(theme::run_pause_class(state == MachineState::Running));
        if !gdb_active && !checkpoint_pending {
            run_pause = run_pause.on_press(Message::RunPauseToggle);
        }
        items.push(run_pause.into());
        for (label, message) in [
            ("Step", Message::Step),
            ("Reset", Message::Reset),
            ("Stop", Message::Stop),
        ] {
            let mut button = widget::button::text(label);
            if !gdb_active && !checkpoint_pending {
                button = button.on_press(message);
            }
            items.push(button.into());
        }
        // Sleep / Power Off (stage 7): guest power-key
        // requests, enabled only for a loaded system guest
        // that is awake enough to hear them. Sleep while
        // sleeping is disabled (Wake is the toggle);
        // Power Off while sleeping stays enabled — the key
        // wakes the guest first, then it decides.
        let system_loaded = matches!(
            self.loaded_mode,
            Some(EmuMode::System) | Some(EmuMode::Kernel)
        );
        let mut sleep = widget::button::text("Sleep");
        if system_loaded
            && !gdb_active
            && !checkpoint_pending
            && state != MachineState::Sleeping
            && state != MachineState::PoweredOff
            && state != MachineState::Finished
        {
            sleep = sleep.on_press(Message::SleepRequest);
        }
        items.push(sleep.into());
        let mut power_off = widget::button::text("Power Off");
        if system_loaded
            && !gdb_active
            && !checkpoint_pending
            && state != MachineState::PoweredOff
            && state != MachineState::Finished
        {
            power_off = power_off.on_press(Message::PowerOffRequest);
        }
        items.push(power_off.into());
        if let Some(pending) = &self.pending_checkpoint {
            items.push(
                widget::text(format!("⏳ {}…", pending.label()))
                    .size(13)
                    .class(theme::text_color(theme::AMBER))
                    .into(),
            );
        }
        if gdb_active {
            items.push(
                widget::text("GDB stub has execution — detach in Debug")
                    .size(13)
                    .class(theme::text_color(theme::AMBER))
                    .into(),
            );
        }
        // Engine dropdown (the project mockup): Interpreter /
        // JIT / JIT + diff, config engine, switched live on
        // a loaded system guest. Selecting during a GDB
        // session or with breakpoints armed is allowed and
        // noted honestly — exact stepping continues until
        // then, and Performance states the effective engine.
        // A checkpoint in flight refuses the change in
        // set_engine, with a note.
        const ENGINES: &[&str] = &[
            Engine::ALL[0].label(),
            Engine::ALL[1].label(),
            Engine::ALL[2].label(),
        ];
        items.push(widget::text("Engine:").size(13).into());
        items.push(
            widget::dropdown(
                ENGINES,
                Some(self.active_config().engine.index()),
                Message::EngineSelected,
            )
            .width(Length::Fixed(150.0))
            .into(),
        );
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
        // Unique config dir per test: checkpoint stores live
        // beside machines.json and must not collide.
        let config_dir = temp_path("config");
        std::fs::create_dir_all(&config_dir).unwrap();
        let config_path = config_dir.join("machines.json");
        let machine_config = MachineConfig::new("machine-1".to_string(), LoadKind::Kernel);
        let checkpoint_store = CheckpointStore::open(&config_dir, &machine_config);
        let checkpoint_current = checkpoint_store.current_id().map(str::to_string);
        let mut snapshots = SnapshotsPane::new();
        snapshots.set_name_draft(checkpoint_store.suggested_name(now_unix_ms()));
        snapshots.sync_selection(&checkpoint_store);
        App {
            core: Core::default(),
            cmd_tx,
            evt_rx,
            machines: vec![Machine::new(machine_config)],
            active: 0,
            config_path,
            status: StatusSnapshot::unloaded(),
            loaded_mode: None,
            note: String::new(),
            speed_text: "1000000".to_string(),
            budget_text: String::new(),
            ram_steps: vec![128, 256, 512, 1024, 2048, 4096],
            host_ram_mb: Some(16384),
            view: PaneId::Hardware,
            console: ConsolePane::console(),
            display: DisplayPane::new(),
            display_fullscreen: false,
            serial: SerialPane::serial(),
            log: LogPane::new(),
            debug: DebugPane::new(),
            hardware: HardwarePane::new(),
            snapshots,
            performance: PerformancePane::new(),
            checkpoint_store,
            checkpoint_current,
            checkpoint_dirty: false,
            pending_checkpoint: None,
            loaded_disk_path: None,
            pending_loaded_disk_path: None,
            dialog: None,
            pending_run: false,
            pending_step: false,
            pending_run_until: None,
            pending_debug_step: None,
            gdb_detach,
            perf: PerfTracker::new(Instant::now()),
            run_until_armed: false,
            // Tests start all-docked, matching startup.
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
        assert_eq!(run_pause_label(MachineState::Sleeping), "Wake");
        assert_eq!(run_pause_label(MachineState::Paused), "Run");
        assert_eq!(run_pause_label(MachineState::PoweredOff), "Run");
        assert_eq!(run_pause_label(MachineState::Finished), "Run");
    }

    #[test]
    fn effective_engine_truth_table() {
        use Engine::{Interpreter, Jit, JitDiff};
        // Nothing loaded: config, applies at load.
        assert_eq!(
            effective_engine(Jit, None, false, false, true),
            (Jit, Some(EngineNote::AppliesAtLoad))
        );
        assert_eq!(
            effective_engine(JitDiff, None, false, false, true),
            (JitDiff, Some(EngineNote::AppliesAtLoad))
        );
        assert_eq!(
            effective_engine(Interpreter, None, true, true, false),
            (Interpreter, Some(EngineNote::AppliesAtLoad))
        );
        // No native backend: JIT/diff never claim to execute.
        assert_eq!(
            effective_engine(JitDiff, None, false, false, false),
            (Interpreter, Some(EngineNote::NoNativeBackend))
        );
        assert_eq!(
            effective_engine(Jit, Some(EmuMode::Kernel), false, false, false),
            (Interpreter, Some(EngineNote::NoNativeBackend))
        );
        // User mode always interprets.
        assert_eq!(
            effective_engine(JitDiff, Some(EmuMode::User), false, false, true),
            (Interpreter, Some(EngineNote::UserMode))
        );
        // System guest, nothing forcing: config executes.
        assert_eq!(
            effective_engine(Jit, Some(EmuMode::Kernel), false, false, true),
            (Jit, None)
        );
        assert_eq!(
            effective_engine(JitDiff, Some(EmuMode::Kernel), false, false, true),
            (JitDiff, None)
        );
        assert_eq!(
            effective_engine(Interpreter, Some(EmuMode::System), false, false, false),
            (Interpreter, None)
        );
        // Armed debug stops force the interpreter (diff does
        // not check while exact stepping).
        assert_eq!(
            effective_engine(JitDiff, Some(EmuMode::Kernel), true, false, true),
            (Interpreter, Some(EngineNote::DebugArmed))
        );
        // GDB session forces it too, and wins the note.
        assert_eq!(
            effective_engine(JitDiff, Some(EmuMode::Kernel), true, true, true),
            (Interpreter, Some(EngineNote::GdbSession))
        );
        // Notes name the config they differ from.
        assert!(EngineNote::DebugArmed
            .describe(JitDiff)
            .contains("JIT + diff"));
        assert!(EngineNote::NoNativeBackend
            .describe(JitDiff)
            .contains("unavailable on this host"));
        assert_eq!(EngineNote::AppliesAtLoad.describe(Jit), "applies at load");
    }

    #[test]
    fn engine_dropdown_live_on_loaded_guest_and_honest_notes() {
        let mut app = test_app();
        // Powered off: config changes, applies at load.
        // Dropdown index 1 = JIT.
        let _ = app.update(Message::EngineSelected(1));
        assert_eq!(app.active_config().engine, Engine::Jit);
        assert!(
            app.note.contains("applies when the machine loads"),
            "{}",
            app.note
        );
        // Persisted.
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines[0].config.engine, Engine::Jit);
        // Same engine again: no-op, note untouched.
        let note = app.note.clone();
        let _ = app.update(Message::EngineSelected(1));
        assert_eq!(app.note, note);

        // Load demo hello (system mode, JIT from config).
        app.load_demo_hello();
        wait_for(&mut app, |a| a.loaded_mode == Some(EmuMode::System));
        wait_for(&mut app, |a| {
            a.status.loaded && a.status.engine == Engine::Jit
        });
        let (config, effective, note) = app.engine_state();
        assert_eq!(config, Engine::Jit);
        if rv_core::jit_backend_available() {
            assert_eq!((effective, note), (Engine::Jit, None));
        } else {
            assert_eq!(
                (effective, note),
                (Engine::Interpreter, Some(EngineNote::NoNativeBackend))
            );
        }

        // Switch to JIT + diff live (dropdown index 2): note
        // states the speed/coverage honesty, thread follows.
        let _ = app.update(Message::EngineSelected(2));
        assert_eq!(app.active_config().engine, Engine::JitDiff);
        assert!(
            app.note.contains("switched to JIT + diff live"),
            "{}",
            app.note
        );
        assert!(
            app.note.contains("interpreter speed or slower"),
            "{}",
            app.note
        );
        assert!(app.note.contains("fallback ops are not"), "{}", app.note);
        wait_for(&mut app, |a| {
            a.status.loaded && a.status.engine == Engine::JitDiff
        });
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines[0].config.engine, Engine::JitDiff);

        // Switch to Interpreter live: note says live, thread
        // flag follows.
        let _ = app.update(Message::EngineSelected(0));
        assert!(
            app.note.contains("switched to Interpreter live"),
            "{}",
            app.note
        );
        wait_for(&mut app, |a| {
            a.status.loaded && a.status.engine == Engine::Interpreter
        });

        // Armed run-until forces exact stepping: selecting
        // JIT + diff must not claim it is checking.
        app.run_until_armed = true;
        let _ = app.update(Message::EngineSelected(2));
        assert!(
            app.note.contains("breakpoints armed keep exact stepping"),
            "{}",
            app.note
        );
        let (_, effective, note) = app.engine_state();
        assert_eq!(effective, Engine::Interpreter);
        assert_eq!(note, Some(EngineNote::DebugArmed));
        app.run_until_armed = false;
        app.stop();
    }

    #[test]
    fn perf_fed_from_status_and_reset_on_switch() {
        let mut app = test_app();
        app.machines.push(Machine::new(MachineConfig::new(
            "second".to_string(),
            LoadKind::System,
        )));
        let mut effects = DrainEffects::default();
        app.apply_event(
            Event::Loaded {
                mode: EmuMode::Kernel,
                entry: 0x8020_0000,
            },
            &mut effects,
        );
        let mut st = status(true, true);
        st.hart_instret = vec![1_000_000, 3_000_000];
        st.harts = 2;
        app.apply_event(Event::Status(Box::new(st.clone())), &mut effects);
        // Base is the first status total: retired since load 0.
        assert_eq!(app.perf.retired_since_load(), Some(0));
        st.hart_instret = vec![2_000_000, 6_000_000];
        app.apply_event(Event::Status(Box::new(st)), &mut effects);
        assert_eq!(app.perf.retired_since_load(), Some(4_000_000));

        // Stop + switch: samples never blend two machines.
        app.stop();
        assert_eq!(app.perf.retired_since_load(), None);
        app.select_machine(1);
        assert_eq!(app.active, 1);
        assert_eq!(app.perf.retired_since_load(), None);
        assert!(app.perf.chart().is_empty());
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
        app.loaded_mode = Some(EmuMode::Kernel);
        app.set_active_state(MachineState::Paused);
        app.select_machine(1);
        assert_eq!(app.active, 0);
        assert!(app.note.contains("Stop machine-1"), "{}", app.note);
        // Finished-but-loaded also refuses (registers inspectable),
        // and so do sleeping and powered-off-but-loaded (stage 7:
        // the guard is the loaded guest, not the state label).
        for state in [
            MachineState::Finished,
            MachineState::Sleeping,
            MachineState::PoweredOff,
        ] {
            app.set_active_state(state);
            app.select_machine(1);
            assert_eq!(app.active, 0, "{state:?} loaded must refuse");
        }
        // Nothing loaded: switching works.
        app.loaded_mode = None;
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
        app.create_machine(MachineConfig::new("alpha".to_string(), LoadKind::System));
        assert_eq!(app.machines.len(), 2);
        assert_eq!(app.active_config().name, "alpha");
        // Guest loaded: created, but not selected.
        app.loaded_mode = Some(EmuMode::System);
        app.set_active_state(MachineState::Running);
        app.create_machine(MachineConfig::new("beta".to_string(), LoadKind::Kernel));
        assert_eq!(app.machines.len(), 3);
        assert_eq!(app.active_config().name, "alpha");
        assert!(app.note.contains("Stop alpha"), "{}", app.note);
    }

    #[test]
    fn delete_refusals_and_delete() {
        let mut app = test_app();
        // The last machine cannot be deleted.
        assert!(app.delete_refusal().is_some());
        app.create_machine(MachineConfig::new("alpha".to_string(), LoadKind::System));
        // Loaded guest: refused until Stop (sleeping and
        // powered-off-but-loaded included, stage 7).
        app.loaded_mode = Some(EmuMode::Kernel);
        app.set_active_state(MachineState::Sleeping);
        assert!(app.delete_refusal().is_some());
        app.loaded_mode = None;
        app.set_active_state(MachineState::PoweredOff);
        assert!(app.delete_refusal().is_none());
        app.delete_active();
        assert_eq!(app.machines.len(), 1);
        assert_eq!(app.active_config().name, "machine-1");
        assert!(app.note.contains("Deleted machine alpha"), "{}", app.note);
    }

    /// The wizard as the maintainer specified it: name → kernel picker
    /// → storage picker → harts + RAM → Save, landing a
    /// machine with exactly the chosen settings, persisted
    /// and selected. (Replaces the old one-screen dialog
    /// test; the dialog it tested no longer exists.)
    #[test]
    fn wizard_full_flow_saves_exact_settings() {
        let mut app = test_app();
        let _ = app.update(Message::NewMachine);
        match &app.dialog {
            Some(DialogState::NewMachine(w)) => {
                assert_eq!(w.step, WizardStep::Name);
                assert_eq!(w.name, "machine-2", "suggested name");
            }
            _ => panic!("wizard should be open"),
        }
        let _ = app.update(Message::DialogNameChanged("linux-virt".to_string()));
        let _ = app.update(Message::WizardNext);
        // Kernel step: a pick fills the draft only — the
        // active machine is untouched and nothing loads.
        let _ = app.update(Message::WizardKernelPicked(Some("/path/Image".to_string())));
        assert_eq!(app.active_config().kernel_path, "");
        assert!(app.loaded_mode.is_none());
        let _ = app.update(Message::WizardNext);
        // Storage step: existing image via the picker.
        let _ = app.update(Message::WizardStorageMode(StorageMode::Existing));
        let _ = app.update(Message::WizardDiskPicked(Some(
            "/path/rootfs.img".to_string(),
        )));
        let _ = app.update(Message::WizardNext);
        // Harts + RAM step.
        let _ = app.update(Message::WizardHartsChanged(4));
        let _ = app.update(Message::WizardRamSliderChanged(2)); // 512 MiB step
        match &app.dialog {
            Some(DialogState::NewMachine(w)) => {
                assert_eq!(w.step, WizardStep::HartsRam);
                assert!(w.summary().contains("linux-virt"), "{}", w.summary());
            }
            _ => panic!("wizard should be on the last step"),
        }
        let _ = app.update(Message::WizardSave);
        assert!(app.dialog.is_none());
        assert_eq!(app.machines.len(), 2);
        let cfg = app.active_config().clone();
        assert_eq!(cfg.name, "linux-virt", "created and selected");
        assert_eq!(cfg.kind, LoadKind::Kernel);
        assert_eq!(cfg.kernel_path, "/path/Image");
        assert_eq!(cfg.disk_path, "/path/rootfs.img");
        assert_eq!(cfg.harts, 4);
        assert_eq!(cfg.ram_mb, 512);
        // Persisted exactly.
        let loaded = machine::load_machines(&app.config_path);
        assert_eq!(loaded.machines.len(), 2);
        assert_eq!(loaded.machines[1].config, cfg);
        assert!(app.note.contains("Run boots it fresh"), "{}", app.note);
    }

    #[test]
    fn wizard_name_validation_and_skip_flow() {
        let mut app = test_app();
        let _ = app.update(Message::NewMachine);
        // Duplicate name: Continue refuses, wizard stays on
        // step 1 with a visible error, nothing created.
        let _ = app.update(Message::DialogNameChanged("machine-1".to_string()));
        let _ = app.update(Message::WizardNext);
        assert_eq!(app.machines.len(), 1);
        match &app.dialog {
            Some(DialogState::NewMachine(w)) => {
                assert_eq!(w.step, WizardStep::Name);
                assert!(w.error.is_some(), "duplicate name must error");
            }
            _ => panic!("wizard should stay open"),
        }
        // Empty name: refused too.
        let _ = app.update(Message::DialogNameChanged("   ".to_string()));
        let _ = app.update(Message::WizardNext);
        match &app.dialog {
            Some(DialogState::NewMachine(w)) => {
                assert_eq!(w.step, WizardStep::Name);
                assert!(w.error.is_some(), "empty name must error");
            }
            _ => panic!("wizard should stay open"),
        }
        // Valid name, then skip kernel/storage/harts+RAM:
        // a bare kernel machine with defaults.
        let _ = app.update(Message::DialogNameChanged("bare".to_string()));
        for _ in 0..3 {
            let _ = app.update(Message::WizardNext);
        }
        let _ = app.update(Message::WizardSave);
        assert!(app.dialog.is_none());
        let cfg = app.active_config();
        assert_eq!(cfg.name, "bare");
        assert_eq!(cfg.kind, LoadKind::Kernel);
        assert_eq!(cfg.kernel_path, "");
        assert_eq!(cfg.disk_path, "");
        assert_eq!(cfg.harts, 1);
        assert_eq!(cfg.ram_mb, 128);
        assert!(app.note.contains("set it up in Hardware"), "{}", app.note);
    }

    #[test]
    fn wizard_back_preserves_entries() {
        let mut app = test_app();
        let _ = app.update(Message::NewMachine);
        let _ = app.update(Message::DialogNameChanged("linux-virt".to_string()));
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardKernelPicked(Some("/path/Image".to_string())));
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardBack);
        let _ = app.update(Message::WizardBack);
        match &app.dialog {
            Some(DialogState::NewMachine(w)) => {
                assert_eq!(w.step, WizardStep::Name);
                assert_eq!(w.name, "linux-virt");
                assert_eq!(w.kernel_path, "/path/Image");
            }
            _ => panic!("wizard should be open"),
        }
        // Cancel from step 1 creates nothing.
        let _ = app.update(Message::DialogCancel);
        assert!(app.dialog.is_none());
        assert_eq!(app.machines.len(), 1);
    }

    #[test]
    fn wizard_created_disk_survives_save_and_dies_on_cancel() {
        let mut app = test_app();
        let disks_dir = app.config_dir().join("disks");
        // Create an image, then cancel: file deleted, no
        // machine, note says so.
        let _ = app.update(Message::NewMachine);
        let _ = app.update(Message::DialogNameChanged("linux-virt".to_string()));
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardStorageMode(StorageMode::Create));
        let _ = app.update(Message::WizardDiskSizeSelected(0)); // 64 MiB
        let _ = app.update(Message::WizardCreateDisk);
        let created = disks_dir.join("linux-virt.img");
        assert!(created.exists(), "image created in the disks dir");
        assert_eq!(std::fs::metadata(&created).unwrap().len(), 64 * 1024 * 1024);
        let _ = app.update(Message::DialogCancel);
        assert!(app.dialog.is_none());
        assert_eq!(app.machines.len(), 1, "cancel creates nothing");
        assert!(!created.exists(), "cancel deletes the created image");
        assert!(app.note.contains("deleted"), "{}", app.note);

        // Create again and Save: the image is the machine's
        // disk and stays.
        let _ = app.update(Message::NewMachine);
        let _ = app.update(Message::DialogNameChanged("linux-virt".to_string()));
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardStorageMode(StorageMode::Create));
        let _ = app.update(Message::WizardDiskSizeSelected(0));
        let _ = app.update(Message::WizardCreateDisk);
        assert!(created.exists());
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardSave);
        assert_eq!(app.machines.len(), 2);
        assert_eq!(
            app.active_config().disk_path,
            created.to_string_lossy(),
            "saved machine carries the created image"
        );
        assert!(created.exists(), "chosen image survives Save");
        std::fs::remove_file(&created).unwrap();
    }

    #[test]
    fn wizard_create_disk_refuses_existing_name() {
        let mut app = test_app();
        let disks_dir = app.config_dir().join("disks");
        std::fs::create_dir_all(&disks_dir).unwrap();
        let existing = disks_dir.join("linux-virt.img");
        std::fs::write(&existing, b"precious").unwrap();
        let _ = app.update(Message::NewMachine);
        let _ = app.update(Message::DialogNameChanged("linux-virt".to_string()));
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardNext);
        let _ = app.update(Message::WizardStorageMode(StorageMode::Create));
        let _ = app.update(Message::WizardCreateDisk);
        match &app.dialog {
            Some(DialogState::NewMachine(w)) => {
                let error = w.error.clone().expect("refusal must be visible");
                assert!(error.contains("already exists"), "{error}");
                assert!(w.created_disk.is_none());
            }
            _ => panic!("wizard should stay open"),
        }
        assert_eq!(
            std::fs::read(&existing).unwrap(),
            b"precious",
            "existing image untouched"
        );
        std::fs::remove_file(&existing).unwrap();
    }

    #[test]
    fn wizard_create_while_loaded_does_not_switch() {
        let mut app = test_app();
        app.loaded_mode = Some(EmuMode::Kernel);
        app.set_active_state(MachineState::Running);
        let _ = app.update(Message::NewMachine);
        let _ = app.update(Message::DialogNameChanged("beta".to_string()));
        for _ in 0..3 {
            let _ = app.update(Message::WizardNext);
        }
        let _ = app.update(Message::WizardSave);
        assert_eq!(app.machines.len(), 2, "created while loaded");
        assert_eq!(app.active_config().name, "machine-1", "but not switched to");
        assert!(app.note.contains("Stop machine-1"), "{}", app.note);
    }

    #[test]
    fn wizard_pick_after_close_is_ignored() {
        let mut app = test_app();
        let _ = app.update(Message::NewMachine);
        let _ = app.update(Message::DialogCancel);
        // The portal picker was still open at cancel; its
        // answer must not load into the active machine.
        let _ = app.update(Message::WizardKernelPicked(Some("/path/Image".to_string())));
        let _ = app.update(Message::WizardDiskPicked(Some(
            "/path/disk.img".to_string(),
        )));
        assert_eq!(app.active_config().kernel_path, "");
        assert_eq!(app.active_config().disk_path, "");
        assert!(app.loaded_mode.is_none());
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
        app.create_machine(MachineConfig::new("alpha".to_string(), LoadKind::System));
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
            sleeping: false,
            powered_off: false,
            pc: 0x8000_0000,
            privilege: "Supervisor".to_string(),
            hart_instret: if loaded { vec![0] } else { Vec::new() },
            engine: Engine::Interpreter,
            jit_diff_checked: 0,
            jit_diff_divergence: None,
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
            source: crate::emu_thread::FrameSource::Framebuffer,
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
        // The read happens on the emulator thread now: the
        // note is "Loading..." first, then the error event.
        assert!(app.note.contains("Loading"), "{}", app.note);
        wait_for(&mut app, |a| a.note.contains("cannot read"));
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
        app.create_machine(MachineConfig::new("alpha".to_string(), LoadKind::System));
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
        let _ = app.update(Message::Hardware(Hw::EngineSelected(2)));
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
        assert_eq!(cfg.engine, Engine::JitDiff);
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
        assert_eq!(settings.engine, Engine::JitDiff);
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
        assert_eq!(app.effective_view(), PaneId::Console);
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

    /// the settled project spec (2026-12-16): the five detachable
    /// tabs live in the very top title bar row, same row as
    /// the window title and close button; Hardware,
    /// Snapshots and Performance stay in the main-area strip.
    /// libcosmic suppresses its centre title when the centre
    /// region holds the tab strip, so the title must ride in
    /// `header_start` or it never appears in the row.
    #[test]
    fn title_bar_row_carries_title_tabs_and_pill() {
        let app = test_app();
        // Title heading at the start of the row, tabs in the
        // centre, mode pill at the end (window controls are
        // appended by libcosmic after header_end).
        assert_eq!(app.header_start().len(), 1);
        assert_eq!(app.header_title_text(), "risky — machine-1 (powered off)");
        assert_eq!(app.header_center().len(), 1);
        assert_eq!(app.header_end().len(), 1);
        // All five title panes docked at startup, Display
        // attached, in mockup order; the main strip is the
        // other three and never detaches.
        assert_eq!(
            app.homes.docked_title_tabs(),
            vec![
                PaneId::Console,
                PaneId::Display,
                PaneId::Serial,
                PaneId::Log,
                PaneId::Debug,
            ]
        );
        assert!(app.pane_windows.is_empty());
        let main: Vec<PaneId> = panes::MAIN_TABS.iter().map(|tab| tab.id).collect();
        assert_eq!(
            main,
            vec![PaneId::Hardware, PaneId::Snapshots, PaneId::Performance]
        );
        assert!(main.iter().all(|pane| !pane.detachable()));
    }

    /// Detached windows are client-decorated so their
    /// `header_bar()` row IS the title bar (tab label,
    /// machine, Dock back, window controls in the row
    /// itself — no strip below a server-drawn title bar).
    /// Title-bar control messages act on that pane's window
    /// only and are no-ops once it has docked.
    #[test]
    fn detached_windows_are_client_decorated_with_title_bar_controls() {
        for pane in [
            PaneId::Console,
            PaneId::Display,
            PaneId::Serial,
            PaneId::Log,
            PaneId::Debug,
        ] {
            let settings = App::pane_window_settings(pane);
            assert!(!settings.decorations, "{pane:?} must be client-decorated");
        }
        let mut app = test_app();
        let _ = app.update(Message::DetachPane(PaneId::Serial));
        let id = app.window_for(PaneId::Serial).expect("serial window");
        // The detached view (title bar + pane) builds headless.
        let _ = app.view_window(id);
        // Drag / maximise / minimise target the detached
        // window; the pane stays detached and live.
        for message in [
            Message::PaneWindowDrag(PaneId::Serial),
            Message::PaneWindowToggleMaximize(PaneId::Serial),
            Message::PaneWindowMinimize(PaneId::Serial),
        ] {
            let _ = app.update(message);
            assert!(app.homes.is_detached(PaneId::Serial));
            assert_eq!(app.window_for(PaneId::Serial), Some(id));
        }
        // After docking, stale title-bar messages are no-ops
        // and cannot touch the main window or re-detach.
        let _ = app.update(Message::DockPane(PaneId::Serial));
        for message in [
            Message::PaneWindowDrag(PaneId::Serial),
            Message::PaneWindowToggleMaximize(PaneId::Serial),
            Message::PaneWindowMinimize(PaneId::Serial),
        ] {
            let _ = app.update(message);
        }
        assert!(!app.homes.is_detached(PaneId::Serial));
        assert!(app.pane_windows.is_empty());
        assert_eq!(app.view, PaneId::Serial);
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
        for pane in [
            PaneId::Console,
            PaneId::Display,
            PaneId::Serial,
            PaneId::Log,
            PaneId::Debug,
        ] {
            let _ = app.update(Message::DetachPane(pane));
        }
        assert_eq!(app.pane_windows.len(), 5);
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
        app.create_machine(MachineConfig::new("second".to_string(), LoadKind::System));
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
    // ---- Stage 5 checkpoints (headless) ----

    /// Load demo hello staged with 16 MiB RAM so checkpoint
    /// files stay small.
    fn load_demo_small(app: &mut App) {
        app.machines[app.active].config.ram_mb = 16;
        app.load_demo_hello();
        wait_for(app, |a| {
            a.active_state() == MachineState::Paused && a.loaded_mode.is_some()
        });
    }

    fn wait_checkpoint_idle(app: &mut App) {
        wait_for(app, |a| a.pending_checkpoint.is_none());
    }

    fn take_and_wait(app: &mut App, name: &str) {
        let before = app.checkpoint_store.records().len();
        app.take_checkpoint(name.to_string(), false);
        wait_for(app, |a| {
            a.pending_checkpoint.is_none() && a.checkpoint_store.records().len() == before + 1
        });
    }

    fn checkpoint_id(app: &App, name: &str) -> String {
        app.checkpoint_store
            .records()
            .iter()
            .find(|r| r.name == name)
            .unwrap_or_else(|| panic!("checkpoint {name} exists"))
            .id
            .clone()
    }

    fn cleanup_app(app: &App) {
        if let Some(dir) = app.config_path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn checkpoint_branching_monitor_and_gui_agree() {
        let mut app = test_app();
        load_demo_small(&mut app);
        // Monitor savevm creates the root node.
        app.monitor_line("savevm alpha".to_string());
        wait_for(&mut app, |a| {
            a.pending_checkpoint.is_none() && a.checkpoint_store.records().len() == 1
        });
        let alpha = checkpoint_id(&app, "alpha");
        assert_eq!(app.checkpoint_current.as_deref(), Some(alpha.as_str()));
        assert!(!app.checkpoint_dirty, "paused take sits on the node");
        // GUI take branches from alpha.
        app.snapshots.set_name_draft("beta".to_string());
        let _ = app.update(Message::Snapshots(crate::panes::snapshots::Message::Take));
        wait_for(&mut app, |a| {
            a.pending_checkpoint.is_none() && a.checkpoint_store.records().len() == 2
        });
        let beta = checkpoint_id(&app, "beta");
        assert_eq!(
            app.checkpoint_store
                .record(&beta)
                .unwrap()
                .parent
                .as_deref(),
            Some(alpha.as_str())
        );
        // Restore alpha, take gamma: it branches from alpha,
        // not from beta — the mockup workflow.
        app.restore_checkpoint(alpha.clone(), false);
        wait_checkpoint_idle(&mut app);
        assert_eq!(app.checkpoint_current.as_deref(), Some(alpha.as_str()));
        assert_eq!(app.active_state(), MachineState::Paused);
        take_and_wait(&mut app, "gamma");
        let gamma = checkpoint_id(&app, "gamma");
        assert_eq!(
            app.checkpoint_store
                .record(&gamma)
                .unwrap()
                .parent
                .as_deref(),
            Some(alpha.as_str()),
            "gamma branches from the restored node"
        );
        // Monitor listing agrees with the tree.
        let lines = app.checkpoint_list_lines().join("\n");
        assert!(lines.contains("alpha") && lines.contains("beta"), "{lines}");
        assert!(lines.contains("gamma"), "{lines}");
        assert!(lines.contains("current guest state"), "{lines}");
        // Duplicate and invalid names refused visibly, both
        // paths.
        app.monitor_line("savevm alpha".to_string());
        assert!(app.note.contains("already exists"), "{}", app.note);
        assert_eq!(app.checkpoint_store.records().len(), 3);
        app.take_checkpoint("bad/name".to_string(), false);
        assert!(app.note.contains("refused"), "{}", app.note);
        assert!(app.snapshots.notice().is_some());
        assert!(!app.snapshots.name_draft().is_empty());
        cleanup_app(&app);
    }

    #[test]
    fn checkpoint_restore_validation_and_adoption() {
        let mut app = test_app();
        load_demo_small(&mut app);
        take_and_wait(&mut app, "alpha");
        let alpha = checkpoint_id(&app, "alpha");
        // Config drifted: restore adopts checkpoint RAM/harts.
        app.machines[app.active].config.ram_mb = 32;
        app.machines[app.active].config.harts = 2;
        app.restore_checkpoint(alpha.clone(), false);
        wait_checkpoint_idle(&mut app);
        assert_eq!(app.active_config().ram_mb, 16, "RAM adopted");
        assert_eq!(app.active_config().harts, 1, "harts adopted");
        assert!(app.note.contains("adopted"), "{}", app.note);
        // Disk mismatch: checkpoint has no disk, config has
        // one — refused before touching the guest.
        app.machines[app.active].config.disk_path = "/tmp/rootfs.img".to_string();
        app.restore_checkpoint(alpha.clone(), false);
        assert!(app.pending_checkpoint.is_none());
        assert!(app.note.contains("clear the Hardware disk"), "{}", app.note);
        assert_eq!(app.checkpoint_current.as_deref(), Some(alpha.as_str()));
        app.machines[app.active].config.disk_path = String::new();
        // Corrupt file: header fine, payload checksum fails in
        // the candidate; current guest untouched.
        take_and_wait(&mut app, "beta");
        let beta = checkpoint_id(&app, "beta");
        let beta_path = app
            .checkpoint_store
            .path_for(app.checkpoint_store.record(&beta).unwrap());
        let mut bytes = std::fs::read(&beta_path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xff;
        std::fs::write(&beta_path, &bytes).unwrap();
        app.restore_checkpoint(beta.clone(), false);
        wait_checkpoint_idle(&mut app);
        assert!(app.note.contains("restore refused"), "{}", app.note);
        assert!(app.note.contains("untouched"), "{}", app.note);
        assert_eq!(app.checkpoint_current.as_deref(), Some(beta.as_str()));
        assert_eq!(app.active_state(), MachineState::Paused);
        // Missing file: node stays, restore refused by name.
        std::fs::remove_file(&beta_path).unwrap();
        app.checkpoint_store.refresh();
        assert!(app.checkpoint_store.record(&beta).is_some());
        assert_eq!(app.checkpoint_store.missing_count(), 1);
        app.restore_checkpoint(beta, false);
        assert!(app.note.contains("missing"), "{}", app.note);
        cleanup_app(&app);
    }

    #[test]
    fn checkpoint_take_refusals() {
        let mut app = test_app();
        // No guest loaded.
        app.take_checkpoint("alpha".to_string(), false);
        assert!(app.note.contains("no guest loaded"), "{}", app.note);
        assert!(app.checkpoint_store.records().is_empty());
        // User-mode guest.
        app.loaded_mode = Some(EmuMode::User);
        app.set_active_state(MachineState::Paused);
        app.take_checkpoint("alpha".to_string(), false);
        assert!(app.note.contains("system-mode"), "{}", app.note);
        assert!(app.checkpoint_store.records().is_empty());
        cleanup_app(&app);
    }

    #[test]
    fn checkpoint_delete_reparents_through_dialog() {
        let mut app = test_app();
        load_demo_small(&mut app);
        take_and_wait(&mut app, "a");
        take_and_wait(&mut app, "b");
        take_and_wait(&mut app, "c");
        let a = checkpoint_id(&app, "a");
        let b = checkpoint_id(&app, "b");
        let c = checkpoint_id(&app, "c");
        app.snapshots.select(&app.checkpoint_store, &b);
        let _ = app.update(Message::Snapshots(
            crate::panes::snapshots::Message::DeleteSelected,
        ));
        assert!(matches!(
            app.dialog,
            Some(DialogState::CheckpointDelete { .. })
        ));
        let _ = app.update(Message::DialogConfirm);
        assert!(app.checkpoint_store.record(&b).is_none());
        assert_eq!(
            app.checkpoint_store.record(&c).unwrap().parent.as_deref(),
            Some(a.as_str()),
            "c re-parented to a"
        );
        cleanup_app(&app);
    }

    #[test]
    fn checkpoints_follow_machine_rename_switch_and_delete() {
        let mut app = test_app();
        load_demo_small(&mut app);
        take_and_wait(&mut app, "alpha");
        let dir_before = app.checkpoint_store.dir().to_path_buf();
        // Rename: same store, same directory, tree intact.
        app.rename_active("renamed".to_string());
        assert_eq!(app.checkpoint_store.dir(), dir_before.as_path());
        assert_eq!(app.checkpoint_store.records().len(), 1);
        assert!(app.note.contains("checkpoint(s) stay"), "{}", app.note);
        // Second machine: created but not selected while the
        // guest is loaded; after Stop, switching shows its
        // own (empty) tree, switching back shows alpha.
        app.create_machine(MachineConfig::new("second".to_string(), LoadKind::System));
        assert_eq!(app.active_config().name, "renamed");
        app.stop();
        app.select_machine(1);
        assert_eq!(app.active_config().name, "second");
        assert!(app.checkpoint_store.records().is_empty());
        app.select_machine(0);
        assert_eq!(app.checkpoint_store.records().len(), 1);
        // Delete machine keeping checkpoints: files stay.
        app.delete_active_with_checkpoints(false);
        assert_eq!(app.machines.len(), 1);
        assert!(app.note.contains("kept on disk"), "{}", app.note);
        assert!(dir_before.join("index.json").exists());
        // Delete machine with checkpoints: files go.
        load_demo_small(&mut app);
        take_and_wait(&mut app, "beta");
        let dir2 = app.checkpoint_store.dir().to_path_buf();
        app.stop();
        app.create_machine(MachineConfig::new("third".to_string(), LoadKind::System));
        app.select_machine(0);
        app.delete_active_with_checkpoints(true);
        assert!(app.note.contains("deleted too"), "{}", app.note);
        assert!(!dir2.exists(), "checkpoint dir deleted");
        cleanup_app(&app);
    }

    #[test]
    fn power_state_transitions_via_events() {
        // Stage 7: sleeping/wake/powered-off land honestly —
        // powered-off stays loaded/inspectable, a plain
        // status never flips sleeping to paused, and the
        // Sleep/Power Off requests narrate that the guest
        // decides.
        let mut app = test_app();
        let mut effects = DrainEffects::default();
        app.apply_event(
            Event::Loaded {
                mode: EmuMode::Kernel,
                entry: 0x8020_0000,
            },
            &mut effects,
        );
        app.apply_event(Event::Sleeping, &mut effects);
        assert_eq!(app.active_state(), MachineState::Sleeping);
        assert_eq!(run_pause_label(app.active_state()), "Wake");
        assert!(app.note.contains("sleeping"), "{}", app.note);
        // A status snapshot while sleeping keeps sleeping.
        let mut snap = status(true, false);
        snap.sleeping = true;
        app.apply_event(Event::Status(Box::new(snap)), &mut effects);
        assert_eq!(app.active_state(), MachineState::Sleeping);
        // Sleep while sleeping: already-sleeping note, no key.
        let _ = app.update(Message::SleepRequest);
        assert!(app.note.contains("already sleeping"), "{}", app.note);
        // Wake lands running with the source narrated.
        app.apply_event(
            Event::Woke {
                source: "UART input".to_string(),
            },
            &mut effects,
        );
        assert_eq!(app.active_state(), MachineState::Running);
        assert!(app.note.contains("UART input"), "{}", app.note);
        // Power Off request: honest guest-decides note.
        let _ = app.update(Message::PowerOffRequest);
        assert!(app.note.contains("it decides"), "{}", app.note);
        // Guest powers itself off: powered off, still loaded.
        app.apply_event(Event::PoweredOff, &mut effects);
        assert_eq!(app.active_state(), MachineState::PoweredOff);
        assert_eq!(app.loaded_mode, Some(EmuMode::Kernel));
        assert!(app.note.contains("powered itself off"), "{}", app.note);
        // Console output lands in the Console pane.
        app.apply_event(Event::ConsoleOutput(b"hvc0 ready\n".to_vec()), &mut effects);
        assert!(app.console.terminal().contains("hvc0 ready"));
        assert!(effects.console_grew);
    }
}
