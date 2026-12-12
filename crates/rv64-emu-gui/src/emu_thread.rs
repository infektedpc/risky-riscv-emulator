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

use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use rv_devices::{InputEvent, SystemEmulator, SystemOutcome, SystemRunOptions};
use rv_linux_user::{RunOptions, RunOutcome, UserEmulator};

use crate::machine::MachineSettings;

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
}

/// A snapshot of the guest CPU for the status line (step 2) and the
/// registers panel (step 5). Cheap to clone: 32 registers + scalars.
/// `hart` is the hart the snapshot describes (hart 0 until the
/// Debug stage adds a hart picker); `harts` is the machine's
/// total. `satp` is that hart's satp CSR (0 in user mode).
#[derive(Debug, Clone)]
pub struct StatusSnapshot {
    pub loaded: bool,
    pub running: bool,
    pub pc: u64,
    pub privilege: String,
    pub cycles: u64,
    pub instret: u64,
    pub halted: bool,
    pub exit_code: Option<i64>,
    pub regs: [u64; 32],
    pub hart: usize,
    pub harts: usize,
    pub satp: u64,
    pub devices: DeviceState,
}

impl StatusSnapshot {
    pub fn unloaded() -> Self {
        Self {
            loaded: false,
            running: false,
            pc: 0,
            privilege: "—".to_string(),
            cycles: 0,
            instret: 0,
            halted: false,
            exit_code: None,
            regs: [0; 32],
            hart: 0,
            harts: 0,
            satp: 0,
            devices: DeviceState::default(),
        }
    }
}

/// One guest display frame: RGBA pixels, row-major.
#[derive(Debug, Clone)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` RGBA bytes.
    pub rgba: Vec<u8>,
}

/// Commands from the UI thread to the emulator thread.
#[derive(Debug)]
pub enum Command {
    /// Load a Linux user-mode ELF. `argv[0]` should be the program
    /// name; `envp` entries are `KEY=VALUE`.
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
    LoadKernel {
        kernel: Vec<u8>,
        initrd: Option<Vec<u8>>,
        bootargs: String,
        disk: Option<Vec<u8>>,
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
    /// Auto-pause after this many retired instructions (None = no
    /// budget). Default None.
    SetBudget(Option<u64>),
    /// Terminal input bytes. System mode: pushed to the UART.
    /// User mode: not wired (see module docs) — yields a Note.
    InputBytes(Vec<u8>),
    /// A virtio-input event (keyboard / touch). System mode only.
    InputEvent(InputEvent),
    /// These two are protocol affordances exercised by the tests
    /// (and available to future UI buttons); the UI currently gets
    /// status/frames streamed, so it does not construct them.
    #[allow(dead_code)]
    RequestStatus,
    #[allow(dead_code)]
    RequestFrame,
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
    /// Reply to `Command::Stop`: the guest is halted and unloaded.
    /// The UI clears its terminal / frame / loaded state when it
    /// sees this. It is sent after any output already queued, so
    /// in FIFO order it wipes stale output that was in flight
    /// when Stop was pressed.
    Stopped,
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
}

impl LoadSpec {
    fn mode(&self) -> EmuMode {
        match self {
            LoadSpec::User { .. } => EmuMode::User,
            LoadSpec::System { .. } => EmuMode::System,
            LoadSpec::Kernel { .. } => EmuMode::Kernel,
        }
    }

    /// The machine settings this load carries (system kinds).
    fn settings_mut(&mut self) -> Option<&mut MachineSettings> {
        match self {
            LoadSpec::User { .. } => None,
            LoadSpec::System { settings, .. } => Some(settings),
            LoadSpec::Kernel { settings, .. } => Some(settings),
        }
    }
}

enum Loaded {
    User(UserEmulator),
    System(SystemEmulator),
}

impl Loaded {
    /// Entry pc after the load.
    fn entry_pc(&self) -> u64 {
        match self {
            Loaded::User(e) => e.cpu.pc,
            Loaded::System(e) => e.cpu.pc,
        }
    }

    fn status(&mut self, running: bool, exit_code: Option<i64>) -> StatusSnapshot {
        match self {
            Loaded::User(e) => StatusSnapshot {
                loaded: true,
                running,
                pc: e.cpu.pc,
                privilege: format!("{:?}", e.cpu.privilege),
                cycles: e.cpu.cycles,
                instret: e.cpu.instret,
                halted: e.cpu.halted,
                exit_code,
                regs: e.cpu.regs,
                hart: 0,
                harts: 1,
                satp: 0,
                devices: DeviceState::default(),
            },
            Loaded::System(e) => StatusSnapshot {
                loaded: true,
                running,
                pc: e.cpu.pc,
                privilege: format!("{:?}", e.cpu.privilege),
                cycles: e.cpu.cycles,
                instret: e.cpu.instret,
                halted: e.cpu.halted,
                exit_code,
                regs: e.cpu.regs,
                hart: 0,
                harts: e.hart_count(),
                satp: e.gdb_satp(0),
                devices: device_state(e),
            },
        }
    }

    /// Run at most `max_steps` instructions. Returns
    /// `Some((code, reason))` when the guest finished, else `None`.
    fn run_chunk(&mut self, max_steps: u64) -> Option<(Option<i64>, String)> {
        match self {
            Loaded::User(e) => {
                let r = e.run(RunOptions {
                    max_steps,
                    trace: false,
                });
                match r.outcome {
                    RunOutcome::Exited(code) => {
                        Some((Some(code as i64), format!("exited ({code})")))
                    }
                    RunOutcome::Trapped(t) => {
                        Some((None, format!("trapped: {:?} at {:#x}", t.kind, t.tval)))
                    }
                    RunOutcome::Ebreak => Some((None, "ebreak".to_string())),
                    RunOutcome::MaxSteps => None,
                }
            }
            Loaded::System(e) => {
                let r = e.run(SystemRunOptions {
                    max_steps,
                    trace: false,
                });
                match r.outcome {
                    SystemOutcome::Halted(code) => Some((Some(code), format!("halted ({code})"))),
                    SystemOutcome::Failed(msg) => Some((None, format!("failed: {msg}"))),
                    SystemOutcome::MaxSteps => None,
                    // The GUI never arms a snapshot checkpoint, so
                    // this cannot happen; treat it as still running.
                    SystemOutcome::Snapshotted => None,
                    // The GUI never arms a tohost watchpoint either;
                    // treat it the same way.
                    SystemOutcome::Tohost(_) => None,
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
        if let Some((w, h, pixels)) = bus.gpu_scanout_snapshot() {
            return Some(xrgb_to_rgba(w, h, &pixels));
        }
        let (w, h, pixels) = bus.framebuffer_snapshot();
        // The pixel buffer is preallocated even when the display
        // was never enabled: only show it when the guest turned
        // the framebuffer on.
        let enabled = bus.with_devices(|d| d.fb.enabled);
        if enabled && !pixels.is_empty() {
            return Some(xrgb_to_rgba(w, h, &pixels));
        }
        None
    }
}

/// Attached-device state read from the bus (see [`DeviceState`]).
/// Slots: 0 blk, 1 gpu, 2 input, 3 net, 4 rng, 5 snd.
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
    })
}

/// Convert an XRGB8888 buffer (`[B, G, R, X]` per pixel, little
/// endian) to RGBA (`[R, G, B, 255]`). Short buffers are zero-padded.
fn xrgb_to_rgba(width: u32, height: u32, xrgb: &[u8]) -> Frame {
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
    }
}

/// Spawn the emulator thread. Returns the command sender and the
/// event receiver. The thread exits when all command senders drop.
pub fn spawn_emulator() -> (Sender<Command>, Receiver<Event>) {
    let (cmd_tx, cmd_rx) = mpsc::channel::<Command>();
    let (evt_tx, evt_rx) = mpsc::channel::<Event>();
    std::thread::Builder::new()
        .name("rv64-emu".to_string())
        .spawn(move || thread_main(cmd_rx, evt_tx))
        .expect("spawn emulator thread");
    (cmd_tx, evt_rx)
}

struct ThreadState {
    loaded: Option<Loaded>,
    last_load: Option<LoadSpec>,
    running: bool,
    speed: u64,
    parallel: bool,
    budget: Option<u64>,
    exit_code: Option<i64>,
    out_cursor: usize,
    err_cursor: usize,
    last_frame: Instant,
}

impl ThreadState {
    fn new() -> Self {
        Self {
            loaded: None,
            last_load: None,
            running: false,
            speed: 1_000_000,
            parallel: false,
            budget: None,
            exit_code: None,
            out_cursor: 0,
            err_cursor: 0,
            last_frame: Instant::now() - Duration::from_secs(1),
        }
    }

    fn send_status(&mut self, tx: &Sender<Event>) {
        let snap = match &mut self.loaded {
            Some(e) => e.status(self.running, self.exit_code),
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
        }
    }

    /// Emit a frame if one is available and either forced or the
    /// throttle (200 ms) has elapsed.
    fn maybe_frame(&mut self, tx: &Sender<Event>, force: bool) {
        if !force && self.last_frame.elapsed() < Duration::from_millis(200) {
            return;
        }
        if let Some(e) = &mut self.loaded {
            if let Some(frame) = e.frame() {
                self.last_frame = Instant::now();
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
        emu.set_jit(settings.jit);
        if let Some(image) = disk {
            emu.load_disk(image.clone());
        }
        emu.set_net_mac(settings.net_mac);
        emu.set_net_backend(settings.net_backend);
        emu.set_sound_backend(settings.sound_backend.clone());
        emu
    }

    fn do_load(&mut self, spec: LoadSpec, tx: &Sender<Event>) {
        let mode = spec.mode();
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
        };
        if let Some(loaded) = loaded {
            let entry = loaded.entry_pc();
            self.loaded = Some(loaded);
            self.last_load = Some(spec);
            self.running = false;
            self.exit_code = None;
            self.out_cursor = 0;
            self.err_cursor = 0;
            let _ = tx.send(Event::Loaded { mode, entry });
            self.send_status(tx);
            self.maybe_frame(tx, true);
        }
    }

    /// Run one chunk (or a single step) and emit the follow-up
    /// events. Returns true when the guest finished.
    fn run_some(&mut self, max_steps: u64, tx: &Sender<Event>) -> bool {
        let Some(loaded) = &mut self.loaded else {
            return false;
        };
        let finished = loaded.run_chunk(max_steps);
        self.drain_output(tx);
        match finished {
            Some((code, reason)) => {
                self.running = false;
                self.exit_code = code;
                self.send_status(tx);
                self.maybe_frame(tx, true);
                let _ = tx.send(Event::Finished { code, reason });
                true
            }
            None => {
                self.send_status(tx);
                self.maybe_frame(tx, false);
                // Instruction budget: auto-pause at the limit.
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
                false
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
            Command::Run => {
                if self.loaded.is_some() {
                    self.running = true;
                    self.send_status(tx);
                } else {
                    let _ = tx.send(Event::Error("nothing loaded — load a program first".into()));
                }
            }
            Command::Pause => {
                self.running = false;
                self.send_status(tx);
            }
            Command::Step => {
                if self.loaded.is_some() {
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
                self.loaded = None;
                self.last_load = None;
                self.exit_code = None;
                self.out_cursor = 0;
                self.err_cursor = 0;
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
            Command::SetBudget(v) => {
                self.budget = v;
            }
            Command::InputBytes(bytes) => match &mut self.loaded {
                Some(Loaded::System(e)) => {
                    for b in bytes {
                        e.push_input(b);
                    }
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
            Command::InputEvent(ev) => match &mut self.loaded {
                Some(Loaded::System(e)) => {
                    e.cpu.bus.inner().push_input_event(ev);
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
        }
        true
    }
}

fn thread_main(cmd_rx: Receiver<Command>, evt_tx: Sender<Event>) {
    let mut state = ThreadState::new();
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
            |e| matches!(e, Event::Status(s) if s.instret == 1),
        );
        let status = events.iter().find_map(|e| match e {
            Event::Status(s) if s.instret == 1 => Some(s.clone()),
            _ => None,
        });
        let status = status.expect("no status with instret == 1");
        assert_eq!(status.pc, entry.unwrap() + 4, "one step = one instruction");
        assert!(!status.running);
        assert_eq!(
            status.regs[11],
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
            |e| matches!(e, Event::Status(s) if s.running && s.instret > 0),
        );
        assert!(
            running
                .iter()
                .any(|e| matches!(e, Event::Status(s) if s.instret > 0)),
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
                Event::Status(s) if !s.running => Some(s.instret),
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
                Event::Status(s) => Some(s.instret),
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
    fn xrgb_to_rgba_converts_channels() {
        // One pixel: B=0x11, G=0x22, R=0x33, X=0x44 -> R=0x33, G=0x22, B=0x11, A=255.
        let frame = xrgb_to_rgba(1, 1, &[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(frame.rgba, vec![0x33, 0x22, 0x11, 255]);
    }

    /// Drive `do_load` directly (same-module test) so the blk
    /// device state can be inspected: a disk image must land on
    /// virtio-blk slot 0 with capacity = image bytes / 512.
    fn load_state(spec: LoadSpec) -> (ThreadState, Vec<Event>) {
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new();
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
        let mut state = ThreadState::new();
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
        let mut state = ThreadState::new();
        let settings = MachineSettings {
            ram_size: 512 * 1024 * 1024,
            harts: 4,
            jit: true,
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
        let mut state = ThreadState::new();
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
        assert!(s.devices.kbd && s.devices.snd);
    }

    #[test]
    fn set_ram_size_reloads_loaded_system_program() {
        // A loaded system-mode guest is reloaded with the new
        // size (a running guest restarts, like Reset): the thread
        // reports a fresh Loaded event and the new guest has the
        // new RAM size. The stored spec keeps the size, so a
        // later Reset reloads at the new size too.
        let (tx, rx) = mpsc::channel::<Event>();
        let mut state = ThreadState::new();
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
        let mut state = ThreadState::new();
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
}
