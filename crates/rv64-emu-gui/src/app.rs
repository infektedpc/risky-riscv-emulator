//! libcosmic app shell for the RV64 emulator GUI.
//!
//! Steps 2-5: the emulator runs on a background thread
//! ([`crate::emu_thread`]); this UI polls its event channel on a
//! 50 ms timer subscription and renders:
//!
//! * Run / Pause / Step / Reset / Stop + speed + instruction
//!   budget + status line (step 2). Stop halts the guest and
//!   clears everything back to a clean slate (fields, terminal,
//!   frame, loaded state) so another program can be tried.
//! * UART terminal + text input + on-screen keys (step 3),
//! * guest display (framebuffer / virtio-gpu scanout) with
//!   click/drag touch and an armable virtio-input keyboard (step 4)
//!   — the display lives in its own window (opened at startup,
//!   reopenable from the main window), like QEMU's separate GTK
//!   display window; the main window keeps the controls, terminal
//!   and registers.
//! * registers panel + demo hello + file loading via path fields
//!   (step 5).
//!
//! File loading is via path text fields with **Browse...**
//! buttons that open the system file dialog (libcosmic's
//! xdg-portal file chooser, so the native KDE dialog on
//! Plasma/Wayland). Picking a file fills the field and loads it
//! immediately; pressing Enter in a path field loads the typed
//! path instead. The disk field also has a Browse button, but
//! picking a disk only fills the field — the disk attaches when
//! the program is next loaded. The dialogs run as async tasks,
//! so the UI and the emulator thread keep running while one is open.
//! The disk is boot-time only: it attaches when a program is loaded
//! (the guest probes virtio-blk at boot) and cannot be hot-swapped
//! into a running guest.
//!
//! The GUI cannot run in the sandbox (no display / Wayland
//! compositor); verification there is build / test / clippy / fmt
//! plus the headless thread tests in `emu_thread.rs`.

use std::sync::mpsc::{Receiver, Sender};
use std::time::Duration;

use cosmic::app::{ApplicationExt, Core, Task};
use cosmic::iced::widget::image::Handle as ImageHandle;
use cosmic::iced::widget::scrollable::{snap_to, RelativeOffset};
use cosmic::iced::{event, keyboard, window, Length, Point};
use cosmic::widget::{self, Id as WidgetId};
use cosmic::{Application, Element};

use crate::emu_thread::{spawn_emulator, Command, EmuMode, Event, Frame, StatusSnapshot};
use crate::host_ram;

/// Which kind of program the path fields load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoadKind {
    User,
    System,
    Kernel,
}

/// Messages the UI handles.
#[derive(Debug, Clone)]
pub enum Message {
    /// Timer tick: drain the emulator event channel.
    Poll,
    /// A raw iced event (keyboard for virtio-input). Boxed: the
    /// event type is far larger than the other variants.
    IcedEvent(Box<cosmic::iced::Event>),
    Run,
    Pause,
    Step,
    Reset,
    /// Halt the guest and clear everything back to a clean slate
    /// (fields, terminal, frame, loaded state) so another program
    /// can be tried. Safe with nothing loaded and safe twice.
    Stop,
    LoadDemoHello,
    /// Load the program named in the path fields (Enter in a path
    /// field). There is no Load button anymore: Browse... picks a
    /// file and loads it, Enter loads a typed path.
    Load,
    LoadKindSelected(LoadKind),
    ElfPathChanged(String),
    KernelPathChanged(String),
    /// Open the system file dialog to pick an ELF program (user
    /// mode or bare-metal system mode, whichever the kind row
    /// currently selects).
    BrowseElf,
    /// An ELF program was picked in the Browse dialog (None = the
    /// user cancelled; nothing changes then).
    ElfFilePicked(Option<String>),
    /// The Browse dialog itself failed (not a cancellation).
    ElfDialogFailed(String),
    /// Open the system file dialog to pick a kernel file.
    BrowseKernel,
    /// A kernel file was picked in the Browse dialog (None = the
    /// user cancelled; nothing changes then).
    KernelFilePicked(Option<String>),
    /// The Browse dialog itself failed (not a cancellation).
    KernelDialogFailed(String),
    /// The disk image path field (system-mode guests only).
    DiskPathChanged(String),
    /// Open the system file dialog to pick a disk image.
    BrowseDisk,
    /// A disk image was picked in the Browse dialog (None = the
    /// user cancelled; nothing changes then). Picking only fills
    /// the field — the disk attaches when the program is loaded.
    DiskFilePicked(Option<String>),
    /// The Browse dialog itself failed (not a cancellation).
    DiskDialogFailed(String),
    InitrdPathChanged(String),
    BootargsChanged(String),
    SpeedChanged(String),
    BudgetChanged(String),
    ApplySpeedBudget,
    /// The RAM slider moved to step `i` (index into `ram_steps`).
    /// Updates the selection only; the size is applied on release,
    /// so dragging does not reload the guest on every tick.
    RamSliderChanged(u32),
    /// The RAM slider was released: apply the selected size at
    /// load time — reloads a loaded system-mode program (like the
    /// disk picker; a running guest restarts), otherwise it waits
    /// for the next load. Never hot-swapped under a running guest.
    RamSliderReleased,
    TerminalInputChanged(String),
    TerminalSubmit,
    /// Send one terminal byte (on-screen Enter / Esc / Tab).
    SendByte(u8),
    /// Send an ANSI arrow-key escape sequence (on-screen arrows).
    SendArrow(&'static str),
    DisplayPressed,
    DisplayReleased,
    DisplayMoved(Point),
    /// Arm / disarm forwarding host keyboard input to virtio-input.
    ToggleDisplayKeyboard,
    /// Show the display window, or hide (close) it when open. The
    /// emulator keeps running either way; the button flips back to
    /// "Show display" when the window is closed from the WM too.
    ToggleDisplayWindow,
    /// The display window finished opening (from the `window::open`
    /// task started in `init` / `ToggleDisplayWindow`).
    DisplayWindowOpened(window::Id),
    /// The display window was closed (from the `close_events`
    /// subscription). Only the matching id clears the state.
    DisplayWindowClosed(window::Id),
}

const TERMINAL_SCROLL_ID: &str = "terminal-scroll";
/// Keep only the tail of the terminal so the text widget stays cheap.
const TERMINAL_CAP_CHARS: usize = 8000;

const REG_NAMES: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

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
    status: StatusSnapshot,
    loaded_mode: Option<EmuMode>,
    note: String,
    terminal: String,
    terminal_input: String,
    frame: Option<(u32, u32, ImageHandle)>,
    load_kind: LoadKind,
    elf_path: String,
    kernel_path: String,
    disk_path: String,
    initrd_path: String,
    bootargs: String,
    speed_text: String,
    budget_text: String,
    /// Selected guest RAM step (index into `ram_steps`).
    ram_index: u32,
    /// Guest RAM steps the slider offers, in MiB, capped by the
    /// host (see `host_ram`).
    ram_steps: Vec<u64>,
    /// Host total RAM in MiB, if it could be read.
    host_ram_mb: Option<u64>,
    display_pressed: bool,
    last_display_point: Option<Point>,
    display_keyboard_armed: bool,
    /// The display window's id while it is open (None = closed).
    /// The live framebuffer is rendered there, never in the main
    /// window; the emulator keeps running when it is closed.
    display_window: Option<window::Id>,
}

impl App {
    fn send(&self, cmd: Command) {
        if let Err(e) = self.cmd_tx.send(cmd) {
            eprintln!("rv64-emu-gui: emulator thread gone: {e}");
        }
    }

    /// Apply one drained emulator event. Returns true when the
    /// terminal grew (caller snaps the scroll view to the bottom).
    fn apply_event(&mut self, event: Event) -> bool {
        match event {
            Event::Loaded { mode, entry } => {
                self.loaded_mode = Some(mode);
                self.terminal.clear();
                self.frame = None;
                self.note = format!("Loaded {} program, entry {:#x}.", mode.label(), entry);
                false
            }
            Event::Status(s) => {
                self.status = *s;
                false
            }
            Event::Output(bytes) => {
                let text = String::from_utf8_lossy(&bytes);
                self.terminal.push_str(&text);
                if self.terminal.len() > TERMINAL_CAP_CHARS {
                    let cut = self.terminal.len() - TERMINAL_CAP_CHARS;
                    self.terminal = self.terminal[cut..].to_string();
                }
                true
            }
            Event::Frame(f) => {
                let Frame {
                    width,
                    height,
                    rgba,
                } = f;
                let handle = ImageHandle::from_rgba(width, height, rgba);
                self.frame = Some((width, height, handle));
                false
            }
            Event::Error(msg) => {
                self.note = format!("Error: {msg}");
                false
            }
            Event::Note(msg) => {
                self.note = msg;
                false
            }
            Event::Finished { code, reason } => {
                self.note = match code {
                    Some(c) => format!("Finished: {reason} (exit {c})"),
                    None => format!("Finished: {reason}"),
                };
                false
            }
            Event::Stopped => {
                // The thread's reply to Command::Stop. It arrives
                // after any output already queued, so clearing here
                // wipes stale output that was in flight when Stop
                // was pressed. Fields were already cleared in the
                // Stop handler itself — do NOT clear them here: the
                // user may have typed a new path while the reply
                // was in flight, and wiping it would be wrong.
                self.loaded_mode = None;
                self.status = StatusSnapshot::unloaded();
                self.terminal.clear();
                self.frame = None;
                self.note = "Stopped. Emulator cleared — load another program.".to_string();
                false
            }
        }
    }

    /// Drain the emulator event channel; true when the terminal grew.
    fn drain_events(&mut self) -> bool {
        let mut terminal_grew = false;
        while let Ok(event) = self.evt_rx.try_recv() {
            if self.apply_event(event) {
                terminal_grew = true;
            }
        }
        terminal_grew
    }

    fn load_from_paths(&mut self) {
        let read = |path: &str| -> Result<Vec<u8>, String> {
            std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))
        };
        // Disk image for system-mode guests (bare-metal ELF and
        // Linux kernel alike): read once here, attached at load
        // time by the thread — the CLI `--disk` path. Empty field
        // = no disk, exactly as before. User mode has no bus, so
        // the field is ignored there.
        let disk = match self.load_kind {
            LoadKind::System | LoadKind::Kernel if !self.disk_path.trim().is_empty() => {
                match read(self.disk_path.trim()) {
                    Ok(b) => Some(b),
                    Err(e) => {
                        self.note = format!("Error: {e}");
                        return;
                    }
                }
            }
            _ => None,
        };
        match self.load_kind {
            LoadKind::User => match read(self.elf_path.trim()) {
                Ok(bytes) => {
                    let name = self.elf_path.trim().to_string();
                    self.send(Command::LoadUser {
                        bytes,
                        argv: vec![name],
                    });
                }
                Err(e) => self.note = format!("Error: {e}"),
            },
            LoadKind::System => match read(self.elf_path.trim()) {
                Ok(bytes) => self.send(Command::LoadSystem { bytes, disk }),
                Err(e) => self.note = format!("Error: {e}"),
            },
            LoadKind::Kernel => {
                let kernel = match read(self.kernel_path.trim()) {
                    Ok(b) => b,
                    Err(e) => {
                        self.note = format!("Error: {e}");
                        return;
                    }
                };
                let initrd = if self.initrd_path.trim().is_empty() {
                    None
                } else {
                    match read(self.initrd_path.trim()) {
                        Ok(b) => Some(b),
                        Err(e) => {
                            self.note = format!("Error: {e}");
                            return;
                        }
                    }
                };
                self.send(Command::LoadKernel {
                    kernel,
                    initrd,
                    bootargs: self.bootargs.clone(),
                    disk,
                });
            }
        }
    }

    /// Apply a disk path chosen in the Browse dialog: fill the disk
    /// field. When a system-mode program (bare-metal ELF or Linux
    /// kernel) is already loaded, reload it with the disk attached:
    /// the disk only takes effect at load time, and picking the
    /// kernel first and the disk second used to leave the loaded
    /// guest with no disk at all — Linux then failed every read
    /// with EIO and panicked at mount_root, RustOS reported
    /// Disk(OutOfRange) — silently, because the note only said the
    /// disk "attaches when the program is loaded". The kernel/ELF
    /// pickers already load immediately; the disk picker now does
    /// the same when there is a program to reload (a running guest
    /// restarts, like Reset). With nothing loaded — or a user-mode
    /// program, which has no bus — it still just fills the field.
    fn apply_disk_path(&mut self, path: String) {
        self.disk_path = path.clone();
        match self.loaded_mode {
            Some(EmuMode::System) | Some(EmuMode::Kernel) => {
                // Reload the same kind of program that is loaded,
                // even if the kind radio was switched since.
                self.load_kind = match self.loaded_mode {
                    Some(EmuMode::System) => LoadKind::System,
                    _ => LoadKind::Kernel,
                };
                self.note = format!("Disk set: {path} — reloading program with the disk attached.");
                self.load_from_paths();
            }
            _ => {
                self.note = format!(
                    "Disk set: {path} — attaches when the program is loaded (boot-time only)."
                );
            }
        }
    }

    /// Apply a kernel path chosen in the Browse dialog: fill the
    /// kernel field and load exactly as if the path had been typed
    /// and Enter pressed — same validation, same error note, same
    /// `Command::LoadKernel` to the emulator thread.
    fn apply_kernel_path(&mut self, path: String) {
        self.load_kind = LoadKind::Kernel;
        self.kernel_path = path;
        self.load_from_paths();
    }

    /// Apply an ELF path chosen in the Browse dialog: fill the ELF
    /// field and load exactly as if the path had been typed and
    /// Enter pressed — same validation, same error note, same load
    /// `Command` to the emulator thread. The load kind (user vs
    /// bare-metal) is whatever the kind row currently selects; the
    /// picker never switches modes.
    fn apply_elf_path(&mut self, path: String) {
        self.elf_path = path;
        self.load_from_paths();
    }

    /// Clear everything back to the app-startup slate after a Stop
    /// (the thread does the same on its side when it handles
    /// `Command::Stop`): the loaded program is forgotten, the
    /// terminal and display are wiped, and every program path
    /// field is emptied — including the disk field, so no stale
    /// disk attaches to the next load. Speed / budget / RAM size
    /// are settings, not program state, and the load-kind
    /// selection is left alone, so all survive a Stop.
    fn stop_cleanup(&mut self) {
        self.loaded_mode = None;
        self.status = StatusSnapshot::unloaded();
        self.terminal.clear();
        self.terminal_input.clear();
        self.frame = None;
        self.elf_path.clear();
        self.kernel_path.clear();
        self.disk_path.clear();
        self.initrd_path.clear();
        self.bootargs = "console=ttyS0".to_string();
        self.display_pressed = false;
        self.display_keyboard_armed = false;
        self.last_display_point = None;
        self.note = "Stopped. Emulator cleared — load another program.".to_string();
    }

    /// Map a host key to a Linux input key code (evdev) for
    /// virtio-input. Returns None for keys with no mapping.
    fn key_code(key: &keyboard::Key) -> Option<u16> {
        match key {
            keyboard::Key::Named(named) => match named {
                keyboard::key::Named::Enter => Some(28),
                keyboard::key::Named::Escape => Some(1),
                keyboard::key::Named::Tab => Some(15),
                keyboard::key::Named::Backspace => Some(14),
                keyboard::key::Named::ArrowUp => Some(103),
                keyboard::key::Named::ArrowDown => Some(108),
                keyboard::key::Named::ArrowLeft => Some(105),
                keyboard::key::Named::ArrowRight => Some(106),
                _ => None,
            },
            keyboard::Key::Character(c) => {
                let ch = c.chars().next()?;
                let code = match ch {
                    'a'..='z' => [
                        30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31,
                        20, 22, 47, 17, 45, 21, 44,
                    ][(ch as u8 - b'a') as usize],
                    '0'..='9' => [11, 2, 3, 4, 5, 6, 7, 8, 9, 10][(ch as u8 - b'0') as usize],
                    ' ' => 57,
                    _ => return None,
                };
                Some(code)
            }
            keyboard::Key::Unidentified => None,
        }
    }

    /// Settings for the display window: a real server-decorated
    /// window (KWin draws the frame on Plasma/Wayland, so it can
    /// be moved, resized and closed like QEMU's GTK display
    /// window), sized to the usual guest frame, resizable.
    /// `exit_on_close_request` stays true (the default): closing
    /// it closes only that window, never the app.
    fn display_window_settings() -> window::Settings {
        window::Settings {
            size: cosmic::iced::Size::new(1024.0, 768.0),
            min_size: Some(cosmic::iced::Size::new(320.0, 240.0)),
            ..Default::default()
        }
    }

    /// The live guest display, rendered in its own window (see
    /// [`Application::view_window`]): the framebuffer image with
    /// click/drag touch and the keyboard-arm toggle — the same
    /// frames the old embedded panel showed, now filling the
    /// window. When there is no frame it shows the same
    /// placeholder text as before (including the black/idle state
    /// with nothing loaded), in all three modes.
    fn display_view(&self) -> Element<'_, Message> {
        // The display window bypasses libcosmic's main-window template
        // (`view_main`), which is what paints the main window's dark
        // background — without this container the window renders
        // transparent and the desktop shows through. Same theme window
        // background as the template; square corners because the
        // display window is server-decorated, so a rounded container
        // would leave transparent slivers in the corners.
        widget::container(
            widget::column(vec![
                widget::row(vec![
                    widget::text::heading("Display").into(),
                    widget::text(match &self.frame {
                        Some((w, h, _)) => format!("{w}×{h}"),
                        None => String::new(),
                    })
                    .into(),
                    widget::button::text(if self.display_keyboard_armed {
                        "Keyboard → guest: ON"
                    } else {
                        "Keyboard → guest: OFF"
                    })
                    .on_press(Message::ToggleDisplayKeyboard)
                    .into(),
                ])
                .spacing(8)
                .into(),
                widget::container({
                    let display_content: Element<'_, Message> = match &self.frame {
                        Some((_, _, handle)) => widget::mouse_area(
                            widget::image(handle.clone())
                                .width(Length::Fill)
                                .content_fit(cosmic::iced::ContentFit::Contain),
                        )
                        .on_press(Message::DisplayPressed)
                        .on_release(Message::DisplayReleased)
                        .on_move(Message::DisplayMoved)
                        .into(),
                        None => widget::text(match self.loaded_mode {
                            Some(EmuMode::User) => "No frame: user mode has no framebuffer.",
                            Some(_) => "No frame yet — load a system-mode program.",
                            None => "No frame yet — load a program first.",
                        })
                        .into(),
                    };
                    display_content
                })
                .height(Length::Fill)
                .into(),
            ])
            .spacing(8)
            .padding(12)
            .width(Length::Fill)
            .height(Length::Fill),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .class(cosmic::theme::Container::custom(display_background_style))
        .into()
    }
}

/// Background style for the display window: the same theme window
/// background the main window gets from libcosmic's template
/// (`view_main` paints `theme.cosmic().background(theme.transparent).base`),
/// so the display window matches the emulator in both light and dark
/// themes. Square, borderless: the display window is server-decorated.
fn display_background_style(
    theme: &cosmic::theme::Theme,
) -> cosmic::iced::widget::container::Style {
    cosmic::iced::widget::container::Style {
        background: Some(cosmic::iced::Background::Color(
            theme.cosmic().background(theme.transparent).base.into(),
        )),
        ..Default::default()
    }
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
        core.window.header_title = "RV64 Emulator".to_string();
        let (cmd_tx, evt_rx) = spawn_emulator();
        // Guest RAM steps are capped by the host's RAM, leaving a
        // reserve for the host OS (see `host_ram`); the default
        // step is the long-standing 128 MiB.
        let host_ram_mb = host_ram::host_total_mb();
        let ram_steps = host_ram::steps_for_host(host_ram_mb);
        // The display opens in its own window at startup, like
        // QEMU's separate display window. The id is known as soon
        // as `window::open` returns, so it is stored right away;
        // the task reports back when the window actually opens, and
        // the title is set then (see `DisplayWindowOpened`).
        let (display_id, spawn_display) = window::open(Self::display_window_settings());
        (
            Self {
                core,
                cmd_tx,
                evt_rx,
                status: StatusSnapshot::unloaded(),
                loaded_mode: None,
                note: "No program loaded. Load the demo hello or browse for a file below."
                    .to_string(),
                terminal: String::new(),
                terminal_input: String::new(),
                frame: None,
                load_kind: LoadKind::System,
                elf_path: String::new(),
                kernel_path: String::new(),
                disk_path: String::new(),
                initrd_path: String::new(),
                bootargs: "console=ttyS0".to_string(),
                speed_text: "1000000".to_string(),
                budget_text: String::new(),
                ram_index: 0,
                ram_steps,
                host_ram_mb,
                display_pressed: false,
                last_display_point: None,
                display_keyboard_armed: false,
                display_window: Some(display_id),
            },
            Task::batch(vec![
                cosmic::command::set_theme(cosmic::Theme::dark()),
                spawn_display.map(|id| cosmic::Action::App(Message::DisplayWindowOpened(id))),
            ]),
        )
    }

    fn subscription(&self) -> cosmic::iced::Subscription<Self::Message> {
        cosmic::iced::Subscription::batch(vec![
            cosmic::iced::time::every(Duration::from_millis(50)).map(|_| Message::Poll),
            event::listen().map(|e| Message::IcedEvent(Box::new(e))),
            // Reports when any window closes — the display window
            // included, whether the user closed it from the WM or
            // the app did (see `DisplayWindowClosed`).
            window::close_events().map(Message::DisplayWindowClosed),
        ])
    }

    fn update(&mut self, message: Self::Message) -> Task<Self::Message> {
        match message {
            Message::Poll => {
                if self.drain_events() {
                    return snap_to(
                        WidgetId::new(TERMINAL_SCROLL_ID),
                        RelativeOffset::END.into(),
                    );
                }
                Task::none()
            }
            Message::IcedEvent(ev) => {
                // Keyboard -> virtio-input, only while armed (arming
                // is a deliberate click on the display or the toggle
                // button, so typing in text fields never leaks keys
                // into the guest).
                if !self.display_keyboard_armed {
                    return Task::none();
                }
                let cosmic::iced::Event::Keyboard(key_ev) = *ev else {
                    return Task::none();
                };
                let (key, pressed) = match key_ev {
                    keyboard::Event::KeyPressed { key, .. } => (key, true),
                    keyboard::Event::KeyReleased { key, .. } => (key, false),
                    _ => return Task::none(),
                };
                if let Some(code) = Self::key_code(&key) {
                    self.send(Command::InputEvent(rv_devices::InputEvent::key(
                        code, pressed,
                    )));
                    self.send(Command::InputEvent(rv_devices::InputEvent::syn()));
                }
                Task::none()
            }
            Message::Run => {
                self.send(Command::Run);
                Task::none()
            }
            Message::Pause => {
                self.send(Command::Pause);
                Task::none()
            }
            Message::Step => {
                self.send(Command::Step);
                Task::none()
            }
            Message::Reset => {
                self.send(Command::Reset);
                Task::none()
            }
            Message::Stop => {
                // Halt the thread first, then clear the UI to the
                // startup slate; the thread's Event::Stopped reply
                // clears the terminal / frame again on arrival, so
                // stale output already in flight cannot come back.
                // Safe with nothing loaded and safe twice: the
                // thread always replies and never errors on Stop.
                self.send(Command::Stop);
                self.stop_cleanup();
                Task::none()
            }
            Message::LoadDemoHello => {
                self.load_kind = LoadKind::System;
                match demo_hello() {
                    Ok(bytes) => self.send(Command::LoadSystem { bytes, disk: None }),
                    Err(e) => self.note = format!("Error: demo hello is corrupt: {e}"),
                }
                Task::none()
            }
            Message::Load => {
                self.load_from_paths();
                Task::none()
            }
            Message::LoadKindSelected(kind) => {
                self.load_kind = kind;
                Task::none()
            }
            Message::ElfPathChanged(v) => {
                self.elf_path = v;
                Task::none()
            }
            Message::KernelPathChanged(v) => {
                self.kernel_path = v;
                Task::none()
            }
            Message::BrowseElf => {
                // Async task, same as the other dialogs: the UI and
                // the emulator thread keep going while it is open.
                // The filter only suggests ELF-looking files; the
                // user can still pick anything via "All files".
                cosmic::task::future(async move {
                    use cosmic::dialog::file_chooser::{self, FileFilter};
                    let elf_filter = FileFilter::new("ELF files").glob("*.elf").glob("*.bin");
                    let dialog = file_chooser::open::Dialog::new()
                        .title("Choose an ELF program")
                        .filter(elf_filter.clone())
                        .filter(FileFilter::new("All files").glob("*"))
                        .current_filter(elf_filter);
                    match dialog.open_file().await {
                        Ok(response) => match response.url().to_file_path() {
                            Ok(path) => {
                                Message::ElfFilePicked(Some(path.to_string_lossy().into_owned()))
                            }
                            Err(()) => Message::ElfDialogFailed(format!(
                                "{} is not a local file",
                                response.url()
                            )),
                        },
                        Err(file_chooser::Error::Cancelled) => Message::ElfFilePicked(None),
                        Err(why) => Message::ElfDialogFailed(format!("{why}")),
                    }
                })
            }
            Message::ElfFilePicked(picked) => {
                // Cancelled: change nothing.
                if let Some(path) = picked {
                    self.apply_elf_path(path);
                }
                Task::none()
            }
            Message::ElfDialogFailed(why) => {
                self.note = format!("Error: file dialog failed: {why}");
                Task::none()
            }
            Message::BrowseKernel => {
                // Async task: the dialog runs on the portal while the
                // UI and the emulator thread keep going. The filter
                // only suggests kernel-looking files; the user can
                // still pick anything via "All files".
                cosmic::task::future(async move {
                    use cosmic::dialog::file_chooser::{self, FileFilter};
                    let kernel_filter = FileFilter::new("Kernel files")
                        .glob("*vmlinux*")
                        .glob("*.elf")
                        .glob("*.bin")
                        .glob("Image*");
                    let dialog = file_chooser::open::Dialog::new()
                        .title("Choose a Linux kernel")
                        .filter(kernel_filter.clone())
                        .filter(FileFilter::new("All files").glob("*"))
                        .current_filter(kernel_filter);
                    match dialog.open_file().await {
                        Ok(response) => match response.url().to_file_path() {
                            Ok(path) => {
                                Message::KernelFilePicked(Some(path.to_string_lossy().into_owned()))
                            }
                            Err(()) => Message::KernelDialogFailed(format!(
                                "{} is not a local file",
                                response.url()
                            )),
                        },
                        Err(file_chooser::Error::Cancelled) => Message::KernelFilePicked(None),
                        Err(why) => Message::KernelDialogFailed(format!("{why}")),
                    }
                })
            }
            Message::KernelFilePicked(picked) => {
                // Cancelled: change nothing.
                if let Some(path) = picked {
                    self.apply_kernel_path(path);
                }
                Task::none()
            }
            Message::KernelDialogFailed(why) => {
                self.note = format!("Error: file dialog failed: {why}");
                Task::none()
            }
            Message::DiskPathChanged(v) => {
                self.disk_path = v;
                Task::none()
            }
            Message::BrowseDisk => {
                // Async task, same as the kernel dialog: the UI and
                // the emulator thread keep going while it is open.
                // The filter only suggests disk-looking files; the
                // user can still pick anything via "All files".
                cosmic::task::future(async move {
                    use cosmic::dialog::file_chooser::{self, FileFilter};
                    let disk_filter = FileFilter::new("Disk images")
                        .glob("*.img")
                        .glob("*.raw")
                        .glob("*.bin");
                    let dialog = file_chooser::open::Dialog::new()
                        .title("Choose a disk image")
                        .filter(disk_filter.clone())
                        .filter(FileFilter::new("All files").glob("*"))
                        .current_filter(disk_filter);
                    match dialog.open_file().await {
                        Ok(response) => match response.url().to_file_path() {
                            Ok(path) => {
                                Message::DiskFilePicked(Some(path.to_string_lossy().into_owned()))
                            }
                            Err(()) => Message::DiskDialogFailed(format!(
                                "{} is not a local file",
                                response.url()
                            )),
                        },
                        Err(file_chooser::Error::Cancelled) => Message::DiskFilePicked(None),
                        Err(why) => Message::DiskDialogFailed(format!("{why}")),
                    }
                })
            }
            Message::DiskFilePicked(picked) => {
                // Cancelled: change nothing. Picked: fill the field
                // only — the disk attaches when the program is loaded
                // (see `apply_disk_path`).
                if let Some(path) = picked {
                    self.apply_disk_path(path);
                }
                Task::none()
            }
            Message::DiskDialogFailed(why) => {
                self.note = format!("Error: file dialog failed: {why}");
                Task::none()
            }
            Message::InitrdPathChanged(v) => {
                self.initrd_path = v;
                Task::none()
            }
            Message::BootargsChanged(v) => {
                self.bootargs = v;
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
                    Err(_) => self.note = "Error: speed must be a number (0 = unpaced)".into(),
                }
                let budget = self.budget_text.trim();
                if budget.is_empty() {
                    self.send(Command::SetBudget(None));
                } else {
                    match budget.parse::<u64>() {
                        Ok(v) => self.send(Command::SetBudget(Some(v))),
                        Err(_) => {
                            self.note = "Error: budget must be a number (empty = none)".into()
                        }
                    }
                }
                Task::none()
            }
            Message::RamSliderChanged(idx) => {
                // Dragging only moves the selection; the size is
                // applied on release, so a drag does not reload
                // the guest once per tick.
                let max = self.ram_steps.len().saturating_sub(1) as u32;
                self.ram_index = idx.min(max);
                Task::none()
            }
            Message::RamSliderReleased => {
                let Some(&mb) = self.ram_steps.get(self.ram_index as usize) else {
                    return Task::none();
                };
                self.send(Command::SetRamSize(mb * 1024 * 1024));
                self.note = match self.loaded_mode {
                    Some(EmuMode::System) | Some(EmuMode::Kernel) => format!(
                        "RAM size set to {} — reloading program with the new RAM size.",
                        host_ram::ram_label(mb)
                    ),
                    _ => format!(
                        "RAM size set to {} — applies when the program is loaded (boot-time only).",
                        host_ram::ram_label(mb)
                    ),
                };
                Task::none()
            }
            Message::TerminalInputChanged(v) => {
                self.terminal_input = v;
                Task::none()
            }
            Message::TerminalSubmit => {
                if !self.terminal_input.is_empty() {
                    let mut bytes = self.terminal_input.clone().into_bytes();
                    bytes.push(b'\n');
                    self.send(Command::InputBytes(bytes));
                    self.terminal_input.clear();
                }
                Task::none()
            }
            Message::SendByte(b) => {
                self.send(Command::InputBytes(vec![b]));
                Task::none()
            }
            Message::SendArrow(seq) => {
                self.send(Command::InputBytes(seq.as_bytes().to_vec()));
                Task::none()
            }
            Message::DisplayPressed => {
                self.display_pressed = true;
                self.display_keyboard_armed = true;
                self.send(Command::InputEvent(rv_devices::InputEvent::touch(true)));
                self.send(Command::InputEvent(rv_devices::InputEvent::syn()));
                Task::none()
            }
            Message::DisplayReleased => {
                self.display_pressed = false;
                self.send(Command::InputEvent(rv_devices::InputEvent::touch(false)));
                self.send(Command::InputEvent(rv_devices::InputEvent::syn()));
                Task::none()
            }
            Message::DisplayMoved(point) => {
                if self.display_pressed {
                    if let Some(last) = self.last_display_point {
                        let dx = (point.x - last.x) as i32;
                        let dy = (point.y - last.y) as i32;
                        if dx != 0 {
                            self.send(Command::InputEvent(rv_devices::InputEvent::rel_x(dx)));
                        }
                        if dy != 0 {
                            self.send(Command::InputEvent(rv_devices::InputEvent::rel_y(dy)));
                        }
                        if dx != 0 || dy != 0 {
                            self.send(Command::InputEvent(rv_devices::InputEvent::syn()));
                        }
                    }
                }
                self.last_display_point = Some(point);
                Task::none()
            }
            Message::ToggleDisplayKeyboard => {
                self.display_keyboard_armed = !self.display_keyboard_armed;
                self.note = if self.display_keyboard_armed {
                    "Display keyboard armed: host keys go to virtio-input.".to_string()
                } else {
                    "Display keyboard disarmed.".to_string()
                };
                Task::none()
            }
            Message::ToggleDisplayWindow => {
                if let Some(id) = self.display_window.take() {
                    // Hide: close the window. The state is cleared
                    // here so the button flips immediately; the
                    // close_events subscription also reports the
                    // close, but by then there is nothing to clear.
                    // The emulator is untouched and keeps running.
                    self.display_keyboard_armed = false;
                    self.display_pressed = false;
                    self.last_display_point = None;
                    window::close(id)
                } else {
                    // Show: open a fresh display window. Same
                    // settings as at startup; the title is set when
                    // the open task reports back.
                    let (id, spawn) = window::open(Self::display_window_settings());
                    self.display_window = Some(id);
                    spawn.map(|id| cosmic::Action::App(Message::DisplayWindowOpened(id)))
                }
            }
            Message::DisplayWindowOpened(id) => {
                self.display_window = Some(id);
                self.set_window_title("RV64 Emulator — Display".to_string(), id)
            }
            Message::DisplayWindowClosed(id) => {
                // The user closed the display window from the WM
                // (or it closed another way): forget it so the
                // main-window button flips back to "Show display"
                // and a later toggle opens a fresh window. A close
                // for any other window is ignored. The emulator
                // keeps running — closing the display never stops
                // the guest.
                if self.display_window == Some(id) {
                    self.display_window = None;
                    self.display_keyboard_armed = false;
                    self.display_pressed = false;
                    self.last_display_point = None;
                }
                Task::none()
            }
        }
    }

    fn view(&self) -> Element<'_, Self::Message> {
        // --- Controls row (step 2) ---
        let controls = widget::row(vec![
            widget::button::text("Run").on_press(Message::Run).into(),
            widget::button::text("Pause")
                .on_press(Message::Pause)
                .into(),
            widget::button::text("Step").on_press(Message::Step).into(),
            widget::button::text("Reset")
                .on_press(Message::Reset)
                .into(),
            widget::button::text("Stop").on_press(Message::Stop).into(),
            widget::text(self.status.status_line()).into(),
        ])
        .spacing(8);

        // --- Speed + budget row (step 2) ---
        let speed = widget::row(vec![
            widget::text("Speed (instr/s):").into(),
            widget::text_input("1000000", self.speed_text.as_str())
                .on_input(Message::SpeedChanged)
                .width(Length::Fixed(120.0))
                .into(),
            widget::text("Budget (instr):").into(),
            widget::text_input("empty = none", self.budget_text.as_str())
                .on_input(Message::BudgetChanged)
                .width(Length::Fixed(120.0))
                .into(),
            widget::button::text("Apply")
                .on_press(Message::ApplySpeedBudget)
                .into(),
        ])
        .spacing(8);

        // --- Load row (step 5) ---
        let kind_row = widget::row(vec![
            widget::button::text("User ELF")
                .on_press(Message::LoadKindSelected(LoadKind::User))
                .into(),
            widget::button::text("Bare-metal ELF")
                .on_press(Message::LoadKindSelected(LoadKind::System))
                .into(),
            widget::button::text("Linux kernel")
                .on_press(Message::LoadKindSelected(LoadKind::Kernel))
                .into(),
            widget::text(match self.load_kind {
                LoadKind::User => "user mode",
                LoadKind::System => "bare-metal (system)",
                LoadKind::Kernel => "Linux kernel (system)",
            })
            .into(),
        ])
        .spacing(8);
        let mut load_column: Vec<Element<'_, Message>> = vec![kind_row.into()];
        match self.load_kind {
            LoadKind::User | LoadKind::System => {
                load_column.push(
                    widget::row(vec![
                        widget::text("ELF path:").into(),
                        widget::text_input("/path/to/program.elf", self.elf_path.as_str())
                            .on_input(Message::ElfPathChanged)
                            .on_submit(|_| Message::Load)
                            .width(Length::Fill)
                            .into(),
                        widget::button::text("Browse...")
                            .on_press(Message::BrowseElf)
                            .into(),
                    ])
                    .spacing(8)
                    .into(),
                );
            }
            LoadKind::Kernel => {
                load_column.push(
                    widget::row(vec![
                        widget::text("Kernel:").into(),
                        widget::text_input("/path/to/vmlinux", self.kernel_path.as_str())
                            .on_input(Message::KernelPathChanged)
                            .on_submit(|_| Message::Load)
                            .width(Length::Fill)
                            .into(),
                        widget::button::text("Browse...")
                            .on_press(Message::BrowseKernel)
                            .into(),
                    ])
                    .spacing(8)
                    .into(),
                );
                load_column.push(
                    widget::row(vec![
                        widget::text("Initrd:").into(),
                        widget::text_input("optional /path/to/initrd", self.initrd_path.as_str())
                            .on_input(Message::InitrdPathChanged)
                            .on_submit(|_| Message::Load)
                            .width(Length::Fill)
                            .into(),
                    ])
                    .spacing(8)
                    .into(),
                );
                load_column.push(
                    widget::row(vec![
                        widget::text("Bootargs:").into(),
                        widget::text_input("console=ttyS0", self.bootargs.as_str())
                            .on_input(Message::BootargsChanged)
                            .on_submit(|_| Message::Load)
                            .width(Length::Fill)
                            .into(),
                    ])
                    .spacing(8)
                    .into(),
                );
            }
        }
        // Disk row (system-mode guests only — bare-metal ELF and
        // Linux kernel alike; user mode has no bus). One shared
        // field: the disk attaches when the program is loaded.
        if matches!(self.load_kind, LoadKind::System | LoadKind::Kernel) {
            load_column.push(
                widget::row(vec![
                    widget::text("Disk:").into(),
                    widget::text_input("optional /path/to/disk.img", self.disk_path.as_str())
                        .on_input(Message::DiskPathChanged)
                        .on_submit(|_| Message::Load)
                        .width(Length::Fill)
                        .into(),
                    widget::button::text("Browse...")
                        .on_press(Message::BrowseDisk)
                        .into(),
                ])
                .spacing(8)
                .into(),
            );
            // RAM row (system-mode guests only — user mode has no
            // bus, so the size is meaningless there). A slider over
            // the host-capped steps; the size applies at load time
            // and a loaded program is reloaded on release, like
            // the disk picker. The host line states the cap's
            // basis so the limit is never a mystery number.
            let max_idx = self.ram_steps.len().saturating_sub(1) as u32;
            let selected_mb = self
                .ram_steps
                .get(self.ram_index as usize)
                .copied()
                .unwrap_or(host_ram::RAM_DEFAULT_MB);
            let host_note = match self.host_ram_mb {
                Some(total) => format!(
                    "host {} · max guest {}",
                    host_ram::ram_label(total),
                    host_ram::ram_label(host_ram::max_guest_mb(total))
                ),
                None => "host RAM unknown — capped at 4 GiB".to_string(),
            };
            load_column.push(
                widget::row(vec![
                    widget::text("RAM:").into(),
                    widget::slider(0..=max_idx, self.ram_index, Message::RamSliderChanged)
                        .step(1u32)
                        .on_release(Message::RamSliderReleased)
                        .width(Length::Fixed(200.0))
                        .into(),
                    widget::text(host_ram::ram_label(selected_mb)).into(),
                    widget::text(format!("({host_note})")).into(),
                ])
                .spacing(8)
                .into(),
            );
        }
        load_column.push(
            widget::row(vec![
                widget::button::text("Load demo hello")
                    .on_press(Message::LoadDemoHello)
                    .into(),
                widget::text("Demo hello is the embedded bare-metal hello.elf (system mode).")
                    .into(),
            ])
            .spacing(8)
            .into(),
        );
        let load_section = widget::column(load_column).spacing(8);

        // --- Terminal (step 3) ---
        let terminal_text = if self.terminal.is_empty() {
            "(no output yet)".to_string()
        } else {
            self.terminal.clone()
        };
        let terminal_view =
            widget::scrollable(widget::text(terminal_text).font(cosmic::iced::Font::MONOSPACE))
                .id(WidgetId::new(TERMINAL_SCROLL_ID))
                .height(Length::Fixed(180.0));
        let terminal_input_row = widget::row(vec![
            widget::text_input("type here, Enter to send", self.terminal_input.as_str())
                .on_input(Message::TerminalInputChanged)
                .on_submit(|_| Message::TerminalSubmit)
                .width(Length::Fill)
                .into(),
            widget::button::text("Send")
                .on_press(Message::TerminalSubmit)
                .into(),
            widget::button::text("Enter")
                .on_press(Message::SendByte(b'\r'))
                .into(),
            widget::button::text("Esc")
                .on_press(Message::SendByte(0x1b))
                .into(),
            widget::button::text("Tab")
                .on_press(Message::SendByte(b'\t'))
                .into(),
            widget::button::text("↑")
                .on_press(Message::SendArrow("\x1b[A"))
                .into(),
            widget::button::text("↓")
                .on_press(Message::SendArrow("\x1b[B"))
                .into(),
            widget::button::text("←")
                .on_press(Message::SendArrow("\x1b[D"))
                .into(),
            widget::button::text("→")
                .on_press(Message::SendArrow("\x1b[C"))
                .into(),
        ])
        .spacing(6);
        let terminal_hint = if self.loaded_mode == Some(EmuMode::User) {
            "User mode: guest stdin is not wired (bridge reads host stdin); input is dropped."
        } else {
            "System mode: input goes to the guest UART."
        };

        // --- Display window row ---
        // The live display itself lives in its own window (see
        // `view_window`); this row only shows its resolution and
        // the show/hide control. The emulator keeps running with
        // the window closed, and the button reopens it.
        let display_row = widget::row(vec![
            widget::text::heading("Display").into(),
            widget::text(match &self.frame {
                Some((w, h, _)) => format!("{w}×{h}"),
                None => String::new(),
            })
            .into(),
            widget::button::text(if self.display_window.is_some() {
                "Hide display"
            } else {
                "Show display"
            })
            .on_press(Message::ToggleDisplayWindow)
            .into(),
            widget::text("The guest display opens in its own window.").into(),
        ])
        .spacing(8);

        // --- Registers (step 5) ---
        let mut reg_rows: Vec<Element<'_, Message>> = vec![widget::text(format!(
            "pc={:#x} mode={} cycles={} instret={} halted={} exit={}",
            self.status.pc,
            self.status.privilege,
            self.status.cycles,
            self.status.instret,
            self.status.halted,
            match self.status.exit_code {
                Some(c) => c.to_string(),
                None => "—".to_string(),
            },
        ))
        .into()];
        for chunk in self.status.regs.chunks(4).enumerate() {
            let (i, regs) = chunk;
            let mut cells: Vec<Element<'_, Message>> = Vec::new();
            for (j, v) in regs.iter().enumerate() {
                let idx = i * 4 + j;
                cells.push(
                    widget::text(format!("x{idx:<2} {:<4} = {:#018x}", REG_NAMES[idx], v))
                        .font(cosmic::iced::Font::MONOSPACE)
                        .into(),
                );
            }
            reg_rows.push(widget::row(cells).spacing(16).into());
        }
        let registers_section = widget::column(reg_rows).spacing(4);

        let content = widget::column(vec![
            widget::text::heading("RV64 Emulator").into(),
            controls.into(),
            speed.into(),
            load_section.into(),
            widget::text::heading("Terminal").into(),
            terminal_view.into(),
            terminal_input_row.into(),
            widget::text(terminal_hint).into(),
            display_row.into(),
            widget::text::heading("Registers").into(),
            registers_section.into(),
            widget::text(self.note.clone()).into(),
        ])
        .spacing(12)
        .padding(16);
        widget::container(widget::scrollable(content)).into()
    }

    /// Constructs the view for the display window. libcosmic calls
    /// this for every window that is not the main one; the only
    /// such window this app ever opens is the display window, so
    /// anything else gets a plain label instead of the default
    /// panic. The display view itself is the live framebuffer
    /// (same frames the old embedded panel showed), with the same
    /// click/drag touch and keyboard-arm toggle.
    fn view_window(&self, id: window::Id) -> Element<'_, Self::Message> {
        if Some(id) == self.display_window {
            self.display_view()
        } else {
            widget::text("Unknown window").into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real `App` for headless tests: `Core::default()` is enough
    /// here because the tests only drive `update()` state transitions,
    /// never rendering. The emulator thread is real (spawned), but the
    /// tests never drain its event channel.
    fn test_app() -> App {
        let (cmd_tx, evt_rx) = spawn_emulator();
        App {
            core: Core::default(),
            cmd_tx,
            evt_rx,
            status: StatusSnapshot::unloaded(),
            loaded_mode: None,
            note: String::new(),
            terminal: String::new(),
            terminal_input: String::new(),
            frame: None,
            load_kind: LoadKind::System,
            elf_path: String::new(),
            kernel_path: String::new(),
            disk_path: String::new(),
            initrd_path: String::new(),
            bootargs: "console=ttyS0".to_string(),
            speed_text: "1000000".to_string(),
            budget_text: String::new(),
            // Deterministic steps for tests: the full list, as if
            // on a 16 GiB host; `init` computes the real ones.
            ram_index: 0,
            ram_steps: vec![128, 256, 512, 1024, 2048, 4096],
            host_ram_mb: Some(16384),
            display_pressed: false,
            last_display_point: None,
            display_keyboard_armed: false,
            display_window: None,
        }
    }

    #[test]
    fn elf_file_picked_fills_field_and_loads() {
        let mut app = test_app();
        // A real file (junk bytes): the read succeeds, so the ELF
        // load is sent to the emulator thread exactly as Enter in
        // the field would. Default test kind is bare-metal System.
        let path =
            std::env::temp_dir().join(format!("rv64-emu-gui-pick-elf-{}.bin", std::process::id()));
        std::fs::write(&path, b"\x7fELF junk, not a real program").unwrap();
        let picked = path.to_string_lossy().into_owned();
        let _ = app.update(Message::ElfFilePicked(Some(picked.clone())));
        assert_eq!(app.elf_path, picked);
        assert!(
            !app.note.starts_with("Error"),
            "readable picked file must load like typed input, note was: {}",
            app.note
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn elf_file_picked_missing_file_reports_error() {
        let mut app = test_app();
        let missing = std::env::temp_dir()
            .join(format!("rv64-emu-gui-nope-elf-{}.bin", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let _ = app.update(Message::ElfFilePicked(Some(missing.clone())));
        // Field is still filled (same as typing a bad path), but the
        // load fails through the same validation as typed input.
        assert_eq!(app.elf_path, missing);
        assert!(
            app.note.starts_with("Error: cannot read"),
            "note was: {}",
            app.note
        );
    }

    #[test]
    fn elf_dialog_cancelled_changes_nothing() {
        let mut app = test_app();
        app.elf_path = "/typed/program.elf".to_string();
        app.note = "kept".to_string();
        let _ = app.update(Message::ElfFilePicked(None));
        assert_eq!(app.elf_path, "/typed/program.elf");
        assert_eq!(app.note, "kept");
    }

    #[test]
    fn elf_file_picked_in_user_mode_keeps_user_kind() {
        let mut app = test_app();
        app.load_kind = LoadKind::User;
        let path =
            std::env::temp_dir().join(format!("rv64-emu-gui-pick-user-{}.elf", std::process::id()));
        std::fs::write(&path, b"\x7fELF junk, not a real program").unwrap();
        let picked = path.to_string_lossy().into_owned();
        let _ = app.update(Message::ElfFilePicked(Some(picked.clone())));
        // The picker must never switch modes: user mode stays user.
        assert_eq!(app.load_kind, LoadKind::User);
        assert_eq!(app.elf_path, picked);
        assert!(
            !app.note.starts_with("Error"),
            "readable picked file must load, note was: {}",
            app.note
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn load_message_with_readable_elf_loads_without_error() {
        let mut app = test_app();
        // Enter in the field (Message::Load) with a readable file
        // sends the load, same as the old Load button did.
        let path =
            std::env::temp_dir().join(format!("rv64-emu-gui-load-{}.elf", std::process::id()));
        std::fs::write(&path, b"\x7fELF junk, not a real program").unwrap();
        app.elf_path = path.to_string_lossy().into_owned();
        let _ = app.update(Message::Load);
        assert!(
            !app.note.starts_with("Error"),
            "readable typed path must load, note was: {}",
            app.note
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn load_message_with_missing_elf_reports_error() {
        let mut app = test_app();
        let missing = std::env::temp_dir()
            .join(format!("rv64-emu-gui-nope-load-{}.elf", std::process::id()))
            .to_string_lossy()
            .into_owned();
        app.elf_path = missing.clone();
        let _ = app.update(Message::Load);
        assert!(
            app.note.starts_with("Error: cannot read"),
            "note was: {}",
            app.note
        );
        assert!(app.note.contains(&missing), "note was: {}", app.note);
    }

    #[test]
    fn kernel_file_picked_fills_field_and_loads() {
        let mut app = test_app();
        // A real file (junk bytes): the read succeeds, so the kernel
        // load is sent to the emulator thread exactly as Load would.
        let path =
            std::env::temp_dir().join(format!("rv64-emu-gui-pick-{}.bin", std::process::id()));
        std::fs::write(&path, b"\x7fELF junk, not a real kernel").unwrap();
        let picked = path.to_string_lossy().into_owned();
        let _ = app.update(Message::KernelFilePicked(Some(picked.clone())));
        assert_eq!(app.load_kind, LoadKind::Kernel);
        assert_eq!(app.kernel_path, picked);
        assert!(
            !app.note.starts_with("Error"),
            "readable picked file must load like typed input, note was: {}",
            app.note
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn kernel_file_picked_missing_file_reports_error() {
        let mut app = test_app();
        let missing = std::env::temp_dir()
            .join(format!("rv64-emu-gui-nope-{}.bin", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let _ = app.update(Message::KernelFilePicked(Some(missing.clone())));
        // Field is still filled (same as typing a bad path), but the
        // load fails through the same validation as typed input.
        assert_eq!(app.kernel_path, missing);
        assert!(
            app.note.starts_with("Error: cannot read"),
            "note was: {}",
            app.note
        );
    }

    #[test]
    fn kernel_dialog_cancelled_changes_nothing() {
        let mut app = test_app();
        app.kernel_path = "/typed/kernel".to_string();
        app.note = "kept".to_string();
        let _ = app.update(Message::KernelFilePicked(None));
        assert_eq!(app.kernel_path, "/typed/kernel");
        assert_eq!(app.note, "kept");
    }

    /// Wait up to `timeout` for the emulator thread to report a
    /// (re)load on `app`'s event channel, ignoring other events
    /// (e.g. the status snapshot sent after a load).
    fn wait_for_loaded(app: &App, timeout: std::time::Duration) -> Option<(EmuMode, u64)> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            match app.evt_rx.try_recv() {
                Ok(Event::Loaded { mode, entry }) => return Some((mode, entry)),
                Ok(_) => {}
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    if std::time::Instant::now() >= deadline {
                        return None;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
            }
        }
    }

    #[test]
    fn disk_file_picked_reloads_loaded_system_program() {
        // Round 9: picking the kernel first and the disk second
        // used to leave the loaded guest with no disk at all —
        // Linux failed every read with EIO and panicked at
        // mount_root, RustOS reported Disk(OutOfRange) — because
        // the disk picker only filled the field. With a
        // system-mode program loaded it must now reload with the
        // disk attached (the thread reports a fresh Loaded event).
        let mut app = test_app();
        let elf_path =
            std::env::temp_dir().join(format!("rv64-emu-gui-r9-elf-{}.elf", std::process::id()));
        std::fs::write(&elf_path, demo_hello().expect("demo hello must decode")).unwrap();
        let disk_path =
            std::env::temp_dir().join(format!("rv64-emu-gui-r9-disk-{}.img", std::process::id()));
        std::fs::write(&disk_path, vec![0u8; 1024]).unwrap();
        app.load_kind = LoadKind::System;
        app.elf_path = elf_path.to_string_lossy().into_owned();
        app.loaded_mode = Some(EmuMode::System);
        let picked = disk_path.to_string_lossy().into_owned();
        let _ = app.update(Message::DiskFilePicked(Some(picked.clone())));
        assert_eq!(app.disk_path, picked);
        assert!(
            app.note
                .contains("reloading program with the disk attached"),
            "note must say the program is reloading, note was: {}",
            app.note
        );
        let loaded = wait_for_loaded(&app, std::time::Duration::from_secs(5));
        assert!(
            matches!(loaded, Some((EmuMode::System, _))),
            "thread must report a fresh System load after the disk pick, got: {loaded:?}"
        );
        std::fs::remove_file(&elf_path).unwrap();
        std::fs::remove_file(&disk_path).unwrap();
    }

    #[test]
    fn disk_file_picked_with_user_program_loaded_fills_only() {
        // User mode has no bus, so there is nothing to reload: the
        // picker still just fills the field, and no load happens.
        let mut app = test_app();
        app.loaded_mode = Some(EmuMode::User);
        let path =
            std::env::temp_dir().join(format!("rv64-emu-gui-r9-user-{}.img", std::process::id()));
        std::fs::write(&path, vec![0u8; 1024]).unwrap();
        let picked = path.to_string_lossy().into_owned();
        let _ = app.update(Message::DiskFilePicked(Some(picked.clone())));
        assert_eq!(app.disk_path, picked);
        assert!(
            app.note.contains("attaches when the program is loaded"),
            "note was: {}",
            app.note
        );
        assert!(
            wait_for_loaded(&app, std::time::Duration::from_millis(300)).is_none(),
            "no reload must happen for a user-mode program"
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn disk_file_picked_fills_field_and_notes_boot_time() {
        let mut app = test_app();
        // A real file (1 KiB of zeroes): picking fills the field
        // and notes the boot-time attach, but loads nothing — the
        // disk only takes effect when the program is loaded.
        let path =
            std::env::temp_dir().join(format!("rv64-emu-gui-disk-{}.img", std::process::id()));
        std::fs::write(&path, vec![0u8; 1024]).unwrap();
        let picked = path.to_string_lossy().into_owned();
        let load_kind_before = app.load_kind;
        let _ = app.update(Message::DiskFilePicked(Some(picked.clone())));
        assert_eq!(app.disk_path, picked);
        assert_eq!(
            app.load_kind, load_kind_before,
            "picking a disk must not switch modes"
        );
        assert!(
            app.note.contains("attaches when the program is loaded"),
            "note must say the disk is boot-time only, note was: {}",
            app.note
        );
        assert!(!app.note.starts_with("Error"), "note was: {}", app.note);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn disk_dialog_cancelled_changes_nothing() {
        let mut app = test_app();
        app.disk_path = "/typed/disk.img".to_string();
        app.note = "kept".to_string();
        let _ = app.update(Message::DiskFilePicked(None));
        assert_eq!(app.disk_path, "/typed/disk.img");
        assert_eq!(app.note, "kept");
    }

    #[test]
    fn load_with_missing_disk_reports_error() {
        let mut app = test_app();
        app.load_kind = LoadKind::System;
        // The disk is read before the program, so a missing disk
        // reports first — same validation as the other path fields.
        let missing = std::env::temp_dir()
            .join(format!("rv64-emu-gui-nope-disk-{}.img", std::process::id()))
            .to_string_lossy()
            .into_owned();
        app.disk_path = missing.clone();
        let _ = app.update(Message::Load);
        assert!(
            app.note.starts_with("Error: cannot read"),
            "note was: {}",
            app.note
        );
        assert!(app.note.contains(&missing), "note was: {}", app.note);
    }

    #[test]
    fn demo_hello_decodes_to_the_original_elf() {
        let bytes = demo_hello().expect("embedded demo hello must decode");
        // The original file: 6,224 bytes, md5 f79572efca651c57ea1c4c061bd84713.
        assert_eq!(bytes.len(), 6224);
        assert_eq!(&bytes[..4], b"\x7fELF");
        assert_eq!(bytes[4], 2, "ELF64");
        assert_eq!(bytes[5], 1, "little-endian");
        // e_machine at offset 18 (u16 LE): 243 = EM_RISCV.
        assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), 243);
    }

    #[test]
    fn base64_decoder_rejects_bad_input() {
        assert!(decode_base64("AB").is_err(), "length not a multiple of 4");
        assert!(decode_base64("AB*C").is_err(), "invalid character");
        assert!(decode_base64("A===").is_err(), "too much padding");
        assert!(decode_base64("AB=C").is_err(), "padding in the middle");
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("aGVs\nbG8=").unwrap(), b"hello");
    }

    /// A loaded-looking app for Stop tests: a program is loaded
    /// and running, the terminal has output, every path field is
    /// filled, and the display keyboard is armed.
    fn loaded_app() -> App {
        let mut app = test_app();
        app.loaded_mode = Some(EmuMode::System);
        app.status = StatusSnapshot {
            loaded: true,
            running: true,
            pc: 0x8020_0000,
            privilege: "M".to_string(),
            cycles: 42,
            instret: 42,
            halted: false,
            exit_code: None,
            regs: [7; 32],
        };
        app.terminal = "old guest output".to_string();
        app.terminal_input = "half typed".to_string();
        app.frame = Some((1, 1, ImageHandle::from_rgba(1, 1, vec![0u8; 4])));
        app.elf_path = "/some/program.elf".to_string();
        app.kernel_path = "/some/vmlinux".to_string();
        app.disk_path = "/some/disk.img".to_string();
        app.initrd_path = "/some/initrd".to_string();
        app.bootargs = "custom args".to_string();
        app.display_keyboard_armed = true;
        app.display_pressed = true;
        app.ram_index = 2;
        app.note = "running".to_string();
        app
    }

    #[test]
    fn stop_clears_fields_terminal_frame_and_loaded_state() {
        let mut app = loaded_app();
        let _ = app.update(Message::Stop);
        assert_eq!(app.loaded_mode, None, "loaded program must be forgotten");
        assert!(!app.status.loaded, "status must go back to unloaded");
        assert_eq!(app.status.pc, 0, "registers/pc must be cleared");
        assert_eq!(app.status.regs, [0; 32], "registers must be cleared");
        assert!(app.terminal.is_empty(), "terminal must be cleared");
        assert!(
            app.terminal_input.is_empty(),
            "terminal input must be cleared"
        );
        assert!(app.frame.is_none(), "display frame must be cleared");
        assert!(app.elf_path.is_empty(), "ELF path must be cleared");
        assert!(app.kernel_path.is_empty(), "kernel path must be cleared");
        assert!(app.disk_path.is_empty(), "disk path must be cleared");
        assert!(app.initrd_path.is_empty(), "initrd path must be cleared");
        assert_eq!(
            app.bootargs, "console=ttyS0",
            "bootargs must reset to the startup default"
        );
        assert!(!app.display_keyboard_armed, "display keyboard must disarm");
        assert!(!app.display_pressed, "display press must release");
        assert_eq!(
            app.note, "Stopped. Emulator cleared — load another program.",
            "note was: {}",
            app.note
        );
        // Speed / budget are settings, not program state: untouched.
        assert_eq!(app.speed_text, "1000000");
        // RAM size is a setting too: untouched by Stop.
        assert_eq!(app.ram_index, 2, "RAM size must survive Stop");
        assert_eq!(app.ram_steps, vec![128, 256, 512, 1024, 2048, 4096]);
    }

    #[test]
    fn stop_with_nothing_loaded_is_noop() {
        let mut app = test_app();
        let _ = app.update(Message::Stop);
        assert_eq!(app.loaded_mode, None);
        assert!(!app.status.loaded);
        assert!(app.terminal.is_empty());
        assert!(
            !app.note.starts_with("Error"),
            "Stop with nothing loaded must not error, note was: {}",
            app.note
        );
        assert_eq!(
            app.note, "Stopped. Emulator cleared — load another program.",
            "note was: {}",
            app.note
        );
    }

    #[test]
    fn stop_twice_is_safe() {
        let mut app = loaded_app();
        let _ = app.update(Message::Stop);
        let _ = app.update(Message::Stop);
        assert_eq!(app.loaded_mode, None);
        assert!(!app.status.loaded);
        assert!(app.terminal.is_empty());
        assert!(app.elf_path.is_empty());
        assert_eq!(
            app.note, "Stopped. Emulator cleared — load another program.",
            "note was: {}",
            app.note
        );
    }

    #[test]
    fn fresh_load_after_stop_works_with_no_stale_disk() {
        let mut app = test_app();
        app.load_kind = LoadKind::System;
        // A readable program and a missing disk: if Stop failed to
        // clear the disk field, the load below would fail reading
        // the stale disk before ever touching the program.
        let path =
            std::env::temp_dir().join(format!("rv64-emu-gui-stop-{}.elf", std::process::id()));
        std::fs::write(&path, b"\x7fELF junk, not a real program").unwrap();
        app.elf_path = path.to_string_lossy().into_owned();
        app.disk_path = std::env::temp_dir()
            .join(format!("rv64-emu-gui-nope-stop-{}.img", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let _ = app.update(Message::Stop);
        assert!(app.disk_path.is_empty(), "Stop must clear the disk field");
        assert!(app.elf_path.is_empty(), "Stop must clear the ELF field");
        // Try another one, as Joel would: re-pick the program.
        app.elf_path = path.to_string_lossy().into_owned();
        let _ = app.update(Message::Load);
        assert!(
            !app.note.starts_with("Error"),
            "fresh load after Stop must not trip on a stale disk, note was: {}",
            app.note
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn stopped_event_clears_terminal_and_loaded_state_but_not_fields() {
        let mut app = loaded_app();
        // Stale output already in flight when Stop was pressed,
        // then the thread's Stopped reply arrives: the output must
        // be wiped, but a path typed after the Stop press must
        // survive (the reply must not clear fields).
        app.elf_path = "/typed/after-stop.elf".to_string();
        assert!(app.apply_event(Event::Output(b"stale bytes".to_vec())));
        assert!(app.terminal.contains("stale bytes"));
        assert!(!app.apply_event(Event::Stopped));
        assert!(app.terminal.is_empty(), "Stopped must wipe stale output");
        assert_eq!(app.loaded_mode, None);
        assert!(!app.status.loaded);
        assert!(app.frame.is_none());
        assert_eq!(
            app.elf_path, "/typed/after-stop.elf",
            "Stopped must not wipe a path typed after the press"
        );
        assert_eq!(
            app.note, "Stopped. Emulator cleared — load another program.",
            "note was: {}",
            app.note
        );
    }

    #[test]
    fn ram_slider_defaults_to_128_mib() {
        let app = test_app();
        assert_eq!(app.ram_index, 0);
        assert_eq!(app.ram_steps[0], 128);
        assert_eq!(app.host_ram_mb, Some(16384));
    }

    #[test]
    fn ram_slider_change_moves_selection_only() {
        // Dragging updates the selection but sends nothing: the
        // size is applied on release, so a drag cannot reload the
        // guest once per tick.
        let mut app = test_app();
        let _ = app.update(Message::RamSliderChanged(2));
        assert_eq!(app.ram_index, 2);
        assert_eq!(app.ram_steps[app.ram_index as usize], 512);
        assert!(
            wait_for_loaded(&app, std::time::Duration::from_millis(300)).is_none(),
            "moving the slider must not load or reload anything"
        );
        // Out-of-range indices clamp to the last step.
        let _ = app.update(Message::RamSliderChanged(99));
        assert_eq!(app.ram_index, 5);
    }

    #[test]
    fn ram_slider_release_with_nothing_loaded_applies_for_next_load() {
        let mut app = test_app();
        let _ = app.update(Message::RamSliderChanged(3));
        let _ = app.update(Message::RamSliderReleased);
        assert_eq!(app.ram_index, 3);
        assert!(
            app.note.contains("1 GiB"),
            "note must name the selected size, note was: {}",
            app.note
        );
        assert!(
            app.note.contains("applies when the program is loaded"),
            "note was: {}",
            app.note
        );
        assert!(
            wait_for_loaded(&app, std::time::Duration::from_millis(300)).is_none(),
            "release with nothing loaded must not load anything"
        );
    }

    #[test]
    fn ram_slider_release_reloads_loaded_system_program() {
        // Same reload semantics as the disk picker (round 9): a
        // loaded system-mode program is reloaded with the new RAM
        // size when the slider is released.
        let mut app = test_app();
        let elf_path =
            std::env::temp_dir().join(format!("rv64-emu-gui-ram-elf-{}.elf", std::process::id()));
        std::fs::write(&elf_path, demo_hello().expect("demo hello must decode")).unwrap();
        app.load_kind = LoadKind::System;
        app.elf_path = elf_path.to_string_lossy().into_owned();
        app.loaded_mode = Some(EmuMode::System);
        // First a real load through the thread, so it has a
        // last-load spec to reload from; then move the slider
        // and release it.
        let _ = app.update(Message::Load);
        let first = wait_for_loaded(&app, std::time::Duration::from_secs(5));
        assert!(
            matches!(first, Some((EmuMode::System, _))),
            "setup load must land first, got: {first:?}"
        );
        let _ = app.update(Message::RamSliderChanged(2));
        let _ = app.update(Message::RamSliderReleased);
        assert!(
            app.note.contains("512 MiB"),
            "note must name the selected size, note was: {}",
            app.note
        );
        assert!(
            app.note.contains("reloading program with the new RAM size"),
            "note must say the program is reloading, note was: {}",
            app.note
        );
        let loaded = wait_for_loaded(&app, std::time::Duration::from_secs(5));
        assert!(
            matches!(loaded, Some((EmuMode::System, _))),
            "thread must report a fresh System load after the RAM change, got: {loaded:?}"
        );
        std::fs::remove_file(&elf_path).unwrap();
    }

    #[test]
    fn ram_slider_release_with_user_program_loaded_applies_only() {
        // User mode has no bus, so there is nothing to reload: the
        // release still applies the size for the next system-mode
        // load, but no reload happens now.
        let mut app = test_app();
        app.loaded_mode = Some(EmuMode::User);
        let _ = app.update(Message::RamSliderChanged(1));
        let _ = app.update(Message::RamSliderReleased);
        assert!(
            app.note.contains("applies when the program is loaded"),
            "note was: {}",
            app.note
        );
        assert!(
            wait_for_loaded(&app, std::time::Duration::from_millis(300)).is_none(),
            "no reload must happen for a user-mode program"
        );
    }

    #[test]
    fn display_window_toggle_opens_then_closes() {
        let mut app = test_app();
        assert_eq!(app.display_window, None, "starts closed in tests");
        let _ = app.update(Message::ToggleDisplayWindow);
        let id = app.display_window.expect("toggle must open the window");
        // The window task is dropped here (no runtime headless);
        // the state change is the testable part.
        let _ = app.update(Message::ToggleDisplayWindow);
        assert_eq!(app.display_window, None, "second toggle must close it");
        // And a third toggle reopens a fresh window.
        let _ = app.update(Message::ToggleDisplayWindow);
        assert!(
            app.display_window.is_some_and(|new| new != id),
            "reopen must be a fresh window id"
        );
    }

    #[test]
    fn display_window_opened_reports_id() {
        let mut app = test_app();
        let id = window::Id::unique();
        let _ = app.update(Message::DisplayWindowOpened(id));
        assert_eq!(app.display_window, Some(id));
    }

    #[test]
    fn display_window_closed_event_clears_only_matching_id() {
        let mut app = test_app();
        let id = window::Id::unique();
        let other = window::Id::unique();
        app.display_window = Some(id);
        let _ = app.update(Message::DisplayWindowClosed(other));
        assert_eq!(
            app.display_window,
            Some(id),
            "a close for another window must be ignored"
        );
        let _ = app.update(Message::DisplayWindowClosed(id));
        assert_eq!(app.display_window, None, "matching close must clear it");
    }

    #[test]
    fn display_window_closed_disarms_keyboard_and_releases_press() {
        let mut app = test_app();
        let id = window::Id::unique();
        app.display_window = Some(id);
        app.display_keyboard_armed = true;
        app.display_pressed = true;
        let _ = app.update(Message::DisplayWindowClosed(id));
        assert!(
            !app.display_keyboard_armed,
            "close must disarm the keyboard"
        );
        assert!(!app.display_pressed, "close must release the press");
    }

    #[test]
    fn display_window_toggle_hide_disarms_keyboard() {
        let mut app = test_app();
        let _ = app.update(Message::ToggleDisplayWindow);
        assert!(app.display_window.is_some());
        app.display_keyboard_armed = true;
        let _ = app.update(Message::ToggleDisplayWindow);
        assert_eq!(app.display_window, None);
        assert!(
            !app.display_keyboard_armed,
            "hiding the display must disarm the keyboard"
        );
    }

    #[test]
    fn stop_keeps_display_window_open() {
        // Stop halts the guest and wipes the frame, but the display
        // window itself stays open showing the no-frame state —
        // closing it is the user's call, not Stop's.
        let mut app = loaded_app();
        let id = window::Id::unique();
        app.display_window = Some(id);
        let _ = app.update(Message::Stop);
        assert_eq!(
            app.display_window,
            Some(id),
            "Stop must not close the window"
        );
        assert!(app.frame.is_none(), "Stop must still clear the frame");
    }

    #[test]
    fn display_view_renders_for_display_window_and_main_view() {
        // Smoke test: building both views headless must not panic
        // and must exercise the frame / no-frame branches.
        let mut app = loaded_app();
        let id = window::Id::unique();
        app.display_window = Some(id);
        let _ = app.view_window(id);
        let _ = app.view();
        // Unknown window id: plain label, no panic.
        let _ = app.view_window(window::Id::unique());
        // No frame: the placeholder branch.
        app.frame = None;
        let _ = app.view_window(id);
        let _ = app.view();
    }

    #[test]
    fn display_background_style_uses_theme_window_background() {
        // The display window background must be the theme's window
        // background in both themes — never a hardcoded color — and
        // square/borderless so it covers the whole server-decorated
        // window with no transparent corners.
        for theme in [cosmic::theme::Theme::dark(), cosmic::theme::Theme::light()] {
            let style = display_background_style(&theme);
            assert_eq!(
                style.background,
                Some(cosmic::iced::Background::Color(
                    theme.cosmic().background(theme.transparent).base.into()
                )),
                "display background must be the theme window background"
            );
            assert_eq!(
                style.border,
                cosmic::iced::Border::default(),
                "display background must be square and borderless"
            );
        }
    }
}
