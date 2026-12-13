//! Hardware pane: the machine's device tree + editor.
//!
//! Stage 3 of the Risky GUI rebuild (spec:
//! `risky-gui-mockup.html`): "Hardware as a device tree —
//! Overview, Harts, Memory, Storage, Network, Display,
//! Serial, Boot — selecting a device edits it on the right.
//! Curated to risky's actual platform (virtio-blk/net/gpu/
//! console/rng, UART, PLIC/CLINT), not a generic catalogue of
//! every flag." One node is added to the mockup's list —
//! Sound, between Display and Serial — because virtio-snd
//! (slot 5) has a real backend setting and the mockup tree
//! names no home for it. virtio-rng and virtio-input have
//! nothing to configure, so they appear as facts (Overview
//! inventory; input under Display, where it is used) rather
//! than nodes with fake controls.
//!
//! The config itself lives in the shell (the rail, title and
//! persistence all read it); this pane owns the tree, the
//! editors, their messages, and transient form state: the
//! selected node, the RAM slider's drag position (which must
//! not write the config until release), and the MAC draft
//! (an invalid MAC is refused with a visible error and never
//! stored — the config keeps the last valid address).
//!
//! Settings apply when the machine loads — except the two
//! established reload behaviors, preserved exactly: picking a
//! disk and releasing the RAM slider reload a loaded
//! system-mode guest immediately. Fixed platform facts
//! (scanout size, UART address, slot map) render as facts,
//! never as controls that pretend to change them. In user
//! mode the system-platform nodes show their kept config
//! values with the reason they do not apply; the tree shape
//! never changes with the load kind.

use cosmic::iced::Length;
use cosmic::widget;
use cosmic::Element;

use crate::emu_thread::StatusSnapshot;
use crate::host_ram;
use crate::machine::{
    parse_mac, Engine, LoadKind, MachineConfig, MachineState, NetBackendCfg, SoundBackendCfg,
    DEFAULT_BOOTARGS,
};
use crate::theme;

/// One node of the Hardware device tree. Membership and order
/// are data ([`HwNode::ALL`]); selecting a node shows its
/// editor on the right.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HwNode {
    #[default]
    Overview,
    Harts,
    Memory,
    Storage,
    Network,
    Display,
    /// Added to the mockup's tree: virtio-snd's backend is a
    /// real setting and needs a curated home.
    Sound,
    Serial,
    Boot,
}

impl HwNode {
    /// Tree order, as the mockup names them (Sound inserted
    /// between Display and Serial).
    pub const ALL: &[HwNode] = &[
        HwNode::Overview,
        HwNode::Harts,
        HwNode::Memory,
        HwNode::Storage,
        HwNode::Network,
        HwNode::Display,
        HwNode::Sound,
        HwNode::Serial,
        HwNode::Boot,
    ];

    pub fn label(self) -> &'static str {
        match self {
            HwNode::Overview => "Overview",
            HwNode::Harts => "Harts",
            HwNode::Memory => "Memory",
            HwNode::Storage => "Storage",
            HwNode::Network => "Network",
            HwNode::Display => "Display",
            HwNode::Sound => "Sound",
            HwNode::Serial => "Serial",
            HwNode::Boot => "Boot",
        }
    }

    /// True for nodes describing the system-mode platform.
    /// Overview and Boot apply to every load kind; the rest
    /// are kept-but-inert in user mode.
    pub fn is_system_only(self) -> bool {
        !matches!(self, HwNode::Overview | HwNode::Boot)
    }

    /// One-line value caption under the tree label, from the
    /// config alone (live state lives in the editor).
    pub fn summary(self, cfg: &MachineConfig) -> String {
        match self {
            HwNode::Overview => cfg.kind.short_label().to_string(),
            HwNode::Harts => {
                let harts = if cfg.harts == 1 {
                    "1 hart".to_string()
                } else {
                    format!("{} harts", cfg.harts)
                };
                format!("{harts} · {}", cfg.engine.label())
            }
            HwNode::Memory => host_ram::ram_label(cfg.ram_mb),
            HwNode::Storage => {
                if cfg.disk_path.trim().is_empty() {
                    "no disk".to_string()
                } else {
                    file_name(&cfg.disk_path)
                }
            }
            HwNode::Network => match cfg.net_backend {
                NetBackendCfg::Gateway => "Gateway".to_string(),
                NetBackendCfg::Loopback => "Loopback".to_string(),
            },
            HwNode::Display => "1024×768".to_string(),
            HwNode::Sound => match cfg.sound_backend {
                SoundBackendCfg::Sink => "Sink".to_string(),
                SoundBackendCfg::Wav(_) => "WAV dump".to_string(),
            },
            HwNode::Serial => "16550 · IRQ 10 · console slot 6".to_string(),
            HwNode::Boot => {
                let path = match cfg.kind {
                    LoadKind::Kernel => &cfg.kernel_path,
                    LoadKind::User | LoadKind::System => &cfg.elf_path,
                };
                if path.trim().is_empty() {
                    "not set".to_string()
                } else {
                    file_name(path)
                }
            }
        }
    }
}

/// Last path component for tree captions; the full path stays
/// in the editor. Trailing slashes are ignored.
fn file_name(path: &str) -> String {
    let trimmed = path.trim().trim_end_matches('/');
    match trimmed.rsplit('/').next() {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => trimmed.to_string(),
    }
}

/// What the Storage editor can honestly say about the
/// configured disk path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskFacts {
    /// Empty path: no disk, the virtio-blk slot stays empty.
    None,
    /// Path set but no readable file there: load will fail.
    Missing,
    /// File present: exact size and virtio-blk capacity in
    /// 512-byte sectors.
    Present { bytes: u64, sectors: u64 },
}

pub fn disk_facts(path: &str) -> DiskFacts {
    let path = path.trim();
    if path.is_empty() {
        return DiskFacts::None;
    }
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() => {
            let bytes = meta.len();
            DiskFacts::Present {
                bytes,
                sectors: bytes / 512,
            }
        }
        _ => DiskFacts::Missing,
    }
}

#[derive(Debug, Clone)]
pub enum Message {
    NodeSelected(HwNode),
    KindSelected(LoadKind),
    ElfPathChanged(String),
    KernelPathChanged(String),
    InitrdPathChanged(String),
    DiskPathChanged(String),
    BootargsChanged(String),
    BrowseElf,
    BrowseKernel,
    BrowseInitrd,
    BrowseDisk,
    /// Enter in a path/bootargs field: load staged, as today.
    LoadFromPaths,
    /// RAM slider moved to step index (selection only).
    RamSliderChanged(u32),
    /// RAM slider released: apply + reload a loaded guest.
    RamSliderReleased,
    HartsChanged(u32),
    EngineSelected(usize),
    NetBackendSelected(usize),
    NetMacChanged(String),
    SoundBackendSelected(usize),
    SoundWavPathChanged(String),
    RenameMachine,
    DeleteMachine,
    LoadDemoHello,
}

/// What the pane renders from. The shell owns all of it.
pub struct Ctx<'a> {
    pub config: &'a MachineConfig,
    pub state: MachineState,
    /// Host-capped RAM slider steps, MiB.
    pub ram_steps: &'a [u64],
    pub host_ram_mb: Option<u64>,
    /// Live guest snapshot (hart 0) for the Overview / Harts /
    /// device "attached now" lines. `loaded` is false when no
    /// guest is in the thread.
    pub status: &'a StatusSnapshot,
}

#[derive(Debug, Default)]
pub struct HardwarePane {
    /// Selected tree node; its editor shows on the right.
    node: HwNode,
    /// Slider index while dragging; `None` = showing the
    /// config value. Dragging must not write the config (or
    /// reload the guest) once per tick.
    ram_drag: Option<u32>,
    /// MAC text being edited while it does not parse. The
    /// config keeps the last valid address until the draft
    /// parses again; `None` = showing the config value.
    mac_draft: Option<String>,
    /// Why the current MAC draft is refused, shown under the
    /// field. Set exactly while `mac_draft` is.
    mac_error: Option<String>,
}

impl HardwarePane {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn node(&self) -> HwNode {
        self.node
    }

    pub fn select_node(&mut self, node: HwNode) {
        self.node = node;
    }

    pub fn set_ram_drag(&mut self, index: Option<u32>) {
        self.ram_drag = index;
    }

    pub fn ram_drag(&self) -> Option<u32> {
        self.ram_drag
    }

    pub fn mac_error(&self) -> Option<&str> {
        self.mac_error.as_deref()
    }

    /// Validate one MAC edit. A valid address clears the
    /// draft and is returned for the shell to store + persist;
    /// an invalid one stays as a draft with a visible error
    /// and returns `None` — it is never stored broken.
    pub fn mac_edit(&mut self, text: String) -> Option<String> {
        match parse_mac(&text) {
            Ok(_) => {
                self.mac_draft = None;
                self.mac_error = None;
                Some(text.trim().to_string())
            }
            Err(e) => {
                self.mac_error = Some(e);
                self.mac_draft = Some(text);
                None
            }
        }
    }

    /// Drop transient form state that belongs to the previous
    /// machine (MAC draft/error, slider drag) when the active
    /// machine changes. The selected node stays — where you
    /// were looking is not machine state.
    pub fn reset_transient(&mut self) {
        self.ram_drag = None;
        self.mac_draft = None;
        self.mac_error = None;
    }

    /// Slider index for a config RAM size: the largest step not
    /// above it (a hand-edited size between steps shows the
    /// step below; the label still names the true size).
    pub fn ram_index_for(steps: &[u64], ram_mb: u64) -> u32 {
        let mut index = 0;
        for (i, &step) in steps.iter().enumerate() {
            if step <= ram_mb {
                index = i as u32;
            }
        }
        index
    }

    pub fn view<'a>(&'a self, ctx: Ctx<'a>) -> Element<'a, Message> {
        let tree = widget::container(
            widget::column(
                HwNode::ALL
                    .iter()
                    .map(|&node| self.tree_item(node, ctx.config))
                    .collect::<Vec<Element<'a, Message>>>(),
            )
            .spacing(2)
            .padding(6),
        )
        .class(theme::flat(theme::RAIL))
        .width(Length::Fixed(190.0))
        .height(Length::Fill);
        let editor = widget::column(vec![
            widget::text(
                "Settings apply when the machine loads. Picking a disk or releasing \
                 the RAM slider reloads a loaded machine immediately.",
            )
            .size(12)
            .class(theme::text_color(theme::APP_MUTED))
            .into(),
            widget::scrollable(
                widget::column(vec![self.editor(&ctx)])
                    .spacing(16)
                    .width(Length::Fill),
            )
            .height(Length::Fill)
            .width(Length::Fill)
            .into(),
        ])
        .spacing(10)
        .padding(12)
        .width(Length::Fill)
        .height(Length::Fill);
        widget::row(vec![tree.into(), editor.into()])
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn tree_item<'a>(&self, node: HwNode, cfg: &MachineConfig) -> Element<'a, Message> {
        let selected = self.node() == node;
        widget::button::custom(
            widget::column(vec![
                widget::text(node.label()).size(14).into(),
                widget::text(node.summary(cfg))
                    .size(11)
                    .class(theme::text_color(theme::APP_MUTED))
                    .into(),
            ])
            .spacing(1),
        )
        .class(theme::machine_class(selected))
        .padding([5, 8])
        .width(Length::Fill)
        .on_press(Message::NodeSelected(node))
        .into()
    }

    /// The selected node's editor. System-platform nodes in
    /// user mode show their kept values with the reason they
    /// do not apply, instead of editors that would silently
    /// do nothing to the running guest kind.
    fn editor<'a>(&'a self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        if self.node().is_system_only() && !cfg.kind.is_system() {
            return self.user_mode_editor(self.node(), cfg);
        }
        match self.node() {
            HwNode::Overview => self.overview_editor(ctx),
            HwNode::Boot => self.boot_editor(cfg),
            HwNode::Harts => self.harts_editor(ctx),
            HwNode::Memory => self.memory_editor(ctx),
            HwNode::Storage => self.storage_editor(ctx),
            HwNode::Network => self.network_editor(ctx),
            HwNode::Display => self.display_editor(ctx),
            HwNode::Sound => self.sound_editor(ctx),
            HwNode::Serial => self.serial_editor(ctx),
        }
    }

    fn section<'a>(title: &'a str, rows: Vec<Element<'a, Message>>) -> Element<'a, Message> {
        let mut col: Vec<Element<'a, Message>> = vec![widget::text(title)
            .size(13)
            .class(theme::text_color(theme::MINT))
            .into()];
        col.extend(rows);
        widget::container(widget::column(col).spacing(8).width(Length::Fill))
            .class(theme::panel(theme::PANEL))
            .padding(12)
            .width(Length::Fill)
            .into()
    }

    fn labeled<'a>(label: &'a str, field: Element<'a, Message>) -> Element<'a, Message> {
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

    /// A read-only fact row: label + value. Facts look like
    /// facts — no input chrome pretending they can change.
    fn fact<'a>(label: &'a str, value: String) -> Element<'a, Message> {
        Self::labeled(label, widget::text(value).size(13).into())
    }

    fn hint<'a>(text: &'a str) -> Element<'a, Message> {
        widget::text(text)
            .size(12)
            .class(theme::text_color(theme::APP_MUTED))
            .into()
    }

    /// Live-state line from the status snapshot (mint, like
    /// the mockup's live readouts).
    fn live<'a>(text: String) -> Element<'a, Message> {
        widget::text(text)
            .size(12)
            .class(theme::text_color(theme::MINT))
            .into()
    }

    /// "Attached in the loaded guest" line for a device node,
    /// from the status snapshot's real device state. Nothing
    /// when no guest is loaded.
    fn attached_line<'a>(ctx: &Ctx<'a>, attached: bool) -> Option<Element<'a, Message>> {
        if !ctx.status.loaded {
            return None;
        }
        Some(Self::live(if attached {
            "Attached in the loaded guest.".to_string()
        } else {
            "Not attached in the loaded guest (config applies at next load).".to_string()
        }))
    }

    fn overview_editor<'a>(&self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        let disk = if cfg.disk_path.trim().is_empty() {
            "none".to_string()
        } else {
            cfg.disk_path.clone()
        };
        let sound = match &cfg.sound_backend {
            SoundBackendCfg::Sink => "Sink (silent)".to_string(),
            SoundBackendCfg::Wav(path) => format!("WAV dump → {path}"),
        };
        let boot_source = match cfg.kind {
            LoadKind::Kernel => {
                if cfg.kernel_path.trim().is_empty() {
                    "kernel not set".to_string()
                } else {
                    cfg.kernel_path.clone()
                }
            }
            LoadKind::User | LoadKind::System => {
                if cfg.elf_path.trim().is_empty() {
                    "ELF not set".to_string()
                } else {
                    cfg.elf_path.clone()
                }
            }
        };
        let mut rows: Vec<Element<'a, Message>> = vec![
            widget::row(vec![
                widget::text("Name:")
                    .size(13)
                    .class(theme::text_color(theme::APP_MUTED))
                    .width(Length::Fixed(110.0))
                    .into(),
                widget::text(cfg.name.clone()).size(14).into(),
                widget::space::horizontal().into(),
                widget::button::text("Rename…")
                    .on_press(Message::RenameMachine)
                    .into(),
                widget::button::text("Delete machine")
                    .class(cosmic::theme::Button::Destructive)
                    .on_press(Message::DeleteMachine)
                    .into(),
            ])
            .spacing(8)
            .align_y(cosmic::iced::Alignment::Center)
            .into(),
            Self::labeled(
                "State:",
                widget::text(ctx.state.label())
                    .class(theme::text_color(theme::state_color(ctx.state)))
                    .into(),
            ),
            Self::fact("Load kind:", cfg.kind.label().to_string()),
            Self::fact("Harts:", HwNode::Harts.summary(cfg)),
            Self::fact("Guest RAM:", host_ram::ram_label(cfg.ram_mb)),
            Self::fact("Disk:", disk),
            Self::fact(
                "Network:",
                format!("{} · {}", HwNode::Network.summary(cfg), cfg.net_mac),
            ),
            Self::fact("Sound:", sound),
            Self::fact("Boot source:", boot_source),
        ];
        if ctx.status.loaded {
            let s = ctx.status;
            rows.push(Self::live(format!(
                "Loaded guest: {} harts · hart {} {} · pc {:#x} · satp {:#018x}",
                s.harts, s.hart, s.privilege, s.pc, s.satp
            )));
            let d = &s.devices;
            let mut attached: Vec<&str> = Vec::new();
            if d.uart {
                attached.push("UART");
            }
            if d.gpu {
                attached.push("GPU");
            }
            if d.kbd {
                attached.push("KBD");
            }
            if d.net {
                attached.push("NET");
            }
            if d.blk {
                attached.push("BLK");
            }
            if d.snd {
                attached.push("SND");
            }
            if d.console {
                attached.push("CON");
            }
            rows.push(Self::live(format!(
                "Attached now: {}",
                if attached.is_empty() {
                    "none".to_string()
                } else {
                    attached.join(" · ")
                }
            )));
        }
        let mut sections = vec![Self::section("Overview", rows)];
        if cfg.kind.is_system() {
            sections.push(Self::section(
                "Platform",
                vec![
                    Self::fact("virtio-blk", "slot 0 · 0x10001000 · PLIC IRQ 1".to_string()),
                    Self::fact(
                        "virtio-gpu",
                        "slot 1 · 0x10002000 · PLIC IRQ 2 · 1024×768 scanout".to_string(),
                    ),
                    Self::fact(
                        "virtio-input",
                        "slot 2 · 0x10003000 · PLIC IRQ 3 · keyboard + pointer".to_string(),
                    ),
                    Self::fact("virtio-net", "slot 3 · 0x10004000 · PLIC IRQ 4".to_string()),
                    Self::fact("virtio-rng", "slot 4 · 0x10005000 · PLIC IRQ 5".to_string()),
                    Self::fact("virtio-snd", "slot 5 · 0x10006000 · PLIC IRQ 6".to_string()),
                    Self::fact(
                        "virtio-console",
                        "slot 6 · 0x10007000 · PLIC IRQ 7 · hvc0".to_string(),
                    ),
                    Self::fact("UART", "16550 · 0x10000000 · PLIC IRQ 10".to_string()),
                    Self::fact(
                        "Interrupt",
                        "PLIC 0x0c000000 · CLINT 0x02000000".to_string(),
                    ),
                    Self::fact("Framebuffer", "simple framebuffer · 0x40000000".to_string()),
                    Self::hint(
                        "The platform is fixed and curated — each device node on the \
                         left edits what can actually change.",
                    ),
                ],
            ));
        } else {
            sections.push(Self::section(
                "Platform",
                vec![Self::hint(
                    "User mode runs on the host syscall bridge — no machine hardware. \
                     The device settings are kept in the config and apply to the \
                     bare-metal / Linux kernel kinds.",
                )],
            ));
        }
        widget::column(sections)
            .spacing(16)
            .width(Length::Fill)
            .into()
    }

    fn harts_editor<'a>(&self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        const ENGINES: &[&str] = &[
            Engine::ALL[0].label(),
            Engine::ALL[1].label(),
            Engine::ALL[2].label(),
        ];
        let selected = cfg.engine.index();
        let engine_blurb = match cfg.engine {
            Engine::Interpreter => "interpreter executes everything; JIT is off".to_string(),
            Engine::Jit => {
                "JIT runs pure-integer blocks natively; interpreter is the fallback".to_string()
            }
            Engine::JitDiff => "checks each native integer instruction against the interpreter; \
                 interpreter speed or slower; fallback ops unchecked"
                .to_string(),
        };
        let engine_blurb = if cfg.engine.is_jit() && !rv_core::jit_backend_available() {
            format!(
                "{engine_blurb} — native JIT backend unavailable on this host, \
                 so the interpreter executes"
            )
        } else {
            engine_blurb
        };
        let mut rows: Vec<Element<'a, Message>> = vec![
            Self::labeled(
                "Hart count:",
                widget::row(vec![
                    widget::spin_button(
                        cfg.harts.to_string(),
                        cfg.harts,
                        1,
                        1,
                        16,
                        Message::HartsChanged,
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
            ),
            Self::labeled(
                "Engine:",
                widget::row(vec![
                    widget::dropdown(ENGINES, Some(selected), Message::EngineSelected)
                        .width(Length::Fixed(220.0))
                        .into(),
                    widget::text(engine_blurb)
                        .size(12)
                        .class(theme::text_color(theme::APP_MUTED))
                        .into(),
                ])
                .spacing(8)
                .align_y(cosmic::iced::Alignment::Center)
                .into(),
            ),
            Self::hint("Hart count applies when the machine loads. Engine switches live (toolbar dropdown too); armed breakpoints and GDB sessions keep exact stepping, so JIT + diff does not check then."),
        ];
        if ctx.status.loaded {
            let s = ctx.status;
            rows.push(Self::live(format!(
                "Loaded guest: {} harts · hart {} {} · pc {:#x} · satp {:#018x}",
                s.harts, s.hart, s.privilege, s.pc, s.satp
            )));
            if s.harts != cfg.harts as usize {
                rows.push(Self::hint(
                    "The loaded guest keeps its hart count until the next load.",
                ));
            }
        }
        Self::section("Harts", rows)
    }

    fn memory_editor<'a>(&self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        let max_idx = ctx.ram_steps.len().saturating_sub(1) as u32;
        let index = self
            .ram_drag
            .unwrap_or_else(|| Self::ram_index_for(ctx.ram_steps, cfg.ram_mb))
            .min(max_idx);
        // While dragging the readout names the step under the
        // thumb (and the preserved amount follows it, as the
        // mockup draws); otherwise it names the true config
        // size. The config itself is written only on release.
        let shown_mb = match self.ram_drag {
            Some(i) => ctx.ram_steps.get(i as usize).copied().unwrap_or(cfg.ram_mb),
            None => cfg.ram_mb,
        };
        let mut rows: Vec<Element<'a, Message>> = vec![Self::labeled(
            "Guest RAM:",
            widget::row(vec![
                widget::slider(0..=max_idx, index, Message::RamSliderChanged)
                    .step(1u32)
                    .on_release(Message::RamSliderReleased)
                    .width(Length::Fixed(220.0))
                    .into(),
                widget::text(host_ram::ram_label(shown_mb)).into(),
            ])
            .spacing(8)
            .align_y(cosmic::iced::Alignment::Center)
            .into(),
        )];
        match ctx.host_ram_mb {
            Some(total) => {
                let preserved = host_ram::preserved_for_host_mb(total, shown_mb);
                rows.push(Self::fact("Host total:", host_ram::ram_label(total)));
                rows.push(Self::fact(
                    "Preserved:",
                    format!(
                        "{} for the host (keeps at least {} — max(2 GiB, 25%))",
                        host_ram::ram_label(preserved),
                        host_ram::ram_label(host_ram::reserve_mb(total))
                    ),
                ));
                rows.push(Self::fact(
                    "Max guest:",
                    host_ram::ram_label(host_ram::max_guest_mb(total)),
                ));
            }
            None => {
                rows.push(Self::fact(
                    "Host total:",
                    "unknown — slider capped at 4 GiB".to_string(),
                ));
            }
        }
        rows.push(Self::fact(
            "Placement:",
            "guest RAM at 0x80000000 · DTB 1 MiB below the top of RAM".to_string(),
        ));
        rows.push(Self::hint(
            "Releasing the slider applies the size and reloads a loaded machine; \
             RAM is never hot-swapped under a running guest.",
        ));
        Self::section("Memory", rows)
    }

    fn storage_editor<'a>(&self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        let mut rows: Vec<Element<'a, Message>> = vec![Self::labeled(
            "Disk:",
            widget::row(vec![
                widget::text_input("optional /path/to/disk.img", cfg.disk_path.as_str())
                    .on_input(Message::DiskPathChanged)
                    .on_submit(|_| Message::LoadFromPaths)
                    .width(Length::Fill)
                    .into(),
                widget::button::text("Browse...")
                    .on_press(Message::BrowseDisk)
                    .into(),
            ])
            .spacing(8)
            .into(),
        )];
        match disk_facts(&cfg.disk_path) {
            DiskFacts::None => rows.push(Self::hint(
                "No disk — the virtio-blk slot stays empty and guest reads fail.",
            )),
            DiskFacts::Missing => rows.push(
                widget::text("File not found — the load will fail until the path is fixed.")
                    .size(12)
                    .class(theme::text_color(theme::AMBER_TEXT))
                    .into(),
            ),
            DiskFacts::Present { bytes, sectors } => rows.push(Self::fact(
                "Image:",
                format!("{bytes} bytes · {sectors} sectors (512 B)"),
            )),
        }
        rows.push(Self::fact(
            "Device:",
            "virtio-blk · slot 0 · 0x10001000 · PLIC IRQ 1".to_string(),
        ));
        rows.push(Self::hint(
            "Picking a disk with Browse reloads a loaded machine with it attached; \
             a typed path applies on Enter / next load.",
        ));
        if let Some(line) = Self::attached_line(ctx, ctx.status.devices.blk) {
            rows.push(line);
        }
        Self::section("Storage", rows)
    }

    fn network_editor<'a>(&'a self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        const BACKENDS: &[&str] = &[
            NetBackendCfg::Gateway.label(),
            NetBackendCfg::Loopback.label(),
        ];
        let selected = match cfg.net_backend {
            NetBackendCfg::Gateway => 0,
            NetBackendCfg::Loopback => 1,
        };
        let mac_shown = self.mac_draft.as_deref().unwrap_or(cfg.net_mac.as_str());
        let mut rows: Vec<Element<'a, Message>> = vec![
            Self::labeled(
                "Backend:",
                widget::dropdown(BACKENDS, Some(selected), Message::NetBackendSelected)
                    .width(Length::Fixed(220.0))
                    .into(),
            ),
            Self::labeled(
                "MAC:",
                widget::text_input("52:54:00:12:34:56", mac_shown)
                    .on_input(Message::NetMacChanged)
                    .width(Length::Fixed(220.0))
                    .into(),
            ),
        ];
        if let Some(error) = self.mac_error() {
            rows.push(
                widget::text(format!(
                    "{error} — not stored; the config keeps {}",
                    cfg.net_mac
                ))
                .size(12)
                .class(theme::text_color(theme::RED))
                .into(),
            );
        }
        rows.push(Self::hint(match cfg.net_backend {
            NetBackendCfg::Gateway => {
                "Gateway answers ARP and ICMP echo for 10.0.2.2 (slirp-style peer)."
            }
            NetBackendCfg::Loopback => "Loopback echoes every TX frame back byte-identical.",
        }));
        rows.push(Self::fact(
            "Device:",
            "virtio-net · slot 3 · 0x10004000 · PLIC IRQ 4".to_string(),
        ));
        rows.push(Self::hint("Backend and MAC apply when the machine loads."));
        if let Some(line) = Self::attached_line(ctx, ctx.status.devices.net) {
            rows.push(line);
        }
        Self::section("Network", rows)
    }

    fn display_editor<'a>(&self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let mut rows: Vec<Element<'a, Message>> = vec![
            Self::fact(
                "GPU:",
                "virtio-gpu · slot 1 · 0x10002000 · PLIC IRQ 2".to_string(),
            ),
            Self::fact("Scanout:", "1024×768 (fixed by the platform)".to_string()),
            Self::fact(
                "Framebuffer:",
                "simple framebuffer · 0x40000000".to_string(),
            ),
            Self::fact(
                "Input:",
                "virtio-input · slot 2 · 0x10003000 · PLIC IRQ 3 · keyboard + pointer".to_string(),
            ),
            Self::hint(
                "Resolution is not configurable in the core, so there is no setting \
                 to change here — the Display tab shows the guest frame.",
            ),
        ];
        if let Some(line) = Self::attached_line(ctx, ctx.status.devices.gpu) {
            rows.push(line);
        }
        Self::section("Display", rows)
    }

    fn sound_editor<'a>(&self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        const BACKENDS: &[&str] = &["Sink (silent)", "WAV file dump"];
        let selected = match cfg.sound_backend {
            SoundBackendCfg::Sink => 0,
            SoundBackendCfg::Wav(_) => 1,
        };
        let mut rows: Vec<Element<'a, Message>> = vec![Self::labeled(
            "Backend:",
            widget::dropdown(BACKENDS, Some(selected), Message::SoundBackendSelected)
                .width(Length::Fixed(220.0))
                .into(),
        )];
        if let SoundBackendCfg::Wav(path) = &cfg.sound_backend {
            rows.push(Self::labeled(
                "WAV path:",
                widget::text_input("/path/to/dump.wav", path.as_str())
                    .on_input(Message::SoundWavPathChanged)
                    .width(Length::Fill)
                    .into(),
            ));
        }
        rows.push(Self::fact(
            "Device:",
            "virtio-snd · slot 5 · 0x10006000 · PLIC IRQ 6 · device 25".to_string(),
        ));
        rows.push(Self::fact(
            "Streams:",
            "1 jack · 1 output PCM stream".to_string(),
        ));
        rows.push(Self::hint(
            "Sink counts frames silently; WAV dumps the PCM stream to the file. \
             No host audio output yet. Applies when the machine loads.",
        ));
        if let Some(line) = Self::attached_line(ctx, ctx.status.devices.snd) {
            rows.push(line);
        }
        Self::section("Sound", rows)
    }

    fn serial_editor<'a>(&self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let mut rows: Vec<Element<'a, Message>> = vec![
            Self::fact("UART:", "16550 · 0x10000000 · PLIC IRQ 10".to_string()),
            Self::hint(
                "Guest console output and typed input live in the Serial / UART tab. \
                 Kernel console arguments (default: earlycon on the UART, plus \
                 console=ttyS0 console=hvc0) are under Boot.",
            ),
            Self::fact(
                "Console:",
                "virtio-console · slot 6 · 0x10007000 · PLIC IRQ 7 · device 3".to_string(),
            ),
            Self::hint(
                "The Console tab is the virtio-console (Linux hvc0 with \
                 CONFIG_VIRTIO_CONSOLE). The default bootargs include \
                 console=hvc0, so it lights up on a default boot; a saved \
                 machine with older bootargs may need it added under Boot. \
                 Always attached in system mode; nothing to configure.",
            ),
        ];
        if let Some(line) = Self::attached_line(ctx, ctx.status.devices.uart) {
            rows.push(line);
        }
        if let Some(line) = Self::attached_line(ctx, ctx.status.devices.console) {
            rows.push(line);
        }
        Self::section("Serial", rows)
    }

    fn boot_editor<'a>(&self, cfg: &'a MachineConfig) -> Element<'a, Message> {
        let kind_row = widget::row(
            [LoadKind::User, LoadKind::System, LoadKind::Kernel]
                .iter()
                .map(|&kind| {
                    widget::button::text(kind.short_label())
                        .class(theme::tab_class(cfg.kind == kind))
                        .on_press(Message::KindSelected(kind))
                        .into()
                })
                .collect::<Vec<Element<'a, Message>>>(),
        )
        .spacing(6);
        let mut rows: Vec<Element<'a, Message>> =
            vec![Self::labeled("Load kind:", kind_row.into())];
        match cfg.kind {
            LoadKind::User | LoadKind::System => {
                rows.push(Self::labeled(
                    "ELF path:",
                    widget::row(vec![
                        widget::text_input("/path/to/program.elf", cfg.elf_path.as_str())
                            .on_input(Message::ElfPathChanged)
                            .on_submit(|_| Message::LoadFromPaths)
                            .width(Length::Fill)
                            .into(),
                        widget::button::text("Browse...")
                            .on_press(Message::BrowseElf)
                            .into(),
                    ])
                    .spacing(8)
                    .into(),
                ));
            }
            LoadKind::Kernel => {
                rows.push(Self::labeled(
                    "Kernel:",
                    widget::row(vec![
                        widget::text_input("/path/to/vmlinux", cfg.kernel_path.as_str())
                            .on_input(Message::KernelPathChanged)
                            .on_submit(|_| Message::LoadFromPaths)
                            .width(Length::Fill)
                            .into(),
                        widget::button::text("Browse...")
                            .on_press(Message::BrowseKernel)
                            .into(),
                    ])
                    .spacing(8)
                    .into(),
                ));
                rows.push(Self::labeled(
                    "Initrd:",
                    widget::row(vec![
                        widget::text_input("optional /path/to/initrd", cfg.initrd_path.as_str())
                            .on_input(Message::InitrdPathChanged)
                            .on_submit(|_| Message::LoadFromPaths)
                            .width(Length::Fill)
                            .into(),
                        widget::button::text("Browse...")
                            .on_press(Message::BrowseInitrd)
                            .into(),
                    ])
                    .spacing(8)
                    .into(),
                ));
                rows.push(Self::labeled(
                    "Bootargs:",
                    widget::text_input(DEFAULT_BOOTARGS, cfg.bootargs.as_str())
                        .on_input(Message::BootargsChanged)
                        .on_submit(|_| Message::LoadFromPaths)
                        .width(Length::Fill)
                        .into(),
                ));
            }
        }
        rows.push(Self::hint(
            "Browse picks fill the field and load staged halted; Enter in a field \
             does the same. Run starts the guest.",
        ));
        rows.push(
            widget::row(vec![
                widget::button::text("Load demo hello")
                    .on_press(Message::LoadDemoHello)
                    .into(),
                widget::text(
                    "Demo hello is the embedded bare-metal hello.elf (system mode); \
                     it loads into this machine's slot, staged.",
                )
                .size(12)
                .class(theme::text_color(theme::APP_MUTED))
                .into(),
            ])
            .spacing(8)
            .align_y(cosmic::iced::Alignment::Center)
            .into(),
        );
        Self::section("Boot", rows)
    }

    /// System-platform node in user mode: the kept config
    /// value as a fact, with why it does not apply. No editor
    /// pretending to configure hardware the guest kind lacks.
    fn user_mode_editor<'a>(&self, node: HwNode, cfg: &MachineConfig) -> Element<'a, Message> {
        let kept = match node {
            HwNode::Harts => format!("{} · {}", HwNode::Harts.summary(cfg), "kept in config"),
            HwNode::Memory => format!("{} kept in config", host_ram::ram_label(cfg.ram_mb)),
            HwNode::Storage => {
                if cfg.disk_path.trim().is_empty() {
                    "no disk kept in config".to_string()
                } else {
                    format!("{} kept in config", cfg.disk_path)
                }
            }
            HwNode::Network => format!(
                "{} · {} kept in config",
                HwNode::Network.summary(cfg),
                cfg.net_mac
            ),
            HwNode::Display => "1024×768 scanout on the system kinds".to_string(),
            HwNode::Sound => format!("{} kept in config", HwNode::Sound.summary(cfg)),
            HwNode::Serial => "16550 UART on the system kinds".to_string(),
            HwNode::Overview | HwNode::Boot => unreachable!("not system-only"),
        };
        Self::section(
            node.label(),
            vec![
                Self::fact("Config:", kept),
                Self::hint(
                    "User mode runs on the host syscall bridge — no machine hardware \
                     to configure. This setting is kept in the config and applies to \
                     the bare-metal / Linux kernel kinds (switch under Boot).",
                ),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_index_picks_largest_step_not_above_size() {
        let steps = [128, 256, 512, 1024, 2048, 4096];
        assert_eq!(HardwarePane::ram_index_for(&steps, 128), 0);
        assert_eq!(HardwarePane::ram_index_for(&steps, 512), 2);
        assert_eq!(HardwarePane::ram_index_for(&steps, 384), 1, "between steps");
        assert_eq!(
            HardwarePane::ram_index_for(&steps, 64),
            0,
            "below first step"
        );
        assert_eq!(
            HardwarePane::ram_index_for(&steps, 8192),
            5,
            "above last step"
        );
    }

    #[test]
    fn tree_nodes_match_the_mockup_plus_sound() {
        let labels: Vec<&str> = HwNode::ALL.iter().map(|n| n.label()).collect();
        assert_eq!(
            labels,
            vec![
                "Overview", "Harts", "Memory", "Storage", "Network", "Display", "Sound", "Serial",
                "Boot"
            ],
            "mockup order, Sound curated in between Display and Serial"
        );
        // Overview and Boot apply to every kind; the rest are
        // system-platform nodes.
        for node in HwNode::ALL {
            assert_eq!(
                node.is_system_only(),
                !matches!(node, HwNode::Overview | HwNode::Boot),
                "{node:?}"
            );
        }
        assert_eq!(HardwarePane::new().node(), HwNode::Overview);
    }

    #[test]
    fn node_summaries_name_the_config_values() {
        let mut cfg = MachineConfig::new("linux-virt".to_string(), LoadKind::Kernel);
        cfg.kernel_path = "/media/ws/Image".to_string();
        cfg.disk_path = "/media/ws/rootfs.img".to_string();
        cfg.ram_mb = 512;
        cfg.harts = 4;
        cfg.engine = Engine::Jit;
        assert_eq!(HwNode::Overview.summary(&cfg), "Linux kernel");
        assert_eq!(HwNode::Harts.summary(&cfg), "4 harts · JIT");
        assert_eq!(HwNode::Memory.summary(&cfg), "512 MiB");
        assert_eq!(HwNode::Storage.summary(&cfg), "rootfs.img");
        assert_eq!(HwNode::Network.summary(&cfg), "Gateway");
        assert_eq!(HwNode::Display.summary(&cfg), "1024×768");
        assert_eq!(HwNode::Sound.summary(&cfg), "Sink");
        assert_eq!(
            HwNode::Serial.summary(&cfg),
            "16550 · IRQ 10 · console slot 6"
        );
        assert_eq!(HwNode::Boot.summary(&cfg), "Image");

        let bare = MachineConfig::new("bare".to_string(), LoadKind::System);
        assert_eq!(HwNode::Harts.summary(&bare), "1 hart · Interpreter");
        assert_eq!(HwNode::Storage.summary(&bare), "no disk");
        assert_eq!(HwNode::Boot.summary(&bare), "not set");

        let mut wav = bare.clone();
        wav.sound_backend = SoundBackendCfg::Wav("/tmp/out.wav".to_string());
        wav.net_backend = NetBackendCfg::Loopback;
        assert_eq!(HwNode::Sound.summary(&wav), "WAV dump");
        assert_eq!(HwNode::Network.summary(&wav), "Loopback");
    }

    #[test]
    fn disk_facts_none_missing_present() {
        assert_eq!(disk_facts(""), DiskFacts::None);
        assert_eq!(disk_facts("   "), DiskFacts::None);
        assert_eq!(
            disk_facts("/nonexistent/definitely-not-here.img"),
            DiskFacts::Missing
        );
        let path = std::env::temp_dir().join(format!(
            "rv64-emu-gui-disk-facts-{}.img",
            std::process::id()
        ));
        std::fs::write(&path, vec![0u8; 512 * 8 + 100]).unwrap();
        assert_eq!(
            disk_facts(path.to_str().unwrap()),
            DiskFacts::Present {
                bytes: 512 * 8 + 100,
                sectors: 8,
            },
            "capacity floors to whole 512-byte sectors"
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn mac_edit_refuses_invalid_and_keeps_draft() {
        let mut pane = HardwarePane::new();
        // Invalid: refused, draft + error kept, nothing to store.
        assert_eq!(pane.mac_edit("52:54:00:12:34".to_string()), None);
        assert!(pane.mac_error().is_some());
        assert_eq!(pane.mac_draft.as_deref(), Some("52:54:00:12:34"));
        // Still invalid mid-typing: error updates, still refused.
        assert_eq!(pane.mac_edit("zz".to_string()), None);
        assert!(pane.mac_error().unwrap().contains("zz"));
        // Valid again: stored (trimmed), draft + error cleared.
        assert_eq!(
            pane.mac_edit(" 52:54:00:aa:bb:cc ".to_string()),
            Some("52:54:00:aa:bb:cc".to_string())
        );
        assert!(pane.mac_error().is_none());
        assert!(pane.mac_draft.is_none());
        // Reset (machine switch) drops a pending bad draft.
        assert_eq!(pane.mac_edit("nope".to_string()), None);
        pane.reset_transient();
        assert!(pane.mac_error().is_none());
        assert!(pane.mac_draft.is_none());
    }
}
