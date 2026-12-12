//! Hardware pane: machine settings editing.
//!
//! Stage 1 is the settings form for the active machine; stage
//! 3 turns the sections into the mockup's device tree
//! (Overview, Harts, Memory, Storage, Network, Display,
//! Serial, Boot), which is why the sections already carry
//! those names. The config itself lives in the shell (the rail,
//! title and persistence all read it); this pane owns the form
//! definition, its messages, and transient form state (the RAM
//! slider's drag position, which must not write the config
//! until release).
//!
//! Settings apply when the machine loads — except the two
//! established reload behaviors, preserved exactly: picking a
//! disk and releasing the RAM slider reload a loaded
//! system-mode guest immediately.

use cosmic::iced::Length;
use cosmic::widget;
use cosmic::Element;

use crate::host_ram;
use crate::machine::{
    Engine, LoadKind, MachineConfig, MachineState, NetBackendCfg, SoundBackendCfg,
};
use crate::theme;

#[derive(Debug, Clone)]
pub enum Message {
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

/// What the form renders from. The shell owns all of it.
pub struct Ctx<'a> {
    pub config: &'a MachineConfig,
    pub state: MachineState,
    /// Host-capped RAM slider steps, MiB.
    pub ram_steps: &'a [u64],
    pub host_ram_mb: Option<u64>,
}

#[derive(Debug, Default)]
pub struct HardwarePane {
    /// Slider index while dragging; `None` = showing the
    /// config value. Dragging must not write the config (or
    /// reload the guest) once per tick.
    ram_drag: Option<u32>,
}

impl HardwarePane {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_ram_drag(&mut self, index: Option<u32>) {
        self.ram_drag = index;
    }

    pub fn ram_drag(&self) -> Option<u32> {
        self.ram_drag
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

    pub fn view<'a>(&self, ctx: Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        let mut sections: Vec<Element<'_, Message>> = vec![
            widget::text(
                "Settings apply when the machine loads. Picking a disk or releasing \
                 the RAM slider reloads a loaded machine immediately.",
            )
            .size(12)
            .class(theme::text_color(theme::APP_MUTED))
            .into(),
            self.machine_section(ctx.state),
            self.boot_section(cfg),
        ];
        if cfg.kind.is_system() {
            sections.push(self.memory_section(&ctx));
            sections.push(self.harts_section(cfg));
            sections.push(self.storage_section(cfg));
            sections.push(self.network_section(cfg));
            sections.push(self.sound_section(cfg));
            sections.push(self.engine_section(cfg));
        } else {
            sections.push(
                widget::text(
                    "User mode runs on the host syscall bridge — no machine hardware \
                     to configure. RAM, harts, disk, network, sound and engine apply \
                     to the system kinds and are kept in the config.",
                )
                .size(12)
                .class(theme::text_color(theme::APP_MUTED))
                .into(),
            );
        }
        widget::scrollable(
            widget::column(sections)
                .spacing(16)
                .padding(12)
                .width(Length::Fill),
        )
        .height(Length::Fill)
        .width(Length::Fill)
        .into()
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

    fn machine_section<'a>(&self, state: MachineState) -> Element<'a, Message> {
        // Name + kind live here; the name itself is edited via
        // the rename dialog (validated), not per keystroke.
        Self::section(
            "Machine",
            vec![
                widget::row(vec![
                    widget::text("State:")
                        .size(13)
                        .class(theme::text_color(theme::APP_MUTED))
                        .width(Length::Fixed(110.0))
                        .into(),
                    widget::text(state.label())
                        .class(theme::text_color(theme::state_color(state)))
                        .into(),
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
            ],
        )
    }

    fn boot_section<'a>(&self, cfg: &'a MachineConfig) -> Element<'a, Message> {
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
                    widget::text_input("console=ttyS0", cfg.bootargs.as_str())
                        .on_input(Message::BootargsChanged)
                        .on_submit(|_| Message::LoadFromPaths)
                        .width(Length::Fill)
                        .into(),
                ));
            }
        }
        Self::section("Boot", rows)
    }

    fn memory_section<'a>(&self, ctx: &Ctx<'a>) -> Element<'a, Message> {
        let cfg = ctx.config;
        let max_idx = ctx.ram_steps.len().saturating_sub(1) as u32;
        let index = self
            .ram_drag
            .unwrap_or_else(|| Self::ram_index_for(ctx.ram_steps, cfg.ram_mb))
            .min(max_idx);
        // While dragging the label names the step under the
        // thumb; otherwise it names the true config size.
        let shown_mb = match self.ram_drag {
            Some(i) => ctx.ram_steps.get(i as usize).copied().unwrap_or(cfg.ram_mb),
            None => cfg.ram_mb,
        };
        let host_note = match ctx.host_ram_mb {
            Some(total) => format!(
                "host {} · max guest {}",
                host_ram::ram_label(total),
                host_ram::ram_label(host_ram::max_guest_mb(total))
            ),
            None => "host RAM unknown — capped at 4 GiB".to_string(),
        };
        Self::section(
            "Memory",
            vec![Self::labeled(
                "Guest RAM:",
                widget::row(vec![
                    widget::slider(0..=max_idx, index, Message::RamSliderChanged)
                        .step(1u32)
                        .on_release(Message::RamSliderReleased)
                        .width(Length::Fixed(220.0))
                        .into(),
                    widget::text(host_ram::ram_label(shown_mb)).into(),
                    widget::text(format!("({host_note})"))
                        .size(12)
                        .class(theme::text_color(theme::APP_MUTED))
                        .into(),
                ])
                .spacing(8)
                .align_y(cosmic::iced::Alignment::Center)
                .into(),
            )],
        )
    }

    fn harts_section<'a>(&self, cfg: &'a MachineConfig) -> Element<'a, Message> {
        Self::section(
            "Harts",
            vec![Self::labeled(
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
            )],
        )
    }

    fn storage_section<'a>(&self, cfg: &'a MachineConfig) -> Element<'a, Message> {
        Self::section(
            "Storage",
            vec![Self::labeled(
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
            )],
        )
    }

    fn network_section<'a>(&self, cfg: &'a MachineConfig) -> Element<'a, Message> {
        const BACKENDS: &[&str] = &[
            NetBackendCfg::Gateway.label(),
            NetBackendCfg::Loopback.label(),
        ];
        let selected = match cfg.net_backend {
            NetBackendCfg::Gateway => 0,
            NetBackendCfg::Loopback => 1,
        };
        Self::section(
            "Network",
            vec![
                Self::labeled(
                    "Backend:",
                    widget::dropdown(BACKENDS, Some(selected), Message::NetBackendSelected)
                        .width(Length::Fixed(220.0))
                        .into(),
                ),
                Self::labeled(
                    "MAC:",
                    widget::text_input("52:54:00:12:34:56", cfg.net_mac.as_str())
                        .on_input(Message::NetMacChanged)
                        .width(Length::Fixed(220.0))
                        .into(),
                ),
            ],
        )
    }

    fn sound_section<'a>(&self, cfg: &'a MachineConfig) -> Element<'a, Message> {
        const BACKENDS: &[&str] = &["Sink (silent)", "WAV file dump"];
        let selected = match cfg.sound_backend {
            SoundBackendCfg::Sink => 0,
            SoundBackendCfg::Wav(_) => 1,
        };
        let mut rows = vec![Self::labeled(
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
        Self::section("Sound", rows)
    }

    fn engine_section<'a>(&self, cfg: &'a MachineConfig) -> Element<'a, Message> {
        const ENGINES: &[&str] = &[Engine::Interpreter.label(), Engine::Jit.label()];
        let selected = match cfg.engine {
            Engine::Interpreter => 0,
            Engine::Jit => 1,
        };
        Self::section(
            "Engine",
            vec![Self::labeled(
                "Engine:",
                widget::row(vec![
                    widget::dropdown(ENGINES, Some(selected), Message::EngineSelected)
                        .width(Length::Fixed(220.0))
                        .into(),
                    widget::text(
                        "JIT runs pure-integer blocks natively; interpreter is the oracle",
                    )
                    .size(12)
                    .class(theme::text_color(theme::APP_MUTED))
                    .into(),
                ])
                .spacing(8)
                .align_y(cosmic::iced::Alignment::Center)
                .into(),
            )],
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
}
