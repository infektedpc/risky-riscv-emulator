//! Debug pane: the mockup's debugger workspace (stage 4).
//!
//! Four synced panes — Registers, Disassembly, Memory,
//! Breakpoints — all tracking the selected hart, plus the
//! hart picker, Run-until, and Attach GDB in the header.
//! The pane owns the breakpoint / watchpoint lists and the
//! view state (anchors, drafts, follow mode); the emulator
//! thread owns execution and returns snapshots. Everything
//! here is state + messages, so the pane detaches and docks
//! with nothing lost (stage 2).
//!
//! Honest edges, stated in the pane itself: breakpoints and
//! watchpoints are a system-mode machine debugger (user-mode
//! guests get registers/disassembly/memory only); while any
//! are armed, runs step exactly with blocks and the JIT off;
//! a breakpoint at the current pc steps over on Run (the
//! GDB continue rule); physical memory reads of MMIO can
//! have device side effects.

use cosmic::iced::Length;
use cosmic::widget;
use cosmic::Element;
use rv_core::WatchpointKind;
use rv_devices::gdb::CSR_REGS;

use crate::debug::{
    hexdump, parse_addr, BreakpointCfg, DebugSnapshot, DebugStop, SnapshotRequest, WatchpointCfg,
};
use crate::disasm::REG_NAMES;
use crate::theme;

/// GDB attach state as the pane shows it (driven by thread
/// events through the shell).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GdbUiState {
    #[default]
    Off,
    Listening(u16),
    Attached(u16),
}

/// Memory window follow mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemFollow {
    #[default]
    Manual,
    Pc,
    Sp,
}

#[derive(Debug, Clone)]
pub enum Message {
    SelectHart(usize),
    Refresh,
    StepHart,
    RunUntilChanged(String),
    RunUntilGo,
    BpAddrChanged(String),
    BpAdd,
    BpToggle(u64),
    BpRemove(u64),
    WpAddrChanged(String),
    WpLenChanged(String),
    WpKindCycle,
    WpAdd,
    WpToggle(u64),
    WpRemove(u64),
    DisasmGoPc,
    DisasmPrev,
    DisasmNext,
    DisasmToggleBp(u64),
    MemAddrChanged(String),
    MemGo,
    MemGoSp,
    MemGoPc,
    MemSetPhysical(bool),
    MemFollowCycle,
    GdbPortChanged(String),
    GdbAttach,
    GdbDetach,
}

/// What the pane needs the shell to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Breakpoint/watchpoint lists changed: re-arm the thread.
    Arm,
    RunUntil(u64),
    StepHart(usize),
    RequestSnapshot,
    AttachGdb(u16),
    DetachGdb,
}

/// Shell context for the view.
#[derive(Debug, Clone, Copy)]
pub struct Ctx {
    pub loaded: bool,
    pub system_mode: bool,
}

#[derive(Debug)]
pub struct DebugPane {
    hart: usize,
    snapshot: Option<DebugSnapshot>,
    prev_regs: Option<Vec<u64>>,
    breakpoints: Vec<BreakpointCfg>,
    watchpoints: Vec<WatchpointCfg>,
    next_id: u64,
    bp_addr_text: String,
    wp_addr_text: String,
    wp_len_text: String,
    wp_kind: WatchpointKind,
    run_until_text: String,
    mem_addr: u64,
    mem_addr_text: String,
    mem_physical: bool,
    mem_follow: MemFollow,
    disasm_anchor: Option<u64>,
    gdb_port_text: String,
    gdb_state: GdbUiState,
    error: Option<String>,
}

impl Default for DebugPane {
    fn default() -> Self {
        Self::new()
    }
}

impl DebugPane {
    pub fn new() -> Self {
        Self {
            hart: 0,
            snapshot: None,
            prev_regs: None,
            breakpoints: Vec::new(),
            watchpoints: Vec::new(),
            next_id: 1,
            bp_addr_text: String::new(),
            wp_addr_text: String::new(),
            wp_len_text: "8".to_string(),
            wp_kind: WatchpointKind::Write,
            run_until_text: String::new(),
            mem_addr: 0x8000_0000,
            mem_addr_text: "0x80000000".to_string(),
            mem_physical: false,
            mem_follow: MemFollow::Manual,
            disasm_anchor: None,
            gdb_port_text: "1234".to_string(),
            gdb_state: GdbUiState::Off,
            error: None,
        }
    }

    pub fn hart(&self) -> usize {
        self.hart
    }

    pub fn breakpoints(&self) -> &[BreakpointCfg] {
        &self.breakpoints
    }

    pub fn watchpoints(&self) -> &[WatchpointCfg] {
        &self.watchpoints
    }

    pub fn gdb_state(&self) -> GdbUiState {
        self.gdb_state
    }

    pub fn set_gdb_state(&mut self, state: GdbUiState) {
        self.gdb_state = state;
    }

    pub fn armed_count(&self) -> (usize, usize) {
        (
            self.breakpoints.iter().filter(|b| b.enabled).count(),
            self.watchpoints.iter().filter(|w| w.enabled).count(),
        )
    }

    pub fn snapshot_request(&self) -> SnapshotRequest {
        SnapshotRequest {
            hart: self.hart,
            disasm_anchor: self.disasm_anchor,
            mem_addr: self.mem_addr,
            mem_physical: self.mem_physical,
        }
    }

    /// A snapshot arrived: keep the previous register set for
    /// change highlighting, apply memory follow, and say
    /// whether one more capture is needed (follow moved the
    /// window).
    pub fn on_snapshot(&mut self, snap: DebugSnapshot) -> Option<Action> {
        if let (Some(old), Some(new)) = (
            self.snapshot.as_ref().and_then(|s| s.selected.as_ref()),
            snap.selected.as_ref(),
        ) {
            if old.hart == new.hart {
                self.prev_regs = Some(old.regs.clone());
            } else {
                self.prev_regs = None;
            }
        }
        let mut refresh = false;
        if let Some(sel) = &snap.selected {
            let target = match self.mem_follow {
                MemFollow::Manual => None,
                MemFollow::Pc => Some(sel.pc),
                MemFollow::Sp => sel.regs.get(2).copied(),
            };
            if let Some(target) = target {
                if target != self.mem_addr {
                    self.mem_addr = target;
                    self.mem_addr_text = format!("{target:#x}");
                    refresh = true;
                }
            }
        }
        self.snapshot = Some(snap);
        refresh.then_some(Action::RequestSnapshot)
    }

    /// A debug stop fired: count the hit.
    pub fn note_stop(&mut self, stop: &DebugStop) {
        match stop {
            DebugStop::Breakpoint { id, .. } => {
                if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == *id) {
                    bp.hits += 1;
                }
            }
            DebugStop::Watchpoint { id, .. } => {
                if let Some(wp) = self.watchpoints.iter_mut().find(|w| w.id == *id) {
                    wp.hits += 1;
                }
            }
            DebugStop::RunUntil { .. } => {}
        }
    }

    fn add_breakpoint(&mut self, addr: u64) {
        if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.addr == addr) {
            bp.enabled = true;
            return;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.breakpoints.push(BreakpointCfg {
            id,
            addr,
            enabled: true,
            hits: 0,
        });
        self.breakpoints.sort_by_key(|b| b.addr);
    }

    pub fn update(&mut self, message: Message) -> Option<Action> {
        self.error = None;
        match message {
            Message::SelectHart(hart) => {
                self.hart = hart;
                self.prev_regs = None;
                self.disasm_anchor = None;
                Some(Action::RequestSnapshot)
            }
            Message::Refresh => Some(Action::RequestSnapshot),
            Message::StepHart => Some(Action::StepHart(self.hart)),
            Message::RunUntilChanged(v) => {
                self.run_until_text = v;
                None
            }
            Message::RunUntilGo => match parse_addr(&self.run_until_text) {
                Some(addr) => Some(Action::RunUntil(addr)),
                None => {
                    self.error = Some("run-until: address must be hex (optional 0x)".into());
                    None
                }
            },
            Message::BpAddrChanged(v) => {
                self.bp_addr_text = v;
                None
            }
            Message::BpAdd => match parse_addr(&self.bp_addr_text) {
                Some(addr) => {
                    self.add_breakpoint(addr);
                    self.bp_addr_text.clear();
                    Some(Action::Arm)
                }
                None => {
                    self.error = Some("breakpoint: address must be hex (optional 0x)".into());
                    None
                }
            },
            Message::BpToggle(id) => {
                if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) {
                    bp.enabled = !bp.enabled;
                }
                Some(Action::Arm)
            }
            Message::BpRemove(id) => {
                self.breakpoints.retain(|b| b.id != id);
                Some(Action::Arm)
            }
            Message::WpAddrChanged(v) => {
                self.wp_addr_text = v;
                None
            }
            Message::WpLenChanged(v) => {
                self.wp_len_text = v;
                None
            }
            Message::WpKindCycle => {
                self.wp_kind = match self.wp_kind {
                    WatchpointKind::Write => WatchpointKind::Read,
                    WatchpointKind::Read => WatchpointKind::Access,
                    WatchpointKind::Access => WatchpointKind::Write,
                };
                None
            }
            Message::WpAdd => {
                let addr = parse_addr(&self.wp_addr_text);
                let len = self.wp_len_text.trim().parse::<u64>().ok();
                match (addr, len) {
                    (Some(addr), Some(len)) if (1..=4096).contains(&len) => {
                        let id = self.next_id;
                        self.next_id += 1;
                        self.watchpoints.push(WatchpointCfg {
                            id,
                            addr,
                            kind: self.wp_kind,
                            len,
                            enabled: true,
                            hits: 0,
                        });
                        self.watchpoints.sort_by_key(|w| w.addr);
                        self.wp_addr_text.clear();
                        Some(Action::Arm)
                    }
                    _ => {
                        self.error =
                            Some("watchpoint: hex address and length 1..=4096 (decimal)".into());
                        None
                    }
                }
            }
            Message::WpToggle(id) => {
                if let Some(wp) = self.watchpoints.iter_mut().find(|w| w.id == id) {
                    wp.enabled = !wp.enabled;
                }
                Some(Action::Arm)
            }
            Message::WpRemove(id) => {
                self.watchpoints.retain(|w| w.id != id);
                Some(Action::Arm)
            }
            Message::DisasmGoPc => {
                self.disasm_anchor = None;
                Some(Action::RequestSnapshot)
            }
            Message::DisasmPrev => {
                let anchor = self
                    .disasm_anchor
                    .or_else(|| self.snapshot.as_ref().map(|s| s.disasm_anchor))
                    .unwrap_or(0);
                self.disasm_anchor = Some(anchor.wrapping_sub(64));
                Some(Action::RequestSnapshot)
            }
            Message::DisasmNext => {
                let anchor = self
                    .disasm_anchor
                    .or_else(|| self.snapshot.as_ref().map(|s| s.disasm_anchor))
                    .unwrap_or(0);
                self.disasm_anchor = Some(anchor.wrapping_add(64));
                Some(Action::RequestSnapshot)
            }
            Message::DisasmToggleBp(addr) => {
                if let Some(bp) = self.breakpoints.iter().find(|b| b.addr == addr) {
                    let id = bp.id;
                    self.breakpoints.retain(|b| b.id != id);
                } else {
                    self.add_breakpoint(addr);
                }
                Some(Action::Arm)
            }
            Message::MemAddrChanged(v) => {
                self.mem_addr_text = v;
                None
            }
            Message::MemGo => match parse_addr(&self.mem_addr_text) {
                Some(addr) => {
                    self.mem_addr = addr;
                    self.mem_follow = MemFollow::Manual;
                    Some(Action::RequestSnapshot)
                }
                None => {
                    self.error = Some("memory: address must be hex (optional 0x)".into());
                    None
                }
            },
            Message::MemGoSp => {
                self.mem_follow = MemFollow::Sp;
                if let Some(sp) = self
                    .snapshot
                    .as_ref()
                    .and_then(|s| s.selected.as_ref())
                    .and_then(|sel| sel.regs.get(2).copied())
                {
                    self.mem_addr = sp;
                    self.mem_addr_text = format!("{sp:#x}");
                }
                Some(Action::RequestSnapshot)
            }
            Message::MemGoPc => {
                self.mem_follow = MemFollow::Pc;
                if let Some(pc) = self
                    .snapshot
                    .as_ref()
                    .and_then(|s| s.selected.as_ref())
                    .map(|sel| sel.pc)
                {
                    self.mem_addr = pc;
                    self.mem_addr_text = format!("{pc:#x}");
                }
                Some(Action::RequestSnapshot)
            }
            Message::MemSetPhysical(physical) => {
                self.mem_physical = physical;
                Some(Action::RequestSnapshot)
            }
            Message::MemFollowCycle => {
                self.mem_follow = match self.mem_follow {
                    MemFollow::Manual => MemFollow::Pc,
                    MemFollow::Pc => MemFollow::Sp,
                    MemFollow::Sp => MemFollow::Manual,
                };
                Some(Action::RequestSnapshot)
            }
            Message::GdbPortChanged(v) => {
                self.gdb_port_text = v;
                None
            }
            Message::GdbAttach => match self.gdb_port_text.trim().parse::<u16>() {
                Ok(port) => Some(Action::AttachGdb(port)),
                Err(_) => {
                    self.error = Some("GDB port must be 0..=65535 (0 = ephemeral)".into());
                    None
                }
            },
            Message::GdbDetach => Some(Action::DetachGdb),
        }
    }

    fn changed(&self, index: usize, value: u64) -> bool {
        self.prev_regs
            .as_ref()
            .and_then(|prev| prev.get(index).copied())
            .is_some_and(|old| old != value)
    }

    fn reg_cell(&self, label: String, index: usize, value: u64) -> Element<'_, Message> {
        let color = if self.changed(index, value) {
            theme::AMBER_TEXT
        } else {
            theme::APP_INK
        };
        widget::text(format!("{label:<8} {value:#018x}"))
            .size(12)
            .font(cosmic::iced::Font::MONOSPACE)
            .class(theme::text_color(color))
            .width(Length::FillPortion(1))
            .into()
    }

    fn registers_view(&self) -> Element<'_, Message> {
        let mut rows: Vec<Element<'_, Message>> = Vec::new();
        if let Some(sel) = self.snapshot.as_ref().and_then(|s| s.selected.as_ref()) {
            rows.push(
                widget::text(format!(
                    "pc {:#018x}  {}-mode  cycles {}  instret {}{}",
                    sel.pc,
                    sel.privilege,
                    sel.cycles,
                    sel.instret,
                    if sel.halted { "  halted" } else { "" }
                ))
                .size(12)
                .font(cosmic::iced::Font::MONOSPACE)
                .class(theme::text_color(theme::MINT))
                .into(),
            );
            for pair in (0..32).step_by(2) {
                rows.push(
                    widget::row(vec![
                        self.reg_cell(
                            format!("x{pair} {}", REG_NAMES[pair]),
                            pair,
                            sel.regs.get(pair).copied().unwrap_or(0),
                        ),
                        self.reg_cell(
                            format!("x{} {}", pair + 1, REG_NAMES[pair + 1]),
                            pair + 1,
                            sel.regs.get(pair + 1).copied().unwrap_or(0),
                        ),
                    ])
                    .spacing(12)
                    .into(),
                );
            }
            rows.push(section_label("Floating point"));
            for pair in (0..32).step_by(2) {
                rows.push(
                    widget::row(vec![
                        self.reg_cell(
                            format!("f{pair}"),
                            33 + pair,
                            sel.regs.get(33 + pair).copied().unwrap_or(0),
                        ),
                        self.reg_cell(
                            format!("f{}", pair + 1),
                            34 + pair,
                            sel.regs.get(34 + pair).copied().unwrap_or(0),
                        ),
                    ])
                    .spacing(12)
                    .into(),
                );
            }
            rows.push(self.reg_cell(
                "fcsr".to_string(),
                65,
                sel.regs.get(65).copied().unwrap_or(0),
            ));
            // CSRs grouped by privilege: counters, S, then M
            // (CSR_REGS order is already that grouping).
            let mut group = "";
            for (i, (name, _)) in CSR_REGS.iter().enumerate() {
                let g = if matches!(*name, "cycle" | "time" | "instret") {
                    "Counters"
                } else if name.starts_with('s') {
                    "Supervisor CSRs"
                } else {
                    "Machine CSRs"
                };
                if g != group {
                    group = g;
                    rows.push(section_label(g));
                }
                rows.push(self.reg_cell(
                    name.to_string(),
                    66 + i,
                    sel.regs.get(66 + i).copied().unwrap_or(0),
                ));
            }
        } else {
            rows.push(muted("No snapshot yet — load a guest, then Refresh."));
        }
        panel("Registers", rows)
    }

    fn disasm_view(&self) -> Element<'_, Message> {
        let pc = self
            .snapshot
            .as_ref()
            .and_then(|s| s.selected.as_ref())
            .map(|sel| sel.pc);
        let mut rows: Vec<Element<'_, Message>> = vec![widget::row(vec![
            widget::button::text("Go to PC")
                .on_press(Message::DisasmGoPc)
                .into(),
            widget::button::text("← Prev")
                .on_press(Message::DisasmPrev)
                .into(),
            widget::button::text("Next →")
                .on_press(Message::DisasmNext)
                .into(),
            muted("● in the gutter toggles a breakpoint"),
        ])
        .spacing(6)
        .align_y(cosmic::iced::Alignment::Center)
        .into()];
        if let Some(snap) = &self.snapshot {
            if snap.disasm.is_empty() {
                rows.push(muted("Nothing to disassemble here."));
            }
            for line in &snap.disasm {
                let has_bp = self
                    .breakpoints
                    .iter()
                    .any(|b| b.addr == line.addr && b.enabled);
                let is_pc = pc == Some(line.addr);
                let color = if is_pc {
                    theme::MINT
                } else if line.text.starts_with('<') {
                    theme::RED
                } else {
                    theme::APP_INK
                };
                rows.push(
                    widget::row(vec![
                        widget::button::text(if has_bp { "●" } else { "○" })
                            .class(theme::tab_class(has_bp))
                            .padding([0, 4])
                            .on_press(Message::DisasmToggleBp(line.addr))
                            .into(),
                        widget::text(format!(
                            "{}{:#x}  {:08x}  {}",
                            if is_pc { "▶ " } else { "  " },
                            line.addr,
                            line.raw,
                            line.text
                        ))
                        .size(12)
                        .font(cosmic::iced::Font::MONOSPACE)
                        .class(theme::text_color(color))
                        .into(),
                    ])
                    .spacing(6)
                    .align_y(cosmic::iced::Alignment::Center)
                    .into(),
                );
            }
        } else {
            rows.push(muted("No snapshot yet — load a guest, then Refresh."));
        }
        panel("Disassembly", rows)
    }

    fn memory_view(&self) -> Element<'_, Message> {
        let follow_label = match self.mem_follow {
            MemFollow::Manual => "follow: manual",
            MemFollow::Pc => "follow: pc",
            MemFollow::Sp => "follow: sp",
        };
        let mut rows: Vec<Element<'_, Message>> = vec![widget::row(vec![
            widget::text_input("0x80000000", self.mem_addr_text.as_str())
                .on_input(Message::MemAddrChanged)
                .on_submit(|_| Message::MemGo)
                .width(Length::Fixed(150.0))
                .into(),
            widget::button::text("Go").on_press(Message::MemGo).into(),
            widget::button::text("Go to sp")
                .on_press(Message::MemGoSp)
                .into(),
            widget::button::text("Go to pc")
                .on_press(Message::MemGoPc)
                .into(),
            widget::button::text("virtual")
                .class(theme::tab_class(!self.mem_physical))
                .on_press(Message::MemSetPhysical(false))
                .into(),
            widget::button::text("physical")
                .class(theme::tab_class(self.mem_physical))
                .on_press(Message::MemSetPhysical(true))
                .into(),
            widget::button::text(follow_label)
                .on_press(Message::MemFollowCycle)
                .into(),
        ])
        .spacing(6)
        .align_y(cosmic::iced::Alignment::Center)
        .into()];
        let window_physical = self
            .snapshot
            .as_ref()
            .and_then(|s| s.memory.as_ref())
            .map(|w| w.physical)
            .unwrap_or(self.mem_physical);
        if window_physical {
            rows.push(muted(
                "Physical reads of MMIO can have device side effects (e.g. popping a UART byte).",
            ));
        }
        match self.snapshot.as_ref().and_then(|s| s.memory.as_ref()) {
            Some(mem) => {
                for line in hexdump(mem.addr, &mem.bytes) {
                    rows.push(
                        widget::text(line)
                            .size(12)
                            .font(cosmic::iced::Font::MONOSPACE)
                            .into(),
                    );
                }
            }
            None => rows.push(muted("No snapshot yet — load a guest, then Refresh.")),
        }
        panel("Memory", rows)
    }

    fn breakpoints_view(&self, ctx: Ctx) -> Element<'_, Message> {
        let mut rows: Vec<Element<'_, Message>> = Vec::new();
        if ctx.loaded && !ctx.system_mode {
            rows.push(muted(
                "Breakpoints and watchpoints need a system-mode guest; \
                 user mode gets registers, disassembly and memory.",
            ));
        }
        rows.push(
            widget::row(vec![
                widget::text_input("breakpoint addr (hex)", self.bp_addr_text.as_str())
                    .on_input(Message::BpAddrChanged)
                    .on_submit(|_| Message::BpAdd)
                    .width(Length::Fixed(190.0))
                    .into(),
                widget::button::text("+ Breakpoint")
                    .on_press(Message::BpAdd)
                    .into(),
            ])
            .spacing(6)
            .align_y(cosmic::iced::Alignment::Center)
            .into(),
        );
        if self.breakpoints.is_empty() {
            rows.push(muted(
                "No breakpoints. Add one, or click a disassembly gutter.",
            ));
        }
        for bp in &self.breakpoints {
            rows.push(
                widget::row(vec![
                    widget::button::text(if bp.enabled { "●" } else { "○" })
                        .class(theme::tab_class(bp.enabled))
                        .padding([0, 4])
                        .on_press(Message::BpToggle(bp.id))
                        .into(),
                    widget::text(format!("{:#x}  ({} hits)", bp.addr, bp.hits))
                        .size(12)
                        .font(cosmic::iced::Font::MONOSPACE)
                        .class(theme::text_color(if bp.enabled {
                            theme::APP_INK
                        } else {
                            theme::APP_MUTED
                        }))
                        .into(),
                    widget::space::horizontal().into(),
                    widget::button::text("✕")
                        .padding([0, 4])
                        .on_press(Message::BpRemove(bp.id))
                        .into(),
                ])
                .spacing(6)
                .align_y(cosmic::iced::Alignment::Center)
                .into(),
            );
        }
        rows.push(section_label("Watchpoints (virtual addresses)"));
        let kind_label = match self.wp_kind {
            WatchpointKind::Write => "write",
            WatchpointKind::Read => "read",
            WatchpointKind::Access => "access",
        };
        rows.push(
            widget::row(vec![
                widget::text_input("watch addr (hex)", self.wp_addr_text.as_str())
                    .on_input(Message::WpAddrChanged)
                    .on_submit(|_| Message::WpAdd)
                    .width(Length::Fixed(170.0))
                    .into(),
                widget::text_input("len", self.wp_len_text.as_str())
                    .on_input(Message::WpLenChanged)
                    .width(Length::Fixed(60.0))
                    .into(),
                widget::button::text(kind_label)
                    .on_press(Message::WpKindCycle)
                    .into(),
                widget::button::text("+ Watchpoint")
                    .on_press(Message::WpAdd)
                    .into(),
            ])
            .spacing(6)
            .align_y(cosmic::iced::Alignment::Center)
            .into(),
        );
        if self.watchpoints.is_empty() {
            rows.push(muted("No watchpoints."));
        }
        for wp in &self.watchpoints {
            rows.push(
                widget::row(vec![
                    widget::button::text(if wp.enabled { "●" } else { "○" })
                        .class(theme::tab_class(wp.enabled))
                        .padding([0, 4])
                        .on_press(Message::WpToggle(wp.id))
                        .into(),
                    widget::text(format!(
                        "{} {:#x} len {}  ({} hits)",
                        wp.kind_label(),
                        wp.addr,
                        wp.len,
                        wp.hits
                    ))
                    .size(12)
                    .font(cosmic::iced::Font::MONOSPACE)
                    .class(theme::text_color(if wp.enabled {
                        theme::APP_INK
                    } else {
                        theme::APP_MUTED
                    }))
                    .into(),
                    widget::space::horizontal().into(),
                    widget::button::text("✕")
                        .padding([0, 4])
                        .on_press(Message::WpRemove(wp.id))
                        .into(),
                ])
                .spacing(6)
                .align_y(cosmic::iced::Alignment::Center)
                .into(),
            );
        }
        rows.push(muted(
            "While any are armed, runs step exactly (blocks/JIT off, \
             sequential). A breakpoint at the current pc steps over on Run.",
        ));
        panel("Breakpoints", rows)
    }

    pub fn view(&self, ctx: Ctx) -> Element<'_, Message> {
        // Header: hart picker + refresh/step + run-until + GDB.
        let mut head: Vec<Element<'_, Message>> = vec![
            widget::text("Debug").size(15).into(),
            widget::text("Hart").size(13).into(),
        ];
        if let Some(snap) = &self.snapshot {
            for h in &snap.harts {
                head.push(
                    widget::button::text(format!(
                        "{} · {:#x} {}{}",
                        h.hart,
                        h.pc,
                        h.privilege,
                        if h.stopped { " stopped" } else { "" }
                    ))
                    .class(theme::tab_class(self.hart == h.hart))
                    .on_press(Message::SelectHart(h.hart))
                    .into(),
                );
            }
        } else {
            head.push(muted("(no guest snapshot)"));
        }
        head.push(
            widget::button::text("Refresh")
                .on_press(Message::Refresh)
                .into(),
        );
        head.push(
            widget::button::text("Step hart")
                .on_press(Message::StepHart)
                .into(),
        );
        head.push(
            widget::text_input("run until (hex)", self.run_until_text.as_str())
                .on_input(Message::RunUntilChanged)
                .on_submit(|_| Message::RunUntilGo)
                .width(Length::Fixed(160.0))
                .into(),
        );
        head.push(
            widget::button::text("Run until")
                .on_press(Message::RunUntilGo)
                .into(),
        );
        match self.gdb_state {
            GdbUiState::Off => {
                if ctx.system_mode || !ctx.loaded {
                    head.push(
                        widget::text_input("port", self.gdb_port_text.as_str())
                            .on_input(Message::GdbPortChanged)
                            .width(Length::Fixed(70.0))
                            .into(),
                    );
                    head.push(
                        widget::button::text("Attach GDB…")
                            .on_press(Message::GdbAttach)
                            .into(),
                    );
                } else {
                    head.push(muted("Attach GDB needs a system-mode guest"));
                }
            }
            GdbUiState::Listening(port) => {
                head.push(
                    widget::text(format!(
                        "GDB listening on 127.0.0.1:{port} — target remote :{port}"
                    ))
                    .size(12)
                    .font(cosmic::iced::Font::MONOSPACE)
                    .class(theme::text_color(theme::AMBER_TEXT))
                    .into(),
                );
                head.push(
                    widget::button::text("Cancel")
                        .on_press(Message::GdbDetach)
                        .into(),
                );
            }
            GdbUiState::Attached(port) => {
                head.push(
                    widget::text(format!(
                        "GDB attached on :{port} — stub has execution; GUI panes show the stopped state"
                    ))
                    .size(12)
                    .font(cosmic::iced::Font::MONOSPACE)
                    .class(theme::text_color(theme::AMBER_TEXT))
                    .into(),
                );
                head.push(
                    widget::button::text("Detach GDB")
                        .on_press(Message::GdbDetach)
                        .into(),
                );
            }
        }

        let mut status_bits: Vec<String> = Vec::new();
        // Freshness is judged from the snapshot itself, not
        // the live status: a snapshot captured while running
        // stays labeled that way until refreshed.
        let snap_state = self
            .snapshot
            .as_ref()
            .map(|s| (s.loaded, s.system_mode, s.running));
        match snap_state {
            None if !ctx.loaded => status_bits.push("No guest loaded.".to_string()),
            None => status_bits.push("Waiting for first snapshot…".to_string()),
            Some((false, _, _)) => status_bits.push("No guest loaded.".to_string()),
            Some((true, _, true)) => status_bits.push(
                "Captured while running — panes show that snapshot (Refresh re-captures between chunks)."
                    .to_string(),
            ),
            Some((true, system, false)) => status_bits.push(if system {
                "Guest paused — values are current.".to_string()
            } else {
                "User mode — values are current.".to_string()
            }),
        }
        let (bps, wps) = self.armed_count();
        if bps + wps > 0 {
            status_bits.push(format!(
                "{bps} breakpoint(s), {wps} watchpoint(s) armed — exact stepping while armed."
            ));
        }
        if let Some(err) = &self.error {
            status_bits.push(err.clone());
        }

        let left = widget::column(vec![self.registers_view(), self.breakpoints_view(ctx)])
            .spacing(8)
            .width(Length::FillPortion(1))
            .height(Length::Fill);
        let right = widget::column(vec![self.disasm_view(), self.memory_view()])
            .spacing(8)
            .width(Length::FillPortion(1))
            .height(Length::Fill);
        widget::column(vec![
            widget::row(head)
                .spacing(6)
                .align_y(cosmic::iced::Alignment::Center)
                .into(),
            widget::text(status_bits.join("  "))
                .size(12)
                .class(theme::text_color(if self.error.is_some() {
                    theme::RED
                } else {
                    theme::APP_MUTED
                }))
                .into(),
            widget::row(vec![left.into(), right.into()])
                .spacing(8)
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
        ])
        .spacing(8)
        .padding(12)
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }
}

fn section_label(text: &str) -> Element<'_, Message> {
    widget::text(text.to_string())
        .size(12)
        .class(theme::text_color(theme::APP_MUTED))
        .into()
}

fn muted(text: &str) -> Element<'_, Message> {
    widget::text(text.to_string())
        .size(12)
        .class(theme::text_color(theme::APP_MUTED))
        .into()
}

fn panel<'a>(title: &str, rows: Vec<Element<'a, Message>>) -> Element<'a, Message> {
    widget::column(vec![
        widget::text(title.to_string()).size(14).into(),
        widget::container(
            widget::scrollable(widget::column(rows).spacing(3).width(Length::Fill))
                .height(Length::Fill)
                .width(Length::Fill),
        )
        .class(theme::panel(theme::BG))
        .padding(8)
        .width(Length::Fill)
        .height(Length::Fill)
        .into(),
    ])
    .spacing(4)
    .width(Length::Fill)
    .height(Length::FillPortion(1))
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::debug::{HartDebug, HartSummary};

    fn snap(hart: usize, pc: u64, a0: u64) -> DebugSnapshot {
        let mut regs = vec![0u64; 100];
        regs[10] = a0;
        regs[32] = pc;
        DebugSnapshot {
            loaded: true,
            system_mode: true,
            running: false,
            harts: vec![HartSummary {
                hart,
                pc,
                privilege: "Supervisor".to_string(),
                halted: false,
                stopped: false,
            }],
            selected: Some(HartDebug {
                hart,
                pc,
                privilege: "Supervisor".to_string(),
                cycles: 0,
                instret: 0,
                halted: false,
                regs,
            }),
            disasm: Vec::new(),
            disasm_anchor: pc,
            memory: None,
        }
    }

    #[test]
    fn breakpoint_add_toggle_remove_and_gutter() {
        let mut pane = DebugPane::new();
        pane.bp_addr_text = "0x80200000".to_string();
        assert_eq!(pane.update(Message::BpAdd), Some(Action::Arm));
        assert_eq!(pane.breakpoints().len(), 1);
        assert!(pane.breakpoints()[0].enabled);
        // Adding the same address again re-enables, no duplicate.
        let id = pane.breakpoints()[0].id;
        assert_eq!(pane.update(Message::BpToggle(id)), Some(Action::Arm));
        assert!(!pane.breakpoints()[0].enabled);
        pane.bp_addr_text = "80200000".to_string();
        pane.update(Message::BpAdd);
        assert_eq!(pane.breakpoints().len(), 1);
        assert!(pane.breakpoints()[0].enabled);
        // Gutter click on the same address removes it.
        assert_eq!(
            pane.update(Message::DisasmToggleBp(0x8020_0000)),
            Some(Action::Arm)
        );
        assert!(pane.breakpoints().is_empty());
        // Bad address is a visible error, no arm.
        pane.bp_addr_text = "xyz".to_string();
        assert_eq!(pane.update(Message::BpAdd), None);
        assert!(pane.error.is_some());
    }

    #[test]
    fn watchpoint_add_validates_and_counts_hits() {
        let mut pane = DebugPane::new();
        pane.wp_addr_text = "0x1000".to_string();
        pane.wp_len_text = "8".to_string();
        assert_eq!(pane.update(Message::WpAdd), Some(Action::Arm));
        assert_eq!(pane.watchpoints().len(), 1);
        let id = pane.watchpoints()[0].id;
        pane.note_stop(&DebugStop::Watchpoint {
            id,
            addr: 0x1000,
            kind: WatchpointKind::Write,
            hart: 0,
            pc: 0x8000_0000,
        });
        assert_eq!(pane.watchpoints()[0].hits, 1);
        pane.wp_addr_text = "0x2000".to_string();
        pane.wp_len_text = "0".to_string();
        assert_eq!(pane.update(Message::WpAdd), None);
        assert!(pane.error.is_some());
        assert_eq!(pane.watchpoints().len(), 1);
    }

    #[test]
    fn snapshot_change_highlight_and_follow() {
        let mut pane = DebugPane::new();
        assert_eq!(pane.on_snapshot(snap(0, 0x1000, 1)), None);
        assert!(!pane.changed(10, 1), "no previous snapshot yet");
        assert_eq!(pane.on_snapshot(snap(0, 0x1004, 2)), None);
        assert!(pane.changed(10, 2), "a0 changed 1 -> 2");
        assert!(!pane.changed(11, 0));
        // Follow pc: window moves, one refresh requested.
        pane.mem_follow = MemFollow::Pc;
        assert_eq!(
            pane.on_snapshot(snap(0, 0x2000, 2)),
            Some(Action::RequestSnapshot)
        );
        assert_eq!(pane.mem_addr, 0x2000);
        assert_eq!(pane.on_snapshot(snap(0, 0x2000, 2)), None);
    }

    #[test]
    fn hart_select_and_run_until_parse() {
        let mut pane = DebugPane::new();
        assert_eq!(
            pane.update(Message::SelectHart(2)),
            Some(Action::RequestSnapshot)
        );
        assert_eq!(pane.hart(), 2);
        pane.run_until_text = "ffffffff80c02f58".to_string();
        assert_eq!(
            pane.update(Message::RunUntilGo),
            Some(Action::RunUntil(0xffff_ffff_80c0_2f58))
        );
        pane.run_until_text = "nope".to_string();
        assert_eq!(pane.update(Message::RunUntilGo), None);
        assert!(pane.error.is_some());
    }
}
