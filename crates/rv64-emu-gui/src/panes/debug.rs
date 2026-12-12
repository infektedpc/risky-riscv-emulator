//! Debug pane: registers today, the debugger workspace in
//! stage 4.
//!
//! Stage 1 moves the existing registers view in unchanged
//! (ABI names, pc/mode/cycles/instret header). The mockup's
//! four synced panes — registers with change highlighting,
//! disassembly with gutter breakpoints, hex memory, watchpoints,
//! hart picker — are stage 4; this pane's state and message
//! type grow then. Until then the view is generic over the
//! message type because it produces no messages.

use cosmic::iced::Length;
use cosmic::widget;
use cosmic::Element;

use crate::emu_thread::StatusSnapshot;
use crate::theme;

const REG_NAMES: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

#[derive(Debug, Default)]
pub struct DebugPane;

impl DebugPane {
    pub fn new() -> Self {
        Self
    }

    pub fn view<M: 'static>(&self, status: &StatusSnapshot) -> Element<'_, M> {
        let head = widget::row(vec![
            widget::text("Registers").size(15).into(),
            widget::text(format!(
                "hart {} of {} · {}-mode",
                status.hart,
                status.harts.max(1),
                status.privilege
            ))
            .size(12)
            .class(theme::text_color(theme::APP_MUTED))
            .into(),
        ])
        .spacing(8)
        .align_y(cosmic::iced::Alignment::Center);
        let mut rows: Vec<Element<'_, M>> = vec![widget::text(format!(
            "pc={:#x} mode={} cycles={} instret={} halted={} exit={}",
            status.pc,
            status.privilege,
            status.cycles,
            status.instret,
            status.halted,
            match status.exit_code {
                Some(c) => c.to_string(),
                None => "—".to_string(),
            },
        ))
        .font(cosmic::iced::Font::MONOSPACE)
        .into()];
        for (i, regs) in status.regs.chunks(4).enumerate() {
            let mut cells: Vec<Element<'_, M>> = Vec::new();
            for (j, v) in regs.iter().enumerate() {
                let idx = i * 4 + j;
                cells.push(
                    widget::text(format!("x{idx:<2} {:<4} = {:#018x}", REG_NAMES[idx], v))
                        .font(cosmic::iced::Font::MONOSPACE)
                        .into(),
                );
            }
            rows.push(widget::row(cells).spacing(16).into());
        }
        widget::column(vec![
            head.into(),
            widget::container(
                widget::scrollable(widget::column(rows).spacing(4).width(Length::Fill))
                    .height(Length::Fill)
                    .width(Length::Fill),
            )
            .class(theme::panel(theme::BG))
            .padding(8)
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
