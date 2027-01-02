//! Performance pane (stage 6): the mockup's stat cards,
//! last-minute MIPS chart, and per-hart utilisation.
//!
//! Every number is measured (see [`crate::perf`]): throughput
//! from retired-instruction deltas over wall time — the same
//! tracker value the status bar shows, passed in as the same
//! label string so the two can never disagree — retired
//! since load from the core counters, host CPU from
//! `/proc/self/stat`, per-hart shares of retired
//! instructions over a trailing window.
//!
//! The differential-test card is live for JIT + diff
//! against the interpreter (The project chose diff-vs-interpreter
//! first on 2026-12-12, changing the mockup's "JIT + diff
//! vs QEMU" label; QEMU diff is deferred). It shows the
//! since-load count of native instructions checked, or the
//! last divergence report. Coverage is honest: only
//! JIT-lowered integer (RV64IM + B/Zicond) instructions
//! are checked;
//! fallback blocks run the identical interpreter path and
//! are unchecked, and bugs shared with the interpreter are
//! not caught. The pane has no controls — the mockup's
//! Performance is read-only cards — so its message type is
//! empty rather than carrying dead buttons.
//!
//! Sits in the main-area strip next to Hardware and
//! Snapshots; never detaches.

use std::collections::VecDeque;

use cosmic::iced::Length;
use cosmic::widget::{column, container, row, scrollable, text};
use cosmic::Element;

use crate::host_ram;
use crate::machine::{Engine, MachineState};
use crate::perf::format_count;
use crate::theme;

/// What the shell measured for this frame. The pane renders
/// it; it owns no sampling state of its own.
pub struct Ctx<'a> {
    pub machine_name: String,
    pub state: MachineState,
    /// A guest is loaded in the emulator thread.
    pub loaded: bool,
    /// Throughput label — the exact string the status bar
    /// shows (one tracker, one value).
    pub mips_label: String,
    /// Completed one-second MIPS samples, oldest first.
    pub chart: &'a VecDeque<f64>,
    pub chart_peak: f64,
    /// Instructions retired since load (since restore for a
    /// restored checkpoint); `None` before the first status.
    pub retired_since_load: Option<u64>,
    /// Configured engine (toolbar dropdown / Hardware).
    pub config_engine: Engine,
    /// Engine actually executing (differs under armed
    /// breakpoints, a GDB session, user mode, or a host
    /// with no native JIT backend).
    pub effective_engine: Engine,
    /// Why effective differs from config, or when config
    /// takes effect; composed by the shell.
    pub engine_note: Option<String>,
    /// Native instructions checked by JIT + diff since load.
    pub jit_diff_checked: u64,
    /// Last JIT + diff divergence report, if any.
    pub jit_diff_divergence: Option<String>,
    /// This process's CPU use, percent of one core.
    pub host_cpu_percent: Option<f64>,
    /// Configured guest RAM in MiB.
    pub guest_ram_mb: u64,
    /// Per-hart share of retired instructions (0.0..=1.0).
    pub hart_shares: Vec<f64>,
    /// Actual span of the share window in seconds.
    pub share_window_secs: f64,
}

/// No controls, so no messages — an empty type rather than
/// dead buttons.
#[derive(Debug, Clone)]
pub enum Message {}

/// Differential card value + note. Pure, so every state is
/// testable: diverged, actively checking, configured but
/// not currently checking (user mode / debug / GDB / no
/// native backend / nothing loaded), and off.
fn diff_card(
    config_engine: Engine,
    effective_engine: Engine,
    loaded: bool,
    checked: u64,
    divergence: Option<&str>,
) -> (String, String) {
    if let Some(report) = divergence {
        return (
            "DIVERGED".to_string(),
            format!(
                "{} native instructions checked since load · last divergence: {report}",
                format_count(checked)
            ),
        );
    }
    if effective_engine == Engine::JitDiff && loaded {
        return (
            format!("{} checked", format_count(checked)),
            "JIT vs interpreter, per native instruction · in sync · \
             interpreter speed or slower · fallback ops unchecked"
                .to_string(),
        );
    }
    if config_engine == Engine::JitDiff {
        let why = if !loaded {
            "no guest loaded — checking starts at load"
        } else {
            "not checking now — effective engine is not JIT + diff (see Throughput)"
        };
        return (
            "not checking".to_string(),
            format!(
                "{why} · {} checked since load · fallback ops unchecked",
                format_count(checked)
            ),
        );
    }
    (
        "off".to_string(),
        "select JIT + diff to check native instructions against the interpreter · \
         fallback ops unchecked"
            .to_string(),
    )
}

pub struct PerformancePane;

impl Default for PerformancePane {
    fn default() -> Self {
        Self::new()
    }
}

impl PerformancePane {
    pub fn new() -> Self {
        Self
    }

    pub fn view(&self, ctx: Ctx<'_>) -> Element<'_, Message> {
        let mut body = column![].spacing(10).padding(14).width(Length::Fill);
        body = body.push(text(format!("Performance — {}", ctx.machine_name)).size(16));
        body = body.push(
            text(format!(
                "{} · every number here is measured, not estimated",
                ctx.state.label()
            ))
            .size(12)
            .class(theme::text_color(theme::APP_MUTED)),
        );

        // Stat cards, mockup order: Throughput, Instructions
        // retired, Differential test, Host.
        let engine_line = match &ctx.engine_note {
            Some(note) => format!("{} engine ({note})", ctx.effective_engine.label()),
            None => format!("{} engine", ctx.effective_engine.label()),
        };
        let retired = match ctx.retired_since_load {
            Some(n) => format_count(n),
            None => "—".to_string(),
        };
        let retired_note = if ctx.loaded {
            "since load (all harts)"
        } else {
            "no guest loaded"
        };
        let host = match ctx.host_cpu_percent {
            Some(p) => format!("{p:.1}% CPU"),
            None => "— % CPU".to_string(),
        };
        let (diff_value, diff_note) = diff_card(
            ctx.config_engine,
            ctx.effective_engine,
            ctx.loaded,
            ctx.jit_diff_checked,
            ctx.jit_diff_divergence.as_deref(),
        );
        body = body.push(
            row![
                card("Throughput", ctx.mips_label.clone(), engine_line,),
                card("Instructions retired", retired, retired_note.to_string(),),
                card("Differential test", diff_value, diff_note),
                card(
                    "Host",
                    host,
                    format!(
                        "this process, % of one core · guest RAM {}",
                        host_ram::ram_label(ctx.guest_ram_mb)
                    ),
                ),
            ]
            .spacing(10)
            .width(Length::Fill),
        );

        body = body.push(chart_card(&ctx));
        body = body.push(hart_card(&ctx));

        scrollable(body).height(Length::Fill).into()
    }
}

/// One stat card: small title, big value, small note.
fn card(title: &'static str, value: String, note: String) -> Element<'static, Message> {
    container(
        column![
            text(title)
                .size(11)
                .class(theme::text_color(theme::APP_MUTED)),
            text(value).size(20),
            text(note)
                .size(11)
                .class(theme::text_color(theme::APP_MUTED)),
        ]
        .spacing(2),
    )
    .class(theme::panel(theme::PANEL))
    .padding(10)
    .width(Length::Fill)
    .into()
}

/// The last-minute chart: one bar per completed second,
/// scaled to the window peak.
fn chart_card(ctx: &Ctx<'_>) -> Element<'static, Message> {
    let mut inner = column![].spacing(6);
    inner = inner.push(
        row![
            text("MIPS, last minute").size(13),
            cosmic::widget::space::horizontal(),
            text(format!("peak {:.1} MIPS", ctx.chart_peak))
                .size(11)
                .font(cosmic::iced::Font::MONOSPACE)
                .class(theme::text_color(theme::APP_MUTED)),
        ]
        .align_y(cosmic::iced::Alignment::Center),
    );
    if ctx.chart.is_empty() {
        inner = inner.push(
            text(if ctx.loaded {
                "No completed seconds yet — run the guest."
            } else {
                "No guest loaded — load a machine and run it."
            })
            .size(12)
            .class(theme::text_color(theme::APP_MUTED)),
        );
    } else {
        let peak = ctx.chart_peak.max(f64::EPSILON);
        let bars: Vec<Element<'_, Message>> = ctx
            .chart
            .iter()
            .map(|&v| {
                let height = 2.0 + 62.0 * (v / peak) as f32;
                container(text(""))
                    .class(theme::flat(if v > 0.0 {
                        theme::TEAL
                    } else {
                        theme::APP_LINE
                    }))
                    .width(Length::Fill)
                    .height(Length::Fixed(height))
                    .into()
            })
            .collect();
        inner = inner.push(
            row(bars)
                .spacing(1)
                .align_y(cosmic::iced::Alignment::End)
                .height(Length::Fixed(64.0))
                .width(Length::Fill),
        );
        inner = inner.push(
            text(format!(
                "one bar per second · {}/60 s sampled · paused seconds read 0",
                ctx.chart.len()
            ))
            .size(11)
            .class(theme::text_color(theme::APP_MUTED)),
        );
    }
    container(inner)
        .class(theme::panel(theme::PANEL))
        .padding(10)
        .width(Length::Fill)
        .into()
}

/// Per-hart share of retired instructions over the trailing
/// window — labeled as exactly that, not a busy fraction.
fn hart_card(ctx: &Ctx<'_>) -> Element<'static, Message> {
    let mut inner = column![].spacing(6);
    inner = inner.push(text("Per-hart utilisation").size(13));
    if !ctx.loaded || ctx.hart_shares.is_empty() {
        inner = inner.push(
            text("No guest loaded.")
                .size(12)
                .class(theme::text_color(theme::APP_MUTED)),
        );
    } else {
        let any = ctx.hart_shares.iter().any(|&s| s > 0.0);
        inner = inner.push(
            text(if any {
                format!(
                    "share of instructions retired, trailing {:.0} s",
                    ctx.share_window_secs.max(1.0)
                )
            } else {
                "share of instructions retired — nothing retired in the window \
                 (paused, or every hart idle)"
                    .to_string()
            })
            .size(11)
            .class(theme::text_color(theme::APP_MUTED)),
        );
        for (hart, &share) in ctx.hart_shares.iter().enumerate() {
            let bar_width = (220.0 * share as f32).max(0.0);
            inner = inner.push(
                row![
                    text(format!("hart {hart}"))
                        .size(12)
                        .font(cosmic::iced::Font::MONOSPACE)
                        .width(Length::Fixed(64.0)),
                    container(
                        container(text(""))
                            .class(theme::flat(theme::TEAL))
                            .width(Length::Fixed(bar_width))
                            .height(Length::Fixed(10.0)),
                    )
                    .class(theme::flat(theme::RAISED))
                    .width(Length::Fixed(220.0))
                    .height(Length::Fixed(10.0)),
                    text(format!("{:.0}%", share * 100.0))
                        .size(12)
                        .font(cosmic::iced::Font::MONOSPACE),
                ]
                .spacing(8)
                .align_y(cosmic::iced::Alignment::Center),
            );
        }
    }
    container(inner)
        .class(theme::panel(theme::PANEL))
        .padding(10)
        .width(Length::Fill)
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_card_states_are_live_and_honest() {
        // Actively checking.
        let (value, note) = diff_card(Engine::JitDiff, Engine::JitDiff, true, 1234, None);
        assert!(value.contains("checked"), "{value}");
        assert!(note.contains("in sync"), "{note}");
        assert!(note.contains("interpreter speed or slower"), "{note}");
        assert!(note.contains("fallback ops unchecked"), "{note}");

        // Diverged: report is shown, count retained.
        let (value, note) = diff_card(
            Engine::JitDiff,
            Engine::JitDiff,
            true,
            42,
            Some("addi t0, zero, 7 at 0x1000"),
        );
        assert_eq!(value, "DIVERGED");
        assert!(note.contains("last divergence"), "{note}");
        assert!(note.contains("addi t0"), "{note}");

        // Configured but not effective (debug/GDB/user/no
        // backend): never claims to be checking.
        let (value, note) = diff_card(Engine::JitDiff, Engine::Interpreter, true, 42, None);
        assert_eq!(value, "not checking");
        assert!(note.contains("not checking now"), "{note}");

        // Configured, nothing loaded.
        let (value, note) = diff_card(Engine::JitDiff, Engine::JitDiff, false, 0, None);
        assert_eq!(value, "not checking");
        assert!(note.contains("checking starts at load"), "{note}");

        // Off.
        let (value, note) = diff_card(Engine::Jit, Engine::Jit, true, 0, None);
        assert_eq!(value, "off");
        assert!(note.contains("select JIT + diff"), "{note}");
    }
}
