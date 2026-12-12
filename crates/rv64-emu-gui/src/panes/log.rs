//! Emulator Log pane: the shell's event log.
//!
//! Load / run / pause / fault / machine events land here with
//! a level, newest at the bottom, filterable (all levels /
//! info+ / warn+, as the mockup draws it) and clearable.
//! Stage 4 adds the mockup's typed monitor line at the foot:
//! `(risky)` prompt, Enter submits, output lands in the log
//! above it. Commands are real (see the emulator thread's
//! monitor); the pane only owns the draft text.

use cosmic::iced::Length;
use cosmic::widget::{self, Id as WidgetId};
use cosmic::Element;

use crate::theme;

/// Scrollable id, so the shell can snap to the bottom on push.
pub const SCROLL_ID: &str = "log-scroll";
/// Keep only the newest entries; a boot log is long but the
/// widget stays cheap.
const LOG_CAP: usize = 500;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    pub fn tag(self) -> &'static str {
        match self {
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Error => "error",
        }
    }

    pub fn color(self) -> cosmic::iced::Color {
        match self {
            Level::Debug => theme::APP_MUTED,
            Level::Info => theme::MINT,
            Level::Warn => theme::AMBER,
            Level::Error => theme::RED,
        }
    }
}

/// The mockup's three filter positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LevelFilter {
    #[default]
    All,
    InfoPlus,
    WarnPlus,
}

impl LevelFilter {
    pub fn label(self) -> &'static str {
        match self {
            LevelFilter::All => "all levels",
            LevelFilter::InfoPlus => "info+",
            LevelFilter::WarnPlus => "warn+",
        }
    }

    pub fn shows(self, level: Level) -> bool {
        match self {
            LevelFilter::All => true,
            LevelFilter::InfoPlus => level >= Level::Info,
            LevelFilter::WarnPlus => level >= Level::Warn,
        }
    }

    pub const ALL: [LevelFilter; 3] = [
        LevelFilter::All,
        LevelFilter::InfoPlus,
        LevelFilter::WarnPlus,
    ];
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub level: Level,
    pub text: String,
}

#[derive(Debug, Clone)]
pub enum Message {
    SetFilter(LevelFilter),
    Clear,
    /// Save the whole log to a file (stage 7 leftover: the
    /// shell owns the save dialog). All entries save,
    /// whatever the current filter shows.
    Save,
    MonitorChanged(String),
    MonitorSubmit,
    /// The scroll view moved; the bool is whether it is now
    /// at the bottom (see `super::viewport_at_bottom`).
    /// Drives follow-the-tail, as in the Serial pane.
    Scrolled(bool),
}

/// What the pane needs the shell to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Run this monitor line against the guest.
    Monitor(String),
    /// Write this text to a file the user picks.
    Save(String),
}

#[derive(Debug)]
pub struct LogPane {
    entries: Vec<LogEntry>,
    filter: LevelFilter,
    monitor_text: String,
    /// Follow-the-tail state, as in the Serial pane: true
    /// while the view sits at the bottom, so the shell
    /// snaps it down on new entries.
    pinned_to_bottom: bool,
}

impl Default for LogPane {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            filter: LevelFilter::default(),
            monitor_text: String::new(),
            pinned_to_bottom: true,
        }
    }
}

impl LogPane {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, level: Level, text: impl Into<String>) {
        self.entries.push(LogEntry {
            level,
            text: text.into(),
        });
        if self.entries.len() > LOG_CAP {
            let excess = self.entries.len() - LOG_CAP;
            self.entries.drain(..excess);
        }
    }

    pub fn debug(&mut self, text: impl Into<String>) {
        self.push(Level::Debug, text);
    }

    pub fn info(&mut self, text: impl Into<String>) {
        self.push(Level::Info, text);
    }

    pub fn warn(&mut self, text: impl Into<String>) {
        self.push(Level::Warn, text);
    }

    pub fn error(&mut self, text: impl Into<String>) {
        self.push(Level::Error, text);
    }

    /// Whether new entries should snap the view to the
    /// bottom (the user has not scrolled up to read).
    pub fn pinned_to_bottom(&self) -> bool {
        self.pinned_to_bottom
    }

    #[cfg(test)]
    pub fn entries(&self) -> &[LogEntry] {
        &self.entries
    }

    #[cfg(test)]
    pub fn filter(&self) -> LevelFilter {
        self.filter
    }

    pub fn update(&mut self, message: Message) -> Option<Action> {
        match message {
            Message::SetFilter(filter) => {
                self.filter = filter;
                None
            }
            Message::Clear => {
                self.entries.clear();
                self.pinned_to_bottom = true;
                None
            }
            Message::Scrolled(at_bottom) => {
                self.pinned_to_bottom = at_bottom;
                None
            }
            Message::Save => Some(Action::Save(
                self.entries
                    .iter()
                    .map(|e| format!("{} {}\n", e.level.tag(), e.text))
                    .collect(),
            )),
            Message::MonitorChanged(v) => {
                self.monitor_text = v;
                None
            }
            Message::MonitorSubmit => {
                let text = self.monitor_text.trim().to_string();
                if text.is_empty() {
                    return None;
                }
                self.monitor_text.clear();
                Some(Action::Monitor(text))
            }
        }
    }

    pub fn view(&self) -> Element<'_, Message> {
        let mut head: Vec<Element<'_, Message>> = vec![
            widget::text("Emulator log").size(15).into(),
            widget::space::horizontal().into(),
        ];
        for filter in LevelFilter::ALL {
            head.push(
                widget::button::text(filter.label())
                    .class(theme::tab_class(self.filter == filter))
                    .on_press(Message::SetFilter(filter))
                    .into(),
            );
        }
        head.push(widget::button::text("Save").on_press(Message::Save).into());
        head.push(
            widget::button::text("Clear")
                .on_press(Message::Clear)
                .into(),
        );
        let lines: Vec<Element<'_, Message>> = self
            .entries
            .iter()
            .filter(|e| self.filter.shows(e.level))
            .map(|e| {
                widget::row(vec![
                    widget::text(e.level.tag())
                        .size(12)
                        .font(cosmic::iced::Font::MONOSPACE)
                        .class(theme::text_color(e.level.color()))
                        .width(Length::Fixed(44.0))
                        .into(),
                    widget::text(e.text.clone())
                        .size(13)
                        .font(cosmic::iced::Font::MONOSPACE)
                        .into(),
                ])
                .spacing(8)
                .into()
            })
            .collect();
        let body: Element<'_, Message> = if lines.is_empty() {
            widget::text("(no log entries at this level)")
                .class(theme::text_color(theme::APP_MUTED))
                .into()
        } else {
            widget::scrollable(widget::column(lines).spacing(2).width(Length::Fill))
                .id(WidgetId::new(SCROLL_ID))
                .on_scroll(|viewport| Message::Scrolled(super::viewport_at_bottom(viewport)))
                .height(Length::Fill)
                .width(Length::Fill)
                .into()
        };
        widget::column(vec![
            widget::row(head)
                .spacing(6)
                .align_y(cosmic::iced::Alignment::Center)
                .into(),
            widget::container(body)
                .class(theme::panel(theme::BG))
                .padding(8)
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
            widget::row(vec![
                widget::text("(risky)")
                    .size(13)
                    .font(cosmic::iced::Font::MONOSPACE)
                    .class(theme::text_color(theme::MINT))
                    .into(),
                widget::text_input("monitor — try: help", self.monitor_text.as_str())
                    .on_input(Message::MonitorChanged)
                    .on_submit(|_| Message::MonitorSubmit)
                    .width(Length::Fill)
                    .into(),
            ])
            .spacing(8)
            .align_y(cosmic::iced::Alignment::Center)
            .into(),
        ])
        .spacing(8)
        .padding(12)
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_positions_show_the_right_levels() {
        assert!(LevelFilter::All.shows(Level::Debug));
        assert!(!LevelFilter::InfoPlus.shows(Level::Debug));
        assert!(LevelFilter::InfoPlus.shows(Level::Info));
        assert!(LevelFilter::InfoPlus.shows(Level::Error));
        assert!(!LevelFilter::WarnPlus.shows(Level::Info));
        assert!(LevelFilter::WarnPlus.shows(Level::Warn));
        assert!(LevelFilter::WarnPlus.shows(Level::Error));
    }

    #[test]
    fn push_caps_and_clear_empties() {
        let mut pane = LogPane::new();
        for i in 0..(LOG_CAP + 25) {
            pane.info(format!("line {i}"));
        }
        assert_eq!(pane.entries().len(), LOG_CAP);
        assert_eq!(
            pane.entries()[0].text,
            format!("line {}", 25),
            "oldest entries drop first"
        );
        let _ = pane.update(Message::Clear);
        assert!(pane.entries().is_empty());
        let _ = pane.update(Message::SetFilter(LevelFilter::WarnPlus));
        assert_eq!(pane.filter(), LevelFilter::WarnPlus);
    }

    #[test]
    fn save_hands_all_entries_to_the_shell() {
        let mut pane = LogPane::new();
        pane.info("loaded");
        pane.warn("careful");
        // The filter does not narrow the saved log.
        let _ = pane.update(Message::SetFilter(LevelFilter::WarnPlus));
        assert_eq!(
            pane.update(Message::Save),
            Some(Action::Save("info loaded\nwarn careful\n".to_string()))
        );
    }

    #[test]
    fn scroll_pin_follows_the_user() {
        let mut pane = LogPane::new();
        assert!(pane.pinned_to_bottom(), "starts pinned to the tail");
        let _ = pane.update(Message::Scrolled(false));
        assert!(!pane.pinned_to_bottom(), "scrolling up unpins");
        let _ = pane.update(Message::Scrolled(true));
        assert!(pane.pinned_to_bottom(), "scrolling back repins");
        let _ = pane.update(Message::Scrolled(false));
        let _ = pane.update(Message::Clear);
        assert!(pane.pinned_to_bottom(), "clear repins");
    }

    #[test]
    fn monitor_submit_emits_action_and_clears_draft() {
        let mut pane = LogPane::new();
        assert_eq!(pane.update(Message::MonitorSubmit), None);
        let _ = pane.update(Message::MonitorChanged("  info registers ".to_string()));
        assert_eq!(
            pane.update(Message::MonitorSubmit),
            Some(Action::Monitor("info registers".to_string()))
        );
        assert_eq!(pane.update(Message::MonitorSubmit), None);
    }
}
