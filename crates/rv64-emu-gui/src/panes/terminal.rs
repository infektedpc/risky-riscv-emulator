//! Shared terminal pane: the Serial / UART and Console
//! (virtio-console) panes are the same widget with different
//! labels, so they share this one implementation (the dedupe
//! of the former `serial.rs` / `console.rs` copies, ~725
//! lines). Each instance carries its [`TerminalConfig`]:
//! scroll id, title, subtitle, empty-output text, and hint
//! lines. The full retained output (see
//! [`TERMINAL_CAP_BYTES`]), a typeable input line, and
//! on-screen keys (Enter / Esc / Tab / arrows) for guests
//! that read single bytes. Input bytes are returned to the
//! shell as [`Action::SendBytes`]; the shell forwards them
//! to the emulator thread (UART or virtio-console). New
//! output follows the tail only while the view is pinned to
//! the bottom, so scrolling up to read is never yanked away.

use cosmic::iced::Length;
use cosmic::widget::{self, Id as WidgetId};
use cosmic::Element;

use crate::theme;

/// Per-instance labels for a [`TerminalPane`].
#[derive(Debug, Clone, Copy)]
pub struct TerminalConfig {
    /// Scrollable id, so the shell can snap to the bottom.
    pub scroll_id: &'static str,
    pub title: &'static str,
    pub subtitle: &'static str,
    /// Shown in place of the output while it is empty.
    pub empty_text: &'static str,
    /// Hint line in system mode.
    pub hint_system: &'static str,
    /// Hint line in user mode.
    pub hint_user: &'static str,
}

/// Retained-output bound, in bytes. The old 8,000-char tail
/// cap scrolled the start of every Linux boot log away
/// irretrievably (a boot log is tens of KB); the maintainer asked for
/// the full output. 4 MiB retains any realistic boot plus a
/// long interactive session (~50k lines) with room to
/// spare, while still bounding memory and text-widget
/// layout if a guest floods the UART forever. Trimming is
/// chunked (see `push_output`) so appends stay amortized
/// O(1) even once the bound is reached.
pub(crate) const TERMINAL_CAP_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub enum Message {
    InputChanged(String),
    Submit,
    /// Send one terminal byte (on-screen Enter / Esc / Tab).
    SendByte(u8),
    /// Send an ANSI arrow-key escape sequence (on-screen arrows).
    SendArrow(&'static str),
    Clear,
    /// Save the terminal contents to a file (stage 7 leftover:
    /// the shell owns the save dialog).
    Save,
    /// The scroll view moved; the bool is whether it is now
    /// at the bottom (see `super::viewport_at_bottom`).
    /// Drives follow-the-tail: new output snaps the view
    /// down only while pinned.
    Scrolled(bool),
}

/// What the shell must do on the pane's behalf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Forward these bytes to the guest (UART / virtio-console).
    SendBytes(Vec<u8>),
    /// Write this text to a file the user picks.
    Save(String),
}

#[derive(Debug)]
pub struct TerminalPane {
    config: TerminalConfig,
    terminal: String,
    input: String,
    /// Follow-the-tail state: true while the view sits at
    /// the bottom, so the shell snaps it down on new
    /// output. Scrolling up unpins; scrolling back to the
    /// bottom (or clearing) repins.
    pinned_to_bottom: bool,
}

impl TerminalPane {
    pub fn new(config: TerminalConfig) -> Self {
        Self {
            config,
            terminal: String::new(),
            input: String::new(),
            pinned_to_bottom: true,
        }
    }

    /// The Serial / UART pane (16550 at 0x10000000).
    pub fn serial() -> Self {
        Self::new(TerminalConfig {
            scroll_id: "serial-scroll",
            title: "Serial / UART0",
            subtitle: "16550 · typeable",
            empty_text: "(no output yet)",
            hint_system: "System mode: input goes to the guest UART.",
            hint_user:
                "User mode: guest stdin is not wired (bridge reads host stdin); input is dropped.",
        })
    }

    /// The Console pane (virtio-console, Linux hvc0).
    pub fn console() -> Self {
        Self::new(TerminalConfig {
            scroll_id: "console-scroll",
            title: "Console",
            subtitle: "virtio-console · hvc0 · typeable",
            empty_text: "(no output yet — the guest needs a virtio-console driver; \
                         Linux exposes this as hvc0 with CONFIG_VIRTIO_CONSOLE)",
            hint_system: "System mode: input goes to the guest virtio-console (hvc0). \
                          The default bootargs include console=hvc0; a saved machine \
                          with older bootargs may need it added (Hardware → Boot).",
            hint_user: "System mode: input goes to the guest virtio-console (hvc0). \
                        The default bootargs include console=hvc0; a saved machine \
                        with older bootargs may need it added (Hardware → Boot).",
        })
    }

    /// Append guest output. Returns true when the terminal
    /// grew (the shell snaps the scroll view to the bottom,
    /// if the pane is pinned there).
    pub fn push_output(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let text = String::from_utf8_lossy(bytes);
        self.terminal.push_str(&text);
        // Trim only once a slack chunk past the cap has
        // accumulated, then cut back to the cap: trimming
        // on every append once at the cap would memmove
        // the whole retained tail per batch.
        if self.terminal.len() > TERMINAL_CAP_BYTES + TERMINAL_CAP_BYTES / 4 {
            let cut = self.terminal.len() - TERMINAL_CAP_BYTES;
            // Cut on a char boundary at or after `cut`.
            let cut = (cut..self.terminal.len())
                .find(|&i| self.terminal.is_char_boundary(i))
                .unwrap_or(self.terminal.len());
            self.terminal.replace_range(..cut, "");
        }
        true
    }

    /// Whether new output should snap the view to the
    /// bottom (the user has not scrolled up to read).
    pub fn pinned_to_bottom(&self) -> bool {
        self.pinned_to_bottom
    }

    /// Wipe output only (a fresh load; the input line survives,
    /// as it did in the old shell).
    pub fn clear_output(&mut self) {
        self.terminal.clear();
        self.pinned_to_bottom = true;
    }

    /// Replace the terminal with a checkpoint's restored
    /// history: output from the abandoned timeline must not
    /// linger above the rewound guest.
    pub fn replace_output(&mut self, bytes: &[u8]) {
        self.terminal.clear();
        self.pinned_to_bottom = true;
        self.push_output(bytes);
    }

    /// Wipe output and input (Stop, machine switch).
    pub fn clear(&mut self) {
        self.terminal.clear();
        self.input.clear();
        self.pinned_to_bottom = true;
    }

    #[cfg(test)]
    pub fn terminal(&self) -> &str {
        &self.terminal
    }

    #[cfg(test)]
    pub fn input(&self) -> &str {
        &self.input
    }

    pub fn update(&mut self, message: Message) -> Option<Action> {
        match message {
            Message::InputChanged(v) => {
                self.input = v;
                None
            }
            Message::Submit => {
                if self.input.is_empty() {
                    None
                } else {
                    let mut bytes = std::mem::take(&mut self.input).into_bytes();
                    bytes.push(b'\n');
                    Some(Action::SendBytes(bytes))
                }
            }
            Message::SendByte(b) => Some(Action::SendBytes(vec![b])),
            Message::SendArrow(seq) => Some(Action::SendBytes(seq.as_bytes().to_vec())),
            Message::Clear => {
                self.terminal.clear();
                self.pinned_to_bottom = true;
                None
            }
            // The full retained output, not a tail: the
            // retention bound is TERMINAL_CAP_BYTES.
            Message::Save => Some(Action::Save(self.terminal.clone())),
            Message::Scrolled(at_bottom) => {
                self.pinned_to_bottom = at_bottom;
                None
            }
        }
    }

    /// `user_mode` selects the hint line from the config.
    pub fn view(&self, user_mode: bool) -> Element<'_, Message> {
        // Borrowed, not cloned: with the full output
        // retained this string can be megabytes, and view
        // runs on every redraw while output streams.
        let terminal_text: &str = if self.terminal.is_empty() {
            self.config.empty_text
        } else {
            &self.terminal
        };
        let head = widget::row(vec![
            widget::text(self.config.title).size(15).into(),
            widget::text(self.config.subtitle)
                .size(12)
                .class(theme::text_color(theme::APP_MUTED))
                .into(),
            widget::space::horizontal().into(),
            widget::button::text("Save").on_press(Message::Save).into(),
            widget::button::text("Clear")
                .on_press(Message::Clear)
                .into(),
        ])
        .spacing(8)
        .align_y(cosmic::iced::Alignment::Center);
        let terminal_view =
            widget::scrollable(widget::text(terminal_text).font(cosmic::iced::Font::MONOSPACE))
                .id(WidgetId::new(self.config.scroll_id))
                .on_scroll(|viewport| Message::Scrolled(super::viewport_at_bottom(viewport)))
                .height(Length::Fill)
                .width(Length::Fill);
        let input_row = widget::row(vec![
            widget::text_input("type here, Enter to send", self.input.as_str())
                .on_input(Message::InputChanged)
                .on_submit(|_| Message::Submit)
                .width(Length::Fill)
                .into(),
            widget::button::text("Send")
                .on_press(Message::Submit)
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
        let hint = if user_mode {
            self.config.hint_user
        } else {
            self.config.hint_system
        };
        widget::column(vec![
            head.into(),
            widget::container(terminal_view)
                .class(theme::panel(theme::BG))
                .padding(8)
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
            input_row.into(),
            widget::text(hint)
                .size(12)
                .class(theme::text_color(theme::APP_MUTED))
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
    fn output_appends_and_caps_to_tail() {
        let mut pane = TerminalPane::serial();
        assert!(pane.push_output(b"hello "));
        assert!(pane.push_output(b"world"));
        assert_eq!(pane.terminal(), "hello world");
        assert!(!pane.push_output(b""), "empty output does not grow");
        // A flood past the cap plus its trim slack keeps
        // only the tail, on a char boundary.
        let flood = "x".repeat(TERMINAL_CAP_BYTES + TERMINAL_CAP_BYTES / 4 + 500);
        pane.push_output(flood.as_bytes());
        assert!(pane.terminal().len() <= TERMINAL_CAP_BYTES);
        assert!(pane.terminal().ends_with("xxx"));
        assert!(
            !pane.terminal().contains("hello"),
            "the head is trimmed once past the bound"
        );
    }

    #[test]
    fn replace_output_restores_checkpoint_history() {
        // Checkpoint restore replaces, never appends (both
        // panes; the console copy of this test lived in
        // console.rs before the dedupe).
        let mut pane = TerminalPane::console();
        pane.push_output(b"abandoned timeline\n");
        pane.replace_output(b"restored\n");
        assert_eq!(pane.terminal(), "restored\n");
    }

    #[test]
    fn large_output_is_retained_in_full_and_saved_whole() {
        // Regression: the old 8,000-char tail cap scrolled
        // the start of a Linux boot log away. A boot-sized
        // output (200k, streamed in batches like the
        // emulator thread delivers it) must survive whole,
        // first line included, and Save must write it all.
        let mut pane = TerminalPane::serial();
        let mut expected = String::new();
        for i in 0..5000 {
            let line = format!("[{i:>8}.000000] boot line {i} padding padding\n");
            expected.push_str(&line);
            pane.push_output(line.as_bytes());
        }
        assert!(expected.len() > 200_000, "test output is boot-sized");
        assert_eq!(pane.terminal(), expected);
        assert!(pane.terminal().starts_with("[       0.000000]"));
        assert_eq!(
            pane.update(Message::Save),
            Some(Action::Save(expected)),
            "Save writes the full retained output, not a tail"
        );
    }

    #[test]
    fn scroll_pin_follows_the_user() {
        let mut pane = TerminalPane::serial();
        assert!(pane.pinned_to_bottom(), "starts pinned to the tail");
        pane.update(Message::Scrolled(false));
        assert!(!pane.pinned_to_bottom(), "scrolling up unpins");
        pane.update(Message::Scrolled(true));
        assert!(pane.pinned_to_bottom(), "scrolling back repins");
        pane.update(Message::Scrolled(false));
        pane.update(Message::Clear);
        assert!(pane.pinned_to_bottom(), "clear repins");
        pane.update(Message::Scrolled(false));
        pane.clear_output();
        assert!(pane.pinned_to_bottom(), "fresh load repins");
    }

    #[test]
    fn submit_sends_line_and_clears_input() {
        let mut pane = TerminalPane::serial();
        assert_eq!(
            pane.update(Message::Submit),
            None,
            "empty submit is a no-op"
        );
        pane.update(Message::InputChanged("help".to_string()));
        assert_eq!(
            pane.update(Message::Submit),
            Some(Action::SendBytes(b"help\n".to_vec()))
        );
        assert_eq!(pane.input(), "", "input clears after submit");
        assert_eq!(
            pane.update(Message::SendByte(b'\r')),
            Some(Action::SendBytes(vec![b'\r']))
        );
        assert_eq!(
            pane.update(Message::SendArrow("\x1b[A")),
            Some(Action::SendBytes(b"\x1b[A".to_vec()))
        );
    }

    #[test]
    fn save_hands_the_terminal_text_to_the_shell() {
        let mut pane = TerminalPane::serial();
        pane.push_output(b"boot log\n");
        assert_eq!(
            pane.update(Message::Save),
            Some(Action::Save("boot log\n".to_string()))
        );
    }

    #[test]
    fn clear_wipes_terminal_only() {
        let mut pane = TerminalPane::serial();
        pane.push_output(b"output");
        pane.update(Message::InputChanged("half typed".to_string()));
        pane.update(Message::Clear);
        assert_eq!(pane.terminal(), "");
        assert_eq!(pane.input(), "half typed", "Clear keeps the input line");
        pane.clear();
        assert_eq!(pane.input(), "", "full clear wipes input too");
    }
}
