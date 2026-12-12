//! Serial / UART pane: the guest UART terminal.
//!
//! Moved from the old single-window shell (step 3) unchanged in
//! behavior: output text with a capped tail, a typeable input
//! line, and on-screen keys (Enter / Esc / Tab / arrows) for
//! guests that read single bytes. Input bytes are returned to
//! the shell as [`Action::SendBytes`]; the shell forwards them
//! to the emulator thread.

use cosmic::iced::Length;
use cosmic::widget::{self, Id as WidgetId};
use cosmic::Element;

use crate::theme;

/// Scrollable id, so the shell can snap to the bottom on output.
pub const SCROLL_ID: &str = "serial-scroll";
/// Keep only the tail of the terminal so the text widget stays cheap.
const TERMINAL_CAP_CHARS: usize = 8000;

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
}

/// What the shell must do on the pane's behalf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Forward these bytes to the guest UART.
    SendBytes(Vec<u8>),
    /// Write this text to a file the user picks.
    Save(String),
}

#[derive(Debug, Default)]
pub struct SerialPane {
    terminal: String,
    input: String,
}

impl SerialPane {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append guest output. Returns true when the terminal grew
    /// (the shell snaps the scroll view to the bottom).
    pub fn push_output(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let text = String::from_utf8_lossy(bytes);
        self.terminal.push_str(&text);
        if self.terminal.len() > TERMINAL_CAP_CHARS {
            let cut = self.terminal.len() - TERMINAL_CAP_CHARS;
            // Cut on a char boundary at or after `cut`.
            let cut = (cut..self.terminal.len())
                .find(|&i| self.terminal.is_char_boundary(i))
                .unwrap_or(self.terminal.len());
            self.terminal = self.terminal[cut..].to_string();
        }
        true
    }

    /// Wipe output only (a fresh load; the input line survives,
    /// as it did in the old shell).
    pub fn clear_output(&mut self) {
        self.terminal.clear();
    }

    /// Replace the terminal with a checkpoint's restored
    /// UART history (stage 5): output from the abandoned
    /// timeline must not linger above the rewound guest.
    pub fn replace_output(&mut self, bytes: &[u8]) {
        self.terminal.clear();
        self.push_output(bytes);
    }

    /// Wipe output and input (Stop, machine switch).
    pub fn clear(&mut self) {
        self.terminal.clear();
        self.input.clear();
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
                None
            }
            Message::Save => Some(Action::Save(self.terminal.clone())),
        }
    }

    /// `user_mode` selects the hint line: user-mode stdin is not
    /// wired (the syscall bridge reads host stdin), system-mode
    /// input goes to the guest UART.
    pub fn view(&self, user_mode: bool) -> Element<'_, Message> {
        let terminal_text = if self.terminal.is_empty() {
            "(no output yet)".to_string()
        } else {
            self.terminal.clone()
        };
        let head = widget::row(vec![
            widget::text("Serial / UART0").size(15).into(),
            widget::text("16550 · typeable")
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
                .id(WidgetId::new(SCROLL_ID))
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
            "User mode: guest stdin is not wired (bridge reads host stdin); input is dropped."
        } else {
            "System mode: input goes to the guest UART."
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
        let mut pane = SerialPane::new();
        assert!(pane.push_output(b"hello "));
        assert!(pane.push_output(b"world"));
        assert_eq!(pane.terminal(), "hello world");
        assert!(!pane.push_output(b""), "empty output does not grow");
        // A flood keeps only the tail, on a char boundary.
        let flood = "x".repeat(TERMINAL_CAP_CHARS + 500);
        pane.push_output(flood.as_bytes());
        assert!(pane.terminal().len() <= TERMINAL_CAP_CHARS);
        assert!(pane.terminal().ends_with("xxx"));
    }

    #[test]
    fn submit_sends_line_and_clears_input() {
        let mut pane = SerialPane::new();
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
        let mut pane = SerialPane::new();
        pane.push_output(b"boot log\n");
        assert_eq!(
            pane.update(Message::Save),
            Some(Action::Save("boot log\n".to_string()))
        );
    }

    #[test]
    fn clear_wipes_terminal_only() {
        let mut pane = SerialPane::new();
        pane.push_output(b"output");
        pane.update(Message::InputChanged("half typed".to_string()));
        pane.update(Message::Clear);
        assert_eq!(pane.terminal(), "");
        assert_eq!(pane.input(), "half typed", "Clear keeps the input line");
        pane.clear();
        assert_eq!(pane.input(), "", "full clear wipes input too");
    }
}
