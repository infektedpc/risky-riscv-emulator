//! Console pane: the guest virtio-console terminal (stage 7).
//!
//! The Serial pane's sibling for the virtio-console device
//! (slot 6, device 3): own scrollback, own input line, Clear
//! and Save, on-screen keys. A guest with a virtio-console
//! driver (Linux `CONFIG_VIRTIO_CONSOLE`) exposes it as hvc0;
//! a guest without one enumerates the device and ignores it,
//! and this pane simply stays empty — typed input queues in
//! the device (bounded) for whenever a driver reads it.
//! Input bytes return to the shell as [`Action::SendBytes`];
//! the shell forwards them to the emulator thread.

use cosmic::iced::Length;
use cosmic::widget::{self, Id as WidgetId};
use cosmic::Element;

use crate::theme;

/// Scrollable id, so the shell can snap to the bottom on output.
pub const SCROLL_ID: &str = "console-scroll";
/// Retained-output bound, in bytes — the same bound and
/// rationale as the Serial pane (see
/// `super::serial::TERMINAL_CAP_BYTES`): the full boot and
/// session output is retained and scrollable, trimming is
/// chunked so appends stay amortized O(1), and only a
/// guest flooding forever ever reaches the bound.
const TERMINAL_CAP_BYTES: usize = super::serial::TERMINAL_CAP_BYTES;

#[derive(Debug, Clone)]
pub enum Message {
    InputChanged(String),
    Submit,
    /// Send one terminal byte (on-screen Enter / Esc / Tab).
    SendByte(u8),
    /// Send an ANSI arrow-key escape sequence (on-screen arrows).
    SendArrow(&'static str),
    Clear,
    /// Save the terminal contents to a file (the shell owns
    /// the save dialog).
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
    /// Forward these bytes to the guest virtio-console.
    SendBytes(Vec<u8>),
    /// Write this text to a file the user picks.
    Save(String),
}

#[derive(Debug)]
pub struct ConsolePane {
    terminal: String,
    input: String,
    /// Follow-the-tail state, as in the Serial pane: true
    /// while the view sits at the bottom, so the shell
    /// snaps it down on new output.
    pinned_to_bottom: bool,
}

impl Default for ConsolePane {
    fn default() -> Self {
        Self {
            terminal: String::new(),
            input: String::new(),
            pinned_to_bottom: true,
        }
    }
}

impl ConsolePane {
    pub fn new() -> Self {
        Self::default()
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
        // Chunked trim, as in the Serial pane: only once a
        // slack chunk past the cap has accumulated, then
        // cut back to the cap, so appends stay amortized
        // O(1) once at the bound.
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
    /// like the Serial pane).
    pub fn clear_output(&mut self) {
        self.terminal.clear();
        self.pinned_to_bottom = true;
    }

    /// Replace the terminal with a checkpoint's restored
    /// console history (stage 7): output from the abandoned
    /// timeline must not linger above the rewound guest.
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

    pub fn view(&self) -> Element<'_, Message> {
        // Borrowed, not cloned, as in the Serial pane: the
        // retained output can be megabytes.
        let terminal_text: &str = if self.terminal.is_empty() {
            "(no output yet — the guest needs a virtio-console driver; \
             Linux exposes this as hvc0 with CONFIG_VIRTIO_CONSOLE)"
        } else {
            &self.terminal
        };
        let head = widget::row(vec![
            widget::text("Console").size(15).into(),
            widget::text("virtio-console · hvc0 · typeable")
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
        widget::column(vec![
            head.into(),
            widget::container(terminal_view)
                .class(theme::panel(theme::BG))
                .padding(8)
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
            input_row.into(),
            widget::text(
                "System mode: input goes to the guest virtio-console (hvc0). \
                 The default bootargs include console=hvc0; a saved machine \
                 with older bootargs may need it added (Hardware → Boot).",
            )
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
    fn output_appends_caps_and_replaces() {
        let mut pane = ConsolePane::new();
        assert!(pane.push_output(b"hvc0: "));
        assert!(pane.push_output(b"hello\n"));
        assert_eq!(pane.terminal(), "hvc0: hello\n");
        assert!(!pane.push_output(b""), "empty output does not grow");
        // A flood past the cap plus its trim slack keeps
        // only the tail.
        let flood = "x".repeat(TERMINAL_CAP_BYTES + TERMINAL_CAP_BYTES / 4 + 500);
        pane.push_output(flood.as_bytes());
        assert!(pane.terminal().len() <= TERMINAL_CAP_BYTES);
        // Checkpoint restore replaces, never appends.
        pane.replace_output(b"restored\n");
        assert_eq!(pane.terminal(), "restored\n");
    }

    #[test]
    fn large_output_is_retained_in_full_and_saved_whole() {
        // Same regression as the Serial pane: the old
        // 8,000-char tail cap lost the start of the boot
        // log. Boot-sized output survives whole and Save
        // writes it all.
        let mut pane = ConsolePane::new();
        let mut expected = String::new();
        for i in 0..5000 {
            let line = format!("[{i:>8}.000000] boot line {i} padding padding\n");
            expected.push_str(&line);
            pane.push_output(line.as_bytes());
        }
        assert!(expected.len() > 200_000, "test output is boot-sized");
        assert_eq!(pane.terminal(), expected);
        assert_eq!(
            pane.update(Message::Save),
            Some(Action::Save(expected)),
            "Save writes the full retained output, not a tail"
        );
    }

    #[test]
    fn scroll_pin_follows_the_user() {
        let mut pane = ConsolePane::new();
        assert!(pane.pinned_to_bottom(), "starts pinned to the tail");
        pane.update(Message::Scrolled(false));
        assert!(!pane.pinned_to_bottom(), "scrolling up unpins");
        pane.update(Message::Scrolled(true));
        assert!(pane.pinned_to_bottom(), "scrolling back repins");
        pane.update(Message::Scrolled(false));
        pane.clear();
        assert!(pane.pinned_to_bottom(), "full clear repins");
    }

    #[test]
    fn submit_keys_clear_and_save() {
        let mut pane = ConsolePane::new();
        assert_eq!(pane.update(Message::Submit), None);
        pane.update(Message::InputChanged("root".to_string()));
        assert_eq!(
            pane.update(Message::Submit),
            Some(Action::SendBytes(b"root\n".to_vec()))
        );
        assert_eq!(pane.input(), "");
        assert_eq!(
            pane.update(Message::SendByte(0x1b)),
            Some(Action::SendBytes(vec![0x1b]))
        );
        pane.push_output(b"out\n");
        assert_eq!(
            pane.update(Message::Save),
            Some(Action::Save("out\n".to_string()))
        );
        pane.update(Message::InputChanged("half".to_string()));
        pane.update(Message::Clear);
        assert_eq!(pane.terminal(), "");
        assert_eq!(pane.input(), "half", "Clear keeps the input line");
        pane.clear();
        assert_eq!(pane.input(), "", "full clear wipes input too");
    }
}
