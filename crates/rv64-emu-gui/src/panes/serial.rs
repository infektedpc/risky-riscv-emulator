//! Serial / UART pane: the guest UART terminal.
//!
//! Thin alias over the shared [`super::terminal::TerminalPane`]
//! (see there for the implementation; the Console pane is the
//! same widget with virtio-console labels).

pub use super::terminal::{Action, Message};

/// Scrollable id, so the shell can snap to the bottom on output.
pub const SCROLL_ID: &str = "serial-scroll";

pub type SerialPane = super::terminal::TerminalPane;
