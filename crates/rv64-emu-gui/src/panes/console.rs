//! Console pane: the guest virtio-console terminal (stage 7).
//!
//! Thin alias over the shared [`super::terminal::TerminalPane`]
//! (see there for the implementation; the Serial pane is the
//! same widget with UART labels). A guest with a
//! virtio-console driver (Linux `CONFIG_VIRTIO_CONSOLE`)
//! exposes it as hvc0; a guest without one enumerates the
//! device and ignores it, and this pane simply stays empty —
//! typed input queues in the device (bounded) for whenever a
//! driver reads it.

pub use super::terminal::{Action, Message};

/// Scrollable id, so the shell can snap to the bottom on output.
pub const SCROLL_ID: &str = "console-scroll";

pub type ConsolePane = super::terminal::TerminalPane;
