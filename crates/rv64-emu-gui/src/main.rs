//! `rv64-emu-gui` — the graphical front end for the emulator.
//!
//! Module map (how the parts link together):
//!
//! * [`app`] — the libcosmic shell: title bar, toolbar, machine
//!   list, status bar, and all message routing. It owns the UI
//!   state and never runs guest code itself.
//! * [`emu_thread`] — the background emulator thread. The shell
//!   sends it commands and polls its events on a timer, so the
//!   UI stays responsive while a guest runs.
//! * [`panes`] — the self-contained views (Console, Display,
//!   Serial, Log, Debug, Hardware, Snapshots, Performance).
//!   Each pane renders its own state and returns actions to the
//!   shell for anything it cannot do itself, which is what lets
//!   a pane detach into its own window unchanged.
//! * [`machine`] — machine configs, runtime state and JSON
//!   persistence behind the left rail and Hardware pane.
//! * [`wizard`] — the New Machine stepped create flow.
//! * [`checkpoints`], [`perf`], [`debug`], [`disasm`],
//!   [`host_ram`], [`theme`] — checkpoint storage, performance
//!   sampling, debugger/disassembly helpers, host-RAM probing
//!   and the visual theme, respectively.
//!
//! Below the UI, `rv-devices` provides the system machine and
//! `rv-linux-user` the user-mode runner; both sit on the
//! `rv-core` CPU. The command-line front end (`rv-cli`) drives
//! the same crates headlessly.

mod app;
mod checkpoints;
mod debug;
mod disasm;
mod emu_thread;
mod host_ram;
mod machine;
mod panes;
mod perf;
mod theme;
mod wizard;

/// Entry point: launch the libcosmic application shell
/// with client-side decorations (the shell draws its own
/// title bar row, including the detachable pane tabs).
fn main() -> cosmic::iced::Result {
    cosmic::app::run::<app::App>(
        cosmic::app::Settings::default().client_decorations(true),
        (),
    )
}
