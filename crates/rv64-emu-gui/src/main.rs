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

fn main() -> cosmic::iced::Result {
    cosmic::app::run::<app::App>(
        cosmic::app::Settings::default().client_decorations(true),
        (),
    )
}
