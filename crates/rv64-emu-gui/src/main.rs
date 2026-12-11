mod app;
mod emu_thread;
mod host_ram;

fn main() -> cosmic::iced::Result {
    cosmic::app::run::<app::App>(
        cosmic::app::Settings::default().client_decorations(true),
        (),
    )
}
