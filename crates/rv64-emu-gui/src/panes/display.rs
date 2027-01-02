//! Display pane: the guest framebuffer / virtio-gpu scanout.
//!
//! Moved from the old shell (step 4) unchanged in behavior:
//! click/drag is touch + relative mouse through virtio-input,
//! and host keyboard forwarding is armable (arming is a
//! deliberate click, so typing in text fields never leaks keys
//! into the guest). The same view renders in the Display tab
//! and in the detached display window (stage 2): one pane,
//! two possible homes, never both at once. The shell owns
//! detach/dock; this pane has no window controls of its own.
//!
//! Input events are returned to the shell as actions; the
//! shell owns the emulator channel and the window itself.
//! Stage 7 leftovers: Screenshot (the frame saved as a PPM
//! image — hand-rolled, no image crate) and Fullscreen (the
//! shell toggles the window mode of whichever window hosts
//! this pane).

use cosmic::iced::widget::image::Handle as ImageHandle;
use cosmic::iced::{keyboard, Length, Point};
use cosmic::widget;
use cosmic::Element;

use crate::emu_thread::{EmuMode, Frame, FrameSource};
use crate::theme;

#[derive(Debug, Clone)]
pub enum Message {
    Pressed,
    Released,
    Moved(Point),
    ToggleKeyboard,
    /// Send Ctrl+Alt+Del to the guest via virtio-input.
    SendCtrlAltDel,
    /// Save the current frame as an image file.
    Screenshot,
    /// Toggle fullscreen on the hosting window.
    ToggleFullscreen,
}

/// What the shell must do on the pane's behalf.
#[derive(Debug, Clone)]
pub enum Action {
    /// Forward virtio-input events to the guest, in order.
    InputEvents(Vec<rv_devices::InputEvent>),
    /// Keyboard forwarding was armed/disarmed (for the note/log).
    KeyboardArmed(bool),
    /// Write these PPM image bytes to a file the user picks.
    SaveScreenshot(Vec<u8>),
    /// Screenshot asked with no frame to save (the shell
    /// notes it; never a blank fake image).
    ScreenshotUnavailable,
    /// Toggle fullscreen on the window hosting this pane.
    ToggleFullscreen,
}

/// Encode an RGBA frame as a binary PPM (P6): header plus
/// RGB bytes, alpha dropped. PPM because it needs no image
/// crate and every viewer opens it.
pub fn encode_ppm(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    out.reserve(width as usize * height as usize * 3);
    let (pixels, _) = rgba.as_chunks::<4>();
    for px in pixels {
        out.extend_from_slice(&px[..3]);
    }
    out
}

#[derive(Debug, Default)]
pub struct DisplayPane {
    /// (width, height, image handle, raw RGBA for screenshots,
    /// source for the honest header label).
    frame: Option<(u32, u32, ImageHandle, Vec<u8>, FrameSource)>,
    pressed: bool,
    last_point: Option<Point>,
    keyboard_armed: bool,
}

impl DisplayPane {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_frame(&mut self, frame: Frame) {
        let Frame {
            width,
            height,
            rgba,
            source,
        } = frame;
        // An unchanged frame keeps its handle: minting a fresh
        // one per arrival re-uploads the texture and flashes
        // the panel background between uploads (on-box report,
        // 2026-12-16, undrawn guest flashing black/grey).
        if let Some((w, h, _, held, held_source)) = &self.frame {
            if *w == width && *h == height && *held == rgba && *held_source == source {
                return;
            }
        }
        let handle = ImageHandle::from_rgba(width, height, rgba.clone());
        self.frame = Some((width, height, handle, rgba, source));
    }

    /// Header label: what is actually being shown. A
    /// framebuffer-fallback frame is not a gpu scanout, and a
    /// scanout the guest never presented to says so instead
    /// of passing a silent black off as a drawn screen.
    pub fn status_label(&self) -> String {
        match &self.frame {
            Some((w, h, _, _, FrameSource::GpuScanout { presented: true })) => {
                format!("virtio-gpu · {w}×{h} · scanout live")
            }
            Some((w, h, _, _, FrameSource::GpuScanout { presented: false })) => {
                format!("virtio-gpu · {w}×{h} · scanout live · waiting for guest frame")
            }
            Some((w, h, _, _, FrameSource::Framebuffer)) => {
                format!("framebuffer · {w}×{h} · no gpu scanout")
            }
            None => "virtio-gpu · no scanout".to_string(),
        }
    }

    /// Drop the frame and any in-progress press (Stop, load,
    /// machine switch). The window itself stays as it is.
    pub fn clear(&mut self) {
        self.frame = None;
        self.pressed = false;
        self.last_point = None;
    }

    #[cfg(test)]
    pub fn has_frame(&self) -> bool {
        self.frame.is_some()
    }

    pub fn keyboard_armed(&self) -> bool {
        self.keyboard_armed
    }

    pub fn disarm_keyboard(&mut self) {
        self.keyboard_armed = false;
        self.pressed = false;
        self.last_point = None;
    }

    pub fn update(&mut self, message: Message) -> Option<Action> {
        match message {
            Message::Pressed => {
                self.pressed = true;
                // Clicking the display arms the keyboard, as
                // before: focus follows the click.
                self.keyboard_armed = true;
                Some(Action::InputEvents(vec![
                    rv_devices::InputEvent::touch(true),
                    rv_devices::InputEvent::syn(),
                ]))
            }
            Message::Released => {
                self.pressed = false;
                Some(Action::InputEvents(vec![
                    rv_devices::InputEvent::touch(false),
                    rv_devices::InputEvent::syn(),
                ]))
            }
            Message::Moved(point) => {
                let mut events = Vec::new();
                if self.pressed {
                    if let Some(last) = self.last_point {
                        let dx = (point.x - last.x) as i32;
                        let dy = (point.y - last.y) as i32;
                        if dx != 0 {
                            events.push(rv_devices::InputEvent::rel_x(dx));
                        }
                        if dy != 0 {
                            events.push(rv_devices::InputEvent::rel_y(dy));
                        }
                        if dx != 0 || dy != 0 {
                            events.push(rv_devices::InputEvent::syn());
                        }
                    }
                }
                self.last_point = Some(point);
                if events.is_empty() {
                    None
                } else {
                    Some(Action::InputEvents(events))
                }
            }
            Message::ToggleKeyboard => {
                self.keyboard_armed = !self.keyboard_armed;
                Some(Action::KeyboardArmed(self.keyboard_armed))
            }
            Message::SendCtrlAltDel => {
                // evdev: KEY_LEFTCTRL 29, KEY_LEFTALT 56,
                // KEY_DELETE 111. Press in order, release in
                // reverse, one sync at the end.
                let mut events = Vec::new();
                for code in [29u16, 56, 111] {
                    events.push(rv_devices::InputEvent::key(code, true));
                }
                for code in [111u16, 56, 29] {
                    events.push(rv_devices::InputEvent::key(code, false));
                }
                events.push(rv_devices::InputEvent::syn());
                Some(Action::InputEvents(events))
            }
            Message::Screenshot => match &self.frame {
                Some((w, h, _, rgba, _)) => Some(Action::SaveScreenshot(encode_ppm(*w, *h, rgba))),
                None => Some(Action::ScreenshotUnavailable),
            },
            Message::ToggleFullscreen => Some(Action::ToggleFullscreen),
        }
    }

    /// Map a host key to a Linux input key code (evdev) for
    /// virtio-input. Returns None for keys with no mapping.
    pub fn key_code(key: &keyboard::Key) -> Option<u16> {
        match key {
            keyboard::Key::Named(named) => match named {
                keyboard::key::Named::Enter => Some(28),
                keyboard::key::Named::Escape => Some(1),
                keyboard::key::Named::Tab => Some(15),
                keyboard::key::Named::Backspace => Some(14),
                keyboard::key::Named::ArrowUp => Some(103),
                keyboard::key::Named::ArrowDown => Some(108),
                keyboard::key::Named::ArrowLeft => Some(105),
                keyboard::key::Named::ArrowRight => Some(106),
                _ => None,
            },
            keyboard::Key::Character(c) => {
                let ch = c.chars().next()?;
                let code = match ch {
                    'a'..='z' => [
                        30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31,
                        20, 22, 47, 17, 45, 21, 44,
                    ][(ch as u8 - b'a') as usize],
                    '0'..='9' => [11, 2, 3, 4, 5, 6, 7, 8, 9, 10][(ch as u8 - b'0') as usize],
                    ' ' => 57,
                    _ => return None,
                };
                Some(code)
            }
            keyboard::Key::Unidentified => None,
        }
    }

    /// The pane view, shared by the Display tab and the
    /// detached display window. `loaded_mode` picks the
    /// no-frame placeholder; `fullscreen` labels the
    /// fullscreen toggle (the shell owns the window state).
    pub fn view(&self, loaded_mode: Option<EmuMode>, fullscreen: bool) -> Element<'_, Message> {
        let head = widget::row(vec![
            widget::text("Display").size(15).into(),
            widget::text(self.status_label())
                .size(12)
                .class(theme::text_color(theme::APP_MUTED))
                .into(),
            widget::space::horizontal().into(),
            widget::button::text("Screenshot")
                .on_press(Message::Screenshot)
                .into(),
            widget::button::text(if fullscreen {
                "Exit fullscreen"
            } else {
                "Fullscreen"
            })
            .on_press(Message::ToggleFullscreen)
            .into(),
            widget::button::text("Send Ctrl+Alt+Del")
                .on_press(Message::SendCtrlAltDel)
                .into(),
            widget::button::text(if self.keyboard_armed {
                "Keyboard → guest: ON"
            } else {
                "Keyboard → guest: OFF"
            })
            .on_press(Message::ToggleKeyboard)
            .into(),
        ])
        .spacing(8)
        .align_y(cosmic::iced::Alignment::Center);
        let content: Element<'_, Message> = match &self.frame {
            Some((_, _, handle, _, _)) => widget::mouse_area(
                widget::image(handle.clone())
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .content_fit(cosmic::iced::ContentFit::Contain),
            )
            .on_press(Message::Pressed)
            .on_release(Message::Released)
            .on_move(Message::Moved)
            .into(),
            None => widget::container(
                widget::text(match loaded_mode {
                    Some(EmuMode::User) => "No frame: user mode has no framebuffer.",
                    Some(_) => "No frame yet — load a system-mode program.",
                    None => "No frame yet — load a program first.",
                })
                .class(theme::text_color(theme::APP_MUTED)),
            )
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .into(),
        };
        widget::column(vec![
            head.into(),
            widget::container(content)
                .class(theme::panel(theme::BG))
                .width(Length::Fill)
                .height(Length::Fill)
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
    fn press_arms_keyboard_and_reports_touch() {
        let mut pane = DisplayPane::new();
        assert!(!pane.keyboard_armed());
        let action = pane.update(Message::Pressed);
        assert!(pane.keyboard_armed(), "click arms the keyboard");
        assert!(matches!(action, Some(Action::InputEvents(ref evs)) if evs.len() == 2));
        let action = pane.update(Message::Released);
        assert!(matches!(action, Some(Action::InputEvents(ref evs)) if evs.len() == 2));
    }

    #[test]
    fn drag_reports_relative_motion_only_while_pressed() {
        let mut pane = DisplayPane::new();
        // Move without press: nothing.
        assert!(pane
            .update(Message::Moved(Point::new(10.0, 10.0)))
            .is_none());
        pane.update(Message::Pressed);
        // First move after press only anchors.
        assert!(pane
            .update(Message::Moved(Point::new(10.0, 10.0)))
            .is_none());
        let action = pane.update(Message::Moved(Point::new(14.0, 7.0)));
        assert!(
            matches!(action, Some(Action::InputEvents(ref evs)) if evs.len() == 3),
            "dx + dy + syn"
        );
    }

    #[test]
    fn screenshot_encodes_ppm_and_refuses_without_frame() {
        let mut pane = DisplayPane::new();
        assert!(matches!(
            pane.update(Message::Screenshot),
            Some(Action::ScreenshotUnavailable)
        ));
        pane.set_frame(Frame {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 255, 0, 128],
            source: FrameSource::GpuScanout { presented: true },
        });
        match pane.update(Message::Screenshot) {
            Some(Action::SaveScreenshot(bytes)) => {
                assert_eq!(bytes, b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00");
            }
            other => panic!("expected screenshot bytes, got {other:?}"),
        }
        assert!(matches!(
            pane.update(Message::ToggleFullscreen),
            Some(Action::ToggleFullscreen)
        ));
    }

    #[test]
    fn identical_frame_keeps_the_same_image_handle() {
        // On-box report, 2026-12-16: Display flashing black/grey with an
        // undrawn guest. The emu thread re-sent the identical
        // black frame every 200 ms and each set_frame minted a
        // fresh image handle, so the renderer kept re-uploading
        // the texture and showing the panel background between
        // uploads. An unchanged frame must keep its handle.
        let mut pane = DisplayPane::new();
        let frame = Frame {
            width: 2,
            height: 1,
            rgba: vec![0; 8],
            source: FrameSource::GpuScanout { presented: false },
        };
        pane.set_frame(frame.clone());
        let first = format!("{:?}", pane.frame.as_ref().unwrap().2);
        pane.set_frame(frame);
        let second = format!("{:?}", pane.frame.as_ref().unwrap().2);
        assert_eq!(first, second, "unchanged frame must not replace the handle");
        // A changed frame still replaces it.
        pane.set_frame(Frame {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 0, 0, 255],
            source: FrameSource::GpuScanout { presented: true },
        });
        let third = format!("{:?}", pane.frame.as_ref().unwrap().2);
        assert_ne!(second, third, "changed frame must replace the handle");
    }

    #[test]
    fn status_label_says_what_is_actually_shown() {
        let mut pane = DisplayPane::new();
        assert_eq!(pane.status_label(), "virtio-gpu · no scanout");
        let black = |source| Frame {
            width: 1024,
            height: 768,
            rgba: vec![0; 16],
            source,
        };
        pane.set_frame(black(FrameSource::GpuScanout { presented: false }));
        assert_eq!(
            pane.status_label(),
            "virtio-gpu · 1024×768 · scanout live · waiting for guest frame"
        );
        pane.set_frame(black(FrameSource::GpuScanout { presented: true }));
        assert_eq!(pane.status_label(), "virtio-gpu · 1024×768 · scanout live");
        pane.set_frame(black(FrameSource::Framebuffer));
        assert_eq!(
            pane.status_label(),
            "framebuffer · 1024×768 · no gpu scanout"
        );
    }

    #[test]
    fn ctrl_alt_del_is_a_full_key_sequence() {
        let mut pane = DisplayPane::new();
        let action = pane.update(Message::SendCtrlAltDel);
        assert!(
            matches!(action, Some(Action::InputEvents(ref evs)) if evs.len() == 7),
            "3 down + 3 up + syn"
        );
    }
}
