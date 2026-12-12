//! The Risky palette and libcosmic theming.
//!
//! Colors come from the mockup spec (`risky-gui-mockup.html`):
//! a dark blue-grey shell, teal for running/primary, amber for
//! paused/warning, red for off/destructive. The libcosmic theme
//! itself is a custom dark theme built from these accents (so
//! sliders, dropdowns, text inputs and suggested buttons all
//! speak the same language), and the shell regions that need
//! exact mockup colors — rail, toolbar, status bar, tabs,
//! machine items, the Run/Pause toggle — use custom container /
//! button styles from here.

use std::sync::Arc;

use cosmic::iced::{Background, Border, Color};
use cosmic::widget::button::Style as ButtonStyle;

/// Build an iced color from a `0xRRGGBB` literal.
pub const fn hex(rgb: u32) -> Color {
    Color::from_rgb8(
        ((rgb >> 16) & 0xff) as u8,
        ((rgb >> 8) & 0xff) as u8,
        (rgb & 0xff) as u8,
    )
}

// Shell surfaces (mockup CSS variables, dark theme).
pub const BG: Color = hex(0x0c1015);
pub const APP: Color = hex(0x12181f);
pub const PANEL: Color = hex(0x141b23);
pub const RAIL: Color = hex(0x10161e);
pub const TITLEBAR: Color = hex(0x0d1218);
pub const APP_LINE: Color = hex(0x2b3745);
/// Raised surface for the selected tab / machine (mockup --app3
/// family: a step lighter than the panel).
pub const RAISED: Color = hex(0x1c2632);

// Text.
pub const INK: Color = hex(0xe6edf3);
pub const APP_INK: Color = hex(0xdbe4ee);
pub const APP_MUTED: Color = hex(0x8fa1b3);

// Accents and state colors.
pub const TEAL: Color = hex(0x35c9a7);
pub const MINT: Color = hex(0x7fe3c8);
pub const TEAL_BG: Color = hex(0x173a31);
pub const TEAL_BORDER: Color = hex(0x1f5a4a);
pub const AMBER: Color = hex(0xe8a33d);
pub const AMBER_TEXT: Color = hex(0xf4c87e);
pub const AMBER_BG: Color = hex(0x3d2c10);
pub const AMBER_BORDER: Color = hex(0x6b4d1a);
/// Mockup `.dock-btn` resting background (hover is AMBER_BG).
pub const DOCK_BG: Color = hex(0x241b0e);
pub const RED: Color = hex(0xe0655a);
pub const BLUE: Color = hex(0x5aa9e6);
/// Sleeping state (mockup sleep blue, lightened so it reads
/// apart from the Finished blue; the label always rides
/// alongside the dot).
pub const SLEEP_BLUE: Color = hex(0xa9c8f5);

/// Text class in an exact palette color. (iced's
/// `Text::color` needs a `From<StyleFn>` impl libcosmic's
/// theme does not provide at this pin; the class route is
/// the supported one.)
pub fn text_color(c: Color) -> cosmic::theme::Text {
    cosmic::theme::Text::Color(c)
}

fn srgb(c: Color) -> cosmic::cosmic_theme::palette::Srgb {
    cosmic::cosmic_theme::palette::Srgb::new(c.r, c.g, c.b)
}

fn srgba(c: Color) -> cosmic::cosmic_theme::palette::Srgba {
    cosmic::cosmic_theme::palette::Srgba::new(c.r, c.g, c.b, c.a)
}

/// The app theme: libcosmic dark, re-accented to the mockup
/// palette. Teal is the interactive accent (the mockup's
/// primary/running color); amber warns; red destroys.
pub fn risky_theme() -> cosmic::Theme {
    let theme = cosmic::cosmic_theme::ThemeBuilder::dark()
        .bg_color(srgba(APP))
        .accent(srgb(TEAL))
        .success(srgb(TEAL))
        .warning(srgb(AMBER))
        .destructive(srgb(RED))
        .build();
    cosmic::Theme::custom(Arc::new(theme))
}

/// Flat container background in an exact palette color, square
/// and borderless (shell regions butt against each other).
pub fn flat(color: Color) -> cosmic::theme::Container<'static> {
    cosmic::theme::Container::custom(move |_theme| cosmic::iced::widget::container::Style {
        background: Some(Background::Color(color)),
        ..Default::default()
    })
}

/// Panel container: palette background with a hairline border
/// and slightly rounded corners (pane bodies, cards).
pub fn panel(color: Color) -> cosmic::theme::Container<'static> {
    cosmic::theme::Container::custom(move |_theme| cosmic::iced::widget::container::Style {
        background: Some(Background::Color(color)),
        border: Border {
            color: APP_LINE,
            width: 1.0,
            radius: 6.0.into(),
        },
        ..Default::default()
    })
}

fn button_style(bg: Color, border: Color, text: Color) -> ButtonStyle {
    ButtonStyle {
        background: Some(Background::Color(bg)),
        border_radius: 6.0.into(),
        border_width: 1.0,
        border_color: border,
        icon_color: Some(text),
        text_color: Some(text),
        ..Default::default()
    }
}

fn custom_button(
    normal: (Color, Color, Color),
    hovered: (Color, Color, Color),
) -> cosmic::theme::Button {
    cosmic::theme::Button::Custom {
        active: Box::new(move |_focused, _theme| button_style(normal.0, normal.1, normal.2)),
        disabled: Box::new(move |_theme| button_style(normal.0, normal.1, APP_MUTED)),
        hovered: Box::new(move |_focused, _theme| button_style(hovered.0, hovered.1, hovered.2)),
        pressed: Box::new(move |_focused, _theme| button_style(hovered.0, hovered.1, hovered.2)),
    }
}

/// Title-bar / main-strip tab. Selected: raised surface, ink
/// text, hairline border (mockup `.tab[aria-selected]`).
/// Unselected: transparent, muted text.
pub fn tab_class(selected: bool) -> cosmic::theme::Button {
    if selected {
        custom_button((RAISED, APP_LINE, APP_INK), (RAISED, APP_LINE, INK))
    } else {
        custom_button(
            (Color::TRANSPARENT, Color::TRANSPARENT, APP_MUTED),
            (PANEL, Color::TRANSPARENT, APP_INK),
        )
    }
}

/// Title-bar tab as a container (stage 2): the detachable
/// tabs are mouse areas, not buttons — a button captures the
/// press, which would hide it from the drag-to-detach
/// tracking — so the tab body is a styled container with the
/// same colors as [`tab_class`]. Hover is tracked by the
/// shell and passed in.
pub fn tab_container_class(selected: bool, hovered: bool) -> cosmic::theme::Container<'static> {
    let (bg, border, text) = if selected {
        (RAISED, APP_LINE, if hovered { INK } else { APP_INK })
    } else if hovered {
        (PANEL, Color::TRANSPARENT, APP_INK)
    } else {
        (Color::TRANSPARENT, Color::TRANSPARENT, APP_MUTED)
    };
    cosmic::theme::Container::custom(move |_theme| cosmic::iced::widget::container::Style {
        background: Some(Background::Color(bg)),
        border: Border {
            color: border,
            width: 1.0,
            radius: 6.0.into(),
        },
        text_color: Some(text),
        ..Default::default()
    })
}

/// The "⇥ Dock back" button in a detached pane window
/// (mockup `.dock-btn`): amber family, so docking reads as
/// the way home.
pub fn dock_class() -> cosmic::theme::Button {
    custom_button(
        (DOCK_BG, AMBER_BORDER, AMBER_TEXT),
        (AMBER_BG, AMBER_BORDER, AMBER_TEXT),
    )
}

/// Machine rail item. Selected: raised surface with border
/// (mockup `.machine[aria-current]`); unselected: transparent
/// until hovered.
pub fn machine_class(selected: bool) -> cosmic::theme::Button {
    if selected {
        custom_button((RAISED, APP_LINE, APP_INK), (RAISED, APP_LINE, INK))
    } else {
        custom_button(
            (Color::TRANSPARENT, Color::TRANSPARENT, APP_INK),
            (PANEL, Color::TRANSPARENT, INK),
        )
    }
}

/// The Run/Pause toggle (mockup `.tbtn.primary`): teal while it
/// reads Run, amber while it reads Pause (guest running) — the
/// color itself reports the state.
pub fn run_pause_class(running: bool) -> cosmic::theme::Button {
    if running {
        custom_button(
            (AMBER_BG, AMBER_BORDER, AMBER_TEXT),
            (AMBER_BG, AMBER, AMBER_TEXT),
        )
    } else {
        custom_button((TEAL_BG, TEAL_BORDER, MINT), (TEAL_BG, TEAL, MINT))
    }
}

/// State dot / state-line color (mockup `.dot.*` and
/// `.state-line.*`): running teal, paused amber, finished
/// blue, powered off red.
pub fn state_color(state: crate::machine::MachineState) -> Color {
    use crate::machine::MachineState;
    match state {
        MachineState::Running => TEAL,
        MachineState::Paused => AMBER,
        MachineState::Sleeping => SLEEP_BLUE,
        MachineState::Finished => BLUE,
        MachineState::PoweredOff => RED,
    }
}

/// A small round state dot as a styled container class. The
/// caller sizes it (8×8) and leaves it empty.
pub fn dot_class(color: Color) -> cosmic::theme::Container<'static> {
    cosmic::theme::Container::custom(move |_theme| cosmic::iced::widget::container::Style {
        background: Some(Background::Color(color)),
        border: Border {
            color,
            width: 0.0,
            radius: 4.0.into(),
        },
        ..Default::default()
    })
}
