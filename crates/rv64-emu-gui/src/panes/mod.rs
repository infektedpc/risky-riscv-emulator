//! Panes: self-contained views with their own state and
//! message types.
//!
//! Stage 1 of the Risky GUI rebuild. Each pane owns its state
//! and renders from it (plus a small context the shell passes
//! in); user actions come back as pane messages, and anything
//! the pane cannot do itself — emulator commands, file dialogs,
//! window management — is returned to the shell as an action.
//! That boundary is what lets stage 2 tear a pane off into its
//! own window without rewriting its internals: the detached
//! window renders the same `view` and routes the same messages.
//!
//! The two tab strips are data: [`TITLE_TABS`] (detachable,
//! stage 2) and [`MAIN_TABS`] (never detach). Later stages
//! added entries, not surgery — Snapshots and Performance
//! appended to the main strip in stages 5 and 6, and Console
//! prepended to the title strip in stage 7 when the core
//! gained virtio-console.
//!
//! Stage 2 adds [`PaneHomes`], the pure detach/dock state
//! model: every title-bar pane has exactly one home at a time
//! — its tab, or its own window. The shell owns the window
//! ids; this model owns which panes are out, what the tab
//! strip shows, and where the main area falls back to when
//! the visible pane tears off.

pub mod console;
pub mod debug;
pub mod display;
pub mod hardware;
pub mod log;
pub mod performance;
pub mod serial;
pub mod snapshots;
pub mod terminal;

/// How close to the bottom of a scrolling pane (in pixels)
/// still counts as "at the bottom" for follow-the-tail
/// scrolling. Small on purpose: snapping to the end leaves
/// the view at exactly 0 px from the bottom, and one wheel
/// notch up moves far more than this, so a user who
/// scrolled up to read is never yanked back down by new
/// output, while float rounding never unpins a view that
/// is sitting at the end.
pub(crate) const PIN_EPSILON_PX: f32 = 4.0;

/// Whether a scrollable's viewport is at (or within
/// [`PIN_EPSILON_PX`] of) the bottom of its content. The
/// output panes (Serial, Console, Log) record this from
/// `on_scroll`; the shell only snaps a pane to the end on
/// new output while it is pinned to the bottom.
pub(crate) fn viewport_at_bottom(viewport: cosmic::iced::widget::scrollable::Viewport) -> bool {
    let offset = viewport.absolute_offset();
    let bounds = viewport.bounds();
    let content = viewport.content_bounds();
    offset.y + bounds.height >= content.height - PIN_EPSILON_PX
}

/// One pane of the shell. The active pane fills the main area;
/// both tab strips select from this set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneId {
    Console,
    Display,
    Serial,
    Log,
    Debug,
    Hardware,
    Snapshots,
    Performance,
}

impl PaneId {
    /// Tab label, as the mockup names them.
    pub fn label(self) -> &'static str {
        match self {
            PaneId::Console => "Console",
            PaneId::Display => "Display",
            PaneId::Serial => "Serial / UART",
            PaneId::Log => "Emulator Log",
            PaneId::Debug => "Debug",
            PaneId::Hardware => "Hardware",
            PaneId::Snapshots => "Snapshots",
            PaneId::Performance => "Performance",
        }
    }

    /// Title-bar panes detach into their own windows;
    /// main-strip panes (Hardware, Snapshots, Performance)
    /// never do.
    pub fn detachable(self) -> bool {
        TITLE_TABS.iter().any(|tab| tab.id == self)
    }
}

/// One tab in a strip. Membership and order are data; the
/// label comes from the pane id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TabDef {
    pub id: PaneId,
}

/// Title-bar tabs (detachable from stage 2), in mockup order.
/// Console joined at the front in stage 7, when the core
/// gained virtio-console — before that the tab did not exist,
/// because a tab with no device behind it would be a dead
/// control.
pub const TITLE_TABS: &[TabDef] = &[
    TabDef {
        id: PaneId::Console,
    },
    TabDef {
        id: PaneId::Display,
    },
    TabDef { id: PaneId::Serial },
    TabDef { id: PaneId::Log },
    TabDef { id: PaneId::Debug },
];

/// Main-area strip (never detaches).
pub const MAIN_TABS: &[TabDef] = &[
    TabDef {
        id: PaneId::Hardware,
    },
    TabDef {
        id: PaneId::Snapshots,
    },
    TabDef {
        id: PaneId::Performance,
    },
];

/// Which title-bar panes currently live in their own window
/// instead of the tab bar (stage 2).
///
/// Invariants, enforced by the transitions below:
///
/// * A pane has exactly one home. Detaching an already
///   detached pane and docking an already docked pane are
///   no-ops that report `false`, so the shell can never open
///   a second window for one pane — the Display pane in
///   particular has one home, tab or window, never both.
/// * Main-strip panes never detach.
/// * A detached pane leaves the tab strip (mockup behavior);
///   docking returns it to its natural place in
///   [`TITLE_TABS`] order, because the strip is rendered by
///   filtering the data definition.
/// * Closing a detached window is a dock, never a loss: the
///   shell routes the close event here.
///
/// Pane state itself (serial scrollback, log entries, the
/// display frame) lives in the pane structs and is untouched
/// by home changes — the same `view` renders in either home.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PaneHomes {
    /// Detached panes, kept in [`TITLE_TABS`] order.
    detached: Vec<PaneId>,
}

impl PaneHomes {
    /// Every pane docked.
    pub fn new() -> Self {
        Self::default()
    }

    /// The startup layout: only the main window opens, with
    /// every title-bar pane — Display included — attached in
    /// its tab (the project decision, 2026-12-12; the Display used to
    /// start detached QEMU-style). Detaching any pane by hand
    /// afterwards works exactly as before.
    pub fn startup() -> Self {
        Self::new()
    }

    /// Whether a pane currently lives in its own window
    /// rather than its title-bar tab.
    pub fn is_detached(&self, id: PaneId) -> bool {
        self.detached.contains(&id)
    }

    /// Move a pane to its own window. Returns true when the
    /// home changed; false for main-strip panes and panes
    /// already detached (the shell focuses the existing
    /// window instead of opening another).
    pub fn detach(&mut self, id: PaneId) -> bool {
        if !id.detachable() || self.is_detached(id) {
            return false;
        }
        let order = |pane: PaneId| {
            TITLE_TABS
                .iter()
                .position(|tab| tab.id == pane)
                .unwrap_or(usize::MAX)
        };
        let at = self
            .detached
            .iter()
            .position(|&pane| order(pane) > order(id))
            .unwrap_or(self.detached.len());
        self.detached.insert(at, id);
        true
    }

    /// Move a pane back into the tab bar. Returns true when
    /// the home changed; false when it was already docked.
    pub fn dock(&mut self, id: PaneId) -> bool {
        match self.detached.iter().position(|&pane| pane == id) {
            Some(at) => {
                self.detached.remove(at);
                true
            }
            None => false,
        }
    }

    /// The panes currently out in their own windows, in
    /// title-strip order.
    pub fn detached_panes(&self) -> &[PaneId] {
        &self.detached
    }

    /// What the title-bar strip shows: the docked title panes
    /// in their natural order.
    pub fn docked_title_tabs(&self) -> Vec<PaneId> {
        TITLE_TABS
            .iter()
            .map(|tab| tab.id)
            .filter(|id| !self.is_detached(*id))
            .collect()
    }

    /// Where the main area lands when the visible pane tears
    /// off: the first docked title-bar tab, or Hardware when
    /// every title-bar pane is out as a window (mockup
    /// fallback rule).
    pub fn fallback_view(&self) -> PaneId {
        self.docked_title_tabs()
            .first()
            .copied()
            .unwrap_or(PaneId::Hardware)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab_strips_cover_every_pane_exactly_once() {
        let mut seen: Vec<PaneId> = TITLE_TABS
            .iter()
            .chain(MAIN_TABS.iter())
            .map(|t| t.id)
            .collect();
        seen.sort_by_key(|id| *id as usize);
        seen.dedup();
        assert_eq!(
            seen.len(),
            TITLE_TABS.len() + MAIN_TABS.len(),
            "no pane may appear in both strips or twice in one"
        );
        for id in [
            PaneId::Console,
            PaneId::Display,
            PaneId::Serial,
            PaneId::Log,
            PaneId::Debug,
            PaneId::Hardware,
            PaneId::Snapshots,
            PaneId::Performance,
        ] {
            assert!(seen.contains(&id), "{id:?} must have a tab");
            assert!(!id.label().is_empty());
        }
    }

    #[test]
    fn detach_dock_transitions_and_strip_contents() {
        let mut homes = PaneHomes::new();
        assert_eq!(
            homes.docked_title_tabs(),
            vec![
                PaneId::Console,
                PaneId::Display,
                PaneId::Serial,
                PaneId::Log,
                PaneId::Debug
            ]
        );
        // Detach removes the tab; the rest keep their order.
        assert!(homes.detach(PaneId::Serial));
        assert!(homes.is_detached(PaneId::Serial));
        assert_eq!(
            homes.docked_title_tabs(),
            vec![PaneId::Console, PaneId::Display, PaneId::Log, PaneId::Debug]
        );
        // Detaching again is a no-op: one pane, one window.
        assert!(!homes.detach(PaneId::Serial));
        assert_eq!(homes.detached_panes(), &[PaneId::Serial]);
        // Docking returns the tab to its natural place.
        assert!(homes.dock(PaneId::Serial));
        assert!(!homes.is_detached(PaneId::Serial));
        assert_eq!(
            homes.docked_title_tabs(),
            vec![
                PaneId::Console,
                PaneId::Display,
                PaneId::Serial,
                PaneId::Log,
                PaneId::Debug
            ]
        );
        // Docking a docked pane is a no-op.
        assert!(!homes.dock(PaneId::Serial));
    }

    #[test]
    fn main_strip_panes_never_detach() {
        let mut homes = PaneHomes::new();
        assert!(!PaneId::Hardware.detachable());
        assert!(!PaneId::Snapshots.detachable());
        assert!(!PaneId::Performance.detachable());
        assert!(!homes.detach(PaneId::Hardware));
        assert!(!homes.detach(PaneId::Snapshots));
        assert!(!homes.detach(PaneId::Performance));
        assert!(!homes.is_detached(PaneId::Hardware));
        assert!(!homes.is_detached(PaneId::Snapshots));
        assert!(!homes.is_detached(PaneId::Performance));
        assert!(homes.detached_panes().is_empty());
    }

    #[test]
    fn startup_opens_main_window_only_all_docked() {
        // On-box report, 2026-12-12: launch shows only the main window,
        // Display attached in its tab like the rest.
        let mut homes = PaneHomes::startup();
        assert!(homes.detached_panes().is_empty());
        assert!(!homes.is_detached(PaneId::Display));
        assert_eq!(
            homes.docked_title_tabs(),
            vec![
                PaneId::Console,
                PaneId::Display,
                PaneId::Serial,
                PaneId::Log,
                PaneId::Debug
            ]
        );
        // Detaching the Display by hand still works.
        assert!(homes.detach(PaneId::Display));
        assert_eq!(homes.detached_panes(), &[PaneId::Display]);
        assert!(homes.dock(PaneId::Display));
        assert!(homes.detached_panes().is_empty());
    }

    #[test]
    fn fallback_view_walks_docked_tabs_then_hardware() {
        let mut homes = PaneHomes::startup();
        assert_eq!(homes.fallback_view(), PaneId::Console);
        homes.detach(PaneId::Console);
        assert_eq!(homes.fallback_view(), PaneId::Display);
        homes.detach(PaneId::Display);
        assert_eq!(homes.fallback_view(), PaneId::Serial);
        homes.detach(PaneId::Serial);
        assert_eq!(homes.fallback_view(), PaneId::Log);
        homes.detach(PaneId::Log);
        homes.detach(PaneId::Debug);
        assert_eq!(homes.fallback_view(), PaneId::Hardware);
        assert!(homes.docked_title_tabs().is_empty());
        // Detached list stays in title-strip order however
        // the panes tore off.
        assert_eq!(
            homes.detached_panes(),
            &[
                PaneId::Console,
                PaneId::Display,
                PaneId::Serial,
                PaneId::Log,
                PaneId::Debug
            ]
        );
        homes.dock(PaneId::Debug);
        assert_eq!(homes.fallback_view(), PaneId::Debug);
    }

    #[test]
    fn strip_membership_matches_the_plan() {
        // Title strip: the five detachable panes, Console
        // first (stage 7, mockup order).
        let title: Vec<PaneId> = TITLE_TABS.iter().map(|t| t.id).collect();
        assert_eq!(
            title,
            vec![
                PaneId::Console,
                PaneId::Display,
                PaneId::Serial,
                PaneId::Log,
                PaneId::Debug
            ]
        );
        let main: Vec<PaneId> = MAIN_TABS.iter().map(|t| t.id).collect();
        assert_eq!(
            main,
            vec![PaneId::Hardware, PaneId::Snapshots, PaneId::Performance]
        );
    }
}
