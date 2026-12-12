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
//! The two tab strips are data: [`TITLE_TABS`] (detachable in
//! stage 2) and [`MAIN_TABS`] (never detach). Later stages add
//! entries, not surgery — Console prepends to the title strip
//! in stage 7 when virtio-console exists; Snapshots and
//! Performance append to the main strip in stages 5 and 6.

pub mod debug;
pub mod display;
pub mod hardware;
pub mod log;
pub mod serial;

/// One pane of the shell. The active pane fills the main area;
/// both tab strips select from this set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneId {
    Display,
    Serial,
    Log,
    Debug,
    Hardware,
}

impl PaneId {
    /// Tab label, as the mockup names them.
    pub fn label(self) -> &'static str {
        match self {
            PaneId::Display => "Display",
            PaneId::Serial => "Serial / UART",
            PaneId::Log => "Emulator Log",
            PaneId::Debug => "Debug",
            PaneId::Hardware => "Hardware",
        }
    }
}

/// One tab in a strip. Membership and order are data; the
/// label comes from the pane id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TabDef {
    pub id: PaneId,
}

/// Title-bar tabs (detachable from stage 2). Console joins at
/// the front in stage 7, when the core has virtio-console —
/// until then the tab does not exist, because a tab with no
/// device behind it would be a dead control.
pub const TITLE_TABS: &[TabDef] = &[
    TabDef {
        id: PaneId::Display,
    },
    TabDef { id: PaneId::Serial },
    TabDef { id: PaneId::Log },
    TabDef { id: PaneId::Debug },
];

/// Main-area strip (never detaches). Snapshots (stage 5) and
/// Performance (stage 6) append here when they land.
pub const MAIN_TABS: &[TabDef] = &[TabDef {
    id: PaneId::Hardware,
}];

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
            PaneId::Display,
            PaneId::Serial,
            PaneId::Log,
            PaneId::Debug,
            PaneId::Hardware,
        ] {
            assert!(seen.contains(&id), "{id:?} must have a tab");
            assert!(!id.label().is_empty());
        }
    }

    #[test]
    fn stage1_strip_membership_matches_the_plan() {
        // Title strip: the four panes that exist today. No
        // Console (stage 7), no Snapshots/Performance yet.
        let title: Vec<PaneId> = TITLE_TABS.iter().map(|t| t.id).collect();
        assert_eq!(
            title,
            vec![PaneId::Display, PaneId::Serial, PaneId::Log, PaneId::Debug]
        );
        let main: Vec<PaneId> = MAIN_TABS.iter().map(|t| t.id).collect();
        assert_eq!(main, vec![PaneId::Hardware]);
    }
}
