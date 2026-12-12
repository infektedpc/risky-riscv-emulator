//! Snapshots pane (stage 5): named checkpoints in a
//! branching tree.
//!
//! The mockup's workflow: "Checkpoints for <machine> ·
//! restore one, run, and the tree branches" — named
//! checkpoints, not numbered save slots. The shell owns the
//! checkpoint store and the emulator commands; this pane owns
//! the drafts (new name, rename), the selection, and the
//! rendering, and returns [`Action`]s for everything else.
//! It sits in the main-area strip next to Hardware and never
//! detaches.

use cosmic::iced::Length;
use cosmic::widget::{button, column, container, row, scrollable, text, text_input};
use cosmic::Element;

use crate::checkpoints::{
    format_size, format_timestamp_utc, CheckpointMode, CheckpointStore, FileState,
};
use crate::theme;

/// What the shell tells the pane about the loaded guest, so
/// take/restore semantics are stated before the click.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestState {
    /// No guest loaded: taking is refused.
    None,
    /// User-mode guest: checkpoints need system mode.
    User,
    Running,
    Paused,
    /// Guest suspended to RAM (stage 7): taking captures
    /// the sleeping state and restoring lands sleeping.
    Sleeping,
    Finished,
    /// GDB stub listening/attached: it owns execution.
    Gdb,
}

#[derive(Debug, Clone)]
pub enum Message {
    NameChanged(String),
    Take,
    Select(String),
    RestoreSelected,
    RenameChanged(String),
    RenameSelected,
    DeleteSelected,
    Refresh,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Take(String),
    Restore(String),
    Rename { id: String, name: String },
    Delete(String),
    Refresh,
}

pub struct SnapshotsPane {
    /// Draft name for the next checkpoint; the shell seeds a
    /// timestamped default and reseeds after each take.
    name_draft: String,
    selected: Option<String>,
    rename_draft: String,
    /// Last refusal/result line, shown in the pane (and the
    /// shell logs it too).
    notice: Option<String>,
}

impl Default for SnapshotsPane {
    fn default() -> Self {
        Self::new()
    }
}

impl SnapshotsPane {
    pub fn new() -> Self {
        Self {
            name_draft: String::new(),
            selected: None,
            rename_draft: String::new(),
            notice: None,
        }
    }

    #[cfg(test)]
    pub fn name_draft(&self) -> &str {
        &self.name_draft
    }

    pub fn set_name_draft(&mut self, name: String) {
        self.name_draft = name;
    }

    #[cfg(test)]
    pub fn selected(&self) -> Option<&str> {
        self.selected.as_deref()
    }

    pub fn set_notice(&mut self, notice: Option<String>) {
        self.notice = notice;
    }

    #[cfg(test)]
    pub fn notice(&self) -> Option<&str> {
        self.notice.as_deref()
    }

    /// Keep the selection pointing at a real node after the
    /// store changes (machine switch, delete, refresh).
    pub fn sync_selection(&mut self, store: &CheckpointStore) {
        let valid = self
            .selected
            .as_deref()
            .is_some_and(|id| store.record(id).is_some());
        if !valid {
            self.selected = store
                .current_id()
                .map(str::to_string)
                .filter(|id| store.record(id).is_some())
                .or_else(|| store.flattened().first().map(|f| f.record.id.clone()));
            self.rename_draft = self
                .selected
                .as_deref()
                .and_then(|id| store.record(id))
                .map(|r| r.name.clone())
                .unwrap_or_default();
        }
    }

    pub fn select(&mut self, store: &CheckpointStore, id: &str) {
        if let Some(record) = store.record(id) {
            self.selected = Some(id.to_string());
            self.rename_draft = record.name.clone();
        }
    }

    pub fn update(&mut self, message: Message, store: &CheckpointStore) -> Option<Action> {
        match message {
            Message::NameChanged(name) => {
                self.name_draft = name;
                None
            }
            Message::Take => Some(Action::Take(self.name_draft.trim().to_string())),
            Message::Select(id) => {
                self.select(store, &id);
                None
            }
            Message::RestoreSelected => self.selected.clone().map(Action::Restore),
            Message::RenameChanged(name) => {
                self.rename_draft = name;
                None
            }
            Message::RenameSelected => self.selected.clone().map(|id| Action::Rename {
                id,
                name: self.rename_draft.trim().to_string(),
            }),
            Message::DeleteSelected => self.selected.clone().map(Action::Delete),
            Message::Refresh => Some(Action::Refresh),
        }
    }

    /// Render the pane. `current_id`/`dirty` describe the
    /// loaded guest's lineage (the store's current marker is
    /// the same node when a guest is loaded; with no guest it
    /// is the last lineage). `pending` names an in-flight
    /// take/restore, which disables the controls.
    #[allow(clippy::too_many_arguments)]
    pub fn view<'a>(
        &'a self,
        machine_name: &str,
        store: &'a CheckpointStore,
        guest: GuestState,
        current_id: Option<&str>,
        dirty: bool,
        guest_loaded: bool,
        pending: Option<&str>,
    ) -> Element<'a, Message> {
        let mut body = column![].spacing(8).padding(10);

        body = body.push(
            text(format!(
                "Checkpoints for {machine_name} · restore one, run, and the tree branches"
            ))
            .size(16),
        );
        body = body.push(
            text(
                "Named checkpoints, not numbered save slots — a name like \
                 before-virtio-net still means something after a differential-test run.",
            )
            .size(12),
        );

        let missing = store.missing_count();
        let mut summary = format!(
            "{} checkpoint(s) · {} on disk (whole-RAM, uncompressed — about RAM size each)",
            store.records().len(),
            format_size(store.total_size_bytes())
        );
        if missing > 0 {
            summary.push_str(&format!(" · {missing} missing file(s)"));
        }
        body = body.push(text(summary).size(12));
        if let Some(warning) = store.warning() {
            body = body.push(text(format!("⚠ {warning}")).size(12));
        }
        if let Some(notice) = &self.notice {
            body = body.push(text(notice.clone()).size(12));
        }
        if let Some(pending) = pending {
            body = body.push(text(format!("⏳ {pending}…")).size(12));
        }

        // Take row.
        let take_note = match guest {
            GuestState::None => {
                "No guest loaded — load a machine first; there is nothing to checkpoint."
            }
            GuestState::User => {
                "User-mode guests cannot be checkpointed; checkpoints need a system-mode guest."
            }
            GuestState::Running => {
                "Running: taking pauses the guest, saves, then resumes it. The new \
                 checkpoint branches from the checkpoint the guest descends from."
            }
            GuestState::Paused => "Paused: the checkpoint captures the guest exactly as it sits.",
            GuestState::Sleeping => {
                "Sleeping: the checkpoint captures the suspended guest; \
                 restoring lands sleeping (Wake resumes it)."
            }
            GuestState::Finished => "Finished: the checkpoint captures the final guest state.",
            GuestState::Gdb => {
                "GDB stub is listening — detach it before taking or restoring a checkpoint."
            }
        };
        let take_enabled = pending.is_none()
            && matches!(
                guest,
                GuestState::Running
                    | GuestState::Paused
                    | GuestState::Sleeping
                    | GuestState::Finished
            );
        let mut take_button = button::suggested("+ Take checkpoint");
        if take_enabled {
            take_button = take_button.on_press(Message::Take);
        }
        body = body.push(
            row![
                text_input("checkpoint name", &self.name_draft)
                    .on_input(Message::NameChanged)
                    .on_submit(|_| Message::Take)
                    .width(Length::Fixed(320.0)),
                take_button,
            ]
            .spacing(8),
        );
        body = body.push(text(take_note).size(12));

        // Tree.
        let flat = store.flattened();
        if flat.is_empty() {
            body = body.push(text(
                "No checkpoints yet. Take one above, or type `savevm <name>` in the \
                 Emulator Log monitor — both land in this tree.",
            ));
        } else {
            let mut tree = column![].spacing(2);
            for node in &flat {
                let record = &node.record;
                let is_current = current_id == Some(record.id.as_str());
                let marker = if is_current {
                    if guest_loaded {
                        if dirty {
                            "● current lineage (guest has run on)"
                        } else {
                            "● current guest state"
                        }
                    } else {
                        "● last lineage (no guest loaded)"
                    }
                } else {
                    ""
                };
                let state_badge = match node.file_state {
                    FileState::Present { .. } => String::new(),
                    FileState::Missing => " · ⚠ file missing".to_string(),
                };
                let orphan_badge = if node.orphan {
                    " · parent missing from index"
                } else {
                    ""
                };
                let label = format!(
                    "{}{}{} — {} · {} · {} RAM · {} hart(s){}{}",
                    "    ".repeat(node.depth),
                    if node.depth > 0 { "↳ " } else { "" },
                    record.name,
                    format_timestamp_utc(record.created_unix_ms),
                    format_size(record.size_bytes),
                    format_size(record.ram_size),
                    record.harts,
                    state_badge,
                    orphan_badge,
                );
                let mut line = row![].spacing(8);
                let mut name_button = button::text(label);
                if pending.is_none() {
                    name_button = name_button.on_press(Message::Select(record.id.clone()));
                }
                line = line.push(name_button);
                if !marker.is_empty() {
                    line = line.push(text(marker).size(12));
                }
                if self.selected.as_deref() == Some(record.id.as_str()) {
                    line = line.push(text("selected").size(12));
                }
                tree = tree.push(line);
            }
            body = body.push(scrollable(tree).height(Length::Fixed(240.0)));
        }

        // Selected checkpoint details + controls.
        if let Some(record) = self.selected.as_deref().and_then(|id| store.record(id)) {
            let disk = if record.disk_capacity_sectors > 0 {
                match &record.disk_path {
                    Some(path) => format!("{} ({} sectors)", path, record.disk_capacity_sectors),
                    None => format!(
                        "{} sectors (path not recorded)",
                        record.disk_capacity_sectors
                    ),
                }
            } else if record.mode == CheckpointMode::Unknown {
                "unknown (imported file; validated at restore)".to_string()
            } else {
                "none".to_string()
            };
            let parent = record
                .parent
                .as_deref()
                .and_then(|id| store.record(id))
                .map(|r| r.name.as_str())
                .unwrap_or("(root)");
            body = body.push(text(format!(
                "Selected: {} · parent {parent} · {} · {} · {} RAM · {} hart(s) · mode {} · disk {disk} · {} steps at save · file {}",
                record.name,
                format_timestamp_utc(record.created_unix_ms),
                format_size(record.size_bytes),
                format_size(record.ram_size),
                record.harts,
                record.mode.label(),
                record.steps_at_save,
                record.file,
            )));
            body = body.push(text(
                "Restore pauses the guest at the checkpoint and adopts its RAM size \
                 and hart count into the machine config. The disk must match the \
                 checkpoint's disk exactly. Armed breakpoints/watchpoints persist \
                 and re-arm; a one-shot run-until is cleared.",
            ));
            let missing_file = store.file_state(record) == FileState::Missing;
            let mut restore_button = button::suggested("Restore checkpoint");
            if pending.is_none() && !missing_file && guest != GuestState::Gdb {
                restore_button = restore_button.on_press(Message::RestoreSelected);
            }
            let mut delete_button = button::destructive("Delete checkpoint");
            if pending.is_none() {
                delete_button = delete_button.on_press(Message::DeleteSelected);
            }
            let mut rename_button = button::standard("Rename");
            if pending.is_none() {
                rename_button = rename_button.on_press(Message::RenameSelected);
            }
            body = body.push(
                row![
                    restore_button,
                    text_input("new name", &self.rename_draft)
                        .on_input(Message::RenameChanged)
                        .width(Length::Fixed(220.0)),
                    rename_button,
                    delete_button,
                ]
                .spacing(8),
            );
            if missing_file {
                body = body.push(text(
                    "⚠ This checkpoint's .snap file is missing from disk — restore is \
                     refused. Rename and delete still work; deleting removes the node.",
                ));
            }
        }

        let mut refresh_button = button::standard("Refresh from disk");
        if pending.is_none() {
            refresh_button = refresh_button.on_press(Message::Refresh);
        }
        body = body.push(refresh_button);
        body = body.push(text(format!(
            "Stored in {} (index.json + one .snap per checkpoint). Renaming the \
             machine does not move them.",
            store.dir().display()
        )));

        container(scrollable(body))
            .width(Length::Fill)
            .height(Length::Fill)
            .class(theme::panel(theme::BG))
            .into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoints::{CheckpointRecord, CheckpointStore};
    use crate::machine::{LoadKind, MachineConfig};
    use std::path::PathBuf;

    fn temp_store(tag: &str) -> (PathBuf, CheckpointStore) {
        let dir = std::env::temp_dir().join(format!("rv64-snap-pane-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let machine = MachineConfig::new("pane-test".to_string(), LoadKind::Kernel);
        let store = CheckpointStore::open(&dir, &machine);
        (dir, store)
    }

    fn record(store: &CheckpointStore, name: &str, parent: Option<&str>) -> CheckpointRecord {
        let id = store.allocate_id(name, 1_700_000_000_000);
        let file = format!("{id}.snap");
        std::fs::write(store.dir().join(&file), b"snap").unwrap();
        CheckpointRecord {
            id,
            name: name.to_string(),
            parent: parent.map(str::to_string),
            created_unix_ms: 1_700_000_000_000,
            file,
            ram_size: 16 * 1024 * 1024,
            harts: 1,
            disk_path: None,
            disk_capacity_sectors: 0,
            size_bytes: 4,
            steps_at_save: 0,
            mode: CheckpointMode::Kernel,
        }
    }

    #[test]
    fn pane_actions_and_selection_sync() {
        let (dir, mut store) = temp_store("actions");
        let a = record(&store, "a", None);
        let a_id = a.id.clone();
        store.insert(a).unwrap();
        store.set_current(Some(a_id.clone())).unwrap();

        let mut pane = SnapshotsPane::new();
        pane.sync_selection(&store);
        assert_eq!(pane.selected(), Some(a_id.as_str()));

        pane.set_name_draft("  next-one ".to_string());
        assert_eq!(
            pane.update(Message::Take, &store),
            Some(Action::Take("next-one".to_string()))
        );
        assert_eq!(
            pane.update(Message::RestoreSelected, &store),
            Some(Action::Restore(a_id.clone()))
        );
        assert_eq!(
            pane.update(Message::DeleteSelected, &store),
            Some(Action::Delete(a_id.clone()))
        );
        pane.update(Message::RenameChanged("renamed".to_string()), &store);
        assert_eq!(
            pane.update(Message::RenameSelected, &store),
            Some(Action::Rename {
                id: a_id.clone(),
                name: "renamed".to_string()
            })
        );
        assert_eq!(pane.update(Message::Refresh, &store), Some(Action::Refresh));

        // Selection follows the store: delete the node and the
        // selection clears instead of pointing at a ghost.
        store.delete(&a_id).unwrap();
        pane.sync_selection(&store);
        assert_eq!(pane.selected(), None);
        assert_eq!(pane.update(Message::RestoreSelected, &store), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
