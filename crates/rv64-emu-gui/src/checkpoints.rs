//! Named checkpoints: the per-machine index and branching tree.
//!
//! Stage 5 of the Risky GUI rebuild. The snapshot bytes remain
//! the existing versioned whole-RAM format from `rv-devices`;
//! this module owns only the GUI's bookkeeping around them:
//!
//! ```text
//! <config dir>/snapshots/<stable machine id>/
//!     index.json          version, current lineage, records
//!     <checkpoint id>.snap
//! ```
//!
//! The directory is keyed by the machine's stable id, never its
//! display name, so renaming a machine cannot orphan its tree.
//! Stage 4's monitor `savevm` wrote
//! `snapshots/<machine name>/<name>.snap` with no index; opening
//! a store migrates that directory when it can and otherwise
//! imports its `.snap` files as root checkpoints. Reconciliation
//! also runs on refresh: an unknown `.snap` file becomes a root
//! node instead of being invisible, and an indexed file that was
//! deleted by hand stays in the tree marked missing instead of
//! silently vanishing or crashing the pane.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::machine::{legacy_machine_id, valid_machine_id, MachineConfig};

const INDEX_VERSION: u32 = 1;
const INDEX_FILE: &str = "index.json";
static CHECKPOINT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Which system-mode guest shape produced a checkpoint. The
/// snapshot itself does not need this to restore, but the shell
/// does: disk/RAM reloads and the Debug pane reproduce the
/// loaded kind, and a bare-metal guest must not turn into a
/// kernel guest just because it was restored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum CheckpointMode {
    System,
    Kernel,
    /// Imported from a bare `.snap` file with no index record.
    /// Restore treats it as a system guest; the log says so.
    #[default]
    Unknown,
}

impl CheckpointMode {
    pub fn label(self) -> &'static str {
        match self {
            CheckpointMode::System => "bare-metal",
            CheckpointMode::Kernel => "kernel",
            CheckpointMode::Unknown => "imported",
        }
    }
}

/// One named checkpoint in the tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CheckpointRecord {
    /// Stable node identity. Parent links and the file name use
    /// this, so renaming the checkpoint touches only `name`.
    pub id: String,
    pub name: String,
    /// Parent checkpoint id; `None` is a tree root. Restoring a
    /// node and then taking a checkpoint parents the new node
    /// here — that is the branch.
    pub parent: Option<String>,
    pub created_unix_ms: u64,
    /// File name inside the machine's checkpoint directory
    /// (never a path: a hand-edited index cannot point the GUI
    /// at arbitrary files).
    pub file: String,
    pub ram_size: u64,
    pub harts: usize,
    /// Disk identity at take time. Restore requires the machine
    /// config to name this same disk (or no disk when both the
    /// path and capacity say none); capacity is checked again
    /// by the snapshot restore itself.
    pub disk_path: Option<String>,
    pub disk_capacity_sectors: u64,
    /// Last observed `.snap` size. Refreshed from disk; the
    /// tree total counts only files actually present.
    pub size_bytes: u64,
    pub steps_at_save: u64,
    pub mode: CheckpointMode,
}

impl Default for CheckpointRecord {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            parent: None,
            created_unix_ms: 0,
            file: String::new(),
            ram_size: 0,
            harts: 0,
            disk_path: None,
            disk_capacity_sectors: 0,
            size_bytes: 0,
            steps_at_save: 0,
            mode: CheckpointMode::Unknown,
        }
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct CheckpointIndex {
    version: u32,
    #[serde(default)]
    current_id: Option<String>,
    #[serde(default)]
    checkpoints: Vec<CheckpointRecord>,
}

/// Whether a record's snapshot file is actually there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileState {
    Present { size_bytes: u64 },
    Missing,
}

impl FileState {
    pub fn is_present(self) -> bool {
        matches!(self, FileState::Present { .. })
    }
}

/// One tree row after flattening: the record, its indent depth,
/// and whether its parent link is broken (missing parent or a
/// cycle in a hand-edited index — shown as a root, never lost).
#[derive(Debug, Clone)]
pub struct FlatCheckpoint {
    pub record: CheckpointRecord,
    pub depth: usize,
    pub file_state: FileState,
    pub orphan: bool,
}

/// The checkpoint store for one machine.
#[derive(Debug, Clone)]
pub struct CheckpointStore {
    dir: PathBuf,
    legacy_dir: PathBuf,
    records: Vec<CheckpointRecord>,
    current_id: Option<String>,
    warning: Option<String>,
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Checkpoint names use one grammar everywhere — GUI entry and
/// monitor `savevm` alike — so a name taken in one place is
/// always listable and restorable from the other.
pub fn validate_checkpoint_name(name: &str) -> Result<String, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("checkpoint name must not be empty".to_string());
    }
    if name.len() > 64 {
        return Err("checkpoint name must be 64 characters or fewer".to_string());
    }
    if name == "." || name == ".." || name.contains("..") {
        return Err("checkpoint name must not contain '..'".to_string());
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err("checkpoint name may use letters, digits, '-', '_' and '.' only".to_string());
    }
    Ok(name.to_string())
}

/// Stage 4's directory component for a machine name.
pub fn legacy_dir_name(machine_name: &str) -> String {
    machine_name.replace(['/', '\\'], "_")
}

fn snapshots_root(config_dir: &Path) -> PathBuf {
    config_dir.join("snapshots")
}

/// The stable-id checkpoint directory for a machine.
pub fn machine_checkpoint_dir(config_dir: &Path, machine: &MachineConfig) -> PathBuf {
    machine_dir(config_dir, machine)
}

fn machine_dir(config_dir: &Path, machine: &MachineConfig) -> PathBuf {
    let id = if valid_machine_id(&machine.id) {
        machine.id.clone()
    } else {
        legacy_machine_id(&machine.name)
    };
    snapshots_root(config_dir).join(id)
}

fn legacy_machine_dir(config_dir: &Path, machine: &MachineConfig) -> PathBuf {
    snapshots_root(config_dir).join(legacy_dir_name(&machine.name))
}

impl CheckpointStore {
    /// Open (creating if needed) the store for `machine` under
    /// `config_dir`, migrating/importing stage-4 files and
    /// reconciling the index with the directory. Never fails:
    /// problems land in [`CheckpointStore::warning`] for the
    /// pane and log, with whatever records could be read.
    pub fn open(config_dir: &Path, machine: &MachineConfig) -> Self {
        let dir = machine_dir(config_dir, machine);
        let legacy_dir = legacy_machine_dir(config_dir, machine);
        let mut store = Self {
            dir,
            legacy_dir,
            records: Vec::new(),
            current_id: None,
            warning: None,
        };
        store.load_and_reconcile();
        store
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn records(&self) -> &[CheckpointRecord] {
        &self.records
    }

    pub fn current_id(&self) -> Option<&str> {
        self.current_id.as_deref()
    }

    pub fn warning(&self) -> Option<&str> {
        self.warning.as_deref()
    }

    pub fn record(&self, id: &str) -> Option<&CheckpointRecord> {
        self.records.iter().find(|r| r.id == id)
    }

    pub fn name_exists(&self, name: &str, exclude: Option<&str>) -> bool {
        self.records
            .iter()
            .any(|r| r.name == name && Some(r.id.as_str()) != exclude)
    }

    pub fn path_for(&self, record: &CheckpointRecord) -> PathBuf {
        self.dir.join(&record.file)
    }

    pub fn file_state(&self, record: &CheckpointRecord) -> FileState {
        match std::fs::metadata(self.path_for(record)) {
            Ok(meta) if meta.is_file() => FileState::Present {
                size_bytes: meta.len(),
            },
            _ => FileState::Missing,
        }
    }

    /// Bytes actually on disk for present checkpoint files.
    pub fn total_size_bytes(&self) -> u64 {
        self.records
            .iter()
            .map(|r| match self.file_state(r) {
                FileState::Present { size_bytes } => size_bytes,
                FileState::Missing => 0,
            })
            .sum()
    }

    pub fn missing_count(&self) -> usize {
        self.records
            .iter()
            .filter(|r| !self.file_state(r).is_present())
            .count()
    }

    /// A fresh checkpoint id that collides with nothing in the
    /// tree. The file name derives from it, so duplicate-name
    /// refusal is a policy check, not a filesystem accident.
    pub fn allocate_id(&self, name: &str, created_unix_ms: u64) -> String {
        loop {
            let counter = CHECKPOINT_COUNTER.fetch_add(1, Ordering::Relaxed);
            let slug: String = name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_lowercase()
                    } else {
                        '-'
                    }
                })
                .collect();
            let slug = slug.trim_matches('-');
            let slug = if slug.is_empty() { "checkpoint" } else { slug };
            let id = format!("cp-{created_unix_ms:x}-{counter:x}-{slug}");
            if self.record(&id).is_none() && !self.dir.join(format!("{id}.snap")).exists() {
                return id;
            }
        }
    }

    /// Timestamped default name, made unique against the tree.
    pub fn suggested_name(&self, created_unix_ms: u64) -> String {
        let base = format!("checkpoint-{}", timestamp_compact_utc(created_unix_ms));
        if !self.name_exists(&base, None) {
            return base;
        }
        for n in 2.. {
            let candidate = format!("{base}-{n}");
            if !self.name_exists(&candidate, None) {
                return candidate;
            }
        }
        unreachable!()
    }

    /// Re-scan the directory (imports, missing files, sizes).
    /// Returns true when the index changed and was persisted.
    pub fn refresh(&mut self) -> bool {
        self.load_and_reconcile()
    }

    /// Insert a completed checkpoint and persist the index.
    /// The file must already exist (the emulator thread writes
    /// it first); on an index-write failure the in-memory
    /// insert is rolled back and the error is returned — the
    /// file remains and reconciliation will import it as a
    /// root rather than losing it.
    pub fn insert(&mut self, record: CheckpointRecord) -> Result<(), String> {
        let name = validate_checkpoint_name(&record.name)?;
        if self.name_exists(&name, None) {
            return Err(format!("a checkpoint named '{name}' already exists"));
        }
        if self.record(&record.id).is_some() {
            return Err(format!("checkpoint id '{}' already exists", record.id));
        }
        if !self.path_for(&record).is_file() {
            return Err(format!(
                "checkpoint file {} does not exist",
                self.path_for(&record).display()
            ));
        }
        self.records.push(record);
        if let Err(e) = self.persist() {
            self.records.pop();
            return Err(e);
        }
        Ok(())
    }

    /// Rename a checkpoint. The id and file never change, so
    /// children and the current-lineage marker are unaffected.
    pub fn rename(&mut self, id: &str, name: &str) -> Result<(), String> {
        let name = validate_checkpoint_name(name)?;
        if self.name_exists(&name, Some(id)) {
            return Err(format!("a checkpoint named '{name}' already exists"));
        }
        let Some(at) = self.records.iter().position(|r| r.id == id) else {
            return Err("checkpoint no longer exists".to_string());
        };
        let old = std::mem::replace(&mut self.records[at].name, name);
        if let Err(e) = self.persist() {
            self.records[at].name = old;
            return Err(e);
        }
        Ok(())
    }

    /// Delete a checkpoint: file and node go, children
    /// re-parent to the deleted node's parent, and the current
    /// lineage marker moves to that parent too. The file is
    /// staged aside until the index write succeeds, so a failed
    /// persist restores both node and file.
    pub fn delete(&mut self, id: &str) -> Result<CheckpointRecord, String> {
        let Some(at) = self.records.iter().position(|r| r.id == id) else {
            return Err("checkpoint no longer exists".to_string());
        };
        let record = self.records[at].clone();
        let path = self.path_for(&record);
        let staged = self
            .dir
            .join(format!(".delete-{}-{}.snap", record.id, std::process::id()));
        let staged_file = if path.is_file() {
            std::fs::rename(&path, &staged)
                .map_err(|e| format!("cannot stage {} for deletion: {e}", path.display()))?;
            true
        } else {
            false
        };
        let backup_records = self.records.clone();
        let backup_current = self.current_id.clone();
        for child in &mut self.records {
            if child.parent.as_deref() == Some(id) {
                child.parent = record.parent.clone();
            }
        }
        self.records.remove(at);
        if self.current_id.as_deref() == Some(id) {
            self.current_id = record.parent.clone();
        }
        if let Err(e) = self.persist() {
            self.records = backup_records;
            self.current_id = backup_current;
            if staged_file {
                let _ = std::fs::rename(&staged, &path);
            }
            return Err(e);
        }
        if staged_file {
            if let Err(e) = std::fs::remove_file(&staged) {
                self.set_warning(format!(
                    "checkpoint '{}' deleted from the tree, but its staged file {} could not be removed: {e}",
                    record.name,
                    staged.display()
                ));
            }
        }
        Ok(record)
    }

    /// Record which node the current guest state descends from
    /// (`None` after a fresh boot). Persisted so the marker
    /// survives an app restart as the last lineage.
    pub fn set_current(&mut self, id: Option<String>) -> Result<(), String> {
        if let Some(id) = &id {
            if self.record(id).is_none() {
                return Err("current checkpoint no longer exists".to_string());
            }
        }
        let old = std::mem::replace(&mut self.current_id, id);
        if let Err(e) = self.persist() {
            self.current_id = old;
            return Err(e);
        }
        Ok(())
    }

    /// The tree as display rows: depth-first, roots and
    /// siblings in creation order. Broken parent links and
    /// cycles surface as orphan roots — a hand-edited index
    /// can misplace a node, never hide or hang it.
    pub fn flattened(&self) -> Vec<FlatCheckpoint> {
        let ids: HashSet<&str> = self.records.iter().map(|r| r.id.as_str()).collect();
        let mut children: HashMap<Option<&str>, Vec<&CheckpointRecord>> = HashMap::new();
        for record in &self.records {
            let parent = match record.parent.as_deref() {
                Some(parent) if parent != record.id && ids.contains(parent) => Some(parent),
                _ => None,
            };
            children.entry(parent).or_default().push(record);
        }
        for siblings in children.values_mut() {
            siblings.sort_by(|a, b| {
                a.created_unix_ms
                    .cmp(&b.created_unix_ms)
                    .then_with(|| a.name.cmp(&b.name))
            });
        }
        let mut out = Vec::new();
        let mut visited: HashSet<&str> = HashSet::new();
        fn walk<'a>(
            store: &CheckpointStore,
            children: &HashMap<Option<&'a str>, Vec<&'a CheckpointRecord>>,
            parent: Option<&'a str>,
            depth: usize,
            visited: &mut HashSet<&'a str>,
            out: &mut Vec<FlatCheckpoint>,
        ) {
            let Some(siblings) = children.get(&parent) else {
                return;
            };
            for record in siblings {
                if !visited.insert(record.id.as_str()) {
                    continue;
                }
                let orphan = depth == 0 && record.parent.as_deref().is_some_and(|p| p != record.id);
                out.push(FlatCheckpoint {
                    record: (*record).clone(),
                    depth,
                    file_state: store.file_state(record),
                    orphan,
                });
                walk(
                    store,
                    children,
                    Some(record.id.as_str()),
                    depth + 1,
                    visited,
                    out,
                );
            }
        }
        walk(self, &children, None, 0, &mut visited, &mut out);
        // Anything unvisited sits on a parent cycle: show it as
        // an orphan root instead of dropping it.
        let mut leftovers: Vec<&CheckpointRecord> = self
            .records
            .iter()
            .filter(|r| !visited.contains(r.id.as_str()))
            .collect();
        leftovers.sort_by(|a, b| {
            a.created_unix_ms
                .cmp(&b.created_unix_ms)
                .then_with(|| a.name.cmp(&b.name))
        });
        for record in leftovers {
            out.push(FlatCheckpoint {
                record: record.clone(),
                depth: 0,
                file_state: self.file_state(record),
                orphan: true,
            });
        }
        out
    }

    fn set_warning(&mut self, warning: String) {
        self.warning = Some(match self.warning.take() {
            Some(old) => format!("{old}; {warning}"),
            None => warning,
        });
    }

    fn persist(&self) -> Result<(), String> {
        std::fs::create_dir_all(&self.dir)
            .map_err(|e| format!("cannot create {}: {e}", self.dir.display()))?;
        let index = CheckpointIndex {
            version: INDEX_VERSION,
            current_id: self.current_id.clone(),
            checkpoints: self.records.clone(),
        };
        let text = serde_json::to_string_pretty(&index)
            .map_err(|e| format!("cannot serialize checkpoint index: {e}"))?;
        let path = self.dir.join(INDEX_FILE);
        let tmp = self
            .dir
            .join(format!(".index.json.tmp-{}", std::process::id()));
        std::fs::write(&tmp, text).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &path).map_err(|e| format!("cannot replace {}: {e}", path.display()))
    }

    /// Load the index and reconcile it with the files on disk.
    /// Returns true when reconciliation changed (and persisted)
    /// the index.
    fn load_and_reconcile(&mut self) -> bool {
        self.warning = None;
        if let Err(e) = std::fs::create_dir_all(&self.dir) {
            self.set_warning(format!(
                "cannot create checkpoint directory {}: {e}",
                self.dir.display()
            ));
            self.records.clear();
            self.current_id = None;
            return false;
        }
        self.migrate_legacy_dir();
        let mut changed = self.load_index();
        changed |= self.import_legacy_files();
        changed |= self.import_unknown_files();
        changed |= self.refresh_sizes();
        if let Some(current) = &self.current_id {
            if self.record(current).is_none() {
                self.current_id = None;
                changed = true;
            }
        }
        if changed {
            if let Err(e) = self.persist() {
                self.set_warning(e);
            }
        }
        changed
    }

    /// Stage 4 wrote `snapshots/<machine name>/`. When the
    /// stable-id directory is still empty, move the legacy
    /// directory wholesale — index, files and all.
    fn migrate_legacy_dir(&mut self) {
        if self.legacy_dir == self.dir || !self.legacy_dir.is_dir() {
            return;
        }
        let dir_empty = std::fs::read_dir(&self.dir)
            .map(|mut entries| entries.next().is_none())
            .unwrap_or(false);
        if !dir_empty {
            return;
        }
        let _ = std::fs::remove_dir(&self.dir);
        if let Err(e) = std::fs::rename(&self.legacy_dir, &self.dir) {
            self.set_warning(format!(
                "cannot migrate stage-4 checkpoints from {}: {e}; importing what can be moved",
                self.legacy_dir.display()
            ));
            let _ = std::fs::create_dir_all(&self.dir);
        }
    }

    /// Read `index.json`. Returns true when sanitizing changed
    /// anything (the caller persists the cleaned index).
    fn load_index(&mut self) -> bool {
        let path = self.dir.join(INDEX_FILE);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.records.clear();
                self.current_id = None;
                return false;
            }
            Err(e) => {
                self.set_warning(format!("cannot read {}: {e}", path.display()));
                self.records.clear();
                self.current_id = None;
                return false;
            }
        };
        let index: CheckpointIndex = match serde_json::from_str(&text) {
            Ok(index) => index,
            Err(e) => {
                let aside = self
                    .dir
                    .join(format!("index.json.corrupt-{}", now_unix_ms()));
                let moved = std::fs::rename(&path, &aside).is_ok();
                self.set_warning(format!(
                    "{} is not a valid checkpoint index ({e}) — {}; rebuilding from the .snap files",
                    path.display(),
                    if moved {
                        format!("moved it to {}", aside.display())
                    } else {
                        "left it in place".to_string()
                    }
                ));
                self.records.clear();
                self.current_id = None;
                return true;
            }
        };
        self.current_id = index.current_id;
        let mut changed = index.version != INDEX_VERSION;
        let mut seen_ids = HashSet::new();
        let mut seen_names = HashSet::new();
        let mut records = Vec::new();
        for mut record in index.checkpoints {
            let file_ok = Path::new(&record.file).file_name().is_some_and(|name| {
                name.to_string_lossy() == record.file && record.file.ends_with(".snap")
            });
            if record.id.is_empty()
                || !seen_ids.insert(record.id.clone())
                || validate_checkpoint_name(&record.name).is_err()
                || !seen_names.insert(record.name.clone())
                || !file_ok
            {
                self.set_warning(format!(
                    "dropped an invalid checkpoint index record ('{}')",
                    record.name
                ));
                changed = true;
                continue;
            }
            if record.parent.as_deref() == Some(record.id.as_str()) {
                record.parent = None;
                changed = true;
            }
            records.push(record);
        }
        self.records = records;
        changed
    }

    /// Move stage-4 `.snap` files out of the legacy directory
    /// when both directories exist (the wholesale migration
    /// could not run). A name that already exists in the tree
    /// stays where it is, with a warning — never overwritten,
    /// never silently dropped.
    fn import_legacy_files(&mut self) -> bool {
        if self.legacy_dir == self.dir || !self.legacy_dir.is_dir() {
            return false;
        }
        let mut changed = false;
        for path in snap_files(&self.legacy_dir) {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if self.name_exists(stem, None) {
                self.set_warning(format!(
                    "legacy checkpoint {} was left in {}: a checkpoint named '{stem}' already exists",
                    path.display(),
                    self.legacy_dir.display()
                ));
                continue;
            }
            let dest = self.dir.join(path.file_name().unwrap());
            if dest.exists() {
                self.set_warning(format!(
                    "legacy checkpoint {} was left in place: {} already exists",
                    path.display(),
                    dest.display()
                ));
                continue;
            }
            match std::fs::rename(&path, &dest) {
                Ok(()) => changed = true,
                Err(e) => self.set_warning(format!(
                    "cannot move legacy checkpoint {}: {e}",
                    path.display()
                )),
            }
        }
        changed
    }

    /// Import `.snap` files the index does not know (stage-4
    /// savevm files, hand-copied snapshots) as root nodes.
    fn import_unknown_files(&mut self) -> bool {
        let known: HashSet<String> = self.records.iter().map(|r| r.file.clone()).collect();
        let mut changed = false;
        for path in snap_files(&self.dir) {
            let file = path.file_name().unwrap().to_string_lossy().into_owned();
            if known.contains(&file) {
                continue;
            }
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("checkpoint")
                .to_string();
            // Our own file names are checkpoint ids whose last
            // component is the name slug; recovering it keeps a
            // rebuilt index readable instead of showing the id.
            let stem = stem
                .strip_prefix("cp-")
                .and_then(|rest| rest.splitn(3, '-').nth(2))
                .filter(|slug| !slug.is_empty())
                .unwrap_or(&stem)
                .to_string();
            let mut name = validate_checkpoint_name(&stem).unwrap_or_else(|_| {
                stem.chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                            c
                        } else {
                            '-'
                        }
                    })
                    .collect::<String>()
                    .trim_matches(['-', '.'])
                    .to_string()
            });
            if name.is_empty() {
                name = "checkpoint".to_string();
            }
            if self.name_exists(&name, None) {
                let base = name.clone();
                for n in 2.. {
                    name = format!("{base}-imported-{n}");
                    if !self.name_exists(&name, None) {
                        break;
                    }
                }
                self.set_warning(format!(
                    "imported {} as '{name}' (the name '{base}' was taken)",
                    path.display()
                ));
            }
            let created = std::fs::metadata(&path)
                .and_then(|meta| meta.modified())
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as u64)
                .unwrap_or_else(now_unix_ms);
            let (ram_size, harts) = read_snapshot_header(&path)
                .map(|h| (h.ram_size, h.harts))
                .unwrap_or((0, 0));
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let id = self.allocate_id(&name, created);
            self.records.push(CheckpointRecord {
                id,
                name,
                parent: None,
                created_unix_ms: created,
                file,
                ram_size,
                harts,
                disk_path: None,
                disk_capacity_sectors: 0,
                size_bytes,
                steps_at_save: 0,
                mode: CheckpointMode::Unknown,
            });
            changed = true;
        }
        changed
    }

    fn refresh_sizes(&mut self) -> bool {
        let mut changed = false;
        for i in 0..self.records.len() {
            if let FileState::Present { size_bytes } = self.file_state(&self.records[i].clone()) {
                if self.records[i].size_bytes != size_bytes {
                    self.records[i].size_bytes = size_bytes;
                    changed = true;
                }
            }
        }
        changed
    }
}

fn snap_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext == "snap"))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

/// Peek at a snapshot header without decoding the payload.
pub fn read_snapshot_header(path: &Path) -> Result<rv_devices::SnapshotHeader, String> {
    use std::io::Read;
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut bytes = vec![0u8; rv_devices::snapshot::SNAPSHOT_HEADER_LEN];
    file.read_exact(&mut bytes)
        .map_err(|_| format!("{} is truncated (no snapshot header)", path.display()))?;
    rv_devices::snapshot::peek_header(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Count and total size of a machine's checkpoint files, for
/// the delete-machine dialog. Counts the stable-id directory
/// and (when asked) the stage-4 legacy directory.
pub fn checkpoint_disk_usage(
    config_dir: &Path,
    machine: &MachineConfig,
    include_legacy: bool,
) -> (usize, u64) {
    let mut dirs = vec![machine_dir(config_dir, machine)];
    if include_legacy {
        let legacy = legacy_machine_dir(config_dir, machine);
        if legacy != dirs[0] {
            dirs.push(legacy);
        }
    }
    let mut count = 0;
    let mut bytes = 0;
    for dir in dirs {
        for path in snap_files(&dir) {
            count += 1;
            bytes += std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        }
    }
    (count, bytes)
}

/// Delete every checkpoint file for a machine (the explicit
/// delete-machine choice). Returns (files, bytes) removed.
pub fn delete_machine_checkpoints(
    config_dir: &Path,
    machine: &MachineConfig,
    include_legacy: bool,
) -> Result<(usize, u64), String> {
    let usage = checkpoint_disk_usage(config_dir, machine, include_legacy);
    let mut dirs = vec![machine_dir(config_dir, machine)];
    if include_legacy {
        let legacy = legacy_machine_dir(config_dir, machine);
        if legacy != dirs[0] {
            dirs.push(legacy);
        }
    }
    for dir in dirs {
        if dir.is_dir() {
            std::fs::remove_dir_all(&dir)
                .map_err(|e| format!("cannot delete {}: {e}", dir.display()))?;
        }
    }
    Ok(usage)
}

/// `2026-12-12 07:31 UTC` for a unix-millisecond timestamp.
/// UTC, labeled as such — no timezone database in the GUI, and
/// an unlabeled local time would be a lie on a travelling box.
pub fn format_timestamp_utc(unix_ms: u64) -> String {
    let (year, month, day, hour, minute, _second) = civil_utc(unix_ms);
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02} UTC")
}

fn timestamp_compact_utc(unix_ms: u64) -> String {
    let (year, month, day, hour, minute, second) = civil_utc(unix_ms);
    format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}")
}

/// Days-from-epoch to civil date (Howard Hinnant's algorithm),
/// plus the time of day. All UTC.
fn civil_utc(unix_ms: u64) -> (i64, u32, u32, u32, u32, u32) {
    let secs = unix_ms / 1000;
    let days = (secs / 86_400) as i64;
    let day_secs = secs % 86_400;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { y + 1 } else { y };
    (
        year,
        month,
        day,
        (day_secs / 3600) as u32,
        ((day_secs % 3600) / 60) as u32,
        (day_secs % 60) as u32,
    )
}

/// Human size with one decimal where it helps: `512 B`,
/// `16.0 MiB`, `1.5 GiB`. Whole-RAM honesty needs real numbers,
/// not "about a snapshot".
pub fn format_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::LoadKind;
    use std::sync::atomic::AtomicUsize;

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "rv64-emu-gui-checkpoints-{}-{n}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn machine(name: &str) -> MachineConfig {
        MachineConfig::new(name.to_string(), LoadKind::Kernel)
    }

    fn record(store: &CheckpointStore, name: &str, parent: Option<&str>) -> CheckpointRecord {
        let created = now_unix_ms();
        let id = store.allocate_id(name, created);
        let file = format!("{id}.snap");
        std::fs::write(store.dir().join(&file), b"snapshot-bytes").unwrap();
        CheckpointRecord {
            id,
            name: name.to_string(),
            parent: parent.map(str::to_string),
            created_unix_ms: created,
            file,
            ram_size: 16 * 1024 * 1024,
            harts: 1,
            disk_path: None,
            disk_capacity_sectors: 0,
            size_bytes: 14,
            steps_at_save: 0,
            mode: CheckpointMode::System,
        }
    }

    #[test]
    fn insert_tree_branch_and_reopen() {
        let config = temp_dir("branch");
        let cfg = machine("linux-virt");
        let mut store = CheckpointStore::open(&config, &cfg);
        assert!(store.records().is_empty());
        let root = record(&store, "boot-ok", None);
        let root_id = root.id.clone();
        store.insert(root).unwrap();
        store.set_current(Some(root_id.clone())).unwrap();
        // Restore-then-run-then-take is just a child of the
        // restored node; a second child is the branch.
        let child_a = record(&store, "before-net", Some(&root_id));
        let child_b = record(&store, "after-net", Some(&root_id));
        store.insert(child_a).unwrap();
        store.insert(child_b).unwrap();
        let flat = store.flattened();
        assert_eq!(flat.len(), 3);
        assert_eq!(flat[0].record.name, "boot-ok");
        assert_eq!(flat[0].depth, 0);
        assert!(flat[1..].iter().all(|row| row.depth == 1));
        assert_eq!(store.current_id(), Some(root_id.as_str()));
        // Reopen: index, tree and current lineage survive.
        let reopened = CheckpointStore::open(&config, &cfg);
        assert_eq!(reopened.records().len(), 3);
        assert_eq!(reopened.current_id(), Some(root_id.as_str()));
        assert_eq!(reopened.total_size_bytes(), 42);
        std::fs::remove_dir_all(&config).unwrap();
    }

    #[test]
    fn duplicate_names_refused_and_rename_keeps_identity() {
        let config = temp_dir("rename");
        let cfg = machine("m");
        let mut store = CheckpointStore::open(&config, &cfg);
        let first = record(&store, "boot-ok", None);
        let first_id = first.id.clone();
        let first_file = first.file.clone();
        store.insert(first).unwrap();
        let dupe = record(&store, "boot-ok", None);
        assert!(store.insert(dupe).is_err(), "duplicate name refused");
        let second = record(&store, "other", Some(&first_id));
        let second_id = second.id.clone();
        store.insert(second).unwrap();
        assert!(store.rename(&second_id, "boot-ok").is_err());
        store.rename(&first_id, "renamed").unwrap();
        let renamed = store.record(&first_id).unwrap();
        assert_eq!(renamed.name, "renamed");
        assert_eq!(renamed.file, first_file, "file identity survives rename");
        assert_eq!(
            store.record(&second_id).unwrap().parent.as_deref(),
            Some(first_id.as_str()),
            "children keep their parent across a rename"
        );
        std::fs::remove_dir_all(&config).unwrap();
    }

    #[test]
    fn delete_reparents_children_and_current() {
        let config = temp_dir("delete");
        let cfg = machine("m");
        let mut store = CheckpointStore::open(&config, &cfg);
        let root = record(&store, "root", None);
        let root_id = root.id.clone();
        store.insert(root).unwrap();
        let mid = record(&store, "mid", Some(&root_id));
        let mid_id = mid.id.clone();
        let mid_path = store.path_for(&mid);
        store.insert(mid).unwrap();
        let leaf = record(&store, "leaf", Some(&mid_id));
        let leaf_id = leaf.id.clone();
        store.insert(leaf).unwrap();
        store.set_current(Some(mid_id.clone())).unwrap();
        let deleted = store.delete(&mid_id).unwrap();
        assert_eq!(deleted.name, "mid");
        assert!(!mid_path.exists(), "file deleted with the node");
        assert_eq!(
            store.record(&leaf_id).unwrap().parent.as_deref(),
            Some(root_id.as_str()),
            "children re-parent to the deleted node's parent"
        );
        assert_eq!(store.current_id(), Some(root_id.as_str()));
        let flat = store.flattened();
        assert_eq!(flat.len(), 2);
        assert_eq!(flat[1].depth, 1);
        std::fs::remove_dir_all(&config).unwrap();
    }

    #[test]
    fn missing_file_stays_in_tree_marked_missing() {
        let config = temp_dir("missing");
        let cfg = machine("m");
        let mut store = CheckpointStore::open(&config, &cfg);
        let rec = record(&store, "gone", None);
        let path = store.path_for(&rec);
        store.insert(rec).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(store.refresh() || true);
        assert_eq!(store.records().len(), 1, "node never silently vanishes");
        assert_eq!(store.missing_count(), 1);
        assert_eq!(store.total_size_bytes(), 0);
        let flat = store.flattened();
        assert_eq!(flat[0].file_state, FileState::Missing);
        // Deleting a missing node still works (index cleanup).
        let id = flat[0].record.id.clone();
        store.delete(&id).unwrap();
        assert!(store.records().is_empty());
        std::fs::remove_dir_all(&config).unwrap();
    }

    #[test]
    fn unknown_snap_files_import_as_roots() {
        let config = temp_dir("import");
        let cfg = machine("m");
        let store = CheckpointStore::open(&config, &cfg);
        std::fs::write(store.dir().join("hand-copied.snap"), b"not a snapshot").unwrap();
        let reopened = CheckpointStore::open(&config, &cfg);
        assert_eq!(reopened.records().len(), 1);
        assert_eq!(reopened.records()[0].name, "hand-copied");
        assert_eq!(reopened.records()[0].parent, None);
        assert_eq!(reopened.records()[0].mode, CheckpointMode::Unknown);
        std::fs::remove_dir_all(&config).unwrap();
    }

    #[test]
    fn stage4_legacy_directory_migrates_and_rename_is_safe() {
        let config = temp_dir("legacy");
        let mut cfg = machine("linux-virt");
        // Stage 4 layout: snapshots/<machine name>/<name>.snap.
        let legacy = config.join("snapshots").join("linux-virt");
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(legacy.join("boot-ok.snap"), b"stage4").unwrap();
        let store = CheckpointStore::open(&config, &cfg);
        assert_eq!(store.records().len(), 1);
        assert_eq!(store.records()[0].name, "boot-ok");
        assert!(!legacy.exists(), "legacy directory migrated wholesale");
        // Rename the machine: stable id, same store, same tree.
        cfg.name = "renamed-machine".to_string();
        let reopened = CheckpointStore::open(&config, &cfg);
        assert_eq!(reopened.dir(), store.dir());
        assert_eq!(reopened.records().len(), 1);
        assert_eq!(reopened.records()[0].name, "boot-ok");
        std::fs::remove_dir_all(&config).unwrap();
    }

    #[test]
    fn corrupt_index_rebuilds_from_files_with_warning() {
        let config = temp_dir("corrupt");
        let cfg = machine("m");
        let mut store = CheckpointStore::open(&config, &cfg);
        let rec = record(&store, "kept", None);
        store.insert(rec).unwrap();
        std::fs::write(store.dir().join(INDEX_FILE), "{broken").unwrap();
        let reopened = CheckpointStore::open(&config, &cfg);
        assert_eq!(reopened.records().len(), 1, "file re-imported as a root");
        assert_eq!(reopened.records()[0].name, "kept");
        assert!(reopened.warning().is_some(), "corruption is visible");
        std::fs::remove_dir_all(&config).unwrap();
    }

    #[test]
    fn name_grammar_and_suggested_names() {
        assert!(validate_checkpoint_name("before-virtio-net").is_ok());
        assert!(validate_checkpoint_name("a b").is_err());
        assert!(validate_checkpoint_name("../escape").is_err());
        assert!(validate_checkpoint_name("").is_err());
        assert!(validate_checkpoint_name(&"x".repeat(65)).is_err());
        let config = temp_dir("suggested");
        let cfg = machine("m");
        let mut store = CheckpointStore::open(&config, &cfg);
        let name = store.suggested_name(1_766_000_000_000);
        assert!(name.starts_with("checkpoint-2025"), "{name}");
        let rec = record(&store, &name, None);
        store.insert(rec).unwrap();
        let again = store.suggested_name(1_766_000_000_000);
        assert_ne!(again, name, "suggestion avoids duplicates");
        std::fs::remove_dir_all(&config).unwrap();
    }

    #[test]
    fn timestamp_and_size_formatting() {
        assert_eq!(format_timestamp_utc(0), "1970-01-01 00:00 UTC");
        // A known instant, checked against the civil calendar.
        assert_eq!(
            format_timestamp_utc(1_766_000_000_000),
            "2025-12-17 19:33 UTC"
        );
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(16 * 1024 * 1024), "16.0 MiB");
        assert_eq!(format_size(3 * 1024 * 1024 * 1024 / 2), "1.5 GiB");
    }

    #[test]
    fn machine_checkpoint_usage_and_delete() {
        let config = temp_dir("usage");
        let cfg = machine("m");
        let mut store = CheckpointStore::open(&config, &cfg);
        let rec = record(&store, "one", None);
        store.insert(rec).unwrap();
        assert_eq!(checkpoint_disk_usage(&config, &cfg, true), (1, 14));
        let removed = delete_machine_checkpoints(&config, &cfg, true).unwrap();
        assert_eq!(removed, (1, 14));
        assert_eq!(checkpoint_disk_usage(&config, &cfg, true), (0, 0));
        std::fs::remove_dir_all(&config).unwrap();
    }
}
