//! The New Machine wizard: the project's stepped create flow
//! (2026-12-12): "after name machine should then ask and use
//! a file picker for the kernel then next the storage and a
//! file picker or to create a disk image then next there
//! should be options to select harts and ram then save".
//!
//! Four steps in exactly that order — Name, Kernel, Storage,
//! Harts + RAM — then Save. Steps 2–4 are skippable: Continue
//! with nothing picked creates the machine bare, and
//! everything stays editable later in Hardware. Back
//! preserves everything entered so far. The wizard is
//! kernel-centric as specified: the new machine defaults to
//! the Linux kernel kind, and the user/bare-metal kinds stay
//! reachable in Hardware → Boot after creation.
//!
//! The one side effect before Save is creating a disk image
//! in the storage step. That file is tracked
//! ([`Wizard::created_disk`]) and is deleted again if the
//! wizard is cancelled, if different storage is chosen, or
//! if a replacement image is created — it only survives when
//! it is the chosen disk at Save. The storage step says so
//! in the UI; nothing is silently orphaned.
//!
//! This module is the state machine and the disk-image
//! creation; rendering and message routing live in the shell
//! (`app.rs`), reusing the Hardware editors' logic
//! (`host_ram`, the Browse picker task) rather than forking
//! it.

use std::path::{Path, PathBuf};

use crate::host_ram;
use crate::machine::{self, LoadKind, Machine, MachineConfig};

/// One wizard step. Order is the project spec; membership is
/// data ([`WizardStep::ALL`]) for the step indicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WizardStep {
    #[default]
    Name,
    Kernel,
    Storage,
    HartsRam,
}

impl WizardStep {
    pub const ALL: &[WizardStep] = &[
        WizardStep::Name,
        WizardStep::Kernel,
        WizardStep::Storage,
        WizardStep::HartsRam,
    ];

    /// 1-based position for "Step N of 4".
    pub fn number(self) -> usize {
        Self::ALL.iter().position(|&s| s == self).unwrap() + 1
    }

    pub fn title(self) -> &'static str {
        match self {
            WizardStep::Name => "Name your machine",
            WizardStep::Kernel => "Kernel",
            WizardStep::Storage => "Storage",
            WizardStep::HartsRam => "Harts and RAM",
        }
    }

    /// The following wizard step, or `None` on the last one
    /// (where the dialog's primary button becomes Save).
    pub fn next(self) -> Option<WizardStep> {
        Self::ALL.get(self.number()).copied()
    }

    /// The previous wizard step, or `None` on the first one
    /// (where Back is disabled); entered values are kept.
    pub fn back(self) -> Option<WizardStep> {
        self.number()
            .checked_sub(2)
            .and_then(|i| Self::ALL.get(i).copied())
    }

    /// Whether this is the final step before Save.
    pub fn is_last(self) -> bool {
        self.next().is_none()
    }
}

/// How the storage step provides the machine's disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageMode {
    /// No disk: the virtio-blk slot stays empty (the skip).
    #[default]
    None,
    /// An existing image, picked or typed.
    Existing,
    /// A new image created by the wizard.
    Create,
}

impl StorageMode {
    pub const ALL: &[StorageMode] = &[
        StorageMode::None,
        StorageMode::Existing,
        StorageMode::Create,
    ];

    pub fn label(self) -> &'static str {
        match self {
            StorageMode::None => "No disk",
            StorageMode::Existing => "Existing image",
            StorageMode::Create => "Create new image",
        }
    }
}

/// Disk image sizes the create step offers, in MiB.
pub const DISK_SIZE_STEPS_MB: &[u64] = &[64, 128, 256, 512, 1024, 2048, 4096, 8192];

/// Dropdown labels for [`DISK_SIZE_STEPS_MB`], same order
/// (a test pins them to [`size_label`]).
pub const DISK_SIZE_LABELS: &[&str] = &[
    "64 MiB", "128 MiB", "256 MiB", "512 MiB", "1 GiB", "2 GiB", "4 GiB", "8 GiB",
];

/// Default create size: 512 MiB, the size of the reference BusyBox
/// rootfs image.
pub const DISK_DEFAULT_MB: u64 = 512;

/// A disk image the wizard created this session. Tracked so
/// cancel / different-storage / replacement can delete it
/// again instead of orphaning it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreatedDisk {
    pub path: PathBuf,
    pub size_mb: u64,
}

/// Create a raw disk image of exactly `size_mb` MiB at
/// `path`.
///
/// Honest creation: the parent directory is created if
/// needed, the file itself is opened with `create_new` so an
/// existing file is refused and never overwritten, and the
/// length is set with `set_len` — sparse on filesystems that
/// support it, reading back as zeros either way, which is
/// what a fresh raw image is. The final size is verified
/// from metadata before success is reported. Any failure
/// after the file exists removes the partial file, so a
/// failed create leaves nothing behind.
pub fn create_disk_image(path: &Path, size_mb: u64) -> Result<CreatedDisk, String> {
    if size_mb == 0 {
        return Err("disk image size must not be zero".to_string());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                format!(
                    "{} already exists — refusing to overwrite it; pick another name",
                    path.display()
                )
            } else {
                format!("cannot create {}: {e}", path.display())
            }
        })?;
    let bytes = size_mb * 1024 * 1024;
    let finish = |file: std::fs::File| -> Result<(), String> {
        file.set_len(bytes).map_err(|e| {
            format!(
                "cannot size {} to {}: {e}",
                path.display(),
                size_label(size_mb)
            )
        })?;
        file.sync_all()
            .map_err(|e| format!("cannot flush {}: {e}", path.display()))?;
        drop(file);
        let actual = std::fs::metadata(path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
            .len();
        if actual != bytes {
            return Err(format!(
                "{} is {actual} bytes after creation, expected {bytes}",
                path.display()
            ));
        }
        Ok(())
    };
    if let Err(e) = finish(file) {
        // No half-created image left behind.
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(CreatedDisk {
        path: path.to_path_buf(),
        size_mb,
    })
}

/// Size label for disk steps: MiB/GiB like RAM labels.
pub fn size_label(mb: u64) -> String {
    host_ram::ram_label(mb)
}

/// Default disk file name from the machine name: lower-case
/// alphanumerics, `-` and `_` kept, everything else becomes
/// `-`, runs collapsed; never empty.
pub fn default_disk_name(machine_name: &str) -> String {
    let mut base = String::new();
    for c in machine_name.trim().chars() {
        let c = c.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() || c == '_' {
            base.push(c);
        } else if !base.ends_with('-') {
            base.push('-');
        }
    }
    let base = base.trim_matches('-');
    let base = if base.is_empty() { "disk" } else { base };
    format!("{base}.img")
}

/// The wizard's whole draft state. Nothing here touches the
/// machine list or the config file until Save; the only
/// filesystem effect is a created disk image, tracked in
/// `created_disk`.
#[derive(Debug, Clone)]
pub struct Wizard {
    pub step: WizardStep,
    pub name: String,
    pub kernel_path: String,
    pub storage_mode: StorageMode,
    /// Existing-image path (picked or typed).
    pub disk_path: String,
    /// Create-step file name (inside the disks directory).
    pub disk_name: String,
    /// The user typed in the disk-name field; stops the
    /// default-from-machine-name refresh.
    pub disk_name_edited: bool,
    /// Create-step size, MiB (one of [`DISK_SIZE_STEPS_MB`]).
    pub disk_size_mb: u64,
    /// Image created this session, if any.
    pub created_disk: Option<CreatedDisk>,
    pub harts: u32,
    pub ram_mb: u64,
    /// Visible refusal for the current step, if any.
    pub error: Option<String>,
}

impl Wizard {
    /// A fresh wizard on the name step, suggesting the first
    /// unused `machine-N` name like the old dialog did.
    pub fn new(machines: &[Machine]) -> Self {
        Self {
            step: WizardStep::Name,
            name: machine::suggested_name(machines),
            kernel_path: String::new(),
            storage_mode: StorageMode::None,
            disk_path: String::new(),
            disk_name: String::new(),
            disk_name_edited: false,
            disk_size_mb: DISK_DEFAULT_MB,
            created_disk: None,
            harts: 1,
            ram_mb: host_ram::RAM_DEFAULT_MB,
            error: None,
        }
    }

    /// Validate the current step and advance. Only the name
    /// step can refuse (empty/duplicate); steps 2–4 are
    /// skippable by design. On refusal the wizard stays put
    /// with `error` set for the UI.
    pub fn advance(&mut self, machines: &[Machine]) -> Result<(), String> {
        if self.step == WizardStep::Name {
            machine::validate_name(machines, &self.name, None).inspect_err(|e| {
                self.error = Some(e.clone());
            })?;
        }
        self.error = None;
        if let Some(next) = self.step.next() {
            self.step = next;
            if next == WizardStep::Storage && !self.disk_name_edited {
                // Default the new image's name from the machine
                // name as it stands when storage is reached.
                self.disk_name = default_disk_name(&self.name);
            }
        }
        Ok(())
    }

    /// Back one step; everything entered is preserved.
    pub fn back(&mut self) {
        if let Some(prev) = self.step.back() {
            self.step = prev;
            self.error = None;
        }
    }

    /// The disk path the saved machine will carry, from the
    /// storage choice as it stands. `Create` without a
    /// created image yet is no disk (the step is skippable;
    /// the UI says to press Create).
    pub fn chosen_disk_path(&self) -> String {
        match self.storage_mode {
            StorageMode::None => String::new(),
            StorageMode::Existing => self.disk_path.trim().to_string(),
            StorageMode::Create => self
                .created_disk
                .as_ref()
                .map(|d| d.path.to_string_lossy().into_owned())
                .unwrap_or_default(),
        }
    }

    /// The wizard-created image that must be deleted because
    /// it will not be the saved machine's disk: on cancel, or
    /// at Save when different storage was chosen. `None` when
    /// nothing was created or the created image is the chosen
    /// disk and Save is proceeding.
    pub fn disk_to_delete(&self, saving: bool) -> Option<PathBuf> {
        let created = self.created_disk.as_ref()?;
        if saving && self.storage_mode == StorageMode::Create {
            None
        } else {
            Some(created.path.clone())
        }
    }

    /// Create the disk image in `disks_dir` from the create
    /// step's name/size. A previously created image from this
    /// session is deleted first (it was never attached to
    /// anything); if creation then fails, the wizard holds no
    /// created image and the error is visible — never a
    /// half-created machine or a silently kept file.
    pub fn create_disk(&mut self, disks_dir: &Path) -> Result<CreatedDisk, String> {
        let name = self.disk_name.trim();
        if name.is_empty() {
            let e = "disk image name must not be empty".to_string();
            self.error = Some(e.clone());
            return Err(e);
        }
        if name.contains('/') || name.contains('\\') || name == "." || name == ".." {
            let e = format!(
                "disk image name '{name}' must be a plain file name — it is created in {}",
                disks_dir.display()
            );
            self.error = Some(e.clone());
            return Err(e);
        }
        if let Some(old) = self.created_disk.take() {
            // Replacement: the old image was ours and unattached.
            let _ = std::fs::remove_file(&old.path);
        }
        let path = disks_dir.join(name);
        match create_disk_image(&path, self.disk_size_mb) {
            Ok(created) => {
                self.error = None;
                self.created_disk = Some(created.clone());
                Ok(created)
            }
            Err(e) => {
                self.error = Some(e.clone());
                Err(e)
            }
        }
    }

    /// The machine config Save creates: exactly the chosen
    /// settings over the defaults, Linux kernel kind as the
    /// flow specifies.
    pub fn config(&self) -> MachineConfig {
        let mut cfg = MachineConfig::new(self.name.trim().to_string(), LoadKind::Kernel);
        cfg.kernel_path = self.kernel_path.trim().to_string();
        cfg.disk_path = self.chosen_disk_path();
        cfg.harts = self.harts.clamp(1, 16);
        cfg.ram_mb = self.ram_mb;
        cfg
    }

    /// One-line summary of the choices, for the last step so
    /// Save is an informed click.
    pub fn summary(&self) -> String {
        let kernel = if self.kernel_path.trim().is_empty() {
            "no kernel yet".to_string()
        } else {
            self.kernel_path.trim().to_string()
        };
        let disk = match self.storage_mode {
            StorageMode::None => "no disk".to_string(),
            StorageMode::Existing => {
                if self.disk_path.trim().is_empty() {
                    "no disk".to_string()
                } else {
                    self.disk_path.trim().to_string()
                }
            }
            StorageMode::Create => match &self.created_disk {
                Some(d) => format!("{} ({}, new)", d.path.display(), size_label(d.size_mb)),
                None => "no disk (image not created)".to_string(),
            },
        };
        let harts = if self.harts == 1 {
            "1 hart".to_string()
        } else {
            format!("{} harts", self.harts)
        };
        format!(
            "{} · kernel: {kernel} · disk: {disk} · {harts} · {} RAM",
            self.name.trim(),
            host_ram::ram_label(self.ram_mb)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "rv64-emu-gui-wizard-test-{}-{n}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn machines() -> Vec<Machine> {
        vec![Machine::new(MachineConfig::new(
            "machine-1".to_string(),
            LoadKind::Kernel,
        ))]
    }

    #[test]
    fn step_order_is_joels_flow() {
        let titles: Vec<&str> = WizardStep::ALL.iter().map(|s| s.title()).collect();
        assert_eq!(
            titles,
            ["Name your machine", "Kernel", "Storage", "Harts and RAM"]
        );
        let mut step = WizardStep::Name;
        let mut seen = vec![step];
        while let Some(next) = step.next() {
            step = next;
            seen.push(step);
        }
        assert_eq!(seen.len(), 4);
        assert!(step.is_last());
        // And back down again.
        while let Some(prev) = step.back() {
            step = prev;
        }
        assert_eq!(step, WizardStep::Name);
    }

    #[test]
    fn advance_validates_name_and_back_preserves_everything() {
        let machines = machines();
        let mut w = Wizard::new(&machines);
        assert_eq!(w.name, "machine-2", "suggested name skips taken ones");
        // Duplicate name: refused, stays on step 1 with error.
        w.name = "machine-1".to_string();
        assert!(w.advance(&machines).is_err());
        assert_eq!(w.step, WizardStep::Name);
        assert!(w.error.is_some());
        // Empty name: refused too.
        w.name = "   ".to_string();
        assert!(w.advance(&machines).is_err());
        assert_eq!(w.step, WizardStep::Name);
        // Valid: advances, error clears.
        w.name = "linux-virt".to_string();
        w.advance(&machines).unwrap();
        assert_eq!(w.step, WizardStep::Kernel);
        assert!(w.error.is_none());
        // Fill later steps, walk back and forth: nothing lost.
        w.kernel_path = "/path/Image".to_string();
        w.advance(&machines).unwrap();
        assert_eq!(w.step, WizardStep::Storage);
        assert_eq!(w.disk_name, "linux-virt.img", "default from machine name");
        w.storage_mode = StorageMode::Existing;
        w.disk_path = "/path/rootfs.img".to_string();
        w.advance(&machines).unwrap();
        w.harts = 4;
        w.ram_mb = 512;
        w.back();
        w.back();
        w.back();
        assert_eq!(w.step, WizardStep::Name);
        assert_eq!(w.name, "linux-virt");
        assert_eq!(w.kernel_path, "/path/Image");
        assert_eq!(w.disk_path, "/path/rootfs.img");
        assert_eq!(w.harts, 4);
        assert_eq!(w.ram_mb, 512);
        // Forward again to the end.
        w.advance(&machines).unwrap();
        w.advance(&machines).unwrap();
        w.advance(&machines).unwrap();
        assert_eq!(w.step, WizardStep::HartsRam);
        assert!(w.step.is_last());
    }

    #[test]
    fn skipping_everything_saves_a_bare_kernel_machine() {
        let machines = machines();
        let mut w = Wizard::new(&machines);
        w.name = "bare".to_string();
        for _ in 0..3 {
            w.advance(&machines).unwrap();
        }
        let cfg = w.config();
        assert_eq!(cfg.name, "bare");
        assert_eq!(cfg.kind, LoadKind::Kernel);
        assert_eq!(cfg.kernel_path, "");
        assert_eq!(cfg.disk_path, "");
        assert_eq!(cfg.harts, 1);
        assert_eq!(cfg.ram_mb, host_ram::RAM_DEFAULT_MB);
        assert_eq!(
            cfg.bootargs,
            "earlycon=uart8250,mmio,0x10000000 console=ttyS0 console=hvc0"
        );
    }

    #[test]
    fn config_carries_exactly_the_chosen_settings() {
        let machines = machines();
        let mut w = Wizard::new(&machines);
        w.name = "  linux-virt  ".to_string();
        w.kernel_path = "  /path/Image  ".to_string();
        w.storage_mode = StorageMode::Existing;
        w.disk_path = " /path/rootfs.img ".to_string();
        w.harts = 4;
        w.ram_mb = 2048;
        let cfg = w.config();
        assert_eq!(cfg.name, "linux-virt", "name trimmed");
        assert_eq!(cfg.kernel_path, "/path/Image");
        assert_eq!(cfg.disk_path, "/path/rootfs.img");
        assert_eq!(cfg.harts, 4);
        assert_eq!(cfg.ram_mb, 2048);
        // Harts clamp to the emulator's range.
        w.harts = 99;
        assert_eq!(w.config().harts, 16);
    }

    #[test]
    fn create_disk_image_makes_a_real_file_of_the_right_size() {
        let dir = temp_dir("create");
        let path = dir.join("nested").join("disk.img");
        let created = create_disk_image(&path, 64).unwrap();
        assert_eq!(created.path, path);
        assert_eq!(created.size_mb, 64);
        let meta = std::fs::metadata(&path).unwrap();
        assert_eq!(meta.len(), 64 * 1024 * 1024);
        // Reads back as zeros (sparse or not, a fresh raw image).
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.iter().all(|&b| b == 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn create_disk_image_refuses_to_overwrite() {
        let dir = temp_dir("overwrite");
        let path = dir.join("disk.img");
        std::fs::write(&path, b"precious").unwrap();
        let err = create_disk_image(&path, 64).unwrap_err();
        assert!(err.contains("already exists"), "{err}");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"precious",
            "existing file untouched"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn create_disk_image_failure_leaves_nothing() {
        let dir = temp_dir("failure");
        // Parent path is a file: directory creation must fail
        // and no image may appear.
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"x").unwrap();
        let path = blocker.join("disk.img");
        assert!(create_disk_image(&path, 64).is_err());
        assert!(!path.exists());
        // Zero size refused before touching the filesystem.
        let zero = dir.join("zero.img");
        assert!(create_disk_image(&zero, 0).is_err());
        assert!(!zero.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn wizard_create_replace_and_cleanup_rules() {
        let dir = temp_dir("lifecycle");
        let machines = machines();
        let mut w = Wizard::new(&machines);
        w.name = "linux-virt".to_string();
        w.advance(&machines).unwrap();
        w.advance(&machines).unwrap();
        w.storage_mode = StorageMode::Create;
        w.disk_size_mb = 64;
        let created = w.create_disk(&dir).unwrap();
        assert!(created.path.exists());
        assert_eq!(w.chosen_disk_path(), created.path.to_string_lossy());
        // Chosen at Save: kept. Cancel: deleted.
        assert_eq!(w.disk_to_delete(true), None);
        assert_eq!(w.disk_to_delete(false), Some(created.path.clone()));
        // Different storage chosen at Save: deleted, not orphaned.
        w.storage_mode = StorageMode::Existing;
        w.disk_path = "/elsewhere.img".to_string();
        assert_eq!(w.disk_to_delete(true), Some(created.path.clone()));
        assert_eq!(w.chosen_disk_path(), "/elsewhere.img");
        // Creating again replaces: old file gone, new one tracked.
        w.storage_mode = StorageMode::Create;
        w.disk_name = "second.img".to_string();
        let second = w.create_disk(&dir).unwrap();
        assert!(!created.path.exists(), "replaced image deleted");
        assert!(second.path.exists());
        assert_eq!(w.created_disk.as_ref().unwrap().path, second.path);
        // Bad names refused visibly, nothing created.
        w.disk_name = "../escape.img".to_string();
        assert!(w.create_disk(&dir).is_err());
        assert!(w.error.is_some());
        w.disk_name = "   ".to_string();
        assert!(w.create_disk(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn disk_size_labels_match_steps() {
        assert_eq!(DISK_SIZE_LABELS.len(), DISK_SIZE_STEPS_MB.len());
        for (label, &mb) in DISK_SIZE_LABELS.iter().zip(DISK_SIZE_STEPS_MB) {
            assert_eq!(*label, size_label(mb));
        }
        assert!(DISK_SIZE_STEPS_MB.contains(&DISK_DEFAULT_MB));
    }

    #[test]
    fn default_disk_name_sanitizes() {
        assert_eq!(default_disk_name("linux-virt"), "linux-virt.img");
        assert_eq!(default_disk_name("My Machine!"), "my-machine.img");
        assert_eq!(default_disk_name("rustos_2"), "rustos_2.img");
        assert_eq!(default_disk_name("!!!"), "disk.img");
        assert_eq!(default_disk_name(""), "disk.img");
    }
}
