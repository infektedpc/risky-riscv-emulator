//! Machines: the config schema, runtime state, and persistence.
//!
//! Stage 1 of the Risky GUI rebuild (spec:
//! `risky-gui-mockup.html` in the emulator goal folder). The GUI
//! is a machine manager now: a list of named machine configs in
//! the left rail, one of them active, at most one guest loaded
//! at a time. The data model is a list from day one so
//! simultaneous machines later are an extension, not a rewrite.
//!
//! The config schema is defined complete now — every field the
//! later stages need (Hardware device tree, Engine dropdown,
//! checkpoints) is already here, so no stage has to migrate the
//! file. Persistence is one JSON file under the XDG config dir,
//! versioned, tolerant of unknown fields (a newer GUI's file
//! still loads in an older one, minus the new fields) and of
//! missing fields (defaults fill in).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

static MACHINE_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// FNV-1a 64-bit hash, used to derive a machine's stable
/// id from its config so checkpoints survive renames.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A fresh stable machine id. This is an identity for local
/// files, not a security token: time + pid + counter + name is
/// ample, and loading also repairs duplicates defensively.
pub fn new_machine_id(name: &str) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let counter = MACHINE_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let seed = now
        ^ (u64::from(std::process::id()) << 32)
        ^ counter.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ fnv1a64(name.as_bytes());
    format!("m-{seed:016x}")
}

/// Deterministic id for a pre-stage-5 config with no id. It is
/// derived from the name only until the next persist; after
/// that the stored id is authoritative and rename-safe.
pub fn legacy_machine_id(name: &str) -> String {
    format!("legacy-{:016x}", fnv1a64(name.as_bytes()))
}

/// True when an id is safe to use as one path component.
pub fn valid_machine_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
}

/// Which kind of program a machine loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LoadKind {
    /// Linux user-mode ELF (no machine, no bus).
    User,
    /// Bare-metal ELF on the full machine (M-mode entry).
    System,
    /// Linux kernel (ELF vmlinux or flat Image) on the full
    /// machine, OpenSBI-style S-mode handoff. RustOS and RustV
    /// load this way too.
    #[default]
    Kernel,
}

impl LoadKind {
    /// Long label, as the old kind row showed it.
    pub fn label(self) -> &'static str {
        match self {
            LoadKind::User => "user mode",
            LoadKind::System => "bare-metal (system)",
            LoadKind::Kernel => "Linux kernel (system)",
        }
    }

    /// Short label for the machine rail and the kind selector.
    pub fn short_label(self) -> &'static str {
        match self {
            LoadKind::User => "User ELF",
            LoadKind::System => "Bare-metal ELF",
            LoadKind::Kernel => "Linux kernel",
        }
    }

    /// True when the guest runs on the full machine (has a bus,
    /// so disk / RAM / devices apply).
    pub fn is_system(self) -> bool {
        matches!(self, LoadKind::System | LoadKind::Kernel)
    }
}

/// Execution engine for system-mode guests.
///
/// Serialized kebab-case: `interpreter`, `jit`, `jit-diff`.
/// Older saved configs carry only the first two and still
/// load unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Engine {
    #[default]
    Interpreter,
    Jit,
    /// JIT with per-instruction lockstep checking against
    /// the interpreter. Only JIT-lowered integer
    /// instructions are checked; fallback blocks are not.
    /// Runs at interpreter speed or slower.
    JitDiff,
}

impl Engine {
    /// Dropdown order (the project mockup): Interpreter / JIT /
    /// JIT + diff.
    pub const ALL: [Engine; 3] = [Engine::Interpreter, Engine::Jit, Engine::JitDiff];

    pub const fn label(self) -> &'static str {
        match self {
            Engine::Interpreter => "Interpreter",
            Engine::Jit => "JIT",
            Engine::JitDiff => "JIT + diff",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Engine::Interpreter => 0,
            Engine::Jit => 1,
            Engine::JitDiff => 2,
        }
    }

    pub const fn from_index(index: usize) -> Engine {
        match index {
            1 => Engine::Jit,
            2 => Engine::JitDiff,
            _ => Engine::Interpreter,
        }
    }

    /// True when native JIT execution is requested (plain
    /// JIT or JIT + diff).
    pub fn is_jit(self) -> bool {
        matches!(self, Engine::Jit | Engine::JitDiff)
    }

    /// Whether this engine selection is JIT + diff, which
    /// the Performance pane uses to show the diff card.
    pub fn is_diff(self) -> bool {
        matches!(self, Engine::JitDiff)
    }

    /// Map the GUI Engine dropdown selection onto the
    /// system runner's execution engine.
    pub fn to_system(self) -> rv_devices::ExecutionEngine {
        match self {
            Engine::Interpreter => rv_devices::ExecutionEngine::Interpreter,
            Engine::Jit => rv_devices::ExecutionEngine::Jit,
            Engine::JitDiff => rv_devices::ExecutionEngine::JitDiff,
        }
    }

    /// Map the system runner's effective engine back onto
    /// the GUI selection, so the dropdown and status bar
    /// show what is actually running.
    pub fn from_system(engine: rv_devices::ExecutionEngine) -> Engine {
        match engine {
            rv_devices::ExecutionEngine::Interpreter => Engine::Interpreter,
            rv_devices::ExecutionEngine::Jit => Engine::Jit,
            rv_devices::ExecutionEngine::JitDiff => Engine::JitDiff,
        }
    }
}

/// virtio-net backend (slot 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum NetBackendCfg {
    /// Slirp-style peer: ARP + ICMP echo for 10.0.2.2.
    #[default]
    Gateway,
    /// Every TX frame echoed back byte-identical.
    Loopback,
}

impl NetBackendCfg {
    pub const fn label(self) -> &'static str {
        match self {
            NetBackendCfg::Gateway => "Gateway (10.0.2.2)",
            NetBackendCfg::Loopback => "Loopback",
        }
    }

    /// Map the Hardware pane's network-backend choice onto
    /// the virtio-net device backend.
    pub fn to_device(self) -> rv_devices::NetBackend {
        match self {
            NetBackendCfg::Gateway => rv_devices::NetBackend::Gateway,
            NetBackendCfg::Loopback => rv_devices::NetBackend::Loopback,
        }
    }
}

/// virtio-snd backend (slot 5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SoundBackendCfg {
    /// Count frames/bytes, produce no audio (the default).
    #[default]
    Sink,
    /// Dump PCM to a .wav file at this path.
    Wav(String),
}

impl SoundBackendCfg {
    /// Map the Hardware pane's sound settings onto the
    /// virtio-snd device backend.
    pub fn to_device(&self) -> rv_devices::SoundBackend {
        match self {
            SoundBackendCfg::Sink => rv_devices::SoundBackend::Sink,
            SoundBackendCfg::Wav(path) => rv_devices::SoundBackend::Wav(path.clone()),
        }
    }
}

/// The emulator's default virtio-net MAC, as config text.
pub fn default_mac_text() -> String {
    format_mac(rv_devices::VIRTIO_NET_DEFAULT_MAC)
}

/// `52:54:00:12:34:56` text for a MAC.
pub fn format_mac(mac: [u8; 6]) -> String {
    mac.iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(":")
}

/// Parse `xx:xx:xx:xx:xx:xx` MAC text (hex, either case).
pub fn parse_mac(text: &str) -> Result<[u8; 6], String> {
    let parts: Vec<&str> = text.trim().split(':').collect();
    if parts.len() != 6 {
        return Err(format!(
            "MAC address '{text}' must be six hex bytes separated by ':'"
        ));
    }
    let mut mac = [0u8; 6];
    for (i, part) in parts.iter().enumerate() {
        mac[i] = u8::from_str_radix(part, 16)
            .map_err(|_| format!("MAC address '{text}': '{part}' is not a hex byte"))?;
    }
    Ok(mac)
}

/// Default kernel command line for a new machine.
///
/// `earlycon=uart8250,mmio,0x10000000` makes the kernel
/// print to the Serial/UART from the earliest moment,
/// before any driver loads, so an early panic is visible
/// on the Serial tab instead of only in the kernel log
/// buffer. The explicit MMIO form is required: the DTB
/// `chosen` node carries bootargs only (no `stdout-path`
/// for bare `earlycon` to self-configure from), and the
/// address is risky's 16550-compatible UART
/// (`serial@10000000`, byte-wide registers, LSR THRE
/// always set, so the earlycon poll never blocks).
/// `earlycon=sbi` would also work — risky implements SBI
/// legacy putchar, which lands in the same UART output —
/// but the MMIO form is the standard QEMU-virt-style
/// choice and keeps firmware out of the per-char path.
/// Known Linux behaviour, not a bug: the earliest lines
/// may appear twice on Serial, once via earlycon and once
/// replayed when the real `ttyS0` console registers;
/// earlycon then hands over automatically.
///
/// Kernel messages then go to both the Serial/UART tab
/// (`ttyS0`) and the Console tab (virtio-console, `hvc0`),
/// so neither pane sits dark on a default Linux boot.
/// Order matters — Linux treats the LAST `console=` as
/// `/dev/console` — so `hvc0` is last and the Console
/// pane is primary (init/login land there) once the
/// guest's virtio-console driver registers, while `ttyS0`
/// still receives everything. A guest with no
/// virtio-console driver is unaffected: `hvc0` simply
/// never registers and the UART remains the working
/// console. Saved machine configs keep whatever bootargs
/// they already have — this default only seeds
/// new/default machines.
pub const DEFAULT_BOOTARGS: &str = "earlycon=uart8250,mmio,0x10000000 console=ttyS0 console=hvc0";

/// One machine's complete configuration. Every field is honored
/// at load time by the emulator thread (see
/// [`MachineConfig::settings`]); nothing here is decorative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MachineConfig {
    /// Stable identity for on-disk per-machine data (stage 5
    /// checkpoints). Renaming the machine never changes this,
    /// so its checkpoint tree cannot be orphaned by a rename.
    /// Older config files have no id; loading derives a
    /// deterministic legacy id from the name and the next
    /// persist makes it permanent.
    #[serde(default)]
    pub id: String,
    pub name: String,
    pub kind: LoadKind,
    /// ELF program path (user mode and bare-metal kinds).
    pub elf_path: String,
    /// Kernel path (Linux kernel kind).
    pub kernel_path: String,
    /// Optional initrd path (Linux kernel kind; empty = none).
    pub initrd_path: String,
    /// Optional disk image path (system kinds; empty = no disk,
    /// the virtio-blk slot stays empty).
    pub disk_path: String,
    /// Kernel command line (Linux kernel kind).
    pub bootargs: String,
    /// Guest RAM in MiB (system kinds).
    pub ram_mb: u64,
    /// Hart count, 1..=16 (system kinds).
    pub harts: u32,
    pub engine: Engine,
    pub net_backend: NetBackendCfg,
    /// virtio-net MAC as `xx:xx:xx:xx:xx:xx` text.
    pub net_mac: String,
    pub sound_backend: SoundBackendCfg,
}

impl Default for MachineConfig {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            kind: LoadKind::Kernel,
            elf_path: String::new(),
            kernel_path: String::new(),
            initrd_path: String::new(),
            disk_path: String::new(),
            bootargs: DEFAULT_BOOTARGS.to_string(),
            ram_mb: crate::host_ram::RAM_DEFAULT_MB,
            harts: 1,
            engine: Engine::Interpreter,
            net_backend: NetBackendCfg::Gateway,
            net_mac: default_mac_text(),
            sound_backend: SoundBackendCfg::Sink,
        }
    }
}

impl MachineConfig {
    /// A new machine config with default hardware, as the
    /// New Machine wizard and the seed list create them;
    /// every field stays editable in the Hardware pane.
    pub fn new(name: String, kind: LoadKind) -> Self {
        Self {
            id: new_machine_id(&name),
            name,
            kind,
            ..Self::default()
        }
    }

    /// One-line summary for the machine rail, e.g.
    /// `Linux kernel · 4 harts · 512 MiB`.
    pub fn meta_line(&self) -> String {
        let harts = if self.harts == 1 {
            "1 hart".to_string()
        } else {
            format!("{} harts", self.harts)
        };
        format!(
            "{} · {} · {}",
            self.kind.short_label(),
            harts,
            crate::host_ram::ram_label(self.ram_mb)
        )
    }

    /// The load-time machine definition for the emulator thread.
    /// Fails on free-text fields with a grammar: an unparsable
    /// MAC, or a WAV sound backend with no path.
    pub fn settings(&self) -> Result<MachineSettings, String> {
        if let SoundBackendCfg::Wav(path) = &self.sound_backend {
            if path.trim().is_empty() {
                return Err("sound backend is WAV file dump but the WAV path is empty".to_string());
            }
        }
        Ok(MachineSettings {
            ram_size: self.ram_mb * 1024 * 1024,
            harts: self.harts.clamp(1, 16) as usize,
            engine: self.engine,
            net_backend: self.net_backend.to_device(),
            net_mac: parse_mac(&self.net_mac)?,
            sound_backend: self.sound_backend.to_device(),
        })
    }
}

/// The complete machine definition carried by a load command:
/// everything the emulator thread needs to build the guest.
/// Defined here (config vocabulary) and consumed by
/// [`crate::emu_thread`].
#[derive(Debug, Clone, PartialEq)]
pub struct MachineSettings {
    /// Guest RAM in bytes.
    pub ram_size: u64,
    /// Hart count, 1..=16.
    pub harts: usize,
    /// Execution engine for bulk system-mode runs.
    pub engine: Engine,
    pub net_backend: rv_devices::NetBackend,
    pub net_mac: [u8; 6],
    pub sound_backend: rv_devices::SoundBackend,
}

impl Default for MachineSettings {
    fn default() -> Self {
        Self {
            ram_size: rv_devices::RAM_SIZE_DEFAULT,
            harts: 1,
            engine: Engine::Interpreter,
            net_backend: rv_devices::NetBackend::Gateway,
            net_mac: rv_devices::VIRTIO_NET_DEFAULT_MAC,
            sound_backend: rv_devices::SoundBackend::Sink,
        }
    }
}

/// Live state of a machine. In stage 1 at most one machine is
/// not `PoweredOff` (one emulator instance); the state lives on
/// the machine so simultaneous machines later need no remodel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MachineState {
    /// No guest loaded. Run boots the machine fresh.
    #[default]
    PoweredOff,
    /// Guest loaded and frozen (staged after a load, or paused).
    Paused,
    /// Guest executing.
    Running,
    /// Guest suspended itself to RAM (SBI SUSP, stage 7):
    /// harts parked, RAM and devices preserved, wakes where
    /// it left off. Distinct from Paused, which is the
    /// emulator freezing a guest that never asked to sleep.
    Sleeping,
    /// Guest exited / halted / faulted. Still loaded, so its
    /// final registers stay inspectable (pause-on-fault); Stop
    /// or Run (fresh boot) moves on from here.
    Finished,
}

impl MachineState {
    pub fn label(self) -> &'static str {
        match self {
            MachineState::PoweredOff => "powered off",
            MachineState::Paused => "paused",
            MachineState::Running => "running",
            MachineState::Sleeping => "sleeping",
            MachineState::Finished => "finished",
        }
    }

    /// True while a guest instance exists for this machine.
    pub fn is_loaded(self) -> bool {
        !matches!(self, MachineState::PoweredOff)
    }
}

/// A machine: persisted config + live state.
#[derive(Debug, Clone)]
pub struct Machine {
    pub config: MachineConfig,
    pub state: MachineState,
}

impl Machine {
    /// Wrap a config as a runtime machine (powered off, no
    /// guest loaded) for the left-rail list.
    pub fn new(config: MachineConfig) -> Self {
        Self {
            config,
            state: MachineState::PoweredOff,
        }
    }
}

/// On-disk envelope. `version` gates future migrations; unknown
/// fields are ignored and missing fields default, so the file
/// is tolerant in both directions.
#[derive(Debug, Serialize, Deserialize)]
struct MachinesFile {
    version: u32,
    #[serde(default)]
    active: usize,
    #[serde(default)]
    machines: Vec<MachineConfig>,
}

const FILE_VERSION: u32 = 1;

/// Where machine configs persist: `$XDG_CONFIG_HOME/rv64-emu-gui/
/// machines.json`, falling back to `~/.config/...` when
/// `XDG_CONFIG_HOME` is unset or empty.
pub fn config_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            home.join(".config")
        });
    base.join("rv64-emu-gui").join("machines.json")
}

/// Result of loading the machine list at startup.
pub struct LoadedMachines {
    pub machines: Vec<Machine>,
    pub active: usize,
    /// Non-fatal problem worth showing the user (corrupt file
    /// moved aside, etc.). `None` on a clean load or first run.
    pub warning: Option<String>,
}

/// The first-run machine list: one default kernel machine,
/// so the UI never opens on an empty rail.
fn seed() -> Vec<Machine> {
    vec![Machine::new(MachineConfig::new(
        "machine-1".to_string(),
        LoadKind::Kernel,
    ))]
}

/// Load the machine list from `path`. Never fails: a missing
/// file seeds one default machine (first run); a corrupt file
/// is moved aside to `machines.json.corrupt` (best effort, so
/// a hand-edited file is never silently destroyed) and the
/// seed is used, with a warning for the log.
pub fn load_machines(path: &Path) -> LoadedMachines {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return LoadedMachines {
                machines: seed(),
                active: 0,
                warning: None,
            };
        }
        Err(e) => {
            return LoadedMachines {
                machines: seed(),
                active: 0,
                warning: Some(format!(
                    "cannot read {}: {e} — starting with a default machine",
                    path.display()
                )),
            };
        }
    };
    let file: MachinesFile = match serde_json::from_str(&text) {
        Ok(f) => f,
        Err(e) => {
            let aside = path.with_extension("json.corrupt");
            let moved = std::fs::rename(path, &aside).is_ok();
            return LoadedMachines {
                machines: seed(),
                active: 0,
                warning: Some(format!(
                    "{} is not valid machine config ({e}) — {} and starting with a default machine",
                    path.display(),
                    if moved {
                        format!("moved it to {}", aside.display())
                    } else {
                        "left it in place".to_string()
                    }
                )),
            };
        }
    };
    if file.machines.is_empty() {
        return LoadedMachines {
            machines: seed(),
            active: 0,
            warning: None,
        };
    }
    let mut machines: Vec<Machine> = file.machines.into_iter().map(Machine::new).collect();
    // Defensive fix-ups for hand-edited files: nameless machines
    // get a suggested name; missing/unsafe/duplicate stable ids
    // are repaired; out-of-range sizes clamp to what the
    // emulator accepts (the CLI's --ram-mb range, --smp cap).
    let mut warning = None;
    for i in 0..machines.len() {
        if machines[i].config.name.trim().is_empty() {
            machines[i].config.name = suggested_name(&machines);
        }
        if !valid_machine_id(&machines[i].config.id) {
            machines[i].config.id = legacy_machine_id(&machines[i].config.name);
        }
        if machines[..i]
            .iter()
            .any(|m| m.config.id == machines[i].config.id)
        {
            machines[i].config.id = new_machine_id(&machines[i].config.name);
            warning = Some(
                "duplicate machine id in config repaired; checkpoint storage for the duplicate was given a fresh identity"
                    .to_string(),
            );
        }
        machines[i].config.harts = machines[i].config.harts.clamp(1, 16);
        machines[i].config.ram_mb = machines[i].config.ram_mb.clamp(16, 65536);
    }
    let active = file.active.min(machines.len() - 1);
    LoadedMachines {
        machines,
        active,
        warning,
    }
}

/// Persist the machine list to `path` (configs + active index;
/// live state never persists — no guest survives an app
/// restart). Written to a sibling temp file and renamed over
/// the target, so a crash mid-write cannot truncate the list.
pub fn save_machines(path: &Path, machines: &[Machine], active: usize) -> Result<(), String> {
    let file = MachinesFile {
        version: FILE_VERSION,
        active,
        machines: machines.iter().map(|m| m.config.clone()).collect(),
    };
    let text = serde_json::to_string_pretty(&file)
        .map_err(|e| format!("cannot serialize machine configs: {e}"))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("cannot replace {}: {e}", path.display()))
}

/// First unused `machine-N` name.
pub fn suggested_name(machines: &[Machine]) -> String {
    for n in 1.. {
        let name = format!("machine-{n}");
        if !machines.iter().any(|m| m.config.name == name) {
            return name;
        }
    }
    unreachable!()
}

/// A machine name must be non-empty and unique (it is the
/// identity the user reads in the rail, title and log).
/// `exclude` is the index being renamed, if any.
pub fn validate_name(
    machines: &[Machine],
    name: &str,
    exclude: Option<usize>,
) -> Result<(), String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("machine name must not be empty".to_string());
    }
    if machines
        .iter()
        .enumerate()
        .any(|(i, m)| Some(i) != exclude && m.config.name == name)
    {
        return Err(format!("a machine named '{name}' already exists"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "rv64-emu-gui-machines-{tag}-{}.json",
            std::process::id()
        ))
    }

    fn sample_machines() -> Vec<Machine> {
        let mut linux = MachineConfig::new("linux-virt".to_string(), LoadKind::Kernel);
        linux.kernel_path = "/path/Image".to_string();
        linux.initrd_path = "/path/initrd".to_string();
        linux.disk_path = "/path/rootfs.img".to_string();
        linux.bootargs = "console=ttyS0 root=/dev/vda rw".to_string();
        linux.ram_mb = 512;
        linux.harts = 4;
        linux.engine = Engine::Jit;
        linux.net_backend = NetBackendCfg::Loopback;
        linux.net_mac = "52:54:00:aa:bb:cc".to_string();
        linux.sound_backend = SoundBackendCfg::Wav("/tmp/out.wav".to_string());
        let mut bare = MachineConfig::new("bare-test".to_string(), LoadKind::System);
        bare.elf_path = "/path/test.elf".to_string();
        bare.ram_mb = 64;
        vec![Machine::new(linux), Machine::new(bare)]
    }

    #[test]
    fn config_save_load_round_trip() {
        let path = temp_path("roundtrip");
        let machines = sample_machines();
        save_machines(&path, &machines, 1).expect("save must work");
        let loaded = load_machines(&path);
        assert!(loaded.warning.is_none(), "warning: {:?}", loaded.warning);
        assert_eq!(loaded.active, 1);
        assert_eq!(loaded.machines.len(), 2);
        for (want, got) in machines.iter().zip(loaded.machines.iter()) {
            assert_eq!(want.config, got.config);
            assert_eq!(
                got.state,
                MachineState::PoweredOff,
                "live state never persists"
            );
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn missing_file_seeds_one_default_machine() {
        let path = temp_path("missing");
        let _ = std::fs::remove_file(&path);
        let loaded = load_machines(&path);
        assert!(loaded.warning.is_none());
        assert_eq!(loaded.machines.len(), 1);
        assert_eq!(loaded.active, 0);
        assert_eq!(loaded.machines[0].config.name, "machine-1");
        assert_eq!(loaded.machines[0].config.kind, LoadKind::Kernel);
        assert_eq!(loaded.machines[0].config.ram_mb, 128);
        assert_eq!(
            loaded.machines[0].config.bootargs,
            "earlycon=uart8250,mmio,0x10000000 console=ttyS0 console=hvc0"
        );
    }

    #[test]
    fn corrupt_file_is_moved_aside_and_seeded() {
        let path = temp_path("corrupt");
        std::fs::write(&path, "{not json").unwrap();
        let loaded = load_machines(&path);
        assert_eq!(loaded.machines.len(), 1, "seed on corrupt file");
        let warning = loaded.warning.expect("corrupt file must warn");
        assert!(warning.contains("not valid machine config"), "{warning}");
        let aside = path.with_extension("json.corrupt");
        assert!(aside.exists(), "corrupt file must be preserved aside");
        assert_eq!(std::fs::read_to_string(&aside).unwrap(), "{not json");
        std::fs::remove_file(&aside).unwrap();
    }

    #[test]
    fn unknown_and_missing_fields_are_tolerated() {
        // A file from a newer GUI (unknown fields) and an older
        // one (missing fields) both load: unknown ignored,
        // missing defaulted.
        let path = temp_path("tolerant");
        std::fs::write(
            &path,
            r#"{
              "version": 99,
              "active": 0,
              "future_envelope_field": true,
              "machines": [
                {"name": "old", "kind": "system", "elf_path": "/x.elf",
                 "future_field": {"nested": 1}}
              ]
            }"#,
        )
        .unwrap();
        let loaded = load_machines(&path);
        assert!(loaded.warning.is_none(), "warning: {:?}", loaded.warning);
        assert_eq!(loaded.machines.len(), 1);
        let cfg = &loaded.machines[0].config;
        assert_eq!(cfg.name, "old");
        assert_eq!(cfg.kind, LoadKind::System);
        assert_eq!(cfg.elf_path, "/x.elf");
        assert_eq!(cfg.ram_mb, 128, "missing ram defaults");
        assert_eq!(cfg.harts, 1, "missing harts defaults");
        assert_eq!(cfg.engine, Engine::Interpreter);
        assert_eq!(cfg.net_mac, "52:54:00:12:34:56");
        assert_eq!(cfg.sound_backend, SoundBackendCfg::Sink);
        assert_eq!(cfg.id, legacy_machine_id("old"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn engine_variants_round_trip_and_old_configs_load() {
        // New variant persists as jit-diff and round-trips.
        let path = temp_path("engine-diff");
        let mut cfg = MachineConfig::new("diffy".to_string(), LoadKind::Kernel);
        cfg.engine = Engine::JitDiff;
        save_machines(&path, &[Machine::new(cfg)], 0).expect("save must work");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"jit-diff\""), "{text}");
        let loaded = load_machines(&path);
        assert!(loaded.warning.is_none(), "warning: {:?}", loaded.warning);
        assert_eq!(loaded.machines[0].config.engine, Engine::JitDiff);
        assert_eq!(
            loaded.machines[0].config.settings().unwrap().engine,
            Engine::JitDiff
        );
        std::fs::remove_file(&path).unwrap();

        // Old saved configs with interpreter / jit still load.
        for (tag, json_engine, want) in [
            ("engine-old-interp", "interpreter", Engine::Interpreter),
            ("engine-old-jit", "jit", Engine::Jit),
        ] {
            let path = temp_path(tag);
            std::fs::write(
                &path,
                format!(
                    r#"{{"version":1,"active":0,"machines":[{{"name":"old","kind":"kernel","engine":"{json_engine}"}}]}}"#
                ),
            )
            .unwrap();
            let loaded = load_machines(&path);
            assert!(loaded.warning.is_none(), "warning: {:?}", loaded.warning);
            assert_eq!(loaded.machines[0].config.engine, want);
            std::fs::remove_file(&path).unwrap();
        }

        // Dropdown index mapping is the mockup order.
        assert_eq!(
            Engine::ALL.map(|e| e.label()),
            ["Interpreter", "JIT", "JIT + diff"]
        );
        for engine in Engine::ALL {
            assert_eq!(Engine::from_index(engine.index()), engine);
            assert_eq!(Engine::from_system(engine.to_system()), engine);
        }
    }

    #[test]
    fn hand_edited_out_of_range_values_clamp() {
        let path = temp_path("clamp");
        std::fs::write(
            &path,
            r#"{"version":1,"active":7,"machines":[
                {"name":"","harts":99,"ram_mb":999999},
                {"name":"b","harts":0,"ram_mb":1}
            ]}"#,
        )
        .unwrap();
        let loaded = load_machines(&path);
        assert_eq!(loaded.active, 1, "active clamps into range");
        assert_eq!(loaded.machines[0].config.name, "machine-1");
        assert_eq!(loaded.machines[0].config.harts, 16);
        assert_eq!(loaded.machines[0].config.ram_mb, 65536);
        assert_eq!(loaded.machines[1].config.harts, 1);
        assert_eq!(loaded.machines[1].config.ram_mb, 16);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn mac_text_round_trips_and_rejects_garbage() {
        assert_eq!(default_mac_text(), "52:54:00:12:34:56");
        assert_eq!(
            parse_mac("52:54:00:12:34:56").unwrap(),
            [0x52, 0x54, 0x00, 0x12, 0x34, 0x56]
        );
        assert_eq!(
            parse_mac("AA:BB:CC:DD:EE:FF").unwrap(),
            [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff],
            "upper case hex is fine"
        );
        assert!(parse_mac("52:54:00:12:34").is_err(), "too few bytes");
        assert!(parse_mac("52:54:00:12:34:56:78").is_err(), "too many");
        assert!(parse_mac("zz:54:00:12:34:56").is_err(), "not hex");
        assert!(parse_mac("").is_err(), "empty");
    }

    #[test]
    fn settings_carry_every_config_field() {
        let machines = sample_machines();
        let s = machines[0].config.settings().expect("valid config");
        assert_eq!(s.ram_size, 512 * 1024 * 1024);
        assert_eq!(s.harts, 4);
        assert_eq!(s.engine, Engine::Jit);
        assert_eq!(s.net_backend, rv_devices::NetBackend::Loopback);
        assert_eq!(s.net_mac, [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        assert_eq!(
            s.sound_backend,
            rv_devices::SoundBackend::Wav("/tmp/out.wav".to_string())
        );
        // A bad MAC is the one settings failure, and it is loud.
        let mut bad = machines[0].config.clone();
        bad.net_mac = "nope".to_string();
        assert!(bad.settings().is_err());
    }

    #[test]
    fn name_validation_and_suggestion() {
        let machines = sample_machines();
        assert!(validate_name(&machines, "fresh", None).is_ok());
        assert!(validate_name(&machines, "  ", None).is_err(), "blank");
        assert!(
            validate_name(&machines, "linux-virt", None).is_err(),
            "duplicate"
        );
        assert!(
            validate_name(&machines, "linux-virt", Some(0)).is_ok(),
            "renaming to its own name is fine"
        );
        assert_eq!(suggested_name(&machines), "machine-1");
        let mut more = sample_machines();
        more.push(Machine::new(MachineConfig::new(
            "machine-1".to_string(),
            LoadKind::User,
        )));
        assert_eq!(suggested_name(&more), "machine-2");
    }

    #[test]
    fn meta_line_summarizes_the_machine() {
        let machines = sample_machines();
        assert_eq!(
            machines[0].config.meta_line(),
            "Linux kernel · 4 harts · 512 MiB"
        );
        assert_eq!(
            machines[1].config.meta_line(),
            "Bare-metal ELF · 1 hart · 64 MiB"
        );
    }
}
