//! Snapshots / checkpoints (Stage 2): save and restore the full
//! emulator state to a file, so a boot can be paused mid-way and
//! resumed later in a fresh process.
//!
//! Format (hand-rolled, zero dependencies — the core crates stay
//! dependency-free, so no serde): a fixed 32-byte header, then a
//! payload, then a trailing checksum.
//!
//! ```text
//! offset  size  field
//! 0       8     magic "RV64SNAP"
//! 8       4     format version (u32 LE, currently 8; version 1
//!               files still decode, with vector state zeroed;
//!               version 3 files have 4 virtio slots, version 4
//!               has 5 — net + rng — with the net pending-frame
//!               list per slot; version 5 widens the PLIC to 96
//!               sources and appends the PCI devices; version 6
//!               appends the virtio-net MAC + backend per slot;
//!               version 7 adds a 6th virtio slot (snd) and a
//!               per-slot sound state block; version 8 adds a
//!               7th virtio slot (console) with a per-slot
//!               console state block, HSM state byte 2
//!               (suspended), and the machine power state —
//!               system suspend + hart suspends — so a
//!               checkpoint of a sleeping guest restores
//!               sleeping)
//! 12      4     hart count (u32 LE)
//! 16      8     RAM size in bytes (u64 LE)
//! 24      8     payload length in bytes (u64 LE)
//! 32      N     payload (see `encode_payload`)
//! 32+N    8     FNV-1a-64 checksum of the payload (u64 LE)
//! ```
//!
//! A version other than [`SNAPSHOT_FORMAT_VERSION`] fails loudly
//! with [`SnapshotError::UnsupportedVersion`] instead of loading
//! garbage; a short file fails with `Truncated`; a payload whose
//! checksum does not match fails with `Corrupt`.
//!
//! What is saved: per-hart CPU state (integer + FP registers, pc,
//! privilege mode, LR/SC reservation, the whole CSR file, cycle /
//! instret / decode counters, halted / WFI state, and the vector
//! state — vregs, vstart, vl, vtype, vxsat, vxrm, format version 2
//! onwards), all of RAM, the derived clock (per-hart step counters,
//! with `mtime` re-based), SBI HSM state (hart states + queued start
//! requests), LR/SC reservations, the CLINT (MSIP bits + MTIMECMP
//! per hart), the PLIC (priorities, pending, enables, thresholds),
//! the UART (registers + input FIFO + output history), the
//! framebuffer (registers + pixels), and every virtio-MMIO slot
//! (transport registers, queues, blk/gpu/input device state,
//! net pending RX frames + the net MAC + backend; rng has no state
//! to save — it fills from host entropy at drain time; snd saves
//! its backend + stream parameters/state/counters, format
//! version 7 onwards; console saves its pending host input and
//! retained output history, and the machine power state saves
//! the system-suspend and per-hart suspend records, format
//! version 8 onwards).
//!
//! What is NOT saved, by design:
//!
//! * The Tier 1 derived state — the software TLB and the decode
//!   cache — is cache, not truth: it is never serialized. Restore
//!   drops it wholesale ([`rv_core::Sv39Memory::invalidate_caches`])
//!   on every hart, so it rebuilds from the restored RAM and page
//!   tables. A stale cache would serve pre-restore translations
//!   and decodes for physical bytes that no longer exist.
//! * The virtio-blk disk image bytes: the disk backend is
//!   referenced by path, not embedded. The snapshot records the
//!   path the image was loaded from and its capacity in sectors;
//!   restoring requires the same disk file loaded first (the CLI
//!   loads `--disk` before restoring) and fails with `Mismatch`
//!   when the loaded disk's capacity differs. A snapshot taken
//!   with no disk restores with whatever disk (if any) is loaded.
//! * Host-side configuration, not guest state: the UART
//!   `echo_stdout` flag, the `--parallel` flag, the GDB stub, and
//!   the stdin drain thread. A snapshot restored with `--gdb-port`
//!   starts the stub detached and re-listening fresh (see
//!   `run_gdb`); a snapshot taken while a stub is attached is a
//!   plain state capture — the stub is not part of the file, and
//!   `--snapshot-at` refuses to combine with `--gdb-port`, because
//!   the stub, not the run loop, drives stepping there.
//! * Profiling counters that are not guest-visible are restored
//!   anyway (`decode_calls`, translate counts) so `--stats` after
//!   a restore lines up with a control run.

use std::collections::{HashMap, VecDeque};
use std::fmt;

use crate::bus::{HartSuspend, PowerSnapshot, SystemSuspend, WakeSource};
use crate::pci::{MsixEntry, PciDeviceSnapshot};
use crate::virtio::{
    GpuResource, InputEvent, NetBackend, SndStreamState, SoundBackend, VirtQueue, VirtioDeviceKind,
    VIRTIO_NET_DEFAULT_MAC,
};

/// Snapshot file magic (8 bytes, no NUL).
pub const SNAPSHOT_MAGIC: &[u8; 8] = b"RV64SNAP";
/// Current snapshot format version. Bump on any payload layout
/// change; the decoder stays able to read the previous version
/// (see [`SNAPSHOT_FORMAT_VERSION_MIN`]).
pub const SNAPSHOT_FORMAT_VERSION: u32 = 8;
/// Oldest snapshot format version the decoder still reads.
/// Version 1 snapshots decode with vector state zeroed (they
/// predate RVV, so no guest state is lost by doing so) and
/// version 2 snapshots decode with `virt` false (they predate
/// the hypervisor extension).
pub const SNAPSHOT_FORMAT_VERSION_MIN: u32 = 1;

/// Fixed header size: magic (8) + version (4) + harts (4) +
/// RAM size (8) + payload length (8).
pub const SNAPSHOT_HEADER_LEN: usize = 32;

/// What a snapshot file's header says (read without decoding
/// the payload — the CLI peeks at this to size the emulator
/// before restoring).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotHeader {
    pub version: u32,
    pub harts: usize,
    pub ram_size: u64,
}

/// A snapshot failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    /// Wrong magic (not a snapshot file at all).
    BadMagic,
    /// The file's format version is not
    /// [`SNAPSHOT_FORMAT_VERSION`].
    UnsupportedVersion(u32),
    /// The file ends before its header / payload / checksum.
    Truncated,
    /// The payload checksum does not match, or a decoded field
    /// is inconsistent with the rest of the file.
    Corrupt(String),
    /// The snapshot is well-formed but does not fit this
    /// emulator (different hart count / RAM size / disk).
    Mismatch(String),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SnapshotError::BadMagic => write!(f, "not a snapshot file (bad magic)"),
            SnapshotError::UnsupportedVersion(v) => write!(
                f,
                "unsupported snapshot format version {v} (this emulator reads version {SNAPSHOT_FORMAT_VERSION})"
            ),
            SnapshotError::Truncated => write!(f, "snapshot file is truncated"),
            SnapshotError::Corrupt(msg) => write!(f, "snapshot file is corrupt: {msg}"),
            SnapshotError::Mismatch(msg) => write!(f, "snapshot does not match this emulator: {msg}"),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// One hart's CPU state.
#[derive(Debug, Clone)]
pub struct CpuSnapshot {
    pub regs: [u64; 32],
    pub fregs: [u64; 32],
    pub pc: u64,
    /// Privilege encoding: 0 = U, 1 = S, 3 = M.
    pub privilege: u8,
    pub hart_id: u64,
    pub reservation: Option<u64>,
    pub csrs: [u64; 4096],
    pub cycles: u64,
    pub instret: u64,
    pub halted: bool,
    pub wfi: bool,
    pub decode_calls: u64,
    /// 32 vector registers, 16 bytes each, flat (VLEN 128).
    /// Version 2 onwards; version 1 files decode with this
    /// zeroed (they predate RVV).
    pub vregs: [u8; 512],
    pub vstart: u64,
    pub vl: u64,
    pub vtype: u64,
    pub vxsat: bool,
    pub vxrm: u64,
    /// The hypervisor virtualization bit (V). Version 3
    /// onwards; older files decode with this false (they
    /// predate H, so no guest state is lost by doing so).
    pub virt: bool,
}

/// Build a [`VirtioSlotSnapshot`] from a live [`VirtioMmio`]
/// (shared by the MMIO slots and the PCI virtio devices, whose
/// wrapped `VirtioMmio` is snapshotted the same way).
pub fn virtio_slot_snapshot(slot: &crate::virtio::VirtioMmio) -> VirtioSlotSnapshot {
    VirtioSlotSnapshot {
        kind: slot.kind,
        device_id: slot.device_id,
        legacy: slot.legacy,
        guest_page_shift: slot.guest_page_shift,
        guest_page_size: slot.guest_page_size,
        features: slot.features,
        driver_features: slot.driver_features,
        feature_sel: slot.feature_sel,
        driver_feature_sel: slot.driver_feature_sel,
        queue_sel: slot.queue_sel,
        queues: slot.queues.clone(),
        status: slot.status,
        interrupt_status: slot.interrupt_status,
        config_gen: slot.config_gen,
        blk_capacity: slot.blk.as_ref().map(|b| b.capacity_sectors),
        gpu: slot.gpu.as_ref().map(|g| GpuSnapshot {
            resources: g.resources.clone(),
            scanout_resource: g.scanout_resource,
            scanout_width: g.scanout_width,
            scanout_height: g.scanout_height,
            scanout_pixels: g.scanout_pixels.clone(),
            has_scanout: g.has_scanout,
        }),
        input: slot.input.as_ref().map(|i| InputSnapshot {
            select: i.select,
            subsel: i.subsel,
            pending: i.pending.clone(),
        }),
        // Pending virtio-net RX frames are guest state
        // (backend replies not yet delivered); the rng has no
        // state to save. The net MAC + backend are guest-visible
        // config too, so a restore overrides any `--net-mac` /
        // `--net-backend` given at restore time.
        net_pending: slot
            .net
            .as_ref()
            .map(|n| n.pending_rx.iter().cloned().collect())
            .unwrap_or_default(),
        net_mac: slot
            .net
            .as_ref()
            .map(|n| n.mac)
            .unwrap_or(VIRTIO_NET_DEFAULT_MAC),
        net_backend: slot.net.as_ref().map(|n| n.backend).unwrap_or_default(),
        // Sound state is guest-visible config (stream
        // parameters + lifecycle state) plus counters. The
        // WAV samples themselves are NOT in the file — the
        // backend records only the path, like the blk disk
        // image (see the module docs); restore reopens the
        // file for append.
        sound: slot.snd.as_ref().map(|s| SoundSnapshot {
            backend: s.backend.clone(),
            streams: s
                .streams
                .iter()
                .map(|st| SndStreamSnapshot {
                    state: st.state,
                    direction: st.direction,
                    format: st.format,
                    rate: st.rate,
                    channels: st.channels,
                    buffer_bytes: st.buffer_bytes,
                    period_bytes: st.period_bytes,
                    bytes_consumed: st.bytes_consumed,
                    frames_consumed: st.frames_consumed,
                    bytes_since_period_event: st.bytes_since_period_event,
                })
                .collect(),
            tx_messages: s.tx_messages,
            tx_bytes: s.tx_bytes,
            tx_frames: s.tx_frames,
            tx_dropped: s.tx_dropped,
            events_sent: s.events_sent,
        }),
        // Console state: host input not yet delivered and the
        // retained output history (the undrained queue is a
        // subset of the history tail; restore leaves it empty
        // so the frontend never sees the same bytes twice).
        // The echo flag is host configuration, not saved.
        console: slot.console.as_ref().map(|c| ConsoleSnapshot {
            pending_rx: c.pending_rx.iter().copied().collect(),
            tx_history: c.tx_history.clone(),
        }),
    }
}

/// Apply a [`VirtioSlotSnapshot`] back to a live [`VirtioMmio`]
/// (the inverse of [`virtio_slot_snapshot`]).
pub fn restore_virtio_slot(slot: &mut crate::virtio::VirtioMmio, saved: &VirtioSlotSnapshot) {
    slot.device_id = saved.device_id;
    slot.legacy = saved.legacy;
    slot.guest_page_shift = saved.guest_page_shift;
    slot.guest_page_size = saved.guest_page_size;
    slot.features = saved.features;
    slot.driver_features = saved.driver_features;
    slot.feature_sel = saved.feature_sel;
    slot.driver_feature_sel = saved.driver_feature_sel;
    slot.queue_sel = saved.queue_sel;
    slot.queues = saved.queues.clone();
    slot.status = saved.status;
    slot.interrupt_status = saved.interrupt_status;
    slot.config_gen = saved.config_gen;
    if let Some(blk) = &mut slot.blk {
        if let Some(cap) = saved.blk_capacity {
            blk.capacity_sectors = cap;
        }
    }
    if let (Some(g), Some(s)) = (&mut slot.gpu, &saved.gpu) {
        g.resources = s.resources.clone();
        g.scanout_resource = s.scanout_resource;
        // Scanout rect origin is not in the snapshot format;
        // every real driver uses 0,0, and the saved pixels
        // are already the cropped frame.
        g.scanout_x = 0;
        g.scanout_y = 0;
        g.scanout_width = s.scanout_width;
        g.scanout_height = s.scanout_height;
        g.scanout_pixels = s.scanout_pixels.clone();
        g.has_scanout = s.has_scanout;
        // Not in the snapshot format: a restored live scanout
        // counts as presented (its pixels came with it).
        g.presented = s.has_scanout;
    }
    if let (Some(inp), Some(s)) = (&mut slot.input, &saved.input) {
        inp.select = s.select;
        inp.subsel = s.subsel;
        inp.pending = s.pending.clone();
    }
    // Pending net RX frames come back, with the net MAC +
    // backend; a v5 file has neither (default MAC, gateway
    // backend) and leaves the live values alone only in the
    // sense that the defaults are what a v5 run had.
    if let Some(n) = &mut slot.net {
        n.pending_rx = saved.net_pending.iter().cloned().collect();
        n.mac = saved.net_mac;
        n.backend = saved.net_backend;
    }
    // Sound state comes back (v7 files only): streams with
    // their parameters and lifecycle state, counters, and the
    // backend. A WAV backend reopens its file for append so
    // post-restore TX data lands in the same file; a reopen
    // failure degrades to the sink backend (the stream state
    // still restores — the guest keeps playing, the samples
    // just stop being recorded). Pending period events are
    // not saved: the next event is at most one period late
    // after a restore.
    if let (Some(s), Some(saved_snd)) = (&mut slot.snd, &saved.sound) {
        s.set_backend(saved_snd.backend.clone());
        s.streams = saved_snd
            .streams
            .iter()
            .map(|st| crate::virtio::SndStream {
                state: st.state,
                direction: st.direction,
                format: st.format,
                rate: st.rate,
                channels: st.channels,
                buffer_bytes: st.buffer_bytes,
                period_bytes: st.period_bytes,
                bytes_consumed: st.bytes_consumed,
                frames_consumed: st.frames_consumed,
                bytes_since_period_event: st.bytes_since_period_event,
            })
            .collect();
        s.tx_messages = saved_snd.tx_messages;
        s.tx_bytes = saved_snd.tx_bytes;
        s.tx_frames = saved_snd.tx_frames;
        s.tx_dropped = saved_snd.tx_dropped;
        s.events_sent = saved_snd.events_sent;
        s.pending_events.clear();
        if let SoundBackend::Wav(path) = saved_snd.backend.clone() {
            if let Some(st) = s.streams.iter().find(|st| st.state != SndStreamState::Idle) {
                let bits = crate::virtio::snd_format_bits(st.format).unwrap_or(16);
                let rate_hz = crate::virtio::snd_rate_hz(st.rate).unwrap_or(48000);
                let tag = crate::virtio::snd_format_wav_tag(st.format);
                match crate::virtio::WavWriter::reopen(
                    &path,
                    st.channels as u16,
                    rate_hz,
                    bits,
                    tag,
                ) {
                    Ok(w) => s.wav = Some(w),
                    Err(_) => s.backend = SoundBackend::Sink,
                }
            }
        }
    }
    // Console state comes back (v8 files only): pending host
    // input and the output history; the undrained queue
    // starts empty (its bytes are in the history the
    // frontend shows). The echo flag is host configuration
    // and is left as the live device has it.
    if let (Some(c), Some(saved_con)) = (&mut slot.console, &saved.console) {
        c.pending_rx = saved_con.pending_rx.iter().copied().collect();
        c.tx_history = saved_con.tx_history.clone();
        c.tx_output.clear();
    }
}

/// One virtio-MMIO slot's state. The blk disk image bytes are
/// deliberately absent (see the module docs); `blk_capacity`
/// is the capacity in sectors the disk had when saved.
#[derive(Debug, Clone)]
pub struct VirtioSlotSnapshot {
    pub kind: VirtioDeviceKind,
    pub device_id: u32,
    pub legacy: bool,
    pub guest_page_shift: u32,
    pub guest_page_size: u32,
    pub features: u64,
    pub driver_features: u64,
    pub feature_sel: u32,
    pub driver_feature_sel: u32,
    pub queue_sel: u32,
    pub queues: Vec<VirtQueue>,
    pub status: u32,
    pub interrupt_status: u32,
    pub config_gen: u32,
    pub blk_capacity: Option<u64>,
    pub gpu: Option<GpuSnapshot>,
    pub input: Option<InputSnapshot>,
    /// Frames queued for virtio-net RX delivery (backend
    /// replies / host-injected frames not yet delivered).
    /// Empty for every non-net slot. Format version 4 onwards;
    /// older files decode with this empty (see `decode`).
    pub net_pending: Vec<Vec<u8>>,
    /// The virtio-net MAC for this slot. The default MAC for
    /// every non-net slot. Format version 6 onwards; older
    /// files decode with the default MAC (see `decode`).
    pub net_mac: [u8; 6],
    /// The virtio-net backend for this slot. Gateway for every
    /// non-net slot. Format version 6 onwards; older files
    /// decode with the gateway backend (see `decode`).
    pub net_backend: NetBackend,
    /// The virtio-snd state for this slot. `None` for every
    /// non-snd slot. Format version 7 onwards; older files
    /// decode with this `None` (the live sound slot keeps its
    /// defaults on a restore — see `restore_virtio_slot`).
    pub sound: Option<SoundSnapshot>,
    /// The virtio-console state for this slot. `None` for
    /// every non-console slot. Format version 8 onwards;
    /// older files have no console slot at all.
    pub console: Option<ConsoleSnapshot>,
}

/// virtio-console device state (format version 8 onwards).
#[derive(Debug, Clone)]
pub struct ConsoleSnapshot {
    /// Host input queued for the guest, not yet delivered
    /// into a receive buffer.
    pub pending_rx: Vec<u8>,
    /// Retained tail of guest output (the Console pane's
    /// history after a restore).
    pub tx_history: Vec<u8>,
}

/// virtio-snd device state (format version 7 onwards).
#[derive(Debug, Clone)]
pub struct SoundSnapshot {
    /// The backend (`Sink`, or `Wav(path)` — the path only;
    /// the samples stay in the file on disk).
    pub backend: SoundBackend,
    /// One entry per PCM stream, in stream-id order.
    pub streams: Vec<SndStreamSnapshot>,
    /// TX messages consumed (all time).
    pub tx_messages: u64,
    /// PCM bytes consumed (all time).
    pub tx_bytes: u64,
    /// Whole frames consumed (all time).
    pub tx_frames: u64,
    /// TX messages rejected because the stream was not
    /// started (all time).
    pub tx_dropped: u64,
    /// Events delivered on the event queue (all time).
    pub events_sent: u64,
}

/// One virtio-snd PCM stream's state.
#[derive(Debug, Clone)]
pub struct SndStreamSnapshot {
    pub state: SndStreamState,
    pub direction: u8,
    pub format: u8,
    pub rate: u8,
    pub channels: u8,
    pub buffer_bytes: u32,
    pub period_bytes: u32,
    pub bytes_consumed: u64,
    pub frames_consumed: u64,
    pub bytes_since_period_event: u64,
}

/// virtio-gpu device state.
#[derive(Debug, Clone)]
pub struct GpuSnapshot {
    pub resources: HashMap<u32, GpuResource>,
    pub scanout_resource: u32,
    pub scanout_width: u32,
    pub scanout_height: u32,
    pub scanout_pixels: Vec<u8>,
    pub has_scanout: bool,
}

/// virtio-input device state.
#[derive(Debug, Clone)]
pub struct InputSnapshot {
    pub select: u8,
    pub subsel: u8,
    pub pending: VecDeque<InputEvent>,
}

/// Everything a snapshot carries, as plain data. The
/// [`crate::system::SystemEmulator`] extracts this from the live
/// machine (`save_snapshot_bytes`) and applies it back
/// (`restore_snapshot_bytes`); this module only knows the bytes.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub harts: usize,
    pub ram_size: u64,
    /// Total retired instructions across all harts when the
    /// snapshot was taken (informational: the run's step count,
    /// for `--stats` comparison against a control run).
    pub steps_at_save: u64,
    /// DTB address recorded at load time, if the machine was
    /// booted as a Linux kernel.
    pub dtb_addr: Option<u64>,
    /// Path the virtio-blk disk image was loaded from, if any.
    /// The image bytes are NOT in the file.
    pub disk_path: Option<String>,
    /// virtio-blk capacity in sectors when saved (0 = no disk).
    pub disk_capacity_sectors: u64,
    pub cpus: Vec<CpuSnapshot>,
    pub ram: Vec<u8>,
    pub hart_steps: Vec<u64>,
    pub mtime_base: u64,
    /// HSM state per hart: 0 = Stopped, 1 = Started,
    /// 2 = Suspended (format version 8 onwards).
    pub hart_states: Vec<u8>,
    /// Machine power state: system suspend + per-hart
    /// suspend records. Format version 8 onwards; older
    /// files decode with an empty record (awake).
    pub power: PowerSnapshot,
    pub pending_starts: Vec<Option<(u64, u64)>>,
    pub reservations: Vec<Option<u64>>,
    pub msip_bits: u32,
    pub mtimecmp: Vec<u64>,
    pub mtip_forwarded: Vec<u64>,
    pub plic_generation: u64,
    // UART
    pub uart_ier: u8,
    pub uart_lcr: u8,
    pub uart_mcr: u8,
    pub uart_scr: u8,
    pub uart_divisor_latch: u16,
    pub uart_input: Vec<u8>,
    pub uart_output: Vec<u8>,
    // PLIC (96 sources from format version 5; older files
    // carry 32 priorities, a u32 pending word and one enable
    // word per context — see `decode_payload`).
    pub plic_priorities: [u32; 96],
    pub plic_pending: u128,
    pub plic_enable: Vec<[u32; 3]>,
    pub plic_threshold: Vec<u32>,
    // Framebuffer
    pub fb_width: u32,
    pub fb_height: u32,
    pub fb_stride: u32,
    pub fb_format: u32,
    pub fb_enabled: bool,
    pub fb_pixels: Vec<u8>,
    // virtio slots, in slot order (0 = blk, 1 = gpu, 2 = input,
    // 3 = net, 4 = rng, 5 = snd, 6 = console; format version 7
    // had 6 slots, version 6 and older had 5 slots, format
    // version 3 and older had 4 slots with slot 3 unused).
    pub virtio: Vec<VirtioSlotSnapshot>,
    /// PCI virtio devices (net, blk), in slot order.
    /// Format version 5 onwards; older files decode with this
    /// empty (they predate PCI, so no guest state is lost).
    pub pci: Vec<PciDeviceSnapshot>,
}

impl Snapshot {
    /// Info for the CLI's restore report.
    pub fn header(&self) -> SnapshotHeader {
        SnapshotHeader {
            version: SNAPSHOT_FORMAT_VERSION,
            harts: self.harts,
            ram_size: self.ram_size,
        }
    }
}

/// Read a snapshot file's header without decoding the payload.
/// The version is validated; the checksum is not (the full
/// decode on restore checks it).
pub fn peek_header(bytes: &[u8]) -> Result<SnapshotHeader, SnapshotError> {
    if bytes.len() < SNAPSHOT_HEADER_LEN {
        return Err(SnapshotError::Truncated);
    }
    if &bytes[0..8] != SNAPSHOT_MAGIC {
        return Err(SnapshotError::BadMagic);
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if !(SNAPSHOT_FORMAT_VERSION_MIN..=SNAPSHOT_FORMAT_VERSION).contains(&version) {
        return Err(SnapshotError::UnsupportedVersion(version));
    }
    let harts = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let ram_size = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    Ok(SnapshotHeader {
        version,
        harts,
        ram_size,
    })
}

/// Encode a snapshot to file bytes (header + payload +
/// checksum).
pub fn encode(snapshot: &Snapshot) -> Vec<u8> {
    let payload = encode_payload(snapshot, SNAPSHOT_FORMAT_VERSION);
    let mut out = Vec::with_capacity(SNAPSHOT_HEADER_LEN + payload.len() + 8);
    out.extend_from_slice(SNAPSHOT_MAGIC);
    out.extend_from_slice(&SNAPSHOT_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(snapshot.harts as u32).to_le_bytes());
    out.extend_from_slice(&snapshot.ram_size.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload);
    out.extend_from_slice(&fnv1a(&payload).to_le_bytes());
    out
}

/// Decode snapshot file bytes (validates magic, version,
/// length, and checksum, then the payload).
pub fn decode(bytes: &[u8]) -> Result<Snapshot, SnapshotError> {
    let header = peek_header(bytes)?;
    let payload_len = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
    if bytes.len() < SNAPSHOT_HEADER_LEN + payload_len + 8 {
        return Err(SnapshotError::Truncated);
    }
    let payload = &bytes[SNAPSHOT_HEADER_LEN..SNAPSHOT_HEADER_LEN + payload_len];
    let checksum = u64::from_le_bytes(
        bytes[SNAPSHOT_HEADER_LEN + payload_len..SNAPSHOT_HEADER_LEN + payload_len + 8]
            .try_into()
            .unwrap(),
    );
    if fnv1a(payload) != checksum {
        return Err(SnapshotError::Corrupt(
            "payload checksum mismatch".to_string(),
        ));
    }
    let mut r = Reader::new(payload);
    let snap = decode_payload(&mut r, header)?;
    if r.pos != payload.len() {
        return Err(SnapshotError::Corrupt(format!(
            "trailing {} payload bytes after snapshot",
            payload.len() - r.pos
        )));
    }
    Ok(snap)
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Little-endian payload writer.
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bool(&mut self, v: bool) {
        self.buf.push(v as u8);
    }

    fn bytes(&mut self, data: &[u8]) {
        self.u64(data.len() as u64);
        self.buf.extend_from_slice(data);
    }

    fn opt_str(&mut self, v: &Option<String>) {
        match v {
            Some(s) => {
                self.bool(true);
                self.bytes(s.as_bytes());
            }
            None => self.bool(false),
        }
    }

    fn opt_u64(&mut self, v: &Option<u64>) {
        match v {
            Some(x) => {
                self.bool(true);
                self.u64(*x);
            }
            None => self.bool(false),
        }
    }
}

/// Little-endian payload reader (bounds-checked).
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn need(&self, n: usize) -> Result<(), SnapshotError> {
        if self.pos.checked_add(n).is_none() || self.pos + n > self.buf.len() {
            return Err(SnapshotError::Truncated);
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, SnapshotError> {
        self.need(1)?;
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn u16(&mut self) -> Result<u16, SnapshotError> {
        self.need(2)?;
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        Ok(v)
    }

    fn u32(&mut self) -> Result<u32, SnapshotError> {
        self.need(4)?;
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    fn u64(&mut self) -> Result<u64, SnapshotError> {
        self.need(8)?;
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }

    fn bool(&mut self) -> Result<bool, SnapshotError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(SnapshotError::Corrupt(format!("bad bool byte {v}"))),
        }
    }

    fn bytes(&mut self) -> Result<Vec<u8>, SnapshotError> {
        let len = self.u64()? as usize;
        self.need(len)?;
        let v = self.buf[self.pos..self.pos + len].to_vec();
        self.pos += len;
        Ok(v)
    }

    fn opt_str(&mut self) -> Result<Option<String>, SnapshotError> {
        if !self.bool()? {
            return Ok(None);
        }
        let b = self.bytes()?;
        String::from_utf8(b)
            .map(Some)
            .map_err(|_| SnapshotError::Corrupt("disk path is not valid UTF-8".to_string()))
    }

    fn opt_u64(&mut self) -> Result<Option<u64>, SnapshotError> {
        if self.bool()? {
            Ok(Some(self.u64()?))
        } else {
            Ok(None)
        }
    }
}

fn kind_to_u8(kind: VirtioDeviceKind) -> u8 {
    match kind {
        VirtioDeviceKind::Block => 0,
        VirtioDeviceKind::Gpu => 1,
        VirtioDeviceKind::Input => 2,
        VirtioDeviceKind::Net => 4,
        VirtioDeviceKind::Rng => 5,
        VirtioDeviceKind::Sound => 6,
        VirtioDeviceKind::Console => 7,
        VirtioDeviceKind::Unused => 3,
    }
}

fn kind_from_u8(v: u8) -> Result<VirtioDeviceKind, SnapshotError> {
    match v {
        0 => Ok(VirtioDeviceKind::Block),
        1 => Ok(VirtioDeviceKind::Gpu),
        2 => Ok(VirtioDeviceKind::Input),
        3 => Ok(VirtioDeviceKind::Unused),
        4 => Ok(VirtioDeviceKind::Net),
        5 => Ok(VirtioDeviceKind::Rng),
        6 => Ok(VirtioDeviceKind::Sound),
        7 => Ok(VirtioDeviceKind::Console),
        _ => Err(SnapshotError::Corrupt(format!("bad virtio kind {v}"))),
    }
}

/// The expected kind for a virtio slot index. Format version 8
/// has 7 slots (0 = blk, 1 = gpu, 2 = input, 3 = net, 4 =
/// rng, 5 = snd, 6 = console); version 7 files have 6 slots
/// (no console); version 4-6 files have 5 slots (no snd);
/// older files have 4 slots with slot 3 unused. Decode
/// rejects a slot whose kind does not match its position.
fn expected_kind(slot: usize, n_slots: usize) -> VirtioDeviceKind {
    match (slot, n_slots) {
        (0, _) => VirtioDeviceKind::Block,
        (1, _) => VirtioDeviceKind::Gpu,
        (2, _) => VirtioDeviceKind::Input,
        (3, 5..=7) => VirtioDeviceKind::Net,
        (4, 5..=7) => VirtioDeviceKind::Rng,
        (5, 6..=7) => VirtioDeviceKind::Sound,
        (6, 7) => VirtioDeviceKind::Console,
        _ => VirtioDeviceKind::Unused,
    }
}

fn snd_state_to_u8(state: SndStreamState) -> u8 {
    match state {
        SndStreamState::Idle => 0,
        SndStreamState::ParamsSet => 1,
        SndStreamState::Prepared => 2,
        SndStreamState::Started => 3,
    }
}

fn snd_state_from_u8(v: u8) -> Result<SndStreamState, SnapshotError> {
    match v {
        0 => Ok(SndStreamState::Idle),
        1 => Ok(SndStreamState::ParamsSet),
        2 => Ok(SndStreamState::Prepared),
        3 => Ok(SndStreamState::Started),
        _ => Err(SnapshotError::Corrupt(format!("bad snd stream state {v}"))),
    }
}

/// Encode the payload in the layout of `version`: version >= 4
/// adds the per-slot net pending-frame list, version >= 5
/// widens the PLIC to 96 sources and appends the PCI devices,
/// version >= 6 adds the per-slot net MAC + backend, version 7
/// adds the per-slot sound state, and version 8 adds the
/// per-slot console state plus the machine power section after
/// the PCI devices. The compatibility tests build
/// old-version payloads with this (a v1/v2 file is a v1/v2-layout
/// payload with the vector block / virt bool spliced out afterwards).
fn encode_payload(s: &Snapshot, version: u32) -> Vec<u8> {
    let include_net_pending = version >= 4;
    let include_net_identity = version >= 6;
    let include_sound = version >= 7;
    let include_console = version >= 8;
    let mut w = Writer::new();
    w.u32(s.harts as u32);
    w.u64(s.ram_size);
    w.u64(s.steps_at_save);
    w.opt_u64(&s.dtb_addr);
    w.opt_str(&s.disk_path);
    w.u64(s.disk_capacity_sectors);
    for cpu in &s.cpus {
        for r in cpu.regs {
            w.u64(r);
        }
        for r in cpu.fregs {
            w.u64(r);
        }
        w.u64(cpu.pc);
        w.u8(cpu.privilege);
        w.u64(cpu.hart_id);
        w.opt_u64(&cpu.reservation);
        for c in cpu.csrs {
            w.u64(c);
        }
        w.u64(cpu.cycles);
        w.u64(cpu.instret);
        w.bool(cpu.halted);
        w.bool(cpu.wfi);
        w.u64(cpu.decode_calls);
        w.bytes(&cpu.vregs);
        w.u64(cpu.vstart);
        w.u64(cpu.vl);
        w.u64(cpu.vtype);
        w.bool(cpu.vxsat);
        w.u64(cpu.vxrm);
        w.bool(cpu.virt);
    }
    w.bytes(&s.ram);
    w.u32(s.hart_steps.len() as u32);
    for v in &s.hart_steps {
        w.u64(*v);
    }
    w.u64(s.mtime_base);
    w.u32(s.hart_states.len() as u32);
    for v in &s.hart_states {
        w.u8(*v);
    }
    w.u32(s.pending_starts.len() as u32);
    for p in &s.pending_starts {
        match p {
            Some((addr, opaque)) => {
                w.bool(true);
                w.u64(*addr);
                w.u64(*opaque);
            }
            None => w.bool(false),
        }
    }
    w.u32(s.reservations.len() as u32);
    for r in &s.reservations {
        w.opt_u64(r);
    }
    w.u32(s.msip_bits);
    w.u32(s.mtimecmp.len() as u32);
    for v in &s.mtimecmp {
        w.u64(*v);
    }
    w.u32(s.mtip_forwarded.len() as u32);
    for v in &s.mtip_forwarded {
        w.u64(*v);
    }
    w.u64(s.plic_generation);
    w.u8(s.uart_ier);
    w.u8(s.uart_lcr);
    w.u8(s.uart_mcr);
    w.u8(s.uart_scr);
    w.u16(s.uart_divisor_latch);
    w.bytes(&s.uart_input);
    w.bytes(&s.uart_output);
    if version >= 5 {
        for p in s.plic_priorities {
            w.u32(p);
        }
        // Format version 5: the pending mask is 96 bits (two
        // u64s) and each context has three enable words.
        w.u64(s.plic_pending as u64);
        w.u64((s.plic_pending >> 64) as u64);
        w.u32(s.plic_enable.len() as u32);
        for v in &s.plic_enable {
            for word in v {
                w.u32(*word);
            }
        }
    } else {
        for p in s.plic_priorities.iter().take(32) {
            w.u32(*p);
        }
        w.u32(s.plic_pending as u32);
        w.u32(s.plic_enable.len() as u32);
        for v in &s.plic_enable {
            w.u32(v[0]);
        }
    }
    w.u32(s.plic_threshold.len() as u32);
    for v in &s.plic_threshold {
        w.u32(*v);
    }
    w.u32(s.fb_width);
    w.u32(s.fb_height);
    w.u32(s.fb_stride);
    w.u32(s.fb_format);
    w.bool(s.fb_enabled);
    w.bytes(&s.fb_pixels);
    w.u32(s.virtio.len() as u32);
    for slot in &s.virtio {
        encode_virtio_slot(
            &mut w,
            slot,
            include_net_pending,
            include_net_identity,
            include_sound,
            include_console,
        );
    }
    // Format version 5: the PCI virtio devices, appended at
    // the end so older decoders never reach them (they stop
    // after the MMIO slots — a v4 file simply has no bytes
    // left here, and decode reads this only for version >= 5).
    if version < 5 {
        return w.buf;
    }
    w.u32(s.pci.len() as u32);
    for dev in &s.pci {
        w.u32(dev.slot);
        w.u32(dev.device_id);
        for b in dev.bars {
            w.u64(b);
        }
        w.u16(dev.command);
        w.u8(dev.interrupt_line);
        w.bool(dev.msi_enabled);
        w.u64(dev.msi_addr);
        w.u32(dev.msi_data);
        w.u32(dev.msi_mask);
        w.u32(dev.msi_pending);
        w.bool(dev.msix_enabled);
        w.u32(dev.msix_table.len() as u32);
        for e in &dev.msix_table {
            w.u64(e.addr);
            w.u32(e.data);
            w.bool(e.masked);
        }
        w.u64(dev.msix_pending);
        w.u32(dev.queue_vectors.len() as u32);
        for v in &dev.queue_vectors {
            w.u16(*v);
        }
        w.u16(dev.config_vector);
        encode_virtio_slot(
            &mut w,
            &dev.virtio,
            true,
            include_net_identity,
            include_sound,
            include_console,
        );
    }
    // Format version 8: the machine power state, appended
    // after the PCI devices (older files end above; decode
    // reads this only for version >= 8 and defaults awake).
    if version >= 8 {
        match &s.power.system {
            Some(susp) => {
                w.bool(true);
                w.u32(susp.hart as u32);
                w.u64(susp.resume_addr);
                w.u64(susp.opaque);
            }
            None => w.bool(false),
        }
        w.u8(s.power.wake.map(|wake| wake.to_u8()).unwrap_or(0));
        w.u32(s.power.harts.len() as u32);
        for h in &s.power.harts {
            match h {
                Some(hs) => {
                    w.bool(true);
                    w.bool(hs.non_retentive);
                    w.u64(hs.resume_addr);
                    w.u64(hs.opaque);
                }
                None => w.bool(false),
            }
        }
    }
    w.buf
}

/// Write one virtio slot's state (MMIO or PCI-wrapped) to the
/// payload writer. Shared by the MMIO slot loop and the PCI
/// section above so the two encodings cannot drift apart.
fn encode_virtio_slot(
    w: &mut Writer,
    slot: &VirtioSlotSnapshot,
    include_net_pending: bool,
    include_net_identity: bool,
    include_sound: bool,
    include_console: bool,
) {
    w.u8(kind_to_u8(slot.kind));
    w.u32(slot.device_id);
    w.bool(slot.legacy);
    w.u32(slot.guest_page_shift);
    w.u32(slot.guest_page_size);
    w.u64(slot.features);
    w.u64(slot.driver_features);
    w.u32(slot.feature_sel);
    w.u32(slot.driver_feature_sel);
    w.u32(slot.queue_sel);
    w.u32(slot.queues.len() as u32);
    for q in &slot.queues {
        w.u16(q.num);
        w.bool(q.ready);
        w.u64(q.desc_addr);
        w.u64(q.avail_addr);
        w.u64(q.used_addr);
        w.u32(q.align);
        w.u16(q.last_avail_idx);
        w.u16(q.used_idx);
    }
    w.u32(slot.status);
    w.u32(slot.interrupt_status);
    w.u32(slot.config_gen);
    w.opt_u64(&slot.blk_capacity);
    match &slot.gpu {
        Some(g) => {
            w.bool(true);
            w.u32(g.resources.len() as u32);
            for (id, res) in &g.resources {
                w.u32(*id);
                w.u32(res.width);
                w.u32(res.height);
                w.u32(res.format);
                w.u32(res.backing.len() as u32);
                for (addr, len) in &res.backing {
                    w.u64(*addr);
                    w.u32(*len);
                }
                w.bytes(&res.pixels);
            }
            w.u32(g.scanout_resource);
            w.u32(g.scanout_width);
            w.u32(g.scanout_height);
            w.bytes(&g.scanout_pixels);
            w.bool(g.has_scanout);
        }
        None => w.bool(false),
    }
    match &slot.input {
        Some(inp) => {
            w.bool(true);
            w.u8(inp.select);
            w.u8(inp.subsel);
            w.u32(inp.pending.len() as u32);
            for ev in &inp.pending {
                w.u16(ev.ev_type);
                w.u16(ev.code);
                w.u32(ev.value as u32);
            }
        }
        None => w.bool(false),
    }
    // Format version 4: pending virtio-net RX frames for
    // this slot (empty for every non-net slot). Older files
    // have no such field; decode reads it only when the
    // file has 5 slots.
    if include_net_pending {
        w.u32(slot.net_pending.len() as u32);
        for frame in &slot.net_pending {
            w.bytes(frame);
        }
    }
    // Format version 6: the virtio-net MAC + backend for this
    // slot, appended after the pending frames. Older files
    // have no such field; decode defaults them.
    if include_net_identity {
        for b in slot.net_mac {
            w.u8(b);
        }
        w.u8(backend_to_u8(slot.net_backend));
    }
    // Format version 7: the virtio-snd state for this slot
    // (backend + streams + counters), appended last. Older
    // files have no such field; decode leaves the live sound
    // slot at its defaults. Non-snd slots write `false`.
    if include_sound {
        match &slot.sound {
            Some(s) => {
                w.bool(true);
                match &s.backend {
                    SoundBackend::Sink => w.u8(0),
                    SoundBackend::Wav(path) => {
                        w.u8(1);
                        w.bytes(path.as_bytes());
                    }
                }
                w.u32(s.streams.len() as u32);
                for st in &s.streams {
                    w.u8(snd_state_to_u8(st.state));
                    w.u8(st.direction);
                    w.u8(st.format);
                    w.u8(st.rate);
                    w.u8(st.channels);
                    w.u32(st.buffer_bytes);
                    w.u32(st.period_bytes);
                    w.u64(st.bytes_consumed);
                    w.u64(st.frames_consumed);
                    w.u64(st.bytes_since_period_event);
                }
                w.u64(s.tx_messages);
                w.u64(s.tx_bytes);
                w.u64(s.tx_frames);
                w.u64(s.tx_dropped);
                w.u64(s.events_sent);
            }
            None => w.bool(false),
        }
    }
    // Format version 8: the virtio-console state for this
    // slot (pending host input + output history), appended
    // after the sound block. Non-console slots write `false`.
    if include_console {
        match &slot.console {
            Some(c) => {
                w.bool(true);
                w.bytes(&c.pending_rx);
                w.bytes(&c.tx_history);
            }
            None => w.bool(false),
        }
    }
}

fn backend_to_u8(backend: NetBackend) -> u8 {
    match backend {
        NetBackend::Gateway => 0,
        NetBackend::Loopback => 1,
    }
}

fn backend_from_u8(v: u8) -> Result<NetBackend, SnapshotError> {
    match v {
        0 => Ok(NetBackend::Gateway),
        1 => Ok(NetBackend::Loopback),
        _ => Err(SnapshotError::Corrupt(format!("bad net backend {v}"))),
    }
}

fn corrupt(msg: &str) -> SnapshotError {
    SnapshotError::Corrupt(msg.to_string())
}

/// Decode one virtio slot's state. `slot_idx` is the MMIO
/// slot index for kind checking (0..5); `usize::MAX` skips the
/// kind check, for PCI-wrapped devices whose kind is not tied
/// to an MMIO slot position. `include_net_pending` is true
/// for format version >= 4 files (the per-slot net
/// pending-frame list); older files have no such field.
/// `include_net_identity` is true for format version >= 6
/// files (the per-slot net MAC + backend); older files
/// decode with the default MAC and the gateway backend.
/// `include_sound` is true for format version >= 7 files
/// (the per-slot sound state); older files decode with no
/// sound state. `include_console` is true for format
/// version >= 8 files (the per-slot console state).
fn decode_virtio_slot(
    r: &mut Reader<'_>,
    include_net_pending: bool,
    include_net_identity: bool,
    include_sound: bool,
    include_console: bool,
    n_slots: usize,
    slot_idx: usize,
) -> Result<VirtioSlotSnapshot, SnapshotError> {
    let kind = kind_from_u8(r.u8()?)?;
    if slot_idx != usize::MAX && kind != expected_kind(slot_idx, n_slots) {
        return Err(corrupt("virtio slot kind does not match its position"));
    }
    let device_id = r.u32()?;
    let legacy = r.bool()?;
    let guest_page_shift = r.u32()?;
    let guest_page_size = r.u32()?;
    let features = r.u64()?;
    let driver_features = r.u64()?;
    let feature_sel = r.u32()?;
    let driver_feature_sel = r.u32()?;
    let queue_sel = r.u32()?;
    let n_q = r.u32()? as usize;
    // Two queues per slot, except the sound slot's four
    // (control, event, tx, rx).
    if n_q != 2 && n_q != 4 {
        return Err(corrupt("virtio queue count is not 2 or 4"));
    }
    let mut queues = Vec::with_capacity(n_q);
    for _ in 0..n_q {
        queues.push(VirtQueue {
            num: r.u16()?,
            ready: r.bool()?,
            desc_addr: r.u64()?,
            avail_addr: r.u64()?,
            used_addr: r.u64()?,
            align: r.u32()?,
            last_avail_idx: r.u16()?,
            used_idx: r.u16()?,
        });
    }
    let status = r.u32()?;
    let interrupt_status = r.u32()?;
    let config_gen = r.u32()?;
    let blk_capacity = r.opt_u64()?;
    let gpu = if r.bool()? {
        let n_res = r.u32()? as usize;
        let mut resources = HashMap::with_capacity(n_res);
        for _ in 0..n_res {
            let id = r.u32()?;
            let width = r.u32()?;
            let height = r.u32()?;
            let format = r.u32()?;
            let n_backing = r.u32()? as usize;
            let mut backing = Vec::with_capacity(n_backing);
            for _ in 0..n_backing {
                backing.push((r.u64()?, r.u32()?));
            }
            let pixels = r.bytes()?;
            resources.insert(
                id,
                GpuResource {
                    width,
                    height,
                    format,
                    backing,
                    pixels,
                },
            );
        }
        Some(GpuSnapshot {
            resources,
            scanout_resource: r.u32()?,
            scanout_width: r.u32()?,
            scanout_height: r.u32()?,
            scanout_pixels: r.bytes()?,
            has_scanout: r.bool()?,
        })
    } else {
        None
    };
    let input = if r.bool()? {
        let select = r.u8()?;
        let subsel = r.u8()?;
        let n_ev = r.u32()? as usize;
        let mut pending = VecDeque::with_capacity(n_ev);
        for _ in 0..n_ev {
            pending.push_back(InputEvent {
                ev_type: r.u16()?,
                code: r.u16()?,
                value: r.u32()? as i32,
            });
        }
        Some(InputSnapshot {
            select,
            subsel,
            pending,
        })
    } else {
        None
    };
    let net_pending = if include_net_pending {
        let n = r.u32()? as usize;
        let mut frames = Vec::with_capacity(n);
        for _ in 0..n {
            frames.push(r.bytes()?);
        }
        frames
    } else {
        Vec::new()
    };
    let (net_mac, net_backend) = if include_net_identity {
        let mut mac = [0u8; 6];
        for b in mac.iter_mut() {
            *b = r.u8()?;
        }
        (mac, backend_from_u8(r.u8()?)?)
    } else {
        (VIRTIO_NET_DEFAULT_MAC, NetBackend::Gateway)
    };
    let sound = if include_sound {
        if r.bool()? {
            let backend = match r.u8()? {
                0 => SoundBackend::Sink,
                1 => SoundBackend::Wav(
                    String::from_utf8(r.bytes()?)
                        .map_err(|_| corrupt("sound wav path is not valid UTF-8"))?,
                ),
                v => return Err(SnapshotError::Corrupt(format!("bad sound backend {v}"))),
            };
            let n_st = r.u32()? as usize;
            if n_st > 16 {
                return Err(corrupt("sound stream count is not 0..=16"));
            }
            let mut streams = Vec::with_capacity(n_st);
            for _ in 0..n_st {
                streams.push(SndStreamSnapshot {
                    state: snd_state_from_u8(r.u8()?)?,
                    direction: r.u8()?,
                    format: r.u8()?,
                    rate: r.u8()?,
                    channels: r.u8()?,
                    buffer_bytes: r.u32()?,
                    period_bytes: r.u32()?,
                    bytes_consumed: r.u64()?,
                    frames_consumed: r.u64()?,
                    bytes_since_period_event: r.u64()?,
                });
            }
            Some(SoundSnapshot {
                backend,
                streams,
                tx_messages: r.u64()?,
                tx_bytes: r.u64()?,
                tx_frames: r.u64()?,
                tx_dropped: r.u64()?,
                events_sent: r.u64()?,
            })
        } else {
            None
        }
    } else {
        None
    };
    let console = if include_console && r.bool()? {
        Some(ConsoleSnapshot {
            pending_rx: r.bytes()?,
            tx_history: r.bytes()?,
        })
    } else {
        None
    };
    Ok(VirtioSlotSnapshot {
        kind,
        device_id,
        legacy,
        guest_page_shift,
        guest_page_size,
        features,
        driver_features,
        feature_sel,
        driver_feature_sel,
        queue_sel,
        queues,
        status,
        interrupt_status,
        config_gen,
        blk_capacity,
        gpu,
        input,
        net_pending,
        net_mac,
        net_backend,
        sound,
        console,
    })
}

fn decode_payload(r: &mut Reader<'_>, header: SnapshotHeader) -> Result<Snapshot, SnapshotError> {
    let harts = r.u32()? as usize;
    if harts != header.harts {
        return Err(corrupt("payload hart count differs from header"));
    }
    if harts == 0 || harts > 16 {
        return Err(corrupt("hart count out of range 1..=16"));
    }
    let ram_size = r.u64()?;
    if ram_size != header.ram_size {
        return Err(corrupt("payload RAM size differs from header"));
    }
    let steps_at_save = r.u64()?;
    let dtb_addr = r.opt_u64()?;
    let disk_path = r.opt_str()?;
    let disk_capacity_sectors = r.u64()?;
    let mut cpus = Vec::with_capacity(harts);
    for i in 0..harts {
        let mut regs = [0u64; 32];
        for v in regs.iter_mut() {
            *v = r.u64()?;
        }
        let mut fregs = [0u64; 32];
        for v in fregs.iter_mut() {
            *v = r.u64()?;
        }
        let pc = r.u64()?;
        let privilege = r.u8()?;
        if !matches!(privilege, 0 | 1 | 3) {
            return Err(corrupt("bad privilege encoding in CPU record"));
        }
        let hart_id = r.u64()?;
        if hart_id as usize != i {
            return Err(corrupt("CPU record hart id out of order"));
        }
        let reservation = r.opt_u64()?;
        let mut csrs = [0u64; 4096];
        for v in csrs.iter_mut() {
            *v = r.u64()?;
        }
        let cycles = r.u64()?;
        let instret = r.u64()?;
        let halted = r.bool()?;
        let wfi = r.bool()?;
        let decode_calls = r.u64()?;
        // Vector state is version 2 onwards; version 1 files
        // predate RVV and decode with it zeroed.
        let (vregs, vstart, vl, vtype, vxsat, vxrm) = if header.version >= 2 {
            let mut vregs = [0u8; 512];
            let bytes = r.bytes()?;
            if bytes.len() != 512 {
                return Err(corrupt("vector register block is not 512 bytes"));
            }
            vregs.copy_from_slice(&bytes);
            (vregs, r.u64()?, r.u64()?, r.u64()?, r.bool()?, r.u64()?)
        } else {
            ([0u8; 512], 0, 0, 1 << 63, false, 0)
        };
        // The hypervisor V bit is version 3 onwards; older
        // files predate H and decode with it false.
        let virt = if header.version >= 3 {
            r.bool()?
        } else {
            false
        };
        cpus.push(CpuSnapshot {
            regs,
            fregs,
            pc,
            privilege,
            hart_id,
            reservation,
            csrs,
            cycles,
            instret,
            halted,
            wfi,
            decode_calls,
            vregs,
            vstart,
            vl,
            vtype,
            vxsat,
            vxrm,
            virt,
        });
    }
    let ram = r.bytes()?;
    if ram.len() as u64 != ram_size {
        return Err(corrupt("RAM length differs from RAM size"));
    }
    let n_steps = r.u32()? as usize;
    if n_steps != harts {
        return Err(corrupt("hart step counter count differs from hart count"));
    }
    let mut hart_steps = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        hart_steps.push(r.u64()?);
    }
    let mtime_base = r.u64()?;
    let n_states = r.u32()? as usize;
    if n_states != harts {
        return Err(corrupt("HSM state count differs from hart count"));
    }
    let mut hart_states = Vec::with_capacity(n_states);
    for _ in 0..n_states {
        let v = r.u8()?;
        // 2 = Suspended arrived with format version 8; an
        // older file carrying it is corrupt, not forward-
        // compatible state we may guess at.
        if v > 2 || (v == 2 && header.version < 8) {
            return Err(corrupt("bad HSM state byte"));
        }
        hart_states.push(v);
    }
    let n_pending = r.u32()? as usize;
    if n_pending != harts {
        return Err(corrupt("pending HSM start count differs from hart count"));
    }
    let mut pending_starts = Vec::with_capacity(n_pending);
    for _ in 0..n_pending {
        if r.bool()? {
            pending_starts.push(Some((r.u64()?, r.u64()?)));
        } else {
            pending_starts.push(None);
        }
    }
    let n_res = r.u32()? as usize;
    if n_res != harts {
        return Err(corrupt("reservation count differs from hart count"));
    }
    let mut reservations = Vec::with_capacity(n_res);
    for _ in 0..n_res {
        reservations.push(r.opt_u64()?);
    }
    let msip_bits = r.u32()?;
    let n_cmp = r.u32()? as usize;
    if n_cmp != harts {
        return Err(corrupt("mtimecmp count differs from hart count"));
    }
    let mut mtimecmp = Vec::with_capacity(n_cmp);
    for _ in 0..n_cmp {
        mtimecmp.push(r.u64()?);
    }
    let n_fwd = r.u32()? as usize;
    if n_fwd != harts {
        return Err(corrupt("MTIP-forwarded count differs from hart count"));
    }
    let mut mtip_forwarded = Vec::with_capacity(n_fwd);
    for _ in 0..n_fwd {
        mtip_forwarded.push(r.u64()?);
    }
    let plic_generation = r.u64()?;
    let uart_ier = r.u8()?;
    let uart_lcr = r.u8()?;
    let uart_mcr = r.u8()?;
    let uart_scr = r.u8()?;
    let uart_divisor_latch = r.u16()?;
    let uart_input = r.bytes()?;
    let uart_output = r.bytes()?;
    // Format version 5 widens the PLIC to 96 sources: 96
    // priorities, a 96-bit pending mask (two u64s) and three
    // enable words per context. Older files carry 32
    // priorities, a u32 pending word and one enable word per
    // context; the rest decodes zeroed / unmasked.
    let mut plic_priorities = [0u32; 96];
    if header.version >= 5 {
        for v in plic_priorities.iter_mut() {
            *v = r.u32()?;
        }
    } else {
        for v in plic_priorities.iter_mut().take(32) {
            *v = r.u32()?;
        }
    }
    let plic_pending = if header.version >= 5 {
        let lo = r.u64()? as u128;
        let hi = r.u64()? as u128;
        lo | (hi << 64)
    } else {
        r.u32()? as u128
    };
    let n_en = r.u32()? as usize;
    if n_en != 2 * harts {
        return Err(corrupt("PLIC enable count differs from 2*harts"));
    }
    let mut plic_enable = Vec::with_capacity(n_en);
    if header.version >= 5 {
        for _ in 0..n_en {
            plic_enable.push([r.u32()?, r.u32()?, r.u32()?]);
        }
    } else {
        for _ in 0..n_en {
            plic_enable.push([r.u32()?, 0, 0]);
        }
    }
    let n_thr = r.u32()? as usize;
    if n_thr != 2 * harts {
        return Err(corrupt("PLIC threshold count differs from 2*harts"));
    }
    let mut plic_threshold = Vec::with_capacity(n_thr);
    for _ in 0..n_thr {
        plic_threshold.push(r.u32()?);
    }
    let fb_width = r.u32()?;
    let fb_height = r.u32()?;
    let fb_stride = r.u32()?;
    let fb_format = r.u32()?;
    let fb_enabled = r.bool()?;
    let fb_pixels = r.bytes()?;
    if fb_pixels.len() as u64 != fb_width as u64 * fb_height as u64 * 4 {
        return Err(corrupt("framebuffer pixel length differs from dimensions"));
    }
    let n_slots = r.u32()? as usize;
    // Format version 8 has 7 slots (console is slot 6);
    // version 7 has 6 slots (snd is slot 5); version 4-6
    // files have 5 slots (net + rng); older files have 4
    // (slot 3 unused).
    if !(4..=7).contains(&n_slots) {
        return Err(corrupt("virtio slot count is not 4, 5, 6 or 7"));
    }
    let mut virtio = Vec::with_capacity(n_slots);
    for slot_idx in 0..n_slots {
        virtio.push(decode_virtio_slot(
            r,
            header.version >= 4,
            header.version >= 6,
            header.version >= 7,
            header.version >= 8,
            n_slots,
            slot_idx,
        )?);
    }
    // Format version 5: the PCI virtio devices, appended after
    // the MMIO slots. Older files have no bytes left here.
    let pci = if header.version >= 5 {
        let n_pci = r.u32()? as usize;
        if n_pci > 2 {
            return Err(corrupt("PCI device count is not 0..=2"));
        }
        let mut pci = Vec::with_capacity(n_pci);
        for _ in 0..n_pci {
            let slot = r.u32()?;
            let device_id = r.u32()?;
            let mut bars = [0u64; 6];
            for b in bars.iter_mut() {
                *b = r.u64()?;
            }
            let command = r.u16()?;
            let interrupt_line = r.u8()?;
            let msi_enabled = r.bool()?;
            let msi_addr = r.u64()?;
            let msi_data = r.u32()?;
            let msi_mask = r.u32()?;
            let msi_pending = r.u32()?;
            let msix_enabled = r.bool()?;
            let n_msix = r.u32()? as usize;
            if n_msix > 16 {
                return Err(corrupt("MSI-X table size is not 0..=16"));
            }
            let mut msix_table = Vec::with_capacity(n_msix);
            for _ in 0..n_msix {
                msix_table.push(MsixEntry {
                    addr: r.u64()?,
                    data: r.u32()?,
                    masked: r.bool()?,
                });
            }
            let msix_pending = r.u64()?;
            let n_vec = r.u32()? as usize;
            if n_vec > 16 {
                return Err(corrupt("MSI-X vector count is not 0..=16"));
            }
            let mut queue_vectors = Vec::with_capacity(n_vec);
            for _ in 0..n_vec {
                queue_vectors.push(r.u16()?);
            }
            let config_vector = r.u16()?;
            let virtio = decode_virtio_slot(
                r,
                true,
                header.version >= 6,
                header.version >= 7,
                header.version >= 8,
                5,
                usize::MAX,
            )?;
            pci.push(PciDeviceSnapshot {
                slot,
                device_id,
                bars,
                command,
                interrupt_line,
                msi_enabled,
                msi_addr,
                msi_data,
                msi_mask,
                msi_pending,
                msix_enabled,
                msix_table,
                msix_pending,
                queue_vectors,
                config_vector,
                virtio,
            });
        }
        pci
    } else {
        Vec::new()
    };
    // Format version 8: the machine power state after the
    // PCI devices. Older files decode awake (empty record).
    let power = if header.version >= 8 {
        let system = if r.bool()? {
            let hart = r.u32()? as usize;
            if hart >= harts {
                return Err(corrupt("system suspend hart out of range"));
            }
            Some(SystemSuspend {
                hart,
                resume_addr: r.u64()?,
                opaque: r.u64()?,
            })
        } else {
            None
        };
        let wake_byte = r.u8()?;
        let wake = if wake_byte == 0 {
            None
        } else {
            Some(WakeSource::from_u8(wake_byte).ok_or_else(|| corrupt("bad wake source byte"))?)
        };
        let n_hs = r.u32()? as usize;
        if n_hs != harts {
            return Err(corrupt("hart suspend count differs from hart count"));
        }
        let mut hart_suspends = Vec::with_capacity(n_hs);
        for _ in 0..n_hs {
            if r.bool()? {
                hart_suspends.push(Some(HartSuspend {
                    non_retentive: r.bool()?,
                    resume_addr: r.u64()?,
                    opaque: r.u64()?,
                }));
            } else {
                hart_suspends.push(None);
            }
        }
        PowerSnapshot {
            system,
            wake,
            harts: hart_suspends,
        }
    } else {
        PowerSnapshot::default()
    };
    Ok(Snapshot {
        harts,
        ram_size,
        steps_at_save,
        dtb_addr,
        disk_path,
        disk_capacity_sectors,
        cpus,
        ram,
        hart_steps,
        mtime_base,
        hart_states,
        power,
        pending_starts,
        reservations,
        msip_bits,
        mtimecmp,
        mtip_forwarded,
        plic_generation,
        uart_ier,
        uart_lcr,
        uart_mcr,
        uart_scr,
        uart_divisor_latch,
        uart_input,
        uart_output,
        plic_priorities,
        plic_pending,
        plic_enable,
        plic_threshold,
        fb_width,
        fb_height,
        fb_stride,
        fb_format,
        fb_enabled,
        fb_pixels,
        virtio,
        pci,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::{VirtioInputState, VirtioMmio};

    /// A small synthetic snapshot (tiny RAM) for format tests.
    fn synthetic() -> Snapshot {
        let mut csrs = [0u64; 4096];
        csrs[0x300] = 0x1234; // mstatus
        let mut virtio = Vec::new();
        for kind in [
            VirtioDeviceKind::Block,
            VirtioDeviceKind::Gpu,
            VirtioDeviceKind::Input,
            VirtioDeviceKind::Net,
            VirtioDeviceKind::Rng,
            VirtioDeviceKind::Sound,
            VirtioDeviceKind::Console,
        ] {
            let mmio = VirtioMmio::new(kind);
            let gpu = mmio.gpu.as_ref().map(|g| GpuSnapshot {
                resources: g.resources.clone(),
                scanout_resource: g.scanout_resource,
                scanout_width: g.scanout_width,
                scanout_height: g.scanout_height,
                scanout_pixels: g.scanout_pixels.clone(),
                has_scanout: g.has_scanout,
            });
            let input = mmio
                .input
                .as_ref()
                .map(|i: &VirtioInputState| InputSnapshot {
                    select: i.select,
                    subsel: i.subsel,
                    pending: i.pending.clone(),
                });
            // One pending loopback frame on the net slot, so
            // the round trip proves pending RX survives.
            let net_pending = if kind == VirtioDeviceKind::Net {
                vec![vec![0xde, 0xad, 0xbe, 0xef]]
            } else {
                Vec::new()
            };
            // A started sound stream with counters, so the
            // round trip proves sound state survives.
            let sound = if kind == VirtioDeviceKind::Sound {
                Some(SoundSnapshot {
                    backend: SoundBackend::Sink,
                    streams: vec![SndStreamSnapshot {
                        state: SndStreamState::Started,
                        direction: crate::virtio::VIRTIO_SND_D_OUTPUT,
                        format: crate::virtio::VIRTIO_SND_PCM_FMT_S16,
                        rate: crate::virtio::VIRTIO_SND_PCM_RATE_48000,
                        channels: 2,
                        buffer_bytes: 4096,
                        period_bytes: 1024,
                        bytes_consumed: 2048,
                        frames_consumed: 512,
                        bytes_since_period_event: 512,
                    }],
                    tx_messages: 3,
                    tx_bytes: 2048,
                    tx_frames: 512,
                    tx_dropped: 1,
                    events_sent: 2,
                })
            } else {
                None
            };
            // Pending host input + output history on the
            // console slot, so the round trip proves console
            // state survives.
            let console = if kind == VirtioDeviceKind::Console {
                Some(ConsoleSnapshot {
                    pending_rx: b"typed ahead".to_vec(),
                    tx_history: b"hvc0: hello\n".to_vec(),
                })
            } else {
                None
            };
            virtio.push(VirtioSlotSnapshot {
                kind: mmio.kind,
                device_id: mmio.device_id,
                legacy: mmio.legacy,
                guest_page_shift: mmio.guest_page_shift,
                guest_page_size: mmio.guest_page_size,
                features: mmio.features,
                driver_features: mmio.driver_features,
                feature_sel: mmio.feature_sel,
                driver_feature_sel: mmio.driver_feature_sel,
                queue_sel: mmio.queue_sel,
                queues: mmio.queues.clone(),
                status: mmio.status,
                interrupt_status: mmio.interrupt_status,
                config_gen: mmio.config_gen,
                blk_capacity: mmio.blk.as_ref().map(|b| b.capacity_sectors),
                gpu,
                input,
                net_pending,
                net_mac: VIRTIO_NET_DEFAULT_MAC,
                net_backend: NetBackend::Gateway,
                sound,
                console,
            });
        }
        Snapshot {
            harts: 1,
            ram_size: 16,
            steps_at_save: 42,
            dtb_addr: Some(0x8ff0_0000),
            disk_path: Some("/tmp/disk.img".to_string()),
            disk_capacity_sectors: 16,
            cpus: vec![CpuSnapshot {
                regs: [7; 32],
                fregs: [9; 32],
                pc: 0x8020_0000,
                privilege: 1,
                hart_id: 0,
                reservation: Some(0x8020_1000),
                csrs,
                cycles: 100,
                instret: 42,
                halted: false,
                wfi: true,
                decode_calls: 40,
                vregs: {
                    let mut v = [0u8; 512];
                    v[0] = 0x11;
                    v[511] = 0x22;
                    v
                },
                vstart: 2,
                vl: 4,
                vtype: 0xd0,
                vxsat: true,
                vxrm: 1,
                virt: true,
            }],
            ram: vec![0xaa; 16],
            hart_steps: vec![42],
            mtime_base: 5,
            hart_states: vec![1],
            // A sleeping guest: system-suspended on hart 0
            // with a wake already recorded, so the round trip
            // proves the power section survives.
            power: PowerSnapshot {
                system: Some(SystemSuspend {
                    hart: 0,
                    resume_addr: 0x8020_3000,
                    opaque: 0x77,
                }),
                wake: Some(WakeSource::Timer),
                harts: vec![None],
            },
            pending_starts: vec![None],
            reservations: vec![Some(0x8020_1000)],
            msip_bits: 0,
            mtimecmp: vec![0x1234],
            mtip_forwarded: vec![u64::MAX],
            plic_generation: 3,
            uart_ier: 1,
            uart_lcr: 3,
            uart_mcr: 0,
            uart_scr: 0xab,
            uart_divisor_latch: 1,
            uart_input: b"hi".to_vec(),
            uart_output: b"yo".to_vec(),
            plic_priorities: [0; 96],
            plic_pending: 1 << 10,
            plic_enable: vec![[0; 3], [1 << 10, 0, 0]],
            plic_threshold: vec![0, 0],
            fb_width: 2,
            fb_height: 1,
            fb_stride: 8,
            fb_format: 0,
            fb_enabled: true,
            fb_pixels: vec![0; 8],
            virtio,
            pci: Vec::new(),
        }
    }

    #[test]
    fn encode_decode_round_trip() {
        let snap = synthetic();
        let bytes = encode(&snap);
        let back = decode(&bytes).expect("synthetic snapshot decodes");
        assert_eq!(back.harts, 1);
        assert_eq!(back.ram, vec![0xaa; 16]);
        assert_eq!(back.cpus[0].pc, 0x8020_0000);
        assert_eq!(back.cpus[0].csrs[0x300], 0x1234);
        assert_eq!(back.cpus[0].reservation, Some(0x8020_1000));
        assert_eq!(back.cpus[0].vregs[0], 0x11);
        assert_eq!(back.cpus[0].vregs[511], 0x22);
        assert_eq!(back.cpus[0].vstart, 2);
        assert_eq!(back.cpus[0].vl, 4);
        assert_eq!(back.cpus[0].vtype, 0xd0);
        assert!(back.cpus[0].vxsat);
        assert_eq!(back.cpus[0].vxrm, 1);
        assert!(back.cpus[0].virt);
        assert_eq!(back.disk_path.as_deref(), Some("/tmp/disk.img"));
        assert_eq!(back.uart_input, b"hi");
        assert_eq!(back.plic_pending, 1 << 10);
        assert_eq!(back.virtio.len(), 7);
        assert_eq!(back.virtio[0].blk_capacity, Some(0));
        assert!(back.virtio[1].gpu.is_some());
        assert!(back.virtio[2].input.is_some());
        assert_eq!(back.virtio[3].kind, VirtioDeviceKind::Net);
        assert_eq!(back.virtio[3].device_id, 1);
        assert_eq!(
            back.virtio[3].net_pending,
            vec![vec![0xde, 0xad, 0xbe, 0xef]]
        );
        assert_eq!(back.virtio[3].net_mac, VIRTIO_NET_DEFAULT_MAC);
        assert_eq!(back.virtio[3].net_backend, NetBackend::Gateway);
        assert_eq!(back.virtio[4].kind, VirtioDeviceKind::Rng);
        assert_eq!(back.virtio[4].device_id, 4);
        assert!(back.virtio[4].net_pending.is_empty());
        assert_eq!(back.virtio[5].kind, VirtioDeviceKind::Sound);
        assert_eq!(back.virtio[5].device_id, 25);
        assert_eq!(back.virtio[5].queues.len(), 4);
        let snd = back.virtio[5].sound.as_ref().expect("sound state");
        assert_eq!(snd.backend, SoundBackend::Sink);
        assert_eq!(snd.streams.len(), 1);
        assert_eq!(snd.streams[0].state, SndStreamState::Started);
        assert_eq!(snd.streams[0].format, crate::virtio::VIRTIO_SND_PCM_FMT_S16);
        assert_eq!(
            snd.streams[0].rate,
            crate::virtio::VIRTIO_SND_PCM_RATE_48000
        );
        assert_eq!(snd.streams[0].channels, 2);
        assert_eq!(snd.streams[0].buffer_bytes, 4096);
        assert_eq!(snd.streams[0].period_bytes, 1024);
        assert_eq!(snd.streams[0].bytes_consumed, 2048);
        assert_eq!(snd.streams[0].frames_consumed, 512);
        assert_eq!(snd.streams[0].bytes_since_period_event, 512);
        assert_eq!(snd.tx_messages, 3);
        assert_eq!(snd.tx_bytes, 2048);
        assert_eq!(snd.tx_frames, 512);
        assert_eq!(snd.tx_dropped, 1);
        assert_eq!(snd.events_sent, 2);
        assert_eq!(back.virtio[6].kind, VirtioDeviceKind::Console);
        assert_eq!(back.virtio[6].device_id, 3);
        assert_eq!(back.virtio[6].queues.len(), 2);
        let con = back.virtio[6].console.as_ref().expect("console state");
        assert_eq!(con.pending_rx, b"typed ahead");
        assert_eq!(con.tx_history, b"hvc0: hello\n");
        assert!(back.virtio[5].console.is_none());
        let susp = back.power.system.expect("system suspend survives");
        assert_eq!(susp.hart, 0);
        assert_eq!(susp.resume_addr, 0x8020_3000);
        assert_eq!(susp.opaque, 0x77);
        assert_eq!(back.power.wake, Some(WakeSource::Timer));
        assert_eq!(back.power.harts, vec![None]);
        let header = peek_header(&bytes).expect("header peeks");
        assert_eq!(header.harts, 1);
        assert_eq!(header.ram_size, 16);
        assert_eq!(header.version, SNAPSHOT_FORMAT_VERSION);
    }

    #[test]
    fn net_state_round_trip_with_mac_and_backend() {
        // A net device mid-flight: custom MAC, loopback
        // backend, pending frames — all three survive a
        // save / restore round trip.
        let mut snap = synthetic();
        snap.virtio[3].net_mac = [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc];
        snap.virtio[3].net_backend = NetBackend::Loopback;
        snap.virtio[3].net_pending = vec![vec![0xde, 0xad, 0xbe, 0xef], vec![1, 2, 3]];
        let bytes = encode(&snap);
        let back = decode(&bytes).expect("net snapshot decodes");
        assert_eq!(back.virtio[3].net_mac, [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        assert_eq!(back.virtio[3].net_backend, NetBackend::Loopback);
        assert_eq!(
            back.virtio[3].net_pending,
            vec![vec![0xde, 0xad, 0xbe, 0xef], vec![1, 2, 3]]
        );
    }

    #[test]
    fn version_6_file_decodes_without_sound_state() {
        // A version 6 file has 5 virtio slots and no per-slot
        // sound block: it decodes, and every slot's sound state
        // is None (a restore leaves the live sound slot at its
        // defaults — Idle, sink backend).
        let mut snap = synthetic();
        snap.virtio.truncate(5);
        let payload = encode_payload(&snap, 6);
        let mut v6 = Vec::with_capacity(SNAPSHOT_HEADER_LEN + payload.len() + 8);
        v6.extend_from_slice(SNAPSHOT_MAGIC);
        v6.extend_from_slice(&6u32.to_le_bytes());
        v6.extend_from_slice(&(snap.harts as u32).to_le_bytes());
        v6.extend_from_slice(&snap.ram_size.to_le_bytes());
        v6.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        v6.extend_from_slice(&payload);
        v6.extend_from_slice(&fnv1a(&payload).to_le_bytes());
        let back = decode(&v6).expect("version 6 snapshot decodes");
        assert_eq!(back.virtio.len(), 5);
        assert!(back.virtio.iter().all(|s| s.sound.is_none()));
        assert_eq!(back.cpus[0].pc, 0x8020_0000);
    }

    #[test]
    fn version_7_file_decodes_without_console_or_power() {
        // A version 7 file has 6 virtio slots, no per-slot
        // console block and no power section: it decodes with
        // no console state and an empty (awake) power record.
        let mut snap = synthetic();
        snap.virtio.truncate(6);
        let payload = encode_payload(&snap, 7);
        let mut v7 = Vec::with_capacity(SNAPSHOT_HEADER_LEN + payload.len() + 8);
        v7.extend_from_slice(SNAPSHOT_MAGIC);
        v7.extend_from_slice(&7u32.to_le_bytes());
        v7.extend_from_slice(&(snap.harts as u32).to_le_bytes());
        v7.extend_from_slice(&snap.ram_size.to_le_bytes());
        v7.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        v7.extend_from_slice(&payload);
        v7.extend_from_slice(&fnv1a(&payload).to_le_bytes());
        let back = decode(&v7).expect("version 7 snapshot decodes");
        assert_eq!(back.virtio.len(), 6);
        assert!(back.virtio.iter().all(|s| s.console.is_none()));
        assert_eq!(back.power, PowerSnapshot::default());
        assert!(back.virtio[5].sound.is_some());
    }

    #[test]
    fn sound_wav_backend_round_trip_reopens_the_file() {
        // A WAV-backend sound device mid-stream: the snapshot
        // carries the backend path + stream state + counters;
        // restore reopens the file for append, so post-restore
        // samples land in the same file with a valid header.
        use crate::virtio::WavWriter;
        use crate::virtio::{VIRTIO_SND_PCM_FMT_S16, VIRTIO_SND_PCM_RATE_48000};
        let path =
            std::env::temp_dir().join(format!("rv64emu-snd-snap-{}.wav", std::process::id()));
        let path_str = path.to_string_lossy().into_owned();
        let mut mmio = VirtioMmio::new(VirtioDeviceKind::Sound);
        mmio.set_sound_backend(SoundBackend::Wav(path_str.clone()));
        {
            let snd = mmio.snd.as_mut().unwrap();
            let st = &mut snd.streams[0];
            st.state = SndStreamState::Started;
            st.format = VIRTIO_SND_PCM_FMT_S16;
            st.rate = VIRTIO_SND_PCM_RATE_48000;
            st.channels = 2;
            st.buffer_bytes = 4096;
            st.period_bytes = 1024;
            snd.wav = Some(WavWriter::create(&path_str, 2, 48000, 16, 1).unwrap());
            snd.wav.as_mut().unwrap().append(&[0x11u8; 64]).unwrap();
            snd.tx_messages = 1;
            snd.tx_bytes = 64;
            snd.tx_frames = 16;
        }
        let mut snap = synthetic();
        snap.virtio[5].sound = virtio_slot_snapshot(&mmio).sound;
        let bytes = encode(&snap);
        let back = decode(&bytes).expect("sound snapshot decodes");
        let mut restored = VirtioMmio::new(VirtioDeviceKind::Sound);
        restore_virtio_slot(&mut restored, &back.virtio[5]);
        let snd = restored.snd.as_ref().unwrap();
        assert_eq!(snd.backend, SoundBackend::Wav(path_str.clone()));
        assert!(snd.wav.is_some(), "wav file reopened on restore");
        assert_eq!(snd.streams[0].state, SndStreamState::Started);
        assert_eq!(snd.tx_bytes, 64);
        assert_eq!(snd.tx_frames, 16);
        // Append through the restored writer: the file grows
        // from 44 + 64 to 44 + 128 with a valid header.
        {
            let snd = restored.snd.as_mut().unwrap();
            snd.wav.as_mut().unwrap().append(&[0x22u8; 64]).unwrap();
        }
        let file = std::fs::read(&path).unwrap();
        assert_eq!(file.len(), 44 + 128);
        assert_eq!(&file[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(file[40..44].try_into().unwrap()), 128);
        assert_eq!(&file[44..108], &[0x11u8; 64]);
        assert_eq!(&file[108..172], &[0x22u8; 64]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn version_5_file_decodes_with_default_net_identity() {
        // A version 5 file has the per-slot net pending-frame
        // list but no MAC / backend field: pending frames
        // survive, the MAC decodes as the default and the
        // backend as gateway.
        let mut snap = synthetic();
        snap.virtio[3].net_mac = [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc];
        snap.virtio[3].net_backend = NetBackend::Loopback;
        let payload = encode_payload(&snap, 5);
        let mut v5 = Vec::with_capacity(SNAPSHOT_HEADER_LEN + payload.len() + 8);
        v5.extend_from_slice(SNAPSHOT_MAGIC);
        v5.extend_from_slice(&5u32.to_le_bytes());
        v5.extend_from_slice(&(snap.harts as u32).to_le_bytes());
        v5.extend_from_slice(&snap.ram_size.to_le_bytes());
        v5.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        v5.extend_from_slice(&payload);
        v5.extend_from_slice(&fnv1a(&payload).to_le_bytes());
        let back = decode(&v5).expect("version 5 snapshot decodes");
        assert_eq!(
            back.virtio[3].net_pending,
            vec![vec![0xde, 0xad, 0xbe, 0xef]]
        );
        assert_eq!(back.virtio[3].net_mac, VIRTIO_NET_DEFAULT_MAC);
        assert_eq!(back.virtio[3].net_backend, NetBackend::Gateway);
    }

    #[test]
    fn version_1_file_decodes_with_vector_state_zeroed() {
        // A version 1 file is a version 3 file with the per-CPU
        // vector block (553 bytes: u64 len + 512 vregs + vstart +
        // vl + vtype + vxsat bool + vxrm) and the trailing virt
        // bool (1 byte) spliced out and the header version set
        // to 1. Walk the payload with the module's own Reader
        // to find the block offset, so the test tracks the
        // format if it changes.
        let mut snap = synthetic();
        snap.virtio.truncate(4);
        snap.virtio[3].kind = VirtioDeviceKind::Unused;
        snap.virtio[3].device_id = 0;
        snap.virtio[3].net_pending = Vec::new();
        let payload = encode_payload(&snap, 1);
        let payload = &payload[..];
        let mut r = Reader::new(payload);
        let _ = r.u32().unwrap(); // harts
        let _ = r.u64().unwrap(); // ram_size
        let _ = r.u64().unwrap(); // steps_at_save
        let _ = r.opt_u64().unwrap(); // dtb_addr
        let _ = r.opt_str().unwrap(); // disk_path
        let _ = r.u64().unwrap(); // disk_capacity_sectors
        for _ in 0..32 {
            let _ = r.u64().unwrap();
        } // regs
        for _ in 0..32 {
            let _ = r.u64().unwrap();
        } // fregs
        let _ = r.u64().unwrap(); // pc
        let _ = r.u8().unwrap(); // privilege
        let _ = r.u64().unwrap(); // hart_id
        let _ = r.opt_u64().unwrap(); // reservation
        for _ in 0..4096 {
            let _ = r.u64().unwrap();
        } // csrs
        let _ = r.u64().unwrap(); // cycles
        let _ = r.u64().unwrap(); // instret
        let _ = r.bool().unwrap(); // halted
        let _ = r.bool().unwrap(); // wfi
        let _ = r.u64().unwrap(); // decode_calls
        let vec_start = r.pos;
        const VEC_BLOCK: usize = 8 + 512 + 8 + 8 + 8 + 1 + 8 + 1;
        let mut v1_payload = Vec::with_capacity(payload.len() - VEC_BLOCK);
        v1_payload.extend_from_slice(&payload[..vec_start]);
        v1_payload.extend_from_slice(&payload[vec_start + VEC_BLOCK..]);
        let mut v1 = Vec::with_capacity(SNAPSHOT_HEADER_LEN + v1_payload.len() + 8);
        v1.extend_from_slice(SNAPSHOT_MAGIC);
        v1.extend_from_slice(&1u32.to_le_bytes());
        v1.extend_from_slice(&1u32.to_le_bytes()); // harts
        v1.extend_from_slice(&16u64.to_le_bytes()); // ram_size
        v1.extend_from_slice(&(v1_payload.len() as u64).to_le_bytes());
        v1.extend_from_slice(&v1_payload);
        v1.extend_from_slice(&fnv1a(&v1_payload).to_le_bytes());
        let back = decode(&v1).expect("version 1 snapshot decodes");
        assert_eq!(back.cpus[0].pc, 0x8020_0000);
        assert_eq!(back.cpus[0].vregs, [0u8; 512]);
        assert_eq!(back.cpus[0].vstart, 0);
        assert_eq!(back.cpus[0].vl, 0);
        assert_eq!(back.cpus[0].vtype, 1 << 63); // vill reset
        assert!(!back.cpus[0].vxsat);
        assert_eq!(back.cpus[0].vxrm, 0);
    }

    #[test]
    fn version_3_file_decodes_with_four_slots() {
        // A version 3 file has 4 virtio slots (slot 3 unused)
        // and no per-slot net pending-frame field. Build one
        // from the synthetic snapshot with the v3 payload
        // encoder and a version-3 header.
        let mut snap = synthetic();
        snap.virtio.truncate(4);
        snap.virtio[3].kind = VirtioDeviceKind::Unused;
        snap.virtio[3].device_id = 0;
        snap.virtio[3].net_pending = Vec::new();
        let payload = encode_payload(&snap, 3);
        let mut v3 = Vec::with_capacity(SNAPSHOT_HEADER_LEN + payload.len() + 8);
        v3.extend_from_slice(SNAPSHOT_MAGIC);
        v3.extend_from_slice(&3u32.to_le_bytes());
        v3.extend_from_slice(&(snap.harts as u32).to_le_bytes());
        v3.extend_from_slice(&snap.ram_size.to_le_bytes());
        v3.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        v3.extend_from_slice(&payload);
        v3.extend_from_slice(&fnv1a(&payload).to_le_bytes());
        let back = decode(&v3).expect("version 3 snapshot decodes");
        assert_eq!(back.virtio.len(), 4);
        assert_eq!(back.virtio[3].kind, VirtioDeviceKind::Unused);
        assert!(back.virtio[3].net_pending.is_empty());
        assert_eq!(back.cpus[0].pc, 0x8020_0000);
    }

    #[test]
    fn version_2_file_decodes_with_virt_false() {
        // A version 2 file is a version 3 file with the per-CPU
        // virt bool (1 byte, the last byte of each CPU record)
        // spliced out and the header version set to 2. Walk the
        // payload with the module's own Reader to find the bool
        // offset, so the test tracks the format if it changes.
        let mut snap = synthetic();
        snap.virtio.truncate(4);
        snap.virtio[3].kind = VirtioDeviceKind::Unused;
        snap.virtio[3].device_id = 0;
        snap.virtio[3].net_pending = Vec::new();
        let payload = encode_payload(&snap, 2);
        let payload = &payload[..];
        let mut r = Reader::new(payload);
        let _ = r.u32().unwrap(); // harts
        let _ = r.u64().unwrap(); // ram_size
        let _ = r.u64().unwrap(); // steps_at_save
        let _ = r.opt_u64().unwrap(); // dtb_addr
        let _ = r.opt_str().unwrap(); // disk_path
        let _ = r.u64().unwrap(); // disk_capacity_sectors
        for _ in 0..32 {
            let _ = r.u64().unwrap();
        } // regs
        for _ in 0..32 {
            let _ = r.u64().unwrap();
        } // fregs
        let _ = r.u64().unwrap(); // pc
        let _ = r.u8().unwrap(); // privilege
        let _ = r.u64().unwrap(); // hart_id
        let _ = r.opt_u64().unwrap(); // reservation
        for _ in 0..4096 {
            let _ = r.u64().unwrap();
        } // csrs
        let _ = r.u64().unwrap(); // cycles
        let _ = r.u64().unwrap(); // instret
        let _ = r.bool().unwrap(); // halted
        let _ = r.bool().unwrap(); // wfi
        let _ = r.u64().unwrap(); // decode_calls
        let _ = r.bytes().unwrap(); // vregs
        let _ = r.u64().unwrap(); // vstart
        let _ = r.u64().unwrap(); // vl
        let _ = r.u64().unwrap(); // vtype
        let _ = r.bool().unwrap(); // vxsat
        let _ = r.u64().unwrap(); // vxrm
        let virt_pos = r.pos;
        let mut v2_payload = Vec::with_capacity(payload.len() - 1);
        v2_payload.extend_from_slice(&payload[..virt_pos]);
        v2_payload.extend_from_slice(&payload[virt_pos + 1..]);
        let mut v2 = Vec::with_capacity(SNAPSHOT_HEADER_LEN + v2_payload.len() + 8);
        v2.extend_from_slice(SNAPSHOT_MAGIC);
        v2.extend_from_slice(&2u32.to_le_bytes());
        v2.extend_from_slice(&1u32.to_le_bytes()); // harts
        v2.extend_from_slice(&16u64.to_le_bytes()); // ram_size
        v2.extend_from_slice(&(v2_payload.len() as u64).to_le_bytes());
        v2.extend_from_slice(&v2_payload);
        v2.extend_from_slice(&fnv1a(&v2_payload).to_le_bytes());
        let back = decode(&v2).expect("version 2 snapshot decodes");
        assert_eq!(back.cpus[0].pc, 0x8020_0000);
        assert_eq!(back.cpus[0].vregs[0], 0x11);
        assert_eq!(back.cpus[0].vregs[511], 0x22);
        assert!(!back.cpus[0].virt); // v2 predates H
    }

    #[test]
    fn bad_magic_rejected() {
        let mut bytes = encode(&synthetic());
        bytes[0] = b'X';
        assert_eq!(decode(&bytes).unwrap_err(), SnapshotError::BadMagic);
    }

    #[test]
    fn version_mismatch_rejected() {
        let mut bytes = encode(&synthetic());
        bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            decode(&bytes).unwrap_err(),
            SnapshotError::UnsupportedVersion(99)
        );
    }

    #[test]
    fn truncated_file_rejected() {
        let bytes = encode(&synthetic());
        assert_eq!(decode(&bytes[..20]).unwrap_err(), SnapshotError::Truncated);
        assert_eq!(
            decode(&bytes[..bytes.len() - 4]).unwrap_err(),
            SnapshotError::Truncated
        );
    }

    #[test]
    fn corrupt_payload_rejected_by_checksum() {
        let mut bytes = encode(&synthetic());
        // Flip a payload byte (not in the header or checksum).
        let at = SNAPSHOT_HEADER_LEN + 5;
        bytes[at] ^= 0xff;
        assert!(matches!(decode(&bytes), Err(SnapshotError::Corrupt(_))));
    }
}
