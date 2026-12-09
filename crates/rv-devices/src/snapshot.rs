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
//! 8       4     format version (u32 LE, currently 1)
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
//! instret / decode counters, halted / WFI state), all of RAM, the
//! derived clock (per-hart step counters + `mtime` re-base), SBI
//! HSM state (hart states + queued start requests), LR/SC
//! reservations, the CLINT (MSIP bits + MTIMECMP per hart), the
//! PLIC (priorities, pending, enables, thresholds), the UART
//! (registers + input FIFO + output history), the framebuffer
//! (registers + pixels), and every virtio-MMIO slot (transport
//! registers, queues, blk/gpu/input device state).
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

use crate::virtio::{GpuResource, InputEvent, VirtQueue, VirtioDeviceKind};

/// Snapshot file magic (8 bytes, no NUL).
pub const SNAPSHOT_MAGIC: &[u8; 8] = b"RV64SNAP";
/// Current snapshot format version. Bump on any payload layout
/// change; old files then fail loudly instead of misloading.
pub const SNAPSHOT_FORMAT_VERSION: u32 = 1;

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
    /// HSM state per hart: 0 = Stopped, 1 = Started.
    pub hart_states: Vec<u8>,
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
    // PLIC
    pub plic_priorities: [u32; 32],
    pub plic_pending: u32,
    pub plic_enable: Vec<u32>,
    pub plic_threshold: Vec<u32>,
    // Framebuffer
    pub fb_width: u32,
    pub fb_height: u32,
    pub fb_stride: u32,
    pub fb_format: u32,
    pub fb_enabled: bool,
    pub fb_pixels: Vec<u8>,
    // virtio slots, in slot order (0 = blk, 1 = gpu, 2 = input,
    // 3 = unused).
    pub virtio: Vec<VirtioSlotSnapshot>,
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
    if version != SNAPSHOT_FORMAT_VERSION {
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
    let payload = encode_payload(snapshot);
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
        VirtioDeviceKind::Unused => 3,
    }
}

fn kind_from_u8(v: u8) -> Result<VirtioDeviceKind, SnapshotError> {
    match v {
        0 => Ok(VirtioDeviceKind::Block),
        1 => Ok(VirtioDeviceKind::Gpu),
        2 => Ok(VirtioDeviceKind::Input),
        3 => Ok(VirtioDeviceKind::Unused),
        _ => Err(SnapshotError::Corrupt(format!("bad virtio kind {v}"))),
    }
}

/// The expected kind for a virtio slot index (0 = blk, 1 = gpu,
/// 2 = input, 3 = unused). Decode rejects a slot whose kind
/// does not match its position.
fn expected_kind(slot: usize) -> VirtioDeviceKind {
    match slot {
        0 => VirtioDeviceKind::Block,
        1 => VirtioDeviceKind::Gpu,
        2 => VirtioDeviceKind::Input,
        _ => VirtioDeviceKind::Unused,
    }
}

fn encode_payload(s: &Snapshot) -> Vec<u8> {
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
    for p in s.plic_priorities {
        w.u32(p);
    }
    w.u32(s.plic_pending);
    w.u32(s.plic_enable.len() as u32);
    for v in &s.plic_enable {
        w.u32(*v);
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
    }
    w.buf
}

fn corrupt(msg: &str) -> SnapshotError {
    SnapshotError::Corrupt(msg.to_string())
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
        if v > 1 {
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
    let mut plic_priorities = [0u32; 32];
    for v in plic_priorities.iter_mut() {
        *v = r.u32()?;
    }
    let plic_pending = r.u32()?;
    let n_en = r.u32()? as usize;
    if n_en != 2 * harts {
        return Err(corrupt("PLIC enable count differs from 2*harts"));
    }
    let mut plic_enable = Vec::with_capacity(n_en);
    for _ in 0..n_en {
        plic_enable.push(r.u32()?);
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
    if n_slots != 4 {
        return Err(corrupt("virtio slot count is not 4"));
    }
    let mut virtio = Vec::with_capacity(n_slots);
    for slot_idx in 0..n_slots {
        let kind = kind_from_u8(r.u8()?)?;
        if kind != expected_kind(slot_idx) {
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
        if n_q != 2 {
            return Err(corrupt("virtio queue count is not 2"));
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
        virtio.push(VirtioSlotSnapshot {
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
        });
    }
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
            VirtioDeviceKind::Unused,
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
            }],
            ram: vec![0xaa; 16],
            hart_steps: vec![42],
            mtime_base: 5,
            hart_states: vec![1],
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
            plic_priorities: [0; 32],
            plic_pending: 1 << 10,
            plic_enable: vec![0, 1 << 10],
            plic_threshold: vec![0, 0],
            fb_width: 2,
            fb_height: 1,
            fb_stride: 8,
            fb_format: 0,
            fb_enabled: true,
            fb_pixels: vec![0; 8],
            virtio,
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
        assert_eq!(back.disk_path.as_deref(), Some("/tmp/disk.img"));
        assert_eq!(back.uart_input, b"hi");
        assert_eq!(back.plic_pending, 1 << 10);
        assert_eq!(back.virtio.len(), 4);
        assert_eq!(back.virtio[0].blk_capacity, Some(0));
        assert!(back.virtio[1].gpu.is_some());
        assert!(back.virtio[2].input.is_some());
        assert!(back.virtio[3].gpu.is_none());
        let header = peek_header(&bytes).expect("header peeks");
        assert_eq!(header.harts, 1);
        assert_eq!(header.ram_size, 16);
        assert_eq!(header.version, SNAPSHOT_FORMAT_VERSION);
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
