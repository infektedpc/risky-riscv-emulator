//! Memory bus trait and a flat (identity-mapped) bus for user-mode use.
//!
//! The `MemoryBus` trait is the only way the CPU touches memory: every
//! access returns `Result<_, Trap>`, so alignment and permission faults
//! surface as traps and never panic. Sv39 translation hooks onto this
//! trait in Round 6 (`fetch_u32`/`fetch_u16` are the fetch-side hooks;
//! the walk itself lives here too) — the trait shape is already the one
//! the full-system bus will implement.

/// RISC-V exception causes (the `cause` values from the privileged spec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapKind {
    InstructionAddressMisaligned,
    InstructionAccessFault,
    IllegalInstruction,
    Breakpoint,
    LoadAddressMisaligned,
    LoadAccessFault,
    StoreAddressMisaligned,
    StoreAccessFault,
    EcallU,
    EcallS,
    EcallM,
    InstructionPageFault,
    LoadPageFault,
    StorePageFault,
    /// Hypervisor (Stage 4): a G-stage (second-stage) fault.
    /// `tval` is the faulting guest-physical address; the CPU
    /// writes `htval`/`mtval` = GPA >> 2 for these. Causes:
    /// 20 instruction, 21 load, 23 store/AMO guest-page fault.
    InstructionGuestPageFault,
    LoadGuestPageFault,
    /// Hypervisor: an instruction that is illegal in VS-mode
    /// (cause 22) — e.g. an H-only op executed in VS, or SRET /
    /// SFENCE.VMA / WFI in VS with hstatus.VTSR / VTVM / VTW
    /// set. `tval` is the faulting instruction word (the CPU
    /// also writes it to `htinst`).
    VirtualInstruction,
    StoreGuestPageFault,
    /// Hypervisor: ECALL from VS-mode (cause 10). VU ECALLs
    /// stay EcallU (cause 8); HS ECALLs stay EcallS (9).
    EcallVS,
}

impl TrapKind {
    /// The `mcause`/`scause` code for this exception (interrupt bit clear).
    pub fn cause(&self) -> u64 {
        match self {
            TrapKind::InstructionAddressMisaligned => 0,
            TrapKind::InstructionAccessFault => 1,
            TrapKind::IllegalInstruction => 2,
            TrapKind::Breakpoint => 3,
            TrapKind::LoadAddressMisaligned => 4,
            TrapKind::LoadAccessFault => 5,
            TrapKind::StoreAddressMisaligned => 6,
            TrapKind::StoreAccessFault => 7,
            TrapKind::EcallU => 8,
            TrapKind::EcallS => 9,
            TrapKind::EcallM => 11,
            TrapKind::InstructionPageFault => 12,
            TrapKind::LoadPageFault => 13,
            TrapKind::StorePageFault => 15,
            TrapKind::InstructionGuestPageFault => 20,
            TrapKind::LoadGuestPageFault => 21,
            TrapKind::VirtualInstruction => 22,
            TrapKind::StoreGuestPageFault => 23,
            TrapKind::EcallVS => 10,
        }
    }
}

/// A synchronous exception: its kind plus the faulting value (`mtval`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trap {
    pub kind: TrapKind,
    pub tval: u64,
}

impl Trap {
    pub fn new(kind: TrapKind, tval: u64) -> Self {
        Self { kind, tval }
    }
}

/// A fetched + decoded instruction: the decoded form, the raw
/// 32-bit word (for `illegal` tvals), the length in bytes, and
/// whether it came from the decode cache (`true` means no
/// `decode()` call ran for it — the profiling counter
/// `Cpu::decode_calls` only counts cache misses).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decoded {
    pub instr: crate::decode::Instruction,
    pub raw: u32,
    pub len: u64,
    pub cached: bool,
}

/// Max instructions in one decoded block (Stage 6, block
/// chaining): 32, the same cap as the old inline block loop,
/// so a block is at most one old block's worth of
/// fall-through instructions.
pub const BLOCK_INSTRS: usize = 32;

/// Max instructions retired by one `step()` call when blocks
/// are chained (Stage 6): four blocks' worth. Interrupt
/// latency stays bounded because the CPU checks for a pending
/// interrupt at every block boundary, not only at the cap.
pub const CHAIN_MAX: u64 = 128;

/// Result of fetching one decoded block (see
/// [`MemoryBus::fetch_block`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockInfo {
    /// Instructions in `out[0..len]` (0 when the first fetch
    /// faulted — see `fault`).
    pub len: usize,
    /// The last instruction is a control transfer (Jal/Jalr/
    /// Branch): its target is the next block's start, so the
    /// CPU chains to it instead of returning to the dispatcher.
    pub ends_control: bool,
    /// The last instruction ends chaining after it retires
    /// (a CSR write, fence, WFI, return, vector op, ECALL/
    /// EBREAK, or an Illegal): the CPU must return to `step()`
    /// so VM state is re-synced before the next instruction.
    pub ends_terminator: bool,
    /// Fetch fault part-way through the block: the CPU executes
    /// the `len` fetched prefix first, then takes this trap at
    /// `fault_pc` — the faulting instruction is never skipped.
    pub fault: Option<(u64, Trap)>,
}

/// True when `instr` is a control transfer (Jal/Jalr/Branch).
/// A block ends after one of these: the target is the next
/// block's start (the successor pointer, in effect).
pub fn is_control_transfer(instr: &crate::decode::Instruction) -> bool {
    matches!(
        instr,
        crate::decode::Instruction::Jal { .. }
            | crate::decode::Instruction::Jalr { .. }
            | crate::decode::Instruction::Branch { .. }
    )
}

/// True when executing `instr` must end a block after it
/// retires: it changes machine state the block loop cannot see
/// (a CSR write, a fence, a privilege change, sleep, a vector
/// op). This is the same rule `Cpu::block_terminates` uses —
/// it delegates to this function, so the two cannot drift.
/// A CSR op writes iff it is CSRRW, or CSRRS/CSRRC with a
/// nonzero source (rs1 != x0 / zimm != 0) — the read-only
/// forms are plain reads and the block continues past them.
pub fn is_block_terminator(instr: &crate::decode::Instruction) -> bool {
    use crate::decode::{CsrOp, CsrSrc};
    match instr {
        crate::decode::Instruction::Csr { op, src, .. } => match op {
            CsrOp::Write => true,
            CsrOp::Set | CsrOp::Clear => match src {
                CsrSrc::Reg(r) => *r != 0,
                CsrSrc::Imm(i) => *i != 0,
            },
        },
        crate::decode::Instruction::Fence
        | crate::decode::Instruction::FenceI
        | crate::decode::Instruction::SfenceVma { .. }
        | crate::decode::Instruction::Hfence { .. }
        | crate::decode::Instruction::Hlv { .. }
        | crate::decode::Instruction::Hsv { .. }
        | crate::decode::Instruction::Wfi
        | crate::decode::Instruction::Mret
        | crate::decode::Instruction::Sret
        | crate::decode::Instruction::Hret
        | crate::decode::Instruction::VSet { .. }
        | crate::decode::Instruction::VLoad { .. }
        | crate::decode::Instruction::VStore { .. }
        | crate::decode::Instruction::VOp { .. } => true,
        _ => false,
    }
}

/// Build one block starting at `pc` by fetching + decoding
/// sequentially into `out`, stopping after a control transfer,
/// a block-terminating instruction, an ECALL/EBREAK, an
/// Illegal, or [`BLOCK_INSTRS`] instructions. A fetch fault
/// stops the build and is reported in `BlockInfo::fault`
/// (the prefix already in `out` still executes first).
/// This is the shared builder for the trait-default
/// `fetch_block` and for the cached overrides below.
pub fn build_block<B: MemoryBus + ?Sized>(
    bus: &mut B,
    pc: u64,
    out: &mut [Decoded; BLOCK_INSTRS],
) -> Result<BlockInfo, Trap> {
    let mut len = 0usize;
    let mut cur_pc = pc;
    let mut info = BlockInfo {
        len: 0,
        ends_control: false,
        ends_terminator: false,
        fault: None,
    };
    while len < BLOCK_INSTRS {
        match bus.fetch_decoded(cur_pc) {
            Ok(decoded) => {
                let (instr, dlen) = (decoded.instr, decoded.len);
                out[len] = decoded;
                len += 1;
                cur_pc = cur_pc.wrapping_add(dlen);
                if is_control_transfer(&instr) {
                    info.ends_control = true;
                    break;
                }
                if is_block_terminator(&instr)
                    || matches!(
                        instr,
                        crate::decode::Instruction::Ecall
                            | crate::decode::Instruction::Ebreak
                            | crate::decode::Instruction::Illegal(_)
                    )
                {
                    info.ends_terminator = true;
                    break;
                }
            }
            Err(trap) => {
                info.fault = Some((cur_pc, trap));
                break;
            }
        }
    }
    info.len = len;
    Ok(info)
}

/// One cached decoded block (Stage 6): up to [`BLOCK_INSTRS`]
/// decoded instructions starting at `start_pc`, with the
/// physical addresses of its first and last instructions so
/// a code write to either page invalidates it (see
/// [`BlockCache`]). `tag` names the translation state it was
/// built under (satp/vsatp/hgatp/privilege/virt/pmm for a
/// translating bus, 0 for a flat bus); `gen` is the bus's
/// code generation at build time (bumped by FENCE.I,
/// SFENCE.VMA, satp/hypervisor changes, and snapshot
/// restore); `epoch0`/`epoch1` are the per-page code-write
/// epochs for the first/last instruction pages.
#[derive(Debug, Clone, Copy)]
struct BlockEntry {
    valid: bool,
    start_pc: u64,
    start_pa: u64,
    end_pa: u64,
    tag: u64,
    gen: u64,
    epoch0: u64,
    epoch1: u64,
    len: usize,
    ends_control: bool,
    ends_terminator: bool,
    instrs: [Decoded; BLOCK_INSTRS],
}

impl BlockEntry {
    const INVALID: Self = Self {
        valid: false,
        start_pc: 0,
        start_pa: 0,
        end_pa: 0,
        tag: 0,
        gen: 0,
        epoch0: 0,
        epoch1: 0,
        len: 0,
        ends_control: false,
        ends_terminator: false,
        instrs: [Decoded {
            instr: crate::decode::Instruction::Illegal(0),
            raw: 0,
            len: 2,
            cached: false,
        }; BLOCK_INSTRS],
    };
}

/// Decoded-block table (Stage 6, block chaining), shared by
/// [`FlatMemory`] and [`Sv39Memory`].
///
/// Direct-mapped, 256 entries keyed by block-start PC, each
/// holding a whole block so the CPU can execute a block
/// without a `fetch_decoded` call per instruction, then jump
/// straight to the successor block (the block after a control
/// transfer) instead of returning to the dispatcher.
///
/// Correctness (no stale blocks — this is the part that has
/// to be right, or chaining is a bug factory):
/// * Per-page code-write epochs: `epochs[hash(pa page)]` is
///   bumped on every store to that physical page (via the
///   same paths that invalidate the decode cache). A block
///   lookup re-checks the epochs for its first and last
///   instruction pages; a mismatch is a miss and the block
///   is rebuilt from the new bytes. A hash collision only
///   causes a spurious rebuild, never a stale hit.
/// * `gen` is bumped on FENCE.I, SFENCE.VMA, satp /
///   hypervisor-state changes, and snapshot restore, so a
///   page-table remap (which the guest must fence) cannot
///   serve a block built under the old mapping.
/// * `tag` + `start_pa` are checked on lookup: a block built
///   under a different root / privilege / virtualization
///   state, or for a VA that now maps to a different PA,
///   misses. Decoded instructions depend only on the bytes
///   at the PA, and every memory access inside a block still
///   goes through the bus with the current translation
///   state, so a hit is only ever served for identical bytes.
/// * Cross-hart code writes are not invalidated here, exactly
///   as the per-hart decode cache is not today: code is
///   read-only after load in practice, and a hart that writes
///   another hart's code must FENCE.I on that hart.
pub struct BlockCache {
    entries: Box<[BlockEntry; BLOCK_CACHE_SIZE]>,
    epochs: Box<[u64; BLOCK_EPOCH_SIZE]>,
    gen: u64,
}

/// Direct-mapped block-table size (power of two).
pub const BLOCK_CACHE_SIZE: usize = 256;

/// Per-page code-write epoch table size (power of two).
const BLOCK_EPOCH_SIZE: usize = 1024;

impl Default for BlockCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockCache {
    pub fn new() -> Self {
        Self {
            entries: vec![BlockEntry::INVALID; BLOCK_CACHE_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("block cache is BLOCK_CACHE_SIZE entries"),
            epochs: Box::new([0u64; BLOCK_EPOCH_SIZE]),
            gen: 0,
        }
    }

    fn epoch_idx(pa: u64) -> usize {
        ((pa >> 12) as usize) & (BLOCK_EPOCH_SIZE - 1)
    }

    /// A store wrote to physical page `pa`: bump its epoch.
    /// Called from the same paths that invalidate the decode
    /// cache, so the two caches always agree about staleness.
    pub fn bump_page(&mut self, pa: u64) {
        let idx = Self::epoch_idx(pa);
        self.epochs[idx] = self.epochs[idx].wrapping_add(1);
    }

    /// Something changed the translation state globally
    /// (FENCE.I, SFENCE.VMA, a satp / hypervisor change):
    /// every cached block is stale until rebuilt.
    pub fn bump_gen(&mut self) {
        self.gen = self.gen.wrapping_add(1);
    }

    /// Snapshot restore: drop every cached block outright.
    pub fn flush(&mut self) {
        for e in self.entries.iter_mut() {
            e.valid = false;
        }
        self.gen = self.gen.wrapping_add(1);
    }

    /// Look a block up by its start VA/PA and translation
    /// tag. Returns (len, ends_control, ends_terminator,
    /// instrs) on a hit — a copy, so the caller executes
    /// from its own buffer and the cache is never borrowed
    /// across execution.
    pub fn lookup(
        &self,
        start_pc: u64,
        start_pa: u64,
        tag: u64,
    ) -> Option<(usize, bool, bool, [Decoded; BLOCK_INSTRS])> {
        let idx = ((start_pc >> 1) as usize) & (BLOCK_CACHE_SIZE - 1);
        let e = self.entries[idx];
        if !e.valid || e.start_pc != start_pc || e.start_pa != start_pa || e.tag != tag {
            return None;
        }
        if e.gen != self.gen {
            return None;
        }
        if self.epochs[Self::epoch_idx(e.start_pa)] != e.epoch0
            || self.epochs[Self::epoch_idx(e.end_pa)] != e.epoch1
        {
            return None;
        }
        Some((e.len, e.ends_control, e.ends_terminator, e.instrs))
    }

    /// Insert a freshly built block. `end_pa` is the physical
    /// address of its last instruction.
    pub fn insert(
        &mut self,
        start_pc: u64,
        start_pa: u64,
        end_pa: u64,
        tag: u64,
        instrs: &[Decoded; BLOCK_INSTRS],
        info: BlockInfo,
    ) {
        let idx = ((start_pc >> 1) as usize) & (BLOCK_CACHE_SIZE - 1);
        self.entries[idx] = BlockEntry {
            valid: true,
            start_pc,
            start_pa,
            end_pa,
            tag,
            gen: self.gen,
            epoch0: self.epochs[Self::epoch_idx(start_pa)],
            epoch1: self.epochs[Self::epoch_idx(end_pa)],
            len: info.len,
            ends_control: info.ends_control,
            ends_terminator: info.ends_terminator,
            instrs: *instrs,
        };
    }
}

/// A GDB watchpoint (Stage 7): a virtual-address range that
/// stops the guest when a data access overlaps it. `kind`
/// names which accesses count: `Read` (Z3), `Write` (Z4), or
/// `Access` (either — used for AMO read-modify-writes, which
/// are both). An instruction fetch never counts: fetches go
/// through `fetch_u16` / `fetch_u32` / `fetch_decoded`, not
/// through the data read/write path, so a watchpoint on code
/// bytes does not fire when the code merely executes (use a
/// Z2 hardware breakpoint for that — pc-checked, like Z0/Z1).
/// A hit is recorded only for an access that succeeds: a
/// faulting access traps instead, and the hit never latches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchpointKind {
    Read,
    Write,
    Access,
}

/// One watchpoint: `[addr, addr + len)` in guest virtual
/// addresses. `len` is 0 only for a watchpoint that was never
/// armed (see [`Watchpoint::matches`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watchpoint {
    pub addr: u64,
    pub len: u64,
    pub kind: WatchpointKind,
}

impl Watchpoint {
    /// True when a data access of `len` bytes at `addr`, of
    /// `kind`, overlaps this watchpoint's range and the kind
    /// matches (`Access` matches either direction).
    pub fn matches(&self, addr: u64, len: u64, kind: WatchpointKind) -> bool {
        if self.len == 0 || len == 0 {
            return false;
        }
        let kind_ok = match (self.kind, kind) {
            (WatchpointKind::Access, _) => true,
            (_, WatchpointKind::Access) => true,
            (a, b) => a == b,
        };
        if !kind_ok {
            return false;
        }
        let self_end = self.addr.saturating_add(self.len);
        let acc_end = addr.saturating_add(len);
        addr < self_end && self.addr < acc_end
    }
}

/// A recorded watchpoint hit: the watchpoint's own address
/// (what GDB's `watch:` stop reply reports) and which kind
/// of access triggered it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchpointHit {
    pub addr: u64,
    pub kind: WatchpointKind,
}

/// Record a data access against the installed watchpoints: the
/// first matching watchpoint latches a hit (later accesses in the
/// same step do not overwrite it), only while enabled. Callers
/// invoke this only after the access succeeded, so a faulting
/// access never latches. The one rule both buses
/// ([`FlatMemory`], [`Sv39Memory`]) share.
fn note_watchpoint_access(
    enabled: bool,
    watchpoints: &[Watchpoint],
    hit: &mut Option<WatchpointHit>,
    addr: u64,
    len: u64,
    kind: WatchpointKind,
) {
    if !enabled || hit.is_some() {
        return;
    }
    for wp in watchpoints {
        if wp.matches(addr, len, kind) {
            *hit = Some(WatchpointHit {
                addr: wp.addr,
                kind: wp.kind,
            });
            return;
        }
    }
}

/// Physical Memory Protection (Stage 8) with Smepmp: 16
/// entries, as in the privileged spec §3.7 plus the Smepmp
/// `mseccfg` enhancements (MML/MMWP/RLB).
///
/// * One entry is a masked `pmpcfg` byte (L/A/R/W/X) plus a
///   `pmpaddr` value (physical address >> 2, 54 bits on RV64).
///   The addressing modes are OFF (A=0, never matches), TOR
///   (A=1: `[pmpaddr[i-1]<<2, pmpaddr[i]<<2)`, lower bound 0
///   for i=0), NA4 (A=2: one 4-byte word), and NAPOT (A=3:
///   a naturally aligned power-of-two region, size from the
///   trailing ones of `pmpaddr`).
/// * Matching is lowest-numbered-entry-wins. With
///   `mseccfg` = 0 the legacy rules apply exactly: no matching
///   entry denies S/U and allows M; a matching UNLOCKED entry
///   allows an M-mode access regardless of its R/W/X bits; a
///   matching LOCKED entry enforces its permissions on M too.
///   (This is why the firmware grant in
///   `CsrFile::apply_firmware_pmp` is unlocked: it grants S/U
///   without constraining M.)
/// * Smepmp: MMWP flips the M-mode no-match default to denied.
///   MML replaces the permission rule with the Smepmp truth
///   table over {L,R,W,X} (see [`pmp_mml_perms`]): L marks an
///   M-mode-only rule, no L an S/U-mode-only rule, and the
///   RW=01 / LRWX=1111 encodings are Shared-Regions; M-mode
///   execution from a region with no matching rule is denied
///   even when MMWP is clear (rule 4c). RLB and the sticky
///   MML/MMWP bits are CSR-write rules, in `csr.rs`.
/// * Page-table-walk PTE reads ARE PMP-checked (privileged
///   spec §3.7: "PMP checks are also applied to page-table
///   accesses for virtual-address translation, for which the
///   effective privilege mode is S"; §4.3.2: a PTE access that
///   violates a PMP check raises an access exception
///   corresponding to the original access type). Every PTE
///   fetch — first-stage, G-stage, and the host-PA read of a
///   VS-stage PTE — goes through `read_pte`, which checks the
///   8-byte PTE as an S-mode load before reading it. Explicit
///   CPU accesses (fetch / load / store / AMO / LR / SC,
///   including HLV) are checked at their final physical
///   address, as before.
/// * The DTB advertises `smepmp` in `riscv,isa-extensions`
///   (there is no standard PMP property): firmware discovers
///   the 16 entries by probing the CSRs, exactly as OpenSBI
///   does.
// Number of PMP entries implemented (pmpcfg0 + pmpcfg2).
pub const PMP_ENTRIES: usize = 16;

/// One PMP entry: the masked `pmpcfg` byte and the raw
/// `pmpaddr` value (already masked to 54 bits by the CSR file).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PmpEntry {
    pub cfg: u8,
    pub addr: u64,
}

impl PmpEntry {
    /// An OFF entry (never matches).
    pub const OFF: Self = Self { cfg: 0, addr: 0 };

    /// Addressing mode: 0 OFF, 1 TOR, 2 NA4, 3 NAPOT.
    pub fn mode(&self) -> u8 {
        (self.cfg >> 3) & 0x3
    }

    /// Locked bit (L).
    pub fn locked(&self) -> bool {
        self.cfg & 0x80 != 0
    }

    fn read(&self) -> bool {
        self.cfg & 1 != 0
    }

    fn write(&self) -> bool {
        self.cfg & 2 != 0
    }

    fn exec(&self) -> bool {
        self.cfg & 4 != 0
    }

    /// The physical range `[lo, hi)` this entry matches, or
    /// `None` when A=OFF. `prev_addr` is `pmpaddr[i-1]` (0 for
    /// i=0) — TOR's lower bound. A TOR range with hi <= lo is
    /// empty and never matches (it is still `Some`, so the
    /// caller can tell "matched an empty range" from "OFF" —
    /// both deny, but only the first is a match).
    pub fn range(&self, prev_addr: u64) -> Option<(u64, u64)> {
        match self.mode() {
            0 => None,
            1 => {
                let lo = prev_addr << 2;
                let hi = self.addr << 2;
                Some((lo, hi))
            }
            2 => {
                let lo = self.addr << 2;
                Some((lo, lo.wrapping_add(4)))
            }
            _ => {
                // NAPOT: trailing ones of pmpaddr count the size.
                // t trailing ones -> size 2^(t+3), base aligned to
                // size (the low t bits of pmpaddr are the ones).
                let t = self.addr.trailing_ones();
                let size = if t >= 61 { u64::MAX } else { 1u64 << (t + 3) };
                let base = if t >= 64 {
                    0
                } else {
                    (self.addr & !((1u64 << t).wrapping_sub(1))) << 2
                };
                Some((base, base.saturating_add(size)))
            }
        }
    }

    /// Whether this entry permits an access of `kind` (the
    /// page-table permission sense: fetch needs X, load needs
    /// R, store needs W; HLVX needs X, like its PTE check).
    fn permits(&self, kind: AccessKind) -> bool {
        match kind {
            AccessKind::Fetch => self.exec(),
            AccessKind::Load => self.read(),
            AccessKind::Store => self.write(),
            AccessKind::Hlvx => self.exec(),
        }
    }
}

/// The range `[lo, hi)` of the lowest-numbered PMP entry
/// matching `pa`, or `None` when no entry matches.
pub fn pmp_match_range(entries: &[PmpEntry; PMP_ENTRIES], pa: u64) -> Option<(u64, u64)> {
    for i in 0..PMP_ENTRIES {
        let prev = if i == 0 { 0 } else { entries[i - 1].addr };
        if let Some((lo, hi)) = entries[i].range(prev) {
            if pa >= lo && pa < hi {
                return Some((lo, hi));
            }
        }
    }
    None
}

/// The Smepmp permission table for `mseccfg`.MML=1, indexed
/// by LRWX (L<<3 | R<<2 | W<<1 | X). Each entry is
/// `(m_perms, su_perms)` as R=1/W=2/X=4 masks. From the
/// Smepmp spec's truth table ("Truth table when
/// mseccfg.MML is set"): L marks an M-mode-only rule, no L
/// an S/U-mode-only rule, RW=01 and LRWX=1111 are
/// Shared-Regions (unlocked shared data is never executable;
/// locked shared code is never writable; LRWX=1111 is
/// read-only for both).
const PMP_MML_TABLE: [(u8, u8); 16] = [
    (0, 0),         // 0000 inaccessible
    (0, 0b100),     // 0001 S/U execute-only
    (0b011, 0b001), // 0010 shared data: M RW, S/U R
    (0b011, 0b011), // 0011 shared data: M RW, S/U RW
    (0, 0b001),     // 0100 S/U read-only
    (0, 0b101),     // 0101 S/U read/execute
    (0, 0b011),     // 0110 S/U read/write
    (0, 0b111),     // 0111 S/U read/write/execute
    (0, 0),         // 1000 locked inaccessible
    (0b100, 0),     // 1001 locked execute-only (M)
    (0b100, 0b100), // 1010 locked shared code: X for both
    (0b101, 0b100), // 1011 locked shared code: M RX, S/U X
    (0b001, 0),     // 1100 locked read-only (M)
    (0b101, 0),     // 1101 locked read/execute (M)
    (0b011, 0),     // 1110 locked read/write (M)
    (0b001, 0b001), // 1111 locked shared data: R for both
];

/// The permission mask (R=1/W=2/X=4) one entry grants under
/// `mseccfg`.MML=1 to M-mode (`m_mode` true) or S/U-mode.
fn pmp_mml_perms(cfg: u8, m_mode: bool) -> u8 {
    let lrw = ((cfg >> 7) << 3) | ((cfg & 1) << 2) | (((cfg >> 1) & 1) << 1) | ((cfg >> 2) & 1);
    let (m_perms, su_perms) = PMP_MML_TABLE[lrw as usize];
    if m_mode {
        m_perms
    } else {
        su_perms
    }
}

/// Whether the PMP entries permit an access to `pa` of `kind`
/// at effective privilege `eff` (WARL encoding: 0 = U, 1 = S,
/// 3 = M), under `mseccfg` (Smepmp MML/MMWP; RLB does not
/// affect checks). Lowest matching entry decides.
///
/// * MML=0 (legacy): a matching unlocked entry allows M
///   outright; otherwise the entry's R/W/X bits decide.
/// * MML=1: the Smepmp truth table decides for both M and
///   S/U — there is no M bypass.
/// * No match: S/U always denied. M denied when MMWP=1
///   (whitelist policy), and M fetch denied when MML=1 even
///   with MMWP=0 (rule 4c: M-mode execution only from an
///   M-mode-only or locked shared executable rule); other
///   M accesses allowed.
fn pmp_permits(
    entries: &[PmpEntry; PMP_ENTRIES],
    mseccfg: u64,
    pa: u64,
    kind: AccessKind,
    eff: u64,
) -> bool {
    let mml = mseccfg & crate::csr::MSECCFG_MML != 0;
    for i in 0..PMP_ENTRIES {
        let prev = if i == 0 { 0 } else { entries[i - 1].addr };
        if let Some((lo, hi)) = entries[i].range(prev) {
            if pa >= lo && pa < hi {
                if mml {
                    let perms = pmp_mml_perms(entries[i].cfg, eff == 3);
                    let need = match kind {
                        AccessKind::Fetch | AccessKind::Hlvx => 0b100,
                        AccessKind::Load => 0b001,
                        AccessKind::Store => 0b010,
                    };
                    return perms & need != 0;
                }
                if eff == 3 && !entries[i].locked() {
                    return true;
                }
                return entries[i].permits(kind);
            }
        }
    }
    // No match.
    if eff != 3 {
        return false;
    }
    if mseccfg & crate::csr::MSECCFG_MMWP != 0 {
        return false;
    }
    if mml && kind == AccessKind::Fetch {
        return false;
    }
    true
}

/// Build the PMP entry table from a CSR file (the CPU pushes
/// this into the bus on every step via
/// [`MemoryBus::set_pmp`]).
pub fn pmp_entries_from_csrs(csrs: &crate::csr::CsrFile) -> [PmpEntry; PMP_ENTRIES] {
    let mut entries = [PmpEntry::OFF; PMP_ENTRIES];
    for (i, entry) in entries.iter_mut().enumerate() {
        *entry = PmpEntry {
            cfg: csrs.pmp_cfg(i),
            // Masked here as well as in the CSR write path: a
            // raw snapshot restore could carry unmasked bits.
            addr: csrs.raw(crate::csr::CSR_PMPADDR0 + i as u16) & crate::csr::PMPADDR_MASK,
        };
    }
    entries
}

/// The memory bus: byte-addressable, little-endian, fault-returning.
///
/// Reads take `&mut self` because a later device bus mutates on read
/// (e.g. popping a UART receive byte). Implementations must fault —
/// never panic — on misaligned, unmapped, or permission-violating
/// accesses.
pub trait MemoryBus {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap>;
    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap>;
    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap>;
    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap>;
    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap>;
    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap>;
    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap>;
    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap>;

    /// Instruction fetch. Default is a plain read; Round 6 overrides
    /// this with an X-permission check and Sv39 translation, so the CPU
    /// never needs a second fetch path.
    fn fetch_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.read_u32(addr)
    }

    /// Instruction fetch of one halfword. The CPU fetches in 16-bit
    /// halves (RVC: a 32-bit instruction may start on any 2-byte
    /// boundary), so this is the fetch-side hook alongside
    /// `fetch_u32`; Round 6 overrides both.
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.read_u16(addr)
    }

    /// Fetch and decode the instruction at `pc` in one call.
    /// Default: fetch the halfwords and decode (no caching) — the
    /// exact behaviour `Cpu::step_inner` used to inline. A
    /// translating bus overrides this with a physical-address-keyed
    /// decode cache, so hot code pays one decode per distinct
    /// instruction instead of one per execution. A compressed
    /// instruction that decodes to `Illegal` traps here with the
    /// halfword as `tval` (as the CPU used to do); a 4-byte
    /// `Illegal` is returned for `execute` to trap with the full
    /// word as `tval`.
    fn fetch_decoded(&mut self, pc: u64) -> Result<Decoded, Trap> {
        let lo = self.fetch_u16(pc)?;
        let (instr, raw, len) = if lo & 0x3 != 0x3 {
            // Compressed instruction: expand to its 32-bit equivalent.
            // A reserved expansion traps with the halfword as tval.
            let Some(expanded) = crate::decode::expand_compressed(lo) else {
                return Err(Trap::new(TrapKind::IllegalInstruction, lo as u64));
            };
            let instr = crate::decode::decode(expanded);
            if let crate::decode::Instruction::Illegal(_) = instr {
                return Err(Trap::new(TrapKind::IllegalInstruction, lo as u64));
            }
            (instr, expanded, 2)
        } else {
            let hi = self.fetch_u16(pc.wrapping_add(2))?;
            let raw = (lo as u32) | ((hi as u32) << 16);
            (crate::decode::decode(raw), raw, 4)
        };
        Ok(Decoded {
            instr,
            raw,
            len,
            cached: false,
        })
    }

    /// Fetch one decoded block starting at `pc` into `out`
    /// (Stage 6, block chaining). Default: build it on the spot
    /// with [`build_block`] — no caching, so any bus is correct
    /// even without a block table. [`FlatMemory`] and
    /// [`Sv39Memory`] override this with their [`BlockCache`]:
    /// a hit copies the cached block into `out` (marked
    /// `cached`) instead of re-fetching and re-decoding every
    /// instruction. The returned [`BlockInfo`] says whether
    /// the block ends with a control transfer (chain to its
    /// target) or a terminator (return to the dispatcher).
    fn fetch_block(
        &mut self,
        pc: u64,
        out: &mut [Decoded; BLOCK_INSTRS],
    ) -> Result<BlockInfo, Trap> {
        build_block(self, pc, out)
    }

    /// FENCE.I: drop cached decoded instructions. Default: no-op —
    /// only a bus with a decode cache has anything to drop. A guest
    /// must execute FENCE.I after modifying code it may execute
    /// (the same rule as real hardware), so a flush here plus
    /// precise invalidation on the CPU's own stores keeps the
    /// cache correct.
    fn fence_i(&mut self) {}

    /// Update the virtual-memory state used for translation: `satp`,
    /// the current privilege (WARL encoding: 0 = U, 1 = S, 3 = M),
    /// and the mstatus SUM/MXR bits. Default: no-op — only
    /// translating buses ([`Sv39Memory`]) use it. The CPU calls this
    /// at the top of every step, so state changed by the previous
    /// instruction (a CSR write, trap entry, or trap return) is
    /// visible to the next fetch.
    fn set_vm_state(&mut self, _satp: u64, _privilege: u64, _sum: bool, _mxr: bool) {}

    /// Set the effective privilege for loads/stores (MPRV, mstatus
    /// bit 17). The CPU calls this on every step after
    /// `set_vm_state`, when MPRV is set in M-mode; the data
    /// privilege then replaces the current privilege for
    /// translation and permission checks on loads and stores
    /// (never for fetches). Default: no-op — only translating
    /// buses ([`Sv39Memory`]) use it, and `set_vm_state` resets
    /// the data privilege to the current privilege, so a stale
    /// MPRV can never leak into a later step.
    fn set_data_privilege(&mut self, _privilege: u64) {}

    /// Set the hypervisor translation state (H extension,
    /// Stage 4): `hgatp` (the G-stage root, mode 0 = Bare,
    /// 8 = Sv39x4, 9 = Sv48x4), `vsatp` (the VS-stage root,
    /// used instead of `satp` when `virt` is true), and
    /// whether the hart is currently virtualized (V=1, i.e.
    /// VS/VU). `mxr_g` is the HS-level MXR bit: it makes
    /// execute-only pages readable at the G-stage (and, with
    /// `mxr` from `set_vm_state`, at the first stage too —
    /// the two are separate because `vsstatus`.MXR only
    /// overrides the first stage). Default: no-op — only
    /// translating buses ([`Sv39Memory`]) use it. The CPU
    /// calls this on every step, after `set_vm_state`.
    fn set_hypervisor_state(&mut self, _hgatp: u64, _vsatp: u64, _virt: bool, _mxr_g: bool) {}

    /// Set HLVX mode for the next load (H, Stage 4): loads check
    /// execute permission instead of read, in both translation
    /// stages. Default: no-op — only translating buses
    /// ([`Sv39Memory`]) use it. The CPU sets it around an
    /// HLVX load and clears it right after; `set_vm_state`
    /// also clears it, so a trapped HLVX can never leak the
    /// mode into the next step.
    fn set_hlvx(&mut self, _hlvx: bool) {}

    /// Set the pointer-masking modes (Ssnpm): `senvcfg`.PMM
    /// masks U/VU accesses, `henvcfg`.PMM masks VS accesses
    /// (S/HS masking is Smnpm and M masking is Smmpm, neither
    /// implemented here). For an HLV/HSV executed in U-mode
    /// at VU the CPU substitutes `hstatus`.HUPMM into the
    /// U/VU slot (see `Cpu::sync_hlv_state`). 0b10 = PMLEN 7;
    /// every other encoding is off here (00 is disabled, 01
    /// reserved, 11 is PMLEN
    /// 16, unimplemented — the CSR write path legalizes both
    /// to 00). Default: no-op — only translating buses
    /// ([`Sv39Memory`]) use it.
    fn set_pmm(&mut self, _senvcfg_pmm: u64, _henvcfg_pmm: u64) {}

    /// Push the PMP entries and `mseccfg` (Stage 8 + Smepmp,
    /// from the CPU's `pmpcfg`/`pmpaddr`/`mseccfg` CSRs — see
    /// [`pmp_entries_from_csrs`]). Default: no-op — only
    /// translating buses ([`Sv39Memory`]) enforce PMP; a flat
    /// user-mode bus has no M-mode firmware to configure it,
    /// and enforcing an all-OFF PMP there would deny every
    /// U-mode access. The CPU calls this on every step, so a
    /// PMP CSR write is visible to the next access.
    fn set_pmp(&mut self, _entries: &[PmpEntry; PMP_ENTRIES], _mseccfg: u64) {}

    /// Enable or suppress PMP enforcement (Stage 8). The GDB
    /// stub turns it off while it does its own memory
    /// reads/writes (`m` / `M` / `X` packets): a debugger
    /// access bypasses PMP, like a real debug module (the
    /// physical `read_pa`/`write_pa` path bypasses the
    /// translating bus entirely). Guest accesses always
    /// enforce. Default: no-op.
    fn set_pmp_enabled(&mut self, _enabled: bool) {}

    /// Install the GDB watchpoints for this bus (Stage 7,
    /// Z3/Z4). Replaces any previous set and clears a latched
    /// hit, so re-installing the same list re-arms the
    /// watchpoints. Default: no-op — only buses that
    /// implement watchpoints ([`FlatMemory`], [`Sv39Memory`])
    /// store them; a plain device bus never sees guest data
    /// accesses through this trait.
    fn set_watchpoints(&mut self, _wps: &[Watchpoint]) {}

    /// The first watchpoint hit recorded since the last
    /// [`MemoryBus::clear_watch_hit`] (or since the list was
    /// installed), if any. Default: None.
    fn watch_hit(&self) -> Option<WatchpointHit> {
        None
    }

    /// Drop a latched watchpoint hit without changing the
    /// installed list. Default: no-op.
    fn clear_watch_hit(&mut self) {}

    /// Enable or suppress watchpoint recording (Stage 7). The
    /// GDB stub turns it off while it does its own memory
    /// reads/writes (`m` / `M` / `X` packets): a debugger
    /// access must not trip a watchpoint the guest set. Guest
    /// instruction accesses always record (when a list is
    /// installed). Default: no-op.
    fn set_watchpoints_enabled(&mut self, _enabled: bool) {}

    /// Register an LR/SC reservation for `hart` at `addr` in the
    /// shared bus. Default: no-op — a private bus (e.g.
    /// [`FlatMemory`]) has one hart, and the CPU's own
    /// `reservation` field is the whole story there. A shared bus
    /// (the system bus) records it so another hart's store to the
    /// same address can invalidate it (see
    /// [`MemoryBus::reservation_valid`]).
    fn register_reservation(&mut self, _hart: usize, _addr: u64) {}

    /// Drop `hart`'s reservation in the shared bus (on SC, trap, or
    /// interrupt). Default: no-op.
    fn clear_reservation(&mut self, _hart: usize) {}

    /// Is `hart`'s reservation at `addr` still valid — i.e. has no
    /// other hart stored to that address since the LR? Default:
    /// true — a private bus has no other hart to invalidate it.
    fn reservation_valid(&mut self, _hart: usize, _addr: u64) -> bool {
        true
    }

    /// Atomic read-modify-write (AMO.*): read the value at `addr`,
    /// apply `op` with `operand`, write the result back, and return
    /// the ORIGINAL value — atomically with respect to other harts.
    /// `size` is 1 (B, Zabha), 2 (H, Zabha), 4 (W) or 8 (D); the
    /// returned value is sign-extended for B/H/W. Default: plain
    /// read + compute + write — a private bus has one hart, so
    /// nothing can interleave. A shared bus must hold its atomicity
    /// lock across the whole operation.
    fn amo(&mut self, addr: u64, size: u64, op: AmoOp, operand: u64) -> Result<u64, Trap> {
        let (old, new_val) = match size {
            1 => {
                let old8 = self.read_u8(addr)?;
                (
                    crate::decode::sext8(old8),
                    amo_apply8(op, old8, operand as u8) as u64,
                )
            }
            2 => {
                let old16 = self.read_u16(addr)?;
                (
                    crate::decode::sext16(old16),
                    amo_apply16(op, old16, operand as u16) as u64,
                )
            }
            4 => {
                let old32 = self.read_u32(addr)?;
                let n32 = amo_apply32(op, old32, operand as u32);
                (crate::decode::sext32(old32), n32 as u64)
            }
            _ => {
                let old = self.read_u64(addr)?;
                (old, amo_apply64(op, old, operand))
            }
        };
        match size {
            1 => self.write_u8(addr, new_val as u8)?,
            2 => self.write_u16(addr, new_val as u16)?,
            4 => self.write_u32(addr, new_val as u32)?,
            _ => self.write_u64(addr, new_val)?,
        }
        Ok(old)
    }

    /// Atomic compare-and-swap (AMOCAS, Zacas): read the value at
    /// `addr`; if it equals `compare`, store `swap`. Returns the
    /// ORIGINAL value (sign-extended for B/H/W). `size` is 1 (B),
    /// 2 (H), 4 (W) or 8 (D); the 128-bit form is [`MemoryBus::cas_q`].
    /// Default: plain read + conditional write. A shared bus must
    /// hold its atomicity lock across the whole operation.
    fn cas(&mut self, addr: u64, size: u64, compare: u64, swap: u64) -> Result<u64, Trap> {
        // Read the old value, compare only the low `size` bytes,
        // and store `swap` (truncated to `size` bytes) on a match.
        let (old, matched) = match size {
            1 => {
                let old8 = self.read_u8(addr)?;
                (crate::decode::sext8(old8), old8 == compare as u8)
            }
            2 => {
                let old16 = self.read_u16(addr)?;
                (crate::decode::sext16(old16), old16 == compare as u16)
            }
            4 => {
                let old32 = self.read_u32(addr)?;
                (crate::decode::sext32(old32), old32 == compare as u32)
            }
            _ => {
                let old = self.read_u64(addr)?;
                (old, old == compare)
            }
        };
        if matched {
            match size {
                1 => self.write_u8(addr, swap as u8)?,
                2 => self.write_u16(addr, swap as u16)?,
                4 => self.write_u32(addr, swap as u32)?,
                _ => self.write_u64(addr, swap)?,
            }
        }
        Ok(old)
    }

    /// Atomic compare-and-swap of a 128-bit value (AMOCAS.Q,
    /// Zacas): read the 16 bytes at `addr` as two 64-bit halves;
    /// if they equal (`compare_lo`, `compare_hi`), store
    /// (`swap_lo`, `swap_hi`). Returns the original low half
    /// (the caller reads the high half from the destination
    /// register pair directly — see `Cpu::execute_amo`).
    /// Default: two plain 64-bit reads + conditional writes.
    fn cas_q(
        &mut self,
        addr: u64,
        compare_lo: u64,
        compare_hi: u64,
        swap_lo: u64,
        swap_hi: u64,
    ) -> Result<(u64, u64), Trap> {
        let old_lo = self.read_u64(addr)?;
        let old_hi = self.read_u64(addr.wrapping_add(8))?;
        if old_lo == compare_lo && old_hi == compare_hi {
            self.write_u64(addr, swap_lo)?;
            self.write_u64(addr.wrapping_add(8), swap_hi)?;
        }
        Ok((old_lo, old_hi))
    }

    /// Load-reserved: read the value at `addr` and register the
    /// reservation for `hart`. Default: read + `register_reservation`.
    fn lr(&mut self, hart: usize, addr: u64, size: u64) -> Result<u64, Trap> {
        let value = if size == 4 {
            crate::decode::sext32(self.read_u32(addr)?)
        } else {
            self.read_u64(addr)?
        };
        self.register_reservation(hart, addr);
        Ok(value)
    }

    /// Store-conditional: write `value` at `addr` only when `hart`'s
    /// reservation is still valid, and always clear the reservation
    /// (success or failure). Returns true on success. Default: check
    /// + conditional write. A shared bus must make the check+write
    /// atomic with respect to other harts' stores.
    fn sc(&mut self, hart: usize, addr: u64, size: u64, value: u64) -> Result<bool, Trap> {
        if !self.reservation_valid(hart, addr) {
            self.clear_reservation(hart);
            return Ok(false);
        }
        self.clear_reservation(hart);
        if size == 4 {
            self.write_u32(addr, value as u32)?;
        } else {
            self.write_u64(addr, value)?;
        }
        Ok(true)
    }

    /// The shared wall-clock time (CLINT mtime) when this bus has
    /// one. Default: None — the CPU then uses its own cycle counter
    /// for the TIME CSR, as today. A shared system bus returns
    /// Some(mtime) so `time` and `mtime` agree exactly on every
    /// hart (the kernel's scheduler starves when a deadline read
    /// from `time` lands behind `mtime`).
    fn shared_time(&self) -> Option<u64> {
        None
    }

    /// SFENCE.VMA: flush cached translations. Default: no-op —
    /// only a translating bus caches translations (see
    /// [`Sv39Memory`]). `va` / `asid` are the fence operands
    /// (`None` = the operand register was x0, i.e. "all"). A full
    /// flush is always correct; narrowing it is an optimization.
    fn sfence_vma(&mut self, _va: Option<u64>, _asid: Option<u64>) {}

    /// Read `out.len()` bytes at physical `addr` straight from
    /// RAM, bypassing MMIO dispatch. Returns false when any part
    /// is not RAM (the caller falls back to the ordinary path).
    /// Default: false — only a bus with directly addressable RAM
    /// implements this. The access must behave exactly like the
    /// ordinary read (same bounds and permissions); it only skips
    /// the dispatch.
    fn read_ram(&mut self, _addr: u64, _out: &mut [u8]) -> bool {
        false
    }

    /// Write `data` at physical `addr` straight to RAM. Returns
    /// false when any part is not RAM. Default: false. A bus that
    /// implements this must run the same side effects as its
    /// ordinary write path (e.g. LR/SC reservation invalidation).
    fn write_ram(&mut self, _addr: u64, _data: &[u8]) -> bool {
        false
    }

    /// Check that a store to `addr` would be permitted (translation,
    /// PMP, physical mapping) without modifying memory. Used by
    /// CBO.CLEAN/FLUSH/INVAL, which fault as stores. The default
    /// reads the byte and writes it back, remapping load trap
    /// kinds to their store counterparts.
    fn probe_store(&mut self, addr: u64) -> Result<(), Trap> {
        let v = self.read_u8(addr).map_err(|t| Trap {
            kind: match t.kind {
                TrapKind::LoadAccessFault => TrapKind::StoreAccessFault,
                TrapKind::LoadPageFault => TrapKind::StorePageFault,
                TrapKind::LoadGuestPageFault => TrapKind::StoreGuestPageFault,
                k => k,
            },
            tval: t.tval,
        })?;
        self.write_u8(addr, v)
    }
}

/// One AMO operation (funct5), as decoded by the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmoOp {
    Add,
    Swap,
    Xor,
    Or,
    And,
    Min,
    Max,
    Minu,
    Maxu,
}

/// Apply an AMO operation to 8-bit operands (Zabha).
pub fn amo_apply8(op: AmoOp, old: u8, operand: u8) -> u8 {
    match op {
        AmoOp::Add => old.wrapping_add(operand),
        AmoOp::Swap => operand,
        AmoOp::Xor => old ^ operand,
        AmoOp::Or => old | operand,
        AmoOp::And => old & operand,
        AmoOp::Min => (old as i8).min(operand as i8) as u8,
        AmoOp::Max => (old as i8).max(operand as i8) as u8,
        AmoOp::Minu => old.min(operand),
        AmoOp::Maxu => old.max(operand),
    }
}

/// Apply an AMO operation to 16-bit operands (Zabha).
pub fn amo_apply16(op: AmoOp, old: u16, operand: u16) -> u16 {
    match op {
        AmoOp::Add => old.wrapping_add(operand),
        AmoOp::Swap => operand,
        AmoOp::Xor => old ^ operand,
        AmoOp::Or => old | operand,
        AmoOp::And => old & operand,
        AmoOp::Min => (old as i16).min(operand as i16) as u16,
        AmoOp::Max => (old as i16).max(operand as i16) as u16,
        AmoOp::Minu => old.min(operand),
        AmoOp::Maxu => old.max(operand),
    }
}

/// Apply an AMO operation to 32-bit operands.
pub fn amo_apply32(op: AmoOp, old: u32, operand: u32) -> u32 {
    match op {
        AmoOp::Add => old.wrapping_add(operand),
        AmoOp::Swap => operand,
        AmoOp::Xor => old ^ operand,
        AmoOp::Or => old | operand,
        AmoOp::And => old & operand,
        AmoOp::Min => (old as i32).min(operand as i32) as u32,
        AmoOp::Max => (old as i32).max(operand as i32) as u32,
        AmoOp::Minu => old.min(operand),
        AmoOp::Maxu => old.max(operand),
    }
}

/// Apply an AMO operation to 64-bit operands.
pub fn amo_apply64(op: AmoOp, old: u64, operand: u64) -> u64 {
    match op {
        AmoOp::Add => old.wrapping_add(operand),
        AmoOp::Swap => operand,
        AmoOp::Xor => old ^ operand,
        AmoOp::Or => old | operand,
        AmoOp::And => old & operand,
        AmoOp::Min => (old as i64).min(operand as i64) as u64,
        AmoOp::Max => (old as i64).max(operand as i64) as u64,
        AmoOp::Minu => old.min(operand),
        AmoOp::Maxu => old.max(operand),
    }
}

/// Page permissions for [`FlatMemory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Perms {
    pub read: bool,
    pub write: bool,
    pub exec: bool,
}

impl Perms {
    pub const NONE: Self = Self {
        read: false,
        write: false,
        exec: false,
    };
    pub const R: Self = Self {
        read: true,
        write: false,
        exec: false,
    };
    pub const RW: Self = Self {
        read: true,
        write: true,
        exec: false,
    };
    pub const RX: Self = Self {
        read: true,
        write: false,
        exec: true,
    };
    pub const RWX: Self = Self {
        read: true,
        write: true,
        exec: true,
    };

    pub const fn new(read: bool, write: bool, exec: bool) -> Self {
        Self { read, write, exec }
    }
}

const PAGE_SIZE: u64 = 4096;

/// Flat, identity-mapped memory for user-mode use.
///
/// A `Vec`-backed region `[base, base + size)` with page-granular
/// R/W/X permissions. Unmapped accesses fault with an access fault;
/// multi-byte accesses to a misaligned address fault with an address-
/// misaligned trap. (The proven core instead handled unaligned loads
/// byte-wise; user-mode Linux binaries are normally aligned, and
/// faulting matches the strict-RISC-V behaviour the syscall bridge
/// will rely on. Revisit if a real binary trips it.)
pub struct FlatMemory {
    base: u64,
    data: Vec<u8>,
    perms: Vec<Perms>,
    /// Decoded-block table (Stage 6): VA == PA here, so the
    /// tag is always 0 and a store bumps the epoch for the
    /// page it wrote.
    blocks: BlockCache,
    /// GDB watchpoints (Stage 7, Z3/Z4): checked on every
    /// successful data read/write through this bus. Fetches
    /// bypass them (see `fetch_u16` / `fetch_u32`, which call
    /// `load` directly instead of the noting read path).
    watchpoints: Vec<Watchpoint>,
    /// False while the GDB stub does its own memory access
    /// (its reads/writes must not trip a watchpoint).
    watch_enabled: bool,
    /// First hit since install / last clear, if any.
    watch_hit: Option<WatchpointHit>,
}

impl FlatMemory {
    /// Create a region of `size` bytes at `base`, mapped RWX throughout.
    pub fn new(base: u64, size: usize) -> Self {
        let pages = size.div_ceil(PAGE_SIZE as usize);
        Self {
            base,
            data: vec![0; size],
            perms: vec![Perms::RWX; pages],
            blocks: BlockCache::new(),
            watchpoints: Vec::new(),
            watch_enabled: true,
            watch_hit: None,
        }
    }

    /// Record a data access against the installed watchpoints
    /// (see [`note_watchpoint_access`]).
    fn note_access(&mut self, addr: u64, len: u64, kind: WatchpointKind) {
        note_watchpoint_access(
            self.watch_enabled,
            &self.watchpoints,
            &mut self.watch_hit,
            addr,
            len,
            kind,
        );
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Set permissions for the pages overlapping `[addr, addr + len)`.
    /// Returns false if any part lies outside the region.
    pub fn map(&mut self, addr: u64, len: u64, perms: Perms) -> bool {
        if !self.in_range(addr, len) {
            return false;
        }
        for page in self.pages(addr, len) {
            self.perms[page] = perms;
        }
        true
    }

    /// Unmap the pages overlapping `[addr, addr + len)` (no permissions).
    /// Returns false if any part lies outside the region.
    pub fn unmap(&mut self, addr: u64, len: u64) -> bool {
        self.map(addr, len, Perms::NONE)
    }

    /// Raw byte copy into the region, bypassing permissions (loader use).
    /// Returns false if any part lies outside the region.
    /// A loader write may overwrite code a block was built from,
    /// so it bumps the code generation (any cached block misses
    /// and is rebuilt from the new bytes).
    pub fn write_bytes(&mut self, addr: u64, data: &[u8]) -> bool {
        let Some(off) = self.offset(addr, data.len() as u64) else {
            return false;
        };
        self.data[off..off + data.len()].copy_from_slice(data);
        self.blocks.bump_gen();
        true
    }

    /// Raw byte copy out of the region. Returns false if out of range.
    pub fn read_bytes(&self, addr: u64, out: &mut [u8]) -> bool {
        let Some(off) = self.offset(addr, out.len() as u64) else {
            return false;
        };
        out.copy_from_slice(&self.data[off..off + out.len()]);
        true
    }

    fn in_range(&self, addr: u64, len: u64) -> bool {
        self.offset(addr, len).is_some()
    }

    fn offset(&self, addr: u64, len: u64) -> Option<usize> {
        let start = addr.checked_sub(self.base)?;
        let end = start.checked_add(len)?;
        if (end as usize) > self.data.len() {
            return None;
        }
        Some(start as usize)
    }

    fn pages(&self, addr: u64, len: u64) -> Vec<usize> {
        let first = (addr - self.base) / PAGE_SIZE;
        let last = (addr - self.base + len - 1) / PAGE_SIZE;
        (first as usize..=last as usize).collect()
    }

    /// Alignment + permission check for an access of `len` bytes.
    fn check(&self, addr: u64, len: u64, write: bool) -> Result<(), Trap> {
        if len > 1 && !addr.is_multiple_of(len) {
            return Err(Trap::new(
                if write {
                    TrapKind::StoreAddressMisaligned
                } else {
                    TrapKind::LoadAddressMisaligned
                },
                addr,
            ));
        }
        let Some(_) = self.offset(addr, len) else {
            return Err(Trap::new(
                if write {
                    TrapKind::StoreAccessFault
                } else {
                    TrapKind::LoadAccessFault
                },
                addr,
            ));
        };
        for page in self.pages(addr, len) {
            let p = self.perms[page];
            let ok = if write { p.write } else { p.read };
            if !ok {
                return Err(Trap::new(
                    if write {
                        TrapKind::StoreAccessFault
                    } else {
                        TrapKind::LoadAccessFault
                    },
                    addr,
                ));
            }
        }
        Ok(())
    }

    fn load<const N: usize>(&self, addr: u64) -> Result<[u8; N], Trap> {
        self.check(addr, N as u64, false)?;
        let off = (addr - self.base) as usize;
        let mut buf = [0u8; N];
        buf.copy_from_slice(&self.data[off..off + N]);
        Ok(buf)
    }

    fn store<const N: usize>(&mut self, addr: u64, bytes: [u8; N]) -> Result<(), Trap> {
        self.check(addr, N as u64, true)?;
        let off = (addr - self.base) as usize;
        self.data[off..off + N].copy_from_slice(&bytes);
        // A store may overwrite code: bump the epoch for the
        // page(s) written, so any block built from those bytes
        // misses and is rebuilt (see BlockCache).
        self.blocks.bump_page(addr);
        if N > 1 {
            self.blocks.bump_page(addr.wrapping_add(N as u64 - 1));
        }
        Ok(())
    }
}

impl MemoryBus for FlatMemory {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap> {
        let v = self.load::<1>(addr)?[0];
        self.note_access(addr, 1, WatchpointKind::Read);
        Ok(v)
    }

    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        let v = u16::from_le_bytes(self.load::<2>(addr)?);
        self.note_access(addr, 2, WatchpointKind::Read);
        Ok(v)
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        let v = u32::from_le_bytes(self.load::<4>(addr)?);
        self.note_access(addr, 4, WatchpointKind::Read);
        Ok(v)
    }

    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap> {
        let v = u64::from_le_bytes(self.load::<8>(addr)?);
        self.note_access(addr, 8, WatchpointKind::Read);
        Ok(v)
    }

    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap> {
        self.store::<1>(addr, [value])?;
        self.note_access(addr, 1, WatchpointKind::Write);
        Ok(())
    }

    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap> {
        self.store::<2>(addr, value.to_le_bytes())?;
        self.note_access(addr, 2, WatchpointKind::Write);
        Ok(())
    }

    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap> {
        self.store::<4>(addr, value.to_le_bytes())?;
        self.note_access(addr, 4, WatchpointKind::Write);
        Ok(())
    }

    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap> {
        self.store::<8>(addr, value.to_le_bytes())?;
        self.note_access(addr, 8, WatchpointKind::Write);
        Ok(())
    }

    fn set_watchpoints(&mut self, wps: &[Watchpoint]) {
        self.watchpoints = wps.to_vec();
        self.watch_hit = None;
    }

    fn watch_hit(&self) -> Option<WatchpointHit> {
        self.watch_hit
    }

    fn clear_watch_hit(&mut self) {
        self.watch_hit = None;
    }

    fn set_watchpoints_enabled(&mut self, enabled: bool) {
        self.watch_enabled = enabled;
    }

    /// A fetch is not a load: an unmapped or misaligned fetch faults
    /// as an instruction access / instruction address-misaligned trap,
    /// not a load trap. (The CPU used to do this mapping itself and
    /// discarded the bus trap; now the bus reports the right kind and
    /// the CPU propagates it, so an Sv39 fetch page fault survives.)
    /// Permission is still the read permission — a fetch does not
    /// demand the exec bit here (unchanged from Round 1: code pages
    /// are mapped R+X by the loader, and user-mode behaviour is
    /// identical). Fetches call `load` directly, not the noting
    /// read path above: executing code at a watched address is
    /// not a data access and must not trip a watchpoint. The
    /// trap-kind remapping (load fault -> instruction fault)
    /// from the old `read_u16`/`read_u32` path is preserved.
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.load::<2>(addr)
            .map(u16::from_le_bytes)
            .map_err(|t| match t.kind {
                TrapKind::LoadAccessFault => Trap::new(TrapKind::InstructionAccessFault, t.tval),
                TrapKind::LoadAddressMisaligned => {
                    Trap::new(TrapKind::InstructionAddressMisaligned, t.tval)
                }
                _ => t,
            })
    }

    fn fetch_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.load::<4>(addr)
            .map(u32::from_le_bytes)
            .map_err(|t| match t.kind {
                TrapKind::LoadAccessFault => Trap::new(TrapKind::InstructionAccessFault, t.tval),
                TrapKind::LoadAddressMisaligned => {
                    Trap::new(TrapKind::InstructionAddressMisaligned, t.tval)
                }
                _ => t,
            })
    }

    /// RAM fast path: the same bounds + permission checks as a
    /// load/store, but straight into the caller's buffer, so a
    /// translating bus can skip the per-width dispatch after a
    /// TLB hit. `false` means "not fully in RAM with access
    /// allowed" and the caller falls back to the ordinary path.
    fn read_ram(&mut self, addr: u64, out: &mut [u8]) -> bool {
        if self.check(addr, out.len() as u64, false).is_err() {
            return false;
        }
        let off = (addr - self.base) as usize;
        out.copy_from_slice(&self.data[off..off + out.len()]);
        true
    }

    fn write_ram(&mut self, addr: u64, data: &[u8]) -> bool {
        if self.check(addr, data.len() as u64, true).is_err() {
            return false;
        }
        let off = (addr - self.base) as usize;
        self.data[off..off + data.len()].copy_from_slice(data);
        if !data.is_empty() {
            self.blocks.bump_page(addr);
            self.blocks
                .bump_page(addr.wrapping_add(data.len() as u64 - 1));
        }
        true
    }

    /// Decoded-block fetch with the block cache (Stage 6):
    /// a hit copies the cached block (marked `cached`) and
    /// returns it; a miss builds the block, caches it when
    /// it has no fetch fault, and returns it.
    fn fetch_block(
        &mut self,
        pc: u64,
        out: &mut [Decoded; BLOCK_INSTRS],
    ) -> Result<BlockInfo, Trap> {
        if let Some((len, ends_control, ends_terminator, instrs)) = self.blocks.lookup(pc, pc, 0) {
            for (i, d) in instrs.iter().take(len).enumerate() {
                let mut d = *d;
                d.cached = true;
                out[i] = d;
            }
            return Ok(BlockInfo {
                len,
                ends_control,
                ends_terminator,
                fault: None,
            });
        }
        let info = build_block(self, pc, out)?;
        if info.fault.is_none() && info.len > 0 {
            let mut bytes = 0u64;
            for d in out.iter().take(info.len) {
                bytes = bytes.wrapping_add(d.len);
            }
            let end_pc = pc.wrapping_add(bytes.wrapping_sub(out[info.len - 1].len));
            self.blocks.insert(pc, pc, end_pc, 0, out, info);
        }
        Ok(info)
    }

    /// FENCE.I drops every cached block (the generation bump
    /// makes every entry miss on its next lookup).
    fn fence_i(&mut self) {
        self.blocks.bump_gen();
    }
}

/// What an access is for: selects the fault kind and the permission
/// checks in the Sv39 walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AccessKind {
    Load,
    Store,
    Fetch,
    /// HLVX (H, Stage 4): a load that needs execute permission
    /// in place of read, in both stages. Faults report as
    /// load faults (13/15/21), never fetch faults.
    Hlvx,
}

impl AccessKind {
    /// The page-fault kind for this access.
    fn page_fault(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadPageFault,
            AccessKind::Store => TrapKind::StorePageFault,
            AccessKind::Fetch => TrapKind::InstructionPageFault,
            AccessKind::Hlvx => TrapKind::LoadPageFault,
        }
    }

    /// The guest-page-fault kind for this access (a G-stage
    /// fault, causes 20/21/23).
    fn guest_page_fault(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadGuestPageFault,
            AccessKind::Store => TrapKind::StoreGuestPageFault,
            AccessKind::Fetch => TrapKind::InstructionGuestPageFault,
            AccessKind::Hlvx => TrapKind::LoadGuestPageFault,
        }
    }

    /// The access-fault kind for this access (a PTE read that faults,
    /// or a physical access that faults after translation).
    fn access_fault(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadAccessFault,
            AccessKind::Store => TrapKind::StoreAccessFault,
            AccessKind::Fetch => TrapKind::InstructionAccessFault,
            AccessKind::Hlvx => TrapKind::LoadAccessFault,
        }
    }

    /// The address-misaligned kind for this access.
    fn misaligned(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadAddressMisaligned,
            AccessKind::Store => TrapKind::StoreAddressMisaligned,
            AccessKind::Fetch => TrapKind::InstructionAddressMisaligned,
            AccessKind::Hlvx => TrapKind::LoadAddressMisaligned,
        }
    }
}

/// One cached translation: a virtual page (4 KiB, 2 MiB, 1 GiB,
/// or 512 GiB for Sv48) mapped to a physical page, under one root
/// page table.
///
/// The tag is (`root_ppn`, `va_base`, `page_size`) — plus, for
/// the hypervisor (Stage 4), the G-stage root and the V bit:
/// a `satp`/`vsatp`/`hgatp` switch to a different root simply
/// misses, so no flush is needed on a CSR write — only
/// SFENCE.VMA / HFENCE flushes (which the guest must issue
/// after any page-table change, exactly as on real hardware).
/// Permissions are NOT cached as a verdict: the
/// leaf PTE's R/W/X/U bits are stored and re-checked per access
/// kind on every hit, so a load-created entry still faults a
/// fetch from a no-X page. The full leaf PTE and its address
/// are kept so a store hit can set the D bit in RAM (the kernel
/// uses D to know the page is dirty).
#[derive(Clone, Copy)]
struct TlbEntry {
    valid: bool,
    /// Root page-table PPN (satp/vsatp PPN) this entry was walked under.
    root_ppn: u64,
    /// Hypervisor (Stage 4): the G-stage root PPN (hgatp) and
    /// the V bit this entry was walked under. Two entries that
    /// differ only in these are different translations.
    hgatp_ppn: u64,
    virt: bool,
    /// Page-aligned virtual base.
    va_base: u64,
    /// Page-aligned physical base.
    pa_base: u64,
    /// Page size in bytes: 4096, 2 MiB, or 1 GiB.
    page_size: u64,
    /// Leaf PTE permission bits (R=2, W=4, X=8, U=16).
    flags: u64,
    /// Hypervisor (Stage 4): true when the first stage was
    /// Bare, so the entry's permissions were fully checked
    /// against the G-stage leaf at walk time and no
    /// first-stage U/SUM/MXR rules apply on a hit.
    bare_first: bool,
    /// Whether the D bit is already set in the leaf PTE in RAM
    /// (Svade: a store through an entry with `dirty == false`
    /// faults instead of setting D in RAM).
    dirty: bool,
}

impl TlbEntry {
    const INVALID: Self = Self {
        valid: false,
        root_ppn: 0,
        hgatp_ppn: 0,
        virt: false,
        va_base: 0,
        pa_base: 0,
        page_size: 0,
        flags: 0,
        bare_first: false,
        dirty: false,
    };
}

/// Direct-mapped TLB size (power of two). 128 entries cover the
/// kernel's hot pages several times over; a direct-mapped table
/// is one array read + one tag compare on the hit path.
const TLB_SIZE: usize = 128;

/// One decode-cache entry: the physical address of the
/// instruction's first halfword plus its decoded form. Keyed by
/// physical address (code bytes are identified by where they
/// live, not by which VA maps them), so a `satp` change or a VA
/// alias never makes an entry stale — only a write to those exact
/// bytes does, and stores invalidate precisely (see
/// `dcache_invalidate_range`).
#[derive(Debug, Clone, Copy)]
struct DecodeEntry {
    valid: bool,
    pa: u64,
    instr: crate::decode::Instruction,
    raw: u32,
    len: u8,
}

impl DecodeEntry {
    const INVALID: Self = Self {
        valid: false,
        pa: 0,
        instr: crate::decode::Instruction::Illegal(0),
        raw: 0,
        len: 0,
    };
}

/// Direct-mapped decode-cache size (power of two). 1024 entries
/// cover a boot's hot code several times over; a direct-mapped
/// table is one array read + one tag compare on the hit path.
const DCACHE_SIZE: usize = 1024;

/// Sv39/Sv48 translation over a physical bus.
///
/// `Sv39Memory<B>` wraps a physical [`MemoryBus`] and translates
/// every access through the page tables named by `satp` (mode 8 =
/// Sv39, 3 levels; mode 9 = Sv48, 4 levels, opt-in — the default
/// is Sv39; mode 0 = Bare passthrough). The translation state
/// (satp, privilege, SUM/MXR) is pushed in by the CPU via
/// [`MemoryBus::set_vm_state`] at the top of every step; until then
/// the wrapper starts in Bare M-mode (identity, no translation).
///
/// A per-hart software TLB (see [`TlbEntry`]) caches leaf
/// translations so a hot page costs one array lookup instead of a
/// 3-level walk. It is per-hart because each hart owns its
/// `Sv39Memory`, so no locking is needed. Flushed only by
/// SFENCE.VMA; a `satp` change misses by construction (the tag
/// carries the root PPN).
///
/// Walk (ported from the proven core's `translate`, with the fixes
/// and additions below). Sv48 adds a fourth level (level 3, 512 GiB
/// superpages) and a 48-bit canonical-address check; the level
/// count comes from the satp mode, so the same code walks both.
///
/// Svnapot: a level-0 leaf PTE with N=1 (bit 63) is a 64 KiB NAPOT
/// page, and only then: `ppn[3:0]` must be `0b1000`; any other
/// NAPOT encoding, and N=1 above level 0, fault as a page fault.
/// The 64 KiB page is cached in the TLB as one entry.
/// Svpbmt: PBMT bits (61:62) are accepted and ignored — this
/// machine has no caches and never speculates, so PMA, NC and IO
/// all behave identically (plain memory), which is the correct
/// observable behaviour here.
/// Svade (Stage 6): a missing A bit faults (page fault) on any
/// access, and a missing D bit faults on a store — the OS must set
/// A/D in its PTEs (Linux handles A/D faults and sets the bits;
/// this is the behaviour QEMU and real hardware show, not Svadu).
/// The PTE is never written back by the walker: there is nothing
/// to set anymore, so a fault is the only correct response to a
/// clear A/D bit.
/// * A PTE is invalid if V=0, or if W=1 but R=0 (reserved). A
///   non-leaf (pointer) PTE has R=W=X=0 and V=1 — that is VALID and
///   must descend, not fault (proven-core fix #17: the old check
///   `!v || (!r && !w)` faulted on every non-leaf PTE).
/// * 1 GiB (level 2) and 2 MiB (level 1) superpages: the low PPN bits
///   must be 0 (18 bits for 1 GiB, 9 for 2 MiB) or the walk faults —
///   the proven core computed the address but never checked.
/// * Permission rules: U-mode can only touch U pages; S-mode cannot
///   touch U pages unless SUM (loads/stores only — an S-mode fetch
///   from a U page always faults); execute needs X; store needs W;
///   MXR allows loads from X pages. The proven core checked none of
///   the U/SUM/MXR rules.
/// * A/D bits (Svade): a clear A bit faults on any access and a
///   clear D bit faults on a store, both as page faults with
///   `tval` = the VA. The walker never writes A/D back.
/// * A faulting PTE read, or a physical access that faults after
///   translation, becomes an access fault with `tval` = the faulting
///   virtual address; a bad PTE or permission becomes a page fault
///   with `tval` = the VA. Non-canonical VAs (bits [63:39] != bit 38)
///   fault as page faults.
pub struct Sv39Memory<B: MemoryBus> {
    inner: B,
    satp: u64,
    /// Hypervisor (Stage 4): the G-stage root (`hgatp`,
    /// mode 0 = Bare, 8 = Sv39x4, 9 = Sv48x4), the VS-stage
    /// root (`vsatp`, used instead of `satp` when `virt`
    /// is true), and whether the hart is virtualized (V=1).
    /// Pushed in by the CPU via `set_hypervisor_state` on
    /// every step, like `satp` via `set_vm_state`.
    hgatp: u64,
    vsatp: u64,
    virt: bool,
    /// HS-level MXR for the G-stage (see `set_hypervisor_state`):
    /// the first stage uses `mxr` (VS MXR when virtualized),
    /// the G-stage uses this (HS MXR).
    mxr_g: bool,
    /// HLVX mode (H, Stage 4): when set, loads translate with
    /// [`AccessKind::Hlvx`] (execute permission in place of
    /// read). Set by the CPU around an HLVX load, cleared by
    /// `set_vm_state` at the next step.
    hlvx: bool,
    /// WARL privilege encoding: 0 = U, 1 = S, 3 = M.
    privilege: u64,
    /// Effective privilege for loads/stores. Normally equal to
    /// `privilege`; when the CPU sets MPRV (mstatus bit 17) while
    /// in M-mode, data accesses use MPP's privilege instead
    /// (fetches never do). Pushed in by the CPU via
    /// [`MemoryBus::set_data_privilege`] on every step; `set_vm_state`
    /// resets it to `privilege`, so a stale MPRV can never leak
    /// into a later step.
    data_privilege: u64,
    sum: bool,
    mxr: bool,
    /// Pointer-masking modes (Ssnpm, PMM bits 33:32):
    /// `pmm_u` is `senvcfg`.PMM (U/VU accesses), `pmm_vs` is
    /// `henvcfg`.PMM (VS accesses). Only 0b10 (PMLEN 7)
    /// masks; S/HS (Smnpm) and M (Smmpm) are never masked on
    /// this hart. 00 is disabled, 01 is reserved and 11 is
    /// PMLEN 16 (not implemented); the CSR write path
    /// legalizes 01/11 to 00, and this check keeps a raw
    /// snapshot restore from masking under them either.
    pmm_u: u64,
    pmm_vs: u64,
    /// PMP entries pushed by the CPU (Stage 8), whether any
    /// entries have ever been pushed (`pmp_configured`), and
    /// whether enforcement is on (the GDB stub turns it off
    /// for its own accesses — see
    /// [`MemoryBus::set_pmp_enabled`]). Note the all-OFF table
    /// is NOT "no PMP": once entries have been pushed, an
    /// all-OFF table denies every S/U access (no matching
    /// entry) while M-mode still passes — so the flag tracks
    /// "pushed at least once", not "any entry is non-OFF".
    /// `mseccfg` (Smepmp MML/MMWP/RLB) is pushed alongside
    /// the entries; 0 is the legacy rule set.
    pmp: [PmpEntry; PMP_ENTRIES],
    mseccfg: u64,
    pmp_configured: bool,
    pmp_enabled: bool,
    /// Software TLB: one cached leaf translation per slot,
    /// direct-mapped by (4 KiB VPN, root PPN).
    tlb: [TlbEntry; TLB_SIZE],
    /// Decode cache: one cached decoded instruction per slot,
    /// direct-mapped by physical halfword address. Per-hart
    /// (each hart owns its `Sv39Memory`), so no locking is
    /// needed. Invalidated precisely by stores to the cached
    /// bytes and flushed wholesale by FENCE.I. Boxed: the table
    /// is 64 KiB, and `Sv39Memory` lives inside `Cpu` inside the
    /// GUI emulator thread's `ThreadState` (a 2 MiB stack) — an
    /// inline 64 KiB array overflows that stack in debug builds
    /// (the load path constructs it as a stack temporary).
    /// Heap-allocating it keeps the struct at ~8 KiB.
    dcache: Box<[DecodeEntry; DCACHE_SIZE]>,
    /// Decoded-block table (Stage 6, block chaining): see
    /// [`BlockCache`]. Per-hart, like the decode cache, and
    /// invalidated by the same store / fence paths.
    blocks: BlockCache,
    /// GDB watchpoints (Stage 7, Z3/Z4), in guest virtual
    /// addresses: checked on every successful data read/write
    /// through this bus (the translated VA, before the PA is
    /// used). Fetches bypass them — `fetch_u16`/`fetch_u32`/
    /// `fetch_decoded` translate directly and never call the
    /// noting read path.
    watchpoints: Vec<Watchpoint>,
    /// False while the GDB stub does its own memory access.
    watch_enabled: bool,
    /// First hit since install / last clear, if any.
    watch_hit: Option<WatchpointHit>,
    /// Profiling counters (see `translate_stats`): every
    /// `translate()` call, and how many of them actually walked
    /// the page tables (a TLB hit counts in `translate_calls`
    /// but not in `translate_walks`).
    pub translate_calls: u64,
    pub translate_walks: u64,
}

/// One level of a page-table walk, for GDB diagnostics: the
/// level (3 = root for Sv48, 2 = root for Sv39, 0 = leaf level),
/// the physical address the PTE was read from, the PTE value,
/// and the VPN index used at that level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PteStep {
    pub level: u8,
    pub pte_addr: u64,
    pub pte: u64,
    pub vpn: u64,
}

/// Result of a read-only Sv39 page-table walk for one VA (see
/// [`Sv39Memory::walk_pte_chain`]). `pa` is `Some` when the walk
/// reached a leaf; `fault` names why it did not (invalid PTE,
/// non-canonical VA, PTE read fault, ...). The walk never sets
/// A/D bits, never touches the TLB, and never reads guest data —
/// only the PTEs themselves — so inspecting a stalled guest
/// cannot change what it would do next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PteWalk {
    pub va: u64,
    pub satp: u64,
    /// True when translation is off (satp mode Bare, or M-mode):
    /// the VA is already physical and `steps` is empty.
    pub bare: bool,
    pub steps: Vec<PteStep>,
    pub pa: Option<u64>,
    pub fault: Option<String>,
}

impl<B: MemoryBus> Sv39Memory<B> {
    pub fn new(inner: B) -> Self {
        Self {
            inner,
            satp: 0,
            hgatp: 0,
            vsatp: 0,
            virt: false,
            mxr_g: false,
            hlvx: false,
            privilege: 3,
            data_privilege: 3,
            sum: false,
            mxr: false,
            pmm_u: 0,
            pmm_vs: 0,
            pmp: [PmpEntry::OFF; PMP_ENTRIES],
            mseccfg: 0,
            pmp_configured: false,
            pmp_enabled: true,
            tlb: [TlbEntry::INVALID; TLB_SIZE],
            // Built on the heap via Vec (not `Box::new([..; N])`,
            // whose array literal is a stack temporary in debug
            // builds — the very overflow this Box exists to avoid).
            dcache: vec![DecodeEntry::INVALID; DCACHE_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("dcache is DCACHE_SIZE entries"),
            blocks: BlockCache::new(),
            watchpoints: Vec::new(),
            watch_enabled: true,
            watch_hit: None,
            translate_calls: 0,
            translate_walks: 0,
        }
    }

    /// Record a data access against the installed watchpoints
    /// (see [`note_watchpoint_access`]).
    fn note_access(&mut self, addr: u64, len: u64, kind: WatchpointKind) {
        note_watchpoint_access(
            self.watch_enabled,
            &self.watchpoints,
            &mut self.watch_hit,
            addr,
            len,
            kind,
        );
    }

    /// Translation-state tag for the block cache (Stage 6):
    /// the first-stage root in force, the G-stage root, the
    /// privilege, virtualization, and pointer-masking mode.
    /// A block built under any other tag misses.
    fn block_tag(&self) -> u64 {
        self.first_satp()
            ^ self.hgatp.rotate_left(13)
            ^ self.vsatp.rotate_left(26)
            ^ (self.privilege << 40)
            ^ ((self.virt as u64) << 48)
            ^ (self.pmm_u << 52)
            ^ (self.pmm_vs << 54)
    }

    /// Profiling counters: (translate calls, full page-table
    /// walks). The gap between them is the TLB hit count.
    /// The access kind for a load on this bus: HLVX when the
    /// CPU set HLVX mode, plain Load otherwise.
    fn load_kind(&self) -> AccessKind {
        if self.hlvx {
            AccessKind::Hlvx
        } else {
            AccessKind::Load
        }
    }

    pub fn translate_stats(&self) -> (u64, u64) {
        (self.translate_calls, self.translate_walks)
    }

    /// Current `satp` value (for GDB diagnostics).
    pub fn satp(&self) -> u64 {
        self.satp
    }

    /// Translate `va` as a load, returning the physical address
    /// (TLB hit or full walk, exactly as a guest load would see
    /// it). GDB memory reads go through the bus's `read_u8` path
    /// instead, so this is for diagnostics / tests.
    pub fn translate_va(&mut self, va: u64) -> Result<u64, Trap> {
        self.translate(va, AccessKind::Load)
    }

    /// Read-only Sv39 walk for `va`: report every PTE visited
    /// and the physical address a leaf maps to, without setting
    /// A/D bits or touching the TLB. The diagnostic the Linux
    /// `__delay` stall needs: walk `0xffffffff80c02f58` and read
    /// the 4 bytes at the resulting PA while the guest is
    /// stopped. When translation is off the VA is physical and
    /// `bare` is true with no steps.
    pub fn walk_pte_chain(&mut self, va: u64) -> PteWalk {
        // Stage 4: walks the first stage in force (vsatp in
        // VS/VU, satp otherwise). The returned `pa` is a
        // guest-physical address when virtualized (the G-stage
        // is not walked here); it is a host physical address
        // otherwise.
        let satp = self.first_satp();
        // A data-address diagnostic, so it walks with the data
        // privilege (MPRV), like `translate_va`.
        if !self.vm_enabled(self.data_privilege) {
            let va = self.masked_va(va, self.data_privilege, AccessKind::Load, false);
            return PteWalk {
                va,
                satp,
                bare: true,
                steps: Vec::new(),
                pa: Some(va),
                fault: None,
            };
        }
        let va = self.masked_va(va, self.data_privilege, AccessKind::Load, true);
        if crate::decode::sext(va, self.va_bits()) != va {
            return PteWalk {
                va,
                satp,
                bare: false,
                steps: Vec::new(),
                pa: None,
                fault: Some("non-canonical VA".to_string()),
            };
        }
        let ppn = self.root_ppn();
        let mut pte_addr = ppn * 4096;
        let vpn = [
            (va >> 12) & 0x1ff,
            (va >> 21) & 0x1ff,
            (va >> 30) & 0x1ff,
            (va >> 39) & 0x1ff,
        ];
        let mut steps = Vec::new();
        let mut level = self.top_level();
        loop {
            let addr = pte_addr + vpn[level as usize] * 8;
            let pte = match self.read_pte(addr) {
                Ok(p) => p,
                Err(_) => {
                    return PteWalk {
                        va,
                        satp,
                        bare: false,
                        steps,
                        pa: None,
                        fault: Some(format!("PTE read fault at PA {addr:#x}")),
                    };
                }
            };
            steps.push(PteStep {
                level: level as u8,
                pte_addr: addr,
                pte,
                vpn: vpn[level as usize],
            });
            let v = pte & 1 != 0;
            let r = pte & 2 != 0;
            let w = pte & 4 != 0;
            let x = pte & 8 != 0;
            let n = pte & (1 << 63) != 0;
            if !v || (!r && w) {
                return PteWalk {
                    va,
                    satp,
                    bare: false,
                    steps,
                    pa: None,
                    fault: Some(format!("invalid PTE {pte:#x} at level {level}")),
                };
            }
            // Svnapot: N=1 is only valid on a level-0 leaf, with
            // ppn[3:0] == 0b1000 (a 64 KiB region).
            if n && (level != 0 || (pte >> 10) & 0xf != 0x8) {
                return PteWalk {
                    va,
                    satp,
                    bare: false,
                    steps,
                    pa: None,
                    fault: Some(format!("invalid NAPOT PTE {pte:#x} at level {level}")),
                };
            }
            if r || x {
                let ppn_leaf = (pte >> 10) & 0x00ff_ffff_ffff;
                let (pa, _size) = if n {
                    (((ppn_leaf & !0xf) << 12) | (va & 0xffff), 0x1_0000u64)
                } else {
                    match level {
                        3 => {
                            if ppn_leaf & 0x7ffffff != 0 {
                                return PteWalk {
                                    va,
                                    satp,
                                    bare: false,
                                    steps,
                                    pa: None,
                                    fault: Some("misaligned 512 GiB superpage".to_string()),
                                };
                            }
                            (
                                ((ppn_leaf & !0x7ffffff) << 12) | (va & 0x7fff_ffff_ffff),
                                0x80_0000_0000u64,
                            )
                        }
                        2 => {
                            if ppn_leaf & 0x3ffff != 0 {
                                return PteWalk {
                                    va,
                                    satp,
                                    bare: false,
                                    steps,
                                    pa: None,
                                    fault: Some("misaligned 1 GiB superpage".to_string()),
                                };
                            }
                            (
                                ((ppn_leaf & !0x3ffff) << 12) | (va & 0x3fff_ffff),
                                0x4000_0000u64,
                            )
                        }
                        1 => {
                            if ppn_leaf & 0x1ff != 0 {
                                return PteWalk {
                                    va,
                                    satp,
                                    bare: false,
                                    steps,
                                    pa: None,
                                    fault: Some("misaligned 2 MiB superpage".to_string()),
                                };
                            }
                            (((ppn_leaf & !0x1ff) << 12) | (va & 0x1f_ffff), 0x20_0000u64)
                        }
                        _ => ((ppn_leaf << 12) | (va & 0xfff), 0x1000u64),
                    }
                };
                return PteWalk {
                    va,
                    satp,
                    bare: false,
                    steps,
                    pa: Some(pa),
                    fault: None,
                };
            }
            if level == 0 {
                return PteWalk {
                    va,
                    satp,
                    bare: false,
                    steps,
                    pa: None,
                    fault: Some("non-leaf PTE at level 0".to_string()),
                };
            }
            pte_addr = ((pte >> 10) & 0x00ff_ffff_ffff) * 4096;
            level -= 1;
        }
    }

    /// Root page-table PPN (first-stage satp/vsatp bits [43:0]).
    fn root_ppn(&self) -> u64 {
        self.first_satp() & 0x0000_00ff_ffff_ffff
    }

    /// G-stage root PPN (hgatp bits [43:0]); 0 when Bare.
    fn hgatp_ppn(&self) -> u64 {
        self.hgatp & 0x0000_00ff_ffff_ffff
    }

    /// Direct-mapped slot for a 4 KiB VPN under the current root.
    /// XOR-ing in the root PPN keeps two address spaces that map
    /// the same VPN from colliding on the same slot; the G-stage
    /// root is mixed in too, so a VS and an HS mapping of the
    /// same VA do not collide.
    fn tlb_index(&self, va: u64) -> usize {
        (((va >> 12) ^ self.root_ppn() ^ self.hgatp_ppn()) as usize) & (TLB_SIZE - 1)
    }

    /// Permission check for a leaf PTE's flag bits, shared by the
    /// walk and the TLB hit path. Returns the page fault (with
    /// `tval` = va) on violation. `eff_priv` is the effective
    /// privilege for this access: the current privilege for a
    /// fetch, the data privilege (MPRV) for a load or store.
    // Eight parameters is the honest shape of this check: the
    // access kind, the effective privilege, and the leaf PTE's
    // R/W/X/U bits plus the faulting VA. Grouping them would
    // hide what each call site is asserting.
    #[allow(clippy::too_many_arguments)]
    fn check_perms(
        &self,
        kind: AccessKind,
        eff_priv: u64,
        r: bool,
        w: bool,
        x: bool,
        u: bool,
        va: u64,
    ) -> Result<(), Trap> {
        match kind {
            AccessKind::Fetch => {
                if !x {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                // S-mode may never fetch from a U page (SUM covers
                // loads/stores only).
                if eff_priv == 1 && u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if eff_priv == 0 && !u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
            }
            AccessKind::Load => {
                // MXR allows loads from X-only pages.
                if !r && !(x && self.mxr) {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if eff_priv == 0 && !u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if eff_priv == 1 && u && !self.sum {
                    return Err(Trap::new(kind.page_fault(), va));
                }
            }
            AccessKind::Store => {
                if !w {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if eff_priv == 0 && !u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if eff_priv == 1 && u && !self.sum {
                    return Err(Trap::new(kind.page_fault(), va));
                }
            }
            AccessKind::Hlvx => {
                // HLVX needs execute permission in place of
                // read, in this stage; the U/SUM rules are the
                // load's (vsstatus.SUM is the pushed `sum` for
                // guest accesses).
                if !x {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if eff_priv == 0 && !u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if eff_priv == 1 && u && !self.sum {
                    return Err(Trap::new(kind.page_fault(), va));
                }
            }
        }
        Ok(())
    }

    /// Effective privilege for an access: the current privilege
    /// for a fetch (MPRV never affects fetches), the data
    /// privilege for a load or store.
    fn eff_privilege(&self, kind: AccessKind) -> u64 {
        if kind == AccessKind::Fetch {
            self.privilege
        } else {
            self.data_privilege
        }
    }

    /// PMP check for one physical address (Stage 8): the
    /// access's first byte. `va` is the fault's `tval` (the
    /// virtual address, as for page faults — never the PA).
    /// A denial is an access fault for `kind` (instruction /
    /// load / store), never a page fault.
    fn check_pmp(&self, pa: u64, kind: AccessKind, eff: u64, va: u64) -> Result<(), Trap> {
        if !self.pmp_configured || !self.pmp_enabled {
            return Ok(());
        }
        if pmp_permits(&self.pmp, self.mseccfg, pa, kind, eff) {
            Ok(())
        } else {
            Err(Trap::new(kind.access_fault(), va))
        }
    }

    /// PMP check for a whole access `[pa, pa + len)` (Stage 8).
    /// The entry covering the first byte usually covers the
    /// whole access (PMP regions are large); only when the
    /// access straddles a region boundary is every byte
    /// checked in turn, so a load that touches a denied byte
    /// faults even when its first byte is allowed.
    fn check_pmp_range(
        &self,
        pa: u64,
        len: u64,
        kind: AccessKind,
        eff: u64,
        va: u64,
    ) -> Result<(), Trap> {
        if len <= 1 || !self.pmp_configured || !self.pmp_enabled {
            return self.check_pmp(pa, kind, eff, va);
        }
        if let Some((lo, hi)) = pmp_match_range(&self.pmp, pa) {
            if lo <= pa {
                if let Some(end) = pa.checked_add(len) {
                    if end <= hi {
                        return self.check_pmp(pa, kind, eff, va);
                    }
                }
            }
        }
        // Straddle (or no entry for the first byte): check
        // every byte; the first denied byte faults.
        for i in 0..len {
            self.check_pmp(pa.wrapping_add(i), kind, eff, va)?;
        }
        Ok(())
    }

    /// TLB lookup: `Ok(Some(pa))` on a hit (permissions already
    /// checked), `Ok(None)` on a miss, `Err` on a permission
    /// fault — the same fault the walk would report, so the
    /// caller cannot tell a hit from a walk.
    fn tlb_lookup(&mut self, va: u64, kind: AccessKind) -> Result<Option<u64>, Trap> {
        let idx = self.tlb_index(va);
        let e = self.tlb[idx];
        if !e.valid
            || e.root_ppn != self.root_ppn()
            || e.hgatp_ppn != self.hgatp_ppn()
            || e.virt != self.virt
        {
            return Ok(None);
        }
        if va < e.va_base || va >= e.va_base + e.page_size {
            return Ok(None);
        }
        let r = e.flags & 2 != 0;
        let w = e.flags & 4 != 0;
        let x = e.flags & 8 != 0;
        let u = e.flags & 16 != 0;
        // A Bare first stage has no first-stage PTE, so no
        // first-stage U/SUM/MXR rules apply on a hit — the
        // G-stage permission was fully checked at walk time.
        if !e.bare_first {
            self.check_perms(kind, self.eff_privilege(kind), r, w, x, u, va)?;
        }
        // Svade: an entry only exists because its PTE had A set
        // (and D, for a store) when it was walked — but a load
        // creates an entry with D clear, so a later store through
        // that entry must fault, not set D in RAM.
        if kind == AccessKind::Store && !e.dirty {
            return Err(Trap::new(kind.page_fault(), va));
        }
        Ok(Some(e.pa_base + (va - e.va_base)))
    }

    /// Cache a walked leaf translation.
    fn tlb_insert(
        &mut self,
        va: u64,
        pa: u64,
        page_size: u64,
        flags: u64,
        dirty: bool,
        bare_first: bool,
    ) {
        let idx = self.tlb_index(va);
        let mask = !(page_size - 1);
        self.tlb[idx] = TlbEntry {
            valid: true,
            root_ppn: self.root_ppn(),
            hgatp_ppn: self.hgatp_ppn(),
            virt: self.virt,
            va_base: va & mask,
            pa_base: pa & mask,
            page_size,
            flags,
            bare_first,
            dirty,
        };
    }

    /// Drop every cached translation (SFENCE.VMA).
    fn tlb_flush(&mut self) {
        for e in self.tlb.iter_mut() {
            e.valid = false;
        }
    }

    /// Decode-cache lookup by physical address: `Some` on a hit
    /// (the instruction was decoded before and its bytes have
    /// not been overwritten since), `None` on a miss.
    fn dcache_lookup(&self, pa: u64) -> Option<Decoded> {
        let e = self.dcache[((pa >> 1) as usize) & (DCACHE_SIZE - 1)];
        if e.valid && e.pa == pa {
            Some(Decoded {
                instr: e.instr,
                raw: e.raw,
                len: e.len as u64,
                cached: true,
            })
        } else {
            None
        }
    }

    /// Cache a decoded instruction under its first halfword's
    /// physical address.
    fn dcache_insert(&mut self, pa: u64, instr: crate::decode::Instruction, raw: u32, len: u64) {
        let idx = ((pa >> 1) as usize) & (DCACHE_SIZE - 1);
        self.dcache[idx] = DecodeEntry {
            valid: true,
            pa,
            instr,
            raw,
            len: len as u8,
        };
    }

    /// Drop cached decodes overlapping the written physical
    /// range `[pa, pa + len)`. A store overwrites code bytes, so
    /// any cached decode of those bytes is stale. Called from
    /// every CPU-originated store path (write_u8/16/32/64, AMO,
    /// SC) after translation. Instructions are 2-byte aligned, so
    /// a store of `len` bytes overlaps at most `len / 2 + 1`
    /// halfword slots; each slot is checked by tag, so unrelated
    /// entries sharing a slot index are untouched.
    fn dcache_invalidate_range(&mut self, pa: u64, len: u64) {
        // A store to this range may overwrite code: bump the
        // block-cache epoch for the page(s) written, so any
        // block built from those bytes misses and is rebuilt.
        self.blocks.bump_page(pa);
        if len > 1 {
            self.blocks.bump_page(pa.wrapping_add(len - 1));
        }
        let mut chunk = pa & !1;
        let end = pa.wrapping_add(len);
        while chunk < end {
            let idx = ((chunk >> 1) as usize) & (DCACHE_SIZE - 1);
            if self.dcache[idx].valid && self.dcache[idx].pa == chunk {
                self.dcache[idx] = DecodeEntry::INVALID;
            }
            chunk = chunk.wrapping_add(2);
        }
    }

    /// Drop every cached decode (FENCE.I).
    fn dcache_flush(&mut self) {
        for e in self.dcache.iter_mut() {
            e.valid = false;
        }
    }

    /// Drop every cached translation and every cached decode.
    /// Snapshot restore calls this on every hart: the TLB and the
    /// decode cache are derived state (rebuilt from the restored
    /// RAM and page tables), never serialized — restoring them
    /// would serve pre-restore translations and decodes for
    /// physical bytes that no longer exist.
    pub fn invalidate_caches(&mut self) {
        self.tlb_flush();
        self.dcache_flush();
        self.blocks.flush();
    }

    /// The wrapped physical bus.
    pub fn inner(&mut self) -> &mut B {
        &mut self.inner
    }

    /// Unwrap, returning the physical bus.
    pub fn into_inner(self) -> B {
        self.inner
    }

    fn vm_enabled(&self, privilege: u64) -> bool {
        privilege != 3 && matches!((self.first_satp() >> 60) & 0xf, 8 | 9)
    }

    /// The first-stage root in force: `vsatp` when virtualized
    /// (VS/VU), `satp` otherwise (HS/M). (Stage 4.)
    fn first_satp(&self) -> u64 {
        if self.virt {
            self.vsatp
        } else {
            self.satp
        }
    }

    /// G-stage (second-stage) mode from `hgatp`: 0 = Bare,
    /// 8 = Sv39x4, 9 = Sv48x4. Anything else is treated as
    /// Bare here; the CSR write is WARL and only accepts
    /// 0/8/9, so no other mode can be stored.
    fn gstage_mode(&self) -> u64 {
        (self.hgatp >> 60) & 0xf
    }

    /// Whether the G-stage is enabled for this access: the
    /// hart is virtualized (V=1 — two-stage translation is
    /// off when V=0, per the ratified H spec's privilege-mode
    /// table, so HS-mode accesses are NOT G-stage translated)
    /// and not in M-mode, and `hgatp` names a mode.
    fn gstage_enabled(&self, privilege: u64) -> bool {
        self.virt && privilege != 3 && matches!(self.gstage_mode(), 8 | 9)
    }

    /// Canonical guest-physical width: 41 bits for Sv39x4,
    /// 50 for Sv48x4.
    fn gpa_bits(&self) -> u32 {
        if self.gstage_mode() == 9 {
            50
        } else {
            41
        }
    }

    /// Top page-table level for the current satp mode: 2 for Sv39,
    /// 3 for Sv48.
    fn top_level(&self) -> i32 {
        if (self.first_satp() >> 60) & 0xf == 9 {
            3
        } else {
            2
        }
    }

    /// Apply pointer masking (Ssnpm) to an explicit-access
    /// address. The PMM field is selected by the *effective*
    /// privilege (MPRV/SPVP included, via `privilege`):
    /// U/VU use `senvcfg`.PMM, VS uses `henvcfg`.PMM, and
    /// S/HS (Smnpm) and M (Smmpm) are unimplemented, so never
    /// masked. Only PMM=0b10 (PMLEN 7) masks. Instruction
    /// fetch and HLVX are exempt, as is an access with MXR in
    /// effect at the effective privilege (VS here; HS has no
    /// masking to exempt). A virtual address
    /// (`virtual_addr`, first-stage translation on) is
    /// sign-extended from bit 56; a physical or
    /// guest-physical address (Bare first stage) has its top
    /// 7 bits zeroed instead. Applied before the
    /// canonical-address check and the walk, so a masked VA
    /// can never fault for its tag bits alone, and a fault's
    /// `tval` carries the transformed address.
    fn masked_va(&self, va: u64, privilege: u64, kind: AccessKind, virtual_addr: bool) -> u64 {
        let pmm = match (privilege, self.virt) {
            (0, _) => self.pmm_u,
            (1, true) => self.pmm_vs,
            _ => 0,
        };
        if pmm != 0b10
            || matches!(kind, AccessKind::Fetch | AccessKind::Hlvx)
            || (privilege == 1 && self.mxr)
        {
            va
        } else if virtual_addr {
            crate::decode::sext(va, 57)
        } else {
            va & ((1u64 << 57) - 1)
        }
    }
    /// The transformed explicit-access address for `kind`:
    /// `masked_va` with the effective privilege and the
    /// virtual/physical choice resolved. Bus entry points
    /// shadow their `addr` with this so fault `tval`s and
    /// watchpoint matches carry the transformed address, as
    /// the spec requires; `translate` re-applying the
    /// transform is idempotent.
    fn masked_addr(&self, addr: u64, kind: AccessKind) -> u64 {
        let eff = self.eff_privilege(kind);
        self.masked_va(addr, eff, kind, self.vm_enabled(eff))
    }

    /// Canonical VA width for the current satp mode: 39 for Sv39,
    /// 48 for Sv48.
    fn va_bits(&self) -> u32 {
        if (self.first_satp() >> 60) & 0xf == 9 {
            48
        } else {
            39
        }
    }

    /// Alignment check on the virtual address, before translation
    /// (so `tval` is the VA, not the translated PA).
    fn check_align(&self, addr: u64, len: u64, kind: AccessKind) -> Result<(), Trap> {
        if len > 1 && !addr.is_multiple_of(len) {
            return Err(Trap::new(kind.misaligned(), addr));
        }
        Ok(())
    }

    /// Read one PTE from physical memory: RAM fast path first,
    /// ordinary bus read second (PTEs live in RAM, but the bus
    /// is the only thing that knows that).
    ///
    /// The read is PMP-checked as an S-mode load over the
    /// whole 8-byte PTE (privileged spec §3.7: page-table
    /// accesses take effective privilege S; §4.3.2: a PTE
    /// access violating a PMP check raises an access
    /// exception corresponding to the original access type).
    /// The error returned here is a load access fault with
    /// `tval` = the PTE address; every caller remaps it to
    /// the original access kind and faulting VA/GPA, exactly
    /// as it does for a physical PTE-read failure. This one
    /// funnel covers first-stage walks, G-stage walks, and
    /// the host-PA read of a VS-stage PTE. The GDB bypass
    /// (`set_pmp_enabled(false)`) suppresses the check, like
    /// every other PMP check.
    fn read_pte(&mut self, addr: u64) -> Result<u64, Trap> {
        self.check_pmp_range(addr, 8, AccessKind::Load, 1, addr)?;
        let mut buf = [0u8; 8];
        if self.inner.read_ram(addr, &mut buf) {
            return Ok(u64::from_le_bytes(buf));
        }
        self.inner.read_u64(addr)
    }

    /// Read one first-stage PTE, whose address is a guest-
    /// physical address: translate it through the G-stage
    /// first (when enabled), then read it from physical RAM.
    /// A G-stage fault here is a guest-page fault for the
    /// original access `kind`, with `tval` = the PTE's GPA.
    /// (Stage 4. `for_pte` PTE reads check G-stage load
    /// permission; the fault kind stays the original kind.)
    fn read_pte_gpa(&mut self, gpa: u64, kind: AccessKind) -> Result<u64, Trap> {
        if !self.gstage_enabled(self.eff_privilege(kind)) {
            return self.read_pte(gpa);
        }
        let (pa, _, _) = self.translate_gpa(gpa, kind, true)?;
        self.read_pte(pa)
            .map_err(|_| Trap::new(kind.access_fault(), gpa))
    }

    /// Translate a guest-physical address through the G-stage
    /// (`hgatp`, Sv39x4/Sv48x4) to a host physical address.
    /// Returns `(pa, page_size, dirty)`. Faults are guest-page
    /// faults with `tval` = the faulting GPA. When `for_pte`
    /// is true the access is a first-stage PTE read, so G-stage
    /// load permission (R, or X with HS-level MXR) is checked
    /// instead of `kind`'s own permission, and the U rule does
    /// not apply. Otherwise the U rule is absolute: at the
    /// G-stage the current privilege is always taken to be
    /// U-mode, so a G-stage leaf must have its U bit set.
    fn translate_gpa(
        &mut self,
        gpa: u64,
        kind: AccessKind,
        for_pte: bool,
    ) -> Result<(u64, u64, bool), Trap> {
        if crate::decode::sext(gpa, self.gpa_bits()) != gpa {
            return Err(Trap::new(kind.guest_page_fault(), gpa));
        }
        self.translate_walks += 1;
        let ppn = self.hgatp & 0x0000_00ff_ffff_ffff;
        let mut pte_addr = ppn * 4096;
        // Sv39x4/Sv48x4: the top-level index is 11 bits (the
        // extra 2 GPA bits live there), the lower levels 9.
        let top = if self.gstage_mode() == 9 { 3 } else { 2 };
        let vpn = [
            (gpa >> 12) & 0x1ff,
            (gpa >> 21) & 0x1ff,
            (gpa >> 30) & 0x7ff,
            (gpa >> 39) & 0x7ff,
        ];
        let mut level = top;
        loop {
            let pte = match self.read_pte(pte_addr + vpn[level as usize] * 8) {
                Ok(p) => p,
                Err(_) => return Err(Trap::new(kind.access_fault(), gpa)),
            };
            let v = pte & 1 != 0;
            let r = pte & 2 != 0;
            let w = pte & 4 != 0;
            let x = pte & 8 != 0;
            let u = pte & 16 != 0;
            if !v || (!r && w) {
                return Err(Trap::new(kind.guest_page_fault(), gpa));
            }
            let n = pte & (1 << 63) != 0;
            if n && (level != 0 || (pte >> 10) & 0xf != 0x8) {
                return Err(Trap::new(kind.guest_page_fault(), gpa));
            }
            if r || x {
                let ppn_leaf = (pte >> 10) & 0x00ff_ffff_ffff;
                let (pa, page_size) = if n {
                    (((ppn_leaf & !0xf) << 12) | (gpa & 0xffff), 0x1_0000u64)
                } else {
                    match level {
                        3 => {
                            if ppn_leaf & 0x7ffffff != 0 {
                                return Err(Trap::new(kind.guest_page_fault(), gpa));
                            }
                            (
                                ((ppn_leaf & !0x7ffffff) << 12) | (gpa & 0x7fff_ffff_ffff),
                                0x80_0000_0000u64,
                            )
                        }
                        2 => {
                            if ppn_leaf & 0x3ffff != 0 {
                                return Err(Trap::new(kind.guest_page_fault(), gpa));
                            }
                            (
                                ((ppn_leaf & !0x3ffff) << 12) | (gpa & 0x3fff_ffff),
                                0x4000_0000u64,
                            )
                        }
                        1 => {
                            if ppn_leaf & 0x1ff != 0 {
                                return Err(Trap::new(kind.guest_page_fault(), gpa));
                            }
                            (
                                ((ppn_leaf & !0x1ff) << 12) | (gpa & 0x1f_ffff),
                                0x20_0000u64,
                            )
                        }
                        _ => ((ppn_leaf << 12) | (gpa & 0xfff), 0x1000u64),
                    }
                };
                // G-stage permission: PTE-reads check load
                // permission (R, or X with HS-level MXR);
                // otherwise the access kind's own (fetch X,
                // load R/MXR, store W), where the MXR that
                // applies at the G-stage is the HS-level one.
                // A G-stage leaf must have its U bit set:
                // at this stage the privilege is always
                // taken to be U-mode.
                let perm_ok = if for_pte {
                    r || (x && self.mxr_g)
                } else {
                    match kind {
                        AccessKind::Fetch => x,
                        AccessKind::Load => r || (x && self.mxr_g),
                        AccessKind::Store => w,
                        AccessKind::Hlvx => x,
                    }
                };
                if !perm_ok || (!for_pte && !u) {
                    return Err(Trap::new(kind.guest_page_fault(), gpa));
                }
                let a = pte & 0x40 != 0;
                let d = pte & 0x80 != 0;
                if !a || (kind == AccessKind::Store && !for_pte && !d) {
                    return Err(Trap::new(kind.guest_page_fault(), gpa));
                }
                return Ok((pa, page_size, d));
            }
            if level == 0 {
                return Err(Trap::new(kind.guest_page_fault(), gpa));
            }
            pte_addr = ((pte >> 10) & 0x00ff_ffff_ffff) * 4096;
            level -= 1;
        }
    }

    /// Read one instruction halfword at a physical address: RAM
    /// fast path first, ordinary bus fetch second. `va` is the
    /// virtual address the fault reports, when the physical
    /// access itself faults.
    fn fetch_half(&mut self, pa: u64, va: u64) -> Result<u16, Trap> {
        let mut buf = [0u8; 2];
        if self.inner.read_ram(pa, &mut buf) {
            return Ok(u16::from_le_bytes(buf));
        }
        self.inner
            .fetch_u16(pa)
            .map_err(|_| Trap::new(TrapKind::InstructionAccessFault, va))
    }

    /// Translate `va` for `kind`, or return the page fault.
    /// A TLB hit returns the translated address without walking;
    /// a miss walks the page tables (3 levels for Sv39, 4 for
    /// Sv48) and caches the leaf.
    ///
    /// Hypervisor (Stage 4): with virtualization (V=1) the
    /// walk is two-stage. The first stage uses `vsatp`
    /// (VS/VU) and produces a guest-physical address; the
    /// second stage uses `hgatp` (Sv39x4/Sv48x4) and produces
    /// the host physical address. When V=0 there is no
    /// G-stage: HS-mode uses `satp` directly to a host
    /// physical address, exactly as before. A first-stage
    /// fault is a VS/HS page fault (`tval` = VA); a
    /// second-stage fault is a guest-page fault (`tval` =
    /// GPA). When the first stage is Bare the VA is already
    /// a GPA and only the G-stage runs. M-mode never
    /// translates.
    fn translate(&mut self, va: u64, kind: AccessKind) -> Result<u64, Trap> {
        self.translate_calls += 1;
        // MPRV: a load/store in M-mode with MPRV set translates
        // as the MPP privilege; a fetch always uses the current
        // privilege.
        let eff = self.eff_privilege(kind);
        let g_enabled = self.gstage_enabled(eff);
        let first_enabled = self.vm_enabled(eff);
        // Pointer masking transforms the explicit-access
        // address before anything else: sign-extension when
        // the first stage translates, zeroing of the top bits
        // for a physical/guest-physical (Bare first stage)
        // address. Fetch/HLVX/MXR exemptions live in
        // `masked_va`.
        let va = self.masked_va(va, eff, kind, first_enabled);
        if eff == 3 || (!first_enabled && !g_enabled) {
            // Bare / M-mode: the (masked) VA is the PA, but PMP
            // still applies — locked entries constrain M-mode,
            // and S/U with satp=Bare are physical accesses too.
            let pa = va;
            self.check_pmp(pa, kind, eff, va)?;
            return Ok(pa);
        }
        if let Some(pa) = self.tlb_lookup(va, kind)? {
            self.check_pmp(pa, kind, eff, va)?;
            return Ok(pa);
        }
        self.translate_walks += 1;
        // First stage: either walk it, or (Bare) take the VA
        // as the GPA. The G-stage then translates the GPA.
        let (gpa, vs_size, vs_flags, vs_dirty) = if !first_enabled {
            (va, u64::MAX, 0x1eu64, true)
        } else {
            self.walk_first_stage(va, kind, eff)?
        };
        if !g_enabled {
            let (pa, page_size) = (gpa, vs_size);
            self.tlb_insert(va, pa, page_size, vs_flags, vs_dirty, !first_enabled);
            self.check_pmp(pa, kind, eff, va)?;
            return Ok(pa);
        }
        let (pa, g_size, g_dirty) = self.translate_gpa(gpa, kind, false)?;
        let page_size = vs_size.min(g_size);
        // The combined entry's PA base must be aligned to the
        // combined page size: `pa` already carries the offset
        // within the G-stage page, and `tlb_insert` masks both
        // bases to `page_size`.
        self.tlb_insert(
            va,
            pa,
            page_size,
            vs_flags,
            vs_dirty && g_dirty,
            !first_enabled,
        );
        // PMP checks the final host PA (after both stages),
        // at the guest's effective privilege.
        self.check_pmp(pa, kind, eff, va)?;
        Ok(pa)
    }

    /// Walk the first stage (VS-stage when virtualized, HS-stage
    /// otherwise) for `va`. Returns `(gpa, page_size, flags,
    /// dirty)` — the guest-physical address, the first-stage
    /// page size, the leaf PTE's R/W/X/U flag bits (0x1e mask),
    /// and whether its D bit was set.
    /// Faults are first-stage page faults with `tval` = VA.
    /// First-stage PTE reads go through the G-stage (see
    /// `read_pte_gpa`).
    fn walk_first_stage(
        &mut self,
        va: u64,
        kind: AccessKind,
        eff: u64,
    ) -> Result<(u64, u64, u64, bool), Trap> {
        // Canonical-address check: bits above the VA width must
        // equal the top VA bit (39 for Sv39, 48 for Sv48).
        if crate::decode::sext(va, self.va_bits()) != va {
            return Err(Trap::new(kind.page_fault(), va));
        }
        // 9 bits per level, 4 KiB pages.
        let ppn = self.first_satp() & 0x0000_00ff_ffff_ffff;
        let mut pte_addr = ppn * 4096;
        let vpn = [
            (va >> 12) & 0x1ff,
            (va >> 21) & 0x1ff,
            (va >> 30) & 0x1ff,
            (va >> 39) & 0x1ff,
        ];
        let mut level = self.top_level();
        loop {
            let pte = match self.read_pte_gpa(pte_addr + vpn[level as usize] * 8, kind) {
                Ok(p) => p,
                Err(t) => {
                    // A G-stage fault from the PTE read already
                    // carries the guest-page-fault kind; a plain
                    // physical PTE-read failure is an access fault.
                    if matches!(
                        t.kind,
                        TrapKind::InstructionGuestPageFault
                            | TrapKind::LoadGuestPageFault
                            | TrapKind::StoreGuestPageFault
                    ) {
                        return Err(t);
                    }
                    return Err(Trap::new(kind.access_fault(), va));
                }
            };
            let v = pte & 1 != 0;
            let r = pte & 2 != 0;
            let w = pte & 4 != 0;
            let x = pte & 8 != 0;
            let u = pte & 16 != 0;
            // A PTE is invalid if V=0, or if W=1 but R=0 (reserved).
            // A non-leaf (pointer) PTE has R=W=X=0 and V=1 — valid.
            if !v || (!r && w) {
                return Err(Trap::new(kind.page_fault(), va));
            }
            // Svnapot: N=1 is only valid on a level-0 leaf, with
            // ppn[3:0] == 0b1000 (a 64 KiB region).
            let n = pte & (1 << 63) != 0;
            if n && (level != 0 || (pte >> 10) & 0xf != 0x8) {
                return Err(Trap::new(kind.page_fault(), va));
            }
            if r || x {
                // Leaf PTE.
                let ppn_leaf = (pte >> 10) & 0x00ff_ffff_ffff;
                let (pa, page_size) = if n {
                    (((ppn_leaf & !0xf) << 12) | (va & 0xffff), 0x1_0000u64)
                } else {
                    match level {
                        3 => {
                            // 512 GiB superpage (Sv48 only): low 27 PPN
                            // bits must be 0.
                            if ppn_leaf & 0x7ffffff != 0 {
                                return Err(Trap::new(kind.page_fault(), va));
                            }
                            (
                                ((ppn_leaf & !0x7ffffff) << 12) | (va & 0x7fff_ffff_ffff),
                                0x80_0000_0000u64,
                            )
                        }
                        2 => {
                            // 1 GiB superpage: low 18 PPN bits must be 0.
                            if ppn_leaf & 0x3ffff != 0 {
                                return Err(Trap::new(kind.page_fault(), va));
                            }
                            (
                                ((ppn_leaf & !0x3ffff) << 12) | (va & 0x3fff_ffff),
                                0x4000_0000u64,
                            )
                        }
                        1 => {
                            // 2 MiB superpage: low 9 PPN bits must be 0.
                            if ppn_leaf & 0x1ff != 0 {
                                return Err(Trap::new(kind.page_fault(), va));
                            }
                            (((ppn_leaf & !0x1ff) << 12) | (va & 0x1f_ffff), 0x20_0000u64)
                        }
                        _ => ((ppn_leaf << 12) | (va & 0xfff), 0x1000u64),
                    }
                };
                // Permission checks (same rules as the TLB hit path).
                self.check_perms(kind, eff, r, w, x, u, va)?;
                // Svade: a clear A bit faults on any access, a
                // clear D bit faults on a store. The PTE is never
                // written back — the OS sets A/D itself.
                let a = pte & 0x40 != 0;
                let d = pte & 0x80 != 0;
                if !a || (kind == AccessKind::Store && !d) {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                return Ok((pa, page_size, pte & 0x1e, d));
            }
            // Non-leaf: descend; a non-leaf at level 0 is a fault.
            if level == 0 {
                return Err(Trap::new(kind.page_fault(), va));
            }
            pte_addr = ((pte >> 10) & 0x00ff_ffff_ffff) * 4096;
            level -= 1;
        }
    }
}

impl<B: MemoryBus> MemoryBus for Sv39Memory<B> {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap> {
        let addr = self.masked_addr(addr, AccessKind::Load);
        self.check_align(addr, 1, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        let mut buf = [0u8; 1];
        if self.inner.read_ram(pa, &mut buf) {
            self.note_access(addr, 1, WatchpointKind::Read);
            return Ok(buf[0]);
        }
        let v = self
            .inner
            .read_u8(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))?;
        self.note_access(addr, 1, WatchpointKind::Read);
        Ok(v)
    }

    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        let addr = self.masked_addr(addr, self.load_kind());
        // Zicclsm (RVA22): a misaligned load is handled in
        // hardware, byte by byte — each byte translated
        // separately, so an access crossing a page boundary
        // faults only if one of its pages is unmapped or
        // unpermitted. (Stage 2: the old code faulted with
        // LoadAddressMisaligned, failing riscv-tests ma_data.)
        if !addr.is_multiple_of(2) {
            let lo = self.read_u8(addr)? as u16;
            let hi = self.read_u8(addr.wrapping_add(1))? as u16;
            return Ok(lo | (hi << 8));
        }
        let pa = self.translate(addr, self.load_kind())?;
        self.check_pmp_range(pa, 2, self.load_kind(), self.data_privilege, addr)?;
        let mut buf = [0u8; 2];
        if self.inner.read_ram(pa, &mut buf) {
            self.note_access(addr, 2, WatchpointKind::Read);
            return Ok(u16::from_le_bytes(buf));
        }
        let v = self
            .inner
            .read_u16(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))?;
        self.note_access(addr, 2, WatchpointKind::Read);
        Ok(v)
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        let addr = self.masked_addr(addr, self.load_kind());
        if !addr.is_multiple_of(4) {
            let mut v = 0u32;
            for i in 0..4u64 {
                v |= (self.read_u8(addr.wrapping_add(i))? as u32) << (i * 8);
            }
            return Ok(v);
        }
        let pa = self.translate(addr, self.load_kind())?;
        self.check_pmp_range(pa, 4, self.load_kind(), self.data_privilege, addr)?;
        let mut buf = [0u8; 4];
        if self.inner.read_ram(pa, &mut buf) {
            self.note_access(addr, 4, WatchpointKind::Read);
            return Ok(u32::from_le_bytes(buf));
        }
        let v = self
            .inner
            .read_u32(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))?;
        self.note_access(addr, 4, WatchpointKind::Read);
        Ok(v)
    }

    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap> {
        let addr = self.masked_addr(addr, self.load_kind());
        if !addr.is_multiple_of(8) {
            let mut v = 0u64;
            for i in 0..8u64 {
                v |= (self.read_u8(addr.wrapping_add(i))? as u64) << (i * 8);
            }
            return Ok(v);
        }
        let pa = self.translate(addr, self.load_kind())?;
        self.check_pmp_range(pa, 8, self.load_kind(), self.data_privilege, addr)?;
        let mut buf = [0u8; 8];
        if self.inner.read_ram(pa, &mut buf) {
            self.note_access(addr, 8, WatchpointKind::Read);
            return Ok(u64::from_le_bytes(buf));
        }
        let v = self
            .inner
            .read_u64(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))?;
        self.note_access(addr, 8, WatchpointKind::Read);
        Ok(v)
    }

    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap> {
        let addr = self.masked_addr(addr, AccessKind::Store);
        self.check_align(addr, 1, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.dcache_invalidate_range(pa, 1);
        if self.inner.write_ram(pa, &[value]) {
            self.note_access(addr, 1, WatchpointKind::Write);
            return Ok(());
        }
        self.inner
            .write_u8(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))?;
        self.note_access(addr, 1, WatchpointKind::Write);
        Ok(())
    }

    fn probe_store(&mut self, addr: u64) -> Result<(), Trap> {
        let addr = self.masked_addr(addr, AccessKind::Store);
        // Store-kind translation (page-table W permission, A/D
        // handling) plus PMP, then a physical probe on the inner
        // bus; no memory is modified.
        let pa = self.translate(addr, AccessKind::Store)?;
        self.check_pmp_range(pa, 1, AccessKind::Store, self.data_privilege, addr)?;
        self.inner
            .probe_store(pa)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap> {
        let addr = self.masked_addr(addr, AccessKind::Store);
        // Zicclsm: a misaligned store is handled in hardware,
        // byte by byte (each byte invalidates its decode cache
        // entry via write_u8). Not atomic across a page boundary
        // — a fault on a later byte leaves the earlier bytes
        // written, matching real hardware's split transactions.
        if !addr.is_multiple_of(2) {
            let bytes = value.to_le_bytes();
            self.write_u8(addr, bytes[0])?;
            self.write_u8(addr.wrapping_add(1), bytes[1])?;
            return Ok(());
        }
        let pa = self.translate(addr, AccessKind::Store)?;
        self.check_pmp_range(pa, 2, AccessKind::Store, self.data_privilege, addr)?;
        self.dcache_invalidate_range(pa, 2);
        if self.inner.write_ram(pa, &value.to_le_bytes()) {
            self.note_access(addr, 2, WatchpointKind::Write);
            return Ok(());
        }
        self.inner
            .write_u16(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))?;
        self.note_access(addr, 2, WatchpointKind::Write);
        Ok(())
    }

    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap> {
        let addr = self.masked_addr(addr, AccessKind::Store);
        if !addr.is_multiple_of(4) {
            let bytes = value.to_le_bytes();
            for (i, b) in bytes.iter().enumerate() {
                self.write_u8(addr.wrapping_add(i as u64), *b)?;
            }
            return Ok(());
        }
        let pa = self.translate(addr, AccessKind::Store)?;
        self.check_pmp_range(pa, 4, AccessKind::Store, self.data_privilege, addr)?;
        self.dcache_invalidate_range(pa, 4);
        if self.inner.write_ram(pa, &value.to_le_bytes()) {
            self.note_access(addr, 4, WatchpointKind::Write);
            return Ok(());
        }
        self.inner
            .write_u32(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))?;
        self.note_access(addr, 4, WatchpointKind::Write);
        Ok(())
    }

    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap> {
        let addr = self.masked_addr(addr, AccessKind::Store);
        if !addr.is_multiple_of(8) {
            let bytes = value.to_le_bytes();
            for (i, b) in bytes.iter().enumerate() {
                self.write_u8(addr.wrapping_add(i as u64), *b)?;
            }
            return Ok(());
        }
        let pa = self.translate(addr, AccessKind::Store)?;
        self.check_pmp_range(pa, 8, AccessKind::Store, self.data_privilege, addr)?;
        self.dcache_invalidate_range(pa, 8);
        if self.inner.write_ram(pa, &value.to_le_bytes()) {
            self.note_access(addr, 8, WatchpointKind::Write);
            return Ok(());
        }
        self.inner
            .write_u64(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))?;
        self.note_access(addr, 8, WatchpointKind::Write);
        Ok(())
    }

    fn set_watchpoints(&mut self, wps: &[Watchpoint]) {
        self.watchpoints = wps.to_vec();
        self.watch_hit = None;
    }

    fn watch_hit(&self) -> Option<WatchpointHit> {
        self.watch_hit
    }

    fn clear_watch_hit(&mut self) {
        self.watch_hit = None;
    }

    fn set_watchpoints_enabled(&mut self, enabled: bool) {
        self.watch_enabled = enabled;
    }

    /// Fetch translates with the fetch permission check (X required)
    /// and reports instruction faults, not load faults.
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.check_align(addr, 2, AccessKind::Fetch)?;
        let pa = self.translate(addr, AccessKind::Fetch)?;
        self.check_pmp_range(pa, 2, AccessKind::Fetch, self.privilege, addr)?;
        let mut buf = [0u8; 2];
        if self.inner.read_ram(pa, &mut buf) {
            return Ok(u16::from_le_bytes(buf));
        }
        self.inner
            .fetch_u16(pa)
            .map_err(|_| Trap::new(TrapKind::InstructionAccessFault, addr))
    }

    fn fetch_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.check_align(addr, 4, AccessKind::Fetch)?;
        let pa = self.translate(addr, AccessKind::Fetch)?;
        self.check_pmp_range(pa, 4, AccessKind::Fetch, self.privilege, addr)?;
        let mut buf = [0u8; 4];
        if self.inner.read_ram(pa, &mut buf) {
            return Ok(u32::from_le_bytes(buf));
        }
        self.inner
            .fetch_u32(pa)
            .map_err(|_| Trap::new(TrapKind::InstructionAccessFault, addr))
    }

    /// Fetch + decode through the decode cache. The first halfword
    /// is translated once (TLB hit); a cache hit returns without
    /// touching RAM or `decode()`. On a miss the halfwords are
    /// read (RAM fast path, ordinary fetch fallback) and the
    /// result is cached under the first halfword's physical
    /// address. A 4-byte instruction may straddle a page boundary,
    /// so the second halfword is translated and read separately —
    /// exactly as the two `fetch_u16` calls the CPU used to make.
    /// The cached raw word is the assembled instruction, so a hit
    /// never re-reads either half.
    fn fetch_decoded(&mut self, pc: u64) -> Result<Decoded, Trap> {
        self.check_align(pc, 2, AccessKind::Fetch)?;
        let pa = self.translate(pc, AccessKind::Fetch)?;
        if let Some(d) = self.dcache_lookup(pa) {
            return Ok(d);
        }
        let lo = self.fetch_half(pa, pc)?;
        let (instr, raw, len) = if lo & 0x3 != 0x3 {
            let Some(expanded) = crate::decode::expand_compressed(lo) else {
                return Err(Trap::new(TrapKind::IllegalInstruction, lo as u64));
            };
            let instr = crate::decode::decode(expanded);
            if let crate::decode::Instruction::Illegal(_) = instr {
                return Err(Trap::new(TrapKind::IllegalInstruction, lo as u64));
            }
            (instr, expanded, 2)
        } else {
            let pa2 = self.translate(pc.wrapping_add(2), AccessKind::Fetch)?;
            let hi = self.fetch_half(pa2, pc.wrapping_add(2))?;
            let raw = (lo as u32) | ((hi as u32) << 16);
            (crate::decode::decode(raw), raw, 4)
        };
        self.dcache_insert(pa, instr, raw, len);
        Ok(Decoded {
            instr,
            raw,
            len,
            cached: false,
        })
    }

    /// Decoded-block fetch with the block cache (Stage 6):
    /// a hit copies the cached block (marked `cached`) and
    /// returns it; a miss builds the block, caches it when
    /// it has no fetch fault, and returns it. The block is
    /// keyed by (VA start, PA start, translation tag), so a
    /// remapped VA or a different root / privilege misses.
    fn fetch_block(
        &mut self,
        pc: u64,
        out: &mut [Decoded; BLOCK_INSTRS],
    ) -> Result<BlockInfo, Trap> {
        let tag = self.block_tag();
        let pa = self.translate(pc, AccessKind::Fetch)?;
        if let Some((len, ends_control, ends_terminator, instrs)) = self.blocks.lookup(pc, pa, tag)
        {
            for (i, d) in instrs.iter().take(len).enumerate() {
                let mut d = *d;
                d.cached = true;
                out[i] = d;
            }
            return Ok(BlockInfo {
                len,
                ends_control,
                ends_terminator,
                fault: None,
            });
        }
        let info = build_block(self, pc, out)?;
        if info.fault.is_none() && info.len > 0 {
            let mut bytes = 0u64;
            let mut last_pc = pc;
            for d in out.iter().take(info.len) {
                last_pc = pc.wrapping_add(bytes);
                bytes = bytes.wrapping_add(d.len);
            }
            let end_pa = self.translate(last_pc, AccessKind::Fetch).unwrap_or(pa);
            self.blocks.insert(pc, pa, end_pa, tag, out, info);
        }
        Ok(info)
    }

    /// FENCE.I drops every cached decode (see `fence_i`).
    fn fence_i(&mut self) {
        self.dcache_flush();
        self.blocks.bump_gen();
    }

    /// SFENCE.VMA flushes the TLB. The operands only narrow the
    /// flush on real hardware; a full flush is always correct,
    /// and the guest must issue the fence after any page-table
    /// change (RustOS fences on every satp switch; Linux too).
    /// It also bumps the block generation: a remapped page
    /// must never serve a block built under the old mapping.
    fn sfence_vma(&mut self, _va: Option<u64>, _asid: Option<u64>) {
        self.tlb_flush();
        self.blocks.bump_gen();
    }

    fn set_vm_state(&mut self, satp: u64, privilege: u64, sum: bool, mxr: bool) {
        if satp != self.satp {
            self.blocks.bump_gen();
        }
        self.satp = satp;
        self.privilege = privilege;
        // No MPRV until the CPU pushes one (next call, same step).
        self.data_privilege = privilege;
        self.sum = sum;
        self.mxr = mxr;
        // A trapped HLVX must not leak its mode into the next step.
        self.hlvx = false;
    }

    fn set_hlvx(&mut self, hlvx: bool) {
        self.hlvx = hlvx;
    }

    /// Hypervisor state (Stage 4): the TLB was built under the
    /// old roots / V bit, so any change flushes it — the flush
    /// is cheap and only happens on a CSR write, trap, or
    /// return, never in the hot loop (the CPU pushes the same
    /// values every step).
    fn set_hypervisor_state(&mut self, hgatp: u64, vsatp: u64, virt: bool, mxr_g: bool) {
        if hgatp != self.hgatp || vsatp != self.vsatp || virt != self.virt {
            self.tlb_flush();
            self.blocks.bump_gen();
        }
        self.hgatp = hgatp;
        self.vsatp = vsatp;
        self.virt = virt;
        self.mxr_g = mxr_g;
    }

    fn set_data_privilege(&mut self, privilege: u64) {
        self.data_privilege = privilege;
    }

    fn set_pmm(&mut self, senvcfg_pmm: u64, henvcfg_pmm: u64) {
        if senvcfg_pmm != self.pmm_u || henvcfg_pmm != self.pmm_vs {
            // The TLB was built under the old masking.
            self.tlb_flush();
            self.blocks.bump_gen();
        }
        self.pmm_u = senvcfg_pmm;
        self.pmm_vs = henvcfg_pmm;
    }

    /// PMP entries + `mseccfg`, pushed by the CPU on every
    /// step (Stage 8 + Smepmp). A change can flip a cached
    /// translation from allowed to denied (or back) — the TLB
    /// caches translations without a PMP verdict, so it is
    /// flushed, along with the decode cache and the block
    /// table, exactly as a satp change does. Unchanged state
    /// costs one array comparison.
    fn set_pmp(&mut self, entries: &[PmpEntry; PMP_ENTRIES], mseccfg: u64) {
        // Marking "configured" even when the table is all-OFF
        // matters: all-OFF denies S/U (see the field docs).
        self.pmp_configured = true;
        if *entries != self.pmp || mseccfg != self.mseccfg {
            self.pmp = *entries;
            self.mseccfg = mseccfg;
            self.tlb_flush();
            self.dcache_flush();
            self.blocks.bump_gen();
        }
    }

    fn set_pmp_enabled(&mut self, enabled: bool) {
        self.pmp_enabled = enabled;
    }

    /// LR/SC reservations are a property of the shared physical
    /// bus, not of the translation layer: forward them to the inner
    /// bus (a translating bus must not answer them itself, or two
    /// harts translating through different Sv39 wrappers would
    /// never see each other's reservations).
    fn register_reservation(&mut self, hart: usize, addr: u64) {
        self.inner.register_reservation(hart, addr);
    }

    fn clear_reservation(&mut self, hart: usize) {
        self.inner.clear_reservation(hart);
    }

    fn reservation_valid(&mut self, hart: usize, addr: u64) -> bool {
        self.inner.reservation_valid(hart, addr)
    }

    /// AMO/LR/SC translate once, then run atomically on the physical
    /// bus. The default trait implementations would call the inner
    /// bus's read/write separately, which is NOT atomic across harts
    /// — the whole point of these operations. Traps keep the virtual
    /// address as `tval` (the inner bus reports the physical one).
    fn amo(&mut self, addr: u64, size: u64, op: AmoOp, operand: u64) -> Result<u64, Trap> {
        self.check_align(addr, size, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.check_pmp_range(pa, size, AccessKind::Store, self.data_privilege, addr)?;
        // An AMO writes `size` bytes: any cached decode of those
        // bytes is stale (a guest AMO-ing its own code is unusual,
        // but the invalidation costs one tag check per halfword).
        self.dcache_invalidate_range(pa, size);
        self.inner
            .amo(pa, size, op, operand)
            .map_err(|t| Trap::new(t.kind, addr))
    }

    fn lr(&mut self, hart: usize, addr: u64, size: u64) -> Result<u64, Trap> {
        self.check_align(addr, size, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.check_pmp_range(pa, size, AccessKind::Store, self.data_privilege, addr)?;
        self.inner
            .lr(hart, pa, size)
            .map_err(|t| Trap::new(t.kind, addr))
    }

    fn sc(&mut self, hart: usize, addr: u64, size: u64, value: u64) -> Result<bool, Trap> {
        self.check_align(addr, size, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.check_pmp_range(pa, size, AccessKind::Store, self.data_privilege, addr)?;
        // A successful SC writes `size` bytes (see `amo`); a
        // failed SC writes nothing, so invalidating here drops at
        // most one stale entry per halfword touched.
        self.dcache_invalidate_range(pa, size);
        self.inner
            .sc(hart, pa, size, value)
            .map_err(|t| Trap::new(t.kind, addr))
    }

    /// The shared wall-clock time comes from the physical bus.
    fn shared_time(&self) -> Option<u64> {
        self.inner.shared_time()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem() -> FlatMemory {
        FlatMemory::new(0x1000, 0x10000)
    }

    #[test]
    fn unmapped_access_faults() {
        let mut m = mem();
        assert_eq!(
            m.read_u32(0x0),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x0))
        );
        assert_eq!(
            m.read_u32(0x11000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x11000))
        );
        assert_eq!(
            m.write_u32(0x0, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x0))
        );
    }

    #[test]
    fn read_only_page_rejects_stores() {
        let mut m = mem();
        assert!(m.map(0x2000, 0x1000, Perms::R));
        assert!(m.write_bytes(0x2000, &[0xaa, 0xbb, 0xcc, 0xdd]));
        assert_eq!(m.read_u32(0x2000), Ok(0xddccbbaa));
        assert_eq!(
            m.write_u32(0x2000, 0),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x2000))
        );
        // A no-permission page faults on reads too.
        assert!(m.map(0x3000, 0x1000, Perms::NONE));
        assert_eq!(
            m.read_u8(0x3000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x3000))
        );
    }

    #[test]
    fn misaligned_access_faults() {
        let mut m = mem();
        assert_eq!(
            m.read_u32(0x1002),
            Err(Trap::new(TrapKind::LoadAddressMisaligned, 0x1002))
        );
        assert_eq!(
            m.read_u16(0x1001),
            Err(Trap::new(TrapKind::LoadAddressMisaligned, 0x1001))
        );
        assert_eq!(
            m.write_u64(0x1004, 0),
            Err(Trap::new(TrapKind::StoreAddressMisaligned, 0x1004))
        );
        // Single bytes are always aligned.
        assert_eq!(m.read_u8(0x1001), Ok(0));
        assert_eq!(m.write_u8(0x1001, 0x5a), Ok(()));
    }

    #[test]
    fn map_unmap_round_trip() {
        let mut m = mem();
        assert!(m.map(0x4000, 0x2000, Perms::R));
        assert_eq!(
            m.write_u8(0x4000, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x4000))
        );
        assert!(m.unmap(0x4000, 0x2000));
        assert_eq!(
            m.read_u8(0x4000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x4000))
        );
        // Out-of-range map fails and changes nothing.
        assert!(!m.map(0x11000, 0x1000, Perms::RWX));
        assert_eq!(m.read_u8(0x1000), Ok(0));
    }

    #[test]
    fn write_bytes_round_trip() {
        let mut m = mem();
        assert!(m.write_bytes(0x5000, b"hello"));
        let mut buf = [0u8; 5];
        assert!(m.read_bytes(0x5000, &mut buf));
        assert_eq!(&buf, b"hello");
        assert!(!m.write_bytes(0x10fff, b"overflow"));
        assert_eq!(m.read_u64(0x5000), Ok(u64::from_le_bytes(*b"hello\0\0\0")));
    }

    #[test]
    fn trap_cause_codes() {
        assert_eq!(TrapKind::IllegalInstruction.cause(), 2);
        assert_eq!(TrapKind::EcallU.cause(), 8);
        assert_eq!(TrapKind::EcallM.cause(), 11);
        assert_eq!(TrapKind::LoadPageFault.cause(), 13);
        assert_eq!(TrapKind::StorePageFault.cause(), 15);
    }

    // ------------------------------------------------------------------
    // Round 6a: Sv39
    // ------------------------------------------------------------------

    const PTE_V: u64 = 1;
    const PTE_R: u64 = 2;
    const PTE_W: u64 = 4;
    const PTE_X: u64 = 8;
    const PTE_U: u64 = 16;
    const PTE_A: u64 = 0x40;
    const PTE_D: u64 = 0x80;

    fn pte(ppn: u64, flags: u64) -> u64 {
        (ppn << 10) | flags
    }

    /// Physical memory (base 0, 64 KiB) with page tables built:
    /// root @0x3000, L1 @0x4000, L0 @0x5000.
    /// * VA 0x1000 -> PA 0x1000, V|R|W|X|U (full perms)
    /// * VA 0x2000 -> PA 0x2000, V|R|W|U (no X)
    /// * VA 0x3000 -> PA 0x9000, V|R|U (no W)
    /// * VA 0x4000 -> PA 0xa000, V|X|U (X-only)
    /// * VA 0x5000 -> PA 0xb000, V|R|W (no U)
    /// * VA 0x4000_0000 -> PA 0x2000, V|R|W|U (via root[1] -> L1
    ///   @0x6000 -> L0 @0x7000)
    /// * VA 0x8000_0000: 2 MiB superpage, PPN 0 (via root[2] -> L1
    ///   @0x8000, leaf at L1[0])
    /// * VA 0xc000_0000: 1 GiB superpage, PPN 0 (leaf at root[3])
    ///
    /// Leaf PTEs carry A (and D on writable pages), as a Svade
    /// OS sets them at map time. The Svade tests below build
    /// their own tables with A/D clear. satp = Sv39, root PPN 3.
    fn sv39_setup() -> Sv39Memory<FlatMemory> {
        let mut phys = FlatMemory::new(0, 0x10000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        w(&mut phys, 0x3000, pte(4, PTE_V)); // root[0] -> L1
        w(&mut phys, 0x3008, pte(6, PTE_V)); // root[1] -> L1b
        w(&mut phys, 0x3010, pte(8, PTE_V)); // root[2] -> L1c
        w(
            &mut phys,
            0x3018,
            pte(0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
        ); // root[3] 1 GiB leaf
        w(&mut phys, 0x4000, pte(5, PTE_V)); // L1[0] -> L0
        w(
            &mut phys,
            0x5008,
            pte(1, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
        ); // L0[1]
        w(
            &mut phys,
            0x5010,
            pte(2, PTE_V | PTE_R | PTE_W | PTE_U | PTE_A | PTE_D),
        ); // L0[2] no X
        w(&mut phys, 0x5018, pte(9, PTE_V | PTE_R | PTE_U | PTE_A)); // L0[3] no W
        w(&mut phys, 0x5020, pte(10, PTE_V | PTE_X | PTE_U | PTE_A)); // L0[4] X-only
        w(
            &mut phys,
            0x5028,
            pte(11, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D),
        ); // L0[5] no U
        w(&mut phys, 0x6000, pte(7, PTE_V)); // L1b[0] -> L0b
        w(
            &mut phys,
            0x7000,
            pte(2, PTE_V | PTE_R | PTE_W | PTE_U | PTE_A | PTE_D),
        ); // L0b[0]
        w(
            &mut phys,
            0x8000,
            pte(0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
        ); // L1c[0] 2 MiB leaf
        Sv39Memory::new(phys)
    }

    fn sv39_satp() -> u64 {
        (8u64 << 60) | 3
    }

    #[test]
    fn sv39_bare_passthrough() {
        // Fresh wrapper starts in Bare M-mode: identity, no walk.
        let mut mem = sv39_setup();
        assert_eq!(mem.write_u64(0x1000, 0xabcd), Ok(()));
        assert_eq!(mem.read_u64(0x1000), Ok(0xabcd));
        // Explicit Bare satp in S-mode is still identity.
        mem.set_vm_state(0, 1, false, false);
        assert_eq!(mem.read_u64(0x1000), Ok(0xabcd));
        // And an unmapped VA is just an unmapped physical access.
        assert_eq!(
            mem.read_u64(0x4000_0000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x4000_0000))
        );
    }

    #[test]
    fn mprv_m_mode_load_uses_mpp_privilege() {
        // sv39_setup: VA 0x1000 -> PA 0x1000, a U page
        // (V|R|W|X|U); VA 0x5000 -> PA 0xb000, an S page
        // (V|R|W, no U). (Stage 2: MPRV was unimplemented —
        // an M-mode guest with MPRV=1/MPP=S stored to a
        // virtual address bare, which broke riscv-tests napot
        // and si dirty.)
        let mut mem = sv39_setup();
        mem.write_u8(0x1000, 0x42).unwrap();
        mem.write_u8(0xb000, 0x77).unwrap();
        // M-mode, no MPRV: bare — the load reads the physical byte.
        mem.set_vm_state(sv39_satp(), 3, false, false);
        assert_eq!(mem.read_u8(0x1000), Ok(0x42));
        // MPRV, MPP=S: the same load now translates as S-mode.
        // A U page without SUM faults as a page fault, while the
        // S page reads fine.
        mem.set_data_privilege(1);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x1000))
        );
        assert_eq!(mem.read_u8(0x5000), Ok(0x77));
        // With SUM set, S-mode may read the U page.
        mem.set_vm_state(sv39_satp(), 3, true, false);
        mem.set_data_privilege(1);
        assert_eq!(mem.read_u8(0x1000), Ok(0x42));
        // Fetches never use the data privilege: the fetch is
        // still bare M-mode, so it reads the physical bytes
        // (a translated S-mode fetch from a U page would fault).
        assert_eq!(mem.fetch_u32(0x1000), Ok(0x42));
        // MPP=U: U may read its own page but not the S page.
        mem.set_data_privilege(0);
        assert_eq!(mem.read_u8(0x1000), Ok(0x42));
        assert_eq!(
            mem.read_u8(0x5000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x5000))
        );
        // set_vm_state resets the data privilege to the current
        // privilege, so a stale MPRV never leaks into a later step.
        mem.set_vm_state(sv39_satp(), 3, false, false);
        assert_eq!(mem.read_u8(0x1000), Ok(0x42));
    }

    #[test]
    fn misaligned_load_store_round_trip() {
        // Zicclsm (Stage 2): misaligned loads/stores are handled
        // in hardware, byte by byte — riscv-tests ma_data. (The
        // old code faulted with an address-misaligned trap.)
        // sv39_setup: VA 0x1000 -> PA 0x1000, a U page; run as U.
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        mem.write_u64(0x1000, 0x0807_0605_0403_0201).unwrap();
        // Bytes at 0x1001.. are 02 03 04 05 06 07 08.
        assert_eq!(mem.read_u16(0x1001), Ok(0x0302));
        assert_eq!(mem.read_u32(0x1001), Ok(0x0504_0302));
        assert_eq!(mem.read_u64(0x1001), Ok(0x0008_0706_0504_0302));
        // A misaligned store writes exactly its bytes.
        mem.write_u32(0x1003, 0xAABB_CCDD).unwrap();
        assert_eq!(mem.read_u64(0x1000), Ok(0x08AA_BBCC_DD03_0201));
        // A misaligned access crossing a page boundary (VA 0x1ffc
        // spans the 0x1000 and 0x2000 pages) assembles both sides.
        mem.write_u64(0x1ff8, 0x1111_1111_1111_1111).unwrap();
        mem.write_u64(0x2000, 0x2222_2222_2222_2222).unwrap();
        assert_eq!(mem.read_u64(0x1ffc), Ok(0x2222_2222_1111_1111));
        // AMOs still fault on a misaligned address (the spec
        // requires natural alignment for atomics).
        assert_eq!(
            mem.amo(0x1001, 4, AmoOp::Add, 1),
            Err(Trap::new(TrapKind::StoreAddressMisaligned, 0x1001))
        );
    }

    #[test]
    fn sv39_three_level_walk_round_trip() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false); // U-mode, Sv39
                                                        // VA 0x1000 -> PA 0x1000 (3 levels: root -> L1 -> L0).
        assert_eq!(mem.write_u64(0x1000, 0x1122_3344_5566_7788), Ok(()));
        assert_eq!(mem.read_u64(0x1000), Ok(0x1122_3344_5566_7788));
        // VA 0x4000_0000 -> PA 0x2000 (a second 3-level chain).
        assert_eq!(mem.write_u32(0x4000_0000, 0xdead_beef), Ok(()));
        assert_eq!(mem.inner().read_u32(0x2000), Ok(0xdead_beef));
        assert_eq!(mem.read_u32(0x4000_0000), Ok(0xdead_beef));
        // Unmapped VA (L0[0] is 0, V=0) faults as a page fault.
        assert_eq!(
            mem.read_u64(0x0),
            Err(Trap::new(TrapKind::LoadPageFault, 0x0))
        );
    }

    #[test]
    fn sv48_four_level_walk_and_512gib_superpage() {
        // A 4-level table: root @0x3000, L2 @0x4000, L1 @0x5000,
        // L0 @0x6000. VA 0x1000 -> PA 0x1000 (vpn[3..0] = 0,0,0,1);
        // root[1] is a 512 GiB leaf (PPN 0, RWXU).
        let mut phys = FlatMemory::new(0, 0x10000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        w(&mut phys, 0x3000, pte(4, PTE_V)); // root[0] -> L2
        w(
            &mut phys,
            0x3008,
            pte(0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
        ); // root[1] 512 GiB leaf
        w(&mut phys, 0x4000, pte(5, PTE_V)); // L2[0] -> L1
        w(&mut phys, 0x5000, pte(6, PTE_V)); // L1[0] -> L0
        w(
            &mut phys,
            0x6008,
            pte(1, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
        ); // L0[1]
        let mut mem = Sv39Memory::new(phys);
        mem.set_vm_state((9u64 << 60) | 3, 0, false, false); // U-mode, Sv48
        assert_eq!(mem.write_u64(0x1000, 0x1122_3344_5566_7788), Ok(()));
        assert_eq!(mem.read_u64(0x1000), Ok(0x1122_3344_5566_7788));
        // The walk really is 4 levels.
        let walk = mem.walk_pte_chain(0x1000);
        assert_eq!(walk.steps.len(), 4);
        assert_eq!(walk.steps[0].level, 3);
        assert_eq!(walk.pa, Some(0x1000));
        // 512 GiB leaf: VA 0x8000_0000_00 (vpn[3] = 1) -> PA 0x8000_0000_00.
        let walk = mem.walk_pte_chain(0x80_0000_0000);
        assert_eq!(walk.steps.len(), 1);
        assert_eq!(walk.steps[0].level, 3);
        assert_eq!(walk.pa, Some(0x80_0000_0000));
        // 48-bit canonical check: bit 48 set is non-canonical.
        assert_eq!(
            mem.read_u64(0x0001_0000_0000_0000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x0001_0000_0000_0000))
        );
    }

    #[test]
    fn sv39_napot_64kib_page() {
        // Level-0 leaf with N=1 and ppn[3:0] == 0b1000 is a 64 KiB
        // NAPOT page: the low 16 VA bits pass through, the PPN's
        // low 4 bits are dropped. Any other NAPOT encoding faults.
        let mut phys = FlatMemory::new(0, 0x10000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        w(&mut phys, 0x3000, pte(4, PTE_V)); // root[0] -> L1
        w(&mut phys, 0x4000, pte(5, PTE_V)); // L1[0] -> L0
        w(
            &mut phys,
            0x5008,
            pte(0x8, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D) | (1 << 63),
        ); // L0[1] NAPOT 64 KiB, base PA 0
        w(
            &mut phys,
            0x5010,
            pte(0x0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U) | (1 << 63),
        ); // L0[2] NAPOT with ppn[3:0] == 0: reserved, must fault
        let mut mem = Sv39Memory::new(phys);
        mem.set_vm_state((8u64 << 60) | 3, 0, false, false); // U-mode, Sv39
        assert_eq!(mem.write_u64(0x1000, 0x55), Ok(()));
        assert_eq!(mem.inner().read_u64(0x1000), Ok(0x55));
        // Same PTE, another offset in the 64 KiB region.
        assert_eq!(mem.write_u64(0x1f00, 0x66), Ok(()));
        assert_eq!(mem.inner().read_u64(0x1f00), Ok(0x66));
        let walk = mem.walk_pte_chain(0x1000);
        assert_eq!(walk.pa, Some(0x1000));
        assert_eq!(
            mem.read_u64(0x2000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x2000))
        );
    }

    #[test]
    fn sv39_pointer_masking_ignores_tag_bits() {
        // Supm/Ssnpm: with PMM=0b10 (PMLEN 7) in U-mode, the
        // top 7 VA bits
        // are replaced by bit 56 before translation, so a tagged
        // pointer reaches the same page as the untagged one.
        // With PMM=0 the same tagged VA is non-canonical and
        // faults.
        let mut phys = FlatMemory::new(0, 0x10000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        w(&mut phys, 0x3000, pte(4, PTE_V)); // root[0] -> L1
        w(&mut phys, 0x4000, pte(5, PTE_V)); // L1[0] -> L0
        w(
            &mut phys,
            0x5008,
            pte(0x1, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
        ); // L0[1] -> PA 0x1000
        let mut mem = Sv39Memory::new(phys);
        mem.set_vm_state((8u64 << 60) | 3, 0, false, false); // U-mode, Sv39
        let tagged = (0x2au64 << 57) | 0x1000; // tag 0x2a, bit 56 = 0
        assert_eq!(
            mem.read_u64(tagged),
            Err(Trap::new(TrapKind::LoadPageFault, tagged))
        );
        // Reserved (01) and unsupported PMLEN-16 (11)
        // encodings do not mask.
        mem.set_pmm(1, 0);
        assert_eq!(
            mem.read_u64(tagged),
            Err(Trap::new(TrapKind::LoadPageFault, tagged))
        );
        mem.set_pmm(3, 0);
        assert_eq!(
            mem.read_u64(tagged),
            Err(Trap::new(TrapKind::LoadPageFault, tagged))
        );
        mem.set_pmm(2, 0);
        assert_eq!(mem.write_u64(tagged, 0x77), Ok(()));
        assert_eq!(mem.inner().read_u64(0x1000), Ok(0x77));
        assert_eq!(mem.read_u64(0x1000), Ok(0x77));
        let walk = mem.walk_pte_chain(tagged);
        assert_eq!(walk.pa, Some(0x1000));
        mem.set_pmm(0, 0);
        assert_eq!(
            mem.read_u64(tagged),
            Err(Trap::new(TrapKind::LoadPageFault, tagged))
        );
    }

    #[test]
    fn pointer_masking_privilege_fetch_and_bare_rules() {
        // Ssnpm selection (Zjpm 1.0): `senvcfg`.PMM masks U/VU
        // only — S/HS masking is Smnpm (`menvcfg`.PMM), which
        // this hart does not implement, so an S-mode tagged
        // pointer faults non-canonical even with senvcfg.PMM
        // armed. Masking never applies to instruction fetch.
        // With satp=Bare the address is physical, so the ignore
        // transformation zeroes the top 7 bits instead of
        // sign-extending from bit 56 (bit 56 itself survives).
        let mut mem = sv39_setup();
        let tagged = (0x2au64 << 57) | 0x1000;
        mem.set_pmm(2, 0);
        mem.set_vm_state(sv39_satp(), 1, true, false); // S, SUM
        assert_eq!(
            mem.read_u64(tagged),
            Err(Trap::new(TrapKind::LoadPageFault, tagged)),
            "senvcfg.PMM must not mask S-mode"
        );
        mem.set_vm_state(sv39_satp(), 0, false, false); // U
        assert_eq!(mem.write_u64(tagged, 0x99), Ok(()));
        assert_eq!(
            mem.fetch_u16(tagged),
            Err(Trap::new(TrapKind::InstructionPageFault, tagged)),
            "fetch is never pointer-masked"
        );
        mem.set_vm_state(0, 0, false, false); // U, Bare
        assert_eq!(mem.read_u64(tagged), Ok(0x99));
        let tagged56 = tagged | (1u64 << 56);
        assert_eq!(
            mem.read_u64(tagged56),
            Err(Trap::new(TrapKind::LoadAccessFault, (1u64 << 56) | 0x1000)),
            "Bare masking zeroes bits 63:57, keeps bit 56"
        );
        // VS masking comes from henvcfg.PMM, not senvcfg.PMM;
        // VU masking comes from senvcfg.PMM. MXR in effect at
        // VS exempts the access from masking entirely.
        mem.set_vm_state(sv39_satp(), 1, true, false); // VS, SUM
        mem.set_hypervisor_state(0, sv39_satp(), true, false);
        mem.set_pmm(0, 2);
        assert_eq!(mem.read_u64(tagged), Ok(0x99), "henvcfg masks VS");
        mem.set_pmm(2, 0);
        assert_eq!(
            mem.read_u64(tagged),
            Err(Trap::new(TrapKind::LoadPageFault, tagged)),
            "senvcfg.PMM must not mask VS"
        );
        mem.set_vm_state(sv39_satp(), 1, true, true); // VS, MXR
        mem.set_hypervisor_state(0, sv39_satp(), true, false);
        mem.set_pmm(0, 2);
        assert_eq!(
            mem.read_u64(tagged),
            Err(Trap::new(TrapKind::LoadPageFault, tagged)),
            "MXR in effect exempts VS from masking"
        );
        mem.set_vm_state(sv39_satp(), 0, false, false); // VU
        mem.set_hypervisor_state(0, sv39_satp(), true, false);
        mem.set_pmm(2, 0);
        assert_eq!(mem.read_u64(tagged), Ok(0x99), "senvcfg masks VU");
    }

    #[test]
    fn sv39_superpages_2mib_and_1gib() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // 2 MiB leaf (PPN 0): VA 0x8000_1000 -> PA 0x1000.
        assert_eq!(mem.write_u64(0x8000_1000, 0x55), Ok(()));
        assert_eq!(mem.inner().read_u64(0x1000), Ok(0x55));
        assert_eq!(mem.read_u64(0x8000_1000), Ok(0x55));
        // 1 GiB leaf (PPN 0): VA 0xc000_2000 -> PA 0x2000.
        assert_eq!(mem.write_u64(0xc000_2000, 0x66), Ok(()));
        assert_eq!(mem.inner().read_u64(0x2000), Ok(0x66));
        assert_eq!(mem.read_u64(0xc000_2000), Ok(0x66));
    }

    #[test]
    fn sv39_misaligned_superpage_faults() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // 2 MiB leaf with PPN low 9 bits set (PPN 1): fault.
        mem.inner()
            .write_u64(0x8000, pte(1, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U))
            .unwrap();
        assert_eq!(
            mem.read_u64(0x8000_1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x8000_1000))
        );
        assert_eq!(
            mem.write_u64(0x8000_1000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x8000_1000))
        );
        // 1 GiB leaf with PPN low 18 bits set (PPN 0x200): fault.
        mem.inner()
            .write_u64(0x3018, pte(0x200, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U))
            .unwrap();
        assert_eq!(
            mem.read_u64(0xc000_2000),
            Err(Trap::new(TrapKind::LoadPageFault, 0xc000_2000))
        );
    }

    #[test]
    fn sv39_permission_faults() {
        let mut mem = sv39_setup();
        // U-mode.
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // Fetch from a no-X page faults as an instruction page fault.
        assert_eq!(
            mem.fetch_u16(0x2000),
            Err(Trap::new(TrapKind::InstructionPageFault, 0x2000))
        );
        // ...but fetch from an X page works.
        assert_eq!(mem.fetch_u16(0x1000), Ok(0));
        // Store to a no-W page faults.
        assert_eq!(
            mem.write_u64(0x3000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x3000))
        );
        // U-mode load from a no-U page faults.
        assert_eq!(
            mem.read_u64(0x5000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x5000))
        );
        // Load from an X-only page faults without MXR...
        assert_eq!(
            mem.read_u64(0x4000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x4000))
        );
        // ...and succeeds with MXR.
        mem.set_vm_state(sv39_satp(), 0, false, true);
        assert_eq!(mem.read_u64(0x4000), Ok(0));
        // S-mode, no SUM: load/store from a U page fault...
        mem.set_vm_state(sv39_satp(), 1, false, false);
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x1000))
        );
        assert_eq!(
            mem.write_u64(0x1000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x1000))
        );
        // ...but with SUM they succeed...
        mem.set_vm_state(sv39_satp(), 1, true, false);
        assert_eq!(mem.write_u64(0x1000, 0x77), Ok(()));
        assert_eq!(mem.read_u64(0x1000), Ok(0x77));
        // ...while an S-mode fetch from a U page faults even with SUM.
        assert_eq!(
            mem.fetch_u16(0x1000),
            Err(Trap::new(TrapKind::InstructionPageFault, 0x1000))
        );
    }

    #[test]
    fn sv39_ad_bits_not_written_back() {
        // Svade replaced the old Svadu writeback: the walker
        // never sets A/D in RAM. L0[1] (VA 0x1000) starts with
        // A and D already set (as a Svade OS sets them), and
        // accesses leave the PTE byte-identical.
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        let pte_addr = 0x5008;
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f | 0x40 | 0x80));
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(mem.write_u64(0x1000, 1), Ok(()));
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f | 0x40 | 0x80));
    }

    #[test]
    fn sv39_invalid_pte_forms_fault() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // W=1 but R=0 is a reserved PTE: fault.
        mem.inner()
            .write_u64(0x5008, pte(1, PTE_V | PTE_W))
            .unwrap();
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x1000))
        );
        // A non-leaf PTE at level 0 (R=W=X=0, V=1): fault.
        mem.inner().write_u64(0x5008, pte(1, PTE_V)).unwrap();
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x1000))
        );
        // A PTE read that faults (root PPN outside physical memory)
        // becomes an access fault with tval = the VA.
        mem.set_vm_state((8u64 << 60) | 0x100, 0, false, false);
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
    }

    #[test]
    fn sv39_noncanonical_va_faults() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // Bit 39 set but bit 38 clear: not a canonical Sv39 address.
        assert_eq!(
            mem.read_u64(0x0000_0080_0000_0000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x0000_0080_0000_0000))
        );
        // A canonical high VA (sign-extended) walks normally and
        // faults on the unmapped root entry instead.
        assert_eq!(
            mem.read_u64(0xffff_ffff_8000_0000),
            Err(Trap::new(TrapKind::LoadPageFault, 0xffff_ffff_8000_0000))
        );
    }

    #[test]
    fn sv39_misaligned_va_reports_va_tval() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // Misaligned loads/stores are handled in hardware now
        // (Zicclsm, Stage 2), so a misaligned access through a
        // mapped VA succeeds — but when one does fault, tval is
        // the VA, not the PA. An AMO still faults on misalignment:
        assert_eq!(
            mem.amo(0x4000_0002, 4, AmoOp::Add, 1),
            Err(Trap::new(TrapKind::StoreAddressMisaligned, 0x4000_0002))
        );
        // And a misaligned load whose later bytes fall in an
        // unmapped page faults on the faulting byte's VA.
        assert_eq!(
            mem.read_u32(0x4000_0ffe),
            Err(Trap::new(TrapKind::LoadPageFault, 0x4000_1000))
        );
    }

    // ------------------------------------------------------------------
    // Tier 1a: software TLB + direct RAM fast path.
    // ------------------------------------------------------------------

    #[test]
    fn sv39_tlb_hit_avoids_walk() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // First touch of VA 0x1000 walks; the second is a TLB hit.
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(mem.translate_stats(), (1, 1));
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(mem.translate_stats(), (2, 1));
        // A different 4 KiB page walks again, then hits.
        assert_eq!(mem.read_u64(0x4000_0000), Ok(0));
        assert_eq!(mem.translate_stats(), (3, 2));
        assert_eq!(mem.read_u64(0x4000_0000), Ok(0));
        assert_eq!(mem.translate_stats(), (4, 2));
    }

    #[test]
    fn sv39_tlb_superpage_entry_covers_whole_page() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // 2 MiB leaf: a direct-mapped TLB is indexed by the 4 KiB
        // VPN, so the first touch of each 4 KiB sub-page walks
        // once — but a repeat touch of the same sub-page hits.
        // (One walk per sub-page on first touch is still ~0.0001
        // walks/instr for a boot; the 1.59/instr was repeat walks
        // of the same pages, which the TLB removes.)
        assert_eq!(mem.write_u64(0x8000_1000, 0x55), Ok(()));
        assert_eq!(mem.translate_stats(), (1, 1));
        assert_eq!(mem.read_u64(0x8000_1000), Ok(0x55));
        assert_eq!(mem.translate_stats(), (2, 1));
        // A different 4 KiB sub-page of the same 2 MiB leaf walks
        // once, then hits.
        assert_eq!(mem.read_u64(0x8000_2000), Ok(0));
        assert_eq!(mem.translate_stats(), (3, 2));
        assert_eq!(mem.read_u64(0x8000_2000), Ok(0));
        assert_eq!(mem.translate_stats(), (4, 2));
        // 1 GiB leaf: same shape. (VA 0xc000_1000 -> PA 0x1000,
        // which holds the 0x55 written by the 2 MiB part above —
        // the 1 GiB leaf maps the low physical range, where the
        // page tables themselves live, so a "zero" read would be
        // wrong here.)
        assert_eq!(mem.write_u64(0xc000_2000, 0x66), Ok(()));
        assert_eq!(mem.translate_stats(), (5, 3));
        assert_eq!(mem.read_u64(0xc000_2000), Ok(0x66));
        assert_eq!(mem.translate_stats(), (6, 3));
        assert_eq!(mem.read_u64(0xc000_1000), Ok(0x55));
        assert_eq!(mem.translate_stats(), (7, 4));
        assert_eq!(mem.read_u64(0xc000_1000), Ok(0x55));
        assert_eq!(mem.translate_stats(), (8, 4));
    }

    #[test]
    fn sv39_tlb_hit_rechecks_permissions() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // X-only page (VA 0x4000): a load with MXR creates the
        // entry; a fetch through it hits and succeeds (X is set).
        mem.set_vm_state(sv39_satp(), 0, false, true);
        assert_eq!(mem.read_u64(0x4000), Ok(0));
        assert_eq!(mem.fetch_u16(0x4000), Ok(0));
        assert_eq!(mem.translate_stats(), (2, 1));
        // No-X page (VA 0x2000): a load creates the entry; a fetch
        // through it faults on the hit path, not the walk.
        mem.set_vm_state(sv39_satp(), 0, false, false);
        assert_eq!(mem.read_u64(0x2000), Ok(0));
        assert_eq!(
            mem.fetch_u16(0x2000),
            Err(Trap::new(TrapKind::InstructionPageFault, 0x2000))
        );
        assert_eq!(mem.translate_stats(), (4, 2));
        // No-W page (VA 0x3000): a load creates the entry; a store
        // through it faults on the hit path.
        assert_eq!(mem.read_u64(0x3000), Ok(0));
        assert_eq!(
            mem.write_u64(0x3000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x3000))
        );
        assert_eq!(mem.translate_stats(), (6, 3));
    }

    /// A one-page Sv39 table whose leaf PTE has the given A/D
    /// bits (all other bits: V|R|W|X|U, PPN 1). Used by the
    /// Svade tests, which need A/D clear where `sv39_setup`
    /// sets them.
    fn svade_setup(a: bool, d: bool) -> Sv39Memory<FlatMemory> {
        let mut phys = FlatMemory::new(0, 0x10000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        w(&mut phys, 0x3000, pte(4, PTE_V)); // root[0] -> L1
        w(&mut phys, 0x4000, pte(5, PTE_V)); // L1[0] -> L0
        let mut flags = PTE_V | PTE_R | PTE_W | PTE_X | PTE_U;
        if a {
            flags |= PTE_A;
        }
        if d {
            flags |= PTE_D;
        }
        w(&mut phys, 0x5008, pte(1, flags)); // L0[1]
        let mut mem = Sv39Memory::new(phys);
        mem.set_vm_state(sv39_satp(), 0, false, false); // U-mode
        mem
    }

    #[test]
    fn svade_missing_a_faults_on_load_and_store() {
        let mut mem = svade_setup(false, false);
        // A clear A bit faults as a page fault (not a silent
        // Svadu set), on loads and on stores, and the PTE is
        // left untouched — no writeback.
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x1000))
        );
        assert_eq!(
            mem.write_u64(0x1000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x1000))
        );
        assert_eq!(mem.inner().read_u64(0x5008), Ok(0x41f));
    }

    #[test]
    fn svade_missing_d_faults_on_store_but_not_load() {
        let mut mem = svade_setup(true, false);
        // A set, D clear: loads work, stores fault.
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(
            mem.write_u64(0x1000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x1000))
        );
        assert_eq!(mem.inner().read_u64(0x5008), Ok(0x41f | 0x40));
    }

    #[test]
    fn svade_store_through_tlb_hit_with_d_clear_faults() {
        let mut mem = svade_setup(true, false);
        // The load walks once and caches the entry (A set,
        // D clear); the store through the hit must still fault
        // — the TLB must not set D in RAM the way Svadu did.
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(mem.translate_stats(), (1, 1));
        assert_eq!(
            mem.write_u64(0x1000, 1),
            Err(Trap::new(TrapKind::StorePageFault, 0x1000))
        );
        assert_eq!(mem.translate_stats(), (2, 1));
        assert_eq!(mem.inner().read_u64(0x5008), Ok(0x41f | 0x40));
    }

    #[test]
    fn svade_a_and_d_set_accesses_succeed() {
        let mut mem = svade_setup(true, true);
        assert_eq!(mem.write_u64(0x1000, 0x1122_3344_5566_7788), Ok(()));
        assert_eq!(mem.read_u64(0x1000), Ok(0x1122_3344_5566_7788));
        // And a store after a load is a plain TLB hit.
        assert_eq!(mem.translate_stats(), (2, 1));
    }

    #[test]
    fn sv39_tlb_flush_on_sfence_vma() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // Distinct values at the two physical pages.
        mem.inner().write_u64(0x1000, 0xaaaa).unwrap();
        mem.inner().write_u64(0x2000, 0xbbbb).unwrap();
        // Load VA 0x1000 -> PA 0x1000 (one walk, entry cached).
        assert_eq!(mem.read_u64(0x1000), Ok(0xaaaa));
        assert_eq!(mem.translate_stats(), (1, 1));
        // Repoint the leaf PTE at PA 0x2000. Without a fence the
        // stale entry still answers (hardware semantics: the guest
        // must fence after a page-table change).
        mem.inner()
            .write_u64(
                0x5008,
                pte(2, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
            )
            .unwrap();
        assert_eq!(mem.read_u64(0x1000), Ok(0xaaaa));
        assert_eq!(mem.translate_stats(), (2, 1));
        // SFENCE.VMA drops the entry; the next load re-walks and
        // sees the new mapping.
        mem.sfence_vma(None, None);
        assert_eq!(mem.read_u64(0x1000), Ok(0xbbbb));
        assert_eq!(mem.translate_stats(), (3, 2));
    }

    #[test]
    fn sv39_tlb_satp_change_misses() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        mem.inner().write_u64(0x1000, 0xaaaa).unwrap();
        mem.inner().write_u64(0x2000, 0xbbbb).unwrap();
        assert_eq!(mem.read_u64(0x1000), Ok(0xaaaa));
        assert_eq!(mem.translate_stats(), (1, 1));
        // A second root table (PPN 9) mapping VA 0x1000 -> PA 0x2000.
        let phys = mem.inner();
        phys.write_u64(0x9000, pte(0xa, PTE_V)).unwrap(); // root2[0] -> L1
        phys.write_u64(0xa000, pte(0xb, PTE_V)).unwrap(); // L1[0] -> L0
        phys.write_u64(
            0xb008,
            pte(2, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
        ) // L0[1] -> PA 0x2000.
        .unwrap();

        // Switch satp: the old entry is tagged with the old root,
        // so the load misses and walks the new tables.
        mem.set_vm_state((8u64 << 60) | 9, 0, false, false);
        assert_eq!(mem.read_u64(0x1000), Ok(0xbbbb));
        assert_eq!(mem.translate_stats(), (2, 2));
        // Switching back finds the right value again (the old
        // entry may or may not still be cached — the value is what
        // matters).
        mem.set_vm_state(sv39_satp(), 0, false, false);
        assert_eq!(mem.read_u64(0x1000), Ok(0xaaaa));
    }

    // ------------------------------------------------------------------
    // Tier 1b: decode cache. VA 0x1000 maps to PA 0x1000 (L0[1],
    // R/W/X/U) in `sv39_setup`; the tests write instruction bytes
    // at PA 0x1000 through the inner bus and fetch them at VA
    // 0x1000. `cached` is the observable: first fetch decodes
    // (cached=false), the second serves from the cache
    // (cached=true).
    // ------------------------------------------------------------------

    #[test]
    fn decode_cache_second_fetch_is_cached() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // addi x1, x0, 1 at PA 0x1000.
        mem.inner().write_u32(0x1000, 0x0010_0093).unwrap();
        let first = mem.fetch_decoded(0x1000).expect("fetch decodes");
        assert!(!first.cached);
        assert_eq!(first.raw, 0x0010_0093);
        assert_eq!(first.len, 4);
        assert!(matches!(
            first.instr,
            crate::decode::Instruction::OpImm {
                funct3: 0,
                funct7: 0,
                rd: 1,
                rs1: 0,
                imm: 1
            }
        ));
        let second = mem.fetch_decoded(0x1000).expect("fetch decodes");
        assert!(second.cached);
        assert_eq!(second.instr, first.instr);
        assert_eq!(second.raw, first.raw);
        assert_eq!(second.len, first.len);
    }

    // Stage 7: GDB watchpoints (Z3/Z4) in the memory path.
    // VA 0x1000 -> PA 0x1000 (R/W/X/U) in `sv39_setup`.
    // ------------------------------------------------------------------

    #[test]
    fn watchpoint_matches_overlap_and_kind() {
        let wp = Watchpoint {
            addr: 0x1000,
            len: 4,
            kind: WatchpointKind::Write,
        };
        assert!(wp.matches(0x1002, 4, WatchpointKind::Write));
        assert!(wp.matches(0x1000, 4, WatchpointKind::Access));
        assert!(!wp.matches(0x1004, 4, WatchpointKind::Write));
        assert!(!wp.matches(0x1000, 4, WatchpointKind::Read));
        assert!(!wp.matches(0x1000, 0, WatchpointKind::Write));
        let zero = Watchpoint {
            addr: 0x1000,
            len: 0,
            kind: WatchpointKind::Access,
        };
        assert!(!zero.matches(0x1000, 4, WatchpointKind::Access));
    }

    #[test]
    fn flat_watchpoint_write_hit_and_read_miss() {
        let mut m = FlatMemory::new(0, 0x10000);
        m.set_watchpoints(&[Watchpoint {
            addr: 0x2000,
            len: 8,
            kind: WatchpointKind::Write,
        }]);
        assert_eq!(m.watch_hit(), None);
        // A read of a write watchpoint does not fire.
        assert_eq!(m.read_u64(0x2000), Ok(0));
        assert_eq!(m.watch_hit(), None);
        // A write inside the range fires, reporting the
        // watchpoint's own address.
        m.write_u32(0x2004, 42).unwrap();
        assert_eq!(
            m.watch_hit(),
            Some(WatchpointHit {
                addr: 0x2000,
                kind: WatchpointKind::Write
            })
        );
        // The first hit latches: a second access does not
        // overwrite it, and re-installing clears it.
        m.write_u32(0x2000, 1).unwrap();
        assert_eq!(
            m.watch_hit(),
            Some(WatchpointHit {
                addr: 0x2000,
                kind: WatchpointKind::Write
            })
        );
        m.clear_watch_hit();
        assert_eq!(m.watch_hit(), None);
        m.set_watchpoints(&[]);
        m.write_u32(0x2000, 1).unwrap();
        assert_eq!(m.watch_hit(), None);
    }

    #[test]
    fn flat_watchpoint_fetch_does_not_fire() {
        let mut m = FlatMemory::new(0, 0x10000);
        m.set_watchpoints(&[Watchpoint {
            addr: 0x1000,
            len: 4,
            kind: WatchpointKind::Read,
        }]);
        // Executing code at a watched address is not a data
        // read: the fetch path must not trip the watchpoint.
        assert!(m.fetch_u32(0x1000).is_ok());
        assert_eq!(m.watch_hit(), None);
        // The same bytes read as data do trip it.
        assert!(m.read_u32(0x1000).is_ok());
        assert!(m.watch_hit().is_some());
    }

    #[test]
    fn flat_watchpoint_suppressed_for_debugger_access() {
        let mut m = FlatMemory::new(0, 0x10000);
        m.set_watchpoints(&[Watchpoint {
            addr: 0x2000,
            len: 4,
            kind: WatchpointKind::Write,
        }]);
        m.set_watchpoints_enabled(false);
        m.write_u32(0x2000, 1).unwrap();
        assert_eq!(m.watch_hit(), None);
        m.set_watchpoints_enabled(true);
        m.write_u32(0x2000, 1).unwrap();
        assert!(m.watch_hit().is_some());
    }

    #[test]
    fn sv39_watchpoint_uses_virtual_address() {
        let mut mem = sv39_setup();
        // U-mode: the mapped pages are U pages, and S-mode
        // without SUM would fault on them.
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // VA 0x4000_0000 maps to PA 0x2000; the watchpoint is
        // on the VA, so a store through the mapping fires it.
        mem.set_watchpoints(&[Watchpoint {
            addr: 0x4000_0000,
            len: 4,
            kind: WatchpointKind::Write,
        }]);
        mem.write_u32(0x4000_0000, 7).unwrap();
        assert_eq!(
            mem.watch_hit(),
            Some(WatchpointHit {
                addr: 0x4000_0000,
                kind: WatchpointKind::Write
            })
        );
        // A faulting access (read-only page VA 0x3000) does
        // not latch a hit.
        mem.set_watchpoints(&[Watchpoint {
            addr: 0x3000,
            len: 4,
            kind: WatchpointKind::Write,
        }]);
        assert!(mem.write_u32(0x3000, 7).is_err());
        assert_eq!(mem.watch_hit(), None);
    }

    #[test]
    fn decode_cache_store_invalidates() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        mem.inner().write_u32(0x1000, 0x0010_0093).unwrap(); // addi x1, x0, 1
        assert!(!mem.fetch_decoded(0x1000).unwrap().cached);
        assert!(mem.fetch_decoded(0x1000).unwrap().cached);
        // Overwrite with addi x2, x0, 2 through the CPU store path.
        mem.write_u32(0x1000, 0x0020_0113).unwrap();
        let after = mem.fetch_decoded(0x1000).expect("fetch decodes");
        assert!(!after.cached);
        assert_eq!(after.raw, 0x0020_0113);
        assert!(matches!(
            after.instr,
            crate::decode::Instruction::OpImm {
                funct3: 0,
                funct7: 0,
                rd: 2,
                rs1: 0,
                imm: 2
            }
        ));
        // And it caches again afterwards.
        assert!(mem.fetch_decoded(0x1000).unwrap().cached);
    }

    #[test]
    fn decode_cache_byte_store_invalidates() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        mem.inner().write_u32(0x1000, 0x0010_0093).unwrap(); // addi x1, x0, 1
        assert!(!mem.fetch_decoded(0x1000).unwrap().cached);
        assert!(mem.fetch_decoded(0x1000).unwrap().cached);
        // A 1-byte store to the low byte changes the opcode field.
        mem.write_u8(0x1000, 0x13).unwrap();
        let after = mem.fetch_decoded(0x1000).expect("fetch decodes");
        assert!(!after.cached);
        assert_eq!(after.raw, 0x0010_0013);
    }

    #[test]
    fn decode_cache_fence_i_flushes() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        mem.inner().write_u32(0x1000, 0x0010_0093).unwrap();
        assert!(!mem.fetch_decoded(0x1000).unwrap().cached);
        assert!(mem.fetch_decoded(0x1000).unwrap().cached);
        mem.fence_i();
        assert!(!mem.fetch_decoded(0x1000).unwrap().cached);
        assert!(mem.fetch_decoded(0x1000).unwrap().cached);
    }

    #[test]
    fn decode_cache_compressed_is_two_bytes() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // c.nop at PA 0x1000.
        mem.inner().write_u16(0x1000, 0x0001).unwrap();
        let first = mem.fetch_decoded(0x1000).expect("fetch decodes");
        assert!(!first.cached);
        assert_eq!(first.len, 2);
        assert_eq!(first.raw, 0x0000_0013); // c.nop expands to addi x0, x0, 0
        assert!(matches!(
            first.instr,
            crate::decode::Instruction::OpImm {
                funct3: 0,
                funct7: 0,
                rd: 0,
                rs1: 0,
                imm: 0
            }
        ));
        assert!(mem.fetch_decoded(0x1000).unwrap().cached);
    }

    #[test]
    fn decode_cache_straddling_instruction() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // A 4-byte instruction starting at the last halfword of
        // the 2 MiB leaf page (VA 0x80000ffe, root[2] -> L1c[0]):
        // first halfword at PA 0xffe, second at PA 0x1000 — the
        // two halves live in different 4 KiB sub-pages of the same
        // superpage, so they translate (and are cached) separately.
        mem.inner().write_u16(0x0ffe, 0x0093).unwrap();
        mem.inner().write_u16(0x1000, 0x0010).unwrap();
        let first = mem.fetch_decoded(0x8000_0ffe).expect("fetch decodes");
        assert!(!first.cached);
        assert_eq!(first.raw, 0x0010_0093);
        assert_eq!(first.len, 4);
        let second = mem.fetch_decoded(0x8000_0ffe).expect("fetch decodes");
        assert!(second.cached);
        assert_eq!(second.raw, 0x0010_0093);
    }

    #[test]
    fn decode_cache_survives_satp_switch() {
        // Keyed by physical address, so a satp change (which the
        // TLB notices via its root-PPN tag) does not stale a decode:
        // the same bytes at the same PA are the same instruction.
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        mem.inner().write_u32(0x1000, 0x0010_0093).unwrap();
        assert!(!mem.fetch_decoded(0x1000).unwrap().cached);
        assert!(mem.fetch_decoded(0x1000).unwrap().cached);
        mem.set_vm_state((8u64 << 60) | 9, 0, false, false);
        mem.set_vm_state(sv39_satp(), 0, false, false);
        assert!(mem.fetch_decoded(0x1000).unwrap().cached);
    }

    // ------------------------------------------------------------------
    // Stage 6: decoded-block table + block chaining.
    // ------------------------------------------------------------------

    #[test]
    fn fetch_block_caches_and_store_invalidates_flat() {
        // addi x1, x1, 1; addi x1, x1, 1; jal x0, 0 (self-loop).
        let mut mem = mem();
        let code = [0x0010_8093u32, 0x0010_8093, 0x0000_006f];
        let mut bytes = Vec::new();
        for w in code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert!(mem.write_bytes(0x1000, &bytes));
        let mut out = [Decoded {
            instr: crate::decode::Instruction::Illegal(0),
            raw: 0,
            len: 2,
            cached: false,
        }; BLOCK_INSTRS];
        // First fetch builds the block: 3 instrs, ends in a
        // control transfer, none cached.
        let info = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        assert_eq!(info.len, 3);
        assert!(info.ends_control);
        assert!(!info.ends_terminator);
        assert!(info.fault.is_none());
        assert!(!out[0].cached);
        assert_eq!(out[0].raw, 0x0010_8093);
        // Second fetch is a block-cache hit: all cached.
        let info2 = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        assert_eq!(info2.len, 3);
        assert!(out[0].cached);
        assert!(out[2].cached);
        // A store overwriting the first instruction invalidates
        // the block: the next fetch rebuilds it from the new
        // bytes (addi x1, x1, 2), not cached.
        assert_eq!(mem.write_u32(0x1000, 0x0020_8093), Ok(()));
        let info3 = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        assert_eq!(info3.len, 3);
        assert!(!out[0].cached);
        assert_eq!(out[0].raw, 0x0020_8093);
        // FENCE.I also drops the block.
        let _ = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        mem.fence_i();
        let _ = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        assert!(!out[0].cached);
    }

    #[test]
    fn fetch_block_caches_and_store_invalidates_sv39() {
        // Same program, through Sv39 translation (VA 0x1000
        // -> PA 0x1000 in sv39_setup): the store goes through
        // the translating path, so its PA-page epoch bump must
        // invalidate the block just as the flat path does.
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        mem.inner().write_u32(0x1000, 0x0010_8093).unwrap();
        mem.inner().write_u32(0x1004, 0x0010_8093).unwrap();
        mem.inner().write_u32(0x1008, 0x0000_006f).unwrap();
        let mut out = [Decoded {
            instr: crate::decode::Instruction::Illegal(0),
            raw: 0,
            len: 2,
            cached: false,
        }; BLOCK_INSTRS];
        let info = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        assert_eq!(info.len, 3);
        assert!(info.ends_control);
        let info2 = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        assert_eq!(info2.len, 3);
        assert!(out[0].cached);
        assert_eq!(mem.write_u32(0x1000, 0x0020_8093), Ok(()));
        let info3 = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        assert_eq!(info3.len, 3);
        assert!(!out[0].cached);
        assert_eq!(out[0].raw, 0x0020_8093);
        // SFENCE.VMA also drops the block (generation bump):
        // remap VA 0x1000 to PA 0x2000 (L0[1] at 0x5008),
        // put different code there (addi x1, x1, 3), fence,
        // and the next fetch must return the NEW code — a
        // stale block would still return 0x0020_8093.
        mem.inner().write_u32(0x2000, 0x0030_8093).unwrap();
        mem.inner().write_u32(0x2004, 0x0030_8093).unwrap();
        mem.inner().write_u32(0x2008, 0x0000_006f).unwrap();
        mem.inner()
            .write_u64(
                0x5008,
                pte(2, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D),
            )
            .unwrap();
        mem.sfence_vma(None, None);
        let info4 = mem.fetch_block(0x1000, &mut out).expect("block fetches");
        assert_eq!(info4.len, 3);
        assert_eq!(out[0].raw, 0x0030_8093);
    }

    // ------------------------------------------------------------------
    // Round 2 (Linux hang, MMU-on): the real kernel's early page
    // tables, exactly as Linux 7.x builds them in setup_vm().
    //
    // The DTB is NOT read through the kernel-image mapping. It is
    // mapped with two 2 MiB PMD leaves in fixmap_pmd, at
    // fix_fdt_va = __fix_to_virt(FIX_FDT), and used as
    // dtb_early_va = fix_fdt_va + (dtb_pa & (PMD_SIZE - 1))
    // (arch/riscv/mm/init.c: create_fdt_early_page_table).
    // For 64-bit Sv39 (see arch/riscv/include/asm/pgtable.h):
    //   MAX_FDT_SIZE = PMD_SIZE, FIX_FDT_SIZE = 4 MiB,
    //   FIX_FDT = 1024, FIXADDR_TOP = PCI_IO_START,
    //   FIXADDR_SIZE = 6 MiB, VMEMMAP_SIZE = 4 GiB
    //   (VA_BITS 39, STRUCT_PAGE_MAX_SHIFT 6).
    // With dtb_pa = 0x87f00000 this gives
    //   fix_fdt_va   = 0xffffffee7ec00000 (vpn2 441, vpn1 502)
    //   dtb_early_va = 0xffffffee7ed00000 (vpn2 441, vpn1 502, vpn0 256)
    // i.e. a DIFFERENT PGD entry (441) from the kernel image (510),
    // reached PGD -> fixmap_pmd -> 2 MiB PMD leaf (PAGE_KERNEL).
    // The repro's phase 2 only ever exercised a 2 MiB leaf under
    // PGD 510, so this test pins the fixmap shape the real kernel
    // actually uses.
    // ------------------------------------------------------------------

    const FIX_FDT_VA: u64 = 0xffff_ffee_7ec0_0000;
    const DTB_EARLY_VA: u64 = 0xffff_ffee_7ed0_0000;
    const DTB_PA: u64 = 0x87f0_0000;
    const RAM_BASE: u64 = 0x8000_0000;

    /// 128 MiB RAM at 0x80000000 holding the kernel's early page
    /// tables (PGD @0x81000000, kernel PMD @0x81001000, fixmap_pmd
    /// @0x81002000, fixmap_pte @0x81003000) and a DTB at 0x87f00000.
    fn kernel_early_tables() -> Sv39Memory<FlatMemory> {
        let mut phys = FlatMemory::new(RAM_BASE, 0x800_0000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        // DTB: magic + bootargs string at the same offset the real
        // DTB uses (bootargs ptr 0x87f000b0).
        assert!(phys.write_bytes(DTB_PA, &[0xd0, 0x0d, 0xfe, 0xed]));
        assert!(phys.write_bytes(DTB_PA + 0xb0, b"console=ttyS0 root=/dev/vda rw\0"));
        // Kernel image marker at the image start.
        assert!(phys.write_bytes(0x8020_0000, &[0x11, 0x22, 0x33, 0x44]));
        // PGD: [510] -> kernel PMD, [441] -> fixmap_pmd (V-only).
        w(&mut phys, 0x8100_0000 + 510 * 8, pte(0x81001, PTE_V));
        w(&mut phys, 0x8100_0000 + 441 * 8, pte(0x81002, PTE_V));
        // Kernel PMD: [0] 2 MiB leaf -> 0x80200000, PAGE_KERNEL_EXEC.
        w(
            &mut phys,
            0x8100_1000,
            pte(0x80200, PTE_V | PTE_R | PTE_W | PTE_X | 0x20 | 0x40 | 0x80),
        );
        // fixmap_pmd: [501] -> fixmap_pte (V-only pointer),
        // [502] 2 MiB leaf -> 0x87e00000, [503] 2 MiB leaf ->
        // 0x88000000, both PAGE_KERNEL (V|R|W|G|A|D).
        w(&mut phys, 0x8100_2000 + 501 * 8, pte(0x81003, PTE_V));
        w(
            &mut phys,
            0x8100_2000 + 502 * 8,
            pte(0x87e00, PTE_V | PTE_R | PTE_W | 0x20 | 0x40 | 0x80),
        );
        w(
            &mut phys,
            0x8100_2000 + 503 * 8,
            pte(0x88000, PTE_V | PTE_R | PTE_W | 0x20 | 0x40 | 0x80),
        );
        Sv39Memory::new(phys)
    }

    #[test]
    fn sv39_kernel_fixmap_dtb_read() {
        let mut mem = kernel_early_tables();
        mem.set_vm_state((8u64 << 60) | (0x81000), 1, false, false); // S-mode
                                                                     // The DTB magic through the fixmap address.
        assert_eq!(mem.read_u8(DTB_EARLY_VA), Ok(0xd0));
        assert_eq!(mem.read_u8(DTB_EARLY_VA + 1), Ok(0x0d));
        assert_eq!(mem.read_u8(DTB_EARLY_VA + 2), Ok(0xfe));
        assert_eq!(mem.read_u8(DTB_EARLY_VA + 3), Ok(0xed));
        // The bootargs string at DTB offset 0xb0, NUL-terminated.
        let mut got = [0u8; 30];
        for (i, b) in got.iter_mut().enumerate() {
            *b = mem.read_u8(DTB_EARLY_VA + 0xb0 + i as u64).unwrap();
        }
        assert_eq!(&got, b"console=ttyS0 root=/dev/vda rw");
        assert_eq!(mem.read_u8(DTB_EARLY_VA + 0xb0 + 30), Ok(0));
        // The fixmap base itself is a different 2 MiB page
        // (0x87e00000, all zero) — the offset math is not aliased.
        assert_eq!(mem.read_u8(FIX_FDT_VA), Ok(0));
        // The kernel image mapping next to it still works (the
        // marker is in the first 2 MiB chunk, PMD[0]).
        assert_eq!(mem.read_u32(0xffff_ffff_8000_0000), Ok(0x4433_2211));
    }

    #[test]
    fn walk_pte_chain_kernel_va() {
        let mut mem = kernel_early_tables();
        mem.set_vm_state((8u64 << 60) | (0x81000), 1, false, false); // S-mode, Sv39
        let walk = mem.walk_pte_chain(0xffff_ffff_8000_0000);
        assert!(!walk.bare);
        assert_eq!(walk.fault, None);
        assert_eq!(walk.pa, Some(0x8020_0000));
        assert_eq!(walk.steps.len(), 2);
        assert_eq!(walk.steps[0].level, 2);
        assert_eq!(walk.steps[0].pte_addr, 0x8100_0000 + 510 * 8);
        assert_eq!(walk.steps[1].level, 1);
        assert_eq!(walk.steps[1].pte_addr, 0x8100_1000);
        // The walk is read-only: it agrees with the translating
        // read and does not fault on a second walk.
        assert_eq!(mem.translate_va(0xffff_ffff_8000_0000), Ok(0x8020_0000));
        assert_eq!(
            mem.walk_pte_chain(0xffff_ffff_8000_0000).pa,
            Some(0x8020_0000)
        );
    }

    #[test]
    fn walk_pte_chain_unmapped_and_bare() {
        let mut mem = kernel_early_tables();
        mem.set_vm_state((8u64 << 60) | (0x81000), 1, false, false);
        // VA whose root entry is empty: no leaf, fault named.
        let walk = mem.walk_pte_chain(0xffff_ffff_0000_0000);
        assert_eq!(walk.pa, None);
        assert!(walk.fault.is_some());
        // Translation off (Bare / M-mode): the VA is physical.
        let mut bare = Sv39Memory::new(FlatMemory::new(0x1000, 0x10000));
        let walk = bare.walk_pte_chain(0x8000_1234);
        assert!(walk.bare);
        assert_eq!(walk.pa, Some(0x8000_1234));
        assert_eq!(walk.steps.len(), 0);
    }

    // Hypervisor two-stage translation (H, Stage 4). The
    // VS-stage tables are `sv39_setup`'s (vsatp Sv39, root
    // PPN 3): VA 0x1000 -> GPA 0x1000, a U page RWXU. The
    // G-stage (hgatp Sv39x4, root PPN 12) maps GPA 0x1000 ->
    // PA 0x2000 and identity-maps the VS-stage table pages
    // (GPA 0x3000/0x4000/0x5000 -> the same PA), so the
    // VS-stage PTE reads translate through it too.
    fn two_stage_setup() -> Sv39Memory<FlatMemory> {
        let mut mem = sv39_setup();
        let w = |m: &mut Sv39Memory<FlatMemory>, addr: u64, v: u64| {
            m.inner().write_u64(addr, v).unwrap();
        };
        // G root @0xc000 (16 KiB, 11-bit top index): [0] -> L1 @0xd000.
        w(&mut mem, 0xc000, pte(13, PTE_V));
        // G L1 @0xd000: [0] -> L0 @0xe000.
        w(&mut mem, 0xd000, pte(14, PTE_V));
        // G L0 @0xe000: [1] data GPA 0x1000 -> PA 0x2000;
        // [3]/[4]/[5] identity-map the VS table pages.
        let leaf = PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D;
        w(&mut mem, 0xe008, pte(2, leaf));
        w(&mut mem, 0xe018, pte(3, leaf));
        w(&mut mem, 0xe020, pte(4, leaf));
        w(&mut mem, 0xe028, pte(5, leaf));
        mem
    }

    fn vs_satp() -> u64 {
        (8u64 << 60) | 3
    }

    fn hgatp_sv39x4() -> u64 {
        (8u64 << 60) | 12
    }

    fn enter_vs(mem: &mut Sv39Memory<FlatMemory>) {
        // VS-mode (S privilege) with the guest's SUM set, so
        // the guest kernel may touch its U pages — the usual
        // guest setup.
        mem.set_vm_state(vs_satp(), 1, true, false);
        mem.set_data_privilege(1);
        mem.set_hypervisor_state(hgatp_sv39x4(), vs_satp(), true, false);
    }

    #[test]
    fn two_stage_translation_vs_plus_g_stage() {
        let mut mem = two_stage_setup();
        enter_vs(&mut mem);
        // VA 0x1000 -> GPA 0x1000 -> PA 0x2000.
        assert_eq!(mem.write_u64(0x1000, 0x1122_3344_5566_7788), Ok(()));
        assert_eq!(mem.inner().read_u64(0x2000), Ok(0x1122_3344_5566_7788));
        assert_eq!(mem.read_u64(0x1000), Ok(0x1122_3344_5566_7788));
        // The identity-mapped GPA is NOT where the data went.
        assert_eq!(mem.inner().read_u64(0x1000), Ok(0));
    }

    #[test]
    fn two_stage_hgatp_bare_is_identity() {
        let mut mem = two_stage_setup();
        // hgatp Bare: no G-stage, VA 0x1000 -> GPA 0x1000 = PA.
        mem.set_vm_state(vs_satp(), 1, true, false);
        mem.set_data_privilege(1);
        mem.set_hypervisor_state(0, vs_satp(), true, false);
        assert_eq!(mem.write_u64(0x1000, 0x42), Ok(()));
        assert_eq!(mem.inner().read_u64(0x1000), Ok(0x42));
    }

    #[test]
    fn two_stage_hs_mode_has_no_g_stage() {
        // Two-stage translation is off when V=0: HS-mode uses
        // satp directly to a host physical address, even with
        // hgatp naming a mode.
        let mut mem = two_stage_setup();
        mem.set_vm_state(sv39_satp(), 1, true, false);
        mem.set_data_privilege(1);
        mem.set_hypervisor_state(hgatp_sv39x4(), vs_satp(), false, false);
        assert_eq!(mem.write_u64(0x1000, 0x42), Ok(()));
        assert_eq!(mem.inner().read_u64(0x1000), Ok(0x42));
        assert_eq!(mem.inner().read_u64(0x2000), Ok(0));
    }

    #[test]
    fn two_stage_first_stage_fault_is_page_fault() {
        let mut mem = two_stage_setup();
        enter_vs(&mut mem);
        // VA 0x0 is unmapped in the VS-stage: a plain page
        // fault with tval = the VA, not a guest-page fault.
        assert_eq!(
            mem.read_u64(0x0),
            Err(Trap::new(TrapKind::LoadPageFault, 0x0))
        );
    }

    #[test]
    fn two_stage_g_stage_fault_is_guest_page_fault() {
        let mut mem = two_stage_setup();
        enter_vs(&mut mem);
        // Break the G-stage mapping for the data page: the
        // VS-stage walk succeeds to GPA 0x1000, then the
        // G-stage faults — a guest-page fault, tval = GPA.
        mem.inner().write_u64(0xe008, 0).unwrap();
        mem.sfence_vma(None, None);
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadGuestPageFault, 0x1000))
        );
        // A store faults the same way, as a store guest-page fault.
        assert_eq!(
            mem.write_u64(0x1000, 1),
            Err(Trap::new(TrapKind::StoreGuestPageFault, 0x1000))
        );
    }

    #[test]
    fn two_stage_g_stage_leaf_needs_u_bit() {
        // At the G-stage the privilege is always taken to be
        // U-mode, so a G-stage leaf without U faults even for
        // a VS-mode (S-level) access.
        let mut mem = two_stage_setup();
        enter_vs(&mut mem);
        let no_u = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D;
        mem.inner().write_u64(0xe008, pte(2, no_u)).unwrap();
        mem.sfence_vma(None, None);
        assert_eq!(
            mem.read_u64(0x1000),
            Err(Trap::new(TrapKind::LoadGuestPageFault, 0x1000))
        );
    }

    #[test]
    fn two_stage_gpa_above_width_is_guest_page_fault() {
        let mut mem = two_stage_setup();
        enter_vs(&mut mem);
        // Map a VA to a GPA above the Sv39x4 41-bit width: the
        // VS-stage leaf for VA 0x2000 points at PPN 0x2000_0000
        // (GPA 0x200_0000_0000, bit 41 set).
        let wide = pte(0x2000_0000, PTE_V | PTE_R | PTE_W | PTE_U | PTE_A | PTE_D);
        mem.inner().write_u64(0x5010, wide).unwrap();
        mem.sfence_vma(None, None);
        assert_eq!(
            mem.read_u64(0x2000),
            Err(Trap::new(TrapKind::LoadGuestPageFault, 0x200_0000_0000))
        );
    }

    #[test]
    fn hfence_flushes_after_g_stage_change() {
        let mut mem = two_stage_setup();
        enter_vs(&mut mem);
        assert_eq!(mem.write_u64(0x1000, 0xaa), Ok(()));
        assert_eq!(mem.inner().read_u64(0x2000), Ok(0xaa));
        // Re-point the G-stage leaf at PA 0x9000 (a free page;
        // write a marker there first via the physical side).
        mem.inner().write_u64(0x9000, 0xbb).unwrap();
        let leaf = PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D;
        mem.inner().write_u64(0xe008, pte(9, leaf)).unwrap();
        // The TLB still serves the old mapping until fenced.
        assert_eq!(mem.read_u64(0x1000), Ok(0xaa));
        mem.sfence_vma(None, None);
        assert_eq!(mem.read_u64(0x1000), Ok(0xbb));
    }

    #[test]
    fn tlb_tags_virt_and_roots() {
        // A TLB entry built in VS-mode must not serve an
        // HS-mode access to the same VA, and vice versa.
        let mut mem = two_stage_setup();
        enter_vs(&mut mem);
        assert_eq!(mem.write_u64(0x1000, 0xaa), Ok(()));
        // Switch to HS-mode (V=0, satp = the same root): the
        // VA now maps to PA 0x1000, not the guest's 0x2000.
        mem.set_vm_state(sv39_satp(), 1, true, false);
        mem.set_data_privilege(1);
        mem.set_hypervisor_state(hgatp_sv39x4(), vs_satp(), false, false);
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(mem.write_u64(0x1000, 0xcc), Ok(()));
        assert_eq!(mem.inner().read_u64(0x1000), Ok(0xcc));
        assert_eq!(mem.inner().read_u64(0x2000), Ok(0xaa));
        // Back to VS-mode: the guest mapping is intact.
        enter_vs(&mut mem);
        assert_eq!(mem.read_u64(0x1000), Ok(0xaa));
    }

    #[test]
    fn sv48x4_g_stage() {
        // hgatp Sv48x4 (mode 9): 50-bit GPAs, 4-level G-stage.
        // vsatp Bare, so the VA is already the GPA.
        let mut phys = FlatMemory::new(0, 0x10000);
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        // G root @0xc000: [0] -> L2 @0xd000; L2 @0xd000: [0] ->
        // L1 @0xe000; L1 @0xe000: [0] -> L0 @0xf000; L0 @0xf000:
        // [1] GPA 0x1000 -> PA 0x2000.
        w(&mut phys, 0xc000, pte(13, PTE_V));
        w(&mut phys, 0xd000, pte(14, PTE_V));
        w(&mut phys, 0xe000, pte(15, PTE_V));
        let leaf = PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D;
        w(&mut phys, 0xf008, pte(2, leaf));
        let mut mem = Sv39Memory::new(phys);
        let hgatp = (9u64 << 60) | 12;
        mem.set_vm_state(0, 1, false, false);
        mem.set_data_privilege(1);
        mem.set_hypervisor_state(hgatp, 0, true, false);
        assert_eq!(mem.write_u64(0x1000, 0x77), Ok(()));
        assert_eq!(mem.inner().read_u64(0x2000), Ok(0x77));
        assert_eq!(mem.read_u64(0x1000), Ok(0x77));
    }

    #[test]
    fn hlvx_needs_execute_permission() {
        // HLVX mode: loads check X instead of R, in both
        // stages. VA 0x4000 is an X-only U page; VA 0x2000
        // is R|W with no X. Run as U so the U pages are
        // accessible without SUM.
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        mem.set_data_privilege(0);
        // Plain loads: X-only faults, R|W reads.
        assert_eq!(
            mem.read_u16(0x4000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x4000))
        );
        assert_eq!(mem.read_u16(0x2000), Ok(0));
        // HLVX mode: X-only reads, R|W faults.
        mem.set_hlvx(true);
        assert_eq!(mem.read_u16(0x4000), Ok(0));
        assert_eq!(
            mem.read_u16(0x2000),
            Err(Trap::new(TrapKind::LoadPageFault, 0x2000))
        );
        mem.set_hlvx(false);
        assert_eq!(mem.read_u16(0x2000), Ok(0));
    }

    // ------------------------------------------------------------------
    // Stage 8: PMP
    // ------------------------------------------------------------------

    /// One `pmpcfg` byte: L, A (mode), R/W/X.
    fn pmp_cfg(locked: bool, mode: u8, rwx: u8) -> u8 {
        ((locked as u8) << 7) | (mode << 3) | rwx
    }

    /// A PMP table from (cfg, addr) pairs for entries 0..n;
    /// the rest are OFF.
    fn pmp_table(pairs: &[(u8, u64)]) -> [PmpEntry; PMP_ENTRIES] {
        let mut entries = [PmpEntry::OFF; PMP_ENTRIES];
        for (i, &(cfg, addr)) in pairs.iter().enumerate() {
            entries[i] = PmpEntry { cfg, addr };
        }
        entries
    }

    /// Bare (satp=0) translating memory over 64 KiB of RAM at 0.
    fn pmp_mem() -> Sv39Memory<FlatMemory> {
        Sv39Memory::new(FlatMemory::new(0, 0x10000))
    }

    #[test]
    fn pmp_matching_tor_napot_na4() {
        // TOR [0x2000, 0x3000): entry 0 holds the lower bound,
        // entry 1 (TOR) the upper bound.
        let entries = pmp_table(&[
            (pmp_cfg(false, 0, 0), 0x800),   // entry 0: OFF, addr 0x2000
            (pmp_cfg(false, 1, 0x7), 0xc00), // entry 1: TOR to 0x3000
        ]);
        assert_eq!(pmp_match_range(&entries, 0x1fff), None);
        assert_eq!(pmp_match_range(&entries, 0x2000), Some((0x2000, 0x3000)));
        assert_eq!(pmp_match_range(&entries, 0x2fff), Some((0x2000, 0x3000)));
        assert_eq!(pmp_match_range(&entries, 0x3000), None);
        // NAPOT 4 KiB at 0x4000: pmpaddr = (0x4000>>2) | 0x1ff.
        let entries = pmp_table(&[(pmp_cfg(false, 3, 0x7), 0x11ff)]);
        assert_eq!(pmp_match_range(&entries, 0x4000), Some((0x4000, 0x5000)));
        assert_eq!(pmp_match_range(&entries, 0x4fff), Some((0x4000, 0x5000)));
        assert_eq!(pmp_match_range(&entries, 0x5000), None);
        // NA4 at 0x6000: exactly one 4-byte word.
        let entries = pmp_table(&[(pmp_cfg(false, 2, 0x7), 0x1800)]);
        assert_eq!(pmp_match_range(&entries, 0x6000), Some((0x6000, 0x6004)));
        assert_eq!(pmp_match_range(&entries, 0x6004), None);
        // OFF never matches.
        let entries = pmp_table(&[(pmp_cfg(false, 0, 0x7), 0x1000)]);
        assert_eq!(pmp_match_range(&entries, 0x4000), None);
    }

    #[test]
    fn pmp_no_match_denies_s_u_allows_m() {
        // All entries OFF: S/U accesses fault, M-mode passes.
        let mut mem = pmp_mem();
        mem.set_vm_state(0, 1, false, false); // Bare, S-mode
        mem.set_pmp(&pmp_table(&[]), 0);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        assert_eq!(
            mem.write_u8(0x1000, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x1000))
        );
        assert_eq!(
            mem.fetch_u16(0x1000),
            Err(Trap::new(TrapKind::InstructionAccessFault, 0x1000))
        );
        // U-mode is denied the same way.
        mem.set_vm_state(0, 0, false, false);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        // M-mode bypasses the (empty) PMP entirely.
        mem.set_vm_state(0, 3, false, false);
        assert_eq!(mem.read_u8(0x1000), Ok(0));
        assert_eq!(mem.write_u8(0x1000, 0x42), Ok(()));
        assert_eq!(mem.read_u8(0x1000), Ok(0x42));
    }

    #[test]
    fn pmp_firmware_grant_allows_s() {
        // The firmware grant: one unlocked NAPOT RWX entry over
        // the whole address space.
        let mut mem = pmp_mem();
        let grant = pmp_table(&[(pmp_cfg(false, 3, 0x7), crate::csr::PMPADDR_MASK)]);
        mem.set_pmp(&grant, 0);
        mem.set_vm_state(0, 1, false, false); // Bare, S-mode
        assert_eq!(mem.read_u8(0x1000), Ok(0));
        assert_eq!(mem.write_u8(0x1000, 0x42), Ok(()));
        assert_eq!(mem.fetch_u16(0x1000), Ok(0x42));
    }

    #[test]
    fn pmp_permissions_and_lowest_match_wins() {
        // Entry 0: NAPOT 4 KiB at 0x2000, read-only.
        let mut mem = pmp_mem();
        mem.set_pmp(&pmp_table(&[(pmp_cfg(false, 3, 0x1), 0x9ff)]), 0);
        mem.set_vm_state(0, 1, false, false); // Bare, S-mode
        assert_eq!(mem.read_u8(0x2000), Ok(0));
        assert_eq!(
            mem.write_u8(0x2000, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x2000))
        );
        assert_eq!(
            mem.fetch_u16(0x2000),
            Err(Trap::new(TrapKind::InstructionAccessFault, 0x2000))
        );
        // A wider RWX entry at index 1 does NOT override the
        // read-only entry at index 0: lowest match wins.
        mem.set_pmp(
            &pmp_table(&[
                (pmp_cfg(false, 3, 0x1), 0x9ff),
                (pmp_cfg(false, 3, 0x7), 0x9ff),
            ]),
            0,
        );
        assert_eq!(
            mem.write_u8(0x2000, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x2000))
        );
        // Reversed: RWX at index 0 wins over R-only at index 1.
        mem.set_pmp(
            &pmp_table(&[
                (pmp_cfg(false, 3, 0x7), 0x9ff),
                (pmp_cfg(false, 3, 0x1), 0x9ff),
            ]),
            0,
        );
        assert_eq!(mem.write_u8(0x2000, 1), Ok(()));
        // Locked entry, read-only: M-mode is denied too.
        mem.set_pmp(&pmp_table(&[(pmp_cfg(true, 3, 0x1), 0x9ff)]), 0);
        mem.set_vm_state(0, 3, false, false); // M-mode
        assert_eq!(mem.read_u8(0x2000), Ok(1));
        assert_eq!(
            mem.write_u8(0x2000, 2),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x2000))
        );
        // Same entry unlocked: M-mode bypasses it.
        mem.set_pmp(&pmp_table(&[(pmp_cfg(false, 3, 0x1), 0x9ff)]), 0);
        assert_eq!(mem.write_u8(0x2000, 2), Ok(()));
    }

    #[test]
    fn pmp_straddling_access_faults() {
        // Entry 0: NA4 RW at 0x6000 — exactly 4 bytes. An
        // 8-byte load starting there touches denied bytes.
        let mut mem = pmp_mem();
        mem.set_pmp(&pmp_table(&[(pmp_cfg(false, 2, 0x3), 0x1800)]), 0);
        mem.set_vm_state(0, 1, false, false); // Bare, S-mode
        assert_eq!(mem.read_u32(0x6000), Ok(0));
        assert_eq!(
            mem.read_u64(0x6000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x6000))
        );
        assert_eq!(
            mem.write_u64(0x6000, 0),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x6000))
        );
    }

    #[test]
    fn pmp_change_flushes_tlb() {
        // Translated S-mode load, cached in the TLB; then a
        // PMP change denies the page. No SFENCE is issued —
        // the PMP change itself must flush the TLB.
        let mut mem = sv39_setup();
        // U-mode: sv39_setup's page is a U page, so S-mode
        // without SUM would page-fault before PMP is reached.
        mem.set_vm_state(sv39_satp(), 0, false, false);
        assert_eq!(mem.read_u8(0x1000), Ok(0));
        // Deny everything for S/U: NAPOT, no permissions.
        mem.set_pmp(
            &pmp_table(&[(pmp_cfg(false, 3, 0x0), crate::csr::PMPADDR_MASK)]),
            0,
        );
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        assert_eq!(
            mem.fetch_u16(0x1000),
            Err(Trap::new(TrapKind::InstructionAccessFault, 0x1000))
        );
    }

    #[test]
    fn pmp_disabled_bypasses_for_gdb() {
        // The GDB bypass: with enforcement off, a deny-all
        // PMP config does not fault the debugger's access.
        let mut mem = pmp_mem();
        mem.set_pmp(
            &pmp_table(&[(pmp_cfg(false, 3, 0x0), crate::csr::PMPADDR_MASK)]),
            0,
        );
        mem.set_vm_state(0, 1, false, false); // Bare, S-mode
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        mem.set_pmp_enabled(false);
        assert_eq!(mem.read_u8(0x1000), Ok(0));
        mem.set_pmp_enabled(true);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
    }

    #[test]
    fn pmp_entries_from_csrs_roundtrip() {
        // The CPU's push path: pmpcfg0/pmpcfg2 + pmpaddr0-15
        // become the bus's entry table, in order.
        let mut csrs = crate::csr::CsrFile::new();
        csrs.write(crate::csr::CSR_PMPCFG0, 0x1f);
        csrs.write(crate::csr::CSR_PMPCFG2, 0x19);
        csrs.write(crate::csr::CSR_PMPADDR0, 0x1234);
        csrs.write(crate::csr::CSR_PMPADDR0 + 8, 0x5678);
        let entries = pmp_entries_from_csrs(&csrs);
        assert_eq!(
            entries[0],
            PmpEntry {
                cfg: 0x1f,
                addr: 0x1234
            }
        );
        assert_eq!(entries[1], PmpEntry::OFF);
        assert_eq!(
            entries[8],
            PmpEntry {
                cfg: 0x19,
                addr: 0x5678
            }
        );
        assert_eq!(entries[15], PmpEntry::OFF);
    }

    /// Grant-all PMP table (the firmware grant shape): one
    /// unlocked NAPOT RWX entry over the whole address space.
    fn pmp_grant_all() -> [PmpEntry; PMP_ENTRIES] {
        pmp_table(&[(pmp_cfg(false, 3, 0x7), crate::csr::PMPADDR_MASK)])
    }

    /// TOR-deny `[lo, hi)` at entries 0-1 (entry 0 OFF holds
    /// the lower bound), then grant everything else at
    /// entry 2 — so a fault can only come from the denied
    /// range itself.
    fn pmp_deny_range(lo: u64, hi: u64, rwx: u8) -> [PmpEntry; PMP_ENTRIES] {
        pmp_table(&[
            (pmp_cfg(false, 0, 0), lo >> 2),
            (pmp_cfg(false, 1, rwx), hi >> 2),
            (pmp_cfg(false, 3, 0x7), crate::csr::PMPADDR_MASK),
        ])
    }

    #[test]
    fn pmp_walk_pte_reads_are_checked() {
        // Privileged spec §3.7 + §4.3.2: page-table accesses
        // are PMP-checked at effective privilege S, and a
        // denial raises an access exception corresponding to
        // the original access type, tval = the VA.
        // sv39_setup: VA 0x1000 -> PA 0x1000 (RWXU); tables
        // at PA 0x3000/0x4000/0x5000.
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false); // U-mode
                                                        // Baseline: grant-all, the walk and the access pass.
        mem.set_pmp(&pmp_grant_all(), 0);
        assert_eq!(mem.read_u8(0x1000), Ok(0));
        // Deny only the page-table pages; the data page stays
        // granted, so the fault must come from the walk.
        mem.set_pmp(&pmp_deny_range(0x3000, 0x6000, 0), 0);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        assert_eq!(
            mem.write_u8(0x1000, 1),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x1000))
        );
        assert_eq!(
            mem.fetch_u16(0x1000),
            Err(Trap::new(TrapKind::InstructionAccessFault, 0x1000))
        );
        // The PTE check is a load check: tables readable (R)
        // pass the walk; tables write-only (W, no R) do not,
        // even though the data page is fully granted.
        mem.set_pmp(&pmp_deny_range(0x3000, 0x6000, 0x1), 0);
        assert_eq!(mem.read_u8(0x1000), Ok(0));
        mem.set_pmp(&pmp_deny_range(0x3000, 0x6000, 0x2), 0);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        // Deny only the data page: tables walk fine, the
        // final-PA check faults — same trap, other cause.
        mem.set_pmp(&pmp_deny_range(0x1000, 0x2000, 0), 0);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        // MPRV shape: M-mode hart, data privilege S — the
        // walk runs and its PTE reads are checked the same.
        mem.set_vm_state(sv39_satp(), 3, true, false);
        mem.set_data_privilege(1);
        mem.set_pmp(&pmp_deny_range(0x3000, 0x6000, 0), 0);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        mem.set_pmp(&pmp_grant_all(), 0);
        assert_eq!(mem.read_u8(0x1000), Ok(0));
    }

    #[test]
    fn pmp_walk_pte_reads_checked_two_stage() {
        // Two-stage: G-stage PTE reads and the host-PA read
        // of a VS-stage PTE are PMP-checked too.
        // two_stage_setup: VA 0x1000 -> GPA 0x1000 -> PA
        // 0x2000; VS tables at GPA/PA 0x3000-0x5000; G tables
        // at PA 0xc000-0xe000.
        let mut mem = two_stage_setup();
        enter_vs(&mut mem);
        mem.set_pmp(&pmp_grant_all(), 0);
        assert_eq!(mem.read_u8(0x1000), Ok(0));
        // Deny the G-stage table pages: the VS PTE read's
        // G-stage translation faults on its own PTE read.
        // PMP failure is a physical access failure, not a
        // G-stage translation failure, so it is an access
        // fault with tval = VA (like a physical PTE-read
        // failure), not a guest-page fault.
        mem.set_pmp(&pmp_deny_range(0xc000, 0xf000, 0), 0);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        // Deny the VS table host pages: G-stage translation
        // of the PTE GPA succeeds, the PTE read itself is
        // PMP-denied.
        mem.set_pmp(&pmp_deny_range(0x3000, 0x6000, 0), 0);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        // Deny only the data PA.
        mem.set_pmp(&pmp_deny_range(0x2000, 0x3000, 0), 0);
        assert_eq!(
            mem.read_u8(0x1000),
            Err(Trap::new(TrapKind::LoadAccessFault, 0x1000))
        );
        // Grant-all again: everything passes.
        mem.set_pmp(&pmp_grant_all(), 0);
        assert_eq!(mem.read_u8(0x1000), Ok(0));
    }

    #[test]
    fn smepmp_mml_permission_table() {
        // The Smepmp truth table, every LRWX encoding, for
        // M-mode and S/U-mode. Entry: NAPOT 4 KiB at 0x2000.
        // Expected (M, S/U) permission masks, R=1/W=2/X=4,
        // transcribed from the spec table independently of
        // PMP_MML_TABLE's layout.
        let expected: [(u8, u8); 16] = [
            (0, 0), // 0000 inaccessible
            (0, 4), // 0001 S/U execute-only
            (3, 1), // 0010 shared data M RW, S/U R
            (3, 3), // 0011 shared data M RW, S/U RW
            (0, 1), // 0100 S/U read-only
            (0, 5), // 0101 S/U read/execute
            (0, 3), // 0110 S/U read/write
            (0, 7), // 0111 S/U read/write/execute
            (0, 0), // 1000 locked inaccessible
            (4, 0), // 1001 locked execute-only
            (4, 4), // 1010 locked shared code X/X
            (5, 4), // 1011 locked shared code M RX, S/U X
            (1, 0), // 1100 locked read-only
            (5, 0), // 1101 locked read/execute
            (3, 0), // 1110 locked read/write
            (1, 1), // 1111 locked shared data R/R
        ];
        for (lrw, &(m_perms, su_perms)) in expected.iter().enumerate() {
            let lrw = lrw as u8;
            let byte = (((lrw >> 3) & 1) << 7)
                | (3 << 3)
                | ((lrw & 1) << 2)
                | (((lrw >> 1) & 1) << 1)
                | ((lrw >> 2) & 1);
            let entries = pmp_table(&[(byte, 0x9ff)]);
            for (eff, perms) in [(3u64, m_perms), (1, su_perms), (0, su_perms)] {
                for (kind, bit) in [
                    (AccessKind::Load, 1u8),
                    (AccessKind::Store, 2),
                    (AccessKind::Fetch, 4),
                ] {
                    assert_eq!(
                        pmp_permits(&entries, crate::csr::MSECCFG_MML, 0x2000, kind, eff),
                        perms & bit != 0,
                        "LRWX {lrw:04b} eff {eff} kind {kind:?}"
                    );
                }
            }
        }
        // The firmware grant shape under MML: unlocked RWX
        // (LRWX=0111) becomes S/U-only — M-mode is denied,
        // which is why firmware reconfigures PMP when it
        // sets MML. (Our handoff leaves mseccfg=0.)
        let grant = pmp_grant_all();
        assert!(pmp_permits(
            &grant,
            crate::csr::MSECCFG_MML,
            0x1000,
            AccessKind::Load,
            1
        ));
        assert!(!pmp_permits(
            &grant,
            crate::csr::MSECCFG_MML,
            0x1000,
            AccessKind::Load,
            3
        ));
    }

    #[test]
    fn smepmp_no_match_defaults() {
        // No matching entry: S/U always denied. M-mode:
        // legacy allows; MMWP denies everything; MML alone
        // denies fetch only (rule 4c).
        let entries = pmp_table(&[]);
        for eff in [0u64, 1] {
            for mseccfg in [
                0,
                crate::csr::MSECCFG_MML,
                crate::csr::MSECCFG_MMWP,
                crate::csr::MSECCFG_MML | crate::csr::MSECCFG_MMWP,
            ] {
                assert!(!pmp_permits(
                    &entries,
                    mseccfg,
                    0x1000,
                    AccessKind::Load,
                    eff
                ));
                assert!(!pmp_permits(
                    &entries,
                    mseccfg,
                    0x1000,
                    AccessKind::Fetch,
                    eff
                ));
            }
        }
        // M-mode, legacy: all allowed.
        for kind in [AccessKind::Load, AccessKind::Store, AccessKind::Fetch] {
            assert!(pmp_permits(&entries, 0, 0x1000, kind, 3));
        }
        // M-mode, MMWP: all denied.
        for kind in [AccessKind::Load, AccessKind::Store, AccessKind::Fetch] {
            assert!(!pmp_permits(
                &entries,
                crate::csr::MSECCFG_MMWP,
                0x1000,
                kind,
                3
            ));
        }
        // M-mode, MML only: data allowed, fetch denied.
        assert!(pmp_permits(
            &entries,
            crate::csr::MSECCFG_MML,
            0x1000,
            AccessKind::Load,
            3
        ));
        assert!(pmp_permits(
            &entries,
            crate::csr::MSECCFG_MML,
            0x1000,
            AccessKind::Store,
            3
        ));
        assert!(!pmp_permits(
            &entries,
            crate::csr::MSECCFG_MML,
            0x1000,
            AccessKind::Fetch,
            3
        ));
        // MMWP does not change matching-entry verdicts: an
        // unlocked RWX entry still bypasses M under legacy
        // rules, and a locked read-only entry still denies
        // M writes.
        let grant = pmp_grant_all();
        assert!(pmp_permits(
            &grant,
            crate::csr::MSECCFG_MMWP,
            0x1000,
            AccessKind::Store,
            3
        ));
        let locked_ro = pmp_table(&[(pmp_cfg(true, 3, 0x1), 0x9ff)]);
        assert!(!pmp_permits(
            &locked_ro,
            crate::csr::MSECCFG_MMWP,
            0x2000,
            AccessKind::Store,
            3
        ));
    }

    #[test]
    fn smepmp_mseccfg_change_flushes_tlb() {
        // A cached translation must not survive an mseccfg
        // change that flips its PMP verdict. Locked RWX over
        // everything: legacy rules let S/U write; under MML
        // LRWX=1111 is shared read-only, so the store must
        // fault with no SFENCE issued.
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false); // U-mode
        let locked_rwx = pmp_table(&[(pmp_cfg(true, 3, 0x7), crate::csr::PMPADDR_MASK)]);
        mem.set_pmp(&locked_rwx, 0);
        assert_eq!(mem.write_u8(0x1000, 0x42), Ok(()));
        mem.set_pmp(&locked_rwx, crate::csr::MSECCFG_MML);
        assert_eq!(mem.read_u8(0x1000), Ok(0x42));
        assert_eq!(
            mem.write_u8(0x1000, 0x43),
            Err(Trap::new(TrapKind::StoreAccessFault, 0x1000))
        );
    }
}
