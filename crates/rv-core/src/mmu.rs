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
    /// `size` is 4 (W, 32-bit with sign extension) or 8 (D). Default:
    /// plain read + compute + write — a private bus has one hart, so
    /// nothing can interleave. A shared bus must hold its atomicity
    /// lock across the whole operation.
    fn amo(&mut self, addr: u64, size: u64, op: AmoOp, operand: u64) -> Result<u64, Trap> {
        let (old, new_val) = if size == 4 {
            let old32 = self.read_u32(addr)?;
            let n32 = amo_apply32(op, old32, operand as u32);
            (crate::decode::sext32(old32), n32 as u64)
        } else {
            let old = self.read_u64(addr)?;
            (old, amo_apply64(op, old, operand))
        };
        if size == 4 {
            self.write_u32(addr, new_val as u32)?;
        } else {
            self.write_u64(addr, new_val)?;
        }
        Ok(old)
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
}

impl FlatMemory {
    /// Create a region of `size` bytes at `base`, mapped RWX throughout.
    pub fn new(base: u64, size: usize) -> Self {
        let pages = size.div_ceil(PAGE_SIZE as usize);
        Self {
            base,
            data: vec![0; size],
            perms: vec![Perms::RWX; pages],
        }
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
    pub fn write_bytes(&mut self, addr: u64, data: &[u8]) -> bool {
        let Some(off) = self.offset(addr, data.len() as u64) else {
            return false;
        };
        self.data[off..off + data.len()].copy_from_slice(data);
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
        Ok(())
    }
}

impl MemoryBus for FlatMemory {
    fn read_u8(&mut self, addr: u64) -> Result<u8, Trap> {
        Ok(self.load::<1>(addr)?[0])
    }

    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        Ok(u16::from_le_bytes(self.load::<2>(addr)?))
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        Ok(u32::from_le_bytes(self.load::<4>(addr)?))
    }

    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap> {
        Ok(u64::from_le_bytes(self.load::<8>(addr)?))
    }

    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap> {
        self.store::<1>(addr, [value])
    }

    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap> {
        self.store::<2>(addr, value.to_le_bytes())
    }

    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap> {
        self.store::<4>(addr, value.to_le_bytes())
    }

    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap> {
        self.store::<8>(addr, value.to_le_bytes())
    }

    /// A fetch is not a load: an unmapped or misaligned fetch faults
    /// as an instruction access / instruction address-misaligned trap,
    /// not a load trap. (The CPU used to do this mapping itself and
    /// discarded the bus trap; now the bus reports the right kind and
    /// the CPU propagates it, so an Sv39 fetch page fault survives.)
    /// Permission is still the read permission — a fetch does not
    /// demand the exec bit here (unchanged from Round 1: code pages
    /// are mapped R+X by the loader, and user-mode behaviour is
    /// identical).
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.read_u16(addr).map_err(|t| match t.kind {
            TrapKind::LoadAccessFault => Trap::new(TrapKind::InstructionAccessFault, t.tval),
            TrapKind::LoadAddressMisaligned => {
                Trap::new(TrapKind::InstructionAddressMisaligned, t.tval)
            }
            _ => t,
        })
    }

    fn fetch_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.read_u32(addr).map_err(|t| match t.kind {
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
        true
    }
}

/// What an access is for: selects the fault kind and the permission
/// checks in the Sv39 walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AccessKind {
    Load,
    Store,
    Fetch,
}

impl AccessKind {
    /// The page-fault kind for this access.
    fn page_fault(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadPageFault,
            AccessKind::Store => TrapKind::StorePageFault,
            AccessKind::Fetch => TrapKind::InstructionPageFault,
        }
    }

    /// The access-fault kind for this access (a PTE read that faults,
    /// or a physical access that faults after translation).
    fn access_fault(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadAccessFault,
            AccessKind::Store => TrapKind::StoreAccessFault,
            AccessKind::Fetch => TrapKind::InstructionAccessFault,
        }
    }

    /// The address-misaligned kind for this access.
    fn misaligned(self) -> TrapKind {
        match self {
            AccessKind::Load => TrapKind::LoadAddressMisaligned,
            AccessKind::Store => TrapKind::StoreAddressMisaligned,
            AccessKind::Fetch => TrapKind::InstructionAddressMisaligned,
        }
    }
}

/// One cached translation: a virtual page (4 KiB, 2 MiB, or
/// 1 GiB) mapped to a physical page, under one root page table.
///
/// The tag is (`root_ppn`, `va_base`, `page_size`): a `satp`
/// switch to a different root simply misses, so no flush is
/// needed on a CSR write — only SFENCE.VMA flushes (which the
/// guest must issue after any page-table change, exactly as on
/// real hardware). Permissions are NOT cached as a verdict: the
/// leaf PTE's R/W/X/U bits are stored and re-checked per access
/// kind on every hit, so a load-created entry still faults a
/// fetch from a no-X page. The full leaf PTE and its address
/// are kept so a store hit can set the D bit in RAM (the kernel
/// uses D to know the page is dirty).
#[derive(Clone, Copy)]
struct TlbEntry {
    valid: bool,
    /// Root page-table PPN (satp PPN) this entry was walked under.
    root_ppn: u64,
    /// Page-aligned virtual base.
    va_base: u64,
    /// Page-aligned physical base.
    pa_base: u64,
    /// Page size in bytes: 4096, 2 MiB, or 1 GiB.
    page_size: u64,
    /// Leaf PTE permission bits (R=2, W=4, X=8, U=16).
    flags: u64,
    /// Full leaf PTE value as read (A/D included after writeback).
    pte: u64,
    /// Physical address of the leaf PTE.
    pte_addr: u64,
    /// Whether the D bit is already set in the leaf PTE in RAM.
    dirty: bool,
}

impl TlbEntry {
    const INVALID: Self = Self {
        valid: false,
        root_ppn: 0,
        va_base: 0,
        pa_base: 0,
        page_size: 0,
        flags: 0,
        pte: 0,
        pte_addr: 0,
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

/// Sv39 translation over a physical bus.
///
/// `Sv39Memory<B>` wraps a physical [`MemoryBus`] and translates
/// every access through the 3-level page tables named by `satp`
/// (mode 8 = Sv39; mode 0 = Bare passthrough). The translation state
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
/// and additions below):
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
/// * A/D bits are set in the PTE on access (A on any access, D on
///   stores) and written back through the bus; a missing A bit never
///   faults (as in the proven core).
/// * A faulting PTE read, or a physical access that faults after
///   translation, becomes an access fault with `tval` = the faulting
///   virtual address; a bad PTE or permission becomes a page fault
///   with `tval` = the VA. Non-canonical VAs (bits [63:39] != bit 38)
///   fault as page faults.
pub struct Sv39Memory<B: MemoryBus> {
    inner: B,
    satp: u64,
    /// WARL privilege encoding: 0 = U, 1 = S, 3 = M.
    privilege: u64,
    sum: bool,
    mxr: bool,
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
    /// Profiling counters (see `translate_stats`): every
    /// `translate()` call, and how many of them actually walked
    /// the page tables (a TLB hit counts in `translate_calls`
    /// but not in `translate_walks`).
    pub translate_calls: u64,
    pub translate_walks: u64,
}

/// One level of a page-table walk, for GDB diagnostics: the
/// level (2 = root, 0 = leaf level), the physical address the
/// PTE was read from, the PTE value, and the VPN index used at
/// that level.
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
            privilege: 3,
            sum: false,
            mxr: false,
            tlb: [TlbEntry::INVALID; TLB_SIZE],
            // Built on the heap via Vec (not `Box::new([..; N])`,
            // whose array literal is a stack temporary in debug
            // builds — the very overflow this Box exists to avoid).
            dcache: vec![DecodeEntry::INVALID; DCACHE_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("dcache is DCACHE_SIZE entries"),
            translate_calls: 0,
            translate_walks: 0,
        }
    }

    /// Profiling counters: (translate calls, full page-table
    /// walks). The gap between them is the TLB hit count.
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
        let satp = self.satp;
        if !self.vm_enabled() {
            return PteWalk {
                va,
                satp,
                bare: true,
                steps: Vec::new(),
                pa: Some(va),
                fault: None,
            };
        }
        if crate::decode::sext(va, 39) != va {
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
        let vpn = [(va >> 12) & 0x1ff, (va >> 21) & 0x1ff, (va >> 30) & 0x1ff];
        let mut steps = Vec::new();
        let mut level = 2i32;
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
            if r || x {
                let ppn_leaf = (pte >> 10) & 0x00ff_ffff_ffff;
                let (pa, _size) = match level {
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

    /// Root page-table PPN (satp bits [43:0]).
    fn root_ppn(&self) -> u64 {
        self.satp & 0x0000_00ff_ffff_ffff
    }

    /// Direct-mapped slot for a 4 KiB VPN under the current root.
    /// XOR-ing in the root PPN keeps two address spaces that map
    /// the same VPN from colliding on the same slot.
    fn tlb_index(&self, va: u64) -> usize {
        (((va >> 12) ^ self.root_ppn()) as usize) & (TLB_SIZE - 1)
    }

    /// Permission check for a leaf PTE's flag bits, shared by the
    /// walk and the TLB hit path. Returns the page fault (with
    /// `tval` = va) on violation.
    fn check_perms(
        &self,
        kind: AccessKind,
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
                if self.privilege == 1 && u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if self.privilege == 0 && !u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
            }
            AccessKind::Load => {
                // MXR allows loads from X-only pages.
                if !r && !(x && self.mxr) {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if self.privilege == 0 && !u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if self.privilege == 1 && u && !self.sum {
                    return Err(Trap::new(kind.page_fault(), va));
                }
            }
            AccessKind::Store => {
                if !w {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if self.privilege == 0 && !u {
                    return Err(Trap::new(kind.page_fault(), va));
                }
                if self.privilege == 1 && u && !self.sum {
                    return Err(Trap::new(kind.page_fault(), va));
                }
            }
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
        if !e.valid || e.root_ppn != self.root_ppn() {
            return Ok(None);
        }
        if va < e.va_base || va >= e.va_base + e.page_size {
            return Ok(None);
        }
        let r = e.flags & 2 != 0;
        let w = e.flags & 4 != 0;
        let x = e.flags & 8 != 0;
        let u = e.flags & 16 != 0;
        self.check_perms(kind, r, w, x, u, va)?;
        // A store through an entry whose PTE has no D bit yet
        // must set it in RAM (the kernel uses D to know the page
        // is dirty). The entry was created by a load/fetch, which
        // sets A only.
        if kind == AccessKind::Store && !e.dirty {
            let new_pte = e.pte | 0x80;
            if !self.inner.write_ram(e.pte_addr, &new_pte.to_le_bytes()) {
                let _ = self.inner.write_u64(e.pte_addr, new_pte);
            }
            self.tlb[idx].pte = new_pte;
            self.tlb[idx].dirty = true;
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
        pte: u64,
        pte_addr: u64,
    ) {
        let idx = self.tlb_index(va);
        let mask = !(page_size - 1);
        self.tlb[idx] = TlbEntry {
            valid: true,
            root_ppn: self.root_ppn(),
            va_base: va & mask,
            pa_base: pa & mask,
            page_size,
            flags,
            pte,
            pte_addr,
            dirty: pte & 0x80 != 0,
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
            Some(Decoded { instr: e.instr, raw: e.raw, len: e.len as u64, cached: true })
        } else {
            None
        }
    }

    /// Cache a decoded instruction under its first halfword's
    /// physical address.
    fn dcache_insert(&mut self, pa: u64, instr: crate::decode::Instruction, raw: u32, len: u64) {
        let idx = ((pa >> 1) as usize) & (DCACHE_SIZE - 1);
        self.dcache[idx] = DecodeEntry { valid: true, pa, instr, raw, len: len as u8 };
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
    }

    /// The wrapped physical bus.
    pub fn inner(&mut self) -> &mut B {
        &mut self.inner
    }

    /// Unwrap, returning the physical bus.
    pub fn into_inner(self) -> B {
        self.inner
    }

    fn vm_enabled(&self) -> bool {
        self.privilege != 3 && (self.satp >> 60) & 0xf == 8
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
    fn read_pte(&mut self, addr: u64) -> Result<u64, Trap> {
        let mut buf = [0u8; 8];
        if self.inner.read_ram(addr, &mut buf) {
            return Ok(u64::from_le_bytes(buf));
        }
        self.inner.read_u64(addr)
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
    /// a miss walks the 3-level page tables and caches the leaf.
    fn translate(&mut self, va: u64, kind: AccessKind) -> Result<u64, Trap> {
        self.translate_calls += 1;
        if !self.vm_enabled() {
            return Ok(va);
        }
        if let Some(pa) = self.tlb_lookup(va, kind)? {
            return Ok(pa);
        }
        self.translate_walks += 1;
        // Sv39 canonical-address check: bits [63:39] must equal bit 38.
        if crate::decode::sext(va, 39) != va {
            return Err(Trap::new(kind.page_fault(), va));
        }
        // Sv39: 3 levels, 9 bits each, 4 KiB pages.
        let ppn = self.satp & 0x0000_00ff_ffff_ffff;
        let mut pte_addr = ppn * 4096;
        let vpn = [(va >> 12) & 0x1ff, (va >> 21) & 0x1ff, (va >> 30) & 0x1ff];
        let mut level = 2i32;
        loop {
            let pte = match self.read_pte(pte_addr + vpn[level as usize] * 8) {
                Ok(p) => p,
                Err(_) => return Err(Trap::new(kind.access_fault(), va)),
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
            if r || x {
                // Leaf PTE.
                let ppn_leaf = (pte >> 10) & 0x00ff_ffff_ffff;
                let (pa, page_size) = match level {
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
                };
                // Permission checks (same rules as the TLB hit path).
                self.check_perms(kind, r, w, x, u, va)?;
                // A/D bits: set them (never fault on a missing A bit).
                let leaf_pte_addr = pte_addr + vpn[level as usize] * 8;
                let mut new_pte = pte | 0x40;
                if kind == AccessKind::Store {
                    new_pte |= 0x80;
                }
                if new_pte != pte && !self.inner.write_ram(leaf_pte_addr, &new_pte.to_le_bytes()) {
                    let _ = self.inner.write_u64(leaf_pte_addr, new_pte);
                }
                self.tlb_insert(va, pa, page_size, pte & 0x1e, new_pte, leaf_pte_addr);
                return Ok(pa);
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
        self.check_align(addr, 1, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        let mut buf = [0u8; 1];
        if self.inner.read_ram(pa, &mut buf) {
            return Ok(buf[0]);
        }
        self.inner
            .read_u8(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn read_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.check_align(addr, 2, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        let mut buf = [0u8; 2];
        if self.inner.read_ram(pa, &mut buf) {
            return Ok(u16::from_le_bytes(buf));
        }
        self.inner
            .read_u16(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Trap> {
        self.check_align(addr, 4, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        let mut buf = [0u8; 4];
        if self.inner.read_ram(pa, &mut buf) {
            return Ok(u32::from_le_bytes(buf));
        }
        self.inner
            .read_u32(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn read_u64(&mut self, addr: u64) -> Result<u64, Trap> {
        self.check_align(addr, 8, AccessKind::Load)?;
        let pa = self.translate(addr, AccessKind::Load)?;
        let mut buf = [0u8; 8];
        if self.inner.read_ram(pa, &mut buf) {
            return Ok(u64::from_le_bytes(buf));
        }
        self.inner
            .read_u64(pa)
            .map_err(|_| Trap::new(TrapKind::LoadAccessFault, addr))
    }

    fn write_u8(&mut self, addr: u64, value: u8) -> Result<(), Trap> {
        self.check_align(addr, 1, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.dcache_invalidate_range(pa, 1);
        if self.inner.write_ram(pa, &[value]) {
            return Ok(());
        }
        self.inner
            .write_u8(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    fn write_u16(&mut self, addr: u64, value: u16) -> Result<(), Trap> {
        self.check_align(addr, 2, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.dcache_invalidate_range(pa, 2);
        if self.inner.write_ram(pa, &value.to_le_bytes()) {
            return Ok(());
        }
        self.inner
            .write_u16(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    fn write_u32(&mut self, addr: u64, value: u32) -> Result<(), Trap> {
        self.check_align(addr, 4, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.dcache_invalidate_range(pa, 4);
        if self.inner.write_ram(pa, &value.to_le_bytes()) {
            return Ok(());
        }
        self.inner
            .write_u32(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    fn write_u64(&mut self, addr: u64, value: u64) -> Result<(), Trap> {
        self.check_align(addr, 8, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
        self.dcache_invalidate_range(pa, 8);
        if self.inner.write_ram(pa, &value.to_le_bytes()) {
            return Ok(());
        }
        self.inner
            .write_u64(pa, value)
            .map_err(|_| Trap::new(TrapKind::StoreAccessFault, addr))
    }

    /// Fetch translates with the fetch permission check (X required)
    /// and reports instruction faults, not load faults.
    fn fetch_u16(&mut self, addr: u64) -> Result<u16, Trap> {
        self.check_align(addr, 2, AccessKind::Fetch)?;
        let pa = self.translate(addr, AccessKind::Fetch)?;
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

    /// FENCE.I drops every cached decode (see `fence_i`).
    fn fence_i(&mut self) {
        self.dcache_flush();
    }

    /// SFENCE.VMA flushes the TLB. The operands only narrow the
    /// flush on real hardware; a full flush is always correct,
    /// and the guest must issue the fence after any page-table
    /// change (RustOS fences on every satp switch; Linux too).
    fn sfence_vma(&mut self, _va: Option<u64>, _asid: Option<u64>) {
        self.tlb_flush();
    }

    fn set_vm_state(&mut self, satp: u64, privilege: u64, sum: bool, mxr: bool) {
        self.satp = satp;
        self.privilege = privilege;
        self.sum = sum;
        self.mxr = mxr;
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
        self.inner
            .lr(hart, pa, size)
            .map_err(|t| Trap::new(t.kind, addr))
    }

    fn sc(&mut self, hart: usize, addr: u64, size: u64, value: u64) -> Result<bool, Trap> {
        self.check_align(addr, size, AccessKind::Store)?;
        let pa = self.translate(addr, AccessKind::Store)?;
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
    /// PTEs start with A=D=0. satp = Sv39, root PPN 3.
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
            pte(0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U),
        ); // root[3] 1 GiB leaf
        w(&mut phys, 0x4000, pte(5, PTE_V)); // L1[0] -> L0
        w(
            &mut phys,
            0x5008,
            pte(1, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U),
        ); // L0[1]
        w(&mut phys, 0x5010, pte(2, PTE_V | PTE_R | PTE_W | PTE_U)); // L0[2] no X
        w(&mut phys, 0x5018, pte(9, PTE_V | PTE_R | PTE_U)); // L0[3] no W
        w(&mut phys, 0x5020, pte(10, PTE_V | PTE_X | PTE_U)); // L0[4] X-only
        w(&mut phys, 0x5028, pte(11, PTE_V | PTE_R | PTE_W)); // L0[5] no U
        w(&mut phys, 0x6000, pte(7, PTE_V)); // L1b[0] -> L0b
        w(&mut phys, 0x7000, pte(2, PTE_V | PTE_R | PTE_W | PTE_U)); // L0b[0]
        w(
            &mut phys,
            0x8000,
            pte(0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U),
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
    fn sv39_ad_bits_written_back() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // L0[1] (VA 0x1000) starts with A=D=0.
        let pte_addr = 0x5008;
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f));
        // A load sets A, not D.
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f | 0x40));
        // A store sets D too.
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
        // Misaligned through a mapped VA: tval is the VA, not the PA.
        assert_eq!(
            mem.read_u32(0x4000_0002),
            Err(Trap::new(TrapKind::LoadAddressMisaligned, 0x4000_0002))
        );
        assert_eq!(
            mem.write_u64(0x4000_0004, 1),
            Err(Trap::new(TrapKind::StoreAddressMisaligned, 0x4000_0004))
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

    #[test]
    fn sv39_tlb_store_sets_dirty_on_hit() {
        let mut mem = sv39_setup();
        mem.set_vm_state(sv39_satp(), 0, false, false);
        // L0[1] (VA 0x1000) starts with A=D=0.
        let pte_addr = 0x5008;
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f));
        // A load sets A only and creates the entry.
        assert_eq!(mem.read_u64(0x1000), Ok(0));
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f | 0x40));
        assert_eq!(mem.translate_stats(), (1, 1));
        // A store through the hit sets D in the PTE — without a
        // second walk (the entry tracks the D state).
        assert_eq!(mem.write_u64(0x1000, 1), Ok(()));
        assert_eq!(mem.inner().read_u64(pte_addr), Ok(0x41f | 0x40 | 0x80));
        assert_eq!(mem.translate_stats(), (2, 1));
        // A further store is a plain hit: no writeback, no walk.
        assert_eq!(mem.write_u64(0x1000, 2), Ok(()));
        assert_eq!(mem.translate_stats(), (3, 1));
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
            .write_u64(0x5008, pte(2, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U))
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
        phys.write_u64(0xb008, pte(2, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U)) // L0[1] -> PA 0x2000.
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
}
