//! CSR file + Zicsr register behaviour.
//!
//! Ported from the proven `rv64emu` core's `csr_read` / `csr_write`
//! (`riscv-emulator-android/crates/rv64emu/src/cpu.rs`), including the
//! fixes the Debian kernel boot forced:
//!
//! * `satp` is WARL: only Bare (mode 0), Sv39 (mode 8) and Sv48 (mode
//!   9) are accepted. A write with an unsupported mode is ignored, so
//!   a kernel probing Sv57 reads back the old mode and falls back.
//!   (Without this the kernel enabled Sv57 and faulted on its first
//!   virtual fetch.)
//! * `stimecmp` (Sstc, 0x14D) is stored with reset value `u64::MAX`
//!   (never pending); the CPU derives STIP from `time >= stimecmp`
//!   in `effective_mip` and in CSR reads of `mip`/`sip`, and STIP is
//!   read-only in `mip` (writes to that bit are dropped). The
//!   `menvcfg.STCE` / `mcounteren.TM` gate on S-mode access is NOT
//!   enforced: this emulator's firmware leaves those bits clear and
//!   Linux expects to use `stimecmp` anyway, so gating would break
//!   the boot. `menvcfg` (0x30A) / `senvcfg` (0x10A) exist as plain
//!   storage; `senvcfg`.PMM (bits 33:32, Supm/Ssnpm) is applied by
//!   the CPU via `MemoryBus::set_pmm` (see `mmu.rs` / `cpu.rs`),
//!   while `menvcfg`.PMM is M-mode only and is not applied.
//! * HPM counters (Zihpm / Sscofpmf, Stage 6): `mhpmcounter3-31`
//!   (0xB03-0xB1F) are M-mode read/write storage and
//!   `mhpmevent3-31` (0x323-0x33F) plain storage; the matching
//!   `hpmcounter3-31` (0xC03-0xC1F) read back the M counter of
//!   the same number. The counters are non-counting storage:
//!   they hold whatever software writes and never increment on
//!   their own (no event is counted), so `scountovf` (0xDA0)
//!   reads 0 — a counter never overflows — and the LCOF
//!   interrupt (mip bit 13) never fires. `mcountinhibit`
//!   (0x320) is plain storage; inhibiting a non-counting
//!   counter is a no-op. `cycle`/`time`/`instret` stay live.
//! * Counter-enable gating (Zihpm / Sscounterenw, Stage 6):
//!   `mcounteren` resets to all-ones (the platform choice here,
//!   as in OpenSBI: S-mode may read every counter unless M
//!   clears a bit), `scounteren` resets to 0. A U-mode read of
//!   a counter faults (illegal instruction) unless the bit is
//!   set in both `mcounteren` and `scounteren`; an S-mode read
//!   faults unless the bit is set in `mcounteren`. The gate is
//!   enforced in `Cpu::execute_csr`, not here — this file only
//!   stores the enable registers.
//! * `sstatus` is a masked view of `mstatus` (`SSTATUS_MASK`); `sie` /
//!   `sip` are masked views of `mie` / `mip`.
//! * `fcsr` is the packed view of `fflags` + `frm`.
//! * `misa`, `mhartid`, `mvendorid`, `marchid`, `mimpid` ignore writes.
//! * `cycle` / `time` / `instret` read the live counters, never the array.
//!
//! * PMP (Stage 8): 16 entries. On RV64 the configuration registers
//!   are the EVEN-numbered ones only — `pmpcfg0` (0x3A0, entries
//!   0-7) and `pmpcfg2` (0x3A2, entries 8-15); the odd-numbered
//!   `pmpcfg1/3/.../15` do not exist, and an access to one traps as
//!   an illegal instruction (see `Cpu::execute_csr` — this file
//!   cannot trap, so it reads 0 / ignores writes for them).
//!   `pmpcfg4-14` (entries 16-63, unimplemented) read 0 and ignore
//!   writes, as do `pmpaddr16-63`. Each `pmpcfg` byte is WARL:
//!   only L/A/X/W/R survive (mask 0x9F). The R=0,W=1 combination
//!   is stored as written: it is reserved while `mseccfg`.MML=0
//!   (software must not rely on it; the permission check applies
//!   the R/W bits literally), but with MML=1 it encodes a
//!   Shared-Region rule (Smepmp), so clamping it away would make
//!   shared regions unprogrammable. A locked entry's config
//!   byte and address are immutable until reset, unless
//!   `mseccfg`.RLB is set; a locked TOR entry also locks the
//!   previous entry's address. `pmpaddr` is the physical
//!   address >> 2, 54 bits on RV64.
//! * Smepmp (`mseccfg`, 0x747): MML (bit 0) and MMWP (bit 1)
//!   are sticky — once set they cannot be cleared until reset.
//!   RLB (bit 2) lets locked entries be edited while set; it
//!   can be set only while no entry is locked (once an entry
//!   locks with RLB=0, RLB is locked at 0 until reset), and it
//!   can always be cleared. While MML=1 and RLB=0, a `pmpcfg`
//!   byte write that would create an M-mode-only or locked
//!   Shared-Region rule with execute permission (LRWX =
//!   1001/1010/1011/1101) is ignored, leaving the byte
//!   unchanged (Smepmp rule 4b). `mseccfg` resets to 0, so a
//!   guest that never touches it sees legacy PMP behaviour
//!   exactly. `mseccfgh` (0x757) is RV32-only and traps as an
//!   illegal instruction here (see `Cpu::execute_csr`). The
//!   permission table itself lives in `mmu.rs`
//!   (`pmp_permits`).
//!   `apply_firmware_pmp` is the emulator-as-firmware grant: with
//!   PMP present, an S/U access with no matching entry faults, so
//!   the S-mode handoff (see `rv-devices/src/system.rs`) installs
//!   one unlocked NAPOT RWX entry over the whole address space
//!   before entering S-mode — the same grant OpenSBI installs.
//!   A bare-metal guest that drops itself to S-mode must
//!   configure PMP itself, like real firmware would.
//!
//! Full trap delegation (`medeleg` / `mideleg` consulted by the trap
//! handler) and Sv39 behaviour land in Round 6; the registers exist and
//! store values sanely now.

// CSR addresses.
// Vector CSRs (RVV 1.0, Stage 3). `vstart`/`vxsat`/`vxrm`/`vcsr`
// are read/write (U-mode); `vl`/`vtype`/`vlenb` are read-only.
// The live values live in the CPU's `VectorState`, not in this
// array — `Cpu::execute_csr` intercepts them (see cpu.rs). The
// array slots exist only so a raw snapshot of the file does not
// lose the CSR addresses entirely.
pub const CSR_VSTART: u16 = 0x008;
pub const CSR_VXSAT: u16 = 0x009;
pub const CSR_VXRM: u16 = 0x00a;
pub const CSR_VCSR: u16 = 0x00f;
pub const CSR_VL: u16 = 0xc20;
pub const CSR_VTYPE: u16 = 0xc21;
pub const CSR_VLENB: u16 = 0xc22;
pub const CSR_FFLAGS: u16 = 0x001;
pub const CSR_FRM: u16 = 0x002;
pub const CSR_FCSR: u16 = 0x003;
pub const CSR_SSTATUS: u16 = 0x100;
pub const CSR_SIE: u16 = 0x104;
pub const CSR_STVEC: u16 = 0x105;
pub const CSR_SCOUNTEREN: u16 = 0x106;
pub const CSR_SSCRATCH: u16 = 0x140;
pub const CSR_SEPC: u16 = 0x141;
pub const CSR_SCAUSE: u16 = 0x142;
pub const CSR_STVAL: u16 = 0x143;
pub const CSR_SIP: u16 = 0x144;
pub const CSR_SATP: u16 = 0x180;
pub const CSR_SENVCFG: u16 = 0x10a;
pub const CSR_STIMECMP: u16 = 0x14d;
/// Hypervisor CSRs (H extension, Stage 4). VS CSRs (0x200
/// range) are the VS versions of the S CSRs; HS CSRs (0x600
/// range) are the hypervisor's own. Access rules live in
/// `Cpu::execute_csr`: VS-mode accesses to S CSRs are
/// redirected to the VS versions, and VS-mode accesses to
/// HS CSRs trap as virtual instructions.
pub const CSR_VSSTATUS: u16 = 0x200;
pub const CSR_VSIE: u16 = 0x204;
pub const CSR_VSTVEC: u16 = 0x205;
pub const CSR_VSSCRATCH: u16 = 0x240;
pub const CSR_VSEPC: u16 = 0x241;
pub const CSR_VSCAUSE: u16 = 0x242;
pub const CSR_VSTVAL: u16 = 0x243;
pub const CSR_VSIP: u16 = 0x244;
pub const CSR_VSTIMECMP: u16 = 0x24d;
pub const CSR_VSATP: u16 = 0x280;
pub const CSR_HSTATUS: u16 = 0x600;
pub const CSR_HEDELEG: u16 = 0x602;
pub const CSR_HIDELEG: u16 = 0x603;
pub const CSR_HIE: u16 = 0x604;
pub const CSR_HTIMEDELTA: u16 = 0x605;
pub const CSR_HCOUNTEREN: u16 = 0x606;
pub const CSR_HGEIE: u16 = 0x607;
pub const CSR_HENVCFG: u16 = 0x60a;
pub const CSR_HTVAL: u16 = 0x643;
pub const CSR_HIP: u16 = 0x644;
pub const CSR_HVIP: u16 = 0x645;
pub const CSR_HTINST: u16 = 0x64a;
pub const CSR_HGATP: u16 = 0x680;
pub const CSR_HGEIP: u16 = 0xe12;
pub const CSR_MSTATUS: u16 = 0x300;
pub const CSR_MENVCFG: u16 = 0x30a;
/// PMP configuration CSRs (Stage 8, RV64 layout): `pmpcfg0`
/// (entries 0-7) and `pmpcfg2` (entries 8-15). The odd-numbered
/// pmpcfg CSRs (0x3A1, 0x3A3, ..., 0x3AF) do not exist on RV64.
pub const CSR_PMPCFG0: u16 = 0x3a0;
pub const CSR_PMPCFG2: u16 = 0x3a2;
/// First PMP address CSR (`pmpaddr0`); entries run 0x3B0-0x3EF.
pub const CSR_PMPADDR0: u16 = 0x3b0;
/// Machine security configuration (Smepmp): MML/MMWP/RLB
/// (see the module docs). `mseccfgh` (0x757) is RV32-only
/// and does not exist on this RV64 hart.
pub const CSR_MSECCFG: u16 = 0x747;
/// `mseccfg`.MML — Machine Mode Lockdown (sticky).
pub const MSECCFG_MML: u64 = 1 << 0;
/// `mseccfg`.MMWP — Machine Mode Whitelist Policy (sticky).
pub const MSECCFG_MMWP: u64 = 1 << 1;
/// `mseccfg`.RLB — Rule Locking Bypass.
pub const MSECCFG_RLB: u64 = 1 << 2;
/// Writable `mseccfg` bits. Bit 8 (USEED) belongs to Zkr,
/// which is not implemented, so it reads 0 like every other
/// reserved bit.
pub const MSECCFG_MASK: u64 = MSECCFG_MML | MSECCFG_MMWP | MSECCFG_RLB;
/// Number of PMP entries implemented (16: pmpcfg0 + pmpcfg2).
pub const PMP_COUNT: usize = 16;
/// `pmpaddr` holds physical address bits [55:2]: 54 bits.
pub const PMPADDR_MASK: u64 = 0x003f_ffff_ffff_ffff;
/// WARL fields of one `pmpcfg` byte: L (bit 7), A (bits 4:3),
/// X (2), W (1), R (0). Bits 6:5 are reserved, read 0.
pub const PMPCFG_BYTE_MASK: u64 = 0x9f;
/// The firmware PMP grant (see `CsrFile::apply_firmware_pmp`):
/// one unlocked NAPOT entry, R/W/X.
pub const PMP_FIRMWARE_CFG: u64 = 0x1f;

/// Mask one `pmpcfg` byte to its WARL fields (L/A/X/W/R).
/// The R=0,W=1 combination is stored as written: reserved
/// while `mseccfg`.MML=0, but a Shared-Region encoding when
/// MML=1 (Smepmp) — see the module docs.
fn pmp_cfg_byte(value: u64) -> u64 {
    value & PMPCFG_BYTE_MASK
}
pub const CSR_MCOUNTINHIBIT: u16 = 0x320;
pub const CSR_SCOUNTOVF: u16 = 0xda0;
pub const CSR_MISA: u16 = 0x301;
pub const CSR_MEDELEG: u16 = 0x302;
pub const CSR_MIDELEG: u16 = 0x303;
pub const CSR_MIE: u16 = 0x304;
pub const CSR_MTVEC: u16 = 0x305;
pub const CSR_MCOUNTEREN: u16 = 0x306;
pub const CSR_MSCRATCH: u16 = 0x340;
pub const CSR_MEPC: u16 = 0x341;
pub const CSR_MCAUSE: u16 = 0x342;
pub const CSR_MTVAL: u16 = 0x343;
/// Machine second trap value (H, Stage 4): GPA>>2 on a
/// guest-page-fault trap into M-mode, else 0. There is no
/// separate `htvec`/`hscratch`/`hepc`/`hcause` — HS-mode
/// traps use the S CSRs (`stvec`/`sscratch`/`sepc`/`scause`);
/// 0x605 is `htimedelta`, not `htvec` (ratified CSR table).
pub const CSR_MTINST: u16 = 0x34a;
pub const CSR_MTVAL2: u16 = 0x34b;
pub const CSR_MIP: u16 = 0x344;
pub const CSR_MVENDORID: u16 = 0xf11;
pub const CSR_MARCHID: u16 = 0xf12;
pub const CSR_MIMPID: u16 = 0xf13;
pub const CSR_MHARTID: u16 = 0xf14;
pub const CSR_CYCLE: u16 = 0xc00;
pub const CSR_TIME: u16 = 0xc01;
pub const CSR_INSTRET: u16 = 0xc02;
/// First `mhpmcounter` (M, read/write storage) and first
/// `hpmcounter` (read-only shadow of the same number).
pub const CSR_MHPMCOUNTER3: u16 = 0xb03;
pub const CSR_HPMCOUNTER3: u16 = 0xc03;
/// First `mhpmevent` (M, plain storage). 29 counters/events:
/// 3..=31.
pub const CSR_MHPMEVENT3: u16 = 0x323;
/// Number of HPM counters (3..=31).
pub const HPM_COUNT: u16 = 29;

/// OpenSBI-style delegation handoff values (proven core, README fix
/// #15): the relocate trampoline's expected page fault must trap to S
/// (stvec), not to M (mtvec=0). `medeleg` 0xb159 delegates exceptions
/// 0, 3, 4, 6, 8, 12, 13, 15 (instr-misaligned, breakpoint,
/// load-misaligned, store-misaligned, ecall-U, instr/load/store page
/// fault); `mideleg` delegates interrupts 1, 5, 9 (SSI, STI, SEI).
/// Bits 4 and 6 (load/store address misaligned) are delegated on
/// purpose: real OpenSBI leaves them clear (0xb109) but emulates
/// misaligned loads and stores in M-mode itself; this emulator has
/// no M-mode misaligned emulation, so a misaligned access in S
/// would trap to M with mtvec=0 and kill the guest (Linux 7.4.0-rc6
/// faulted exactly this way at 1.299B instructions, pc=0 — first a
/// misaligned store, then, after bit 6 was delegated, a misaligned
/// load from the same unaligned-access probe). The S-mode OS has
/// misaligned-access handlers (CONFIG_RISCV_SCALAR_MISALIGNED), so
/// delegating bits 4 and 6 hands the access to the OS instead.
/// Note EcallS (9) and EcallM (11) are deliberately NOT delegated:
/// SBI calls must reach M-mode firmware.
pub const MEDELEG_HANDOFF: u64 = 0xb159;
pub const MIDELEG_HANDOFF: u64 = 0x222;
/// Writable `medeleg` bits: the delegatable exception causes
/// (0-10, 12, 13, 15, 18-23, including the H causes 10 and
/// 20-23). Bit 11 (ecall from M) and reserved causes are
/// read-only zero, per the privileged spec.
pub const MEDELEG_MASK: u64 = 0x00fc_b7ff;
/// Writable `mideleg` bits: SSI/VSSI/STI/VSTI/SEI/VSEI/SGEI
/// (1, 2, 5, 6, 9, 10, 12). Machine interrupts and reserved
/// bits are read-only zero.
pub const MIDELEG_MASK: u64 = 0x1666;
/// (counters 0xc00..0xcff, M-mode ID registers 0xf11..0xf14, ...);
/// the CPU faults a write attempt to any of them (see `execute_csr`).
/// CSRRW/CSRRWI to them is an illegal instruction. CSRRS/CSRRC to
/// them is a plain read only when the source is zero.
//
// mstatus fields.
pub const MSTATUS_SIE: u64 = 1 << 1;
pub const MSTATUS_MIE: u64 = 1 << 3;
pub const MSTATUS_SPIE: u64 = 1 << 5;
pub const MSTATUS_MPIE: u64 = 1 << 7;
pub const MSTATUS_SPP_SHIFT: u64 = 8;
pub const MSTATUS_MPP_SHIFT: u64 = 11;
pub const MSTATUS_MPP_MASK: u64 = 0b11 << MSTATUS_MPP_SHIFT;
pub const MSTATUS_FS_SHIFT: u64 = 13;
pub const MSTATUS_FS_MASK: u64 = 0b11 << MSTATUS_FS_SHIFT;
pub const MSTATUS_FS_OFF: u64 = 0b00 << MSTATUS_FS_SHIFT;
pub const MSTATUS_FS_DIRTY: u64 = 0b11 << MSTATUS_FS_SHIFT;
/// Vector state (RVV 1.0, Stage 3): mstatus.VS, bits 10:9, with
/// the same Off/Initial/Clean/Dirty meanings as FS. A vector
/// instruction (including `vset*` and access to the vector CSRs
/// other than `vlenb`) traps as illegal when VS is Off.
pub const MSTATUS_VS_SHIFT: u64 = 9;
pub const MSTATUS_VS_MASK: u64 = 0b11 << MSTATUS_VS_SHIFT;
pub const MSTATUS_VS_OFF: u64 = 0b00 << MSTATUS_VS_SHIFT;
pub const MSTATUS_VS_INITIAL: u64 = 0b01 << MSTATUS_VS_SHIFT;
pub const MSTATUS_VS_CLEAN: u64 = 0b10 << MSTATUS_VS_SHIFT;
pub const MSTATUS_VS_DIRTY: u64 = 0b11 << MSTATUS_VS_SHIFT;
pub const MSTATUS_SUM: u64 = 1 << 18;
pub const MSTATUS_MXR: u64 = 1 << 19;
/// MPRV (bit 17): when set in M-mode, loads/stores use MPP's
/// privilege instead of M (fetches never do). TVM (bit 20):
/// SFENCE.VMA and satp accesses from S-mode trap. TSR (bit 22):
/// SRET from S-mode traps.
pub const MSTATUS_MPRV: u64 = 1 << 17;
pub const MSTATUS_TVM: u64 = 1 << 20;
pub const MSTATUS_TW: u64 = 1 << 21;
pub const MSTATUS_TSR: u64 = 1 << 22;
/// UXL (bits 33:32) and SXL (bits 35:34) reset to 2 (64-bit)
/// on RV64 — the widest supported XLEN. The reset value of
/// mstatus is `MSTATUS_RESET`; see `CsrFile::new`.
pub const MSTATUS_UXL_SHIFT: u64 = 32;
pub const MSTATUS_SXL_SHIFT: u64 = 34;
pub const MSTATUS_RESET: u64 = (2 << MSTATUS_UXL_SHIFT) | (2 << MSTATUS_SXL_SHIFT);

/// The sstatus view of mstatus: SIE, SPIE, SPP, VS, FS, XS, SUM, MXR, UXL, SD.
///
/// Bits: SIE 1, SPIE 5, SPP 8, VS 9-10, FS 13-14, XS 15-16, SUM 18, MXR 19,
/// UXL 32-33, SD 63. The old value (0x8000_0000_0000_603f) was
/// wrong in both directions: it exposed MIE (bit 3) and the
/// reserved low bits, and it dropped SPP, SUM, MXR, XS and UXL.
/// That broke two things the RustOS kernel relies on: `csrs
/// sstatus, SUM` never set SUM, so its userspace loader faulted
/// on the first copy into a U-page; and `csrr sstatus` never
/// showed SPP, so its trap entry took every S-mode fault down
/// the U-mode path (sp = kernel_sp of the zeroed boot frame = 0)
/// and looped in the handler prologue forever.
pub const SSTATUS_MASK: u64 = 0x8000_0003_000D_E722;

/// `mstatus`/`sstatus`/`vsstatus` value with the SD bit (63)
/// derived from FS/VS/XS: SD is set iff any of them is Dirty.
fn with_sd(status: u64) -> u64 {
    let dirty = (status >> 13) & 0b11 == 0b11
        || (status >> 9) & 0b11 == 0b11
        || (status >> 15) & 0b11 == 0b11;
    (status & !(1 << 63)) | ((dirty as u64) << 63)
}

// mip/mie interrupt bits.
pub const MIP_SSIP: u64 = 1 << 1;
pub const MIP_MSIP: u64 = 1 << 3;
pub const MIP_STIP: u64 = 1 << 5;
pub const MIP_MTIP: u64 = 1 << 7;
pub const MIP_SEIP: u64 = 1 << 9;
pub const MIP_MEIP: u64 = 1 << 11;
/// Hypervisor interrupt bits (H extension, Stage 4): the VS
/// interrupts live in mip/mie at bits 2/6/10, and the guest-
/// external interrupt at bit 12.
pub const MIP_VSSIP: u64 = 1 << 2;
pub const MIP_VSTIP: u64 = 1 << 6;
pub const MIP_VSEIP: u64 = 1 << 10;
pub const MIP_SGEIP: u64 = 1 << 12;
pub const MIP_LCOF: u64 = 1 << 13;
/// hie/hip mask: the VS interrupt bits plus SGEIP.
pub const HIE_MASK: u64 = MIP_VSSIP | MIP_VSTIP | MIP_VSEIP | MIP_SGEIP;
/// hvip mask: only the VS bits are writable there.
pub const HVIP_MASK: u64 = MIP_VSSIP | MIP_VSTIP | MIP_VSEIP;
/// mstatus MPV (bit 39) / GVA (bit 38): set by the trap
/// handler on a trap from VS/VU (or a guest-page fault);
/// read-only to software — writes are dropped (see the
/// mstatus write arm below).
pub const MSTATUS_MPV: u64 = 1 << 39;
pub const MSTATUS_GVA: u64 = 1 << 38;
/// hstatus bits (Stage 4). GVA (6), SPV (7) and SPVP (8)
/// are set by the trap handler, not by software.
pub const HSTATUS_VSBE: u64 = 1 << 0;
pub const HSTATUS_GVA: u64 = 1 << 6;
pub const HSTATUS_SPV: u64 = 1 << 7;
pub const HSTATUS_SPVP: u64 = 1 << 8;
pub const HSTATUS_HU: u64 = 1 << 9;
pub const HSTATUS_VGEIN_SHIFT: u64 = 12;
pub const HSTATUS_VTVM: u64 = 1 << 20;
pub const HSTATUS_VTW: u64 = 1 << 21;
pub const HSTATUS_VTSR: u64 = 1 << 22;
pub const HSTATUS_VSXL_SHIFT: u64 = 32;
/// hstatus bits software may write: VSBE, HU, VGEIN,
/// VTVM, VTW, VTSR, VSXL. GVA/SPV/SPVP are trap-set.
pub const HSTATUS_WRITABLE: u64 = (1 << 0)
    | (1 << 9)
    | (0x3f << HSTATUS_VGEIN_SHIFT)
    | HSTATUS_VTVM
    | HSTATUS_VTW
    | HSTATUS_VTSR
    | (0b11 << HSTATUS_VSXL_SHIFT);
/// vsstatus has the same visible bits as sstatus.
pub const VSSTATUS_MASK: u64 = SSTATUS_MASK;

/// The 4096-entry CSR file. Most entries are plain storage; the
/// masked / WARL / read-only behaviour lives in [`CsrFile::read`] and
/// [`CsrFile::write`].
#[derive(Debug, Clone)]
pub struct CsrFile {
    regs: [u64; 4096],
}

impl Default for CsrFile {
    fn default() -> Self {
        Self::new()
    }
}

impl CsrFile {
    pub fn new() -> Self {
        let mut regs = [0; 4096];
        // mstatus resets with UXL=2 and SXL=2 (64-bit XLEN for
        // U/S — Stage 2: the old all-zero reset made sstatus.UXL
        // read 0, which failed riscv-tests csr test 18).
        regs[CSR_MSTATUS as usize] = MSTATUS_RESET;
        // Sstc: stimecmp resets to all-ones (never pending).
        regs[CSR_STIMECMP as usize] = u64::MAX;
        // H (Stage 4): vstimecmp likewise resets to never pending.
        regs[CSR_VSTIMECMP as usize] = u64::MAX;
        // Zihpm: mcounteren resets to all-ones (S-mode may read
        // every counter unless M clears a bit); scounteren
        // resets to 0 (U-mode reads fault until S enables them).
        regs[CSR_MCOUNTEREN as usize] = 0xffff_ffff;
        Self { regs }
    }

    /// Read a CSR. `cycles`, `instret`, and `time` are the live counters
    /// (the CPU passes its own cycle count as `time` — and the CLINT
    /// ticks `mtime` 1:1 with cycles, so `time` == `mtime`, which is
    /// what a guest needs to arm SBI timer deadlines against).
    pub fn read(&self, csr: u16, cycles: u64, instret: u64, time: u64) -> u64 {
        match csr {
            // SD (bit 63) is read-only and derived: set iff FS,
            // VS, or XS is Dirty (0b11).
            CSR_MSTATUS => with_sd(self.regs[CSR_MSTATUS as usize]),
            CSR_SSTATUS => with_sd(self.regs[CSR_MSTATUS as usize]) & SSTATUS_MASK,
            CSR_SIE => self.regs[CSR_MIE as usize] & (MIP_SSIP | MIP_STIP | MIP_SEIP),
            CSR_SIP => {
                // SSIP is writable; STIP/SEIP are read-only mirrors of MIP.
                let sip_w = self.regs[CSR_SIP as usize] & MIP_SSIP;
                sip_w | (self.regs[CSR_MIP as usize] & (MIP_STIP | MIP_SEIP))
            }
            // Hypervisor (Stage 4): vsstatus is independent
            // storage, masked like sstatus; vsie/vsip are the
            // VS views of the hie/hip VS bits (shifted down by
            // one: hie bit 2 -> vsie bit 1, etc.); hie is the
            // VS+SGEIP slice of mie; hip is the VS+SGEIP slice
            // of mip OR hvip, with SGEIP derived from
            // hgeip & hgeie; hvip is plain storage masked to
            // the VS bits.
            CSR_VSSTATUS => with_sd(self.regs[CSR_VSSTATUS as usize]) & VSSTATUS_MASK,
            CSR_VSIE => (self.regs[CSR_MIE as usize] >> 1) & (MIP_SSIP | MIP_STIP | MIP_SEIP),
            CSR_VSIP => {
                let hip = (self.regs[CSR_MIP as usize] | self.regs[CSR_HVIP as usize])
                    & (MIP_VSSIP | MIP_VSTIP | MIP_VSEIP);
                (hip >> 1) & (MIP_SSIP | MIP_STIP | MIP_SEIP)
            }
            CSR_HIE => self.regs[CSR_MIE as usize] & HIE_MASK,
            CSR_HIP => {
                let mut hip = (self.regs[CSR_MIP as usize] | self.regs[CSR_HVIP as usize])
                    & (MIP_VSSIP | MIP_VSTIP | MIP_VSEIP);
                if self.regs[CSR_HGEIP as usize] & self.regs[CSR_HGEIE as usize] != 0 {
                    hip |= MIP_SGEIP;
                }
                hip
            }
            CSR_HVIP => self.regs[CSR_HVIP as usize] & HVIP_MASK,
            CSR_CYCLE => cycles,
            CSR_TIME => time,
            CSR_INSTRET => instret,
            // Zihpm: hpmcounter3-31 read back the M counter of
            // the same number (the counters are non-counting
            // storage — see the module docs).
            CSR_HPMCOUNTER3..=0xc1f => {
                self.regs[(CSR_MHPMCOUNTER3 + (csr - CSR_HPMCOUNTER3)) as usize]
            }
            CSR_FCSR => {
                ((self.regs[CSR_FRM as usize] & 0x7) << 5) | (self.regs[CSR_FFLAGS as usize] & 0x1f)
            }
            // PMP (Stage 8): the two implemented config registers
            // read back their WARL-masked bytes; every other
            // pmpcfg (odd ones, and the even ones for entries
            // 16-63) reads 0. pmpaddr0-15 read back masked to 54
            // bits; pmpaddr16-63 read 0. mseccfg (Smepmp) reads
            // back MML/MMWP/RLB; reserved bits read 0.
            CSR_PMPCFG0 => self.pmp_cfg_reg(CSR_PMPCFG0),
            CSR_PMPCFG2 => self.pmp_cfg_reg(CSR_PMPCFG2),
            0x3a1..=0x3af => 0,
            CSR_PMPADDR0..=0x3bf => self.regs[csr as usize] & PMPADDR_MASK,
            0x3c0..=0x3ef => 0,
            CSR_MSECCFG => self.regs[CSR_MSECCFG as usize] & MSECCFG_MASK,
            _ => self.regs[csr as usize],
        }
    }

    /// One `pmpcfg` register's value with every byte WARL-masked
    /// (a `raw_write` could have set reserved bits; the read
    /// path must never show them).
    fn pmp_cfg_reg(&self, csr: u16) -> u64 {
        let raw = self.regs[csr as usize];
        let mut out = 0u64;
        for j in 0..8 {
            out |= pmp_cfg_byte(raw >> (8 * j)) << (8 * j);
        }
        out
    }

    /// The `pmpcfg` byte for entry `i` (0..16), masked.
    pub fn pmp_cfg(&self, i: usize) -> u8 {
        let (csr, shift) = if i < 8 {
            (CSR_PMPCFG0, 8 * i)
        } else {
            (CSR_PMPCFG2, 8 * (i - 8))
        };
        ((self.regs[csr as usize] >> shift) & 0xff) as u8
    }

    /// True when `pmpaddr[i]` is locked: its own entry is locked,
    /// or the next entry is locked with A=TOR (the TOR lower
    /// bound is the previous entry's address, so it locks too).
    pub fn pmp_addr_locked(&self, i: usize) -> bool {
        if self.pmp_cfg(i) & 0x80 != 0 {
            return true;
        }
        if i + 1 < PMP_COUNT {
            let next = self.pmp_cfg(i + 1);
            if next & 0x80 != 0 && (next >> 3) & 0x3 == 1 {
                return true;
            }
        }
        false
    }

    /// Current `mseccfg` value (Smepmp MML/MMWP/RLB only).
    /// The CPU pushes this into the bus with the PMP entries
    /// on every step.
    pub fn mseccfg(&self) -> u64 {
        self.regs[CSR_MSECCFG as usize] & MSECCFG_MASK
    }

    /// True when any PMP entry (including OFF entries) has
    /// its L bit set. Gates `mseccfg`.RLB: while RLB=0 and
    /// any entry is locked, RLB is locked at 0 (Smepmp
    /// rule 2b).
    pub fn any_pmp_locked(&self) -> bool {
        (0..PMP_COUNT).any(|i| self.pmp_cfg(i) & 0x80 != 0)
    }

    /// Firmware PMP grant (Stage 8): one unlocked NAPOT RWX
    /// entry (entry 0) over the whole physical address space.
    /// Called by the S-mode handoff in `rv-devices/src/system.rs`
    /// — the emulator is the M-mode firmware there, and with PMP
    /// present an S/U access with no matching entry faults, so
    /// the grant must be installed before entering S-mode.
    pub fn apply_firmware_pmp(&mut self) {
        self.regs[CSR_PMPCFG0 as usize] = PMP_FIRMWARE_CFG;
        self.regs[CSR_PMPADDR0 as usize] = PMPADDR_MASK;
    }

    /// Write a CSR, applying the read/write masking above.
    pub fn write(&mut self, csr: u16, value: u64) {
        match csr {
            CSR_SSTATUS => {
                let cur = self.regs[CSR_MSTATUS as usize];
                self.regs[CSR_MSTATUS as usize] = (cur & !SSTATUS_MASK) | (value & SSTATUS_MASK);
            }
            CSR_SIE => {
                let cur = self.regs[CSR_MIE as usize];
                self.regs[CSR_MIE as usize] = (cur & !(MIP_SSIP | MIP_STIP | MIP_SEIP))
                    | (value & (MIP_SSIP | MIP_STIP | MIP_SEIP));
            }
            CSR_SIP => {
                self.regs[CSR_SIP as usize] = value & MIP_SSIP;
            }
            // Hypervisor (Stage 4) writes, mirroring the reads
            // above. vsie writes the VS bits of mie (shifted up
            // by one); vsip only writes VSSIP, via hvip; hie
            // writes the VS+SGEIP bits of mie; hip is read-only;
            // hvip is masked to the VS bits; hstatus drops the
            // trap-set GVA/SPV/SPVP bits.
            CSR_VSSTATUS => {
                let cur = self.regs[CSR_VSSTATUS as usize];
                self.regs[CSR_VSSTATUS as usize] = (cur & !VSSTATUS_MASK) | (value & VSSTATUS_MASK);
            }
            CSR_VSIE => {
                let cur = self.regs[CSR_MIE as usize];
                let mask = MIP_VSSIP | MIP_VSTIP | MIP_VSEIP;
                self.regs[CSR_MIE as usize] = (cur & !mask) | ((value << 1) & mask);
            }
            CSR_VSIP => {
                let cur = self.regs[CSR_HVIP as usize];
                self.regs[CSR_HVIP as usize] = (cur & !MIP_VSSIP) | ((value & MIP_SSIP) << 1);
            }
            CSR_HIE => {
                let cur = self.regs[CSR_MIE as usize];
                self.regs[CSR_MIE as usize] = (cur & !HIE_MASK) | (value & HIE_MASK);
            }
            CSR_HIP | CSR_HGEIP => {}
            CSR_HVIP => {
                self.regs[CSR_HVIP as usize] = value & HVIP_MASK;
            }
            CSR_HSTATUS => {
                let cur = self.regs[CSR_HSTATUS as usize];
                self.regs[CSR_HSTATUS as usize] =
                    (cur & !HSTATUS_WRITABLE) | (value & HSTATUS_WRITABLE);
            }
            CSR_HGATP | CSR_VSATP => {
                // WARL: Bare (0), Sv39x4/Sv39 (8), Sv48x4/Sv48
                // (9). Other modes are ignored, like satp.
                let mode = (value >> 60) & 0xf;
                if mode == 0 || mode == 8 || mode == 9 {
                    self.regs[csr as usize] = value;
                }
            }
            CSR_HCOUNTEREN => {
                self.regs[csr as usize] = value & 0xffff_ffff;
            }
            CSR_FCSR => {
                self.regs[CSR_FFLAGS as usize] = value & 0x1f;
                self.regs[CSR_FRM as usize] = (value >> 5) & 0x7;
            }
            CSR_FFLAGS => self.regs[CSR_FFLAGS as usize] = value & 0x1f,
            CSR_FRM => self.regs[CSR_FRM as usize] = value & 0x7,
            CSR_MSTATUS => {
                // WARL: UXL/SXL only support 2 (64-bit) on this
                // machine; any other value written is clamped
                // back to 2 (real hardware does the same).
                // MPV/GVA (bits 39/38) are trap-set read-only:
                // software writes to them are dropped.
                let value = (value & !((0b11 << MSTATUS_UXL_SHIFT) | (0b11 << MSTATUS_SXL_SHIFT)))
                    | MSTATUS_RESET;
                self.regs[CSR_MSTATUS as usize] = value & !(MSTATUS_MPV | MSTATUS_GVA);
            }
            CSR_SATP => {
                // WARL: Bare (0), Sv39 (8), Sv48 (9). See the module docs.
                let mode = (value >> 60) & 0xf;
                if mode == 0 || mode == 8 || mode == 9 {
                    self.regs[CSR_SATP as usize] = value;
                }
            }
            CSR_MIP => {
                // Sstc: STIP is read-only in mip (it is derived from
                // stimecmp); a guest write to that bit is dropped.
                // The CLINT drives the stored STIP bit through
                // raw_write, not through here.
                self.regs[CSR_MIP as usize] = value & !MIP_STIP;
            }
            // Zihpm: the counter-enable registers are 32-bit
            // (WARL); only the low 32 bits are stored.
            CSR_MCOUNTEREN | CSR_SCOUNTEREN => {
                self.regs[csr as usize] = value & 0xffff_ffff;
            }
            // PMP (Stage 8) + Smepmp: a config write touches one
            // byte at a time — a locked byte is immutable unless
            // mseccfg.RLB is set, the others take the WARL-masked
            // value. While MML=1 and RLB=0, a byte write that
            // would create an M-mode-only or locked Shared-Region
            // rule with execute permission (LRWX =
            // 1001/1010/1011/1101) is ignored, leaving the byte
            // unchanged (Smepmp rule 4b: no new M-executable
            // regions after lockdown, unless RLB lifts it).
            // An address write is ignored when the address is
            // locked (its own entry, or the next entry locked
            // with A=TOR) and RLB is clear, and is masked to 54
            // bits otherwise. Unimplemented pmpcfg/pmpaddr CSRs
            // ignore writes.
            CSR_PMPCFG0 | CSR_PMPCFG2 => {
                let base = if csr == CSR_PMPCFG0 { 0 } else { 8 };
                let mseccfg = self.mseccfg();
                let rlb = mseccfg & MSECCFG_RLB != 0;
                let mml = mseccfg & MSECCFG_MML != 0;
                let mut cur = self.regs[csr as usize];
                for j in 0..8 {
                    if !rlb && self.pmp_cfg(base + j) & 0x80 != 0 {
                        continue; // locked byte: immutable
                    }
                    let byte = pmp_cfg_byte(value >> (8 * j));
                    // LRWX: L is bit 7, R/W/X are bits 0/1/2.
                    let lrw = ((byte >> 7) << 3)
                        | ((byte & 1) << 2)
                        | (((byte >> 1) & 1) << 1)
                        | ((byte >> 2) & 1);
                    if mml && !rlb && matches!(lrw, 0b1001 | 0b1010 | 0b1011 | 0b1101) {
                        continue; // rule 4b: write ignored
                    }
                    cur = (cur & !(0xff << (8 * j))) | (byte << (8 * j));
                }
                self.regs[csr as usize] = cur;
            }
            0x3a1..=0x3af => {}
            CSR_PMPADDR0..=0x3bf => {
                let i = (csr - CSR_PMPADDR0) as usize;
                if self.mseccfg() & MSECCFG_RLB != 0 || !self.pmp_addr_locked(i) {
                    self.regs[csr as usize] = value & PMPADDR_MASK;
                }
            }
            0x3c0..=0x3ef => {}
            // Smepmp mseccfg: MML and MMWP are sticky (once set,
            // writes cannot clear them until reset). RLB can be
            // cleared at any time; it can be set only while no
            // PMP entry is locked — with RLB=0 and any entry
            // locked (including OFF entries), RLB is locked at
            // 0 and writes to it are ignored (rule 2b). Keeping
            // RLB=1 across a write is always allowed.
            CSR_MSECCFG => {
                let old = self.mseccfg();
                let mut new = old & (MSECCFG_MML | MSECCFG_MMWP);
                new |= value & (MSECCFG_MML | MSECCFG_MMWP);
                let want_rlb = value & MSECCFG_RLB != 0;
                let rlb = if want_rlb && old & MSECCFG_RLB == 0 && self.any_pmp_locked() {
                    false // locked at 0 by an existing locked entry
                } else {
                    want_rlb
                };
                if rlb {
                    new |= MSECCFG_RLB;
                }
                self.regs[CSR_MSECCFG as usize] = new;
            }
            // Trap delegation: only delegatable causes are
            // writable; ecall-from-M, machine interrupts, and
            // reserved bits read as zero.
            CSR_MEDELEG => self.regs[csr as usize] = value & MEDELEG_MASK,
            CSR_MIDELEG => self.regs[csr as usize] = value & MIDELEG_MASK,
            // IALIGN=16: epc bit 0 is read-only zero.
            CSR_MEPC | CSR_SEPC | CSR_VSEPC => self.regs[csr as usize] = value & !1,
            // Read-only in practice: writes are ignored, not faults.
            CSR_MISA | CSR_MHARTID | CSR_MVENDORID | CSR_MARCHID | CSR_MIMPID | CSR_SCOUNTOVF => {}
            // Counters read the live values; writes to the array would be
            // invisible, so ignore them outright.
            CSR_CYCLE | CSR_TIME | CSR_INSTRET => {}
            _ => self.regs[csr as usize] = value,
        }
    }

    /// Set medeleg/mideleg to the OpenSBI-style handoff values
    /// ([`MEDELEG_HANDOFF`] / [`MIDELEG_HANDOFF`]). Applied by the
    /// machine-mode firmware handoff (Round 6b's boot code) — NOT at
    /// reset: a reset CPU leaves both at 0 (every trap to M), which
    /// is what the user-mode emulator relies on (it has no S-mode
    /// handler, so a delegated ECALL-U would strand it in S-mode).
    pub fn apply_handoff_delegation(&mut self) {
        self.regs[CSR_MEDELEG as usize] = MEDELEG_HANDOFF;
        self.regs[CSR_MIDELEG as usize] = MIDELEG_HANDOFF;
    }

    /// Mark the FS field Dirty (an FP instruction touched FP state).
    pub fn set_fs_dirty(&mut self) {
        let cur = self.regs[CSR_MSTATUS as usize];
        self.regs[CSR_MSTATUS as usize] = (cur & !MSTATUS_FS_MASK) | MSTATUS_FS_DIRTY;
    }

    /// Mark the VS field Dirty (a vector instruction touched
    /// vector state). Off stays Off only until software enables
    /// it; Initial/Clean become Dirty on first use, like FS.
    pub fn set_vs_dirty(&mut self) {
        let cur = self.regs[CSR_MSTATUS as usize];
        self.regs[CSR_MSTATUS as usize] = (cur & !MSTATUS_VS_MASK) | MSTATUS_VS_DIRTY;
    }

    /// Raw array read, for tests and for code that needs the stored value
    /// rather than the masked view (e.g. `mstatus` itself).
    pub fn raw(&self, csr: u16) -> u64 {
        self.regs[csr as usize]
    }

    /// The whole raw register array, for snapshots: the stored
    /// values are already masked (see [`CsrFile::write`]), so
    /// restoring them verbatim with [`CsrFile::restore_raw_regs`]
    /// reproduces the file exactly, including the masked views
    /// (`sstatus`/`sie`/`sip`/`fcsr` read back through the same
    /// masks). Counter CSRs (`cycle`/`time`/`instret`) read live
    /// values, so their stored slots are inert.
    pub fn raw_regs(&self) -> [u64; 4096] {
        self.regs
    }

    /// Restore a whole raw register array previously taken with
    /// [`CsrFile::raw_regs`] (snapshot restore only).
    pub fn restore_raw_regs(&mut self, regs: [u64; 4096]) {
        self.regs = regs;
    }

    /// Raw array write, for CPU reset / handoff setup only.
    pub fn raw_write(&mut self, csr: u16, value: u64) {
        self.regs[csr as usize] = value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sstatus_is_masked_view_of_mstatus() {
        let mut csrs = CsrFile::new();
        csrs.raw_write(CSR_MSTATUS, u64::MAX);
        assert_eq!(csrs.read(CSR_SSTATUS, 0, 0, 0), SSTATUS_MASK);
        // Writing sstatus only touches the S bits; M-only bits stay.
        csrs.raw_write(CSR_MSTATUS, 0);
        csrs.write(CSR_SSTATUS, u64::MAX);
        assert_eq!(csrs.raw(CSR_MSTATUS), SSTATUS_MASK);
        csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        csrs.write(CSR_SSTATUS, u64::MAX);
        assert_eq!(csrs.raw(CSR_MSTATUS), MSTATUS_MIE | SSTATUS_MASK);
        // Writing sstatus must not touch the M-only bits.
        csrs.raw_write(CSR_MSTATUS, 0);
        csrs.write(CSR_SSTATUS, 1 << 7); // MPIE is not in sstatus
        assert_eq!(csrs.raw(CSR_MSTATUS), 0);
        // SUM (bit 18) and SPP (bit 8) round-trip through sstatus:
        // the RustOS boot sets SUM this way before loading
        // userspace, and its trap entry reads SPP this way to
        // tell S-mode traps from U-mode ones. The old mask
        // dropped both, which stalled the RustOS boot in a
        // trap-entry loop.
        csrs.raw_write(CSR_MSTATUS, 0);
        csrs.write(CSR_SSTATUS, MSTATUS_SUM | (1 << 8));
        assert_eq!(csrs.raw(CSR_MSTATUS), MSTATUS_SUM | (1 << 8));
        assert_eq!(csrs.read(CSR_SSTATUS, 0, 0, 0), MSTATUS_SUM | (1 << 8));
        // MIE (bit 3) is M-only: not visible in sstatus, and not
        // settable through it (the old mask wrongly included it).
        csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        assert_eq!(csrs.read(CSR_SSTATUS, 0, 0, 0) & MSTATUS_MIE, 0);
        csrs.raw_write(CSR_MSTATUS, 0);
        csrs.write(CSR_SSTATUS, MSTATUS_MIE);
        assert_eq!(csrs.raw(CSR_MSTATUS), 0);
    }

    #[test]
    fn sie_and_sip_masks() {
        let mut csrs = CsrFile::new();
        csrs.raw_write(CSR_MIE, u64::MAX);
        assert_eq!(csrs.read(CSR_SIE, 0, 0, 0), MIP_SSIP | MIP_STIP | MIP_SEIP);
        // Writing sie only touches the S bits.
        csrs.raw_write(CSR_MIE, 0);
        csrs.write(CSR_SIE, u64::MAX);
        assert_eq!(csrs.raw(CSR_MIE), MIP_SSIP | MIP_STIP | MIP_SEIP);
        // M-only bits survive a sie write.
        csrs.raw_write(CSR_MIE, MIP_MSIP | MIP_MTIP | MIP_MEIP);
        csrs.write(CSR_SIE, u64::MAX);
        assert_eq!(
            csrs.raw(CSR_MIE),
            MIP_MSIP | MIP_MTIP | MIP_MEIP | MIP_SSIP | MIP_STIP | MIP_SEIP
        );
        // SIP: only SSIP is stored; STIP/SEIP mirror MIP.
        csrs.raw_write(CSR_MIP, MIP_STIP | MIP_SEIP);
        csrs.write(CSR_SIP, u64::MAX);
        assert_eq!(csrs.raw(CSR_SIP), MIP_SSIP);
        assert_eq!(csrs.read(CSR_SIP, 0, 0, 0), MIP_SSIP | MIP_STIP | MIP_SEIP);
    }

    #[test]
    fn satp_warl_rejects_unsupported_modes() {
        let mut csrs = CsrFile::new();
        // Sv39 accepted.
        csrs.write(CSR_SATP, (8u64 << 60) | 0x1234);
        assert_eq!(csrs.raw(CSR_SATP), (8u64 << 60) | 0x1234);
        // Sv48 (mode 9) accepted; Sv57 (mode 10) ignored — old
        // value stays.
        csrs.write(CSR_SATP, (9u64 << 60) | 0x5678);
        assert_eq!(csrs.raw(CSR_SATP), (9u64 << 60) | 0x5678);
        csrs.write(CSR_SATP, 10u64 << 60);
        assert_eq!(csrs.raw(CSR_SATP), (9u64 << 60) | 0x5678);
        // Bare accepted.
        csrs.write(CSR_SATP, 0);
        assert_eq!(csrs.raw(CSR_SATP), 0);
    }

    #[test]
    fn stimecmp_defaults_to_never_pending_and_mip_stip_is_read_only() {
        let mut csrs = CsrFile::new();
        assert_eq!(csrs.raw(CSR_STIMECMP), u64::MAX);
        csrs.write(CSR_STIMECMP, 1234);
        assert_eq!(csrs.raw(CSR_STIMECMP), 1234);
        // A guest write to mip.STIP is dropped (Sstc: STIP is
        // derived from stimecmp, not stored).
        csrs.write(CSR_MIP, MIP_STIP | MIP_SSIP);
        assert_eq!(csrs.raw(CSR_MIP), MIP_SSIP);
        // scountovf reads 0 and ignores writes.
        assert_eq!(csrs.read(CSR_SCOUNTOVF, 0, 0, 0), 0);
        csrs.write(CSR_SCOUNTOVF, u64::MAX);
        assert_eq!(csrs.read(CSR_SCOUNTOVF, 0, 0, 0), 0);
    }

    #[test]
    fn fcsr_splits_fflags_and_frm() {
        let mut csrs = CsrFile::new();
        csrs.write(CSR_FCSR, 0b101_10011);
        assert_eq!(csrs.raw(CSR_FFLAGS), 0b10011);
        assert_eq!(csrs.raw(CSR_FRM), 0b101);
        assert_eq!(csrs.read(CSR_FCSR, 0, 0, 0), 0b101_10011);
        // Masks: only 5 fflags bits and 3 frm bits survive.
        csrs.write(CSR_FFLAGS, u64::MAX);
        assert_eq!(csrs.raw(CSR_FFLAGS), 0x1f);
        csrs.write(CSR_FRM, u64::MAX);
        assert_eq!(csrs.raw(CSR_FRM), 0x7);
    }

    #[test]
    fn read_only_csrs_ignore_writes() {
        let mut csrs = CsrFile::new();
        csrs.raw_write(CSR_MISA, 0xdead);
        csrs.write(CSR_MISA, 0);
        assert_eq!(csrs.raw(CSR_MISA), 0xdead);
        csrs.raw_write(CSR_MHARTID, 3);
        csrs.write(CSR_MHARTID, 9);
        assert_eq!(csrs.raw(CSR_MHARTID), 3);
    }

    #[test]
    fn counters_read_live_values() {
        let csrs = CsrFile::new();
        assert_eq!(csrs.read(CSR_CYCLE, 111, 222, 333), 111);
        assert_eq!(csrs.read(CSR_TIME, 111, 222, 333), 333);
        assert_eq!(csrs.read(CSR_INSTRET, 111, 222, 333), 222);
    }

    #[test]
    fn hpm_counters_are_storage_with_shadow_reads() {
        let mut csrs = CsrFile::new();
        // mhpmcounter3 and mhpmevent3 are plain M storage.
        csrs.write(CSR_MHPMCOUNTER3, 0xdead_beef);
        assert_eq!(csrs.read(CSR_MHPMCOUNTER3, 0, 0, 0), 0xdead_beef);
        // hpmcounter3 reads back the same value (read-only
        // shadow — writes to it are the CPU's job to fault).
        assert_eq!(csrs.read(CSR_HPMCOUNTER3, 0, 0, 0), 0xdead_beef);
        csrs.write(CSR_MHPMCOUNTER3 + 28, 42); // mhpmcounter31
        assert_eq!(csrs.read(CSR_HPMCOUNTER3 + 28, 0, 0, 0), 42);
        csrs.write(CSR_MHPMEVENT3, 0x1234);
        assert_eq!(csrs.read(CSR_MHPMEVENT3, 0, 0, 0), 0x1234);
        csrs.write(CSR_MHPMEVENT3 + 28, 0x5678); // mhpmevent31
        assert_eq!(csrs.read(CSR_MHPMEVENT3 + 28, 0, 0, 0), 0x5678);
        // scountovf reads 0: non-counting counters never overflow.
        assert_eq!(csrs.read(CSR_SCOUNTOVF, 0, 0, 0), 0);
    }

    #[test]
    fn counter_enables_reset_and_mask() {
        let csrs = CsrFile::new();
        // mcounteren resets to all-ones, scounteren to 0.
        assert_eq!(csrs.read(CSR_MCOUNTEREN, 0, 0, 0), 0xffff_ffff);
        assert_eq!(csrs.read(CSR_SCOUNTEREN, 0, 0, 0), 0);
        // Both are 32-bit: high bits are dropped on write
        // (Sscounterenw: the S-mode bits are writable).
        let mut csrs = csrs;
        csrs.write(CSR_SCOUNTEREN, u64::MAX);
        assert_eq!(csrs.read(CSR_SCOUNTEREN, 0, 0, 0), 0xffff_ffff);
        csrs.write(CSR_MCOUNTEREN, u64::MAX);
        assert_eq!(csrs.read(CSR_MCOUNTEREN, 0, 0, 0), 0xffff_ffff);
    }

    #[test]
    fn fs_dirty_sets_mstatus_fs() {
        let mut csrs = CsrFile::new();
        csrs.set_fs_dirty();
        assert_eq!(csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK, MSTATUS_FS_DIRTY);
    }

    #[test]
    fn handoff_delegation_sets_opensbi_values() {
        // Reset leaves both at 0 (all traps to M).
        let mut csrs = CsrFile::new();
        assert_eq!(csrs.raw(CSR_MEDELEG), 0);
        assert_eq!(csrs.raw(CSR_MIDELEG), 0);
        csrs.apply_handoff_delegation();
        assert_eq!(csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(csrs.raw(CSR_MIDELEG), 0x222);
    }

    #[test]
    fn medeleg_mideleg_writes_are_masked() {
        // Only delegatable causes stick: ecall-from-M (11),
        // machine interrupts, and reserved bits read as zero.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_MEDELEG, u64::MAX);
        assert_eq!(csrs.raw(CSR_MEDELEG), MEDELEG_MASK);
        assert_eq!(csrs.raw(CSR_MEDELEG) & (1 << 11), 0);
        csrs.write(CSR_MIDELEG, u64::MAX);
        assert_eq!(csrs.raw(CSR_MIDELEG), MIDELEG_MASK);
    }

    #[test]
    fn status_sd_bit_is_derived_and_epc_bit0_is_zero() {
        let mut csrs = CsrFile::new();
        // FS=Initial: SD clear. FS=Dirty: SD set on read.
        csrs.write(CSR_MSTATUS, MSTATUS_FS_DIRTY);
        assert_ne!(csrs.read(CSR_MSTATUS, 0, 0, 0) & (1 << 63), 0);
        assert_ne!(csrs.read(CSR_SSTATUS, 0, 0, 0) & (1 << 63), 0);
        csrs.write(CSR_MSTATUS, 1 << 63);
        assert_eq!(csrs.read(CSR_MSTATUS, 0, 0, 0) & (1 << 63), 0);
        // IALIGN=16: epc bit 0 reads zero.
        csrs.write(CSR_MEPC, 0x1001);
        assert_eq!(csrs.raw(CSR_MEPC), 0x1000);
        csrs.write(CSR_SEPC, 0x2001);
        assert_eq!(csrs.raw(CSR_SEPC), 0x2000);
    }

    #[test]
    fn hypervisor_vs_csr_aliasing() {
        // (H, Stage 4): vsstatus is independent masked storage;
        // vsie/vsip are the VS views of mie/mip (shifted down by
        // one); hie/hip are the VS+SGEIP slices of mie/mip|hvip;
        // hvip is plain storage masked to the VS bits.
        let mut csrs = CsrFile::new();
        // vsstatus: masked like sstatus, independent of mstatus.
        let mstatus_before = csrs.raw(CSR_MSTATUS);
        csrs.write(CSR_VSSTATUS, u64::MAX);
        assert_eq!(csrs.read(CSR_VSSTATUS, 0, 0, 0), VSSTATUS_MASK);
        assert_eq!(csrs.raw(CSR_MSTATUS), mstatus_before);
        // vsie writes the VS bits of mie (shifted up by one).
        csrs.write(CSR_VSIE, MIP_SSIP | MIP_STIP | MIP_SEIP);
        assert_eq!(
            csrs.raw(CSR_MIE) & (MIP_VSSIP | MIP_VSTIP | MIP_VSEIP),
            MIP_VSSIP | MIP_VSTIP | MIP_VSEIP
        );
        assert_eq!(csrs.read(CSR_VSIE, 0, 0, 0), MIP_SSIP | MIP_STIP | MIP_SEIP);
        // hie is the VS+SGEIP slice of mie.
        assert_eq!(
            csrs.read(CSR_HIE, 0, 0, 0),
            MIP_VSSIP | MIP_VSTIP | MIP_VSEIP
        );
        csrs.write(CSR_HIE, MIP_SGEIP);
        assert_eq!(csrs.raw(CSR_MIE) & MIP_SGEIP, MIP_SGEIP);
        // vsip only writes VSSIP, via hvip; reads show the
        // VS slice of mip|hvip shifted down.
        csrs.write(CSR_VSIP, MIP_SSIP);
        assert_eq!(csrs.raw(CSR_HVIP) & MIP_VSSIP, MIP_VSSIP);
        assert_eq!(csrs.read(CSR_VSIP, 0, 0, 0) & MIP_SSIP, MIP_SSIP);
        // hvip is masked to the VS bits on write.
        csrs.write(CSR_HVIP, u64::MAX);
        assert_eq!(csrs.raw(CSR_HVIP), HVIP_MASK);
        // hip: VS bits from mip|hvip, plus SGEIP when a guest
        // external interrupt is both pending and enabled.
        csrs.raw_write(CSR_HGEIP, 1);
        csrs.raw_write(CSR_HGEIE, 1);
        assert_eq!(csrs.read(CSR_HIP, 0, 0, 0) & MIP_SGEIP, MIP_SGEIP);
        csrs.raw_write(CSR_HGEIE, 0);
        assert_eq!(csrs.read(CSR_HIP, 0, 0, 0) & MIP_SGEIP, 0);
        // hip/hgeip writes are no-ops (read-only).
        csrs.write(CSR_HIP, u64::MAX);
        csrs.write(CSR_HGEIP, u64::MAX);
        assert_eq!(csrs.raw(CSR_HGEIP), 1);
    }

    #[test]
    fn hypervisor_hstatus_writable_mask() {
        // (H, Stage 4): GVA/SPV/SPVP are trap-set read-only —
        // software writes to them are dropped.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_HSTATUS, u64::MAX);
        assert_eq!(
            csrs.raw(CSR_HSTATUS) & (HSTATUS_GVA | HSTATUS_SPV | HSTATUS_SPVP),
            0
        );
        assert_eq!(csrs.raw(CSR_HSTATUS) & HSTATUS_WRITABLE, HSTATUS_WRITABLE);
        // HU and the VTSR/VTW/VTVM trap controls round-trip.
        csrs.write(
            CSR_HSTATUS,
            HSTATUS_HU | HSTATUS_VTSR | HSTATUS_VTW | HSTATUS_VTVM,
        );
        assert_eq!(
            csrs.raw(CSR_HSTATUS),
            HSTATUS_HU | HSTATUS_VTSR | HSTATUS_VTW | HSTATUS_VTVM
        );
    }

    #[test]
    fn hypervisor_hgatp_vsatp_warl() {
        // (H, Stage 4): only Bare (0), Sv39x4/Sv39 (8), and
        // Sv48x4/Sv48 (9) are accepted; other modes are ignored.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_HGATP, (8u64 << 60) | 12);
        assert_eq!(csrs.raw(CSR_HGATP), (8u64 << 60) | 12);
        csrs.write(CSR_HGATP, (7u64 << 60) | 12);
        assert_eq!(csrs.raw(CSR_HGATP), (8u64 << 60) | 12);
        csrs.write(CSR_VSATP, (9u64 << 60) | 3);
        assert_eq!(csrs.raw(CSR_VSATP), (9u64 << 60) | 3);
        csrs.write(CSR_VSATP, (1u64 << 60) | 3);
        assert_eq!(csrs.raw(CSR_VSATP), (9u64 << 60) | 3);
    }

    #[test]
    fn hypervisor_mstatus_mpv_gva_read_only() {
        // (H, Stage 4): MPV/GVA (bits 39/38) are written by
        // traps into M-mode only; software writes drop them.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_MSTATUS, MSTATUS_MPV | MSTATUS_GVA | MSTATUS_MIE);
        assert_eq!(csrs.raw(CSR_MSTATUS) & (MSTATUS_MPV | MSTATUS_GVA), 0);
        assert_eq!(csrs.raw(CSR_MSTATUS) & MSTATUS_MIE, MSTATUS_MIE);
    }

    #[test]
    fn hypervisor_vstimecmp_and_htimedelta() {
        // (H, Stage 4): vstimecmp resets to never-pending like
        // stimecmp, and htimedelta is plain read/write storage
        // at 0x605 (which is NOT htvec — HS-mode traps use
        // stvec; there is no separate htvec CSR).
        let mut csrs = CsrFile::new();
        assert_eq!(csrs.raw(CSR_VSTIMECMP), u64::MAX);
        assert_eq!(CSR_HTIMEDELTA, 0x605);
        csrs.write(CSR_HTIMEDELTA, 0x1234_5678_9abc_def0);
        assert_eq!(csrs.read(CSR_HTIMEDELTA, 0, 0, 0), 0x1234_5678_9abc_def0);
        csrs.write(CSR_VSTIMECMP, 100);
        assert_eq!(csrs.raw(CSR_VSTIMECMP), 100);
    }

    #[test]
    fn pmp_rv64_even_cfg_only_and_warl() {
        // (Stage 8, PMP): on RV64 entries 0-7 live in pmpcfg0
        // and entries 8-15 in pmpcfg2; the odd pmpcfg CSRs do
        // not exist (the illegal-instruction trap for them is
        // in Cpu::execute_csr — here they read 0 / ignore
        // writes, like any unimplemented CSR slot).
        let mut csrs = CsrFile::new();
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0), 0);
        assert_eq!(csrs.read(CSR_PMPCFG2, 0, 0, 0), 0);
        // All-ones write: only L/A/X/W/R survive per byte —
        // 0x9f per byte (L + A bits 4:3 + X/W/R); bits 6:5 are
        // reserved and read 0.
        csrs.write(CSR_PMPCFG0, u64::MAX);
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0), 0x9f9f_9f9f_9f9f_9f9f);
        csrs.write(CSR_PMPCFG2, u64::MAX);
        assert_eq!(csrs.read(CSR_PMPCFG2, 0, 0, 0), 0x9f9f_9f9f_9f9f_9f9f);
        // Odd pmpcfg1 and the pmpcfg for entries 16-23 read 0.
        assert_eq!(csrs.read(0x3a1, 0, 0, 0), 0);
        assert_eq!(csrs.read(0x3a4, 0, 0, 0), 0);
        csrs.write(0x3a1, u64::MAX);
        csrs.write(0x3a4, u64::MAX);
        assert_eq!(csrs.read(0x3a1, 0, 0, 0), 0);
        assert_eq!(csrs.read(0x3a4, 0, 0, 0), 0);
        // The R=0,W=1 combination is stored as written: it is
        // reserved while mseccfg.MML=0, but encodes a
        // Shared-Region rule when MML=1 (Smepmp), so it must
        // not be clamped away.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_PMPCFG0, 0x02); // entry 0: W only
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0), 0x02);
        csrs.write(CSR_PMPCFG0, 0x1a); // entry 0: A=NAPOT, W only
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0), 0x1a);
        // pmpaddr is masked to 54 bits; pmpaddr16+ read 0.
        csrs.write(CSR_PMPADDR0, u64::MAX);
        assert_eq!(csrs.read(CSR_PMPADDR0, 0, 0, 0), PMPADDR_MASK);
        assert_eq!(csrs.read(0x3c0, 0, 0, 0), 0);
        csrs.write(0x3c0, u64::MAX);
        assert_eq!(csrs.read(0x3c0, 0, 0, 0), 0);
    }

    #[test]
    fn pmp_locked_entries_are_immutable() {
        // (Stage 8, PMP): a locked config byte and its address
        // cannot be written; other bytes in the same CSR can.
        let mut csrs = CsrFile::new();
        // Entry 0's address, written while it is unlocked.
        csrs.write(CSR_PMPADDR0, 0x1234);
        assert_eq!(csrs.read(CSR_PMPADDR0, 0, 0, 0), 0x1234);
        // Lock entry 0 (L, A=OFF); entry 1 unlocked NAPOT RWX.
        csrs.write(CSR_PMPCFG0, 0x80 | (0x1f << 8));
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0), 0x80 | (0x1f << 8));
        // Clearing the config register must not change entry 0's
        // locked byte — but entry 1's byte is writable and takes
        // the new value.
        csrs.write(CSR_PMPCFG0, 0x00);
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0) & 0xff, 0x80);
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0) >> 8 & 0xff, 0x00);
        // Entry 0's address is locked too now.
        csrs.write(CSR_PMPADDR0, 0x9999);
        assert_eq!(csrs.read(CSR_PMPADDR0, 0, 0, 0), 0x1234);
        // A locked TOR entry also locks the previous address.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_PMPADDR0, 0x100);
        csrs.write(CSR_PMPCFG0, 0x88 << 8); // entry 1: L + TOR
        csrs.write(CSR_PMPADDR0, 0x200); // previous addr: locked
        assert_eq!(csrs.read(CSR_PMPADDR0, 0, 0, 0), 0x100);
        csrs.write(CSR_PMPADDR0 + 1, 0x300); // entry 1's own addr
        assert_eq!(csrs.read(CSR_PMPADDR0 + 1, 0, 0, 0), 0);
    }

    #[test]
    fn pmp_firmware_grant() {
        // The firmware grant: entry 0 unlocked NAPOT RWX over
        // the whole address space; mseccfg stays 0, so the
        // guest sees legacy PMP behaviour.
        let mut csrs = CsrFile::new();
        csrs.apply_firmware_pmp();
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0), PMP_FIRMWARE_CFG);
        assert_eq!(csrs.read(CSR_PMPADDR0, 0, 0, 0), PMPADDR_MASK);
        assert_eq!(csrs.pmp_cfg(0), 0x1f);
        assert!(!csrs.pmp_addr_locked(0));
        assert_eq!(csrs.mseccfg(), 0);
    }

    #[test]
    fn smepmp_mseccfg_sticky_bits_and_warl() {
        // Smepmp: mseccfg resets to 0; only MML/MMWP/RLB are
        // writable (bit 8 USEED is Zkr, not implemented, and
        // reads 0 like every reserved bit).
        let mut csrs = CsrFile::new();
        assert_eq!(csrs.read(CSR_MSECCFG, 0, 0, 0), 0);
        csrs.write(CSR_MSECCFG, u64::MAX);
        assert_eq!(csrs.read(CSR_MSECCFG, 0, 0, 0), MSECCFG_MASK);
        // MML and MMWP are sticky: writing 0 cannot clear
        // them. RLB can be cleared at any time.
        csrs.write(CSR_MSECCFG, 0);
        assert_eq!(csrs.read(CSR_MSECCFG, 0, 0, 0), MSECCFG_MML | MSECCFG_MMWP);
        // Each sticky bit also sticks on its own.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_MSECCFG, MSECCFG_MML);
        csrs.write(CSR_MSECCFG, MSECCFG_MMWP);
        assert_eq!(csrs.read(CSR_MSECCFG, 0, 0, 0), MSECCFG_MML | MSECCFG_MMWP);
    }

    #[test]
    fn smepmp_rlb_locked_out_by_locked_entry() {
        // Smepmp rule 2b: with RLB=0 and any entry locked
        // (including an OFF entry), RLB is locked at 0.
        let mut csrs = CsrFile::new();
        // Lock entry 3 (L set, A=OFF — a disabled entry).
        csrs.write(CSR_PMPCFG0, 0x80 << 24);
        csrs.write(CSR_MSECCFG, MSECCFG_RLB);
        assert_eq!(csrs.mseccfg() & MSECCFG_RLB, 0);
        // With no locked entries RLB can be set, cleared, and
        // set again.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_MSECCFG, MSECCFG_RLB);
        assert_eq!(csrs.mseccfg() & MSECCFG_RLB, MSECCFG_RLB);
        csrs.write(CSR_MSECCFG, 0);
        assert_eq!(csrs.mseccfg() & MSECCFG_RLB, 0);
        csrs.write(CSR_MSECCFG, MSECCFG_RLB);
        assert_eq!(csrs.mseccfg() & MSECCFG_RLB, MSECCFG_RLB);
        // Locking an entry while RLB=1 does not clear RLB,
        // and keeping RLB=1 across a write is allowed; but
        // once cleared with a locked entry present, it is
        // locked out.
        csrs.write(CSR_PMPCFG0, 0x80);
        csrs.write(CSR_MSECCFG, MSECCFG_RLB);
        assert_eq!(csrs.mseccfg() & MSECCFG_RLB, MSECCFG_RLB);
        csrs.write(CSR_MSECCFG, 0);
        csrs.write(CSR_MSECCFG, MSECCFG_RLB);
        assert_eq!(csrs.mseccfg() & MSECCFG_RLB, 0);
    }

    #[test]
    fn smepmp_rlb_makes_locked_entries_editable() {
        // With RLB=1, locked config bytes and addresses
        // (including a locked TOR entry's previous address)
        // can be edited; clearing RLB locks them again.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_MSECCFG, MSECCFG_RLB);
        csrs.write(CSR_PMPADDR0, 0x100);
        csrs.write(CSR_PMPADDR0 + 1, 0x200);
        // Entry 0: locked NAPOT RWX. Entry 1: locked TOR RWX.
        csrs.write(CSR_PMPCFG0, 0x9f | (0x8f << 8));
        // Both locked, but RLB=1: edits land.
        csrs.write(CSR_PMPADDR0, 0x300); // own addr + TOR lower bound
        assert_eq!(csrs.read(CSR_PMPADDR0, 0, 0, 0), 0x300);
        csrs.write(CSR_PMPADDR0 + 1, 0x400);
        assert_eq!(csrs.read(CSR_PMPADDR0 + 1, 0, 0, 0), 0x400);
        csrs.write(CSR_PMPCFG0, 0x1f); // unlock entry 0, clear entry 1
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0), 0x1f);
        // Re-lock entry 0, clear RLB: immutable again, and
        // RLB is now locked out.
        csrs.write(CSR_PMPCFG0, 0x9f);
        csrs.write(CSR_MSECCFG, 0);
        csrs.write(CSR_PMPCFG0, 0);
        assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0) & 0xff, 0x9f);
        csrs.write(CSR_PMPADDR0, 0x999);
        assert_eq!(csrs.read(CSR_PMPADDR0, 0, 0, 0), 0x300);
        csrs.write(CSR_MSECCFG, MSECCFG_RLB);
        assert_eq!(csrs.mseccfg() & MSECCFG_RLB, 0);
    }

    #[test]
    fn smepmp_mml_rejects_new_m_executable_rules() {
        // Smepmp rule 4b: while MML=1 and RLB=0, pmpcfg byte
        // writes creating an M-mode-only or locked
        // Shared-Region rule with execute permission
        // (LRWX = 1001/1010/1011/1101) are ignored.
        // Byte = L<<7 | A<<3 | X<<2 | W<<1 | R, A=NAPOT (3).
        let byte = |lrwx: u8| -> u64 {
            let l = (lrwx >> 3) & 1;
            let r = (lrwx >> 2) & 1;
            let w = (lrwx >> 1) & 1;
            let x = lrwx & 1;
            ((l << 7) | (3 << 3) | (x << 2) | (w << 1) | r) as u64
        };
        for lrw in [0b1001u8, 0b1010, 0b1011, 0b1101] {
            let mut csrs = CsrFile::new();
            csrs.write(CSR_MSECCFG, MSECCFG_MML);
            csrs.write(CSR_PMPCFG0, byte(lrw));
            assert_eq!(
                csrs.read(CSR_PMPCFG0, 0, 0, 0) & 0xff,
                0,
                "LRWX {lrw:04b} must be rejected under MML"
            );
            // RLB lifts the restriction (set RLB before any
            // entry locks; MML is already sticky-set).
            let mut csrs = CsrFile::new();
            csrs.write(CSR_MSECCFG, MSECCFG_MML | MSECCFG_RLB);
            csrs.write(CSR_PMPCFG0, byte(lrw));
            assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0) & 0xff, byte(lrw));
            // With MML=0 the same write is a legacy locked
            // executable rule and is accepted.
            let mut csrs = CsrFile::new();
            csrs.write(CSR_PMPCFG0, byte(lrw));
            assert_eq!(csrs.read(CSR_PMPCFG0, 0, 0, 0) & 0xff, byte(lrw));
        }
        // Non-executable locked rules and S/U-only executable
        // rules are still addable under MML.
        let mut csrs = CsrFile::new();
        csrs.write(CSR_MSECCFG, MSECCFG_MML);
        for (i, lrw) in [0b1000u8, 0b1100, 0b1110, 0b1111, 0b0001, 0b0101, 0b0111]
            .iter()
            .enumerate()
        {
            csrs.write(CSR_PMPCFG0, byte(*lrw) << (8 * i));
            assert_eq!(
                (csrs.read(CSR_PMPCFG0, 0, 0, 0) >> (8 * i)) & 0xff,
                byte(*lrw),
                "LRWX {lrw:04b} must be accepted under MML"
            );
        }
    }
}
