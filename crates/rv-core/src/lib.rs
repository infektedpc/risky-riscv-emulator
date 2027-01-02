//! `rv-core` — the RV64 CPU core for `rv64-emu`.
//!
//! Pure Rust, zero dependencies. Round 1 implemented RV64I and Zicsr;
//! Round 3 adds the M and A extensions and RVC (compressed
//! instructions); Round 4a adds the F extension (single-precision
//! floating point): a table-driven decoder ([`decode`], plus
//! [`expand_compressed`] for 16-bit instructions), the CSR file
//! ([`CsrFile`]), a flat identity-mapped memory bus ([`FlatMemory`]),
//! and the CPU itself ([`Cpu`]).
//!
//! The core is seeded from the proven `rv64emu` core
//! (`riscv-emulator-android/crates/rv64emu/`), which booted a real
//! Debian kernel and had 17 CPU bugs found and fixed in the process.
//! The fixes that apply here are carried over (see the module docs in
//! `csr.rs` and `decode.rs`); F/D slot into the same decoder and
//! executor in Round 4. One deliberate difference: MULH/MULHSU use
//! architecturally correct signed semantics — the proven core
//! zero-extended both operands (MULHU semantics for both); see
//! `ROUNDLOG.md`.

//!
//! Front ends: the GUI (`rv64-emu-gui`) and the CLI (`rv-cli`)
//! never touch this crate's internals directly for system
//! guests — they drive `rv-devices`' system runner, which owns
//! the [`Cpu`]s. User-mode guests reach the CPU through
//! `rv-linux-user`. Debug and Performance panes read CPU state
//! through those runners' status snapshots, so what the UI
//! shows is always the architectural state, never a copy.
pub mod cpu;
pub mod csr;
pub mod decode;
pub mod ir;
pub mod jit;
pub mod mmu;
pub mod vector;
pub mod versions;

pub use cpu::{Cpu, PrivilegeMode, RunOutcome, StepOutcome};
pub use csr::{
    CsrFile, CSR_CYCLE, CSR_FCSR, CSR_FFLAGS, CSR_FRM, CSR_HCOUNTEREN, CSR_HEDELEG, CSR_HENVCFG,
    CSR_HGATP, CSR_HGEIE, CSR_HGEIP, CSR_HIE, CSR_HIP, CSR_HSTATUS, CSR_HTIMEDELTA, CSR_HTINST,
    CSR_HTVAL, CSR_HVIP, CSR_INSTRET, CSR_MARCHID, CSR_MCAUSE, CSR_MCOUNTEREN, CSR_MCOUNTINHIBIT,
    CSR_MCYCLE, CSR_MEDELEG, CSR_MENVCFG, CSR_MEPC, CSR_MHARTID, CSR_MIDELEG, CSR_MIE, CSR_MIMPID,
    CSR_MINSTRET, CSR_MIP, CSR_MISA, CSR_MSCRATCH, CSR_MSECCFG, CSR_MSTATUS, CSR_MTVAL, CSR_MTVEC,
    CSR_MVENDORID, CSR_PMPADDR0, CSR_PMPCFG0, CSR_PMPCFG2, CSR_SATP, CSR_SCAUSE, CSR_SCOUNTEREN,
    CSR_SCOUNTOVF, CSR_SENVCFG, CSR_SEPC, CSR_SIE, CSR_SIP, CSR_SSCRATCH, CSR_SSTATUS,
    CSR_STIMECMP, CSR_STVAL, CSR_STVEC, CSR_TIME, CSR_VCSR, CSR_VL, CSR_VLENB, CSR_VSATP,
    CSR_VSCAUSE, CSR_VSEPC, CSR_VSIE, CSR_VSIP, CSR_VSSCRATCH, CSR_VSSTATUS, CSR_VSTART,
    CSR_VSTIMECMP, CSR_VSTVAL, CSR_VSTVEC, CSR_VTYPE, CSR_VXRM, CSR_VXSAT, GEILEN, HEDELEG_MASK,
    HGEIE_MASK, HGEIP_MASK, HIE_MASK, HSTATUS_GVA, HSTATUS_HU, HSTATUS_HUPMM_MASK,
    HSTATUS_HUPMM_SHIFT, HSTATUS_SPV, HSTATUS_SPVP, HSTATUS_VTSR, HSTATUS_VTVM, HSTATUS_VTW,
    HSTATUS_WRITABLE, HVIP_MASK, MEDELEG_HANDOFF, MIDELEG_HANDOFF, MIP_MEIP, MIP_MSIP, MIP_MTIP,
    MIP_SEIP, MIP_SGEIP, MIP_SSIP, MIP_STIP, MIP_VSEIP, MIP_VSSIP, MIP_VSTIP, MSTATUS_FS_DIRTY,
    MSTATUS_FS_MASK, MSTATUS_FS_OFF, MSTATUS_FS_SHIFT, MSTATUS_GVA, MSTATUS_MIE, MSTATUS_MPIE,
    MSTATUS_MPP_MASK, MSTATUS_MPP_SHIFT, MSTATUS_MPV, MSTATUS_MXR, MSTATUS_SIE, MSTATUS_SPIE,
    MSTATUS_SPP_SHIFT, MSTATUS_SUM, MSTATUS_TW, MSTATUS_VS_DIRTY, MSTATUS_VS_MASK, MSTATUS_VS_OFF,
    MSTATUS_VS_SHIFT, MSTATUS_WRITABLE, PMPADDR_MASK, PMPCFG_BYTE_MASK, PMP_COUNT,
    PMP_FIRMWARE_CFG, SSTATUS_MASK, SSTATUS_WRITABLE, VSSTATUS_MASK,
};
pub use decode::{
    decode, expand_compressed, extract_fields, sext, sext32, CsrOp, CsrSrc, Fields, Instruction,
};
pub use ir::{block_raw_words, lower_block, IrBlock, IrInstr, IrOp};
pub use jit::{
    jit_backend_available, JitCache, JitDiffDivergence, JitDiffRegister, JitExit, JitState,
    JitStats, JIT_CACHE_SIZE,
};
pub use mmu::{
    amo_apply16, amo_apply32, amo_apply64, amo_apply8, pmp_entries_from_csrs, pmp_match_range,
    AmoOp, BlockInfo, Decoded, FlatMemory, MemoryBus, Perms, PmpEntry, PteStep, PteWalk,
    Sv39Memory, Trap, TrapKind, Watchpoint, WatchpointHit, WatchpointKind, BLOCK_INSTRS, CHAIN_MAX,
    PMP_ENTRIES,
};
pub use vector::{make_vtype, parse_vtype, VectorState, ELEN, VLEN, VLENB};
pub use versions::{
    version_report, EMULATOR_NAME, EMULATOR_VERSION, ISA_BASELINE, ISA_EXTENSIONS,
    PMP_NOT_IMPLEMENTED, PMP_SPEC, PRIVILEGED_NOT_IMPLEMENTED, PRIVILEGED_SPEC, RVA_STATUS,
    SBI_IMPLEMENTED, SBI_NOT_IMPLEMENTED, SBI_SPEC,
};
