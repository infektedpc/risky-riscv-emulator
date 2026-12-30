//! RV64IMAFD CPU: architectural state and execution.
//!
//! Ported from the proven `rv64emu` core
//! (`riscv-emulator-android/crates/rv64emu/src/cpu.rs`), RV64IMAFD +
//! Zicsr. The D port carries the same fixes Round 4a made to the F
//! port: the FMA opcode mapping (0x47 negates c, 0x4b negates a, 0x4f
//! negates both — the proven core negated the wrong operand and read
//! fmt off the opcode), rm-aware conversions (the proven core always
//! truncated), live fflags, and bit-op FSGNJ (the proven core used
//! float arithmetic). FMV.D.X (0x79, rs2 0) IS implemented
//! (Stage 2 — it is a real D instruction; the reserved rs2=2
//! form traps), alongside FLI.D (rs2 1, Zfa).
//!
//! Pure semantics: [`Cpu::step`] returns a [`StepOutcome`]; no I/O
//! happens inside instruction handlers. Traps are *taken* (Round 6a):
//! a synchronous exception writes `*epc` / `*cause` / `*tval`, saves
//! the interrupted privilege in MPP/SPP, and jumps to `*tvec` (direct
//! for exceptions, vectored for interrupts); `medeleg` / `mideleg`
//! delegate to S-mode when the current privilege is below the target.
//! Interrupts are checked at instruction boundaries, in the spec
//! priority order. Sv39 translation lives in the bus
//! ([`Sv39Memory`](crate::mmu::Sv39Memory)); the CPU pushes
//! satp/privilege/SUM/MXR into it at the top of every step.
//
//! Compressed instructions (RVC) fetch in 16-bit halves: IALIGN=16,
//! so any 2-byte-aligned pc is a valid fetch address and a 32-bit
//! instruction may start on a 2-byte boundary. A compressed
//! instruction expands to its 32-bit equivalent (`decode::
//! expand_compressed`) and executes with a 2-byte fall-through.

use crate::csr::{
    CsrFile, CSR_FCSR, CSR_FFLAGS, CSR_FRM, CSR_HCOUNTEREN, CSR_HEDELEG, CSR_HENVCFG, CSR_HGATP,
    CSR_HGEIE, CSR_HGEIP, CSR_HIDELEG, CSR_HIE, CSR_HIP, CSR_HSTATUS, CSR_HTIMEDELTA, CSR_HTINST,
    CSR_HTVAL, CSR_HVIP, CSR_MCAUSE, CSR_MCOUNTEREN, CSR_MCOUNTINHIBIT, CSR_MCYCLE, CSR_MEDELEG,
    CSR_MEPC, CSR_MIDELEG, CSR_MIE, CSR_MINSTRET, CSR_MIP, CSR_MISA, CSR_MSTATUS, CSR_MTINST,
    CSR_MTVAL, CSR_MTVAL2, CSR_MTVEC, CSR_SATP, CSR_SCAUSE, CSR_SCOUNTEREN, CSR_SENVCFG, CSR_SEPC,
    CSR_SIE, CSR_SIP, CSR_SSCRATCH, CSR_SSTATUS, CSR_STIMECMP, CSR_STVAL, CSR_STVEC, CSR_VCSR,
    CSR_VL, CSR_VLENB, CSR_VSATP, CSR_VSCAUSE, CSR_VSEPC, CSR_VSIE, CSR_VSIP, CSR_VSSCRATCH,
    CSR_VSSTATUS, CSR_VSTART, CSR_VSTIMECMP, CSR_VSTVAL, CSR_VSTVEC, CSR_VTYPE, CSR_VXRM,
    CSR_VXSAT, HSTATUS_GVA, HSTATUS_HU, HSTATUS_HUPMM_SHIFT, HSTATUS_SPV, HSTATUS_SPVP,
    HSTATUS_VTSR, HSTATUS_VTVM, HSTATUS_VTW, MCOUNTINHIBIT_CY, MCOUNTINHIBIT_IR, MIE_MASK,
    MIP_MEIP, MIP_MSIP, MIP_MTIP, MIP_SEIP, MIP_SGEIP, MIP_SSIP, MIP_STIP, MIP_VSEIP, MIP_VSSIP,
    MIP_VSTIP, MSTATUS_FS_MASK, MSTATUS_FS_OFF, MSTATUS_GVA, MSTATUS_MIE, MSTATUS_MPIE,
    MSTATUS_MPP_MASK, MSTATUS_MPP_SHIFT, MSTATUS_MPRV, MSTATUS_MPV, MSTATUS_MXR, MSTATUS_SIE,
    MSTATUS_SPIE, MSTATUS_SPP_SHIFT, MSTATUS_SUM, MSTATUS_TSR, MSTATUS_TVM, MSTATUS_TW,
    MSTATUS_VS_MASK, MSTATUS_VS_OFF,
};
use crate::decode::{CsrOp, CsrSrc, Instruction};
use crate::mmu::{
    is_block_terminator, pmp_entries_from_csrs, AmoOp, BlockInfo, MemoryBus, Trap, TrapKind,
    BLOCK_INSTRS, CHAIN_MAX,
};
use crate::vector::{parse_vtype, VectorState, VLENB};

/// Privilege modes (WARL encoding: U=0, S=1, M=3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PrivilegeMode {
    User = 0,
    Supervisor = 1,
    Machine = 3,
}

/// Outcome of a single [`Cpu::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// One instruction executed.
    Ran,
    /// A synchronous exception was raised and taken: `*epc` /
    /// `*cause` / `*tval` are written and `pc` is now the handler
    /// (`*tvec`). The faulting instruction did not retire.
    Trapped(Trap),
    /// ECALL executed and taken as a trap (like any other exception:
    /// `*epc` is the ECALL's own address, `*cause` is 8/9/11 by mode,
    /// `*tval` is 0, `pc` is now the handler). The ECALL retired.
    Ecall(TrapKind),
    /// EBREAK executed and taken as a trap (`*cause` 3, `*tval` the
    /// EBREAK's address, `pc` now the handler). The EBREAK retired.
    Ebreak,
    /// An interrupt was taken at this instruction boundary: `*epc` is
    /// the next instruction to execute, `*cause` is the interrupt
    /// code (interrupt bit clear here; bit 63 set in the CSR), `pc`
    /// is now the handler. No instruction retired.
    Interrupt(u64),
    /// The CPU is asleep in WFI: no enabled pending interrupt has
    /// arrived, so no instruction executed or retired.
    Waiting,
    /// JIT + diff found its first disagreement. The divergent
    /// instruction was not committed, the CPU is halted at its
    /// pc, and the structured report is in
    /// [`Cpu::jit_diff_divergence`].
    JitDiffDiverged,
    /// The CPU is halted; `step()` is a no-op.
    Halted,
}

/// Outcome of [`Cpu::run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunOutcome {
    /// Ran the requested number of steps.
    Completed,
    /// Stopped on a trap (already taken: `pc` is the handler).
    Trapped(Trap),
    /// Stopped on an ECALL (already taken as a trap).
    Ecall(TrapKind),
    /// Stopped on an EBREAK (already taken as a trap).
    Ebreak,
    /// Stopped on a taken interrupt.
    Interrupted(u64),
    /// Stopped because the CPU fell asleep in WFI.
    Waiting,
    /// Stopped on the first JIT + diff disagreement; see
    /// [`Cpu::jit_diff_divergence`].
    JitDiffDiverged,
    /// The CPU halted.
    Halted,
}

/// Result of executing one decoded instruction.
enum ExecResult {
    /// Continue at this PC.
    Next(u64),
    /// ECALL from the current privilege mode.
    Ecall(TrapKind),
    /// EBREAK.
    Ebreak,
}

pub struct Cpu<B: MemoryBus> {
    /// Integer registers; x0 is hardwired to 0 (see [`Cpu::set_reg`]).
    pub regs: [u64; 32],
    /// Floating-point registers, raw bits. f32 values are NaN-boxed
    /// (see [`Cpu::set_f32`]); f64 values are stored raw
    /// (see [`Cpu::set_f64`]).
    pub fregs: [u64; 32],
    /// Vector state (RVV 1.0, Stage 3): 32 x 128-bit registers
    /// plus vstart/vl/vtype/vxsat/vxrm. The live `vl`/`vtype`
    /// values are also the vector CSRs' values (see
    /// [`Cpu::execute_vector_csr`]).
    pub vec: VectorState,
    pub pc: u64,
    pub privilege: PrivilegeMode,
    /// Virtualization mode (H, Stage 4): true when executing
    /// in a guest (VS/VU). `privilege` stays the nominal
    /// privilege (Supervisor for VS, User for VU); `virt`
    /// plus `privilege` together name the mode. Set by
    /// SRET (from `hstatus`.SPV) and MRET (from
    /// `mstatus`.MPV), cleared on traps into M/HS.
    pub virt: bool,
    /// Set by an HLV/HSV access that faults: the trap it
    /// causes writes a guest virtual address to `stval`,
    /// so `hstatus`.GVA must be 1 even though V=0 at trap
    /// time. Consumed (cleared) by `take_trap`.
    pub hlv_trap_gva: bool,
    /// This hart's id (0 for a single-hart CPU; the system runner
    /// sets it per hart). It names this CPU in the shared bus's
    /// LR/SC reservation registry and in SBI calls (TIME/IPI/HSM),
    /// and it is what `mhartid` reads. `Cpu::new` leaves it 0.
    pub hart_id: usize,
    /// LR/SC reservation address (used in Round 3; present now).
    pub reservation: Option<u64>,
    pub csrs: CsrFile,
    pub bus: B,
    pub cycles: u64,
    pub instret: u64,
    pub halted: bool,
    /// Profiling counter: `decode()` calls in `step_inner` (one
    /// per retired-or-trapped instruction today; a decode cache
    /// makes it less than one per instruction).
    pub decode_calls: u64,
    /// Set by WFI: the CPU is asleep until an enabled pending
    /// interrupt arrives (see [`Cpu::step`]).
    pub wfi: bool,
    /// Inline block loop (Tier 1b Stage B, chained in Stage 6):
    /// when true, `step_inner` retires up to [`CHAIN_MAX`]
    /// instructions in one `step()` call, chaining blocks at
    /// control transfers. Default false — the system runner's
    /// `run()` enables it for bulk runs; single-stepping
    /// (`step_hart`) and `--trace` leave it off so one step
    /// still means one instruction.
    pub block_enabled: bool,
    /// JIT (Stage 9, DBT): when true *and* `block_enabled`,
    /// `step_inner` tries to run each fetched block natively
    /// before falling back to the interpreter for that block.
    /// Default false — the `--jit` CLI flag enables it. The
    /// compiled blocks live in `jit_cache`; the interpreter
    /// is always the fallback, and single-stepping / tracing
    /// never use the JIT (blocks are off there anyway).
    pub jit_enabled: bool,
    /// JIT + diff lockstep checking: when true *and*
    /// `jit_enabled` *and* `block_enabled`, every native
    /// instruction is budgeted singly and shadow-executed
    /// through the interpreter from the same pre-state;
    /// exit pc and all GPRs must agree. Fallback blocks run
    /// the identical interpreter path and are not checked.
    /// Default false; plain JIT/interpreter execution does
    /// not pay for the harness when this is off.
    pub jit_diff_enabled: bool,
    /// Native instructions checked by JIT + diff since the
    /// last load/reset/restore, including a divergent one.
    pub jit_diff_checked: u64,
    /// First JIT + diff disagreement, if any. Kept after the
    /// guest stops so frontends can show the last report
    /// until the next load/reset/restore clears it.
    pub jit_diff_divergence: Option<crate::jit::JitDiffDivergence>,
    /// Test-only fault injection: XOR this mask into the
    /// named GPR of the native result before comparison, so
    /// tests can prove the harness catches a corrupted JIT
    /// result. Never present in non-test builds.
    #[cfg(test)]
    pub jit_diff_fault: Option<(usize, u64)>,
    /// Compiled-block cache for the JIT (Stage 9). Empty and
    /// unused unless `jit_enabled`.
    pub jit_cache: crate::jit::JitCache,
    /// Instructions attempted by the last `step()` call (retired
    /// ones plus, at most, one trapped/ecall/ebreak one): 0 for a
    /// halted step, 1 for a single instruction / trap / wait /
    /// interrupt, N for a block that retired N, K+1 for a block
    /// that retired K then trapped. The runner's step accounting
    /// (`note_steps`, `run_sequential`, `run_parallel`) advances
    /// by this, not by 1, so `mtime` (derived from hart steps)
    /// stays exact across blocks.
    pub retired_this_step: u64,
}

/// Whether executing `instr` must end a block after it retires.
/// Delegates to [`is_block_terminator`] in mmu.rs, which the
/// block builder uses too, so the two cannot drift apart.
fn block_terminates(instr: &Instruction) -> bool {
    is_block_terminator(instr)
}

impl<B: MemoryBus> Cpu<B> {
    pub fn new(bus: B) -> Self {
        let mut csrs = CsrFile::new();
        // misa: MXL=2 (64-bit) | A | B | C | D | F | H | I | M | S | U | V.
        // (Stage 2: the B bit was missing even though Zba/Zbb/Zbs
        // are implemented — the DTB claims them, so misa must too.)
        // (Stage 3: the V bit, 1 << 21, for RVV 1.0.)
        // (Stage 4: the H bit, 1 << 7, for the hypervisor extension.)
        let misa: u64 = (2u64 << 62)
            | (1 << 0)
            | (1 << 1)
            | (1 << 2)
            | (1 << 3)
            | (1 << 5)
            | (1 << 7)
            | (1 << 8)
            | (1 << 12)
            | (1 << 18)
            | (1 << 20)
            | (1 << 21);
        csrs.raw_write(CSR_MISA, misa);
        Self {
            regs: [0; 32],
            fregs: [0; 32],
            vec: VectorState::new(),
            pc: 0,
            privilege: PrivilegeMode::Machine,
            virt: false,
            hlv_trap_gva: false,
            hart_id: 0,
            reservation: None,
            csrs,
            bus,
            cycles: 0,
            instret: 0,
            halted: false,
            wfi: false,
            decode_calls: 0,
            block_enabled: false,
            jit_enabled: false,
            jit_diff_enabled: false,
            jit_diff_checked: 0,
            jit_diff_divergence: None,
            #[cfg(test)]
            jit_diff_fault: None,
            jit_cache: crate::jit::JitCache::new(),
            retired_this_step: 0,
        }
    }

    /// Clear JIT + diff session state for a fresh load,
    /// reset, or snapshot restore. The enabled flag is not
    /// touched: engine selection belongs to the frontend /
    /// system runner and is re-derived before bulk runs.
    pub fn reset_jit_diff_state(&mut self) {
        self.jit_diff_checked = 0;
        self.jit_diff_divergence = None;
        #[cfg(test)]
        {
            self.jit_diff_fault = None;
        }
    }

    /// Clear only a stored JIT + diff report, keeping the
    /// checked count. Used when a hart is freshly started
    /// mid-load (HSM / non-retentive resume): the count is
    /// since-load evidence, but a previous incarnation's
    /// divergence must not be reported as this one's.
    pub fn clear_jit_diff_divergence(&mut self) {
        self.jit_diff_divergence = None;
    }

    /// Read an integer register (x0 reads 0).
    pub fn reg(&self, i: usize) -> u64 {
        if i == 0 {
            0
        } else {
            self.regs[i]
        }
    }

    /// Write an integer register (writes to x0 are ignored).
    pub fn set_reg(&mut self, i: usize, value: u64) {
        if i != 0 {
            self.regs[i] = value;
        }
    }

    /// The packed `fcsr` view (fflags + frm).
    pub fn fcsr(&self) -> u64 {
        self.csrs
            .read(CSR_FCSR, self.cycles, self.instret, self.time_value())
    }

    /// The TIME CSR value: the shared CLINT mtime when the bus has
    /// one (a system bus — every hart reads the same clock, so a
    /// deadline armed from `time` can never land behind `mtime`),
    /// else this hart's own cycle counter (a private / user-mode
    /// bus has no CLINT; `time` == `cycles` there, as before).
    pub fn time_value(&self) -> u64 {
        self.bus.shared_time().unwrap_or(self.cycles)
    }

    /// Advance `mcycle`/`cycle` by `n`, unless `mcountinhibit`.CY
    /// freezes it. Every cycle increment in the step paths goes
    /// through here so the inhibit cannot be bypassed by one
    /// path (block/JIT/single) drifting from the others. Host
    /// resyncs that assign `cycles` outright (WFI wake / hart
    /// start in the system runner, snapshot restore) are not
    /// increments and still land — `cycle` there tracks `mtime`.
    fn add_cycles(&mut self, n: u64) {
        if self.csrs.raw(CSR_MCOUNTINHIBIT) & MCOUNTINHIBIT_CY == 0 {
            self.cycles = self.cycles.wrapping_add(n);
        }
    }

    /// Advance `minstret`/`instret` by `n`, unless
    /// `mcountinhibit`.IR freezes it. See [`Cpu::add_cycles`].
    /// Note the runner's own step accounting uses
    /// `retired_this_step`, not this counter, so `mtime` and
    /// budgets keep moving while IR is inhibited.
    fn add_instret(&mut self, n: u64) {
        if self.csrs.raw(CSR_MCOUNTINHIBIT) & MCOUNTINHIBIT_IR == 0 {
            self.instret = self.instret.wrapping_add(n);
        }
    }

    /// Read an FP register as f32: if the register is not
    /// NaN-boxed (upper 32 bits not all 1s), the value read is
    /// the canonical NaN. (Stage 2: the old code returned the raw
    /// low 32 bits, so fsgnj.s on a register filled by fmv.d.x
    /// with a non-boxed pattern gave the wrong value — riscv-tests
    /// move test 40.)
    pub fn f32_of(&self, i: usize) -> f32 {
        if self.fregs[i] & 0xffff_ffff_0000_0000 == 0xffff_ffff_0000_0000 {
            f32::from_bits(self.fregs[i] as u32)
        } else {
            F32_QNAN
        }
    }

    /// Read an FP register as f64 (raw bits).
    pub fn f64_of(&self, i: usize) -> f64 {
        f64::from_bits(self.fregs[i])
    }

    /// Store an f32, NaN-boxed: upper 32 bits all 1s. This is the
    /// proven core's exact convention — a canonical NaN `0x7fc00000`
    /// boxes to `0xffff_ffff_7fc00000`.
    pub fn set_f32(&mut self, i: usize, value: f32) {
        self.fregs[i] = (value.to_bits() as u64) | 0xffff_ffff_0000_0000;
        self.csrs.set_fs_dirty();
    }

    /// Store an f64 (raw bits).
    pub fn set_f64(&mut self, i: usize, value: f64) {
        self.fregs[i] = value.to_bits();
        self.csrs.set_fs_dirty();
    }

    /// Read an FP register as f16 bits: if the register is not
    /// NaN-boxed (upper 48 bits not all 1s), the value read is
    /// the canonical half NaN (0x7e00). Same rule as `f32_of`.
    pub fn f16_of(&self, i: usize) -> u16 {
        if self.fregs[i] & 0xffff_ffff_ffff_0000 == 0xffff_ffff_ffff_0000 {
            self.fregs[i] as u16
        } else {
            F16_QNAN_BITS
        }
    }

    /// Store a half, NaN-boxed: upper 48 bits all 1s.
    pub fn set_f16(&mut self, i: usize, bits: u16) {
        self.fregs[i] = 0xffff_ffff_ffff_0000 | bits as u64;
        self.csrs.set_fs_dirty();
    }

    /// Convert an exact finite value (as [`Parts`]) to f16 bits
    /// under rounding mode `rm`, returning the bits plus the
    /// fflags the conversion would set (OF+NX on overflow —
    /// delivered infinity, or MAX under a directed mode when the
    /// exact magnitude reaches 65536; UF+NX when an inexact
    /// result is subnormal or zero; NX when rounding changed the
    /// value). Pure: FROUND.H reuses it without the conversion
    /// flags (FROUND sets at most NV, and NX only for FROUNDNX).
    fn f16_convert_parts(p: Parts, rm: u32) -> (u16, u64) {
        use std::cmp::Ordering::*;
        let sign = if p.neg { 0x8000u16 } else { 0 };
        if p.mant == 0 {
            return (sign, 0);
        }
        // Drop `shift` low bits of `mant`: (kept, inexact,
        // remainder against half an ulp of the kept value).
        let round_shift = |mant: u128, shift: i32| -> (u128, bool, std::cmp::Ordering) {
            if shift <= 0 {
                return (mant << (-shift) as u32, false, Less);
            }
            if shift > 127 {
                // Remainder is the whole mantissa, far below half.
                return (0, mant != 0, Less);
            }
            let kept = mant >> shift;
            let rem = mant & ((1u128 << shift) - 1);
            let half = 1u128 << (shift - 1);
            (kept, rem != 0, rem.cmp(&half))
        };
        // Whether rounding increases the magnitude.
        let up = |kept: u128, inexact: bool, rem_cmp: std::cmp::Ordering| -> bool {
            match rm {
                1 => false,
                2 => p.neg && inexact,
                3 => !p.neg && inexact,
                4 => rem_cmp != Less,
                _ => rem_cmp == Greater || (rem_cmp == Equal && kept & 1 == 1),
            }
        };
        let bl = 128 - p.mant.leading_zeros() as i32;
        let mut e = p.exp + bl - 1; // unbiased exponent of the top bit
        if e > 15 {
            // Exact magnitude at least 65536 = MAX + 1 ulp.
            let toward_zero = rm == 1 || (rm == 2 && !p.neg) || (rm == 3 && p.neg);
            let bits = if toward_zero {
                sign | 0x7bff
            } else {
                sign | 0x7c00
            };
            return (bits, FF_OF | FF_NX);
        }
        if e >= -14 {
            // Normal half: keep 11 mantissa bits (implicit + 10).
            let (mut kept, inexact, rem_cmp) = round_shift(p.mant, bl - 11);
            if up(kept, inexact, rem_cmp) {
                kept += 1;
                if kept == 2048 {
                    kept = 1024;
                    e += 1;
                    if e > 15 {
                        return (sign | 0x7c00, FF_OF | FF_NX);
                    }
                }
            }
            (
                sign | (((e + 15) as u16) << 10) | (kept as u16 & 0x3ff),
                if inexact { FF_NX } else { 0 },
            )
        } else {
            // Subnormal half (or zero): value = k * 2^-24.
            let (mut k, inexact, rem_cmp) = round_shift(p.mant, -(p.exp + 24));
            if up(k, inexact, rem_cmp) {
                k += 1;
            }
            if k == 0 {
                (sign, if inexact { FF_UF | FF_NX } else { 0 })
            } else if k >= 1024 {
                // Rounded up to the smallest normal: not tiny
                // after rounding, so NX only.
                (sign | (1 << 10), if inexact { FF_NX } else { 0 })
            } else {
                (sign | k as u16, if inexact { FF_UF | FF_NX } else { 0 })
            }
        }
    }

    /// Convert f32 to f16 bits (FCVT.H.S) under `rm`: any NaN
    /// canonicalizes (NV only if signaling), infinity and zero
    /// copy across, finite values go through the exact-parts
    /// core.
    fn f16_convert_f32(a: f32, rm: u32) -> (u16, u64) {
        if a.is_nan() {
            let flags = if f32_is_signaling_nan(a) { FF_NV } else { 0 };
            return (F16_QNAN_BITS, flags);
        }
        if a.is_infinite() {
            return (if a < 0.0 { 0xfc00 } else { 0x7c00 }, 0);
        }
        Self::f16_convert_parts(f64_parts128(a as f64), rm)
    }

    /// Convert f64 to f16 bits (FCVT.H.D) under `rm`, directly
    /// from the f64 parts — no f32 intermediate, so no double
    /// rounding.
    fn f16_convert_f64(a: f64, rm: u32) -> (u16, u64) {
        if a.is_nan() {
            let flags = if f64_is_signaling_nan(a) { FF_NV } else { 0 };
            return (F16_QNAN_BITS, flags);
        }
        if a.is_infinite() {
            return (if a < 0.0 { 0xfc00 } else { 0x7c00 }, 0);
        }
        Self::f16_convert_parts(f64_parts128(a), rm)
    }

    /// Convert f32 to f16 bits (FCVT.H.S), setting fflags from
    /// [`Self::f16_convert_f32`].
    fn fcvt_f16_from_f32(&mut self, a: f32, rm: u32) -> u16 {
        let (bits, flags) = Self::f16_convert_f32(a, rm);
        if flags != 0 {
            self.set_fflags(flags);
        }
        bits
    }

    /// Convert f64 to f16 bits (FCVT.H.D), setting fflags from
    /// [`Self::f16_convert_f64`].
    fn fcvt_f16_from_f64(&mut self, a: f64, rm: u32) -> u16 {
        let (bits, flags) = Self::f16_convert_f64(a, rm);
        if flags != 0 {
            self.set_fflags(flags);
        }
        bits
    }

    /// Execute one instruction (fetch, decode, execute), taking any
    /// trap or interrupt. Returns [`StepOutcome::Halted`] if the CPU
    /// is already halted.
    ///
    /// Fetch is in 16-bit halves: a halfword with low bits `!= 0b11`
    /// is a compressed instruction (expanded, executed with a 2-byte
    /// fall-through); otherwise the second half is fetched and the
    /// two halves form a 32-bit instruction. Any synchronous
    /// exception — fetch fault, illegal instruction, ECALL/EBREAK, or
    /// an execution trap — is *taken* (see [`Cpu::take_trap`):
    /// `*epc` / `*cause` / `*tval` written, `pc` redirected to
    /// `*tvec`) and clears the LR/SC reservation. A pending enabled
    /// interrupt is taken at the instruction boundary instead of
    /// executing (see [`Cpu::check_interrupts`]). While `wfi` is set
    /// the CPU sleeps: it returns [`StepOutcome::Waiting`] until an
    /// enabled pending interrupt arrives.
    pub fn step(&mut self) -> StepOutcome {
        if self.halted {
            self.retired_this_step = 0;
            return StepOutcome::Halted;
        }
        // Stage 7 (GDB watchpoints): a hit from the previous
        // step was already consumed by the caller (the GDB
        // serve loop reads it before stepping again); drop it
        // here so a hit can only ever describe the step that
        // just ran, never a stale one from an earlier step.
        self.bus.clear_watch_hit();
        self.add_cycles(1);
        // A translating bus (Sv39) needs this step's satp / privilege
        // / SUM / MXR before the first fetch.
        self.sync_vm_state();
        if self.wfi {
            // Wake on an enabled pending interrupt (mip & mie); if
            // none, stay asleep without executing (or retiring) an
            // instruction.
            if self.pending_enabled_interrupt() {
                self.wfi = false;
            } else {
                self.retired_this_step = 1;
                return StepOutcome::Waiting;
            }
        }
        if let Some(cause) = self.check_interrupts() {
            self.clear_reservation();
            self.retired_this_step = 1;
            return StepOutcome::Interrupt(cause);
        }
        let pc = self.pc;
        // IALIGN=16 with RVC: any 2-byte-aligned pc is a valid fetch
        // address; odd pcs still fault.
        if !pc.is_multiple_of(2) {
            self.clear_reservation();
            let trap = Trap::new(TrapKind::InstructionAddressMisaligned, pc);
            self.take_trap(trap, pc);
            self.retired_this_step = 1;
            return StepOutcome::Trapped(trap);
        }
        let outcome = self.step_inner(pc);
        if !matches!(outcome, StepOutcome::Ran) {
            self.clear_reservation();
        }
        outcome
    }

    fn step_inner(&mut self, pc: u64) -> StepOutcome {
        // Single-step path (block loop off, e.g. `step_hart` and
        // `--trace`): exactly one instruction, as before.
        if !self.block_enabled {
            return self.step_single(pc);
        }
        // Block chaining (Stage 6): when `block_enabled`, retire
        // up to CHAIN_MAX instructions in one `step()` call by
        // fetching one decoded block at a time from the bus
        // (cached in the bus's block table on a hit) and, when a
        // block ends with a control transfer, jumping straight
        // to the successor block at its target instead of
        // returning to the dispatcher. A block ends at the cap,
        // at a block-terminating instruction (CSR write, fence,
        // WFI, MRET/SRET, vector op), or at a trap/ecall/ebreak.
        // A pending interrupt is checked at every block
        // boundary, so chaining never delays one by more than
        // one block. One cycle per attempted instruction
        // (`step()` added the first); `retired_this_step`
        // counts attempted instructions for the runner's step
        // accounting.
        let mut buf = [crate::mmu::Decoded {
            instr: Instruction::Illegal(0),
            raw: 0,
            len: 2,
            cached: false,
        }; BLOCK_INSTRS];
        let mut retired: u64 = 0;
        let mut attempted: u64 = 0;
        let mut cur_pc = pc;
        loop {
            // Interrupt check at each block boundary (not only
            // at the step cap): break out so `step()` takes it
            // on the next call, at most one block late.
            if retired > 0 && self.pending_enabled_interrupt() {
                break;
            }
            if retired >= CHAIN_MAX {
                break;
            }
            let info: BlockInfo = match self.bus.fetch_block(cur_pc, &mut buf) {
                Ok(info) => info,
                Err(trap) => {
                    if attempted > 0 {
                        self.add_cycles(1);
                    }
                    self.take_trap(trap, cur_pc);
                    self.retired_this_step = retired + 1;
                    return StepOutcome::Trapped(trap);
                }
            };
            if info.len == 0 {
                // Empty block with no fault (e.g. a zero-length
                // build): do not spin — treat as a trap-free
                // end of chaining for this step.
                if let Some((fault_pc, trap)) = info.fault {
                    if attempted > 0 {
                        self.add_cycles(1);
                    }
                    self.take_trap(trap, fault_pc);
                    self.retired_this_step = retired + 1;
                    return StepOutcome::Trapped(trap);
                }
                break;
            }
            // JIT (Stage 9): try to run this block natively
            // before interpreting it. The fetched block is
            // already validated by the block cache (epochs /
            // generation), and the JIT cache additionally
            // checks the raw instruction words, so a compiled
            // block can only ever run for these exact bytes.
            // A JIT block contains no memory/CSR/FP/vector
            // access, so it cannot trap, cannot hit a
            // watchpoint, and its only effects are register
            // writes and the exit pc. On any decline (not
            // IR-lowerable, no native backend, zero retired)
            // the interpreter below runs the block instead.
            // `decode_calls` is counted the same way as in
            // the interpreter loop, so `--stats` stays
            // comparable between the two engines.
            if self.jit_enabled {
                let diff = self.jit_diff_enabled;
                let pre_regs = self.regs;
                let decoded0 = buf[0];
                let mut state = crate::jit::JitState::new(self.regs, cur_pc);
                // The JIT call may retire at most the rest
                // of this step's CHAIN_MAX budget (see
                // jit.rs: the native code exits on budget).
                // JIT + diff budgets exactly one instruction:
                // native code checks the budget at every
                // instruction label, so the checked unit is
                // one instruction and a divergence is
                // attributed to that instruction, not merely
                // to its block.
                let budget = if diff { 1 } else { CHAIN_MAX - retired };
                if let Some(exit) = self
                    .jit_cache
                    .run_block(&mut state, &buf, &info, cur_pc, budget)
                {
                    if exit.retired > 0 {
                        if diff {
                            if !decoded0.cached {
                                self.decode_calls += 1;
                            }
                            state.regs[0] = 0;
                            #[cfg(test)]
                            if let Some((reg, mask)) = self.jit_diff_fault {
                                if reg < 32 {
                                    state.regs[reg] ^= mask;
                                }
                            }
                            let checked_before = self.jit_diff_checked;
                            self.jit_diff_checked = self.jit_diff_checked.wrapping_add(1);
                            let instret_before = self.instret;
                            // Shadow-execute the same decoded
                            // instruction through the
                            // interpreter from the identical
                            // pre-state. Lowered integer
                            // ALU/control ops have no memory,
                            // CSR, FP, or vector effects, so
                            // pc + GPRs are the complete
                            // observable result to compare.
                            self.regs = pre_regs;
                            self.regs[0] = 0;
                            self.pc = cur_pc;
                            let (interpreter_pc, interpreter_outcome) = match self.execute(
                                decoded0.instr,
                                cur_pc,
                                decoded0.raw,
                                decoded0.len,
                            ) {
                                Ok(ExecResult::Next(next_pc)) => (next_pc, "next".to_string()),
                                Ok(ExecResult::Ecall(kind)) => (cur_pc, format!("ecall {kind:?}")),
                                Ok(ExecResult::Ebreak) => (cur_pc, "ebreak".to_string()),
                                Err(trap) => (
                                    cur_pc,
                                    format!("trap {:?} tval {:#x}", trap.kind, trap.tval),
                                ),
                            };
                            let mut interpreter_regs = self.regs;
                            interpreter_regs[0] = 0;
                            let registers: Vec<crate::jit::JitDiffRegister> = (0..32)
                                .filter(|&index| state.regs[index] != interpreter_regs[index])
                                .map(|index| crate::jit::JitDiffRegister {
                                    index,
                                    jit: state.regs[index],
                                    interpreter: interpreter_regs[index],
                                })
                                .collect();
                            if exit.retired != 1
                                || exit.pc != interpreter_pc
                                || interpreter_outcome != "next"
                                || !registers.is_empty()
                            {
                                // Stop cleanly on the first
                                // disagreement, with the
                                // divergent instruction not
                                // committed.
                                self.regs = pre_regs;
                                self.regs[0] = 0;
                                self.pc = cur_pc;
                                self.halted = true;
                                self.jit_diff_divergence = Some(crate::jit::JitDiffDivergence {
                                    hart: self.hart_id,
                                    pc: cur_pc,
                                    raw: decoded0.raw,
                                    len: decoded0.len,
                                    instruction: decoded0.instr,
                                    jit_pc: exit.pc,
                                    interpreter_pc,
                                    jit_retired: exit.retired,
                                    interpreter_outcome,
                                    registers,
                                    checked_before,
                                    instret_before,
                                });
                                if attempted > 0 {
                                    self.add_cycles(1);
                                }
                                self.retired_this_step = retired + 1;
                                return StepOutcome::JitDiffDiverged;
                            }
                            // Agreement: commit the identical
                            // architectural result (the
                            // interpreter shadow state).
                            self.regs = interpreter_regs;
                            self.pc = interpreter_pc;
                            self.add_instret(1);
                            if attempted > 0 {
                                self.add_cycles(1);
                            }
                            attempted += 1;
                            retired += 1;
                            cur_pc = interpreter_pc;
                            if retired >= CHAIN_MAX {
                                break;
                            }
                            continue;
                        }
                        for decoded in buf.iter().take(info.len) {
                            if !decoded.cached {
                                self.decode_calls += 1;
                            }
                        }
                        self.regs = state.regs;
                        self.regs[0] = 0;
                        self.pc = exit.pc;
                        self.add_instret(exit.retired);
                        // `step()` already counted one cycle
                        // for the first instruction of the
                        // step; every further attempted
                        // instruction costs one more.
                        let extra = exit.retired - if attempted == 0 { 1 } else { 0 };
                        self.add_cycles(extra);
                        attempted += exit.retired;
                        retired += exit.retired;
                        cur_pc = exit.pc;
                        if retired >= CHAIN_MAX {
                            break;
                        }
                        continue;
                    }
                }
            }
            // Execute the block's instructions in order. The
            // block was built as fall-through instructions
            // ending (at most) in one control transfer, so
            // `next_pc` is the fall-through for every instr
            // except possibly the last.
            let retired_before_block = retired;
            let mut stop_chaining = info.ends_terminator;
            let mut block_fault: Option<(u64, Trap)> = None;
            for decoded in buf.iter().take(info.len) {
                let decoded = *decoded;
                if !decoded.cached {
                    self.decode_calls += 1;
                }
                let (instr, raw, len) = (decoded.instr, decoded.raw, decoded.len);
                let instr_pc = cur_pc;
                if attempted > 0 {
                    self.add_cycles(1);
                }
                attempted += 1;
                match self.execute(instr, instr_pc, raw, len) {
                    Ok(ExecResult::Next(next_pc)) => {
                        self.pc = next_pc;
                        self.add_instret(1);
                        retired += 1;
                        cur_pc = next_pc;
                        // Stage 7 (GDB watchpoints): a data access
                        // in this instruction hit a watchpoint —
                        // stop chaining here, after the triggering
                        // instruction has retired (pc already
                        // points at the next instruction, as a
                        // real watchpoint stop does). The serve
                        // loop reads the latched hit and reports
                        // it; the rest of the block never runs.
                        if self.bus.watch_hit().is_some() {
                            stop_chaining = true;
                            break;
                        }
                        if block_terminates(&instr) {
                            stop_chaining = true;
                            break;
                        }
                        if next_pc != instr_pc.wrapping_add(len) {
                            // Control transfer: this was the
                            // block's last instruction; the
                            // outer loop chains to the block
                            // at `next_pc`.
                            break;
                        }
                        if retired >= CHAIN_MAX {
                            break;
                        }
                    }
                    Ok(ExecResult::Ecall(kind)) => {
                        self.add_instret(1);
                        let trap = Trap::new(kind, 0);
                        self.take_trap(trap, instr_pc);
                        self.retired_this_step = retired + 1;
                        return StepOutcome::Ecall(kind);
                    }
                    Ok(ExecResult::Ebreak) => {
                        self.add_instret(1);
                        let trap = Trap::new(TrapKind::Breakpoint, instr_pc);
                        self.take_trap(trap, instr_pc);
                        self.retired_this_step = retired + 1;
                        return StepOutcome::Ebreak;
                    }
                    Err(trap) => {
                        self.take_trap(trap, instr_pc);
                        self.retired_this_step = retired + 1;
                        return StepOutcome::Trapped(trap);
                    }
                }
            }
            // A fetch fault part-way through the block: take it
            // only once the whole fetched prefix has executed,
            // in order. If the inner loop broke early (CHAIN_MAX
            // mid-block), the fault waits for a later step, when
            // the block is re-fetched and the remaining prefix
            // instructions execute first.
            if retired == retired_before_block + info.len as u64 {
                if let Some((fault_pc, trap)) = info.fault {
                    block_fault = Some((fault_pc, trap));
                }
            }
            if let Some((fault_pc, trap)) = block_fault {
                if attempted > 0 {
                    self.add_cycles(1);
                }
                self.take_trap(trap, fault_pc);
                self.retired_this_step = retired + 1;
                return StepOutcome::Trapped(trap);
            }
            if stop_chaining || retired >= CHAIN_MAX {
                break;
            }
            // Otherwise chain: `cur_pc` is the successor
            // block's start (fall-through, or the control
            // transfer's target) — fetch it next iteration.
        }
        self.retired_this_step = retired;
        StepOutcome::Ran
    }

    /// One instruction, no blocks: the pre-Stage-6
    /// `step_inner` for `block_enabled == false` (single
    /// stepping and `--trace` — one step still means one
    /// instruction). Fetch + decode in one bus call (a
    /// translating bus serves this from its decode cache; a
    /// plain bus fetches and decodes inline). `cached`
    /// reports whether `decode()` ran, so the profiling
    /// counter counts real decodes only.
    fn step_single(&mut self, pc: u64) -> StepOutcome {
        let decoded = match self.bus.fetch_decoded(pc) {
            Ok(d) => d,
            Err(trap) => {
                self.take_trap(trap, pc);
                self.retired_this_step = 1;
                return StepOutcome::Trapped(trap);
            }
        };
        if !decoded.cached {
            self.decode_calls += 1;
        }
        let (instr, raw, len) = (decoded.instr, decoded.raw, decoded.len);
        match self.execute(instr, pc, raw, len) {
            Ok(ExecResult::Next(next_pc)) => {
                self.pc = next_pc;
                self.add_instret(1);
                self.retired_this_step = 1;
                StepOutcome::Ran
            }
            Ok(ExecResult::Ecall(kind)) => {
                self.add_instret(1);
                let trap = Trap::new(kind, 0);
                self.take_trap(trap, pc);
                self.retired_this_step = 1;
                StepOutcome::Ecall(kind)
            }
            Ok(ExecResult::Ebreak) => {
                self.add_instret(1);
                let trap = Trap::new(TrapKind::Breakpoint, pc);
                self.take_trap(trap, pc);
                self.retired_this_step = 1;
                StepOutcome::Ebreak
            }
            Err(trap) => {
                self.take_trap(trap, pc);
                self.retired_this_step = 1;
                StepOutcome::Trapped(trap)
            }
        }
    }

    /// Run up to `max_steps` instructions, stopping early on any
    /// trap, ECALL, EBREAK, interrupt, WFI sleep, or halt. Traps are
    /// already taken when the run stops, so the caller can inspect
    /// `*epc` / `*cause` / `*tval` and `pc` (the handler). A
    /// full-system loop that keeps executing through traps should
    /// call [`Cpu::step`] directly instead.
    pub fn run(&mut self, max_steps: u64) -> RunOutcome {
        for _ in 0..max_steps {
            match self.step() {
                StepOutcome::Ran => {}
                StepOutcome::Trapped(trap) => return RunOutcome::Trapped(trap),
                StepOutcome::Ecall(kind) => return RunOutcome::Ecall(kind),
                StepOutcome::Ebreak => return RunOutcome::Ebreak,
                StepOutcome::Interrupt(cause) => return RunOutcome::Interrupted(cause),
                StepOutcome::Waiting => return RunOutcome::Waiting,
                StepOutcome::JitDiffDiverged => return RunOutcome::JitDiffDiverged,
                StepOutcome::Halted => return RunOutcome::Halted,
            }
        }
        RunOutcome::Completed
    }

    // ------------------------------------------------------------------
    // Traps and interrupts (Round 6a). Ported from the proven core's
    // `take_trap` / `take_interrupt` / `check_interrupts`, with two
    // deliberate fixes:
    // * Interrupts are taken when the current privilege is *below*
    //   the target's, regardless of the target's global enable bit
    //   (the proven core required MIE/SIE in S/U mode too). The
    //   spec rule: an interrupt is taken when its target privilege
    //   is above the current one, or equal to it with xIE set.
    // * SSIP written through `sip` feeds the pending set (see
    //   `effective_mip`); the proven core's check read raw MIP only,
    //   so an SSIP set via sip never fired.
    // ------------------------------------------------------------------

    /// Effective privilege for loads/stores: when MPRV (mstatus
    /// bit 17) is set and the hart is in M-mode, data accesses
    /// use MPP's privilege instead of M. MPP=2 is reserved and
    /// reads as U here, matching `mret`. Fetches are never
    /// affected (the MMU takes the data privilege only for
    /// loads/stores). (Stage 2: MPRV was unimplemented, which
    /// broke riscv-tests napot and si dirty — an M-mode guest
    /// with MPRV=1/MPP=S stored to a virtual address bare.)
    pub fn data_privilege(&self) -> u64 {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        if mstatus & MSTATUS_MPRV != 0 && self.privilege == PrivilegeMode::Machine {
            let mpp = (mstatus & MSTATUS_MPP_MASK) >> MSTATUS_MPP_SHIFT;
            if mpp == 2 {
                0
            } else {
                mpp
            }
        } else {
            self.privilege as u64
        }
    }

    /// Effective virtualization mode for loads/stores (H,
    /// Stage 4): when MPRV=1 in M-mode, an explicit access
    /// uses `mstatus`.MPV as its virtualization mode and MPP
    /// as its nominal privilege. Otherwise the current V.
    pub fn data_virt(&self) -> bool {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        if mstatus & MSTATUS_MPRV != 0 && self.privilege == PrivilegeMode::Machine {
            mstatus & MSTATUS_MPV != 0
        } else {
            self.virt
        }
    }

    /// Push the current satp / privilege / SUM / MXR into the bus so
    /// a translating bus (Sv39) sees this step's state. Also pushes
    /// the pointer-masking modes (Ssnpm): `senvcfg`.PMM
    /// (U/VU) and `henvcfg`.PMM (VS), bits 33:32, only 0b10
    /// (PMLEN 7) masks (`menvcfg`.PMM is Smnpm, unimplemented
    /// and read-only zero, so S/HS is never masked). And the
    /// data privilege (MPRV):
    /// pushed after `set_vm_state`, which resets it to the current
    /// privilege, so the MPRV value is the one that sticks.
    /// (H, Stage 4): also pushes the hypervisor state
    /// (`hgatp`/`vsatp`/V) so the bus's two-stage translation
    /// tracks it, and uses the VS status bits (vsstatus SUM/MXR)
    /// for guest accesses — the HS-level bits must not leak into
    /// a guest's translation.
    fn sync_vm_state(&mut self) {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        let virt = self.data_virt();
        let (sum, mxr) = if virt {
            let vs = self.csrs.raw(CSR_VSSTATUS);
            (vs & MSTATUS_SUM != 0, vs & MSTATUS_MXR != 0)
        } else {
            (mstatus & MSTATUS_SUM != 0, mstatus & MSTATUS_MXR != 0)
        };
        // The privilege pushed here is the *current* privilege:
        // it governs instruction fetch, which MPRV never
        // affects. The MPRV effective privilege for loads/stores
        // is pushed separately below. (Passing `data_privilege`
        // here translated M-mode fetches as MPP through satp
        // whenever MPRV was set, faulting every fetch of
        // unmapped code — riscv-tests napot/dirty crawled
        // through their trap handlers to the step budget.)
        self.bus
            .set_vm_state(self.csrs.raw(CSR_SATP), self.privilege as u64, sum, mxr);
        self.bus.set_data_privilege(self.data_privilege());
        self.bus.set_hypervisor_state(
            self.csrs.raw(CSR_HGATP),
            self.csrs.raw(CSR_VSATP),
            virt,
            mstatus & MSTATUS_MXR != 0,
        );
        self.bus.set_pmm(
            (self.csrs.raw(CSR_SENVCFG) >> 32) & 3,
            (self.csrs.raw(CSR_HENVCFG) >> 32) & 3,
        );
        // PMP (Stage 8): pushed on every step, like the VM
        // state above — a PMP CSR write is visible to the next
        // access, and the bus flushes its caches on a change.
        self.bus
            .set_pmp(&pmp_entries_from_csrs(&self.csrs), self.csrs.mseccfg());
    }

    /// Push a one-off bus state for a hypervisor load/store
    /// (HLV/HSV, Stage 4): the guest's translation (vsatp +
    /// hgatp, V=1), with the effective privilege from
    /// `hstatus`.SPVP (VS when SPVP=1, VU when SPVP=0).
    /// `vsstatus`.SUM applies instead of the HS-level SUM
    /// bit, and HS-level `sstatus`.MXR applies to both
    /// stages (it is the G-stage MXR; the first stage uses
    /// `vsstatus`.MXR, pushed via `set_vm_state`). MPRV is
    /// overridden by HLV/HSV. Pointer masking (Ssnpm)
    /// follows the effective privilege — VS uses
    /// `henvcfg`.PMM, VU uses `senvcfg`.PMM — except when
    /// the HLV/HSV itself executes in U-mode (HU=1) at VU:
    /// there `senvcfg` holds the U-mode PMM, so
    /// `hstatus`.HUPMM supplies the VU setting instead.
    /// Call [`Cpu::sync_vm_state`] afterwards to restore
    /// the normal state.
    fn sync_hlv_state(&mut self) {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        let hstatus = self.csrs.raw(CSR_HSTATUS);
        let vsstatus = self.csrs.raw(CSR_VSSTATUS);
        let eff_priv = if hstatus & HSTATUS_SPVP != 0 { 1 } else { 0 };
        self.bus.set_vm_state(
            self.csrs.raw(CSR_SATP),
            eff_priv,
            vsstatus & MSTATUS_SUM != 0,
            vsstatus & MSTATUS_MXR != 0,
        );
        self.bus.set_data_privilege(eff_priv);
        self.bus.set_hypervisor_state(
            self.csrs.raw(CSR_HGATP),
            self.csrs.raw(CSR_VSATP),
            true,
            mstatus & MSTATUS_MXR != 0,
        );
        // HUPMM replaces senvcfg.PMM only for a U-mode
        // HLV/HSV at VU effective privilege (see above);
        // the bus still sees it as the U/VU PMM slot.
        let pmm_u = if eff_priv == 0 && self.privilege == PrivilegeMode::User {
            (hstatus >> HSTATUS_HUPMM_SHIFT) & 3
        } else {
            (self.csrs.raw(CSR_SENVCFG) >> 32) & 3
        };
        self.bus
            .set_pmm(pmm_u, (self.csrs.raw(CSR_HENVCFG) >> 32) & 3);
        self.bus
            .set_pmp(&pmp_entries_from_csrs(&self.csrs), self.csrs.mseccfg());
    }

    /// Pending interrupts: raw MIP, plus SSIP from the SIP register
    /// (sip.SSIP is the writable supervisor software-interrupt
    /// pending bit; mip.SSIP mirrors it), plus STIP derived from
    /// Sstc (`time >= stimecmp`). The derived bit survives the
    /// system runner overwriting the raw STIP bit, and it is what
    /// makes a guest that arms `stimecmp` directly (rather than
    /// through SBI TIME) actually get its timer interrupt.
    /// (H, Stage 4): plus the VS timer — VSTIP is derived from
    /// `vstimecmp` against the guest's time (`time +
    /// htimedelta`) — and the injected VS bits from `hvip`.
    fn effective_mip(&self) -> u64 {
        let stip = if self.csrs.raw(CSR_STIMECMP) <= self.time_value() {
            MIP_STIP
        } else {
            0
        };
        let vstip = if self.csrs.raw(CSR_VSTIMECMP)
            <= self
                .time_value()
                .wrapping_add(self.csrs.raw(CSR_HTIMEDELTA))
        {
            MIP_VSTIP
        } else {
            0
        };
        // Guest external interrupts: SGEIP from hgeip&hgeie,
        // VSEIP from the hgeip bit hstatus.VGEIN selects.
        // (Previously hip showed SGEIP but it never reached
        // here, so the interrupt could not be taken.)
        let sgeip = if self.csrs.guest_external_sgeip() {
            MIP_SGEIP
        } else {
            0
        };
        let vseip = if self.csrs.guest_external_vseip() {
            MIP_VSEIP
        } else {
            0
        };
        self.csrs.raw(CSR_MIP)
            | (self.csrs.raw(CSR_SIP) & MIP_SSIP)
            | (self.csrs.raw(CSR_HVIP) & (MIP_VSSIP | MIP_VSTIP | MIP_VSEIP))
            | stip
            | vstip
            | sgeip
            | vseip
    }

    /// True when any interrupt is both pending and enabled
    /// (mip & mie). This is the WFI wake condition: it does not
    /// require the interrupt to be takeable right now (e.g. in
    /// M-mode with MIE=0, WFI still wakes — it just resumes without
    /// taking the interrupt).
    fn pending_enabled_interrupt(&self) -> bool {
        self.effective_mip() & self.csrs.raw(CSR_MIE) != 0
    }

    /// Drop this hart's LR/SC reservation, in the CPU and in the
    /// shared bus's registry (a trap, interrupt, or SC ends the
    /// reservation; a stale registry entry would let a later SC
    /// consult a dead reservation).
    pub fn clear_reservation(&mut self) {
        self.reservation = None;
        self.bus.clear_reservation(self.hart_id);
    }

    /// Set or clear pending-interrupt bits in MIP (the hook the CLINT
    /// drives in Round 6b: MTIP when mtime reaches mtimecmp, MSIP
    /// for IPIs; the PLIC drives MEIP/SEIP). `mask` is one or more
    /// `MIP_*` bits.
    pub fn set_interrupt_pending(&mut self, mask: u64, pending: bool) {
        let mip = self.csrs.raw(CSR_MIP);
        self.csrs
            .raw_write(CSR_MIP, if pending { mip | mask } else { mip & !mask });
    }

    /// Take a synchronous exception: write `*epc` / `*cause` /
    /// `*tval`, save the interrupted privilege in MPP/SPP, save the
    /// interrupt-enable bit in MPIE/SPIE and clear it, switch to M
    /// (or S if delegated), and jump to `*tvec` (direct — exceptions
    /// never use the vectored offset). `instr_pc` is the faulting
    /// instruction's address — for ECALL/EBREAK too: the handler
    /// advances `*epc` past the instruction before returning.
    ///
    /// (H, Stage 4): three targets. A trap from a guest (V=1)
    /// whose cause is delegated by both `medeleg` (to HS) and
    /// `hedeleg` (to VS) goes to VS, writing `vsepc` /
    /// `vscause` / `vstval` and using `vstvec` — guest-page
    /// faults (20/21/23) and virtual-instruction (22) are never
    /// delegated to VS. A trap delegated by `medeleg` alone goes
    /// to HS, writing `sepc` / `scause` / `stval` and `hstatus`
    /// SPV (the V at trap time), SPVP (the nominal privilege,
    /// only when V=1 before the trap), and GVA (1 when the trap
    /// writes a guest virtual address to `stval`, or when an
    /// HLV/HSV access faulted), plus `htval` = GPA>>2 on a
    /// guest-page fault. Otherwise it goes to M, writing
    /// `mstatus` MPV/GVA the same way and `mtval2` = GPA>>2 on
    /// a guest-page fault. `htinst`/`mtinst` are written 0:
    /// transformed-instruction reporting is not implemented.
    fn take_trap(&mut self, trap: Trap, instr_pc: u64) {
        let cause = trap.kind.cause();
        let was_virt = self.virt;
        let pre_priv = self.privilege;
        // GVA: the trap wrote a guest virtual address to
        // `stval`/`mtval` — a fault whose `tval` is a guest VA
        // (misaligned, access fault, breakpoint, page fault,
        // guest-page fault) taken from a guest, or an HLV/HSV
        // access that faulted from HS-mode (SPV=0, GVA=1).
        let gva = self.hlv_trap_gva
            || (was_virt
                && matches!(
                    cause,
                    0 | 1 | 3 | 4 | 5 | 6 | 7 | 12 | 13 | 15 | 20 | 21 | 23
                ));
        self.hlv_trap_gva = false;
        let to_vs = was_virt
            && cause < 20
            && (self.csrs.raw(CSR_MEDELEG) >> cause) & 1 == 1
            && (self.csrs.raw(CSR_HEDELEG) >> cause) & 1 == 1;
        if to_vs {
            self.csrs.raw_write(CSR_VSEPC, instr_pc);
            self.csrs.raw_write(CSR_VSCAUSE, cause);
            self.csrs.raw_write(CSR_VSTVAL, trap.tval);
            let vs = self.csrs.raw(CSR_VSSTATUS);
            let sie = vs & MSTATUS_SIE != 0;
            let mut ns = vs & !MSTATUS_SIE;
            if sie {
                ns |= MSTATUS_SPIE;
            } else {
                ns &= !MSTATUS_SPIE;
            }
            let spp = if pre_priv == PrivilegeMode::Supervisor {
                1
            } else {
                0
            };
            ns = (ns & !(1 << MSTATUS_SPP_SHIFT)) | (spp << MSTATUS_SPP_SHIFT);
            self.csrs.raw_write(CSR_VSSTATUS, ns);
            self.privilege = PrivilegeMode::Supervisor;
            self.virt = true;
            self.pc = self.csrs.raw(CSR_VSTVEC) & !0x3;
        } else if pre_priv != PrivilegeMode::Machine
            && (self.csrs.raw(CSR_MEDELEG) >> cause) & 1 == 1
        {
            self.csrs.raw_write(CSR_SEPC, instr_pc);
            self.csrs.raw_write(CSR_SCAUSE, cause);
            self.csrs.raw_write(CSR_STVAL, trap.tval);
            let mstatus = self.csrs.raw(CSR_MSTATUS);
            let sie = mstatus & MSTATUS_SIE != 0;
            let mut ns = mstatus & !MSTATUS_SIE;
            if sie {
                ns |= MSTATUS_SPIE;
            } else {
                ns &= !MSTATUS_SPIE;
            }
            let spp = if pre_priv == PrivilegeMode::Supervisor {
                1
            } else {
                0
            };
            ns = (ns & !(1 << MSTATUS_SPP_SHIFT)) | (spp << MSTATUS_SPP_SHIFT);
            self.csrs.raw_write(CSR_MSTATUS, ns);
            let hs = self.csrs.raw(CSR_HSTATUS);
            let mut nh = hs & !(HSTATUS_SPV | HSTATUS_SPVP | HSTATUS_GVA);
            if was_virt {
                nh |= HSTATUS_SPV;
                if pre_priv == PrivilegeMode::Supervisor {
                    nh |= HSTATUS_SPVP;
                }
            }
            if gva {
                nh |= HSTATUS_GVA;
            }
            self.csrs.raw_write(CSR_HSTATUS, nh);
            if matches!(cause, 20 | 21 | 23) {
                self.csrs.raw_write(CSR_HTVAL, trap.tval >> 2);
            } else {
                self.csrs.raw_write(CSR_HTVAL, 0);
            }
            self.csrs.raw_write(CSR_HTINST, 0);
            self.privilege = PrivilegeMode::Supervisor;
            self.virt = false;
            self.pc = self.csrs.raw(CSR_STVEC) & !0x3;
        } else {
            self.csrs.raw_write(CSR_MEPC, instr_pc);
            self.csrs.raw_write(CSR_MCAUSE, cause);
            self.csrs.raw_write(CSR_MTVAL, trap.tval);
            let mstatus = self.csrs.raw(CSR_MSTATUS);
            let mie = mstatus & MSTATUS_MIE != 0;
            let mut nm = mstatus & !MSTATUS_MIE;
            if mie {
                nm |= MSTATUS_MPIE;
            } else {
                nm &= !MSTATUS_MPIE;
            }
            nm = (nm & !MSTATUS_MPP_MASK) | ((pre_priv as u64) << MSTATUS_MPP_SHIFT);
            if was_virt {
                nm |= MSTATUS_MPV;
            } else {
                nm &= !MSTATUS_MPV;
            }
            if gva {
                nm |= MSTATUS_GVA;
            } else {
                nm &= !MSTATUS_GVA;
            }
            self.csrs.raw_write(CSR_MSTATUS, nm);
            if matches!(cause, 20 | 21 | 23) {
                self.csrs.raw_write(CSR_MTVAL2, trap.tval >> 2);
            } else {
                self.csrs.raw_write(CSR_MTVAL2, 0);
            }
            self.csrs.raw_write(CSR_MTINST, 0);
            self.privilege = PrivilegeMode::Machine;
            self.virt = false;
            self.pc = self.csrs.raw(CSR_MTVEC) & !0x3;
        }
        self.clear_reservation();
    }

    /// Take an interrupt of `cause` (without the interrupt bit):
    /// `*epc` is the next instruction to execute, `*cause` has bit 63
    /// set, `*tval` is 0, and `*tvec` uses the vectored offset
    /// (base + 4*cause) when the mode bits are 1. Delegation via
    /// mideleg, as in [`Cpu::take_trap`].
    ///
    /// (H, Stage 4): a VS-level interrupt (VSSIP 2 / VSTIP 6 /
    /// VSEIP 10) delegated by both `mideleg` and `hideleg` goes
    /// to VS, reported in `vscause` as the S-level code (1/5/9)
    /// — the VS interrupt is translated into the supervisor
    /// interrupt it shadows. Otherwise delegation goes to HS
    /// (updating `hstatus` SPV/SPVP, GVA=0) or M (updating
    /// `mstatus` MPV, GVA=0, `mtval2`=0).
    fn take_interrupt(&mut self, cause: u64) {
        let stored = cause | (1u64 << 63);
        let was_virt = self.virt;
        let pre_priv = self.privilege;
        let vs_cause = match cause {
            2 => Some(1),
            6 => Some(5),
            10 => Some(9),
            _ => None,
        };
        let to_vs = was_virt
            && vs_cause.is_some()
            && (self.csrs.raw(CSR_MIDELEG) >> cause) & 1 == 1
            && (self.csrs.raw(CSR_HIDELEG) >> cause) & 1 == 1;
        if to_vs {
            let vc = vs_cause.unwrap();
            self.csrs.raw_write(CSR_VSEPC, self.pc);
            self.csrs.raw_write(CSR_VSCAUSE, vc | (1u64 << 63));
            self.csrs.raw_write(CSR_VSTVAL, 0);
            let vs = self.csrs.raw(CSR_VSSTATUS);
            let sie = vs & MSTATUS_SIE != 0;
            let mut ns = vs & !MSTATUS_SIE;
            if sie {
                ns |= MSTATUS_SPIE;
            } else {
                ns &= !MSTATUS_SPIE;
            }
            let spp = if pre_priv == PrivilegeMode::Supervisor {
                1
            } else {
                0
            };
            ns = (ns & !(1 << MSTATUS_SPP_SHIFT)) | (spp << MSTATUS_SPP_SHIFT);
            self.csrs.raw_write(CSR_VSSTATUS, ns);
            self.privilege = PrivilegeMode::Supervisor;
            self.virt = true;
            let tvec = self.csrs.raw(CSR_VSTVEC);
            self.pc = if tvec & 0x3 == 1 {
                (tvec & !0x3).wrapping_add(4 * vc)
            } else {
                tvec & !0x3
            };
        } else if pre_priv != PrivilegeMode::Machine
            && (self.csrs.raw(CSR_MIDELEG) >> cause) & 1 == 1
        {
            self.csrs.raw_write(CSR_SEPC, self.pc);
            self.csrs.raw_write(CSR_SCAUSE, stored);
            self.csrs.raw_write(CSR_STVAL, 0);
            let mstatus = self.csrs.raw(CSR_MSTATUS);
            let sie = mstatus & MSTATUS_SIE != 0;
            let mut ns = mstatus & !MSTATUS_SIE;
            if sie {
                ns |= MSTATUS_SPIE;
            } else {
                ns &= !MSTATUS_SPIE;
            }
            let spp = if pre_priv == PrivilegeMode::Supervisor {
                1
            } else {
                0
            };
            ns = (ns & !(1 << MSTATUS_SPP_SHIFT)) | (spp << MSTATUS_SPP_SHIFT);
            self.csrs.raw_write(CSR_MSTATUS, ns);
            let hs = self.csrs.raw(CSR_HSTATUS);
            let mut nh = hs & !(HSTATUS_SPV | HSTATUS_SPVP | HSTATUS_GVA);
            if was_virt {
                nh |= HSTATUS_SPV;
                if pre_priv == PrivilegeMode::Supervisor {
                    nh |= HSTATUS_SPVP;
                }
            }
            self.csrs.raw_write(CSR_HSTATUS, nh);
            self.privilege = PrivilegeMode::Supervisor;
            self.virt = false;
            let tvec = self.csrs.raw(CSR_STVEC);
            self.pc = if tvec & 0x3 == 1 {
                (tvec & !0x3).wrapping_add(4 * cause)
            } else {
                tvec & !0x3
            };
        } else {
            self.csrs.raw_write(CSR_MEPC, self.pc);
            self.csrs.raw_write(CSR_MCAUSE, stored);
            self.csrs.raw_write(CSR_MTVAL, 0);
            let mstatus = self.csrs.raw(CSR_MSTATUS);
            let mie = mstatus & MSTATUS_MIE != 0;
            let mut nm = mstatus & !MSTATUS_MIE;
            if mie {
                nm |= MSTATUS_MPIE;
            } else {
                nm &= !MSTATUS_MPIE;
            }
            nm = (nm & !MSTATUS_MPP_MASK) | ((pre_priv as u64) << MSTATUS_MPP_SHIFT);
            if was_virt {
                nm |= MSTATUS_MPV;
            } else {
                nm &= !MSTATUS_MPV;
            }
            nm &= !MSTATUS_GVA;
            self.csrs.raw_write(CSR_MSTATUS, nm);
            self.csrs.raw_write(CSR_MTVAL2, 0);
            self.csrs.raw_write(CSR_MTINST, 0);
            self.privilege = PrivilegeMode::Machine;
            self.virt = false;
            let tvec = self.csrs.raw(CSR_MTVEC);
            self.pc = if tvec & 0x3 == 1 {
                (tvec & !0x3).wrapping_add(4 * cause)
            } else {
                tvec & !0x3
            };
        }
        self.clear_reservation();
    }

    /// Take the highest-priority pending enabled interrupt, if one
    /// can be taken now. Priority (spec): MEI > MSI > MTI > SEI >
    /// SSI > STI > VSEI > VSSI > VSTI > SGEI. An interrupt is enabled
    /// when its bit is set in both mip and mie. It is taken when its
    /// target privilege is above the current mode, or equal to it
    /// with the target's global enable bit (VSIE/SIE/MIE) set.
    /// (H, Stage 4): VS-level interrupts (2/6/10) target VS when
    /// V=1 and delegated by both `mideleg` and `hideleg`; SGEI (12)
    /// targets HS. A VS interrupt is takeable from VU, or from VS
    /// with `vsstatus`.SIE set — never from HS/M/U. An HS-target
    /// interrupt is takeable from VS/VU/U, or from HS with SIE set.
    /// Returns the taken cause, or None.
    fn check_interrupts(&mut self) -> Option<u64> {
        let pending = self.effective_mip() & self.csrs.raw(CSR_MIE);
        if pending == 0 {
            return None;
        }
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        let mideleg = self.csrs.raw(CSR_MIDELEG);
        let hideleg = self.csrs.raw(CSR_HIDELEG);
        const ORDER: [(u64, u64); 10] = [
            (MIP_MEIP, 11),
            (MIP_MSIP, 3),
            (MIP_MTIP, 7),
            (MIP_SEIP, 9),
            (MIP_SSIP, 1),
            (MIP_STIP, 5),
            (MIP_VSEIP, 10),
            (MIP_VSSIP, 2),
            (MIP_VSTIP, 6),
            (MIP_SGEIP, 12),
        ];
        let cur_is_hs = !self.virt && self.privilege == PrivilegeMode::Supervisor;
        let cur_is_vs = self.virt && self.privilege == PrivilegeMode::Supervisor;
        let cur_is_vu = self.virt && self.privilege == PrivilegeMode::User;
        for (bit, cause) in ORDER {
            if pending & bit == 0 {
                continue;
            }
            let is_vs = matches!(cause, 2 | 6 | 10);
            let to_vs =
                self.virt && is_vs && (mideleg >> cause) & 1 == 1 && (hideleg >> cause) & 1 == 1;
            let to_s =
                !to_vs && self.privilege != PrivilegeMode::Machine && (mideleg >> cause) & 1 == 1;
            let takeable = if to_vs {
                cur_is_vu || (cur_is_vs && self.csrs.raw(CSR_VSSTATUS) & MSTATUS_SIE != 0)
            } else if to_s {
                !cur_is_hs || mstatus & MSTATUS_SIE != 0
            } else {
                self.privilege != PrivilegeMode::Machine || mstatus & MSTATUS_MIE != 0
            };
            if takeable {
                self.wfi = false;
                self.take_interrupt(cause);
                return Some(cause);
            }
        }
        None
    }

    /// Perform an MRET: restore the privilege from MPP (and MIE from
    /// MPIE), set MPIE=1 and MPP=U, and jump to MEPC. This is the
    /// MRET instruction's body (which additionally requires M-mode)
    /// and the user-mode syscall bridge's return path after a taken
    /// ECALL (see [`Cpu::return_from_ecall`]).
    /// (H, Stage 4): V is restored from `mstatus`.MPV, unless
    /// MPP=3 (returning to M-mode), in which case V stays 0.
    pub fn mret(&mut self) {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        let mpp = (mstatus & MSTATUS_MPP_MASK) >> MSTATUS_MPP_SHIFT;
        let mpie = mstatus & MSTATUS_MPIE != 0;
        let mut nm = mstatus & !(MSTATUS_MPIE | MSTATUS_MPP_MASK);
        nm |= MSTATUS_MPIE;
        if mpie {
            nm |= MSTATUS_MIE;
        } else {
            nm &= !MSTATUS_MIE;
        }
        self.csrs.raw_write(CSR_MSTATUS, nm);
        self.virt = mstatus & MSTATUS_MPV != 0 && mpp != 3;
        self.privilege = match mpp {
            0 => PrivilegeMode::User,
            1 => PrivilegeMode::Supervisor,
            3 => PrivilegeMode::Machine,
            _ => PrivilegeMode::User, // MPP=2 is reserved; treat as U (proven core)
        };
        self.pc = self.csrs.raw(CSR_MEPC);
    }

    /// Perform an SRET: restore the privilege from SPP (and SIE from
    /// SPIE), set SPIE=1 and SPP=U, and jump to SEPC. The SRET
    /// instruction additionally requires S-mode or M-mode.
    /// (H, Stage 4): in VS-mode the VS registers are used
    /// (`vsstatus` SPIE/SIE/SPP, `vsepc`) and V stays 1; in
    /// HS-mode V is set from `hstatus`.SPV.
    pub fn sret(&mut self) {
        if self.virt {
            let vs = self.csrs.raw(CSR_VSSTATUS);
            let spie = vs & MSTATUS_SPIE != 0;
            let spp = (vs >> MSTATUS_SPP_SHIFT) & 1;
            let mut ns = vs & !MSTATUS_SPIE;
            ns |= MSTATUS_SPIE;
            if spie {
                ns |= MSTATUS_SIE;
            } else {
                ns &= !MSTATUS_SIE;
            }
            ns &= !(1 << MSTATUS_SPP_SHIFT);
            self.csrs.raw_write(CSR_VSSTATUS, ns);
            self.privilege = if spp == 1 {
                PrivilegeMode::Supervisor
            } else {
                PrivilegeMode::User
            };
            self.virt = true;
            self.pc = self.csrs.raw(CSR_VSEPC);
            return;
        }
        self.sret_hs();
    }

    /// The HS-mode half of SRET (shared with HRET): restore the
    /// privilege from SPP (and SIE from SPIE), set SPIE=1 and
    /// SPP=U, set V from `hstatus`.SPV, and jump to SEPC.
    fn sret_hs(&mut self) {
        let mstatus = self.csrs.raw(CSR_MSTATUS);
        let spie = mstatus & MSTATUS_SPIE != 0;
        let spp = (mstatus >> MSTATUS_SPP_SHIFT) & 1;
        let mut ns = mstatus & !MSTATUS_SPIE;
        ns |= MSTATUS_SPIE;
        if spie {
            ns |= MSTATUS_SIE;
        } else {
            ns &= !MSTATUS_SIE;
        }
        ns &= !(1 << MSTATUS_SPP_SHIFT);
        self.csrs.raw_write(CSR_MSTATUS, ns);
        self.virt = self.csrs.raw(CSR_HSTATUS) & HSTATUS_SPV != 0;
        self.privilege = if spp == 1 {
            PrivilegeMode::Supervisor
        } else {
            PrivilegeMode::User
        };
        self.pc = self.csrs.raw(CSR_SEPC);
    }

    /// Perform an HRET: return from a hypervisor trap in HS-mode.
    /// Identical to the HS-mode SRET above; the HRET instruction
    /// additionally requires HS-mode or M-mode (in VS-mode it is
    /// a virtual instruction, in U-mode illegal).
    pub fn hret(&mut self) {
        self.sret_hs();
    }

    /// Return from a taken ECALL the way the user-mode syscall bridge
    /// needs: advance MEPC past the 4-byte ECALL, then MRET (which
    /// restores the pre-trap privilege from MPP and jumps to MEPC).
    pub fn return_from_ecall(&mut self) {
        let mepc = self.csrs.raw(CSR_MEPC);
        self.csrs.raw_write(CSR_MEPC, mepc.wrapping_add(4));
        self.mret();
    }

    fn illegal(&self, raw: u32) -> Trap {
        Trap::new(TrapKind::IllegalInstruction, raw as u64)
    }

    /// FS gating: when mstatus.FS is Off, the FP unit is
    /// inaccessible and any FP instruction (or FP CSR access)
    /// traps as illegal. Linux relies on this for lazy FP state
    /// — it starts tasks with FS=Off and enables FP on the first
    /// FP trap — so an ungated FP op would silently leak FP state
    /// between tasks.
    fn check_fs(&self, raw: u32) -> Result<(), Trap> {
        if self.csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK == MSTATUS_FS_OFF {
            Err(self.illegal(raw))
        } else {
            Ok(())
        }
    }

    /// VS=Off: the vector unit is inaccessible — any vector
    /// instruction (including `vset*`) traps as illegal.
    fn check_vs(&self, raw: u32) -> Result<(), Trap> {
        if self.csrs.raw(CSR_MSTATUS) & MSTATUS_VS_MASK == MSTATUS_VS_OFF {
            Err(self.illegal(raw))
        } else {
            Ok(())
        }
    }

    fn execute(
        &mut self,
        instr: Instruction,
        pc: u64,
        raw: u32,
        len: u64,
    ) -> Result<ExecResult, Trap> {
        let next = pc.wrapping_add(len);
        match instr {
            Instruction::Lui { rd, imm } => {
                self.set_reg(rd, imm);
                Ok(ExecResult::Next(next))
            }
            Instruction::Auipc { rd, imm } => {
                self.set_reg(rd, pc.wrapping_add(imm));
                Ok(ExecResult::Next(next))
            }
            Instruction::Jal { rd, imm } => {
                self.set_reg(rd, next);
                Ok(ExecResult::Next(pc.wrapping_add(imm as u64)))
            }
            Instruction::Jalr { rd, rs1, imm } => {
                // JALR clears bit 0 of the target.
                let target = (self.reg(rs1).wrapping_add(imm as u64)) & !1;
                self.set_reg(rd, next);
                Ok(ExecResult::Next(target))
            }
            Instruction::Branch {
                funct3,
                rs1,
                rs2,
                imm,
            } => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let taken = match funct3 {
                    0 => a == b,                   // BEQ
                    1 => a != b,                   // BNE
                    4 => (a as i64) < (b as i64),  // BLT
                    5 => (a as i64) >= (b as i64), // BGE
                    6 => a < b,                    // BLTU
                    7 => a >= b,                   // BGEU
                    _ => return Err(self.illegal(raw)),
                };
                Ok(ExecResult::Next(if taken {
                    pc.wrapping_add(imm as u64)
                } else {
                    next
                }))
            }
            Instruction::Load {
                funct3,
                rd,
                rs1,
                imm,
            } => {
                let addr = self.reg(rs1).wrapping_add(imm as u64);
                let value = match funct3 {
                    0 => crate::decode::sext(self.bus.read_u8(addr)? as u64, 8),
                    1 => crate::decode::sext(self.bus.read_u16(addr)? as u64, 16),
                    2 => crate::decode::sext(self.bus.read_u32(addr)? as u64, 32),
                    3 => self.bus.read_u64(addr)?,
                    4 => self.bus.read_u8(addr)? as u64,
                    5 => self.bus.read_u16(addr)? as u64,
                    6 => self.bus.read_u32(addr)? as u64,
                    _ => unreachable!("decoder validates load funct3"),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::Store {
                funct3,
                rs1,
                rs2,
                imm,
            } => {
                let addr = self.reg(rs1).wrapping_add(imm as u64);
                let value = self.reg(rs2);
                match funct3 {
                    0 => self.bus.write_u8(addr, value as u8)?,
                    1 => self.bus.write_u16(addr, value as u16)?,
                    2 => self.bus.write_u32(addr, value as u32)?,
                    3 => self.bus.write_u64(addr, value)?,
                    _ => unreachable!("decoder validates store funct3"),
                }
                // A store to the reserved address invalidates the
                // LR/SC reservation (exact-address granularity),
                // in this hart and — through the shared bus — in
                // every other hart that reserved it.
                if self.reservation == Some(addr) {
                    self.clear_reservation();
                }
                Ok(ExecResult::Next(next))
            }
            Instruction::OpImm {
                funct3,
                funct7,
                rd,
                rs1,
                imm,
            } => {
                let a = self.reg(rs1);
                let shamt = (imm as u64) & 0x3f;
                // B (Zbb/Zbs) shares funct3 1/5 with the shifts; the
                // decoder guarantees only the validated funct7/rs2
                // combinations reach here (see decode.rs).
                let value = match (funct7, funct3) {
                    (_, 0) => a.wrapping_add(imm as u64), // ADDI
                    (0x00, 1) | (0x01, 1) => a << shamt,  // SLLI
                    (0x30, 1) => match (imm as u64) & 0x1f {
                        // CLZ / CTZ / CPOP / SEXT.B / SEXT.H: the
                        // unary operand selector is imm[4:0].
                        0 => a.leading_zeros() as u64,        // CLZ
                        1 => a.trailing_zeros() as u64,       // CTZ
                        2 => a.count_ones() as u64,           // CPOP
                        4 => crate::decode::sext8(a as u8),   // SEXT.B
                        5 => crate::decode::sext16(a as u16), // SEXT.H
                        _ => return Err(self.illegal(raw)),
                    },
                    // funct7 bit 0 is shamt[5] on RV64 (see
                    // decode.rs): the high-shamt forms 0x15/0x25/
                    // 0x35 execute identically to 0x14/0x24/0x34.
                    (0x14, 1) | (0x15, 1) => a | (1u64 << shamt), // BSETI
                    (0x24, 1) | (0x25, 1) => a & !(1u64 << shamt), // BCLRI
                    (0x34, 1) | (0x35, 1) => a ^ (1u64 << shamt), // BINVI
                    (_, 2) => {
                        if (a as i64) < imm {
                            1
                        } else {
                            0
                        }
                    } // SLTI
                    (_, 3) => {
                        if a < imm as u64 {
                            1
                        } else {
                            0
                        }
                    } // SLTIU
                    (_, 4) => a ^ (imm as u64),                   // XORI
                    (0x00, 5) | (0x01, 5) => a >> shamt,          // SRLI
                    (0x20, 5) | (0x21, 5) => ((a as i64) >> shamt) as u64, // SRAI
                    (0x30, 5) | (0x31, 5) => a.rotate_right(shamt as u32), // RORI
                    (0x24, 5) | (0x25, 5) => (a >> shamt) & 1,    // BEXTI
                    (0x14, 5) => {
                        // ORC.B (decoder guarantees rs2 == 7):
                        // each byte becomes 0x00 or 0xff.
                        let mut r = 0u64;
                        for i in 0..8 {
                            if (a >> (i * 8)) & 0xff != 0 {
                                r |= 0xffu64 << (i * 8);
                            }
                        }
                        r
                    }
                    (0x35, 5) => a.swap_bytes(), // REV8 (decoder guarantees rs2 == 24)
                    (_, 6) => a | (imm as u64),  // ORI
                    (_, 7) => a & (imm as u64),  // ANDI
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::OpImmW {
                funct3,
                funct7,
                rd,
                rs1,
                imm,
            } => {
                let a = self.reg(rs1);
                let shamt = (imm as u64) & 0x1f;
                // SLLI.UW: imm[11:6] == 0x02 (funct7 0x04/0x05 by
                // shamt bit 5); the 6-bit shamt is imm[5:0].
                let shamt6 = (imm as u64) & 0x3f;
                let value = match funct3 {
                    0 => crate::decode::sext32((a as u32).wrapping_add(imm as u32)), // ADDIW
                    1 => match funct7 {
                        0x00 => crate::decode::sext32((a as u32) << shamt), // SLLIW
                        // SLLI.UW: zero-extend rs1[31:0], shift
                        // by the 6-bit shamt, keep the full 64-bit
                        // result — no sign-extension (Stage 2:
                        // riscv-tests slli_uw test 6: 1<<31 must
                        // stay 0x80000000, not 0xffffffff80000000).
                        0x04 | 0x05 => (a as u32 as u64) << shamt6, // SLLI.UW
                        0x30 => {
                            // CLZW / CTZW / CPOPW: selector is
                            // imm[4:0]; result is the 32-bit count,
                            // sign-extended.
                            let w = a as u32;
                            let n = match (imm as u64) & 0x1f {
                                0 => w.leading_zeros(),
                                1 => w.trailing_zeros(),
                                2 => w.count_ones(),
                                _ => return Err(self.illegal(raw)),
                            };
                            crate::decode::sext32(n)
                        }
                        _ => return Err(self.illegal(raw)),
                    },
                    5 => {
                        if funct7 == 0x30 {
                            // RORIW (32-bit rotate, sign-extended).
                            crate::decode::sext32((a as u32).rotate_right(shamt as u32))
                        } else if funct7 & 0x20 != 0 {
                            crate::decode::sext32(((a as i32) >> shamt) as u32) // SRAIW
                        } else {
                            crate::decode::sext32((a as u32) >> shamt) // SRLIW
                        }
                    }
                    _ => unreachable!("decoder validates op-imm-w funct3"),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::Op {
                funct3,
                funct7,
                rd,
                rs1,
                rs2,
            } => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let value = match (funct7, funct3) {
                    (0x00, 0) => a.wrapping_add(b),
                    (0x00, 1) => a << (b & 63),
                    (0x00, 2) => {
                        if (a as i64) < (b as i64) {
                            1
                        } else {
                            0
                        }
                    }
                    (0x00, 3) => {
                        if a < b {
                            1
                        } else {
                            0
                        }
                    }
                    (0x00, 4) => a ^ b,
                    (0x00, 5) => a >> (b & 63),
                    (0x00, 6) => a | b,
                    (0x00, 7) => a & b,
                    (0x20, 0) => a.wrapping_sub(b),
                    (0x20, 5) => ((a as i64) >> (b & 63)) as u64,
                    // M extension. MULH is signed x signed, MULHSU is
                    // signed rs1 x unsigned rs2, MULHU is unsigned x
                    // unsigned — all via 128-bit products. (The proven
                    // core zero-extended both operands for MULH and
                    // MULHSU, i.e. MULHU semantics for both; see
                    // ROUNDLOG.md.)
                    (0x01, 0) => a.wrapping_mul(b), // MUL (low 64)
                    (0x01, 1) => {
                        (((a as i64 as i128).wrapping_mul(b as i64 as i128) >> 64) as i64) as u64
                    } // MULH
                    (0x01, 2) => (((a as i64 as i128).wrapping_mul(b as i128) >> 64) as i64) as u64, // MULHSU
                    (0x01, 3) => ((a as u128).wrapping_mul(b as u128) >> 64) as u64, // MULHU
                    (0x01, 4) => {
                        // DIV: /0 -> -1; INT64_MIN / -1 -> INT64_MIN.
                        if b == 0 {
                            u64::MAX
                        } else if a == i64::MIN as u64 && b == u64::MAX {
                            a
                        } else {
                            ((a as i64).wrapping_div(b as i64)) as u64
                        }
                    }
                    (0x01, 5) => {
                        // DIVU: /0 -> all 1s.
                        if b == 0 {
                            u64::MAX
                        } else {
                            a.wrapping_div(b)
                        }
                    }
                    (0x01, 6) => {
                        // REM: %0 -> dividend; INT64_MIN % -1 -> 0.
                        if b == 0 {
                            a
                        } else if a == i64::MIN as u64 && b == u64::MAX {
                            0
                        } else {
                            ((a as i64).wrapping_rem(b as i64)) as u64
                        }
                    }
                    (0x01, 7) => {
                        // REMU: %0 -> dividend.
                        if b == 0 {
                            a
                        } else {
                            a.wrapping_rem(b)
                        }
                    }
                    // B (Zba/Zbb/Zbs) and Zicond. The decoder
                    // guarantees only the validated funct7/funct3
                    // combinations reach here.
                    // sh*add shifts rs1 (a), not rs2 (b): (a << n) + b.
                    // (Stage 2: riscv-tests rv64uzba-p-sh1add test 4
                    // caught the swapped form a + (b << n), which
                    // the old unit test below had also encoded.)
                    (0x10, 2) => (a << 1).wrapping_add(b), // SH1ADD
                    (0x10, 4) => (a << 2).wrapping_add(b), // SH2ADD
                    (0x10, 6) => (a << 3).wrapping_add(b), // SH3ADD
                    (0x05, 4) => {
                        if (a as i64) < (b as i64) {
                            a
                        } else {
                            b
                        }
                    } // MIN
                    (0x05, 5) => {
                        if a < b {
                            a
                        } else {
                            b
                        }
                    } // MINU
                    (0x05, 6) => {
                        if (a as i64) > (b as i64) {
                            a
                        } else {
                            b
                        }
                    } // MAX
                    (0x05, 7) => {
                        if a > b {
                            a
                        } else {
                            b
                        }
                    } // MAXU
                    (0x07, 5) => {
                        if b == 0 {
                            0
                        } else {
                            a
                        }
                    } // CZERO.EQZ (Zicond)
                    (0x07, 7) => {
                        if b != 0 {
                            0
                        } else {
                            a
                        }
                    } // CZERO.NEZ (Zicond)
                    (0x14, 1) => a | (1u64 << (b & 63)),   // BSET
                    (0x24, 1) => a & !(1u64 << (b & 63)),  // BCLR
                    (0x24, 5) => (a >> (b & 63)) & 1,      // BEXT
                    (0x34, 1) => a ^ (1u64 << (b & 63)),   // BINV
                    (0x30, 1) => a.rotate_left((b & 63) as u32), // ROL
                    (0x30, 5) => a.rotate_right((b & 63) as u32), // ROR
                    // andn/orn/xnor are funct7 0x20 (0100000),
                    // not 0x40: the old 0x40 encoding trapped
                    // real compiler output as illegal (Stage 2:
                    // riscv-tests rv64uzbb-p-andn).
                    (0x20, 4) => !(a ^ b), // XNOR
                    (0x20, 6) => a | !b,   // ORN
                    (0x20, 7) => a & !b,   // ANDN
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::OpW {
                funct3,
                funct7,
                rd,
                rs1,
                rs2,
            } => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let value = match (funct7, funct3) {
                    (0x00, 0) => crate::decode::sext32((a as u32).wrapping_add(b as u32)),
                    (0x00, 1) => crate::decode::sext32((a as u32) << (b & 31)),
                    (0x00, 5) => crate::decode::sext32((a as u32) >> (b & 31)),
                    (0x20, 0) => crate::decode::sext32((a as u32).wrapping_sub(b as u32)),
                    (0x20, 5) => crate::decode::sext32(((a as i32) >> (b & 31)) as u32),
                    // M extension, W variants: 32-bit operation, result
                    // sign-extended. Same /0 and overflow rules as the
                    // 64-bit forms, on i32/u32 operands.
                    (0x01, 0) => crate::decode::sext32((a as u32).wrapping_mul(b as u32)), // MULW
                    (0x01, 4) => {
                        // DIVW
                        let (x, y) = (a as i32, b as i32);
                        if y == 0 {
                            u64::MAX
                        } else if x == i32::MIN && y == -1 {
                            crate::decode::sext32(x as u32)
                        } else {
                            crate::decode::sext32(x.wrapping_div(y) as u32)
                        }
                    }
                    (0x01, 5) => {
                        // DIVUW
                        if b as u32 == 0 {
                            u64::MAX
                        } else {
                            crate::decode::sext32((a as u32).wrapping_div(b as u32))
                        }
                    }
                    (0x01, 6) => {
                        // REMW
                        let (x, y) = (a as i32, b as i32);
                        if y == 0 {
                            crate::decode::sext32(a as u32)
                        } else if x == i32::MIN && y == -1 {
                            0
                        } else {
                            crate::decode::sext32(x.wrapping_rem(y) as u32)
                        }
                    }
                    (0x01, 7) => {
                        // REMUW
                        if b as u32 == 0 {
                            crate::decode::sext32(a as u32)
                        } else {
                            crate::decode::sext32((a as u32).wrapping_rem(b as u32))
                        }
                    }
                    // B (Zba/Zbb): ADD.UW / SH*.UW add the
                    // zero-extended 32-bit rs1 (shifted) to the full
                    // 64-bit rs2 — no 32-bit truncation of the sum.
                    (0x04, 0) => (a as u32 as u64).wrapping_add(b), // ADD.UW
                    (0x04, 4) => a & 0xffff,                        // ZEXT.H
                    (0x10, 2) => ((a as u32 as u64) << 1).wrapping_add(b), // SH1ADD.UW
                    (0x10, 4) => ((a as u32 as u64) << 2).wrapping_add(b), // SH2ADD.UW
                    (0x10, 6) => ((a as u32 as u64) << 3).wrapping_add(b), // SH3ADD.UW
                    (0x30, 1) => crate::decode::sext32((a as u32).rotate_left((b & 31) as u32)), // ROLW
                    (0x30, 5) => crate::decode::sext32((a as u32).rotate_right((b & 31) as u32)), // RORW
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, value);
                Ok(ExecResult::Next(next))
            }
            Instruction::Fence => {
                // No-op on a single-core interpreter.
                Ok(ExecResult::Next(next))
            }
            Instruction::FenceI => {
                // Drop cached decodes: the guest may have modified
                // code it is about to execute.
                self.bus.fence_i();
                Ok(ExecResult::Next(next))
            }
            Instruction::Cbo { funct7, rs1 } => {
                // Cache-block ops (Zicbom/Zicboz). This emulator
                // has no caches, so CLEAN/FLUSH/INVAL are NOPs
                // except that the address is still translated (a
                // bad address faults, as on hardware). CBO.ZERO
                // really zeroes one 64-byte block (the block size
                // advertised in the DTB).
                let addr = self.reg(rs1);
                match funct7 {
                    0..=2 => {
                        // CBO.INVAL/CLEAN/FLUSH fault as stores
                        // (store/AMO access/page fault), per the
                        // Zicbom spec — probe with store kind.
                        self.bus.probe_store(addr)?;
                        Ok(ExecResult::Next(next))
                    }
                    4 => {
                        let base = addr & !63;
                        for off in (0..64u64).step_by(8) {
                            self.bus.write_u64(base + off, 0)?;
                        }
                        Ok(ExecResult::Next(next))
                    }
                    _ => Err(self.illegal(raw)),
                }
            }
            Instruction::Ecall => {
                // (H, Stage 4): ECALL from VS-mode is cause 10
                // (EcallVS); from VU-mode it is cause 8, like U.
                let kind = if self.virt && self.privilege == PrivilegeMode::Supervisor {
                    TrapKind::EcallVS
                } else {
                    match self.privilege {
                        PrivilegeMode::User => TrapKind::EcallU,
                        PrivilegeMode::Supervisor => TrapKind::EcallS,
                        PrivilegeMode::Machine => TrapKind::EcallM,
                    }
                };
                Ok(ExecResult::Ecall(kind))
            }
            Instruction::Ebreak => Ok(ExecResult::Ebreak),
            Instruction::Mret => {
                if self.privilege != PrivilegeMode::Machine {
                    return Err(self.illegal(raw));
                }
                self.mret();
                Ok(ExecResult::Next(self.pc))
            }
            Instruction::Sret => {
                // SRET needs S-mode or M-mode; with mstatus.TSR=1
                // it traps from S-mode too. (Stage 2: the old code
                // never checked TSR, so riscv-tests illegal test 2
                // fell through past bad8's sret instead of trapping.)
                // (H, Stage 4): in VS-mode, hstatus.VTSR=1 makes
                // SRET a virtual-instruction exception instead.
                if self.virt {
                    if self.csrs.raw(CSR_HSTATUS) & HSTATUS_VTSR != 0 {
                        return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
                    }
                } else if self.privilege == PrivilegeMode::User
                    || (self.privilege == PrivilegeMode::Supervisor
                        && self.csrs.raw(CSR_MSTATUS) & MSTATUS_TSR != 0)
                {
                    return Err(self.illegal(raw));
                }
                self.sret();
                Ok(ExecResult::Next(self.pc))
            }
            Instruction::Hret => {
                // HRET needs HS-mode or M-mode. In VS-mode it is
                // a virtual-instruction exception; in U-mode (V=0)
                // it is illegal.
                if self.virt {
                    return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
                }
                if self.privilege == PrivilegeMode::User {
                    return Err(self.illegal(raw));
                }
                self.hret();
                Ok(ExecResult::Next(self.pc))
            }
            Instruction::Wfi => {
                // Legal in any mode here (mstatus.TW is 0). Sleep
                // until an enabled pending interrupt arrives; step()
                // handles the wake.
                // (H, Stage 4): in VS-mode, hstatus.VTW=1 (with
                // mstatus.TW=0) makes WFI a virtual-instruction
                // exception.
                if self.virt
                    && self.csrs.raw(CSR_HSTATUS) & HSTATUS_VTW != 0
                    && self.csrs.raw(CSR_MSTATUS) & MSTATUS_TW == 0
                {
                    return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
                }
                self.wfi = true;
                Ok(ExecResult::Next(next))
            }
            Instruction::Mop { rd } => {
                // Zimop: MOP.R.n / MOP.RR.n write 0 to x[rd].
                self.set_reg(rd, 0);
                Ok(ExecResult::Next(next))
            }
            Instruction::SfenceVma { rs1, rs2 } => {
                // SFENCE.VMA needs S-mode or M-mode; with
                // mstatus.TVM=1 it traps from S-mode too. (Stage 2:
                // the old code never checked TVM, so riscv-tests
                // illegal test 2 fell through past bad6's sfence.vma
                // instead of trapping.) It flushes the TLB (see
                // MemoryBus::sfence_vma); rs1/rs2 name the
                // address/ASID registers (x0 = all).
                // (H, Stage 4): in VS-mode, hstatus.VTVM=1 makes
                // SFENCE.VMA a virtual-instruction exception; with
                // VTVM=0 it flushes the guest's translations like
                // any other SFENCE.VMA here.
                if self.virt {
                    if self.csrs.raw(CSR_HSTATUS) & HSTATUS_VTVM != 0 {
                        return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
                    }
                } else if self.privilege == PrivilegeMode::User
                    || (self.privilege == PrivilegeMode::Supervisor
                        && self.csrs.raw(CSR_MSTATUS) & MSTATUS_TVM != 0)
                {
                    return Err(self.illegal(raw));
                }
                let va = if rs1 == 0 { None } else { Some(self.regs[rs1]) };
                let asid = if rs2 == 0 { None } else { Some(self.regs[rs2]) };
                self.bus.sfence_vma(va, asid);
                Ok(ExecResult::Next(next))
            }
            Instruction::Hfence { gvma, rs1, rs2 } => {
                // HFENCE.VVMA / HFENCE.GVMA (H, Stage 4): valid
                // in M/HS only — in VS-mode a virtual-instruction
                // exception, in U-mode illegal. HFENCE.GVMA in
                // HS-mode with mstatus.TVM=1 is illegal (TVM
                // traps the G-stage fence so M can shadow it).
                // Both just flush the whole TLB here.
                if self.virt {
                    return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
                }
                if self.privilege == PrivilegeMode::User
                    || (gvma
                        && self.privilege == PrivilegeMode::Supervisor
                        && self.csrs.raw(CSR_MSTATUS) & MSTATUS_TVM != 0)
                {
                    return Err(self.illegal(raw));
                }
                let _ = (rs1, rs2);
                self.bus.sfence_vma(None, None);
                Ok(ExecResult::Next(next))
            }
            Instruction::Hlv { kind, rd, rs1 } => self.execute_hlv(kind, rd, rs1, raw, next),
            Instruction::Hsv { kind, rs1, rs2 } => self.execute_hsv(kind, rs1, rs2, raw, next),
            Instruction::Csr { op, csr, rd, src } => {
                self.execute_csr(raw, op, csr, rd, src)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::Amo {
                funct3,
                funct5,
                aq: _,
                rl: _,
                rd,
                rs1,
                rs2,
            } => {
                // aq/rl are accepted by the decoder and ignored here:
                // ordering is a no-op on this single-hart in-order
                // emulator.
                self.execute_amo(funct3, funct5, rd, rs1, rs2, raw)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::FloatLoad {
                rd,
                rs1,
                imm,
                is_double,
                is_half,
            } => {
                // FS=Off: the FP unit is inaccessible — any FP
                // instruction traps as illegal (Stage 2: the old
                // code never checked, so riscv-tests csr test 13
                // — fsw with FS off must not store — stored 0.0).
                self.check_fs(raw)?;
                let addr = self.reg(rs1).wrapping_add(imm as u64);
                if is_half {
                    let v = self.bus.read_u16(addr)?;
                    self.set_f16(rd, v);
                } else if is_double {
                    let v = self.bus.read_u64(addr)?;
                    self.set_f64(rd, f64::from_bits(v));
                } else {
                    let v = self.bus.read_u32(addr)?;
                    self.set_f32(rd, f32::from_bits(v));
                }
                Ok(ExecResult::Next(next))
            }
            Instruction::FloatStore {
                rs1,
                rs2,
                imm,
                is_double,
                is_half,
            } => {
                self.check_fs(raw)?;
                let addr = self.reg(rs1).wrapping_add(imm as u64);
                // A store moves the raw low bits (FSW/FSH are bit
                // stores like FMV.X.W/H — riscv-tests ldst test 3
                // stores the raw low 32 bits of a register holding
                // a double, not the canonical NaN); a double store
                // moves the raw 64 bits. Value reads (FSGNJ.S,
                // FADD.S, FCLASS.S, ...) canonicalize via
                // f32_of/f16_of instead — see those accessors.
                if is_half {
                    self.bus.write_u16(addr, self.fregs[rs2] as u16)?;
                } else if is_double {
                    self.bus.write_u64(addr, self.fregs[rs2])?;
                } else {
                    self.bus.write_u32(addr, self.fregs[rs2] as u32)?;
                }
                Ok(ExecResult::Next(next))
            }
            Instruction::Fma {
                opcode,
                rm,
                rd,
                rs1,
                rs2,
                rs3,
                is_double,
            } => {
                self.check_fs(raw)?;
                self.check_dyn_rm(rm, raw)?;
                self.execute_fma(opcode, rm, rd, [rs1, rs2, rs3], is_double, raw)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::FloatOp {
                funct7,
                funct3,
                rd,
                rs1,
                rs2,
            } => {
                self.check_fs(raw)?;
                // funct3 is the rounding mode for the arithmetic
                // and conversion funct7s (not for FSGNJ/FMIN/
                // FCMP/FCLASS/FMV, where it selects the op).
                if matches!(
                    funct7,
                    0x00 | 0x01
                        | 0x04
                        | 0x05
                        | 0x08
                        | 0x09
                        | 0x0c
                        | 0x0d
                        | 0x20
                        | 0x21
                        | 0x22
                        | 0x2c
                        | 0x2d
                        | 0x60
                        | 0x61
                        | 0x68
                        | 0x69
                ) {
                    self.check_dyn_rm(funct3, raw)?;
                }
                self.execute_fp_op(funct7, funct3, rd, rs1, rs2, raw)?;
                Ok(ExecResult::Next(next))
            }
            Instruction::VSet {
                kind,
                rd,
                rs1,
                rs2,
                imm,
            } => {
                self.check_vs(raw)?;
                let vl = self.execute_vset(kind, rd, rs1, rs2, imm, raw)?;
                self.set_reg(rd, vl);
                self.csrs.set_vs_dirty();
                Ok(ExecResult::Next(next))
            }
            Instruction::VLoad {
                eew,
                nf,
                mop,
                vm,
                vd,
                rs1,
                vs2,
            } => {
                self.check_vs(raw)?;
                self.execute_vload(eew, nf, mop, vm, vd, rs1, vs2, raw)?;
                self.csrs.set_vs_dirty();
                Ok(ExecResult::Next(next))
            }
            Instruction::VStore {
                eew,
                nf,
                mop,
                vm,
                vd,
                rs1,
                vs2,
            } => {
                self.check_vs(raw)?;
                self.execute_vstore(eew, nf, mop, vm, vd, rs1, vs2, raw)?;
                self.csrs.set_vs_dirty();
                Ok(ExecResult::Next(next))
            }
            Instruction::VOp {
                funct6,
                funct3,
                vm,
                vd,
                vs1,
                vs2,
            } => {
                self.check_vs(raw)?;
                self.execute_vop(funct6, funct3, vm, vd, vs1, vs2, raw)?;
                self.csrs.set_vs_dirty();
                Ok(ExecResult::Next(next))
            }
            Instruction::Illegal(raw) => Err(self.illegal(raw)),
        }
    }

    /// Hypervisor load (HLV/HLVX, H, Stage 4): load from guest
    /// memory with the guest's translation, effective privilege
    /// from `hstatus`.SPVP. Valid in M/HS, or in U when
    /// `hstatus`.HU=1; in VS-mode it is a virtual-instruction
    /// exception. The bus state is switched to the guest's for
    /// the access and restored after (also on a fault — the
    /// next `step()` re-syncs, but restoring here keeps the
    /// faulting step's state consistent for the trap handler).
    /// `kind`: 0=B, 1=BU, 2=H, 3=HU, 4=W, 5=WU, 6=D, 7=X.HU,
    /// 8=X.WU.
    fn execute_hlv(
        &mut self,
        kind: u32,
        rd: usize,
        rs1: usize,
        raw: u32,
        next: u64,
    ) -> Result<ExecResult, Trap> {
        if self.virt {
            return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
        }
        if self.privilege == PrivilegeMode::User && self.csrs.raw(CSR_HSTATUS) & HSTATUS_HU == 0 {
            return Err(self.illegal(raw));
        }
        let addr = self.reg(rs1);
        let hlvx = matches!(kind, 7 | 8);
        self.sync_hlv_state();
        if hlvx {
            self.bus.set_hlvx(true);
        }
        let result = (|| {
            Ok(match kind {
                0 => crate::decode::sext(self.bus.read_u8(addr)? as u64, 8),
                1 => self.bus.read_u8(addr)? as u64,
                2 => crate::decode::sext(self.bus.read_u16(addr)? as u64, 16),
                3 => self.bus.read_u16(addr)? as u64,
                4 => crate::decode::sext(self.bus.read_u32(addr)? as u64, 32),
                5 => self.bus.read_u32(addr)? as u64,
                6 => self.bus.read_u64(addr)?,
                7 => crate::decode::sext(self.bus.read_u16(addr)? as u64, 16),
                8 => self.bus.read_u32(addr)? as u64,
                _ => unreachable!("decoder validates HLV kind"),
            })
        })();
        if hlvx {
            self.bus.set_hlvx(false);
        }
        self.sync_vm_state();
        let value = match result {
            Ok(v) => v,
            Err(t) => {
                self.hlv_trap_gva = true;
                return Err(t);
            }
        };
        self.set_reg(rd, value);
        Ok(ExecResult::Next(next))
    }

    /// Hypervisor store (HSV, H, Stage 4): the store half of
    /// HLV — same privilege rules and bus-state switch.
    /// `kind`: 0=B, 1=H, 2=W, 3=D.
    fn execute_hsv(
        &mut self,
        kind: u32,
        rs1: usize,
        rs2: usize,
        raw: u32,
        next: u64,
    ) -> Result<ExecResult, Trap> {
        if self.virt {
            return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
        }
        if self.privilege == PrivilegeMode::User && self.csrs.raw(CSR_HSTATUS) & HSTATUS_HU == 0 {
            return Err(self.illegal(raw));
        }
        let addr = self.reg(rs1);
        let value = self.reg(rs2);
        self.sync_hlv_state();
        let result = match kind {
            0 => self.bus.write_u8(addr, value as u8),
            1 => self.bus.write_u16(addr, value as u16),
            2 => self.bus.write_u32(addr, value as u32),
            3 => self.bus.write_u64(addr, value),
            _ => unreachable!("decoder validates HSV kind"),
        };
        self.sync_vm_state();
        if let Err(t) = result {
            self.hlv_trap_gva = true;
            return Err(t);
        }
        Ok(ExecResult::Next(next))
    }

    /// Execute one AMO / LR / SC / AMOCAS instruction (opcode 0x2f).
    ///
    /// All accesses go through the [`MemoryBus`], so permission and
    /// alignment faults surface as traps. Misaligned addresses fault
    /// as Store/AMO address misaligned (cause 6), per the spec.
    /// LR sets [`Cpu::reservation`]; SC succeeds only while the
    /// reservation still names this address, and always clears it
    /// (success or failure). LR/SC have no B/H form (Zabha omits
    /// them). AMOCAS (Zacas, funct5 5) compares the loaded value
    /// with `rd` and stores `rs2` on a match, returning the old
    /// value in `rd`; the Q form uses register pairs (rd/rd+1,
    /// rs2/rs2+1), which must be even-numbered, and an x0 pair
    /// reads as zero (compare/swap) or discards the result (rd).
    fn execute_amo(
        &mut self,
        funct3: u32,
        funct5: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        let addr = self.reg(rs1);
        // Width: 0 = B (Zabha), 1 = H (Zabha), 2 = W, 3 = D,
        // 4 = Q (AMOCAS only, Zacas).
        let size: u64 = match funct3 {
            0 => 1,
            1 => 2,
            2 => 4,
            3 => 8,
            4 => 16,
            _ => return Err(self.illegal(raw)),
        };
        if !addr.is_multiple_of(size) {
            return Err(Trap::new(TrapKind::StoreAddressMisaligned, addr));
        }
        let b = self.reg(rs2);
        match funct5 {
            2 => {
                // LR: W/D only — no B/H form. Load and set the
                // reservation, in this CPU and in the shared bus
                // (so another hart's store to this address
                // invalidates it — see
                // `MemoryBus::reservation_valid`). The bus call
                // does both the load and the registration, so the
                // two cannot interleave with another hart's store.
                if !matches!(size, 4 | 8) {
                    return Err(self.illegal(raw));
                }
                let value = self.bus.lr(self.hart_id, addr, size)?;
                self.reservation = Some(addr);
                self.set_reg(rd, value);
                Ok(())
            }
            3 => {
                // SC: W/D only. Store only if the reservation is
                // still valid — this hart's field AND the shared
                // registry (a store by another hart clears the
                // registry entry even though this hart's field
                // still names it). The bus call checks the
                // registry and writes atomically; it also clears
                // the registry either way, and `clear_reservation`
                // below clears this CPU's field. Short-circuit:
                // when this CPU holds no reservation the bus is
                // never asked to write.
                if !matches!(size, 4 | 8) {
                    return Err(self.illegal(raw));
                }
                let ok =
                    self.reservation == Some(addr) && self.bus.sc(self.hart_id, addr, size, b)?;
                self.clear_reservation();
                self.set_reg(rd, if ok { 0 } else { 1 });
                Ok(())
            }
            5 => {
                // AMOCAS (Zacas): compare with rd, store rs2 on a
                // match, return the old value in rd.
                if size == 16 {
                    // Q: register pairs, even-numbered. An x0
                    // pair reads as zero (compare/swap) or
                    // discards the whole result (rd).
                    if !rd.is_multiple_of(2) || !rs2.is_multiple_of(2) {
                        return Err(self.illegal(raw));
                    }
                    let (clo, chi) = if rd == 0 {
                        (0, 0)
                    } else {
                        (self.reg(rd), self.reg(rd + 1))
                    };
                    let (slo, shi) = if rs2 == 0 {
                        (0, 0)
                    } else {
                        (self.reg(rs2), self.reg(rs2 + 1))
                    };
                    let (old_lo, old_hi) = self.bus.cas_q(addr, clo, chi, slo, shi)?;
                    if old_lo == clo && old_hi == chi && self.reservation == Some(addr) {
                        self.clear_reservation();
                    }
                    if rd != 0 {
                        self.set_reg(rd, old_lo);
                        self.set_reg(rd + 1, old_hi);
                    }
                    return Ok(());
                }
                let compare = self.reg(rd);
                let old = self.bus.cas(addr, size, compare, b)?;
                // A successful swap is a store to the reserved
                // address: it invalidates the reservation (the
                // bus write already cleared the shared registry
                // entry for every hart, including this one).
                let matched = match size {
                    1 => old as u8 == compare as u8,
                    2 => old as u16 == compare as u16,
                    4 => old as u32 == compare as u32,
                    _ => old == compare,
                };
                if matched && self.reservation == Some(addr) {
                    self.clear_reservation();
                }
                self.set_reg(rd, old);
                Ok(())
            }
            _ => {
                // AMO: read old, compute the new value, store it,
                // return the old value (sign-extended for B/H/W).
                // The bus call is atomic across harts; the default
                // trait implementation (private bus) is the old
                // read + compute + write.
                let op = match funct5 {
                    0 => AmoOp::Add,
                    1 => AmoOp::Swap,
                    4 => AmoOp::Xor,
                    8 => AmoOp::Or,
                    12 => AmoOp::And,
                    16 => AmoOp::Min,
                    20 => AmoOp::Max,
                    24 => AmoOp::Minu,
                    28 => AmoOp::Maxu,
                    _ => return Err(self.illegal(raw)),
                };
                let old = self.bus.amo(addr, size, op, b)?;
                // A store to the reserved address invalidates it
                // (the bus write above already cleared the shared
                // registry entry for every hart, including this one).
                if self.reservation == Some(addr) {
                    self.clear_reservation();
                }
                self.set_reg(rd, old);
                Ok(())
            }
        }
    }

    // ------------------------------------------------------------------
    // F extension (single-precision). Ported from the proven core's
    // `execute_fp` (its f32 paths), with three deliberate fixes:
    // * FMA opcode mapping: the proven core negated the wrong operand
    //   for FMSUB/FNMSUB and treated FNMSUB/FNMADD (0x4b/0x4f) as
    //   double. Here 0x43=a*b+c, 0x47=a*b-c, 0x4b=-(a*b)+c,
    //   0x4f=-(a*b)-c, with fmt (bits [26:25]) selecting S (0) vs D
    //   (1, illegal here). The decoder enforces fmt=0.
    // * Rounding: all five modes are real. Rust f32/f64 ops and
    //   `mul_add` give the single-rounded RNE result; the exact
    //   residual against it (f64 pairs, integer-mantissa parts,
    //   arbitrary-precision sums for FMA.D) adjusts it to RTZ /
    //   RDN / RUP / RMM. rm=7 (DYN) reads `frm` from fcsr. The
    //   proven core ignored rm entirely (its float-to-int
    //   conversions always truncated).
    // * fflags are actually accumulated (NV/DZ/OF/UF/NX) — the proven
    //   core's `set_fflags` was dead code — and signaling NaNs are
    //   canonicalized to quiet with NV set.
    // ------------------------------------------------------------------

    /// OR `flags` into `fcsr.fflags` (accumulating, per the spec).
    fn set_fflags(&mut self, flags: u64) {
        let cur = self.csrs.raw(CSR_FFLAGS);
        self.csrs.write(CSR_FFLAGS, cur | (flags & 0x1f));
    }

    /// Effective rounding mode for `rm`: DYN (7) reads `frm` from
    /// fcsr. 0 RNE, 1 RTZ, 2 RDN, 3 RUP, 4 RMM (5/6 reserved —
    /// the decoder rejects them where rm is an operand).
    fn effective_rm(&self, rm: u32) -> u32 {
        if rm == 7 {
            (self.csrs.raw(CSR_FRM) & 0x7) as u32
        } else {
            rm
        }
    }

    /// Reserved dynamic rounding mode check: an instruction
    /// whose rm field is DYN (7), or a vector FP op that rounds
    /// per `frm`, executed while `frm` holds a reserved value
    /// (5-7) traps illegal. (Current spec makes the behavior
    /// reserved; trapping is explicitly still valid and matches
    /// the Sail reference model ACT4 compares against.)
    fn check_dyn_rm(&self, rm: u32, raw: u32) -> Result<(), Trap> {
        if rm == 7 && self.csrs.raw(CSR_FRM) & 0x7 > 4 {
            return Err(self.illegal(raw));
        }
        Ok(())
    }

    /// Execute one FMA instruction (opcodes 0x43/0x47/0x4b/0x4f).
    /// `mul_add` gives the single-rounded RNE result; the exact
    /// residual adjusts it to the effective rounding mode (an f64
    /// pair for S, arbitrary-precision parts for D when rm != RNE).
    /// `is_double` selects S (f32) vs D (f64). `rs` is
    /// [rs1, rs2, rs3].
    fn execute_fma(
        &mut self,
        opcode: u32,
        rm: u32,
        rd: usize,
        rs: [usize; 3],
        is_double: bool,
        raw: u32,
    ) -> Result<(), Trap> {
        // The opcode selects which operand is negated — 0x47 negates
        // c (FMSUB: a*b-c), 0x4b negates a (FNMSUB: -(a*b)+c), 0x4f
        // negates both (FNMADD: -(a*b)-c). This is the Round 4a fix
        // to the proven core, which negated the wrong operand and
        // read fmt off the opcode instead of the fmt bits.
        if is_double {
            let (orig_a, orig_b, orig_c) =
                (self.f64_of(rs[0]), self.f64_of(rs[1]), self.f64_of(rs[2]));
            let (mut a, b, mut c) = (orig_a, orig_b, orig_c);
            match opcode {
                0x43 => {}      // FMADD:  a*b + c
                0x47 => c = -c, // FMSUB:  a*b - c
                0x4b => a = -a, // FNMSUB: -(a*b) + c
                0x4f => {
                    a = -a;
                    c = -c;
                } // FNMADD: -(a*b) - c
                _ => return Err(self.illegal(raw)),
            }
            let (result, flags) = Self::arith_f64(FpOp::Fma, a, b, c, self.effective_rm(rm));
            self.set_fflags(flags);
            self.set_f64(rd, result);
            return Ok(());
        }
        let (orig_a, orig_b, orig_c) = (self.f32_of(rs[0]), self.f32_of(rs[1]), self.f32_of(rs[2]));
        let (mut a, b, mut c) = (orig_a, orig_b, orig_c);
        match opcode {
            0x43 => {}      // FMADD:  a*b + c
            0x47 => c = -c, // FMSUB:  a*b - c
            0x4b => a = -a, // FNMSUB: -(a*b) + c
            0x4f => {
                a = -a;
                c = -c;
            } // FNMADD: -(a*b) - c
            _ => return Err(self.illegal(raw)),
        }
        let (result, flags) = Self::arith_f32(FpOp::Fma, a, b, c, self.effective_rm(rm));
        self.set_fflags(flags);
        self.set_f32(rd, result);
        Ok(())
    }

    /// Execute one FP-OP instruction (opcode 0x53, single-precision
    /// or half-precision destination). Double-precision destinations
    /// (odd funct7) go to [`Self::execute_fp_op_d`]. Note the fmt
    /// bits are funct7[1:0] (00=S, 01=D, 10=H), so 0x20 is FP-to-FP
    /// to S, 0x60 is float-to-int (.S), and 0x68 is int-to-float (.S)
    /// — the proven core had 0x20/0x60 swapped and 0x22/0x23
    /// mislabelled as FCVT.S.D / FCVT.D.S (they are FCVT.H.D /
    /// FCVT.Q.S); see ROUNDLOG.md.
    fn execute_fp_op(
        &mut self,
        funct7: u32,
        funct3: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        if funct7 & 1 == 1 {
            return self.execute_fp_op_d(funct7, funct3, rd, rs1, rs2, raw);
        }
        match funct7 {
            0x00 | 0x04 | 0x08 | 0x0c => {
                // FADD / FSUB / FMUL / FDIV (funct3 is rm).
                let op = match funct7 {
                    0x00 => FpOp::Add,
                    0x04 => FpOp::Sub,
                    0x08 => FpOp::Mul,
                    _ => FpOp::Div,
                };
                let (result, flags) = Self::arith_f32(
                    op,
                    self.f32_of(rs1),
                    self.f32_of(rs2),
                    0.0,
                    self.effective_rm(funct3),
                );
                self.set_fflags(flags);
                self.set_f32(rd, result);
                Ok(())
            }
            0x2c => {
                // FSQRT.S (rs2 == 0, decoder-checked; funct3 is rm).
                let (result, flags) = Self::arith_f32(
                    FpOp::Sqrt,
                    self.f32_of(rs1),
                    0.0,
                    0.0,
                    self.effective_rm(funct3),
                );
                self.set_fflags(flags);
                self.set_f32(rd, result);
                Ok(())
            }
            0x10 => {
                // FSGNJ / FSGNJN / FSGNJX: pure bit manipulation, no
                // flags, NaN payloads preserved (unlike arithmetic).
                let a = self.f32_of(rs1);
                let b = self.f32_of(rs2);
                let sign = match funct3 {
                    0 => b.to_bits() >> 31,
                    1 => !(b.to_bits() >> 31) & 1,
                    2 => (a.to_bits() ^ b.to_bits()) >> 31,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f32(
                    rd,
                    f32::from_bits((a.to_bits() & 0x7fff_ffff) | (sign << 31)),
                );
                Ok(())
            }
            0x14 => {
                // FMIN / FMAX (funct3 0/1): a signaling NaN sets
                // NV but the result is still the other operand
                // (both NaN gives the canonical NaN); a quiet
                // NaN yields the other operand with no flag.
                // (Stage 2: the old code returned the canonical
                // NaN for any signaling NaN, failing riscv-tests
                // fmin test 20 — fmax(1.0, sNaN) must give 1.0
                // with NV set.) FMINM / FMAXM (Zfa, funct3 2/3):
                // any NaN input yields the canonical NaN (NV
                // only if it is signaling).
                let a = self.f32_of(rs1);
                let b = self.f32_of(rs2);
                let any_nan = a.is_nan() || b.is_nan();
                let any_snan = f32_is_signaling_nan(a) || f32_is_signaling_nan(b);
                if matches!(funct3, 2 | 3) && any_nan {
                    if any_snan {
                        self.set_fflags(FF_NV);
                    }
                    self.set_f32(rd, F32_QNAN);
                    return Ok(());
                }
                if any_snan {
                    self.set_fflags(FF_NV);
                }
                if a.is_nan() && b.is_nan() {
                    self.set_f32(rd, F32_QNAN);
                    return Ok(());
                }
                let r = match funct3 {
                    0 | 2 => fmin_f32(a, b),
                    1 | 3 => fmax_f32(a, b),
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f32(rd, r);
                Ok(())
            }
            0x16 => {
                // FMINM.H / FMAXM.H (Zfa; decoder guarantees
                // funct3 2/3): any NaN input yields the canonical
                // half NaN (NV only if signaling); otherwise the
                // min/max operand's bits, with -0 winning for min
                // and +0 for max on ties.
                let a = self.f16_of(rs1);
                let b = self.f16_of(rs2);
                if (a & 0x7c00 == 0x7c00 && a & 0x03ff != 0)
                    || (b & 0x7c00 == 0x7c00 && b & 0x03ff != 0)
                {
                    if f16_is_signaling_nan(a) || f16_is_signaling_nan(b) {
                        self.set_fflags(FF_NV);
                    }
                    self.set_f16(rd, F16_QNAN_BITS);
                    return Ok(());
                }
                let av = f16_to_f32(a);
                let bv = f16_to_f32(b);
                let pick_a = if funct3 == 2 {
                    av < bv || (av == bv && a & 0x8000 != 0)
                } else {
                    av > bv || (av == bv && a & 0x8000 == 0)
                };
                self.set_f16(rd, if pick_a { a } else { b });
                Ok(())
            }
            0x20 => {
                // FP-to-FP, destination S (decoder guarantees rs2
                // in {1, 2, 4, 5}, funct3 is rm): FCVT.S.D /
                // FCVT.S.H, and FROUND.S / FROUNDNX.S (Zfa, rs2
                // 4/5): round to an integer-valued float. Zero and
                // inf are copied; a NaN canonicalizes (NV only if
                // signaling); FROUNDNX also sets NX when inexact.
                if matches!(rs2, 4 | 5) {
                    let a = self.f32_of(rs1);
                    if a.is_nan() {
                        if f32_is_signaling_nan(a) {
                            self.set_fflags(FF_NV);
                        }
                        self.set_f32(rd, F32_QNAN);
                        return Ok(());
                    }
                    if a == 0.0 || a.is_infinite() {
                        self.set_f32(rd, a);
                        return Ok(());
                    }
                    let rm = self.effective_rm(funct3);
                    let r = round_to_integral_f64(a as f64, rm) as f32;
                    if rs2 == 5 && (r as f64) != a as f64 {
                        self.set_fflags(FF_NX);
                    }
                    self.set_f32(rd, r);
                    return Ok(());
                }
                match rs2 {
                    1 => {
                        // FCVT.S.D: f64 -> f32.
                        let a = self.f64_of(rs1);
                        let rm = self.effective_rm(funct3);
                        let r = if a.is_nan() {
                            if f64_is_signaling_nan(a) {
                                self.set_fflags(FF_NV);
                            }
                            F32_QNAN
                        } else {
                            let r = fcvt_f32_from_exact(a, rm);
                            let inexact = a.is_finite() && r as f64 != a;
                            let overflow = a.abs() >= 340282366920938463463374607431768211456.0;
                            self.set_fflags(Self::fp32_flags(r, inexact, overflow, false));
                            r
                        };
                        self.set_f32(rd, r);
                        Ok(())
                    }
                    2 => {
                        // FCVT.S.H (Zfhmin): f16 -> f32, exact; a
                        // NaN canonicalizes (sNaN sets NV).
                        let h = self.f16_of(rs1);
                        if h & 0x7c00 == 0x7c00 && h & 0x03ff != 0 {
                            if f16_is_signaling_nan(h) {
                                self.set_fflags(FF_NV);
                            }
                            self.set_f32(rd, F32_QNAN);
                        } else {
                            self.set_f32(rd, f16_to_f32(h));
                        }
                        Ok(())
                    }
                    _ => Err(self.illegal(raw)),
                }
            }
            0x22 => {
                // FP-to-FP, destination H (Zfhmin; decoder
                // guarantees rs2 in {0, 1, 4, 5}, funct3 is rm):
                // FCVT.H.S / FCVT.H.D, and FROUND.H / FROUNDNX.H
                // (Zfa, rs2 4/5). FROUND.H reuses the pure f16
                // conversion core without its conversion flags
                // (an integral half value converts back exactly).
                if matches!(rs2, 4 | 5) {
                    let h = self.f16_of(rs1);
                    if h & 0x7c00 == 0x7c00 && h & 0x03ff != 0 {
                        if f16_is_signaling_nan(h) {
                            self.set_fflags(FF_NV);
                        }
                        self.set_f16(rd, F16_QNAN_BITS);
                        return Ok(());
                    }
                    if h & 0x7c00 == 0x7c00 || h & 0x7fff == 0 {
                        self.set_f16(rd, h);
                        return Ok(());
                    }
                    let rm = self.effective_rm(funct3);
                    let v = f16_to_f32(h) as f64;
                    let rounded = round_to_integral_f64(v, rm) as f32;
                    let (bits, _) = Self::f16_convert_f32(rounded, 0);
                    if rs2 == 5 && (rounded as f64) != v {
                        self.set_fflags(FF_NX);
                    }
                    self.set_f16(rd, bits);
                    return Ok(());
                }
                let rm = self.effective_rm(funct3);
                let r = match rs2 {
                    0 => self.fcvt_f16_from_f32(self.f32_of(rs1), rm),
                    1 => self.fcvt_f16_from_f64(self.f64_of(rs1), rm),
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f16(rd, r);
                Ok(())
            }
            0x52 => {
                // FLEQ.H / FLTQ.H (Zfa; decoder guarantees funct3
                // 4/5): quiet comparisons — NV only on a signaling
                // NaN input.
                let a = self.f16_of(rs1);
                let b = self.f16_of(rs2);
                if f16_is_signaling_nan(a) || f16_is_signaling_nan(b) {
                    self.set_fflags(FF_NV);
                }
                let av = f16_to_f32(a);
                let bv = f16_to_f32(b);
                let r = match funct3 {
                    4 => (av <= bv) as u64,
                    5 => (av < bv) as u64,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, r);
                Ok(())
            }
            0x50 => {
                // FLE / FLT are *signaling* comparisons (the F
                // spec): NV is set if either input is NaN, quiet
                // or signaling — the earlier code only set NV for
                // signaling NaNs, which was wrong. FEQ and the Zfa
                // quiet forms FLEQ / FLTQ (funct3 4/5) set NV only
                // for signaling NaNs. NaN compares false in all
                // cases (except FEQ/FLEQ/FLTQ semantics below,
                // which Rust's comparisons give directly).
                let a = self.f32_of(rs1);
                let b = self.f32_of(rs2);
                let any_nan = a.is_nan() || b.is_nan();
                let any_snan = f32_is_signaling_nan(a) || f32_is_signaling_nan(b);
                if (matches!(funct3, 0 | 1) && any_nan) || any_snan {
                    self.set_fflags(FF_NV);
                }
                let r = match funct3 {
                    0 | 4 => (a <= b) as u64,
                    1 | 5 => (a < b) as u64,
                    2 => (a == b) as u64,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, r);
                Ok(())
            }
            0x60 => {
                // FCVT.W / FCVT.WU / FCVT.L / FCVT.LU.S (rs2 selects,
                // funct3 is rm) — float to int.
                let a = self.f32_of(rs1);
                let v = self.fcvt_int_f32(a, rs2, funct3)?;
                self.set_reg(rd, v);
                Ok(())
            }
            0x68 => {
                // FCVT.S.W / FCVT.S.WU / FCVT.S.L / FCVT.S.LU (rs2
                // selects, funct3 is rm) — int to float.
                let x = self.reg(rs1);
                let rm = self.effective_rm(funct3);
                let parts = match rs2 {
                    0 => Parts {
                        neg: (x as i32) < 0,
                        mant: (x as i32).unsigned_abs() as u128,
                        exp: 0,
                    },
                    1 => Parts {
                        neg: false,
                        mant: (x as u32) as u128,
                        exp: 0,
                    },
                    2 => Parts {
                        neg: (x as i64) < 0,
                        mant: (x as i64).unsigned_abs() as u128,
                        exp: 0,
                    },
                    3 => Parts {
                        neg: false,
                        mant: x as u128,
                        exp: 0,
                    },
                    _ => return Err(self.illegal(raw)),
                };
                let (r, inexact) = fcvt_f32_from_int_parts(parts, rm);
                if inexact {
                    self.set_fflags(FF_NX);
                }
                self.set_f32(rd, r);
                Ok(())
            }
            0x72 => {
                // FMV.X.H (Zfhmin; decoder guarantees rs2 == 0,
                // funct3 == 0): the 16 half bits, sign-extended.
                // This is a bit move, not a value read, so the
                // raw low 16 bits move even when the register is
                // not NaN-boxed (f16_of would canonicalize).
                self.set_reg(rd, crate::decode::sext16(self.fregs[rs1] as u16));
                Ok(())
            }
            0x7a => {
                // FMV.H.X (Zfhmin, rs2 0, funct3 0): low 16 bits
                // of the integer register become a NaN-boxed half.
                // FLI.H (Zfa, rs2 1): load a constant from the
                // table, indexed by rs1; never sets fflags.
                if rs2 == 1 {
                    self.set_f16(rd, FLI_H_BITS[rs1]);
                } else {
                    self.set_f16(rd, self.reg(rs1) as u16);
                }
                Ok(())
            }
            0x70 => {
                // FMV.X.W (funct3 0) / FCLASS.S (funct3 1); the
                // decoder guarantees rs2 == 0. No flags. (Stage 2:
                // the old code dispatched on rs2, so the real
                // fclass.s encoding trapped as illegal.)
                match funct3 {
                    0 => {
                        self.set_reg(rd, crate::decode::sext32(self.fregs[rs1] as u32));
                    }
                    1 => {
                        self.set_reg(rd, fclass_f32(self.f32_of(rs1)));
                    }
                    _ => return Err(self.illegal(raw)),
                }
                Ok(())
            }
            0x78 => {
                // FMV.W.X (rs2 0) / FLI.S (Zfa, rs2 1, funct3 0):
                // FLI loads a constant from the table, indexed by
                // rs1, and never sets fflags.
                if rs2 == 1 {
                    self.set_f32(rd, f32::from_bits(FLI_S_BITS[rs1]));
                } else {
                    self.set_f32(rd, f32::from_bits(self.reg(rs1) as u32));
                }
                Ok(())
            }
            0x79 => Err(self.illegal(raw)), // odd funct7: handled by the D executor
            _ => Err(self.illegal(raw)),
        }
    }

    /// Execute one FP-OP instruction (opcode 0x53, double-precision
    /// destination: odd funct7). Mirrors the S executor, on f64 with
    /// raw-bit storage (no NaN-boxing for doubles). Same FCVT
    /// correction as the S executor: 0x21 is FP-to-FP to D, 0x61 is
    /// float-to-int (.D), 0x69 is int-to-float (.D).
    ///
    /// Ported from the proven core's double paths, with the same
    /// fixes as the S port: FSGNJ is a bit op (the proven core used
    /// float arithmetic, which mangles NaN payloads and -0), FMIN /
    /// FMAX use the spec's NaN / signed-zero rules (not Rust's
    /// `min`/`max`), conversions are rm-aware (the proven core always
    /// truncated), fflags are accumulated, and signaling NaNs
    /// canonicalize with NV. FMV.D.X (0x79, rs2 0) moves the raw
    /// 64 bits; FLI.D (rs2 1, Zfa) loads a table constant.
    fn execute_fp_op_d(
        &mut self,
        funct7: u32,
        funct3: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        match funct7 {
            0x01 | 0x05 | 0x09 | 0x0d => {
                // FADD.D / FSUB.D / FMUL.D / FDIV.D (funct3 is rm).
                let op = match funct7 {
                    0x01 => FpOp::Add,
                    0x05 => FpOp::Sub,
                    0x09 => FpOp::Mul,
                    _ => FpOp::Div,
                };
                let (result, flags) = Self::arith_f64(
                    op,
                    self.f64_of(rs1),
                    self.f64_of(rs2),
                    0.0,
                    self.effective_rm(funct3),
                );
                self.set_fflags(flags);
                self.set_f64(rd, result);
                Ok(())
            }
            0x2d => {
                // FSQRT.D (rs2 == 0, decoder-checked; funct3 is rm).
                let (result, flags) = Self::arith_f64(
                    FpOp::Sqrt,
                    self.f64_of(rs1),
                    0.0,
                    0.0,
                    self.effective_rm(funct3),
                );
                self.set_fflags(flags);
                self.set_f64(rd, result);
                Ok(())
            }
            0x11 => {
                // FSGNJ.D / FSGNJN.D / FSGNJX.D: pure bit
                // manipulation, no flags, NaN payloads preserved.
                let a = self.f64_of(rs1);
                let b = self.f64_of(rs2);
                let sign = match funct3 {
                    0 => b.to_bits() >> 63,
                    1 => !(b.to_bits() >> 63) & 1,
                    2 => (a.to_bits() ^ b.to_bits()) >> 63,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f64(
                    rd,
                    f64::from_bits((a.to_bits() & 0x7fff_ffff_ffff_ffff) | (sign << 63)),
                );
                Ok(())
            }
            0x15 => {
                // FMIN.D / FMAX.D (funct3 0/1) and FMINM.D /
                // FMAXM.D (Zfa, funct3 2/3): same NaN rules as
                // the S executor — a signaling NaN sets NV but
                // the plain forms still return the other operand
                // (Stage 2: fmax(1.0, sNaN) must give 1.0).
                let a = self.f64_of(rs1);
                let b = self.f64_of(rs2);
                let any_nan = a.is_nan() || b.is_nan();
                let any_snan = f64_is_signaling_nan(a) || f64_is_signaling_nan(b);
                if matches!(funct3, 2 | 3) && any_nan {
                    if any_snan {
                        self.set_fflags(FF_NV);
                    }
                    self.set_f64(rd, F64_QNAN);
                    return Ok(());
                }
                if any_snan {
                    self.set_fflags(FF_NV);
                }
                if a.is_nan() && b.is_nan() {
                    self.set_f64(rd, F64_QNAN);
                    return Ok(());
                }
                let r = match funct3 {
                    0 | 2 => fmin_f64(a, b),
                    1 | 3 => fmax_f64(a, b),
                    _ => return Err(self.illegal(raw)),
                };
                self.set_f64(rd, r);
                Ok(())
            }
            0x21 => {
                // FP-to-FP, destination D (decoder guarantees rs2
                // in {0, 2, 4, 5}, funct3 is rm): FCVT.D.S /
                // FCVT.D.H, and FROUND.D / FROUNDNX.D (Zfa, rs2
                // 4/5) — same rules as FROUND.S.
                if matches!(rs2, 4 | 5) {
                    let a = self.f64_of(rs1);
                    if a.is_nan() {
                        if f64_is_signaling_nan(a) {
                            self.set_fflags(FF_NV);
                        }
                        self.set_f64(rd, F64_QNAN);
                        return Ok(());
                    }
                    if a == 0.0 || a.is_infinite() {
                        self.set_f64(rd, a);
                        return Ok(());
                    }
                    let rm = self.effective_rm(funct3);
                    let r = round_to_integral_f64(a, rm);
                    if rs2 == 5 && r != a {
                        self.set_fflags(FF_NX);
                    }
                    self.set_f64(rd, r);
                    return Ok(());
                }
                match rs2 {
                    0 => {
                        // FCVT.D.S: f32 -> f64, always exact; a NaN
                        // canonicalizes (sNaN sets NV).
                        let a = self.f32_of(rs1);
                        if a.is_nan() {
                            if f32_is_signaling_nan(a) {
                                self.set_fflags(FF_NV);
                            }
                            self.set_f64(rd, F64_QNAN);
                        } else {
                            self.set_f64(rd, a as f64);
                        }
                        Ok(())
                    }
                    2 => {
                        // FCVT.D.H (Zfhmin): f16 -> f64, exact; a
                        // NaN canonicalizes (sNaN sets NV).
                        let h = self.f16_of(rs1);
                        if h & 0x7c00 == 0x7c00 && h & 0x03ff != 0 {
                            if f16_is_signaling_nan(h) {
                                self.set_fflags(FF_NV);
                            }
                            self.set_f64(rd, F64_QNAN);
                        } else {
                            self.set_f64(rd, f16_to_f64(h));
                        }
                        Ok(())
                    }
                    _ => Err(self.illegal(raw)),
                }
            }
            0x51 => {
                // FLE.D / FLT.D are signaling (NV on any NaN);
                // FEQ.D and FLEQ.D / FLTQ.D (Zfa, funct3 4/5)
                // are quiet (NV only on signaling NaNs).
                let a = self.f64_of(rs1);
                let b = self.f64_of(rs2);
                let any_nan = a.is_nan() || b.is_nan();
                let any_snan = f64_is_signaling_nan(a) || f64_is_signaling_nan(b);
                if (matches!(funct3, 0 | 1) && any_nan) || any_snan {
                    self.set_fflags(FF_NV);
                }
                let r = match funct3 {
                    0 | 4 => (a <= b) as u64,
                    1 | 5 => (a < b) as u64,
                    2 => (a == b) as u64,
                    _ => return Err(self.illegal(raw)),
                };
                self.set_reg(rd, r);
                Ok(())
            }
            0x61 => {
                // FCVT.W / FCVT.WU / FCVT.L / FCVT.LU.D (rs2
                // selects, funct3 is rm) — float to int. Plus
                // FCVTMOD.W.D (Zfa, rs2 8, rm must be RTZ):
                // like FCVT.W.D but always RTZ, and the result
                // is the low 32 bits of the unbounded truncated
                // value, sign-extended (no saturation); NaN/inf
                // give 0 with NV, and NX is set when inexact.
                if rs2 == 8 {
                    let a = self.f64_of(rs1);
                    if a.is_nan() || a.is_infinite() {
                        self.set_fflags(FF_NV);
                        self.set_reg(rd, 0);
                        return Ok(());
                    }
                    let t = a.trunc();
                    // Out-of-range finite values raise NV (like
                    // FCVT.W.D) even though the result is the
                    // wrapped low 32 bits, not the saturated
                    // value. (Stage 2: the old code never set NV
                    // here, failing riscv-tests fcvtmod test 8 —
                    // 2^31 must give NV with 0xffffffff80000000.)
                    // NX is only set when the value is in range
                    // but inexact: an out-of-range value reports
                    // NV alone (test 19 — just under 2^32, inexact
                    // and out of range, expects flags 0x10).
                    let out_of_range = t >= 2_147_483_648.0 || t < -2_147_483_648.0;
                    if out_of_range {
                        self.set_fflags(FF_NV);
                    } else if t != a {
                        self.set_fflags(FF_NX);
                    }
                    let low = t.rem_euclid(4_294_967_296.0) as u64;
                    self.set_reg(
                        rd,
                        if low >= 0x8000_0000 {
                            low | 0xffff_ffff_0000_0000
                        } else {
                            low
                        },
                    );
                    return Ok(());
                }
                let a = self.f64_of(rs1);
                let v = self.fcvt_int_f64(a, rs2, funct3)?;
                self.set_reg(rd, v);
                Ok(())
            }
            0x69 => {
                // FCVT.D.W / FCVT.D.WU / FCVT.D.L / FCVT.D.LU (rs2
                // selects, funct3 is rm) — int to float.
                let x = self.reg(rs1);
                let rm = self.effective_rm(funct3);
                let (r, inexact) = match rs2 {
                    0 => {
                        let v = x as i32 as i64;
                        (v as f64, false) // i32 is always exact in f64
                    }
                    1 => {
                        let v = x as u32 as u64;
                        (v as f64, false) // u32 is always exact in f64
                    }
                    2 => fcvt_f64_from_i64(x as i64, rm),
                    3 => fcvt_f64_from_u64(x, rm),
                    _ => return Err(self.illegal(raw)),
                };
                if inexact {
                    self.set_fflags(FF_NX);
                }
                self.set_f64(rd, r);
                Ok(())
            }
            0x71 => {
                // FMV.X.D (funct3 0) / FCLASS.D (funct3 1); the
                // decoder guarantees rs2 == 0. No flags.
                // FMV.X.D moves the full 64 bits (no sign extension).
                match funct3 {
                    0 => {
                        self.set_reg(rd, self.fregs[rs1]);
                    }
                    1 => {
                        self.set_reg(rd, fclass_f64(self.f64_of(rs1)));
                    }
                    _ => return Err(self.illegal(raw)),
                }
                Ok(())
            }
            0x79 => {
                // FMV.D.X (rs2 0): the 64 integer bits become the
                // double, no conversion. FLI.D (Zfa, rs2 1):
                // load a constant from the table, indexed by rs1;
                // never sets fflags. (Stage 2: the old code had
                // no FMV.D.X arm — fmv.d.x trapped as illegal,
                // which broke riscv-tests fclass/fcvt/move.)
                if rs2 == 1 {
                    self.set_f64(rd, f64::from_bits(FLI_D_BITS[rs1]));
                } else {
                    self.set_f64(rd, f64::from_bits(self.reg(rs1)));
                }
                Ok(())
            }
            _ => Err(self.illegal(raw)),
        }
    }

    /// Float-to-int conversion (FCVT.W/WU/L/LU.D): NaN and overflow
    /// saturate to the target max/min with NV set; otherwise the value
    /// is rounded per `rm` (all five modes; DYN reads `frm`)
    /// and NX is set if rounding changed it. Mirrors
    /// [`Self::fcvt_int_f32`] with f64 bounds.
    fn fcvt_int_f64(&mut self, a: f64, rs2: usize, rm: u32) -> Result<u64, Trap> {
        if a.is_nan() {
            self.set_fflags(FF_NV);
            return Ok(match rs2 {
                0 => crate::decode::sext32(i32::MAX as u32),
                1 => crate::decode::sext32(u32::MAX),
                2 => i64::MAX as u64,
                3 => u64::MAX,
                _ => unreachable!("decoder validates FCVT.W/WU/L/LU.D rs2"),
            });
        }
        let r = round_to_integral_f64(a, self.effective_rm(rm));
        let (value, overflow) = match rs2 {
            0 => {
                if r >= 2_147_483_648.0 {
                    (crate::decode::sext32(i32::MAX as u32), true)
                } else if r < -2_147_483_648.0 {
                    (crate::decode::sext32(i32::MIN as u32), true)
                } else {
                    (crate::decode::sext32(r as i32 as u32), false)
                }
            }
            1 => {
                // Unsigned: a negative input saturates to 0, not
                // to u32::MAX (Stage 2: the old code returned
                // 0xffffffff for -3.0, failing riscv-tests
                // fcvt_w test 12). NaN still gives u32::MAX —
                // that case is handled above.
                if r < 0.0 {
                    (0, true)
                } else if r >= 4_294_967_296.0 {
                    (crate::decode::sext32(u32::MAX), true)
                } else {
                    (crate::decode::sext32(r as u32), false)
                }
            }
            2 => {
                if r >= 9_223_372_036_854_775_808.0 {
                    (i64::MAX as u64, true)
                } else if r < -9_223_372_036_854_775_808.0 {
                    (i64::MIN as u64, true)
                } else {
                    (r as i64 as u64, false)
                }
            }
            3 => {
                // Unsigned: a negative input saturates to 0.
                if r < 0.0 {
                    (0, true)
                } else if r >= 18_446_744_073_709_551_616.0 {
                    (u64::MAX, true)
                } else {
                    (r as u64, false)
                }
            }
            _ => unreachable!("decoder validates FCVT.W/WU/L/LU.D rs2"),
        };
        if overflow {
            self.set_fflags(FF_NV);
        } else if r != a {
            self.set_fflags(FF_NX);
        }
        Ok(value)
    }

    /// Float-to-int conversion (FCVT.W/WU/L/LU.S): NaN and overflow
    /// saturate to the target max/min with NV set; otherwise the value
    /// is rounded per `rm` (all five modes; DYN reads `frm`)
    /// and NX is set if rounding changed it.
    fn fcvt_int_f32(&mut self, a: f32, rs2: usize, rm: u32) -> Result<u64, Trap> {
        if a.is_nan() {
            self.set_fflags(FF_NV);
            return Ok(match rs2 {
                0 => crate::decode::sext32(i32::MAX as u32),
                1 => crate::decode::sext32(u32::MAX),
                2 => i64::MAX as u64,
                3 => u64::MAX,
                _ => unreachable!("decoder validates FCVT.W/WU/L/LU.S rs2"),
            });
        }
        let r = round_to_integral_f64(a as f64, self.effective_rm(rm));
        let (value, overflow) = match rs2 {
            0 => {
                if r >= 2_147_483_648.0 {
                    (crate::decode::sext32(i32::MAX as u32), true)
                } else if r < -2_147_483_648.0 {
                    (crate::decode::sext32(i32::MIN as u32), true)
                } else {
                    (crate::decode::sext32(r as i32 as u32), false)
                }
            }
            1 => {
                // Unsigned: a negative input saturates to 0, not
                // to u32::MAX (Stage 2: same bug as the .D form —
                // riscv-tests fcvt_w test 12 for .S too).
                if r < 0.0 {
                    (0, true)
                } else if r >= 4_294_967_296.0 {
                    (crate::decode::sext32(u32::MAX), true)
                } else {
                    (crate::decode::sext32(r as u32), false)
                }
            }
            2 => {
                if r >= 9_223_372_036_854_775_808.0 {
                    (i64::MAX as u64, true)
                } else if r < -9_223_372_036_854_775_808.0 {
                    (i64::MIN as u64, true)
                } else {
                    (r as i64 as u64, false)
                }
            }
            3 => {
                // Unsigned: a negative input saturates to 0.
                if r < 0.0 {
                    (0, true)
                } else if r >= 18_446_744_073_709_551_616.0 {
                    (u64::MAX, true)
                } else {
                    (r as u64, false)
                }
            }
            _ => unreachable!("decoder validates FCVT.W/WU/L/LU.S rs2"),
        };
        if overflow {
            self.set_fflags(FF_NV);
        } else if r != a as f64 {
            self.set_fflags(FF_NX);
        }
        Ok(value)
    }

    fn execute_csr(
        &mut self,
        raw: u32,
        op: CsrOp,
        csr: u16,
        rd: usize,
        src: CsrSrc,
    ) -> Result<(), Trap> {
        // (H, Stage 4) virtualization redirection, before the
        // privilege check: in VS/VU-mode (V=1), accessing an HS
        // CSR or a VS CSR by its own address is a
        // virtual-instruction exception, and accessing an S CSR
        // with a VS counterpart redirects to the VS CSR.
        // `senvcfg`/`scounteren`/`scontext` have no VS CSR and
        // keep their usual function. In VS-mode, accessing
        // `satp` with `hstatus`.VTVM=1 is also a
        // virtual-instruction exception.
        let csr = if self.virt {
            match csr {
                CSR_VSSTATUS | CSR_VSIE | CSR_VSTVEC | CSR_VSSCRATCH | CSR_VSEPC | CSR_VSCAUSE
                | CSR_VSTVAL | CSR_VSIP | CSR_VSTIMECMP | CSR_VSATP | CSR_HSTATUS | CSR_HEDELEG
                | CSR_HIDELEG | CSR_HIE | CSR_HTIMEDELTA | CSR_HCOUNTEREN | CSR_HGEIE
                | CSR_HENVCFG | CSR_HTVAL | CSR_HIP | CSR_HVIP | CSR_HTINST | CSR_HGATP
                | CSR_HGEIP => {
                    return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
                }
                CSR_SSTATUS => CSR_VSSTATUS,
                CSR_SIE => CSR_VSIE,
                CSR_STVEC => CSR_VSTVEC,
                CSR_SSCRATCH => CSR_VSSCRATCH,
                CSR_SEPC => CSR_VSEPC,
                CSR_SCAUSE => CSR_VSCAUSE,
                CSR_STVAL => CSR_VSTVAL,
                CSR_SIP => CSR_VSIP,
                CSR_STIMECMP => CSR_VSTIMECMP,
                CSR_SATP => {
                    if self.csrs.raw(CSR_HSTATUS) & HSTATUS_VTVM != 0 {
                        return Err(Trap::new(TrapKind::VirtualInstruction, raw as u64));
                    }
                    CSR_VSATP
                }
                _ => csr,
            }
        } else {
            csr
        };
        // (Stage 8, PMP): on RV64 the odd-numbered pmpcfg CSRs
        // (pmpcfg1/3/.../15, 0x3A1-0x3AF odd) do not exist —
        // entries 8-15 live in pmpcfg2 — so any access to one,
        // read or write, is an illegal instruction.
        if (0x3a1..=0x3af).contains(&csr) && csr & 1 == 1 {
            return Err(Trap::new(TrapKind::IllegalInstruction, raw as u64));
        }
        // Sdtrig is not implemented (and not advertised in the
        // DTB/misa/versions), so the trigger CSRs
        // (tselect/tdata1/tdata2/tdata3/tinfo/tcontrol,
        // 0x7A0-0x7A5) do not exist: any access is an illegal
        // instruction. They used to fall through to the plain
        // storage CSR file, so a write read back verbatim and
        // software probing `tdata1` believed a trigger existed
        // that could never fire (riscv-tests
        // rv64mi-p-breakpoint test 2).
        if (0x7a0..=0x7a5).contains(&csr) {
            return Err(Trap::new(TrapKind::IllegalInstruction, raw as u64));
        }
        // Smepmp: `mseccfg` (0x747) exists; `mseccfgh`
        // (0x757) is the RV32-only high half and does not
        // exist on this RV64 hart — any access traps, rather
        // than falling through to plain CSR storage.
        if csr == 0x757 {
            return Err(Trap::new(TrapKind::IllegalInstruction, raw as u64));
        }
        // A CSR may only be accessed from its minimum privilege level or
        // above (bits [9:8] of the address). The proven core did not
        // check this; it is spec behaviour, added here.
        // (H, Stage 4): privilege 2 is HS/VS — the HS CSRs (0x600)
        // and VS CSRs (0x200) are accessible from HS-mode or
        // M-mode (and, after redirection above, the VS CSRs from
        // VS-mode); plain U-mode can never reach them.
        let required = ((csr >> 8) & 0x3) as u64;
        let allowed = match required {
            2 => self.privilege != PrivilegeMode::User,
            _ => (self.privilege as u64) >= required,
        };
        if !allowed {
            return Err(Trap::new(TrapKind::IllegalInstruction, raw as u64));
        }
        // Vector CSRs (RVV 1.0, Stage 3): the live values are
        // in the CPU's VectorState, not the CSR array.
        if matches!(
            csr,
            CSR_VSTART | CSR_VXSAT | CSR_VXRM | CSR_VCSR | CSR_VL | CSR_VTYPE | CSR_VLENB
        ) {
            return self.execute_vector_csr(raw, op, csr, rd, src);
        }
        // TVM (mstatus bit 20): with TVM=1, any satp access from
        // S-mode traps as illegal. (Stage 2: riscv-tests illegal
        // test 2 needs bad7's `csrr t0, satp` to trap once the
        // handler set TVM after bad5.)
        if csr == CSR_SATP
            && self.privilege == PrivilegeMode::Supervisor
            && self.csrs.raw(CSR_MSTATUS) & MSTATUS_TVM != 0
        {
            return Err(Trap::new(TrapKind::IllegalInstruction, raw as u64));
        }
        // FS=Off: the FP CSRs (fcsr/fflags/frm) are inaccessible
        // too — any access traps as illegal, like an FP
        // instruction (see `check_fs`).
        if matches!(csr, CSR_FCSR | CSR_FFLAGS | CSR_FRM)
            && self.csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK == MSTATUS_FS_OFF
        {
            return Err(Trap::new(TrapKind::IllegalInstruction, raw as u64));
        }
        // Counter-enable gating (Zihpm / Sscounterenw, Stage 6):
        // a counter CSR (cycle/time/instret/hpmcounter3-31,
        // 0xC00-0xC1F) may be read in S-mode only when the bit
        // is set in mcounteren, and in U-mode only when it is
        // set in both mcounteren and scounteren. M-mode is
        // never gated. Bit n of the enable registers is the
        // enable for counter n (CY=0, TM=1, IR=2, HPMn=n).
        // mcounteren resets to all-ones, so S-mode reads work
        // without firmware setup; scounteren resets to 0.
        if (0xc00..=0xc1f).contains(&csr) && self.privilege != PrivilegeMode::Machine {
            let bit = 1u64 << (csr - 0xc00);
            let m_ok = self.csrs.raw(CSR_MCOUNTEREN) & bit != 0;
            let s_ok = self.csrs.raw(CSR_SCOUNTEREN) & bit != 0;
            let allowed = match self.privilege {
                PrivilegeMode::Supervisor => m_ok,
                PrivilegeMode::User => m_ok && s_ok,
                PrivilegeMode::Machine => true,
            };
            if !allowed {
                return Err(Trap::new(TrapKind::IllegalInstruction, raw as u64));
            }
        }
        let src_value = match src {
            CsrSrc::Reg(rs1) => self.reg(rs1),
            CsrSrc::Imm(zimm) => zimm,
        };
        // (H, Stage 4): in VS/VU-mode the `time` CSR reads
        // `time + htimedelta`.
        let guest_time = self
            .time_value()
            .wrapping_add(self.csrs.raw(CSR_HTIMEDELTA));
        let time = if self.virt {
            guest_time
        } else {
            self.time_value()
        };
        let mut old = self.csrs.read(csr, self.cycles, self.instret, time);
        // Sstc: a CSR read of mip/sip shows the STIP derived from
        // stimecmp, not just the stored bit.
        if (csr == CSR_MIP || csr == CSR_SIP) && self.csrs.raw(CSR_STIMECMP) <= self.time_value() {
            old |= MIP_STIP;
        }
        // A read of mip shows every derived pending bit (hvip
        // VS bits, VSTIP, SGEIP/VSEIP from hgeip), not just the
        // stored register.
        if csr == CSR_MIP {
            old |= self.effective_mip() & MIE_MASK;
        }
        // (H, Stage 4): a read of vsip shows the VSTIP derived
        // from vstimecmp against the guest's time, in the S-level
        // timer bit position.
        if csr == CSR_VSIP && self.csrs.raw(CSR_VSTIMECMP) <= guest_time {
            old |= MIP_STIP;
        }
        // CSRRS/CSRRC with a zero source never writes (read-only access).
        let writes = !(matches!(op, CsrOp::Set | CsrOp::Clear) && src_value == 0);
        // Writes to a read-only CSR (bits [11:10] == 0b11) fault. This
        // covers the counters (0xc00..0xc80) and the M-mode ID
        // registers (0xf11..0xf14), for CSRRW and for CSRRS/CSRRC
        // with a nonzero source. (Round 5: CSRRS to a counter with a
        // nonzero rs1 used to slip through silently, because only the
        // CSRRW form was checked.)
        if writes && (csr >> 10) & 0x3 == 0x3 {
            return Err(Trap::new(TrapKind::IllegalInstruction, raw as u64));
        }
        let new_value = match op {
            CsrOp::Write => src_value,
            CsrOp::Set => old | src_value,
            CsrOp::Clear => old & !src_value,
        };
        if writes {
            // mcycle/minstret write through to the live counters
            // (the CSR array slots are inert — see csr.rs), so
            // the cycle/instret shadows move with them.
            match csr {
                CSR_MCYCLE => self.cycles = new_value,
                CSR_MINSTRET => self.instret = new_value,
                _ => {}
            }
            self.csrs.write(csr, new_value);
        }
        self.set_reg(rd, old);
        Ok(())
    }
}

// Keep the FP helpers live: F execution lands in a later round, but
// the state accessors must not rot. They are exercised by tests below.

/// fflags bits (fcsr[4:0]): NV invalid, DZ divide-by-zero, OF overflow,
/// UF underflow, NX inexact.
const FF_NV: u64 = 0x10;
const FF_DZ: u64 = 0x08;
const FF_OF: u64 = 0x04;
const FF_UF: u64 = 0x02;
const FF_NX: u64 = 0x01;

/// Exact error of an f64 addition (Knuth TwoSum, round-to-nearest):
/// returns `(s, e)` with `s + e == a + b` exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Canonical quiet NaN — every NaN produced by FP arithmetic is
/// canonicalized to this.
const F32_QNAN: f32 = f32::from_bits(0x7fc0_0000);

/// True for a signaling NaN: exponent all 1s, nonzero mantissa, quiet
/// bit (bit 22) clear.
fn f32_is_signaling_nan(v: f32) -> bool {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x7f_ffff;
    exp == 0xff && mant != 0 && mant & 0x40_0000 == 0
}

/// Canonicalize any NaN to the canonical quiet NaN; other values pass
/// through unchanged (including -0.0 and infinities).
fn canon_f32(v: f32) -> f32 {
    if v.is_nan() {
        F32_QNAN
    } else {
        v
    }
}

/// FMIN with the spec's signed-zero rule (FMIN(-0, +0) = -0) and NaN
/// rule (a NaN operand yields the other operand; both NaN yields NaN).
/// Signaling NaNs are handled by the caller.
fn fmin_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        if a == 0.0 && (a.is_sign_negative() || b.is_sign_negative()) {
            -0.0
        } else {
            a
        }
    } else if a < b {
        a
    } else {
        b
    }
}

/// FMAX with the spec's signed-zero rule (FMAX(-0, +0) = +0) and NaN
/// rule (a NaN operand yields the other operand; both NaN yields NaN).
fn fmax_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        if a == 0.0 && (!a.is_sign_negative() || !b.is_sign_negative()) {
            0.0
        } else {
            a
        }
    } else if a > b {
        a
    } else {
        b
    }
}

/// Convert an exact value held in f64 (an f64 operand) to f32
/// under rounding mode `rm`: the RNE cast adjusted by the exact
/// residual. NaN/infinite inputs are handled by the callers.
fn fcvt_f32_from_exact(exact: f64, rm: u32) -> f32 {
    use std::cmp::Ordering::*;
    let rne = exact as f32;
    if rne.is_nan() {
        return rne;
    }
    let residual = if rne.is_infinite() {
        if rne > 0.0 {
            Less
        } else {
            Greater
        }
    } else {
        exact.partial_cmp(&(rne as f64)).unwrap_or(Equal)
    };
    let tie = residual != Equal && rne.is_finite() && exact == midpoint_f32(rne, residual);
    adjust_round_f32(rne, residual, tie, rm)
}

/// Convert an exact integer (as [`Parts`], exp 0) to f32 under
/// `rm`, returning (value, inexact). The RNE result is rounded
/// directly from the integer mantissa — going through f64 would
/// double-round for 64-bit inputs — then adjusted by the exact
/// residual like every other conversion here.
fn fcvt_f32_from_int_parts(p: Parts, rm: u32) -> (f32, bool) {
    use std::cmp::Ordering::*;
    if p.mant == 0 {
        return (if p.neg { -0.0 } else { 0.0 }, false);
    }
    let bl = 128 - p.mant.leading_zeros() as i32;
    let drop = bl - 24;
    let (mut kept, mut e) = if drop > 0 {
        let kept = p.mant >> drop;
        let rem = p.mant & ((1u128 << drop) - 1);
        let half = 1u128 << (drop - 1);
        let up = rem > half || (rem == half && kept & 1 == 1);
        (kept + up as u128, p.exp + drop + 23)
    } else {
        (p.mant << (-drop) as u32, p.exp + drop + 23)
    };
    if kept == 1 << 24 {
        kept >>= 1;
        e += 1;
    }
    let bits = ((p.neg as u32) << 31) | (((e + 127) as u32) << 23) | (kept as u32 & 0x7f_ffff);
    let rne = f32::from_bits(bits);
    let residual = cmp_parts(p, f64_parts128(rne as f64));
    let tie = residual != Equal && cmp_parts(p, f64_parts128(midpoint_f32(rne, residual))) == Equal;
    (adjust_round_f32(rne, residual, tie, rm), residual != Equal)
}

/// Canonical quiet NaN for half-precision results (Zfhmin).
const F16_QNAN_BITS: u16 = 0x7e00;

/// True for a signaling half NaN: exponent all 1s, nonzero mantissa,
/// quiet bit (bit 9) clear.
fn f16_is_signaling_nan(bits: u16) -> bool {
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x3ff;
    exp == 0x1f && mant != 0 && mant & 0x200 == 0
}

/// Zfa FLI.S constants (f32 bits), indexed by rs1. From the Zfa
/// spec table: -1.0, min normal, 2^-16 .. 65536, +inf, canonical NaN.
const FLI_S_BITS: [u32; 32] = [
    0xbf80_0000,
    0x0080_0000,
    0x3780_0000,
    0x3800_0000,
    0x3b80_0000,
    0x3c00_0000,
    0x3d80_0000,
    0x3e00_0000,
    0x3e80_0000,
    0x3ea0_0000,
    0x3ec0_0000,
    0x3ee0_0000,
    0x3f00_0000,
    0x3f20_0000,
    0x3f40_0000,
    0x3f60_0000,
    0x3f80_0000,
    0x3fa0_0000,
    0x3fc0_0000,
    0x3fe0_0000,
    0x4000_0000,
    0x4020_0000,
    0x4040_0000,
    0x4080_0000,
    0x4100_0000,
    0x4180_0000,
    0x4300_0000,
    0x4380_0000,
    0x4700_0000,
    0x4780_0000,
    0x7f80_0000,
    0x7fc0_0000,
];

/// Zfa FLI.D constants (f64 bits). Same values as FLI.S, except
/// index 1 is the f64 min normal (2^-1022).
const FLI_D_BITS: [u64; 32] = [
    0xbff0_0000_0000_0000,
    0x0010_0000_0000_0000,
    0x3ef0_0000_0000_0000,
    0x3f00_0000_0000_0000,
    0x3f70_0000_0000_0000,
    0x3f80_0000_0000_0000,
    0x3fb0_0000_0000_0000,
    0x3fc0_0000_0000_0000,
    0x3fd0_0000_0000_0000,
    0x3fd4_0000_0000_0000,
    0x3fd8_0000_0000_0000,
    0x3fdc_0000_0000_0000,
    0x3fe0_0000_0000_0000,
    0x3fe4_0000_0000_0000,
    0x3fe8_0000_0000_0000,
    0x3fec_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0x3ff4_0000_0000_0000,
    0x3ff8_0000_0000_0000,
    0x3ffc_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x4004_0000_0000_0000,
    0x4008_0000_0000_0000,
    0x4010_0000_0000_0000,
    0x4020_0000_0000_0000,
    0x4030_0000_0000_0000,
    0x4060_0000_0000_0000,
    0x4070_0000_0000_0000,
    0x40e0_0000_0000_0000,
    0x40f0_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
];

/// Zfa FLI.H constants (f16 bits). Index 29 is +inf: 65536 is not
/// representable in half, so the spec table loads +inf there.
const FLI_H_BITS: [u16; 32] = [
    0xbc00, 0x0400, 0x0100, 0x0200, 0x1c00, 0x2000, 0x2c00, 0x3000, 0x3400, 0x3500, 0x3600, 0x3700,
    0x3800, 0x3900, 0x3a00, 0x3b00, 0x3c00, 0x3d00, 0x3e00, 0x3f00, 0x4000, 0x4100, 0x4200, 0x4400,
    0x4800, 0x4c00, 0x5800, 0x5c00, 0x7800, 0x7c00, 0x7c00, 0x7e00,
];

/// Round `a` to an integer-valued f64 per rounding mode `rm`
/// (0 RNE, 1 RTZ, 2 RDN, 3 RUP, 4 RMM; DYN already resolved by the
/// caller). Used by FROUND/FROUNDNX (Zfa). Exact for finite `a`:
/// values already integral pass through unchanged.
fn round_to_integral_f64(a: f64, rm: u32) -> f64 {
    match rm {
        1 => a.trunc(),
        2 => a.floor(),
        3 => a.ceil(),
        4 => a.round(),
        _ => a.round_ties_even(),
    }
}

/// Adjust an RNE-rounded f32 result to rounding mode `rm`, given
/// the exact value's ordering against `result` (`residual`) and
/// whether the exact value is exactly halfway to the neighbour in
/// the residual direction (`tie`, only consulted for RMM).
/// Directed modes step one ulp when RNE rounded the wrong way;
/// overflow to infinity steps back to MAX under RTZ/RDN(+)/RUP(-),
/// and a tiny exact value steps to the smallest subnormal under
/// RUP(+)/RDN(-)/RMM(tie). RNE and exact results pass through.
fn adjust_round_f32(result: f32, residual: std::cmp::Ordering, tie: bool, rm: u32) -> f32 {
    use std::cmp::Ordering::*;
    if result.is_nan() || residual == Equal {
        return result;
    }
    match rm {
        1 => {
            // RTZ: step toward zero if RNE rounded away from it.
            if (result > 0.0 && residual == Less) || (result < 0.0 && residual == Greater) {
                if result > 0.0 {
                    result.next_down()
                } else {
                    result.next_up()
                }
            } else {
                result
            }
        }
        2 => {
            if residual == Less {
                result.next_down()
            } else {
                result
            }
        }
        3 => {
            if residual == Greater {
                result.next_up()
            } else {
                result
            }
        }
        4 => {
            // RMM differs from RNE only at an exact midpoint where
            // RNE picked the even (smaller-magnitude) neighbour.
            let away = result == 0.0
                || (result > 0.0 && residual == Greater)
                || (result < 0.0 && residual == Less);
            if tie && away {
                if residual == Greater {
                    result.next_up()
                } else {
                    result.next_down()
                }
            } else {
                result
            }
        }
        _ => result,
    }
}

/// f64 twin of [`adjust_round_f32`].
fn adjust_round_f64(result: f64, residual: std::cmp::Ordering, tie: bool, rm: u32) -> f64 {
    use std::cmp::Ordering::*;
    if result.is_nan() || residual == Equal {
        return result;
    }
    match rm {
        1 => {
            if (result > 0.0 && residual == Less) || (result < 0.0 && residual == Greater) {
                if result > 0.0 {
                    result.next_down()
                } else {
                    result.next_up()
                }
            } else {
                result
            }
        }
        2 => {
            if residual == Less {
                result.next_down()
            } else {
                result
            }
        }
        3 => {
            if residual == Greater {
                result.next_up()
            } else {
                result
            }
        }
        4 => {
            let away = result == 0.0
                || (result > 0.0 && residual == Greater)
                || (result < 0.0 && residual == Less);
            if tie && away {
                if residual == Greater {
                    result.next_up()
                } else {
                    result.next_down()
                }
            } else {
                result
            }
        }
        _ => result,
    }
}

/// Ordering of an exact value held as an f64 pair (`hi + lo`, the
/// TwoSum/TwoProd form) against an f64 `v`. The subtractions'
/// signs are always reliable (f64 rounding never crosses zero for
/// distinct operands at these magnitudes), and when the exact
/// value equals `v` the arithmetic is exact, so equality (the
/// RMM tie test against a midpoint) is reliable too.
fn cmp_pair_f64(hi: f64, lo: f64, v: f64) -> std::cmp::Ordering {
    let d = (hi - v) + lo;
    d.partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal)
}

/// Midpoint between an f32 `result` and its neighbour in the
/// `residual` direction, as an exact f64 (for the RMM tie test).
/// An infinite neighbour's midpoint is MAX + half an ulp.
fn midpoint_f32(result: f32, residual: std::cmp::Ordering) -> f64 {
    use std::cmp::Ordering::*;
    let neighbour = if residual == Greater {
        result.next_up()
    } else {
        result.next_down()
    };
    if neighbour.is_finite() {
        (result as f64 + neighbour as f64) / 2.0
    } else {
        let prev = if residual == Greater {
            result.next_down()
        } else {
            result.next_up()
        };
        result as f64 + (result as f64 - prev as f64) / 2.0
    }
}

/// FP arithmetic operation for the shared scalar/vector element
/// helpers (`arith_f32` / `arith_f64` / `arith_f16`). `Fma` is
/// a*b + c with operand signs already applied by the caller;
/// `Sqrt` ignores b/c.
#[derive(Clone, Copy, PartialEq)]
enum FpOp {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    Fma,
}

/// Exact value parts for f64 comparisons: value is
/// `(-1)^neg * mant * 2^exp`. Mantissas up to 107 bits (an f64
/// product, or a midpoint times an f64) fit the u128.
#[derive(Clone, Copy)]
struct Parts {
    neg: bool,
    mant: u128,
    exp: i32,
}

fn f64_parts128(v: f64) -> Parts {
    let (mant, exp) = f64_parts(v);
    Parts {
        neg: v.is_sign_negative(),
        mant: mant as u128,
        exp,
    }
}

/// Exact product of two finite f64s as [`Parts`].
fn mul_parts(a: f64, b: f64) -> Parts {
    let (pa, pb) = (f64_parts128(a), f64_parts128(b));
    Parts {
        neg: pa.neg != pb.neg,
        mant: pa.mant * pb.mant,
        exp: pa.exp + pb.exp,
    }
}

/// Midpoint between a finite f64 `result` and its neighbour in
/// the `residual` direction, as exact [`Parts`] (the neighbour
/// may be infinite; the midpoint is then MAX + half an ulp).
fn midpoint_parts_f64(result: f64, residual: std::cmp::Ordering) -> Parts {
    use std::cmp::Ordering::*;
    let neighbour = if residual == Greater {
        result.next_up()
    } else {
        result.next_down()
    };
    if !neighbour.is_finite() {
        // MAX + half ulp: mantissa 2^54 - 1 at exp 970.
        return Parts {
            neg: result.is_sign_negative(),
            mant: (1u128 << 54) - 1,
            exp: 970,
        };
    }
    let (a, b) = (f64_parts128(result), f64_parts128(neighbour));
    // Same sign (or zero): align exponents (they differ by at
    // most 1) and average. A zero result's neighbour is the
    // smallest subnormal; its parts carry the sign.
    let exp = a.exp.min(b.exp);
    let ma = a.mant << (a.exp - exp);
    let mb = b.mant << (b.exp - exp);
    Parts {
        neg: if a.mant == 0 { b.neg } else { a.neg },
        mant: ma + mb,
        exp: exp - 1,
    }
}

/// Sum of two finite f64s as [`Parts`], exact whenever the
/// operands' exponents are within 64 of each other; a far smaller
/// operand contributes only a sticky low bit. That is exact
/// enough for the overflow-threshold comparison it serves: a sum
/// reaching 2^1024 needs both operands within an ulp-scale of
/// MAX, so their exponents are close. Opposite signs subtract
/// magnitudes (the sticky bit can then only make the magnitude
/// one guard-ulp too large, again far from any threshold case).
fn sum_parts(a: f64, b: f64) -> Parts {
    let (pa, pb) = (f64_parts128(a), f64_parts128(b));
    if pa.mant == 0 {
        return pb;
    }
    if pb.mant == 0 {
        return pa;
    }
    // Align to the larger exponent with 64 guard bits.
    let (big, small) = if pa.exp >= pb.exp { (pa, pb) } else { (pb, pa) };
    let shift = (big.exp - small.exp) as u32;
    let small_aligned = if shift <= 64 {
        // Exact: a 53-bit mantissa shifted by at most 64.
        small.mant << (64 - shift)
    } else {
        let drop = shift - 64;
        if drop >= 128 {
            u128::from(small.mant != 0)
        } else {
            let kept = small.mant >> drop;
            let sticky = u128::from(small.mant & ((1u128 << drop) - 1) != 0);
            kept | sticky
        }
    };
    let exp = big.exp - 64;
    if pa.neg == pb.neg {
        Parts {
            neg: pa.neg,
            mant: (big.mant << 64) + small_aligned,
            exp,
        }
    } else if (big.mant << 64) >= small_aligned {
        Parts {
            neg: big.neg,
            mant: (big.mant << 64) - small_aligned,
            exp,
        }
    } else {
        Parts {
            neg: small.neg,
            mant: small_aligned - (big.mant << 64),
            exp,
        }
    }
}

/// The f64 overflow threshold MAX + 1 ulp = 2^1024, as [`Parts`]
/// with the given sign. A directed rounding that delivers MAX
/// for an exact magnitude at or above this sets OF.
fn overflow_threshold_parts(neg: bool) -> Parts {
    Parts {
        neg,
        mant: 1,
        exp: 1024,
    }
}

/// Total ordering of two exact [`Parts`] values.
fn cmp_parts(a: Parts, b: Parts) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    if a.mant == 0 && b.mant == 0 {
        return Equal;
    }
    if a.mant == 0 {
        return if b.neg { Greater } else { Less };
    }
    if b.mant == 0 {
        return if a.neg { Less } else { Greater };
    }
    if a.neg != b.neg {
        return if a.neg { Less } else { Greater };
    }
    // Same sign: compare magnitudes. Normalise by the position of
    // the top bit, then align mantissas to a common bit length
    // (the aligned value keeps the larger bit length, <= 107
    // bits here, so the shift cannot overflow u128).
    let bla = 128 - a.mant.leading_zeros() as i32;
    let blb = 128 - b.mant.leading_zeros() as i32;
    let ord = (bla + a.exp).cmp(&(blb + b.exp));
    let ord = if ord != Equal {
        ord
    } else if bla >= blb {
        a.mant.cmp(&(b.mant << (bla - blb)))
    } else {
        (a.mant << (blb - bla)).cmp(&b.mant)
    };
    if a.neg {
        ord.reverse()
    } else {
        ord
    }
}

/// Ordering of the exact sum of `terms` against zero, by
/// arbitrary-precision integer addition (exponents here span the
/// full f64 range, so no fixed-width mantissa suffices). Used
/// for FMA.D directed rounding, where the exact value is a
/// product plus an addend; only called when rm != RNE, so the
/// allocation is off the common path.
fn cmp_parts_sum(terms: &[Parts]) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    let Some(min_exp) = terms.iter().filter(|t| t.mant != 0).map(|t| t.exp).min() else {
        return Equal;
    };
    // Positive and negative magnitude accumulators, little-endian
    // u64 limbs, each term shifted left by exp - min_exp.
    let mut acc = [Vec::<u64>::new(), Vec::<u64>::new()];
    for t in terms {
        if t.mant == 0 {
            continue;
        }
        let shift = (t.exp - min_exp) as usize;
        let (word, bit) = (shift / 64, shift % 64);
        let limbs = &mut acc[t.neg as usize];
        if limbs.len() < word + 3 {
            limbs.resize(word + 3, 0);
        }
        // Add mant << bit as a 192-bit value at `word`.
        let lo = (t.mant as u64) << bit;
        let mid = if bit == 0 {
            (t.mant >> 64) as u64
        } else {
            ((t.mant >> 64) as u64) << bit | ((t.mant as u64) >> (64 - bit))
        };
        let hi = if bit == 0 {
            0
        } else {
            (t.mant >> (128 - bit)) as u64
        };
        let mut carry = 0u128;
        for (i, v) in [lo, mid, hi].into_iter().enumerate() {
            let sum = limbs[word + i] as u128 + v as u128 + carry;
            limbs[word + i] = sum as u64;
            carry = sum >> 64;
        }
        let mut i = word + 3;
        while carry != 0 {
            if limbs.len() <= i {
                limbs.push(0);
            }
            let sum = limbs[i] as u128 + carry;
            limbs[i] = sum as u64;
            carry = sum >> 64;
            i += 1;
        }
    }
    let mag = |v: &[u64]| {
        let mut n = v.len();
        while n > 0 && v[n - 1] == 0 {
            n -= 1;
        }
        n
    };
    let (np, nn) = (mag(&acc[0]), mag(&acc[1]));
    np.cmp(&nn).then_with(|| {
        for i in (0..np).rev() {
            match acc[0][i].cmp(&acc[1][i]) {
                Equal => continue,
                o => return o,
            }
        }
        Equal
    })
}

/// f16 bits -> f32, exact. Any NaN input canonicalizes to the
/// canonical quiet NaN (the caller sets NV for a signaling NaN).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let out = if exp == 0x1f {
        if mant == 0 {
            (sign << 31) | (0xff << 23)
        } else {
            F32_QNAN.to_bits()
        }
    } else if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal half: normalize into f32.
            let mut e = -14i32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else {
        (sign << 31) | ((((exp as i32 - 15 + 127) as u32) << 23) | (mant << 13))
    };
    f32::from_bits(out)
}

/// f16 bits -> f64, exact (via f32, which is exact for half).
fn f16_to_f64(bits: u16) -> f64 {
    f16_to_f32(bits) as f64
}

/// FCLASS.S bit mask, ported from the proven core: bit 0 -inf, 1
/// -normal, 2 -subnormal, 3 -0, 4 +0, 5 +subnormal, 6 +normal,
/// 7 +inf, 8 signaling NaN, 9 quiet NaN.
fn fclass_f32(a: f32) -> u64 {
    let bits = a.to_bits();
    let sign = bits >> 31;
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return if sign == 1 { 1 } else { 1 << 7 };
        }
        if mant & 0x40_0000 != 0 {
            return 1 << 9;
        }
        return 1 << 8;
    }
    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { 1 << 3 } else { 1 << 4 };
        }
        return if sign == 1 { 1 << 2 } else { 1 << 5 };
    }
    if sign == 1 {
        1 << 1
    } else {
        1 << 6
    }
}

// ------------------------------------------------------------------
// D extension (double-precision) helpers. Mirror the f32 helpers
// above, on f64 with raw-bit storage (no NaN-boxing for doubles).
// ------------------------------------------------------------------

/// Canonical quiet NaN for f64 arithmetic results.
const F64_QNAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);

/// True for a signaling NaN: exponent all 1s, nonzero mantissa, quiet
/// bit (bit 51) clear.
fn f64_is_signaling_nan(v: f64) -> bool {
    let bits = v.to_bits();
    let exp = (bits >> 52) & 0x7ff;
    let mant = bits & 0xf_ffff_ffff_ffff;
    exp == 0x7ff && mant != 0 && mant & (1 << 51) == 0
}

/// Canonicalize any NaN to the canonical quiet NaN; other values pass
/// through unchanged (including -0.0 and infinities).
fn canon_f64(v: f64) -> f64 {
    if v.is_nan() {
        F64_QNAN
    } else {
        v
    }
}

/// Split an f64 into (integer mantissa, exponent) with
/// value == mant * 2^exp, mant holding the implicit bit for normals
/// (53 bits) and the raw subnormal mantissa otherwise.
fn f64_parts(v: f64) -> (u64, i32) {
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let mant = bits & 0xf_ffff_ffff_ffff;
    if exp == 0 {
        (mant, -1074)
    } else {
        (mant | (1 << 52), exp - 1023 - 52)
    }
}

/// (Dekker split, constant 2^27 + 1). Exact for finite values whose
/// magnitude is not near overflow/underflow.
fn split_f64(a: f64) -> (f64, f64) {
    const C: f64 = 134217729.0; // 2^27 + 1
    let t = C * a;
    let hi = t - (t - a);
    (hi, a - hi)
}

/// Exact error of an f64 product (Dekker TwoProd): returns `(p, e)`
/// with `p + e == a * b` exactly, for finite operands away from
/// overflow/underflow. The error term is what pins NX for FMUL.D,
/// FDIV.D (via the quotient), FSQRT.D (via the root) and FMA.D.
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split_f64(a);
    let (bh, bl) = split_f64(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, e)
}

/// FMIN.D (and vector vfmin, which works on f64 values) with the
/// spec's signed-zero rule (FMIN(-0, +0) = -0) and
/// NaN rule (a NaN operand yields the other operand; both NaN yields
/// NaN). Signaling NaNs are handled by the caller.
fn fmin_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        if a == 0.0 && (a.is_sign_negative() || b.is_sign_negative()) {
            -0.0
        } else {
            a
        }
    } else if a < b {
        a
    } else {
        b
    }
}

/// FMAX.D (and vector vfmax) with the spec's signed-zero rule (FMAX(-0, +0) = +0) and
/// NaN rule (a NaN operand yields the other operand; both NaN yields
/// NaN).
fn fmax_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        if a == 0.0 && (!a.is_sign_negative() || !b.is_sign_negative()) {
            0.0
        } else {
            a
        }
    } else if a > b {
        a
    } else {
        b
    }
}

/// Convert an exact integer (as [`Parts`], exp 0) to f64 under
/// `rm`, returning (value, inexact): the RNE cast adjusted by
/// the exact residual (integer-parts comparison, so a result of
/// 2^64 from rounding u64::MAX up still reports inexact).
fn fcvt_f64_from_int_parts(p: Parts, rne: f64, rm: u32) -> (f64, bool) {
    use std::cmp::Ordering::*;
    let residual = cmp_parts(p, f64_parts128(rne));
    let tie = residual != Equal && cmp_parts(p, midpoint_parts_f64(rne, residual)) == Equal;
    (adjust_round_f64(rne, residual, tie, rm), residual != Equal)
}

fn fcvt_f64_from_i64(x: i64, rm: u32) -> (f64, bool) {
    let p = Parts {
        neg: x < 0,
        mant: x.unsigned_abs() as u128,
        exp: 0,
    };
    fcvt_f64_from_int_parts(p, x as f64, rm)
}

fn fcvt_f64_from_u64(x: u64, rm: u32) -> (f64, bool) {
    let p = Parts {
        neg: false,
        mant: x as u128,
        exp: 0,
    };
    fcvt_f64_from_int_parts(p, x as f64, rm)
}

/// FCLASS.D bit mask, ported from the proven core: bit 0 -inf, 1
/// -normal, 2 -subnormal, 3 -0, 4 +0, 5 +subnormal, 6 +normal,
/// 7 +inf, 8 signaling NaN, 9 quiet NaN.
fn fclass_f64(a: f64) -> u64 {
    let bits = a.to_bits();
    let sign = bits >> 63;
    let exp = (bits >> 52) & 0x7ff;
    let mant = bits & 0xf_ffff_ffff_ffff;
    if exp == 0x7ff {
        if mant == 0 {
            return if sign == 1 { 1 } else { 1 << 7 };
        }
        if mant & (1 << 51) != 0 {
            return 1 << 9;
        }
        return 1 << 8;
    }
    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { 1 << 3 } else { 1 << 4 };
        }
        return if sign == 1 { 1 << 2 } else { 1 << 5 };
    }
    if sign == 1 {
        1 << 1
    } else {
        1 << 6
    }
}

// ---------------------------------------------------------------------------
// Vector execution (RVV 1.0, Stage 3).
//
// The decoder hands the CPU a `VSet` / `VLoad` / `VStore` / `VOp`;
// the methods below execute them. Element access goes through
// `VectorState`'s flat byte array (see vector.rs); memory access
// goes through the bus (so translation, faults and the decode
// cache all behave exactly as for scalar accesses — misaligned
// element accesses are handled byte by byte by the bus, Zicclsm).
//
// Operand order: for a binary op, `vs2` is the first source and
// `vs1` the second (vd = vs2 OP vs1), except where the spec says
// otherwise (vrsub, vmadd family, reductions). Sources are read
// into temporaries before any destination element is written, so
// a destination that overlaps a source register group cannot
// corrupt an element that has not been read yet.
// ---------------------------------------------------------------------------

impl<B: MemoryBus> Cpu<B> {
    /// Current SEW in bits, or an illegal-instruction trap when
    /// vtype is vill (no configuration has been set, or the last
    /// `vset*` made it illegal).
    fn v_sew(&self, raw: u32) -> Result<u64, Trap> {
        let sew = self.vec.sew();
        if sew == 0 {
            Err(self.illegal(raw))
        } else {
            Ok(sew)
        }
    }

    /// True when element `i` of a masked (`vm == false`) operation
    /// is active (its v0 mask bit is set). Unmasked operations
    /// execute every element from `vstart` to `vl`.
    fn v_active(&self, vm: bool, i: u64) -> bool {
        vm || self.vec.mask_bit(i)
    }

    /// Read one element of width `sew_bytes` from memory at
    /// `addr`, through the bus.
    fn v_mem_read(&mut self, addr: u64, sew_bytes: u64) -> Result<u64, Trap> {
        match sew_bytes {
            1 => Ok(self.bus.read_u8(addr)? as u64),
            2 => Ok(self.bus.read_u16(addr)? as u64),
            4 => Ok(self.bus.read_u32(addr)? as u64),
            _ => Ok(self.bus.read_u64(addr)?),
        }
    }

    /// Write one element of width `sew_bytes` to memory at `addr`.
    fn v_mem_write(&mut self, addr: u64, sew_bytes: u64, value: u64) -> Result<(), Trap> {
        match sew_bytes {
            1 => self.bus.write_u8(addr, value as u8),
            2 => self.bus.write_u16(addr, value as u16),
            4 => self.bus.write_u32(addr, value as u32),
            _ => self.bus.write_u64(addr, value),
        }
    }

    /// Execute `vsetvli` / `vsetivli` / `vsetvl`, returning the
    /// new `vl`. `kind` 0 = vsetvli (avl in x[rs1]), 1 = vsetivli
    /// (avl is the 5-bit uimm in `rs1`), 2 = vsetvl (avl in
    /// x[rs1], vtype in x[rs2]).
    ///
    /// An illegal vtype (vill) sets vl = 0 and vtype = vill.
    /// AVL semantics (RVV 6.2): `rs1 = x0, rd != x0` requests
    /// VLMAX; `rs1 = x0, rd = x0` keeps vl unchanged (SEW/LMUL
    /// reconfiguration); otherwise vl = min(AVL, VLMAX),
    /// including AVL = 0 giving vl = 0. Collapsing AVL = 0 to
    /// VLMAX made a vector memcpy entered with n = 0 copy a
    /// full group past both buffers. `vstart` is cleared. The
    /// caller writes the returned vl to `rd` and marks VS
    /// dirty.
    fn execute_vset(
        &mut self,
        kind: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        imm: i64,
        raw: u32,
    ) -> Result<u64, Trap> {
        let avl = match kind {
            1 => rs1 as u64,
            _ => self.reg(rs1),
        };
        let vtype_new: u64 = if kind == 2 { self.reg(rs2) } else { imm as u64 };
        // A vsetvl vtype with reserved bits set (anything above
        // bit 7 other than vill itself) is illegal.
        let vill = (vtype_new & !(0xffu64 | (1u64 << 63))) != 0 || parse_vtype(vtype_new).is_none();
        if vill {
            self.vec.vtype = 1 << 63;
            self.vec.vl = 0;
            self.vec.vstart = 0;
            return Ok(0);
        }
        let _ = raw;
        self.vec.vtype = vtype_new;
        self.vec.vstart = 0;
        let vlmax = self.vec.vlmax();
        let vl = if kind != 1 && rs1 == 0 {
            if rd == 0 {
                // Keep-vl reconfiguration. Cap at the new VLMAX
                // so a software error cannot drive element
                // accesses past the register group.
                self.vec.vl.min(vlmax)
            } else {
                vlmax
            }
        } else {
            avl.min(vlmax)
        };
        self.vec.vl = vl;
        Ok(vl)
    }

    /// Execute a vector CSR access. The live values are in
    /// `self.vec`; the CSR file's array is not used for them.
    /// `vlenb` is readable even when VS is Off (it is a constant
    /// of the machine); every other vector CSR traps when VS is
    /// Off. `vl` / `vtype` / `vlenb` are read-only: a write to
    /// one of them is an illegal instruction.
    fn execute_vector_csr(
        &mut self,
        raw: u32,
        op: CsrOp,
        csr: u16,
        rd: usize,
        src: CsrSrc,
    ) -> Result<(), Trap> {
        if csr != CSR_VLENB && self.csrs.raw(CSR_MSTATUS) & MSTATUS_VS_MASK == MSTATUS_VS_OFF {
            return Err(self.illegal(raw));
        }
        let src_value = match src {
            CsrSrc::Reg(rs1) => self.reg(rs1),
            CsrSrc::Imm(zimm) => zimm,
        };
        let old = match csr {
            CSR_VSTART => self.vec.vstart,
            CSR_VXSAT => self.vec.vxsat as u64,
            CSR_VXRM => self.vec.vxrm,
            CSR_VCSR => (self.vec.vxrm << 1) | (self.vec.vxsat as u64),
            CSR_VL => self.vec.vl,
            CSR_VTYPE => self.vec.vtype,
            CSR_VLENB => VLENB,
            _ => unreachable!(),
        };
        let writes = !(matches!(op, CsrOp::Set | CsrOp::Clear) && src_value == 0);
        if writes && matches!(csr, CSR_VL | CSR_VTYPE | CSR_VLENB) {
            return Err(self.illegal(raw));
        }
        if writes {
            let new_value = match op {
                CsrOp::Write => src_value,
                CsrOp::Set => old | src_value,
                CsrOp::Clear => old & !src_value,
            };
            match csr {
                CSR_VSTART => self.vec.vstart = new_value,
                CSR_VXSAT => self.vec.vxsat = new_value & 1 != 0,
                CSR_VXRM => self.vec.vxrm = new_value & 0x3,
                CSR_VCSR => {
                    self.vec.vxsat = new_value & 1 != 0;
                    self.vec.vxrm = (new_value >> 1) & 0x3;
                }
                _ => unreachable!(),
            }
            // A CSR write to vector state marks VS dirty (the
            // state was touched), like a vector instruction.
            self.csrs.set_vs_dirty();
        }
        self.set_reg(rd, old);
        Ok(())
    }

    /// Byte stride between segment fields in the register
    /// file: fields are EMUL registers apart, where
    /// EMUL = LMUL * EEW / SEW (EEW = data element width).
    /// Also validates segment alignment/fit. Returns None for
    /// a reserved encoding.
    fn segment_field_stride(&self, vd: usize, fields: usize, data_eew_bits: u64) -> Option<usize> {
        let (sew_bits, n, d) = parse_vtype(self.vec.vtype)?;
        // EMUL = n/d * data_eew/sew; stride bytes = EMUL * 16.
        let num = 16 * n * data_eew_bits;
        let den = d * sew_bits;
        if !num.is_multiple_of(den) {
            return None;
        }
        let stride = (num / den) as usize;
        if fields > 1 {
            // vd must align to fields*EMUL registers (when EMUL
            // is a whole number of registers) and the group
            // must fit in the register file.
            let group_regs = (fields * stride).div_ceil(16);
            if stride >= 16 && !vd.is_multiple_of(fields * (stride / 16)) {
                return None;
            }
            if vd + group_regs > 32 {
                return None;
            }
        }
        Some(stride)
    }

    /// Execute a vector load: unit-stride, strided, indexed
    /// (ordered/unordered), segmented, whole-register, mask, and
    /// fault-only-first forms.
    #[allow(clippy::too_many_arguments)]
    fn execute_vload(
        &mut self,
        eew: u32,
        nf: u32,
        mop: u32,
        vm: bool,
        vd: usize,
        rs1: usize,
        vs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        let sew = self.v_sew(raw)?;
        let eew_bytes = (eew / 8) as u64;
        let fields = (nf + 1) as usize;
        let vl = self.vec.vl;
        let vstart = self.vec.vstart;
        let data_eew_bits = if mop == 1 || mop == 3 {
            sew
        } else {
            eew as u64
        };
        let fstride = match self.segment_field_stride(vd, fields, data_eew_bits) {
            Some(v) => v,
            None => return Err(self.illegal(raw)),
        };
        let base = self.reg(rs1);
        match mop {
            0 => {
                // Unit-stride. vs2 selects the addressing mode:
                // 0 normal, 8 whole-register, 11 mask, 16
                // fault-only-first.
                match vs2 {
                    0 => self.vload_unit(
                        eew_bytes, fields, fstride, vm, vd, base, vstart, vl, raw, false,
                    ),
                    8 => self.vload_whole(eew_bytes, fields, vd, base, raw),
                    11 => {
                        if eew != 8 || vd != 0 {
                            return Err(self.illegal(raw));
                        }
                        self.vload_mask(vd, base, vstart, vl, raw)
                    }
                    16 => self.vload_unit(
                        eew_bytes, fields, fstride, vm, vd, base, vstart, vl, raw, true,
                    ),
                    _ => Err(self.illegal(raw)),
                }
            }
            2 => {
                // Strided: stride is the signed byte stride in x[vs2].
                let stride = self.reg(vs2) as i64;
                self.vload_strided(
                    eew_bytes, fields, fstride, vm, vd, base, stride, vstart, vl, raw,
                )
            }
            1 | 3 => {
                // Indexed (1 unordered, 3 ordered): the index
                // vector is vs2, with elements of EEW width.
                self.vload_indexed(
                    sew / 8,
                    eew_bytes,
                    fields,
                    fstride,
                    vm,
                    vd,
                    base,
                    vs2,
                    vstart,
                    vl,
                    raw,
                )
            }
            _ => Err(self.illegal(raw)),
        }
    }

    /// Unit-stride load, element by element. `fault_only_first`:
    /// a fault on element 0 traps; a fault on a later element
    /// truncates `vl` to that element and returns normally.
    #[allow(clippy::too_many_arguments)]
    fn vload_unit(
        &mut self,
        eew_bytes: u64,
        fields: usize,
        fstride: usize,
        vm: bool,
        vd: usize,
        base: u64,
        vstart: u64,
        vl: u64,
        raw: u32,
        fault_only_first: bool,
    ) -> Result<(), Trap> {
        for i in vstart..vl {
            if !self.v_active(vm, i) {
                continue;
            }
            for f in 0..fields {
                let addr =
                    base.wrapping_add(((i as usize * fields + f) as u64).wrapping_mul(eew_bytes));
                match self.v_mem_read(addr, eew_bytes) {
                    Ok(v) => self.vec.set_elem_at(vd * 16 + f * fstride, eew_bytes, i, v),
                    Err(trap) => {
                        if fault_only_first && i > 0 {
                            self.vec.vl = i;
                            self.vec.vstart = 0;
                            return Ok(());
                        }
                        self.vec.vstart = i;
                        return Err(trap);
                    }
                }
            }
        }
        for f in 0..fields {
            self.vec
                .fill_tail_ones_at(vd * 16 + f * fstride, eew_bytes, vl);
            self.vec
                .fill_masked_off_ones_at(vd * 16 + f * fstride, eew_bytes, vm);
        }
        self.vec.vstart = 0;
        let _ = raw;
        Ok(())
    }

    /// Whole-register load (`vl1r.v` .. `vl8r.v`): `fields`
    /// registers are filled byte by byte, ignoring `vl`.
    fn vload_whole(
        &mut self,
        eew_bytes: u64,
        fields: usize,
        vd: usize,
        base: u64,
        _raw: u32,
    ) -> Result<(), Trap> {
        let _ = eew_bytes;
        for f in 0..fields {
            for b in 0..16u64 {
                let v = self.bus.read_u8(base.wrapping_add((f as u64) * 16 + b))?;
                self.vec.regs[(vd + f) * 16 + b as usize] = v;
            }
        }
        self.vec.vstart = 0;
        Ok(())
    }

    /// Mask load (`vlm.v`): `vl` mask bits are read from memory
    /// starting at `base`, bit `i` going to v0 bit `i`.
    fn vload_mask(
        &mut self,
        vd: usize,
        base: u64,
        vstart: u64,
        vl: u64,
        _raw: u32,
    ) -> Result<(), Trap> {
        for i in vstart..vl {
            let byte = self.bus.read_u8(base.wrapping_add(i / 8))?;
            let bit = (byte >> (i % 8)) & 1 == 1;
            // A mask load always writes v0, whatever `vd` is
            // (the assembler requires vd == v0; anything else is
            // a reserved encoding, rejected by the check below).
            let _ = vd;
            self.vec.set_mask_bit(i, bit);
        }
        self.vec.vstart = 0;
        Ok(())
    }

    /// Strided load: segment `i` starts at `base + i * stride`,
    /// field `f` at `+ f * eew_bytes` inside the segment.
    #[allow(clippy::too_many_arguments)]
    fn vload_strided(
        &mut self,
        eew_bytes: u64,
        fields: usize,
        fstride: usize,
        vm: bool,
        vd: usize,
        base: u64,
        stride: i64,
        vstart: u64,
        vl: u64,
        _raw: u32,
    ) -> Result<(), Trap> {
        for i in vstart..vl {
            if !self.v_active(vm, i) {
                continue;
            }
            let seg = (base as i64).wrapping_add((i as i64).wrapping_mul(stride)) as u64;
            for f in 0..fields {
                let addr = seg.wrapping_add((f as u64) * eew_bytes);
                match self.v_mem_read(addr, eew_bytes) {
                    Ok(v) => self.vec.set_elem_at(vd * 16 + f * fstride, eew_bytes, i, v),
                    Err(trap) => {
                        self.vec.vstart = i;
                        return Err(trap);
                    }
                }
            }
        }
        for f in 0..fields {
            self.vec
                .fill_tail_ones_at(vd * 16 + f * fstride, eew_bytes, vl);
            self.vec
                .fill_masked_off_ones_at(vd * 16 + f * fstride, eew_bytes, vm);
        }
        self.vec.vstart = 0;
        Ok(())
    }

    /// Indexed load: element `i` of the index vector (EEW-wide
    /// elements in `vs2`) is the byte offset of segment `i`;
    /// data elements are SEW-wide (RVV: encoded EEW is the
    /// index width, data width comes from vtype SEW).
    #[allow(clippy::too_many_arguments)]
    fn vload_indexed(
        &mut self,
        data_bytes: u64,
        index_bytes: u64,
        fields: usize,
        fstride: usize,
        vm: bool,
        vd: usize,
        base: u64,
        vs2: usize,
        vstart: u64,
        vl: u64,
        _raw: u32,
    ) -> Result<(), Trap> {
        for i in vstart..vl {
            if !self.v_active(vm, i) {
                continue;
            }
            let idx = self.vec.elem(vs2, index_bytes, i) as i64;
            let seg = (base as i64).wrapping_add(idx) as u64;
            for f in 0..fields {
                let addr = seg.wrapping_add((f as u64) * data_bytes);
                match self.v_mem_read(addr, data_bytes) {
                    Ok(v) => self
                        .vec
                        .set_elem_at(vd * 16 + f * fstride, data_bytes, i, v),
                    Err(trap) => {
                        self.vec.vstart = i;
                        return Err(trap);
                    }
                }
            }
        }
        for f in 0..fields {
            self.vec
                .fill_tail_ones_at(vd * 16 + f * fstride, data_bytes, vl);
            self.vec
                .fill_masked_off_ones_at(vd * 16 + f * fstride, data_bytes, vm);
        }
        self.vec.vstart = 0;
        Ok(())
    }

    /// Execute a vector store, mirroring `execute_vload`.
    #[allow(clippy::too_many_arguments)]
    fn execute_vstore(
        &mut self,
        eew: u32,
        nf: u32,
        mop: u32,
        vm: bool,
        vd: usize,
        rs1: usize,
        vs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        let sew = self.v_sew(raw)?;
        let eew_bytes = (eew / 8) as u64;
        let fields = (nf + 1) as usize;
        let vl = self.vec.vl;
        let vstart = self.vec.vstart;
        let data_eew_bits = if mop == 1 || mop == 3 {
            sew
        } else {
            eew as u64
        };
        let fstride = match self.segment_field_stride(vd, fields, data_eew_bits) {
            Some(v) => v,
            None => return Err(self.illegal(raw)),
        };
        let base = self.reg(rs1);
        match mop {
            0 => match vs2 {
                0 => self.vstore_unit(eew_bytes, fields, fstride, vm, vd, base, vstart, vl),
                8 => self.vstore_whole(fields, vd, base),
                11 => {
                    if eew != 8 || vd != 0 {
                        return Err(self.illegal(raw));
                    }
                    self.vstore_mask(vd, base, vstart, vl)
                }
                _ => Err(self.illegal(raw)),
            },
            2 => {
                let stride = self.reg(vs2) as i64;
                self.vstore_strided(eew_bytes, fields, fstride, vm, vd, base, stride, vstart, vl)
            }
            1 | 3 => self.vstore_indexed(
                sew / 8,
                eew_bytes,
                fields,
                fstride,
                vm,
                vd,
                base,
                vs2,
                vstart,
                vl,
            ),
            _ => Err(self.illegal(raw)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn vstore_unit(
        &mut self,
        eew_bytes: u64,
        fields: usize,
        fstride: usize,
        vm: bool,
        vd: usize,
        base: u64,
        vstart: u64,
        vl: u64,
    ) -> Result<(), Trap> {
        for i in vstart..vl {
            if !self.v_active(vm, i) {
                continue;
            }
            for f in 0..fields {
                let addr =
                    base.wrapping_add(((i as usize * fields + f) as u64).wrapping_mul(eew_bytes));
                let v = self.vec.elem_at(vd * 16 + f * fstride, eew_bytes, i);
                if let Err(trap) = self.v_mem_write(addr, eew_bytes, v) {
                    self.vec.vstart = i;
                    return Err(trap);
                }
            }
        }
        self.vec.vstart = 0;
        Ok(())
    }

    fn vstore_whole(&mut self, fields: usize, vd: usize, base: u64) -> Result<(), Trap> {
        for f in 0..fields {
            for b in 0..16u64 {
                let v = self.vec.regs[(vd + f) * 16 + b as usize];
                self.bus
                    .write_u8(base.wrapping_add((f as u64) * 16 + b), v)?;
            }
        }
        self.vec.vstart = 0;
        Ok(())
    }

    fn vstore_mask(&mut self, _vd: usize, base: u64, vstart: u64, vl: u64) -> Result<(), Trap> {
        for i in vstart..vl {
            let byte_addr = base.wrapping_add(i / 8);
            let cur = self.bus.read_u8(byte_addr)?;
            let bit = self.vec.mask_bit(i);
            let new = if bit {
                cur | (1 << (i % 8))
            } else {
                cur & !(1 << (i % 8))
            };
            self.bus.write_u8(byte_addr, new)?;
        }
        self.vec.vstart = 0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn vstore_strided(
        &mut self,
        eew_bytes: u64,
        fields: usize,
        fstride: usize,
        vm: bool,
        vd: usize,
        base: u64,
        stride: i64,
        vstart: u64,
        vl: u64,
    ) -> Result<(), Trap> {
        for i in vstart..vl {
            if !self.v_active(vm, i) {
                continue;
            }
            let seg = (base as i64).wrapping_add((i as i64).wrapping_mul(stride)) as u64;
            for f in 0..fields {
                let addr = seg.wrapping_add((f as u64) * eew_bytes);
                let v = self.vec.elem_at(vd * 16 + f * fstride, eew_bytes, i);
                if let Err(trap) = self.v_mem_write(addr, eew_bytes, v) {
                    self.vec.vstart = i;
                    return Err(trap);
                }
            }
        }
        self.vec.vstart = 0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn vstore_indexed(
        &mut self,
        data_bytes: u64,
        index_bytes: u64,
        fields: usize,
        fstride: usize,
        vm: bool,
        vd: usize,
        base: u64,
        vs2: usize,
        vstart: u64,
        vl: u64,
    ) -> Result<(), Trap> {
        for i in vstart..vl {
            if !self.v_active(vm, i) {
                continue;
            }
            let idx = self.vec.elem(vs2, index_bytes, i) as i64;
            let seg = (base as i64).wrapping_add(idx) as u64;
            for f in 0..fields {
                let addr = seg.wrapping_add((f as u64) * data_bytes);
                let v = self.vec.elem_at(vd * 16 + f * fstride, data_bytes, i);
                if let Err(trap) = self.v_mem_write(addr, data_bytes, v) {
                    self.vec.vstart = i;
                    return Err(trap);
                }
            }
        }
        self.vec.vstart = 0;
        Ok(())
    }
}

impl<B: MemoryBus> Cpu<B> {
    /// Mask bit `i` of an arbitrary vector register `reg`
    /// (mask operands live in their own registers, not in v0).
    fn v_mask_of(&self, reg: usize, i: u64) -> bool {
        let byte = self.vec.regs[reg * 16 + (i / 8) as usize];
        (byte >> (i % 8)) & 1 == 1
    }

    /// Write element results for a masked operation: active
    /// elements from `vstart..vl` are written, inactive ones
    /// are left alone (or filled with ones when `ma`), the tail
    /// (`vl..vlmax`) is filled with ones when `ta`, and
    /// `vstart` is cleared.
    fn v_write_elems(
        &mut self,
        vd: usize,
        sew_bytes: u64,
        results: &[u64],
        vm: bool,
        vstart: u64,
        vl: u64,
    ) {
        for i in vstart..vl {
            if self.v_active(vm, i) {
                self.vec.set_elem(vd, sew_bytes, i, results[i as usize]);
            }
        }
        self.vec.fill_tail_ones(vd, sew_bytes, vl);
        self.vec.fill_masked_off_ones(vd, sew_bytes, vm);
        self.vec.vstart = 0;
    }

    /// Write mask results (compare / mask-logic ops): active
    /// elements set bit `i` of `vd`, the tail is filled with
    /// ones when `ta`, masked-off body bits with ones when
    /// `ma`, and `vstart` is cleared.
    fn v_write_mask(&mut self, vd: usize, bits: &[bool], vm: bool, vstart: u64, vl: u64) {
        for i in vstart..vl {
            if self.v_active(vm, i) {
                self.vec.set_mask_bit_in(vd, i, bits[i as usize]);
            }
        }
        if self.vec.ta() {
            for i in vl..self.vec.vlmax() {
                self.vec.set_mask_bit_in(vd, i, true);
            }
        }
        if self.vec.ma() {
            for i in 0..vl {
                if !self.v_active(vm, i) {
                    self.vec.set_mask_bit_in(vd, i, true);
                }
            }
        }
        self.vec.vstart = 0;
    }

    /// The second source operand for an integer vector op, as a
    /// scalar: VV reads per-element below; VX reads x[vs1]; VI
    /// reads the sign-extended 5-bit immediate in `vs1`.
    fn v_scalar_b(&self, funct3: u32, vs1: usize) -> u64 {
        match funct3 {
            4 => self.reg(vs1),
            3 => crate::decode::sext(vs1 as u64, 5),
            _ => 0,
        }
    }

    /// Dispatch a vector arithmetic instruction (OP-V, funct3
    /// != 7).
    #[allow(clippy::too_many_arguments)]
    fn execute_vop(
        &mut self,
        funct6: u32,
        funct3: u32,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        raw: u32,
    ) -> Result<(), Trap> {
        let sew = self.v_sew(raw)?;
        let vl = self.vec.vl;
        let vstart = self.vec.vstart;
        match funct3 {
            0 | 3 | 4 => {
                self.execute_vop_int(funct6, funct3, vm, vd, vs1, vs2, sew, vl, vstart, raw)
            }
            1 | 5 => self.execute_vop_fp(funct6, funct3, vm, vd, vs1, vs2, sew, vl, vstart, raw),
            2 => self.execute_vop_mv(funct6, vm, vd, vs1, vs2, sew, vl, vstart, raw),
            6 => {
                // MX: slide1up / slide1down / vmv.s.x, plus the
                // widening VX forms (OPMVX). Widening MAC has
                // no VX form (v_widen_int traps it).
                match funct6 {
                    0b001110 => self.v_slide1(vd, vs1, vs2, sew, vl, vstart, vm, true, raw),
                    0b001111 => self.v_slide1(vd, vs1, vs2, sew, vl, vstart, vm, false, raw),
                    0b110000 | 0b110001 | 0b110010 | 0b110011 | 0b111000 | 0b111011 | 0b111010 => {
                        self.v_widen_int(funct6, true, vm, vd, vs1, vs2, sew, vl, vstart, raw)
                    }
                    0b100100 | 0b100101 | 0b100110 | 0b100111 | 0b101001 | 0b101011 | 0b101101
                    | 0b101111 => {
                        self.v_mclass(funct6, true, vm, vd, vs1, vs2, sew, vl, vstart, raw)
                    }
                    0b010000 => {
                        if vs2 != 0 {
                            return Err(self.illegal(raw));
                        }
                        self.check_fs(raw)?;
                        // vmv.s.x: vd[0] = x[vs1] (low SEW bits);
                        // the rest of vd is undisturbed.
                        let sew_bytes = sew / 8;
                        let v = self.reg(vs1);
                        self.vec.set_elem(vd, sew_bytes, 0, v);
                        self.vec.vstart = 0;
                        Ok(())
                    }
                    _ => Err(self.illegal(raw)),
                }
            }
            _ => Err(self.illegal(raw)),
        }
    }

    /// Integer vector ops (funct3 0 = VV, 3 = VI, 4 = VX).
    #[allow(clippy::too_many_arguments)]
    fn execute_vop_int(
        &mut self,
        funct6: u32,
        funct3: u32,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        let sew_bytes = sew / 8;
        let mask = if sew == 64 {
            u64::MAX
        } else {
            (1u64 << sew) - 1
        };
        // Widening reductions (vwredsumu / vwredsum) share
        // funct6 with the widening adds but use funct3 0.
        if funct3 == 0 && matches!(funct6, 0b110000 | 0b110001) {
            return self.v_wredsum(funct6, vd, vs1, vs2, sew, vl, vstart, vm, raw);
        }
        // Widening integer ops live in the OPMVV (funct3 2)
        // and OPMVX (funct3 6) classes, not here: any other
        // funct6 in 110000..111111 with funct3 0/3/4 is a
        // reserved encoding.
        if matches!(funct6, 0b110000..=0b111111) {
            return Err(self.illegal(raw));
        }
        // These groups have no .vi form; a funct3 of 3 here is
        // a reserved encoding. (vnsrl/vnsra are NOT in this
        // list: they exist only as .wi.)
        if funct3 == 3
            && matches!(
                funct6,
                0b001110
                    | 0b001111
                    | 0b010000
                    | 0b010001
                    | 0b010010
                    | 0b010011
                    | 0b110000
                    | 0b110001
                    | 0b110010
                    | 0b110011
                    | 0b111000
                    | 0b111010
                    | 0b111011
                    | 0b111100
                    | 0b111101
                    | 0b111111
            )
        {
            return Err(self.illegal(raw));
        }
        // Sources, read up front so a destination that overlaps
        // a source cannot corrupt unread elements.
        let a: Vec<u64> = (0..vl.max(1))
            .map(|i| self.vec.elem(vs2, sew_bytes, i) & mask)
            .collect();
        let b_vec: Vec<u64> = if funct3 == 0 {
            (0..vl.max(1))
                .map(|i| self.vec.elem(vs1, sew_bytes, i) & mask)
                .collect()
        } else {
            vec![self.v_scalar_b(funct3, vs1) & mask; vl.max(1) as usize]
        };
        let b_scalar = self.v_scalar_b(funct3, vs1) & mask;
        // Sign-extended views, for the signed ops.
        let sx = |v: u64| -> i64 { crate::decode::sext(v, sew as u32) as i64 };
        let mut results = vec![0u64; vl.max(1) as usize];
        let mut mask_bits = vec![false; vl.max(1) as usize];
        let mut is_mask = false;
        let mut saturated = false;
        match funct6 {
            0b000000 => {
                // vadd / vredsum (funct3 2 is the reduction;
                // handled in execute_vop_mv, never here).
                for i in 0..vl as usize {
                    results[i] = a[i].wrapping_add(b_vec[i]) & mask;
                }
            }
            0b000010 => {
                for i in 0..vl as usize {
                    results[i] = a[i].wrapping_sub(b_vec[i]) & mask;
                }
            }
            0b000011 => {
                // vrsub: only VX/VI exist.
                if funct3 == 0 {
                    return Err(self.illegal(raw));
                }
                for i in 0..vl as usize {
                    results[i] = b_vec[i].wrapping_sub(a[i]) & mask;
                }
            }
            0b000100 => {
                for i in 0..vl as usize {
                    results[i] = a[i].min(b_vec[i]);
                }
            }
            0b000101 => {
                for i in 0..vl as usize {
                    results[i] = if sx(a[i]) < sx(b_vec[i]) {
                        a[i]
                    } else {
                        b_vec[i]
                    };
                }
            }
            0b000110 => {
                for i in 0..vl as usize {
                    results[i] = a[i].max(b_vec[i]);
                }
            }
            0b000111 => {
                for i in 0..vl as usize {
                    results[i] = if sx(a[i]) > sx(b_vec[i]) {
                        a[i]
                    } else {
                        b_vec[i]
                    };
                }
            }
            0b001001 => {
                for i in 0..vl as usize {
                    results[i] = a[i] & b_vec[i];
                }
            }
            0b001010 => {
                for i in 0..vl as usize {
                    results[i] = a[i] | b_vec[i];
                }
            }
            0b001011 => {
                for i in 0..vl as usize {
                    results[i] = a[i] ^ b_vec[i];
                }
            }
            0b001100 => {
                // vrgather: index b[i]; out of range (>= vlmax)
                // reads as 0.
                let vlmax = self.vec.vlmax();
                let a_all: Vec<u64> = (0..vlmax)
                    .map(|i| self.vec.elem(vs2, sew_bytes, i) & mask)
                    .collect();
                for i in 0..vl as usize {
                    let idx = b_vec[i];
                    results[i] = if idx < vlmax { a_all[idx as usize] } else { 0 };
                }
            }
            0b001110 => {
                // vslideup: elements below the offset are
                // undisturbed; the offset is vs1[0] (VV),
                // x[vs1] (VX) or the immediate (VI).
                let off = if funct3 == 0 {
                    b_vec[0].min(vl)
                } else {
                    b_scalar.min(vl)
                };
                for i in vstart..vl {
                    let iu = i as usize;
                    if i >= off {
                        results[iu] = a[iu - off as usize];
                    } else {
                        // Undisturbed: copy the current element.
                        results[iu] = self.vec.elem(vd, sew_bytes, i);
                    }
                }
                // The undisturbed prefix must not be clobbered
                // by the masked-off fill below; write directly.
                for i in vstart..vl {
                    if self.v_active(vm, i) {
                        self.vec.set_elem(vd, sew_bytes, i, results[i as usize]);
                    }
                }
                self.vec.fill_tail_ones(vd, sew_bytes, vl);
                self.vec.fill_masked_off_ones(vd, sew_bytes, vm);
                self.vec.vstart = 0;
                return Ok(());
            }
            0b001111 => {
                // vslidedown: elements sliding in from beyond
                // vl read as 0.
                let off = if funct3 == 0 { a[0] } else { b_scalar };
                for (i, r) in results.iter_mut().enumerate().take(vl as usize) {
                    let src = (i as u64).wrapping_add(off);
                    *r = if src < vl { a[src as usize] } else { 0 };
                }
            }
            0b010000..=0b010011 => {
                // vadc / vmadc / vsbc / vmsbc: carry-in is v0,
                // so vm must be 0.
                if vm {
                    return Err(self.illegal(raw));
                }
                let is_carry_out = matches!(funct6, 0b010001 | 0b010011);
                let is_sub = matches!(funct6, 0b010010 | 0b010011);
                for i in 0..vl as usize {
                    let cin = if self.vec.mask_bit(i as u64) {
                        1u128
                    } else {
                        0
                    };
                    let (r, cout) = if is_sub {
                        let diff = (a[i] as u128)
                            .wrapping_sub(b_vec[i] as u128)
                            .wrapping_sub(cin);
                        let borrow = (a[i] as u128) < (b_vec[i] as u128) + cin;
                        (diff as u64 & mask, borrow)
                    } else {
                        let sum = a[i] as u128 + b_vec[i] as u128 + cin;
                        (sum as u64 & mask, sum > mask as u128)
                    };
                    if is_carry_out {
                        mask_bits[i] = cout;
                    } else {
                        results[i] = r;
                    }
                }
                // v0 is the carry-in operand here, not a
                // predication mask: every element is written.
                if is_carry_out {
                    self.v_write_mask(vd, &mask_bits, true, vstart, vl);
                } else {
                    self.v_write_elems(vd, sew_bytes, &results, true, vstart, vl);
                }
                return Ok(());
            }
            0b010111 => {
                // vmerge (vm == 0) / vmv (vm == 1, vs2 == 0).
                if vm {
                    if vs2 != 0 {
                        return Err(self.illegal(raw));
                    }
                    results[..vl as usize].copy_from_slice(&b_vec[..vl as usize]);
                } else {
                    for i in 0..vl as usize {
                        results[i] = if self.vec.mask_bit(i as u64) {
                            b_vec[i]
                        } else {
                            a[i]
                        };
                    }
                    // v0 is the select operand here, not a
                    // predication mask: every element is written.
                    self.v_write_elems(vd, sew_bytes, &results, true, vstart, vl);
                    return Ok(());
                }
            }
            0b011000..=0b011101 => {
                // vmseq / vmsne / vmsltu / vmslt / vmsleu / vmsle.
                is_mask = true;
                for i in 0..vl as usize {
                    mask_bits[i] = match funct6 {
                        0b011000 => a[i] == b_vec[i],
                        0b011001 => a[i] != b_vec[i],
                        0b011010 => a[i] < b_vec[i],
                        0b011011 => sx(a[i]) < sx(b_vec[i]),
                        0b011100 => a[i] <= b_vec[i],
                        _ => sx(a[i]) <= sx(b_vec[i]),
                    };
                }
            }
            0b100000..=0b100011 => {
                // vsaddu / vsadd / vssubu / vssub (saturating).
                let unsigned = matches!(funct6, 0b100000 | 0b100010);
                let is_add = matches!(funct6, 0b100000 | 0b100001);
                for i in 0..vl as usize {
                    let (r, sat) = if unsigned {
                        if is_add {
                            let s = a[i] as u128 + b_vec[i] as u128;
                            (s.min(mask as u128) as u64, s > mask as u128)
                        } else {
                            (a[i].saturating_sub(b_vec[i]), a[i] < b_vec[i])
                        }
                    } else if is_add {
                        let s = sx(a[i]) as i128 + sx(b_vec[i]) as i128;
                        let hi = (1i128 << (sew - 1)) - 1;
                        let lo = -(1i128 << (sew - 1));
                        (s.clamp(lo, hi) as u64 & mask, s > hi || s < lo)
                    } else {
                        let s = sx(a[i]) as i128 - sx(b_vec[i]) as i128;
                        let hi = (1i128 << (sew - 1)) - 1;
                        let lo = -(1i128 << (sew - 1));
                        (s.clamp(lo, hi) as u64 & mask, s > hi || s < lo)
                    };
                    results[i] = r;
                    saturated |= sat;
                }
            }
            0b100101 => {
                // vsll: shift amount is the low log2(SEW) bits.
                let shmask = sew - 1;
                for i in 0..vl as usize {
                    results[i] = a[i].wrapping_shl((b_vec[i] & shmask) as u32) & mask;
                }
            }
            0b100111 => {
                // vsmul: (a * b) >> SEW with vxrm rounding.
                for i in 0..vl as usize {
                    let p = sx(a[i]) as i128 * sx(b_vec[i]) as i128;
                    results[i] = round_shift_i128(p, sew as u32, self.vec.vxrm) as u64 & mask;
                }
            }
            0b101000 => {
                // vsrl: logical shift, amount is log2(SEW) bits.
                let shmask = sew - 1;
                for i in 0..vl as usize {
                    results[i] = a[i].wrapping_shr((b_vec[i] & shmask) as u32) & mask;
                }
            }
            0b101001 => {
                // vsra: arithmetic shift, amount is log2(SEW) bits.
                let shmask = sew - 1;
                for i in 0..vl as usize {
                    results[i] = ((sx(a[i]) >> (b_vec[i] & shmask)) as u64) & mask;
                }
            }
            0b101010 | 0b101011 => {
                // vssrl / vssra: scaling shifts with vxrm rounding.
                let arithmetic = funct6 == 0b101011;
                for i in 0..vl as usize {
                    let s = b_vec[i];
                    if s >= sew {
                        results[i] = if arithmetic && sx(a[i]) < 0 { mask } else { 0 };
                    } else if arithmetic {
                        results[i] = round_shift_i128(sx(a[i]) as i128, s as u32, self.vec.vxrm)
                            as u64
                            & mask;
                    } else {
                        results[i] =
                            round_shift_u128(a[i] as u128, s as u32, self.vec.vxrm) as u64 & mask;
                    }
                }
            }
            0b101100 | 0b101101 => {
                // vnsrl / vnsra: narrowing shifts from the 2*SEW
                // elements of vs2. They exist only as .wi
                // (funct3 3); .vv/.vx are rejected by the
                // assembler, so any other funct3 here is illegal.
                if funct3 != 3 {
                    return Err(self.illegal(raw));
                }
                if sew == 64 {
                    return Err(self.illegal(raw));
                }
                let wide_bytes = sew_bytes * 2;
                let arithmetic = funct6 == 0b101101;
                for i in 0..vl as usize {
                    let w = self.vec.elem(vs2, wide_bytes, i as u64);
                    let s = b_vec[i];
                    results[i] = if s >= sew * 2 {
                        if arithmetic && (w & (1u64 << (sew * 2 - 1))) != 0 {
                            mask
                        } else {
                            0
                        }
                    } else if arithmetic {
                        let sw = crate::decode::sext(w, (sew * 2) as u32) as i64;
                        ((sw >> s) as u64) & mask
                    } else {
                        (w >> s) & mask
                    };
                }
            }
            _ => return Err(self.illegal(raw)),
        }
        if saturated {
            self.vec.vxsat = true;
        }
        if is_mask {
            self.v_write_mask(vd, &mask_bits, vm, vstart, vl);
        } else {
            self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
        }
        Ok(())
    }

    /// Write widening results (2*SEW elements) with the same
    /// masking / tail rules as `v_write_elems`.
    fn v_write_elems_wide(
        &mut self,
        vd: usize,
        wide_bytes: u64,
        results: &[u64],
        vm: bool,
        vstart: u64,
        vl: u64,
    ) {
        for i in vstart..vl {
            if self.v_active(vm, i) {
                self.vec.set_elem(vd, wide_bytes, i, results[i as usize]);
            }
        }
        self.vec.fill_tail_ones(vd, wide_bytes, vl);
        self.vec.fill_masked_off_ones(vd, wide_bytes, vm);
        self.vec.vstart = 0;
    }

    /// Slide-by-one (funct3 6): `up` is vslide1up, else
    /// vslide1down. The scalar comes from x[vs1].
    #[allow(clippy::too_many_arguments)]
    fn v_slide1(
        &mut self,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        vm: bool,
        up: bool,
        _raw: u32,
    ) -> Result<(), Trap> {
        let sew_bytes = sew / 8;
        let mask = if sew == 64 {
            u64::MAX
        } else {
            (1u64 << sew) - 1
        };
        let scalar = self.reg(vs1) & mask;
        let a: Vec<u64> = (0..vl.max(1))
            .map(|i| self.vec.elem(vs2, sew_bytes, i) & mask)
            .collect();
        let mut results = vec![0u64; vl.max(1) as usize];
        for i in 0..vl as usize {
            results[i] = if up {
                if i == 0 {
                    scalar
                } else {
                    a[i - 1]
                }
            } else if i + 1 < vl as usize {
                a[i + 1]
            } else {
                scalar
            };
        }
        self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
        Ok(())
    }
}

/// Round `p >> shift` per vxrm (0 RNE, 1 RTZ, 2 RDN, 3 RUP),
/// for a signed value (arithmetic shift, floor quotient).
fn round_shift_i128(p: i128, shift: u32, vxrm: u64) -> i128 {
    if shift == 0 {
        return p;
    }
    let q = p >> shift;
    let r = p - (q << shift);
    if r == 0 {
        return q;
    }
    let halfway = 1i128 << (shift - 1);
    match vxrm {
        0 => {
            if r > halfway || (r == halfway && (q & 1) != 0) {
                q + 1
            } else {
                q
            }
        }
        1 => {
            // RTZ: toward zero — floor is one too low for
            // negative values with a remainder.
            if p < 0 {
                q + 1
            } else {
                q
            }
        }
        2 => q,     // RDN: toward -inf is the floor quotient.
        _ => q + 1, // RUP: toward +inf.
    }
}

/// Round `p >> shift` per vxrm, for an unsigned value.
fn round_shift_u128(p: u128, shift: u32, vxrm: u64) -> u128 {
    if shift == 0 {
        return p;
    }
    let q = p >> shift;
    let r = p - (q << shift);
    if r == 0 {
        return q;
    }
    let halfway = 1u128 << (shift - 1);
    match vxrm {
        0 => {
            if r > halfway || (r == halfway && (q & 1) != 0) {
                q + 1
            } else {
                q
            }
        }
        1 | 2 => q, // RTZ and RDN are truncation for >= 0.
        _ => q + 1, // RUP.
    }
}

impl<B: MemoryBus> Cpu<B> {
    /// Widening integer reduction (vwredsumu / vwredsum):
    /// the accumulator is the wide element 0 of `vs1`, folded
    /// with the SEW-wide elements of `vs2`; the result is the
    /// wide element 0 of `vd`.
    #[allow(clippy::too_many_arguments)]
    fn v_wredsum(
        &mut self,
        funct6: u32,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        vm: bool,
        raw: u32,
    ) -> Result<(), Trap> {
        if sew == 64 {
            return Err(self.illegal(raw));
        }
        self.check_dyn_rm(7, raw)?;
        let sew_bytes = sew / 8;
        let wide_bytes = sew_bytes * 2;
        let wide_mask = if sew * 2 == 64 {
            u64::MAX
        } else {
            (1u64 << (sew * 2)) - 1
        };
        let unsigned = funct6 == 0b110000;
        let mut acc = self.vec.elem(vs1, wide_bytes, 0) as u128;
        let sx = |v: u64| -> i64 { crate::decode::sext(v, sew as u32) as i64 };
        for i in vstart..vl {
            if !self.v_active(vm, i) {
                continue;
            }
            let e = self.vec.elem(vs2, sew_bytes, i);
            acc = if unsigned {
                acc.wrapping_add(e as u128)
            } else {
                (acc as i128).wrapping_add(sx(e) as i128) as u128
            };
        }
        self.vec.set_elem(vd, wide_bytes, 0, acc as u64 & wide_mask);
        self.vec.vstart = 0;
        Ok(())
    }

    /// Widening integer ops (OPMVV funct3 2 / OPMVX funct3 6):
    /// vwaddu/vwadd/vwsubu/vwsub, vwmulu/vwmul/vwmulsu,
    /// vwmaccu/vwmacc/vwmaccsu. The MAC forms have no VX form
    /// (verified against the assembler: `vwmacc.vx` is
    /// rejected), so `vx` with funct6 111100/111101/111111
    /// traps. Results are 2*SEW wide; SEW 64 is illegal.
    #[allow(clippy::too_many_arguments)]
    fn v_widen_int(
        &mut self,
        funct6: u32,
        vx: bool,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        if sew == 64 {
            return Err(self.illegal(raw));
        }
        if vx && matches!(funct6, 0b111100 | 0b111101 | 0b111111) {
            return Err(self.illegal(raw));
        }
        let sew_bytes = sew / 8;
        let wide_bytes = sew_bytes * 2;
        let mask = if sew == 64 {
            u64::MAX
        } else {
            (1u64 << sew) - 1
        };
        let wide_mask = if sew * 2 == 64 {
            u64::MAX
        } else {
            (1u64 << (sew * 2)) - 1
        };
        let sx = |v: u64| -> i64 { crate::decode::sext(v, sew as u32) as i64 };
        let a: Vec<u64> = (0..vl.max(1))
            .map(|i| self.vec.elem(vs2, sew_bytes, i) & mask)
            .collect();
        let b: Vec<u64> = if vx {
            vec![self.reg(vs1) & mask; vl.max(1) as usize]
        } else {
            (0..vl.max(1))
                .map(|i| self.vec.elem(vs1, sew_bytes, i) & mask)
                .collect()
        };
        let mut results = vec![0u64; vl.max(1) as usize];
        match funct6 {
            0b110000..=0b110011 => {
                let unsigned = matches!(funct6, 0b110000 | 0b110010);
                let is_add = matches!(funct6, 0b110000 | 0b110001);
                for i in 0..vl as usize {
                    results[i] = if unsigned {
                        if is_add {
                            a[i].wrapping_add(b[i]) & wide_mask
                        } else {
                            a[i].wrapping_sub(b[i]) & wide_mask
                        }
                    } else if is_add {
                        (sx(a[i]) as i128 + sx(b[i]) as i128) as u64 & wide_mask
                    } else {
                        (sx(a[i]) as i128 - sx(b[i]) as i128) as u64 & wide_mask
                    };
                }
            }
            0b111000 | 0b111011 | 0b111010 => {
                // vwmulu / vwmul / vwmulsu (funct6 verified
                // against the assembler: vwmulu is 111000).
                for i in 0..vl as usize {
                    let p: u128 = match funct6 {
                        0b111000 => a[i] as u128 * b[i] as u128,
                        0b111011 => (sx(a[i]) as i128 * sx(b[i]) as i128) as u128,
                        _ => (sx(a[i]) as i128 * b[i] as i128) as u128,
                    };
                    results[i] = p as u64 & wide_mask;
                }
            }
            0b111100 | 0b111101 | 0b111111 => {
                let d: Vec<u64> = (0..vl.max(1))
                    .map(|i| self.vec.elem(vd, wide_bytes, i) & wide_mask)
                    .collect();
                for i in 0..vl as usize {
                    let p: u128 = match funct6 {
                        0b111100 => a[i] as u128 * b[i] as u128,
                        0b111101 => (sx(a[i]) as i128 * sx(b[i]) as i128) as u128,
                        _ => (sx(a[i]) as i128 * b[i] as i128) as u128,
                    };
                    results[i] = d[i].wrapping_add(p as u64) & wide_mask;
                }
            }
            _ => return Err(self.illegal(raw)),
        }
        self.v_write_elems_wide(vd, wide_bytes, &results, vm, vstart, vl);
        Ok(())
    }

    /// The "M" class (OPMVV funct3 2 / OPMVX funct3 6):
    /// vmul / vmulh / vmulhu / vmulhsu and vmadd / vnmsub /
    /// vmacc / vnmsac. `vx` means the second operand is the
    /// scalar x[vs1] (funct3 6); otherwise it is the vector
    /// vs1 (funct3 2). Operand roles (a = vs2, b = vs1,
    /// d = vd): vmul = a*b (low), vmulhu = (a*b)>>SEW
    /// unsigned, vmulhsu = signed(a)*unsigned(b)>>SEW, vmulh
    /// = signed(a)*signed(b)>>SEW, vmadd = b*d + a, vnmsub =
    /// a - b*d, vmacc = d + a*b, vnmsac = d - a*b. The
    /// assembler is the authority for these funct6 codes
    /// (verified: vmul 100101, vmulhu 100100, vmulhsu
    /// 100110, vmulh 100111, vmadd 101001, vnmsub 101011,
    /// vmacc 101101, vnmsac 101111).
    #[allow(clippy::too_many_arguments)]
    fn v_mclass(
        &mut self,
        funct6: u32,
        vx: bool,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        let sew_bytes = sew / 8;
        let mask = if sew == 64 {
            u64::MAX
        } else {
            (1u64 << sew) - 1
        };
        let sx = |v: u64| -> i64 { crate::decode::sext(v, sew as u32) as i64 };
        let a: Vec<u64> = (0..vl.max(1))
            .map(|i| self.vec.elem(vs2, sew_bytes, i) & mask)
            .collect();
        let b: Vec<u64> = if vx {
            vec![self.reg(vs1) & mask; vl.max(1) as usize]
        } else {
            (0..vl.max(1))
                .map(|i| self.vec.elem(vs1, sew_bytes, i) & mask)
                .collect()
        };
        let mut results = vec![0u64; vl.max(1) as usize];
        match funct6 {
            0b100101 => {
                // vmul: low SEW bits of a*b.
                for i in 0..vl as usize {
                    results[i] = a[i].wrapping_mul(b[i]) & mask;
                }
            }
            0b100100 => {
                // vmulhu: high bits, unsigned * unsigned.
                for i in 0..vl as usize {
                    results[i] = ((a[i] as u128 * b[i] as u128) >> sew) as u64 & mask;
                }
            }
            0b100110 => {
                // vmulhsu: high bits, signed(a) * unsigned(b).
                for i in 0..vl as usize {
                    results[i] = ((sx(a[i]) as i128 * b[i] as i128) >> sew) as u64 & mask;
                }
            }
            0b100111 => {
                // vmulh: high bits, signed * signed.
                for i in 0..vl as usize {
                    results[i] = ((sx(a[i]) as i128 * sx(b[i]) as i128) >> sew) as u64 & mask;
                }
            }
            0b101001 | 0b101011 | 0b101101 | 0b101111 => {
                let d: Vec<u64> = (0..vl.max(1))
                    .map(|i| self.vec.elem(vd, sew_bytes, i) & mask)
                    .collect();
                for i in 0..vl as usize {
                    let prod = (a[i] as u128).wrapping_mul(b[i] as u128) as u64;
                    let bd = (b[i] as u128).wrapping_mul(d[i] as u128) as u64;
                    results[i] = match funct6 {
                        0b101001 => bd.wrapping_add(a[i]) & mask,   // vmadd
                        0b101011 => a[i].wrapping_sub(bd) & mask,   // vnmsub
                        0b101101 => d[i].wrapping_add(prod) & mask, // vmacc
                        _ => d[i].wrapping_sub(prod) & mask,        // vnmsac
                    };
                }
            }
            _ => return Err(self.illegal(raw)),
        }
        self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
        Ok(())
    }

    /// Integer reductions and mask operations (funct3 2).
    #[allow(clippy::too_many_arguments)]
    fn execute_vop_mv(
        &mut self,
        funct6: u32,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        let sew_bytes = sew / 8;
        let mask = if sew == 64 {
            u64::MAX
        } else {
            (1u64 << sew) - 1
        };
        let sx = |v: u64| -> i64 { crate::decode::sext(v, sew as u32) as i64 };
        match funct6 {
            0b000000..=0b000111 => {
                // vredsum / vredand / vredor / vredxor /
                // vredminu / vredmin / vredmaxu / vredmax.
                // The accumulator starts at vs1[0]; only vd[0]
                // is written.
                let mut acc = self.vec.elem(vs1, sew_bytes, 0) & mask;
                for i in vstart..vl {
                    if !self.v_active(vm, i) {
                        continue;
                    }
                    let e = self.vec.elem(vs2, sew_bytes, i) & mask;
                    acc = match funct6 {
                        0b000000 => acc.wrapping_add(e) & mask,
                        0b000001 => acc & e,
                        0b000010 => acc | e,
                        0b000011 => acc ^ e,
                        0b000100 => acc.min(e),
                        0b000101 => {
                            if sx(acc) < sx(e) {
                                acc
                            } else {
                                e
                            }
                        }
                        0b000110 => acc.max(e),
                        _ => {
                            if sx(acc) > sx(e) {
                                acc
                            } else {
                                e
                            }
                        }
                    };
                }
                self.vec.set_elem(vd, sew_bytes, 0, acc);
                self.vec.vstart = 0;
                Ok(())
            }
            0b010000 => {
                // Scalar moves / population: vs1 selects.
                match vs1 {
                    0 => {
                        // vmv.x.s: x[rd] = sign-extended vs2[0].
                        let v = sx(self.vec.elem(vs2, sew_bytes, 0) & mask) as u64;
                        self.set_reg(vd, v);
                        self.vec.vstart = 0;
                        Ok(())
                    }
                    16 => {
                        // vcpop.m: popcount of the mask in vs2.
                        let mut n = 0u64;
                        for i in 0..vl {
                            if self.v_mask_of(vs2, i) {
                                n += 1;
                            }
                        }
                        self.set_reg(vd, n);
                        self.vec.vstart = 0;
                        Ok(())
                    }
                    17 => {
                        // vfirst.m: first set mask bit, or -1.
                        let mut first: i64 = -1;
                        for i in 0..vl {
                            if self.v_mask_of(vs2, i) {
                                first = i as i64;
                                break;
                            }
                        }
                        self.set_reg(vd, first as u64);
                        self.vec.vstart = 0;
                        Ok(())
                    }
                    _ => Err(self.illegal(raw)),
                }
            }
            0b010010 => {
                // vzext / vsext (vf2/vf4/vf8): vs1 selects the
                // source width and the extension.
                let (src_bytes, sign) = match vs1 {
                    2 => (sew_bytes / 8, false),
                    3 => (sew_bytes / 8, true),
                    4 => (sew_bytes / 4, false),
                    5 => (sew_bytes / 4, true),
                    6 => (sew_bytes / 2, false),
                    7 => (sew_bytes / 2, true),
                    _ => return Err(self.illegal(raw)),
                };
                if src_bytes == 0 {
                    return Err(self.illegal(raw));
                }
                let src_bits = src_bytes * 8;
                let mut results = vec![0u64; vl.max(1) as usize];
                for (i, r) in results.iter_mut().enumerate().take(vl as usize) {
                    let e = self.vec.elem(vs2, src_bytes, i as u64);
                    *r = if sign {
                        crate::decode::sext(e, src_bits as u32)
                    } else {
                        e
                    } & mask;
                }
                self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
                Ok(())
            }
            0b010100 => {
                // vmsbf / vmsif / vmsof / viota / vid: vs1
                // selects (1 / 3 / 2 / 16 / 17).
                match vs1 {
                    1..=3 => {
                        // Set-before-first / set-including-first
                        // / set-only-first.
                        let mut first: Option<u64> = None;
                        for i in 0..vl {
                            if self.v_mask_of(vs2, i) {
                                first = Some(i);
                                break;
                            }
                        }
                        let mut bits = vec![false; vl.max(1) as usize];
                        for (i, b) in bits.iter_mut().enumerate().take(vl as usize) {
                            *b = match (vs1, first) {
                                (1, Some(f)) => (i as u64) < f,
                                (3, Some(f)) => (i as u64) <= f,
                                (2, Some(f)) => (i as u64) == f,
                                _ => false,
                            };
                        }
                        self.v_write_mask(vd, &bits, vm, vstart, vl);
                        Ok(())
                    }
                    16 => {
                        // viota.m: vd[i] = number of set mask
                        // bits in vs2 before i.
                        let mut results = vec![0u64; vl.max(1) as usize];
                        let mut n = 0u64;
                        for (i, r) in results.iter_mut().enumerate().take(vl as usize) {
                            *r = n;
                            if self.v_mask_of(vs2, i as u64) {
                                n += 1;
                            }
                        }
                        self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
                        Ok(())
                    }
                    17 => {
                        // vid.v: vd[i] = i.
                        let results: Vec<u64> = (0..vl.max(1)).map(|i| i & mask).collect();
                        self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
                        Ok(())
                    }
                    _ => Err(self.illegal(raw)),
                }
            }
            0b010111 => {
                // vcompress.vm: pack the elements of vs2 whose
                // vs1 mask bit is set, starting at vd[0].
                if !vm {
                    return Err(self.illegal(raw));
                }
                let mut out = 0u64;
                let mut results: Vec<u64> = (0..vl.max(1))
                    .map(|i| self.vec.elem(vd, sew_bytes, i))
                    .collect();
                for i in 0..vl {
                    if self.v_mask_of(vs1, i) {
                        results[out as usize] = self.vec.elem(vs2, sew_bytes, i);
                        out += 1;
                    }
                }
                for i in 0..out {
                    self.vec.set_elem(vd, sew_bytes, i, results[i as usize]);
                }
                self.vec.fill_tail_ones(vd, sew_bytes, out);
                self.vec.vstart = 0;
                Ok(())
            }
            0b011000..=0b011111 => {
                // Mask logic: vmandn / vmand / vmor / vmxor /
                // vmornot / vmnand / vmnor / vmxnor. These are
                // unmasked (vm must be 1); the operands are the
                // mask bits of vs2/vs1.
                if !vm {
                    return Err(self.illegal(raw));
                }
                let mut bits = vec![false; vl.max(1) as usize];
                for (i, bit) in bits.iter_mut().enumerate().take(vl as usize) {
                    let a = self.v_mask_of(vs2, i as u64);
                    let b = self.v_mask_of(vs1, i as u64);
                    *bit = match funct6 {
                        0b011000 => a && !b,
                        0b011001 => a && b,
                        0b011010 => a || b,
                        0b011011 => a ^ b,
                        0b011100 => a || !b,
                        0b011101 => !(a && b),
                        0b011110 => !(a || b),
                        _ => !(a ^ b),
                    };
                }
                self.v_write_mask(vd, &bits, vm, vstart, vl);
                Ok(())
            }
            0b110000 | 0b110001 | 0b110010 | 0b110011 | 0b111000 | 0b111011 | 0b111010
            | 0b111100 | 0b111101 | 0b111111 => {
                // Widening integer ops (OPMVV): vwaddu/vwadd/
                // vwsubu/vwsub, vwmulu/vwmul/vwmulsu,
                // vwmaccu/vwmacc/vwmaccsu.
                self.v_widen_int(funct6, false, vm, vd, vs1, vs2, sew, vl, vstart, raw)
            }
            0b100100 | 0b100101 | 0b100110 | 0b100111 | 0b101001 | 0b101011 | 0b101101
            | 0b101111 => {
                // Multiply / multiply-accumulate (OPMVV):
                // vmulhu / vmul / vmulhsu / vmulh, vmadd /
                // vnmsub / vmacc / vnmsac.
                self.v_mclass(funct6, false, vm, vd, vs1, vs2, sew, vl, vstart, raw)
            }
            _ => Err(self.illegal(raw)),
        }
    }
}

impl<B: MemoryBus> Cpu<B> {
    /// fflags for an f32 arithmetic result: NV if invalid, NX if
    /// inexact, OF on overflow (delivered infinity from a finite
    /// exact value, or `overflow` for a directed MAX), UF for a
    /// tiny (zero/subnormal) inexact result.
    fn fp32_flags(result: f32, inexact: bool, overflow: bool, invalid: bool) -> u64 {
        let mut flags = 0u64;
        if invalid {
            flags |= FF_NV;
        }
        if !result.is_nan() && inexact {
            flags |= FF_NX;
            if overflow || result.is_infinite() {
                flags |= FF_OF;
            } else if result == 0.0 || result.abs() < f32::MIN_POSITIVE {
                flags |= FF_UF;
            }
        }
        flags
    }

    /// f64 twin of [`Self::fp32_flags`].
    fn fp64_flags(result: f64, inexact: bool, overflow: bool, invalid: bool) -> u64 {
        let mut flags = 0u64;
        if invalid {
            flags |= FF_NV;
        }
        if !result.is_nan() && inexact {
            flags |= FF_NX;
            if overflow || result.is_infinite() {
                flags |= FF_OF;
            } else if result == 0.0 || result.abs() < f64::MIN_POSITIVE {
                flags |= FF_UF;
            }
        }
        flags
    }

    /// One f32 arithmetic element under rounding mode `rm`,
    /// returning (result, fflags). Shared by the scalar F
    /// executor and the vector FP ops (SEW=32) so both round and
    /// flag identically. Rust computes the RNE result; the exact
    /// residual against it (an f64 pair for add/sub/mul/FMA,
    /// exact f64 products for div/sqrt) adjusts it to `rm`.
    fn arith_f32(op: FpOp, a: f32, b: f32, c: f32, rm: u32) -> (f32, u64) {
        use std::cmp::Ordering::*;
        let any_nan = a.is_nan() || b.is_nan() || (op == FpOp::Fma && c.is_nan());
        let any_snan = f32_is_signaling_nan(a)
            || (op != FpOp::Sqrt && f32_is_signaling_nan(b))
            || (op == FpOp::Fma && f32_is_signaling_nan(c));
        let mut flags = 0u64;
        let (result, inexact, overflow) = match op {
            FpOp::Div => {
                if b == 0.0 && a.is_finite() && a != 0.0 {
                    flags |= FF_DZ;
                }
                let rne = canon_f32(a / b);
                if a.is_finite() && b.is_finite() && b != 0.0 {
                    // Exact residual: a/b vs rne iff a vs rne*b
                    // (exact in f64), flipped when b < 0.
                    let cmp = (a as f64)
                        .partial_cmp(&(rne as f64 * b as f64))
                        .unwrap_or(Equal);
                    let residual = if b < 0.0 { cmp.reverse() } else { cmp };
                    let tie =
                        residual != Equal && midpoint_f32(rne, residual) * b as f64 == a as f64;
                    let result = adjust_round_f32(rne, residual, tie, rm);
                    let overflow = result.is_infinite()
                        || (result.abs() == f32::MAX
                            && (a as f64).abs()
                                >= 340282366920938463463374607431768211456.0 * (b as f64).abs());
                    (result, residual != Equal, overflow)
                } else {
                    (rne, false, false)
                }
            }
            FpOp::Sqrt => {
                let rne = canon_f32(a.sqrt());
                if a.is_finite() && a > 0.0 {
                    // Exact residual: sqrt(a) vs rne iff a vs
                    // rne^2 (exact in f64); tie iff a is the
                    // midpoint squared.
                    let residual = (a as f64)
                        .partial_cmp(&(rne as f64 * rne as f64))
                        .unwrap_or(Equal);
                    let tie = residual != Equal && {
                        let m = midpoint_f32(rne, residual);
                        m * m == a as f64
                    };
                    (
                        adjust_round_f32(rne, residual, tie, rm),
                        residual != Equal,
                        false,
                    )
                } else {
                    (rne, false, false)
                }
            }
            _ => {
                let (rne, hi, lo) = match op {
                    FpOp::Add => {
                        let (hi, lo) = two_sum(a as f64, b as f64);
                        (a + b, hi, lo)
                    }
                    FpOp::Sub => {
                        let (hi, lo) = two_sum(a as f64, -(b as f64));
                        (a - b, hi, lo)
                    }
                    FpOp::Mul => (a * b, (a as f64) * (b as f64), 0.0),
                    _ => {
                        // FMA: product exact in f64, TwoSum gives
                        // the exact rounding error of adding c.
                        let (hi, lo) = two_sum((a as f64) * (b as f64), c as f64);
                        (a.mul_add(b, c), hi, lo)
                    }
                };
                let rne = canon_f32(rne);
                if hi.is_finite() && !rne.is_nan() {
                    let residual = cmp_pair_f64(hi, lo, rne as f64);
                    let tie = residual != Equal
                        && cmp_pair_f64(hi, lo, midpoint_f32(rne, residual)) == Equal;
                    let result = adjust_round_f32(rne, residual, tie, rm);
                    // Overflow: delivered infinity, or MAX under
                    // a directed mode with |exact| >= 2^128
                    // (MAX + 1 ulp). Exact magnitudes between
                    // MAX and 2^128 delivered as MAX set NX only.
                    let overflow = result.is_infinite()
                        || (result.abs() == f32::MAX
                            && cmp_pair_f64(
                                hi.abs(),
                                lo * hi.signum(),
                                340282366920938463463374607431768211456.0,
                            ) != Less);
                    (result, residual != Equal, overflow)
                } else {
                    (rne, false, false)
                }
            }
        };
        let invalid = any_snan || (result.is_nan() && !any_nan);
        flags |= Self::fp32_flags(result, inexact, overflow, invalid);
        (result, flags)
    }

    /// One f64 arithmetic element under `rm`: (result, fflags).
    /// Shared by the scalar D executor and vector FP (SEW=64).
    /// Exact residuals via TwoSum (add/sub), integer-mantissa
    /// parts (mul/div/sqrt), and arbitrary-precision parts sums
    /// (FMA when rm != RNE; the RNE path keeps the TwoProd pair
    /// inexactness test).
    fn arith_f64(op: FpOp, a: f64, b: f64, c: f64, rm: u32) -> (f64, u64) {
        use std::cmp::Ordering::*;
        let any_nan = a.is_nan() || b.is_nan() || (op == FpOp::Fma && c.is_nan());
        let any_snan = f64_is_signaling_nan(a)
            || (op != FpOp::Sqrt && f64_is_signaling_nan(b))
            || (op == FpOp::Fma && f64_is_signaling_nan(c));
        let mut flags = 0u64;
        // (result, inexact, overflow)
        let (result, inexact, overflow) = match op {
            FpOp::Add | FpOp::Sub => {
                let bb = if op == FpOp::Add { b } else { -b };
                let rne = canon_f64(a + bb);
                if !(a.is_finite() && b.is_finite()) {
                    (rne, false, false)
                } else if rne.is_infinite() {
                    let residual = if rne > 0.0 { Less } else { Greater };
                    let exact = sum_parts(a, bb);
                    let overflow = cmp_parts(
                        Parts {
                            neg: false,
                            ..exact
                        },
                        overflow_threshold_parts(false),
                    ) != Less;
                    (adjust_round_f64(rne, residual, false, rm), true, overflow)
                } else {
                    let (_, lo) = two_sum(a, bb);
                    let residual = lo.partial_cmp(&0.0).unwrap_or(Equal);
                    let tie = residual != Equal && {
                        let neighbour = if residual == Greater {
                            rne.next_up()
                        } else {
                            rne.next_down()
                        };
                        let spacing = if neighbour.is_finite() {
                            (neighbour - rne).abs()
                        } else if residual == Greater {
                            rne - rne.next_down()
                        } else {
                            rne.next_up() - rne
                        };
                        lo.abs() == spacing / 2.0
                    };
                    (adjust_round_f64(rne, residual, tie, rm), lo != 0.0, false)
                }
            }
            FpOp::Mul => {
                let rne = canon_f64(a * b);
                if !(a.is_finite() && b.is_finite()) || a == 0.0 || b == 0.0 {
                    (rne, false, false)
                } else if rne.is_infinite() {
                    let residual = if rne > 0.0 { Less } else { Greater };
                    let exact = mul_parts(a, b);
                    let overflow = cmp_parts(
                        Parts {
                            neg: false,
                            ..exact
                        },
                        overflow_threshold_parts(false),
                    ) != Less;
                    (adjust_round_f64(rne, residual, false, rm), true, overflow)
                } else {
                    let exact = mul_parts(a, b);
                    let residual = cmp_parts(exact, f64_parts128(rne));
                    let tie = residual != Equal
                        && cmp_parts(exact, midpoint_parts_f64(rne, residual)) == Equal;
                    (
                        adjust_round_f64(rne, residual, tie, rm),
                        residual != Equal,
                        false,
                    )
                }
            }
            FpOp::Div => {
                if b == 0.0 && a.is_finite() && a != 0.0 {
                    flags |= FF_DZ;
                }
                let rne = canon_f64(a / b);
                if !(a.is_finite() && b.is_finite()) || b == 0.0 || a == 0.0 {
                    (rne, false, false)
                } else if rne.is_infinite() {
                    let residual = if rne > 0.0 { Less } else { Greater };
                    // |a/b| >= 2^1024 iff |a| >= |b| * 2^1024.
                    let bp = f64_parts128(b);
                    let overflow = cmp_parts(
                        Parts {
                            neg: false,
                            ..f64_parts128(a)
                        },
                        Parts {
                            neg: false,
                            mant: bp.mant,
                            exp: bp.exp + 1024,
                        },
                    ) != Less;
                    (adjust_round_f64(rne, residual, false, rm), true, overflow)
                } else {
                    // a/b vs rne iff a vs rne*b, flipped when
                    // b < 0; tie iff a is the midpoint times b.
                    let cmp = cmp_parts(f64_parts128(a), mul_parts(rne, b));
                    let residual = if b < 0.0 { cmp.reverse() } else { cmp };
                    let tie = residual != Equal && {
                        let m = midpoint_parts_f64(rne, residual);
                        let bp = f64_parts128(b);
                        cmp_parts(
                            f64_parts128(a),
                            Parts {
                                neg: m.neg != bp.neg,
                                mant: m.mant * bp.mant,
                                exp: m.exp + bp.exp,
                            },
                        ) == Equal
                    };
                    (
                        adjust_round_f64(rne, residual, tie, rm),
                        residual != Equal,
                        false,
                    )
                }
            }
            FpOp::Sqrt => {
                let rne = canon_f64(a.sqrt());
                if a.is_finite() && a > 0.0 {
                    let residual = cmp_parts(f64_parts128(a), mul_parts(rne, rne));
                    let tie = residual != Equal && {
                        let m = midpoint_parts_f64(rne, residual);
                        cmp_parts(
                            f64_parts128(a),
                            Parts {
                                neg: false,
                                mant: m.mant * m.mant,
                                exp: m.exp * 2,
                            },
                        ) == Equal
                    };
                    (
                        adjust_round_f64(rne, residual, tie, rm),
                        residual != Equal,
                        false,
                    )
                } else {
                    (rne, false, false)
                }
            }
            FpOp::Fma => {
                let rne = canon_f64(a.mul_add(b, c));
                let finite = a.is_finite() && b.is_finite() && c.is_finite();
                if finite && rm != 0 {
                    // Exact residual by arbitrary-precision
                    // parts: a*b + c against the RNE result /
                    // its midpoint / the overflow threshold.
                    let prod = mul_parts(a, b);
                    let cp = f64_parts128(c);
                    if rne.is_infinite() {
                        let residual = if rne > 0.0 { Less } else { Greater };
                        let thr = overflow_threshold_parts(rne < 0.0);
                        let cmp = cmp_parts_sum(&[
                            prod,
                            cp,
                            Parts {
                                neg: !thr.neg,
                                ..thr
                            },
                        ]);
                        let overflow = if rne > 0.0 {
                            cmp != Less
                        } else {
                            cmp != Greater
                        };
                        (adjust_round_f64(rne, residual, false, rm), true, overflow)
                    } else {
                        let rp = f64_parts128(rne);
                        let residual = cmp_parts_sum(&[prod, cp, Parts { neg: !rp.neg, ..rp }]);
                        let tie = residual != Equal && {
                            let m = midpoint_parts_f64(rne, residual);
                            cmp_parts_sum(&[prod, cp, Parts { neg: !m.neg, ..m }]) == Equal
                        };
                        (
                            adjust_round_f64(rne, residual, tie, rm),
                            residual != Equal,
                            false,
                        )
                    }
                } else {
                    // TwoProd/TwoSum pair inexactness (see the
                    // f64 notes in ROUNDLOG).
                    let (p, e) = two_prod(a, b);
                    let (hi, e2) = two_sum(p, c);
                    let inexact = finite && (hi != rne || (e + e2) != 0.0);
                    (rne, inexact, false)
                }
            }
        };
        let invalid = any_snan || (result.is_nan() && !any_nan);
        flags |= Self::fp64_flags(result, inexact, overflow, invalid);
        (result, flags)
    }

    /// Neighbour of an f16 bit pattern toward +infinity
    /// (`up`) or -infinity, in sign-magnitude order. Infinity
    /// steps back to MAX; zero steps to the smallest subnormal
    /// of the appropriate sign.
    fn f16_step(bits: u16, up: bool) -> u16 {
        match (bits, up) {
            (0x0000 | 0x8000, true) => 0x0001,
            (0x0000 | 0x8000, false) => 0x8001,
            _ if bits & 0x8000 != 0 => {
                if up {
                    bits - 1
                } else {
                    bits + 1
                }
            }
            _ => {
                if up {
                    bits + 1
                } else {
                    bits - 1
                }
            }
        }
    }

    /// f16 twin of `adjust_round_f32`, on bit patterns.
    fn adjust_round_f16(bits: u16, residual: std::cmp::Ordering, tie: bool, rm: u32) -> u16 {
        use std::cmp::Ordering::*;
        if residual == Equal {
            return bits;
        }
        let value = f16_to_f32(bits);
        match rm {
            1 => {
                if (value > 0.0 && residual == Less) || (value < 0.0 && residual == Greater) {
                    Self::f16_step(bits, value < 0.0)
                } else {
                    bits
                }
            }
            2 => {
                if residual == Less {
                    Self::f16_step(bits, false)
                } else {
                    bits
                }
            }
            3 => {
                if residual == Greater {
                    Self::f16_step(bits, true)
                } else {
                    bits
                }
            }
            4 => {
                let away = value == 0.0
                    || (value > 0.0 && residual == Greater)
                    || (value < 0.0 && residual == Less);
                if tie && away {
                    Self::f16_step(bits, residual == Greater)
                } else {
                    bits
                }
            }
            _ => bits,
        }
    }

    /// Midpoint between an f16 value and its neighbour in the
    /// `residual` direction, as an exact f64 (an infinite
    /// neighbour's midpoint is 65520, MAX + half an ulp).
    fn midpoint_f16(bits: u16, residual: std::cmp::Ordering) -> f64 {
        use std::cmp::Ordering::*;
        let neighbour = Self::f16_step(bits, residual == Greater);
        let v = f16_to_f32(bits) as f64;
        let n = f16_to_f32(neighbour) as f64;
        if n.is_finite() {
            (v + n) / 2.0
        } else if v > 0.0 {
            65520.0
        } else {
            -65520.0
        }
    }

    /// One f16 arithmetic element under `rm`: (bits, fflags).
    /// Vector FP SEW=16 (there is no scalar f16 arithmetic).
    /// Operands are exact in f64; add/sub/mul exact values fit
    /// f64, div/sqrt residuals use exact f64 products, and FMA
    /// uses arbitrary-precision parts sums with a midpoint
    /// correction for the f64 candidate's double rounding.
    fn arith_f16(op: FpOp, a: u16, b: u16, c: u16, rm: u32) -> (u16, u64) {
        use std::cmp::Ordering::*;
        let is_nan = |x: u16| x & 0x7c00 == 0x7c00 && x & 0x03ff != 0;
        let any_nan = is_nan(a) || is_nan(b) || (op == FpOp::Fma && is_nan(c));
        let any_snan = f16_is_signaling_nan(a)
            || (op != FpOp::Sqrt && f16_is_signaling_nan(b))
            || (op == FpOp::Fma && f16_is_signaling_nan(c));
        let av = f16_to_f32(a) as f64;
        let bv = f16_to_f32(b) as f64;
        let cv = f16_to_f32(c) as f64;
        let mut flags = 0u64;
        if op == FpOp::Div && bv == 0.0 && av.is_finite() && av != 0.0 {
            flags |= FF_DZ;
        }
        // Candidate RNE result from the f64 computation.
        let approx = match op {
            FpOp::Add => av + bv,
            FpOp::Sub => av - bv,
            FpOp::Mul => av * bv,
            FpOp::Div => av / bv,
            FpOp::Sqrt => av.sqrt(),
            FpOp::Fma => av.mul_add(bv, cv),
        };
        if approx.is_nan() {
            if any_snan || !any_nan {
                flags |= FF_NV;
            }
            return (F16_QNAN_BITS, flags);
        }
        let mut cand = Self::f16_convert_f64(approx, 0).0;
        let finite = av.is_finite()
            && (op == FpOp::Sqrt || bv.is_finite())
            && (op != FpOp::Fma || cv.is_finite());
        if !finite {
            // Infinite operand: result is exact (inf or a finite
            // exact value like inf * 0 handled as NaN above).
            if any_snan {
                flags |= FF_NV;
            }
            return (cand, flags);
        }
        // Exact residual / tie / overflow per operation.
        let cand_val = f16_to_f32(cand) as f64;
        let (mut residual, mut tie, overflow) = match op {
            FpOp::Add | FpOp::Sub | FpOp::Mul => {
                // `approx` is the exact value in f64.
                let residual = approx.partial_cmp(&cand_val).unwrap_or(Equal);
                let tie = residual != Equal && approx == Self::midpoint_f16(cand, residual);
                (residual, tie, approx.abs() >= 65536.0)
            }
            FpOp::Div => {
                if bv == 0.0 || av == 0.0 {
                    (Equal, false, false)
                } else {
                    let cmp = av.partial_cmp(&(cand_val * bv)).unwrap_or(Equal);
                    let residual = if bv < 0.0 { cmp.reverse() } else { cmp };
                    let tie = residual != Equal && Self::midpoint_f16(cand, residual) * bv == av;
                    (residual, tie, av.abs() >= 65536.0 * bv.abs())
                }
            }
            FpOp::Sqrt => {
                if av <= 0.0 {
                    (Equal, false, false)
                } else {
                    let residual = av.partial_cmp(&(cand_val * cand_val)).unwrap_or(Equal);
                    let tie = residual != Equal && {
                        let m = Self::midpoint_f16(cand, residual);
                        m * m == av
                    };
                    (residual, tie, false)
                }
            }
            FpOp::Fma => {
                let prod = mul_parts(av, bv);
                let cp = f64_parts128(cv);
                let cand_parts = f64_parts128(cand_val);
                let residual = cmp_parts_sum(&[
                    prod,
                    cp,
                    Parts {
                        neg: !cand_parts.neg,
                        ..cand_parts
                    },
                ]);
                let tie = residual != Equal && {
                    let m = f64_parts128(Self::midpoint_f16(cand, residual));
                    cmp_parts_sum(&[prod, cp, Parts { neg: !m.neg, ..m }]) == Equal
                };
                let thr = Parts {
                    neg: cand_val < 0.0,
                    mant: 1,
                    exp: 16,
                };
                let cmp = cmp_parts_sum(&[
                    prod,
                    cp,
                    Parts {
                        neg: !thr.neg,
                        ..thr
                    },
                ]);
                let overflow = if cand_val < 0.0 {
                    cmp != Greater
                } else {
                    cmp != Less
                };
                (residual, tie, overflow)
            }
        };
        // Candidate correction: the f64 approximation can put
        // the candidate one ulp on the wrong side of the exact
        // midpoint (div/sqrt/FMA double rounding). If the exact
        // value lies beyond the midpoint in the residual
        // direction, the true RNE result is the neighbour.
        if residual != Equal && !tie && cand & 0x7c00 != 0x7c00 {
            let beyond = match op {
                FpOp::Div => {
                    bv != 0.0 && {
                        let m = Self::midpoint_f16(cand, residual);
                        let cmp = av.partial_cmp(&(m * bv)).unwrap_or(Equal);
                        let cmp = if bv < 0.0 { cmp.reverse() } else { cmp };
                        cmp == residual
                    }
                }
                FpOp::Sqrt => {
                    let m = Self::midpoint_f16(cand, residual);
                    av.partial_cmp(&(m * m)).unwrap_or(Equal) == residual
                }
                FpOp::Fma => {
                    let m = f64_parts128(Self::midpoint_f16(cand, residual));
                    cmp_parts_sum(&[
                        mul_parts(av, bv),
                        f64_parts128(cv),
                        Parts { neg: !m.neg, ..m },
                    ]) == residual
                }
                _ => false,
            };
            if beyond {
                cand = Self::f16_step(cand, residual == Greater);
                residual = residual.reverse();
                tie = false;
            }
        }
        let bits = Self::adjust_round_f16(cand, residual, tie, rm);
        let inexact = residual != Equal;
        if any_snan {
            flags |= FF_NV;
        }
        if inexact {
            flags |= FF_NX;
            let result = f16_to_f32(bits);
            if result.is_infinite() || overflow {
                flags |= FF_OF;
            } else if result == 0.0 || result.abs() < f32::from_bits(0x3880_0000) {
                flags |= FF_UF;
            }
        }
        (bits, flags)
    }

    /// Read an FP element as f64 (converting f16/f32 up). Half
    /// values go through the repo's bit-level `f16_to_f32`
    /// helper — this toolchain still gates the `f16` type.
    fn v_float_of(&self, bits: u64, sew: u64) -> f64 {
        match sew {
            16 => f16_to_f32(bits as u16) as f64,
            32 => f32::from_bits(bits as u32) as f64,
            _ => f64::from_bits(bits),
        }
    }

    /// Write an f64 value back as an FP element of width `sew`,
    /// canonicalizing NaNs (like the scalar FP code). Half
    /// values go through `f16_convert_f32` (round-to-nearest).
    fn v_float_bits(&self, v: f64, sew: u64) -> u64 {
        if v.is_nan() {
            return match sew {
                16 => 0x7e00,
                32 => 0x7fc0_0000,
                _ => 0x7ff8_0000_0000_0000,
            };
        }
        match sew {
            16 => Self::f16_convert_f32(v as f32, 0).0 as u64,
            32 => (v as f32).to_bits() as u64,
            _ => v.to_bits(),
        }
    }

    /// True for a signaling NaN in the given format.
    fn v_is_signaling_nan(bits: u64, sew: u64) -> bool {
        match sew {
            16 => f16_is_signaling_nan(bits as u16),
            32 => {
                let b = bits as u32;
                b & 0x7f80_0000 == 0x7f80_0000 && b & 0x007f_ffff != 0 && b & 0x0040_0000 == 0
            }
            _ => {
                bits & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000
                    && bits & 0x000f_ffff_ffff_ffff != 0
                    && bits & 0x0008_0000_0000_0000 == 0
            }
        }
    }

    /// Convert a float to an integer of `bits` width, per the
    /// spec's saturation rules. Returns (value, invalid,
    /// inexact): invalid means out of range / NaN / infinite
    /// (the caller sets NV, and NX is not set alongside it);
    /// inexact means rounding changed the value (NX).
    fn v_float_to_int(&self, v: f64, bits: u32, signed: bool, rm: u32) -> (u64, bool, bool) {
        let r = round_to_integral_f64(v, self.effective_rm(rm));
        if v.is_nan() {
            // NaN converts to the most negative signed value,
            // or the maximum unsigned value.
            return if signed {
                (1u64 << (bits - 1), true, false)
            } else if bits == 64 {
                (u64::MAX, true, false)
            } else {
                ((1u64 << bits) - 1, true, false)
            };
        }
        let inexact = r != v;
        if signed {
            if r >= 2f64.powi(bits as i32 - 1) {
                ((1u64 << (bits - 1)) - 1, true, false)
            } else if r < -2f64.powi(bits as i32 - 1) {
                (1u64 << (bits - 1), true, false)
            } else {
                (
                    (r as i64 as u64) & ((1u128 << bits) - 1) as u64,
                    false,
                    inexact,
                )
            }
        } else if r < 0.0 {
            (0, true, false)
        } else if r >= 2f64.powi(bits as i32) {
            (
                if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                },
                true,
                false,
            )
        } else {
            (r as u64, false, inexact)
        }
    }

    /// Reciprocal / reciprocal-square-root estimate: the exact
    /// reciprocal in f64, with the significand truncated to 7
    /// bits (RVV 1.0 §11.12). Special cases are handled by the
    /// caller.
    fn v_recip_estimate(v: f64, rsqrt: bool) -> f64 {
        let r = if rsqrt { 1.0 / v.sqrt() } else { 1.0 / v };
        if !r.is_finite() || r == 0.0 {
            return r;
        }
        let bits = r.to_bits();
        let exp = (bits >> 52) & 0x7ff;
        if exp == 0 {
            return r;
        }
        let mant = bits & 0x000f_ffff_ffff_ffff;
        let trunc = mant & !((1u64 << 45) - 1);
        f64::from_bits((bits & 0x8000_0000_0000_0000) | (exp << 52) | trunc)
    }

    /// FP vector ops (funct3 1 = FV, 5 = FX).
    #[allow(clippy::too_many_arguments)]
    fn execute_vop_fp(
        &mut self,
        funct6: u32,
        funct3: u32,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        // FP vector ops need SEW 16/32/64.
        if !matches!(sew, 16 | 32 | 64) {
            return Err(self.illegal(raw));
        }
        let sew_bytes = sew / 8;
        let mask = if sew == 64 {
            u64::MAX
        } else {
            (1u64 << sew) - 1
        };
        // vfmv.v.f (funct3 5, funct6 010111, vm == 1) moves a
        // scalar float into every element; vfmerge.vfm (same
        // funct6/funct3, vm == 0) selects per element from v0.
        if funct3 == 5 && funct6 == 0b010111 {
            self.check_fs(raw)?;
            let scalar_bits = match sew {
                16 => self.f16_of(vs1) as u64,
                32 => self.f32_of(vs1).to_bits() as u64,
                _ => self.f64_of(vs1).to_bits(),
            };
            if vm {
                let results = vec![scalar_bits & mask; vl.max(1) as usize];
                self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
            } else {
                // v0 is the select operand, not a predication
                // mask: every element is written.
                let mut results = vec![0u64; vl.max(1) as usize];
                for (i, r) in results.iter_mut().enumerate().take(vl as usize) {
                    *r = if self.vec.mask_bit(i as u64) {
                        scalar_bits & mask
                    } else {
                        self.vec.elem(vs2, sew_bytes, i as u64) & mask
                    };
                }
                self.v_write_elems(vd, sew_bytes, &results, true, vstart, vl);
            }
            return Ok(());
        }
        // vfmv.f.s (funct3 1, funct6 010000, vs1 == 0):
        // f[rd] = vs2[0].
        if funct3 == 1 && funct6 == 0b010000 {
            if vs1 != 0 {
                return Err(self.illegal(raw));
            }
            self.check_fs(raw)?;
            match sew {
                16 => self.set_f16(vd, self.vec.elem(vs2, sew_bytes, 0) as u16),
                32 => self.set_f32(vd, f32::from_bits(self.vec.elem(vs2, sew_bytes, 0) as u32)),
                _ => self.set_f64(vd, f64::from_bits(self.vec.elem(vs2, sew_bytes, 0))),
            }
            self.vec.vstart = 0;
            return Ok(());
        }
        // vfmv.s.f (funct3 5, funct6 010000): vd[0] = f[vs1];
        // the rest of vd is undisturbed.
        if funct3 == 5 && funct6 == 0b010000 {
            self.check_fs(raw)?;
            let bits = match sew {
                16 => self.f16_of(vs1) as u64,
                32 => self.f32_of(vs1).to_bits() as u64,
                _ => self.f64_of(vs1).to_bits(),
            };
            self.vec.set_elem(vd, sew_bytes, 0, bits & mask);
            self.vec.vstart = 0;
            return Ok(());
        }
        // vfcvt (funct6 010010) and the FP unary ops (010011)
        // are handled separately.
        if funct6 == 0b010010 {
            return self.v_fcvt(funct3, vm, vd, vs1, vs2, sew, vl, vstart, raw);
        }
        if funct6 == 0b010011 {
            return self.v_fp_unary(funct3, vm, vd, vs1, vs2, sew, vl, vstart, raw);
        }
        // FP reductions (funct3 1): vfredusum / vfredosum /
        // vfredmin / vfredmax, and the widening ones.
        if funct3 == 1
            && matches!(
                funct6,
                0b000001 | 0b000011 | 0b000101 | 0b000111 | 0b110001 | 0b110011
            )
        {
            return self.v_fred(funct6, vm, vd, vs1, vs2, sew, vl, vstart, raw);
        }
        // Widening FP add/sub, multiply, and
        // multiply-accumulate (vfwadd/vfwsub/vfwadd.wv/vfwsub.wv,
        // vfwmul, vfwmacc/vfwnmacc/vfwmsac/vfwnmsac).
        if matches!(
            funct6,
            0b110000
                | 0b110010
                | 0b110100
                | 0b110110
                | 0b111000
                | 0b111100
                | 0b111101
                | 0b111110
                | 0b111111
        ) {
            return self.v_fwop(funct6, funct3, vm, vd, vs1, vs2, sew, vl, vstart, raw);
        }
        // Binary FP ops. Sources: vs2 elements, and vs1
        // elements (FV) or the scalar float in f[vs1] (FX).
        let a: Vec<u64> = (0..vl.max(1))
            .map(|i| self.vec.elem(vs2, sew_bytes, i) & mask)
            .collect();
        let b_scalar_bits: u64 = if funct3 == 5 {
            match sew {
                16 => self.f16_of(vs1) as u64,
                32 => self.f32_of(vs1).to_bits() as u64,
                _ => self.f64_of(vs1).to_bits(),
            }
        } else {
            0
        };
        let b: Vec<u64> = if funct3 == 5 {
            vec![b_scalar_bits & mask; vl.max(1) as usize]
        } else {
            (0..vl.max(1))
                .map(|i| self.vec.elem(vs1, sew_bytes, i) & mask)
                .collect()
        };
        let d: Vec<u64> = (0..vl.max(1))
            .map(|i| self.vec.elem(vd, sew_bytes, i) & mask)
            .collect();
        let is_compare = matches!(funct6, 0b011000 | 0b011001 | 0b011011 | 0b011100);
        let mut results = vec![0u64; vl.max(1) as usize];
        let mut mask_bits = vec![false; vl.max(1) as usize];
        // Vector FP arithmetic rounds per frm and accumulates
        // fflags across elements, exactly like scalar FP.
        // (Compares/min/max/sgnj do not round: no frm check.)
        if matches!(
            funct6,
            0b000000 | 0b000010 | 0b100000 | 0b100100 | 0b101000..=0b101111
        ) {
            self.check_dyn_rm(7, raw)?;
        }
        let rm = self.effective_rm(7);
        let mut flags = 0u64;
        for i in 0..vl as usize {
            // Inactive (masked-off or before vstart) elements do
            // not accumulate fflags.
            let active = (i as u64) >= vstart && self.v_active(vm, i as u64);
            let av = self.v_float_of(a[i], sew);
            let bv = self.v_float_of(b[i], sew);
            if is_compare {
                // vmfeq/vmfne are quiet (NV only on a signaling
                // NaN); vmfle/vmflt are signaling (NV on any NaN).
                let (res, signaling) = match funct6 {
                    0b011000 => (av == bv, false),
                    0b011001 => (av <= bv, true),
                    0b011011 => (av < bv, true),
                    _ => (av != bv, false),
                };
                let any_nan = av.is_nan() || bv.is_nan();
                let any_snan =
                    Self::v_is_signaling_nan(a[i], sew) || Self::v_is_signaling_nan(b[i], sew);
                if active && ((signaling && any_nan) || any_snan) {
                    flags |= FF_NV;
                }
                mask_bits[i] = res;
                continue;
            }
            // Fused multiply-add operand mapping (a = vs2,
            // b = vs1, d = vd): vfmadd b*d+a, vfnmadd -(b*d)+a,
            // vfmsub b*d-a, vfnmsub -(b*d)-a, vfmacc b*a+d,
            // vfnmacc -(b*a)+d, vfmsac b*a-d, vfnmsac -(b*a)-d.
            // Signs are applied to the product's first factor and
            // the addend, in bit space so NaN payloads/signs of
            // the other operands are untouched.
            let neg = |bits: u64| bits ^ (1u64 << (sew - 1));
            let (op, x, y, z) = match funct6 {
                0b000000 => (FpOp::Add, a[i], b[i], 0),
                0b000010 => (FpOp::Sub, a[i], b[i], 0),
                0b100100 => (FpOp::Mul, a[i], b[i], 0),
                0b100000 => (FpOp::Div, a[i], b[i], 0),
                0b101000 => (FpOp::Fma, b[i], d[i], a[i]),
                0b101001 => (FpOp::Fma, neg(b[i]), d[i], a[i]),
                0b101010 => (FpOp::Fma, b[i], d[i], neg(a[i])),
                0b101011 => (FpOp::Fma, neg(b[i]), d[i], neg(a[i])),
                0b101100 => (FpOp::Fma, b[i], a[i], d[i]),
                0b101101 => (FpOp::Fma, neg(b[i]), a[i], d[i]),
                0b101110 => (FpOp::Fma, b[i], a[i], neg(d[i])),
                0b101111 => (FpOp::Fma, neg(b[i]), a[i], neg(d[i])),
                0b000100 | 0b000110 => {
                    // vfmin/vfmax: no rounding; NV on a signaling
                    // NaN, the non-NaN operand wins, both NaN
                    // gives the canonical NaN, signed zeros per
                    // spec (fmin_f64/fmax_f64 on exact values).
                    if active
                        && (Self::v_is_signaling_nan(a[i], sew)
                            || Self::v_is_signaling_nan(b[i], sew))
                    {
                        flags |= FF_NV;
                    }
                    let r = if funct6 == 0b000100 {
                        fmin_f64(av, bv)
                    } else {
                        fmax_f64(av, bv)
                    };
                    results[i] = self.v_float_bits(r, sew);
                    continue;
                }
                0b001000..=0b001010 => {
                    // vfsgnj/vfsgnjn/vfsgnjx: pure bit ops, no flags.
                    let sign_bit = 1u64 << (sew - 1);
                    let sign = match funct6 {
                        0b001000 => b[i] & sign_bit,
                        0b001001 => !b[i] & sign_bit,
                        _ => (a[i] ^ b[i]) & sign_bit,
                    };
                    results[i] = sign | (a[i] & !sign_bit);
                    continue;
                }
                _ => return Err(self.illegal(raw)),
            };
            let (bits, f) = match sew {
                16 => {
                    let (bits, f) = Self::arith_f16(op, x as u16, y as u16, z as u16, rm);
                    (bits as u64, f)
                }
                32 => {
                    let (r, f) = Self::arith_f32(
                        op,
                        f32::from_bits(x as u32),
                        f32::from_bits(y as u32),
                        f32::from_bits(z as u32),
                        rm,
                    );
                    (r.to_bits() as u64, f)
                }
                _ => {
                    let (r, f) = Self::arith_f64(
                        op,
                        f64::from_bits(x),
                        f64::from_bits(y),
                        f64::from_bits(z),
                        rm,
                    );
                    (r.to_bits(), f)
                }
            };
            results[i] = bits & mask;
            if active {
                flags |= f;
            }
        }
        self.set_fflags(flags);
        if is_compare {
            self.v_write_mask(vd, &mask_bits, vm, vstart, vl);
        } else {
            self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
        }
        Ok(())
    }

    /// FP conversions (funct6 010010): vfcvt / vfwcvt / vfncvt.
    /// `vs1` selects the conversion (assembler-verified).
    #[allow(clippy::too_many_arguments)]
    fn v_fcvt(
        &mut self,
        funct3: u32,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        if funct3 != 1 {
            return Err(self.illegal(raw));
        }
        // (source width in bits, dest width in bits, kind)
        // kind: 0 = f->x, 1 = x->f, 2 = f->f.
        let (src_bits, dst_bits, kind, signed, rm) = match vs1 {
            0 => (sew, sew, 0, false, 7),
            1 => (sew, sew, 0, true, 7),
            2 => (sew, sew, 1, false, 7),
            3 => (sew, sew, 1, true, 7),
            6 => (sew, sew, 0, false, 1),
            7 => (sew, sew, 0, true, 1),
            8 => (sew, sew * 2, 0, false, 7),
            9 => (sew, sew * 2, 0, true, 7),
            10 => (sew, sew * 2, 1, false, 7),
            11 => (sew, sew * 2, 1, true, 7),
            12 => (sew, sew * 2, 2, false, 7),
            16 => (sew * 2, sew, 0, false, 7),
            17 => (sew * 2, sew, 0, true, 7),
            18 => (sew * 2, sew, 1, false, 7),
            19 => (sew * 2, sew, 1, true, 7),
            20 => (sew * 2, sew, 2, false, 7),
            21 => (sew * 2, sew, 2, false, 4), // rod: round to odd
            _ => return Err(self.illegal(raw)),
        };
        if src_bits > 64 || dst_bits > 64 || src_bits < 16 || dst_bits < 16 {
            return Err(self.illegal(raw));
        }
        if kind != 2 && !matches!(src_bits, 16 | 32 | 64) {
            return Err(self.illegal(raw));
        }
        let src_bytes = src_bits / 8;
        let dst_bytes = dst_bits / 8;
        let dst_mask = if dst_bits == 64 {
            u64::MAX
        } else {
            (1u64 << dst_bits) - 1
        };
        let mut results = vec![0u64; vl.max(1) as usize];
        let mut flags = 0u64;
        // Float conversions round per frm (the rtz forms pass
        // rm=1; rod passes rm=4 as a marker, handled below).
        if !matches!(vs1, 6 | 7 | 21) {
            self.check_dyn_rm(7, raw)?;
        }
        let frm = self.effective_rm(7);
        for (i, r) in results.iter_mut().enumerate().take(vl as usize) {
            let active = (i as u64) >= vstart && self.v_active(vm, i as u64);
            let src = self.vec.elem(vs2, src_bytes, i as u64);
            let (value, f) = match kind {
                0 => {
                    let f = self.v_float_of(src, src_bits);
                    let (v, inv, inexact) = self.v_float_to_int(f, dst_bits as u32, signed, rm);
                    let mut f = 0u64;
                    if inv {
                        f |= FF_NV;
                    } else if inexact {
                        f |= FF_NX;
                    }
                    (v & dst_mask, f)
                }
                1 => {
                    // Integer to float, exact parts so 64-bit
                    // sources do not double-round through f64.
                    let parts = if signed {
                        let v = crate::decode::sext(src, src_bits as u32) as i64;
                        Parts {
                            neg: v < 0,
                            mant: v.unsigned_abs() as u128,
                            exp: 0,
                        }
                    } else {
                        Parts {
                            neg: false,
                            mant: src as u128,
                            exp: 0,
                        }
                    };
                    match dst_bits {
                        16 => {
                            let (bits, f) = Self::f16_convert_parts(parts, frm);
                            (bits as u64, f)
                        }
                        32 => {
                            let (v, inexact) = fcvt_f32_from_int_parts(parts, frm);
                            (v.to_bits() as u64, if inexact { FF_NX } else { 0 })
                        }
                        _ => {
                            let rne = if signed {
                                crate::decode::sext(src, src_bits as u32) as i64 as f64
                            } else {
                                src as f64
                            };
                            let (v, inexact) = fcvt_f64_from_int_parts(parts, rne, frm);
                            (v.to_bits(), if inexact { FF_NX } else { 0 })
                        }
                    }
                }
                _ => {
                    let f = self.v_float_of(src, src_bits);
                    if f.is_nan() {
                        let f = if Self::v_is_signaling_nan(src, src_bits) {
                            FF_NV
                        } else {
                            0
                        };
                        (self.v_float_bits(f64::NAN, dst_bits) & dst_mask, f)
                    } else if vs1 == 21 {
                        // vfncvt.rod: round to odd. Truncate
                        // toward zero; if inexact, force the LSB
                        // to 1 (the odd neighbour bracketing the
                        // exact value). Overflow truncates to MAX
                        // (already odd) with OF+NX.
                        let (trunc, f) = match dst_bits {
                            16 => {
                                let (bits, f) = Self::f16_convert_f64(f, 1);
                                (bits as u64, f)
                            }
                            _ => {
                                let v = fcvt_f32_from_exact(f, 1);
                                let inexact = f.is_finite() && v as f64 != f;
                                let overflow = f.abs() >= 340282366920938463463374607431768211456.0;
                                (
                                    v.to_bits() as u64,
                                    Self::fp32_flags(v, inexact, overflow, false),
                                )
                            }
                        };
                        if f & FF_NX != 0 {
                            (trunc | 1, f)
                        } else {
                            (trunc, f)
                        }
                    } else if dst_bits > src_bits {
                        // Widening is exact.
                        (self.v_float_bits(f, dst_bits) & dst_mask, 0)
                    } else {
                        // Narrowing float-to-float per frm.
                        match dst_bits {
                            16 => {
                                let (bits, f) = Self::f16_convert_f64(f, frm);
                                (bits as u64, f)
                            }
                            _ => {
                                let v = fcvt_f32_from_exact(f, frm);
                                let inexact = f.is_finite() && v as f64 != f;
                                let overflow = f.abs() >= 340282366920938463463374607431768211456.0;
                                (
                                    v.to_bits() as u64,
                                    Self::fp32_flags(v, inexact, overflow, false),
                                )
                            }
                        }
                    }
                }
            };
            *r = value & dst_mask;
            if active {
                flags |= f;
            }
        }
        self.set_fflags(flags);
        if dst_bits == sew {
            self.v_write_elems(vd, dst_bytes, &results, vm, vstart, vl);
        } else {
            self.v_write_elems_wide(vd, dst_bytes, &results, vm, vstart, vl);
        }
        Ok(())
    }

    /// FP unary ops (funct6 010011): vfclass / vfsqrt /
    /// vfrsqrt7 / vfrec7, selected by `vs1`.
    #[allow(clippy::too_many_arguments)]
    fn v_fp_unary(
        &mut self,
        funct3: u32,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        if funct3 != 1 {
            return Err(self.illegal(raw));
        }
        if vs1 == 0 {
            // vfsqrt rounds per frm; vfclass and the estimates
            // do not.
            self.check_dyn_rm(7, raw)?;
        }
        let sew_bytes = sew / 8;
        let mask = if sew == 64 {
            u64::MAX
        } else {
            (1u64 << sew) - 1
        };
        let mut results = vec![0u64; vl.max(1) as usize];
        let mut invalid = false;
        let mut div_zero = false;
        let mut arith_flags = 0u64;
        for (i, r) in results.iter_mut().enumerate().take(vl as usize) {
            let active = (i as u64) >= vstart && self.v_active(vm, i as u64);
            let bits = self.vec.elem(vs2, sew_bytes, i as u64) & mask;
            let f = self.v_float_of(bits, sew);
            *r = match vs1 {
                16 => {
                    // vfclass: 10-bit class mask.
                    let c: u64 = if f.is_nan() {
                        if Self::v_is_signaling_nan(bits, sew) {
                            1 << 8
                        } else {
                            1 << 9
                        }
                    } else if f.is_infinite() {
                        if f < 0.0 {
                            1
                        } else {
                            1 << 7
                        }
                    } else if f == 0.0 {
                        if f.is_sign_negative() {
                            1 << 3
                        } else {
                            1 << 4
                        }
                    } else {
                        let min_normal = match sew {
                            16 => 6.104e-5f64,
                            32 => 1.17549435e-38f64,
                            _ => f64::MIN_POSITIVE,
                        };
                        let sub = f.abs() < min_normal;
                        match (f < 0.0, sub) {
                            (true, true) => 1 << 2,
                            (true, false) => 1 << 1,
                            (false, true) => 1 << 5,
                            (false, false) => 1 << 6,
                        }
                    };
                    c
                }
                0 => {
                    // vfsqrt: rounds per frm, accumulates fflags
                    // (NV on negative/sNaN, NX/UF when inexact).
                    let rm = self.effective_rm(7);
                    let (bits, f) = match sew {
                        16 => {
                            let (bits, f) = Self::arith_f16(FpOp::Sqrt, bits as u16, 0, 0, rm);
                            (bits as u64, f)
                        }
                        32 => {
                            let (v, f) = Self::arith_f32(
                                FpOp::Sqrt,
                                f32::from_bits(bits as u32),
                                0.0,
                                0.0,
                                rm,
                            );
                            (v.to_bits() as u64, f)
                        }
                        _ => {
                            let (v, f) =
                                Self::arith_f64(FpOp::Sqrt, f64::from_bits(bits), 0.0, 0.0, rm);
                            (v.to_bits(), f)
                        }
                    };
                    if active {
                        arith_flags |= f;
                    }
                    bits
                }
                4 => {
                    // vfrsqrt7: 1/sqrt(x); negative -> NaN+NV,
                    // 0 -> +inf+DZ, inf -> 0.
                    if f < 0.0 || Self::v_is_signaling_nan(bits, sew) {
                        if active {
                            invalid = true;
                        }
                        self.v_float_bits(f64::NAN, sew)
                    } else if f == 0.0 {
                        if active {
                            div_zero = true;
                        }
                        self.v_float_bits(f64::INFINITY, sew)
                    } else if f.is_infinite() {
                        self.v_float_bits(0.0, sew)
                    } else if f.is_nan() {
                        self.v_float_bits(f64::NAN, sew)
                    } else {
                        self.v_float_bits(Self::v_recip_estimate(f, true), sew)
                    }
                }
                5 => {
                    // vfrec7: 1/x; 0 -> inf+DZ, inf -> 0.
                    if Self::v_is_signaling_nan(bits, sew) {
                        if active {
                            invalid = true;
                        }
                        self.v_float_bits(f64::NAN, sew)
                    } else if f == 0.0 {
                        if active {
                            div_zero = true;
                        }
                        self.v_float_bits(
                            if f.is_sign_negative() {
                                f64::NEG_INFINITY
                            } else {
                                f64::INFINITY
                            },
                            sew,
                        )
                    } else if f.is_infinite() {
                        self.v_float_bits(if f.is_sign_negative() { -0.0 } else { 0.0 }, sew)
                    } else if f.is_nan() {
                        self.v_float_bits(f64::NAN, sew)
                    } else {
                        self.v_float_bits(Self::v_recip_estimate(f, false), sew)
                    }
                }
                _ => return Err(self.illegal(raw)),
            };
        }
        if invalid {
            self.set_fflags(FF_NV);
        }
        if div_zero {
            self.set_fflags(FF_DZ);
        }
        self.set_fflags(arith_flags);
        self.v_write_elems(vd, sew_bytes, &results, vm, vstart, vl);
        Ok(())
    }

    /// Widening FP add/sub and multiply-accumulate.
    #[allow(clippy::too_many_arguments)]
    fn v_fwop(
        &mut self,
        funct6: u32,
        funct3: u32,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        if sew == 64 {
            return Err(self.illegal(raw));
        }
        self.check_dyn_rm(7, raw)?;
        let sew_bytes = sew / 8;
        let wide_bytes = sew_bytes * 2;
        let wide_bits = sew * 2;
        let wide_mask = if wide_bits == 64 {
            u64::MAX
        } else {
            (1u64 << wide_bits) - 1
        };
        let a: Vec<u64> = (0..vl.max(1))
            .map(|i| self.vec.elem(vs2, sew_bytes, i))
            .collect();
        let b: Vec<u64> = if funct3 == 5 {
            let sb = match sew {
                16 => self.f16_of(vs1) as u64,
                32 => self.f32_of(vs1).to_bits() as u64,
                _ => self.f64_of(vs1).to_bits(),
            };
            vec![sb; vl.max(1) as usize]
        } else {
            (0..vl.max(1))
                .map(|i| self.vec.elem(vs1, sew_bytes, i))
                .collect()
        };
        let mut results = vec![0u64; vl.max(1) as usize];
        let mut flags = 0u64;
        let rm = self.effective_rm(7);
        for i in 0..vl as usize {
            // Inactive (masked-off or before vstart) elements do
            // not accumulate fflags.
            let active = (i as u64) >= vstart && self.v_active(vm, i as u64);
            let av = self.v_float_of(a[i], sew);
            let bv = self.v_float_of(b[i], sew);
            // Widening arithmetic at the wide width, rounding
            // per frm. Narrow operands are exact in the wide
            // format; sNaN detection must use the source bits
            // (widening through f64 canonicalizes them).
            let mut snan =
                Self::v_is_signaling_nan(a[i], sew) || Self::v_is_signaling_nan(b[i], sew);
            let (op, x, y, z) = match funct6 {
                0b110000 => (FpOp::Add, av, bv, 0.0),
                0b110010 => (FpOp::Sub, av, bv, 0.0),
                0b110100 | 0b110110 => {
                    // vfwadd.wv / vfwsub.wv: vs2 is already wide.
                    let aw_bits = self.vec.elem(vs2, wide_bytes, i as u64);
                    snan = Self::v_is_signaling_nan(aw_bits, wide_bits)
                        || Self::v_is_signaling_nan(b[i], sew);
                    let aw = self.v_float_of(aw_bits, wide_bits);
                    if funct6 == 0b110100 {
                        (FpOp::Add, aw, bv, 0.0)
                    } else {
                        (FpOp::Sub, aw, bv, 0.0)
                    }
                }
                0b111000 => (FpOp::Mul, av, bv, 0.0),
                0b111100..=0b111111 => {
                    // vfwmacc: a*b + vd; vfwnmacc: -(a*b) + vd;
                    // vfwmsac: a*b - vd; vfwnmsac: -(a*b) - vd.
                    let dw_bits = self.vec.elem(vd, wide_bytes, i as u64);
                    snan |= Self::v_is_signaling_nan(dw_bits, wide_bits);
                    let dw = self.v_float_of(dw_bits, wide_bits);
                    match funct6 {
                        0b111100 => (FpOp::Fma, av, bv, dw),
                        0b111101 => (FpOp::Fma, -av, bv, dw),
                        0b111110 => (FpOp::Fma, av, bv, -dw),
                        _ => (FpOp::Fma, -av, bv, -dw),
                    }
                }
                _ => return Err(self.illegal(raw)),
            };
            let (bits, mut f) = if wide_bits == 32 {
                let (r, f) = Self::arith_f32(op, x as f32, y as f32, z as f32, rm);
                (r.to_bits() as u64, f)
            } else {
                let (r, f) = Self::arith_f64(op, x, y, z, rm);
                (r.to_bits(), f)
            };
            if snan {
                f |= FF_NV;
            }
            results[i] = bits & wide_mask;
            if active {
                flags |= f;
            }
        }
        self.set_fflags(flags);
        self.v_write_elems_wide(vd, wide_bytes, &results, vm, vstart, vl);
        Ok(())
    }

    /// FP reductions (funct3 1): vfredusum / vfredosum /
    /// vfredmin / vfredmax (funct6 000001/000011/000101/
    /// 000111) and vfwredusum / vfwredosum (110001/110011).
    #[allow(clippy::too_many_arguments)]
    fn v_fred(
        &mut self,
        funct6: u32,
        vm: bool,
        vd: usize,
        vs1: usize,
        vs2: usize,
        sew: u64,
        vl: u64,
        vstart: u64,
        raw: u32,
    ) -> Result<(), Trap> {
        let sew_bytes = sew / 8;
        let wide = matches!(funct6, 0b110001 | 0b110011);
        if wide && sew == 64 {
            return Err(self.illegal(raw));
        }
        let (dst_bytes, dst_bits) = if wide {
            (sew_bytes * 2, sew * 2)
        } else {
            (sew_bytes, sew)
        };
        let dst_mask = if dst_bits == 64 {
            u64::MAX
        } else {
            (1u64 << dst_bits) - 1
        };
        if !matches!(funct6, 0b000101 | 0b000111) {
            self.check_dyn_rm(7, raw)?;
        }
        // Accumulate in destination-width bits, rounding per
        // frm at each step and accumulating fflags (the
        // unordered sum is done sequentially, which the spec
        // permits as one of the allowed orders).
        let rm = self.effective_rm(7);
        let mut flags = 0u64;
        let mut acc_bits = self.vec.elem(vs1, dst_bytes, 0) & dst_mask;
        for i in vstart..vl {
            if !self.v_active(vm, i) {
                continue;
            }
            let e_bits = self.vec.elem(vs2, sew_bytes, i) & ((1u128 << sew) - 1) as u64;
            if matches!(funct6, 0b000101 | 0b000111) {
                // vfredmin / vfredmax: NV on a signaling NaN.
                if Self::v_is_signaling_nan(acc_bits, dst_bits)
                    || Self::v_is_signaling_nan(e_bits, sew)
                {
                    flags |= FF_NV;
                }
                let acc = self.v_float_of(acc_bits, dst_bits);
                let e = self.v_float_of(e_bits, sew);
                let r = if funct6 == 0b000101 {
                    fmin_f64(acc, e)
                } else {
                    fmax_f64(acc, e)
                };
                acc_bits = self.v_float_bits(r, dst_bits) & dst_mask;
                continue;
            }
            let snan = Self::v_is_signaling_nan(acc_bits, dst_bits)
                || Self::v_is_signaling_nan(e_bits, sew);
            let (bits, mut f) = match dst_bits {
                16 => {
                    let (bits, f) =
                        Self::arith_f16(FpOp::Add, acc_bits as u16, e_bits as u16, 0, rm);
                    (bits as u64, f)
                }
                32 => {
                    let acc = f32::from_bits(acc_bits as u32);
                    let e = self.v_float_of(e_bits, sew) as f32;
                    let (r, f) = Self::arith_f32(FpOp::Add, acc, e, 0.0, rm);
                    (r.to_bits() as u64, f)
                }
                _ => {
                    let acc = f64::from_bits(acc_bits);
                    let e = self.v_float_of(e_bits, sew);
                    let (r, f) = Self::arith_f64(FpOp::Add, acc, e, 0.0, rm);
                    (r.to_bits(), f)
                }
            };
            if snan {
                f |= FF_NV;
            }
            flags |= f;
            acc_bits = bits & dst_mask;
        }
        self.set_fflags(flags);
        self.vec.set_elem(vd, dst_bytes, 0, acc_bits);
        self.vec.vstart = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{
        CSR_FCSR, CSR_FRM, CSR_HEDELEG, CSR_HGATP, CSR_HIDELEG, CSR_HSTATUS, CSR_HTVAL, CSR_MCAUSE,
        CSR_MEDELEG, CSR_MEPC, CSR_MIDELEG, CSR_MIE, CSR_MISA, CSR_MSTATUS, CSR_MTVAL, CSR_MTVEC,
        CSR_SATP, CSR_SCAUSE, CSR_SEPC, CSR_SSTATUS, CSR_STVAL, CSR_STVEC, CSR_VSATP, CSR_VSCAUSE,
        CSR_VSEPC, CSR_VSSTATUS, CSR_VSTIMECMP, CSR_VSTVAL, CSR_VSTVEC, HSTATUS_GVA, HSTATUS_HU,
        HSTATUS_SPV, HSTATUS_SPVP, MIP_STIP, MIP_VSTIP, MSTATUS_FS_DIRTY, MSTATUS_FS_MASK,
        MSTATUS_MIE, MSTATUS_MPIE, MSTATUS_MPP_MASK, MSTATUS_MPP_SHIFT, MSTATUS_MPRV, MSTATUS_MPV,
        MSTATUS_SIE, MSTATUS_SPIE, MSTATUS_SPP_SHIFT, MSTATUS_SUM, MSTATUS_TSR, MSTATUS_TVM,
        MSTATUS_VS_DIRTY, MSTATUS_VS_MASK,
    };
    use crate::mmu::{FlatMemory, Perms, Sv39Memory, Watchpoint, WatchpointHit, WatchpointKind};

    fn enc_i(imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
        (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    }

    fn enc_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    }

    fn enc_s(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
        let imm = (imm as u32) & 0xfff;
        ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((imm & 0x1f) << 7) | 0x23
    }

    fn enc_b(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
        let imm = imm as u32;
        (((imm >> 12) & 1) << 31)
            | (((imm >> 5) & 0x3f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (((imm >> 1) & 0xf) << 8)
            | (((imm >> 11) & 1) << 7)
            | 0x63
    }

    fn enc_j(imm: i32, rd: u32) -> u32 {
        let imm = imm as u32;
        (((imm >> 20) & 1) << 31)
            | (((imm >> 1) & 0x3ff) << 21)
            | (((imm >> 11) & 1) << 20)
            | (((imm >> 12) & 0xff) << 12)
            | (rd << 7)
            | 0x6f
    }

    fn enc_u(imm20: u32, rd: u32, opcode: u32) -> u32 {
        ((imm20 & 0xfffff) << 12) | (rd << 7) | opcode
    }

    /// A CPU with `code` loaded at 0x1000, pc = 0x1000, data pages RWX.
    fn cpu_with(code: &[u32]) -> Cpu<FlatMemory> {
        let mut mem = FlatMemory::new(0x1000, 0x10000);
        let mut bytes = Vec::new();
        for word in code {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        assert!(mem.write_bytes(0x1000, &bytes));
        let mut cpu = Cpu::new(mem);
        cpu.pc = 0x1000;
        // The harness enables FP (FS=Dirty): the FP execution
        // tests exercise FP, not FS gating — the reset value of
        // mstatus has FS=Off, and FP instructions trap when FS
        // is Off (see fs_off_traps_fp_instructions). A test that
        // wants FS off must clear it explicitly.
        cpu.csrs
            .write(CSR_MSTATUS, cpu.csrs.raw(CSR_MSTATUS) | MSTATUS_FS_DIRTY);
        cpu
    }

    /// A CPU with raw `bytes` loaded at 0x1000, pc = 0x1000.
    /// For mixed 16/32-bit (compressed) programs. FP is enabled
    /// (FS=Dirty), like `cpu_with` — see the note there.
    fn cpu_with_bytes(bytes: &[u8]) -> Cpu<FlatMemory> {
        let mut mem = FlatMemory::new(0x1000, 0x10000);
        assert!(mem.write_bytes(0x1000, bytes));
        let mut cpu = Cpu::new(mem);
        cpu.pc = 0x1000;
        cpu.csrs
            .write(CSR_MSTATUS, cpu.csrs.raw(CSR_MSTATUS) | MSTATUS_FS_DIRTY);
        cpu
    }

    /// Pack halfwords (16-bit instructions) into little-endian bytes.
    fn halves_to_bytes(halves: &[u16]) -> Vec<u8> {
        let mut v = Vec::new();
        for h in halves {
            v.extend_from_slice(&h.to_le_bytes());
        }
        v
    }

    /// Pack 32-bit words into little-endian bytes.
    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut v = Vec::new();
        for w in words {
            v.extend_from_slice(&w.to_le_bytes());
        }
        v
    }

    fn enc_amo(funct5: u32, aqrl: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32) -> u32 {
        (((funct5 << 2) | aqrl) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (rd << 7)
            | 0x2f
    }

    /// FP-OP (opcode 0x53): R-format with funct7 / funct3.
    fn enc_fp(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32) -> u32 {
        enc_r(funct7, rs2, rs1, funct3, rd, 0x53)
    }

    /// FMA.S (opcodes 0x43/0x47/0x4b/0x4f): rs3 in bits [31:27],
    /// rm in funct3.
    fn enc_fma(opcode: u32, rs3: u32, rs2: u32, rs1: u32, rm: u32, rd: u32) -> u32 {
        (rs3 << 27) | (rs2 << 20) | (rs1 << 15) | (rm << 12) | (rd << 7) | opcode
    }

    /// FLW (opcode 0x07, funct3 2).
    fn enc_flw(imm: i32, rs1: u32, rd: u32) -> u32 {
        enc_i(imm, rs1, 2, rd, 0x07)
    }

    /// FSW (opcode 0x27, funct3 2).
    fn enc_fsw(imm: i32, rs2: u32, rs1: u32) -> u32 {
        (enc_s(imm, rs2, rs1, 2) & !0x7f) | 0x27
    }

    /// FLD (opcode 0x07, funct3 3).
    fn enc_fld(imm: i32, rs1: u32, rd: u32) -> u32 {
        enc_i(imm, rs1, 3, rd, 0x07)
    }

    /// FSD (opcode 0x27, funct3 3).
    fn enc_fsd(imm: i32, rs2: u32, rs1: u32) -> u32 {
        (enc_s(imm, rs2, rs1, 3) & !0x7f) | 0x27
    }

    /// fflags (low 5 bits of fcsr) for assertions.
    fn fflags(cpu: &Cpu<FlatMemory>) -> u64 {
        cpu.fcsr() & 0x1f
    }

    // --- Compressed (RVC) encoders, used by the Round 3 tests. Each
    // takes the semantic values (register numbers, immediates) and
    // builds the halfword per the spec layouts. ---

    /// CI format (quadrant 1 for c.addi/c.addiw/c.li/c.lui, quadrant 2
    /// for c.slli/c.lwsp/c.ldsp use their own helpers below).
    /// `imm6` is the raw 6-bit field (sign bit at bit 5).
    fn c_ci(funct3: u16, rd: u16, imm6: u16, op: u16) -> u16 {
        ((funct3 & 7) << 13)
            | (((imm6 >> 5) & 1) << 12)
            | ((rd & 0x1f) << 7)
            | ((imm6 & 0x1f) << 2)
            | (op & 3)
    }

    /// CL format, LD/SD-style offsets (uimm[5:3]@[12:10], uimm[7:6]@[6:5]).
    fn c_cl(funct3: u16, rd_p: u16, rs1_p: u16, uimm: u16) -> u16 {
        ((funct3 & 7) << 13)
            | (((uimm >> 3) & 7) << 10)
            | ((rs1_p & 7) << 7)
            | (((uimm >> 6) & 3) << 5)
            | ((rd_p & 7) << 2)
    }

    /// CL format, LW/SW-style offsets (uimm[5:3]@[12:10], uimm[2]@[6],
    /// uimm[6]@[5]).
    fn c_clw(funct3: u16, rd_p: u16, rs1_p: u16, uimm: u16) -> u16 {
        ((funct3 & 7) << 13)
            | (((uimm >> 3) & 7) << 10)
            | ((rs1_p & 7) << 7)
            | (((uimm >> 2) & 1) << 6)
            | (((uimm >> 6) & 1) << 5)
            | ((rd_p & 7) << 2)
    }

    /// CIW format: c.addi4spn.
    fn c_addi4spn(rd_p: u16, nzuimm: u16) -> u16 {
        (((nzuimm >> 4) & 3) << 11)
            | (((nzuimm >> 6) & 0xf) << 7)
            | (((nzuimm >> 2) & 1) << 6)
            | (((nzuimm >> 3) & 1) << 5)
            | ((rd_p & 7) << 2)
    }

    /// c.addi16sp (quadrant 1, funct3 3, rd=x2).
    fn c_addi16sp(imm: i16) -> u16 {
        let imm = imm as u16;
        (3 << 13)
            | (((imm >> 9) & 1) << 12)
            | (2 << 7)
            | (((imm >> 4) & 1) << 6)
            | (((imm >> 6) & 1) << 5)
            | (((imm >> 7) & 3) << 3)
            | (((imm >> 5) & 1) << 2)
            | 1
    }

    /// CB shift format: c.srli (funct2 0), c.srai (funct2 1).
    fn c_cb_shift(funct2: u16, rd_p: u16, shamt: u16) -> u16 {
        (4 << 13)
            | (((shamt >> 5) & 1) << 12)
            | ((funct2 & 3) << 10)
            | ((rd_p & 7) << 7)
            | ((shamt & 0x1f) << 2)
            | 1
    }

    /// c.andi (CB format, funct2 2).
    fn c_andi(rd_p: u16, imm6: u16) -> u16 {
        (4 << 13)
            | (((imm6 >> 5) & 1) << 12)
            | (2 << 10)
            | ((rd_p & 7) << 7)
            | ((imm6 & 0x1f) << 2)
            | 1
    }

    /// CA format: c.sub/c.xor/c.or/c.and (bit12 0) and c.subw/c.addw
    /// (bit12 1). `sub` is bits[6:5]: 0=sub, 1=xor/addw, 2=or, 3=and;
    /// funct2=3 (bits[11:10]) marks the CA arithmetic group.
    fn c_ca(sub: u16, bit12: u16, rd_p: u16, rs2_p: u16) -> u16 {
        (4 << 13)
            | ((bit12 & 1) << 12)
            | (3 << 10)
            | ((rd_p & 7) << 7)
            | ((sub & 3) << 5)
            | ((rs2_p & 7) << 2)
            | 1
    }

    /// CJ format: c.j (funct3 5).
    fn c_cj(funct3: u16, imm: i16) -> u16 {
        let imm = imm as u16;
        ((funct3 & 7) << 13)
            | (((imm >> 11) & 1) << 12)
            | (((imm >> 4) & 1) << 11)
            | (((imm >> 8) & 3) << 9)
            | (((imm >> 10) & 1) << 8)
            | (((imm >> 6) & 1) << 7)
            | (((imm >> 7) & 1) << 6)
            | (((imm >> 1) & 7) << 3)
            | (((imm >> 5) & 1) << 2)
            | 1
    }

    /// CB branch format: c.beqz (funct3 6), c.bnez (funct3 7).
    fn c_cb_branch(funct3: u16, rs1_p: u16, imm: i16) -> u16 {
        let imm = imm as u16;
        ((funct3 & 7) << 13)
            | (((imm >> 8) & 1) << 12)
            | (((imm >> 3) & 3) << 10)
            | ((rs1_p & 7) << 7)
            | (((imm >> 6) & 3) << 5)
            | (((imm >> 1) & 3) << 3)
            | (((imm >> 5) & 1) << 2)
            | 1
    }

    /// CR format (quadrant 2, funct3 4): c.jr/c.mv/c.ebreak/c.jalr/c.add.
    fn c_cr(rd: u16, rs2: u16, bit12: u16) -> u16 {
        (4 << 13) | ((bit12 & 1) << 12) | ((rd & 0x1f) << 7) | ((rs2 & 0x1f) << 2) | 2
    }

    /// c.lwsp (CI format, quadrant 2).
    fn c_lwsp(rd: u16, uimm: u16) -> u16 {
        (2 << 13)
            | (((uimm >> 5) & 1) << 12)
            | ((rd & 0x1f) << 7)
            | (((uimm >> 2) & 7) << 4)
            | (((uimm >> 6) & 3) << 2)
            | 2
    }

    /// c.ldsp (CI format, quadrant 2).
    fn c_ldsp(rd: u16, uimm: u16) -> u16 {
        (3 << 13)
            | (((uimm >> 5) & 1) << 12)
            | ((rd & 0x1f) << 7)
            | (((uimm >> 3) & 3) << 5)
            | (((uimm >> 6) & 7) << 2)
            | 2
    }

    /// c.swsp (CSS format).
    fn c_swsp(rs2: u16, uimm: u16) -> u16 {
        (6 << 13) | (((uimm >> 2) & 0xf) << 9) | (((uimm >> 6) & 3) << 7) | ((rs2 & 0x1f) << 2) | 2
    }

    /// c.sdsp (CSS format).
    fn c_sdsp(rs2: u16, uimm: u16) -> u16 {
        (7 << 13) | (((uimm >> 3) & 7) << 10) | (((uimm >> 6) & 7) << 7) | ((rs2 & 0x1f) << 2) | 2
    }

    #[test]
    fn lui_and_auipc() {
        let mut cpu = cpu_with(&[enc_u(0x12345, 1, 0x37), enc_u(0xfffff, 2, 0x17)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 0x1234_5000);
        // auipc x2, 0xfffff at pc 0x1004: sext(0xfffff)<<12 = -0x1000,
        // so x2 = 0x1004 - 0x1000 = 4.
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 4);
    }

    #[test]
    fn addi_negative_immediate() {
        let mut cpu = cpu_with(&[enc_i(-42, 0, 0, 1, 0x13)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), (-42i64) as u64);
    }

    // ------------------------------------------------------------------
    // Tier 1b Stage B: inline block loop. `addi x1, x1, 1` is
    // 0x00108093; `csrrw x0, mscratch, x0` is 0x34001073;
    // `beq x0, x0, 8` is 0x00000463; WFI is 0x10500073.
    // ------------------------------------------------------------------

    #[test]
    fn chain_retires_up_to_128_in_one_step() {
        // Stage 6: 40 addi then a `jal x0, 0` (self-loop,
        // 0x0000006f). Chaining follows the jal to its own
        // block, so one step retires up to CHAIN_MAX (128)
        // instead of one 32-instruction block: 40 addi, then
        // the jal 88 times.
        let mut code = vec![0x0010_8093u32; 40];
        code.push(0x0000_006f);
        let mut cpu = cpu_with(&code);
        cpu.block_enabled = true;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 128);
        assert_eq!(cpu.pc, 0x1000 + 40 * 4);
        assert_eq!(cpu.instret, 128);
        assert_eq!(cpu.cycles, 128);
        assert_eq!(cpu.reg(1), 40);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 128);
        assert_eq!(cpu.instret, 256);
    }

    #[test]
    fn block_disabled_retires_one() {
        let mut cpu = cpu_with(&[0x0010_8093u32; 3]);
        assert!(!cpu.block_enabled);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 1);
        assert_eq!(cpu.pc, 0x1004);
        assert_eq!(cpu.reg(1), 1);
    }

    #[test]
    fn block_stops_at_csr_write() {
        // addi, addi, csrrw x0, mscratch, x0, addi: the CSR write
        // ends the block after it retires (3), the last addi waits
        // for the next step.
        let mut cpu = cpu_with(&[
            0x0010_8093,
            0x0010_8093,
            0x3400_1073,
            0x0010_8093,
            0x0000_006f,
        ]);
        cpu.block_enabled = true;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 3);
        assert_eq!(cpu.pc, 0x1000 + 12);
        assert_eq!(cpu.reg(1), 2);
        // Stage 6: the next step chains the addi at 0x100c
        // with the `jal x0, 0` self-loop, up to CHAIN_MAX.
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 128);
        assert_eq!(cpu.reg(1), 3);
        assert_eq!(cpu.pc, 0x1010);
        assert_eq!(cpu.instret, 131);
    }

    #[test]
    fn chain_follows_branch_to_next_block() {
        // Stage 6: addi at 0x1000, beq +8 at 0x1004 (taken,
        // target 0x100c), addi at 0x1008 (skipped), addi at
        // 0x100c, jal self-loop at 0x1010. Chaining follows
        // the branch to the successor block and then the jal
        // to its own block, up to CHAIN_MAX in one step.
        let mut cpu = cpu_with(&[
            0x0010_8093,
            0x0000_0463,
            0x0010_8093,
            0x0010_8093,
            0x0000_006f,
        ]);
        cpu.block_enabled = true;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 128);
        assert_eq!(cpu.pc, 0x1010);
        assert_eq!(cpu.reg(1), 2);
        assert_eq!(cpu.instret, 128);
    }

    #[test]
    fn chain_branch_then_terminator() {
        // Stage 6: a branch to a successor block that ends
        // with a CSR write (a terminator) — chaining stops
        // there and returns to `step()`, in one step: addi,
        // beq, addi (target), csrrw = 4 retired.
        let mut cpu = cpu_with(&[
            0x0010_8093,
            0x0000_0463,
            0x0010_8093,
            0x0010_8093,
            0x3400_1073,
        ]);
        cpu.block_enabled = true;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 4);
        assert_eq!(cpu.pc, 0x1014);
        assert_eq!(cpu.reg(1), 2);
    }

    #[test]
    fn watchpoint_stops_block_chain_after_triggering_store() {
        // Stage 7: addi x10, x0, 42; lui x11, 2 (x11 = 0x2000);
        // sd x10, 0(x11); addi x12, x0, 1. With a write
        // watchpoint on [0x2000, 0x2008), the chained step
        // retires only the first three instructions: the store
        // completes (42 lands at 0x2000) and the chain stops
        // with pc on the next instruction — the addi x12 does
        // not run in this step.
        let mut cpu = cpu_with(&[
            enc_i(42, 0, 0, 10, 0x13),
            enc_u(2, 11, 0x37),
            0x00a5_b023,
            enc_i(1, 0, 0, 12, 0x13),
        ]);
        cpu.block_enabled = true;
        cpu.bus.set_watchpoints(&[Watchpoint {
            addr: 0x2000,
            len: 8,
            kind: WatchpointKind::Write,
        }]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 3);
        assert_eq!(cpu.pc, 0x100c);
        assert_eq!(cpu.reg(12), 0);
        assert_eq!(
            cpu.bus.watch_hit(),
            Some(WatchpointHit {
                addr: 0x2000,
                kind: WatchpointKind::Write
            })
        );
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(42));
        // The next step clears the stale hit and runs the
        // remaining addi (no new access to the watched range).
        // Single-stepped: the program has no terminator after
        // it, so a chained step would run on into zero-filled
        // memory and trap on the illegal instruction there.
        cpu.block_enabled = false;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 1);
        assert_eq!(cpu.reg(12), 1);
        assert_eq!(cpu.bus.watch_hit(), None);
    }

    #[test]
    fn chain_fall_through_across_block_boundary() {
        // Stage 6: 40 fall-through addi ending in a CSR
        // write — chaining crosses the 32-instruction block
        // boundary in one step (41 retired), proving a block
        // is not a step boundary any more.
        let mut code = vec![0x0010_8093u32; 40];
        code.push(0x3400_1073);
        let mut cpu = cpu_with(&code);
        cpu.block_enabled = true;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 41);
        assert_eq!(cpu.pc, 0x1000 + 41 * 4);
        assert_eq!(cpu.reg(1), 40);
        assert_eq!(cpu.instret, 41);
    }

    #[test]
    fn chain_stops_at_block_boundary_on_pending_interrupt() {
        // Stage 6: MTIP pending and enabled in `mie`, but
        // not takeable (M-mode, MIE clear in mstatus) — the
        // step still runs, but chaining stops at the first
        // block boundary (32 retired) instead of running to
        // CHAIN_MAX, so the interrupt is at most one block
        // late. The outcome is Ran, not Interrupt.
        let mut code = vec![0x0010_8093u32; 40];
        code.push(0x0000_006f);
        let mut cpu = cpu_with(&code);
        cpu.block_enabled = true;
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 32);
        assert_eq!(cpu.pc, 0x1000 + 32 * 4);
        // Next step: the 8-addi + jal block (9 retired),
        // then chaining stops again at the block boundary
        // instead of following the jal self-loop.
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 9);
        // Then one jal at a time, one block per step.
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 1);
    }

    #[test]
    fn chain_single_step_after_chain() {
        // Stage 6: single-stepping still means one
        // instruction, even after a chained step. The
        // chained step stops at the CSR write (3 retired);
        // the single step then retires exactly one addi.
        let mut cpu = cpu_with(&[
            0x0010_8093,
            0x0010_8093,
            0x3400_1073,
            0x0010_8093,
            0x0010_8093,
        ]);
        cpu.block_enabled = true;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 3);
        assert_eq!(cpu.reg(1), 2);
        cpu.block_enabled = false;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 1);
        assert_eq!(cpu.reg(1), 3);
        assert_eq!(cpu.pc, 0x1010);
    }

    #[test]
    fn chain_code_write_invalidates_block() {
        // Stage 6: the block at 0x1020 (`addi x1, x1, 1`;
        // `csrrw`) is executed once (x1 = 1), then code at
        // 0x1028 builds the word `addi x1, x1, 2` in x5 and
        // stores it over 0x1020, then jumps back there. The
        // second execution must run the NEW instruction
        // (x1 = 1 + 2 = 3), not a stale cached block (which
        // would give x1 = 2).
        let mut code = vec![0u32; 17];
        code[0] = enc_j(32, 0); // jal x0, +32 -> 0x1020
        code[8] = 0x0010_8093; // 0x1020: addi x1, x1, 1 (0x1004..0x101c is unused padding)
        code[9] = 0x3400_1073; // 0x1024: csrrw x0, mscratch, x0
        code[10] = enc_u(0x00208, 5, 0x37); // 0x1028: lui x5, 0x00208
        code[11] = enc_i(0x093, 5, 0, 5, 0x13); // addi x5, x5, 0x93
        code[12] = enc_u(1, 6, 0x37); // 0x1030: lui x6, 1 (0x1000)
        code[13] = enc_i(0x20, 6, 0, 6, 0x13); // addi x6, x6, 0x20
        code[14] = enc_s(0, 5, 6, 2); // 0x1038: sw x5, 0(x6)
        code[15] = enc_j(-28, 0); // 0x103c: jal x0, -28 -> 0x1020
        code[16] = 0x3400_1073; // 0x1040: csrrw (terminator, unused)
        let mut cpu = cpu_with(&code);
        cpu.block_enabled = true;
        // Step 1: jal to 0x1020, addi x1,1, csrrw — 3 retired.
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 3);
        assert_eq!(cpu.reg(1), 1);
        // Step 2 starts at 0x1028 (after the csrrw): build the
        // new instruction word, store it over 0x1020, jump
        // back, and execute the NEW addi (+2) + csrrw.
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 8);
        assert_eq!(cpu.reg(1), 3);
    }

    #[test]
    fn block_stops_at_wfi() {
        // addi, wfi, addi: WFI ends the block after it retires,
        // and the next step waits (no interrupt pending).
        let mut cpu = cpu_with(&[0x0010_8093, 0x1050_0073, 0x0010_8093]);
        cpu.block_enabled = true;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.retired_this_step, 2);
        assert!(cpu.wfi);
        assert_eq!(cpu.step(), StepOutcome::Waiting);
        assert_eq!(cpu.retired_this_step, 1);
    }

    #[test]
    fn block_trapped_instruction_counts_as_one_more() {
        // 2 addi then a zero word (Illegal): the block retires 2
        // and the trapped instruction counts as one more step.
        let mut cpu = cpu_with(&[0x0010_8093, 0x0010_8093, 0x0000_0000]);
        cpu.block_enabled = true;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0))
        );
        assert_eq!(cpu.retired_this_step, 3);
        assert_eq!(cpu.instret, 2);
    }

    #[test]
    fn x0_is_hardwired() {
        let mut cpu = cpu_with(&[
            enc_i(7, 0, 0, 0, 0x13), // addi x0, x0, 7 (no-op)
            enc_u(0x12345, 0, 0x37), // lui x0, ... (no-op)
        ]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(0), 0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(0), 0);
        assert_eq!(cpu.regs[0], 0);
    }

    #[test]
    fn jal_sets_link_and_jumps() {
        let mut cpu = cpu_with(&[
            enc_j(8, 1),
            enc_i(1, 0, 0, 2, 0x13),
            enc_i(2, 0, 0, 3, 0x13),
        ]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 0x1004); // link = pc + 4
        assert_eq!(cpu.pc, 0x1008); // skipped the middle instruction
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(2), 0); // skipped
    }

    #[test]
    fn jalr_clears_bit_zero() {
        let mut cpu = cpu_with(&[enc_i(0, 2, 0, 1, 0x67)]);
        cpu.set_reg(2, 0x1003);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1002); // 0x1003 & !1
        assert_eq!(cpu.reg(1), 0x1004); // link
    }

    #[test]
    fn branches_taken_and_not_taken() {
        // beq x1, x2, +8 ; addi x3, x0, 1 ; addi x3, x0, 2
        let code = [
            enc_b(8, 2, 1, 0),
            enc_i(1, 0, 0, 3, 0x13),
            enc_i(2, 0, 0, 3, 0x13),
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 5);
        cpu.set_reg(2, 5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1008);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 2);

        // Not taken when unequal.
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 5);
        cpu.set_reg(2, 6);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
    }

    #[test]
    fn blt_signed_vs_bltu_unsigned() {
        // blt x1, x2, +8 with x1 = -1, x2 = 1: taken (signed).
        let mut cpu = cpu_with(&[enc_b(8, 2, 1, 4)]);
        cpu.set_reg(1, u64::MAX);
        cpu.set_reg(2, 1);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1008);
        // bltu x1, x2, +8 with the same values: NOT taken (unsigned).
        let mut cpu = cpu_with(&[enc_b(8, 2, 1, 6)]);
        cpu.set_reg(1, u64::MAX);
        cpu.set_reg(2, 1);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
    }

    #[test]
    fn loads_sign_extend() {
        let mut cpu = cpu_with(&[
            enc_u(0x2, 10, 0x37),     // lui x10, 0x2 -> 0x2000
            enc_i(0, 10, 0, 1, 0x03), // lb x1, 0(x10)
            enc_i(0, 10, 4, 2, 0x03), // lbu x2, 0(x10)
            enc_i(0, 10, 2, 3, 0x03), // lw x3, 0(x10)
            enc_i(0, 10, 3, 4, 0x03), // ld x4, 0(x10)
            enc_i(0, 10, 6, 5, 0x03), // lwu x5, 0(x10)
        ]);
        cpu.bus
            .write_bytes(0x2000, &[0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0xffff_ffff_ffff_ff80); // lb 0x80 -> -128
        assert_eq!(cpu.reg(2), 0x80); // lbu 0x80 -> 128
        assert_eq!(cpu.reg(3), 0xffff_ffff_ffff_ff80); // lw sign-extends
        assert_eq!(cpu.reg(4), 0xffff_ffff_ffff_ff80); // ld
        assert_eq!(cpu.reg(5), 0xffff_ff80); // lwu zero-extends
    }

    #[test]
    fn stores_round_trip() {
        let mut cpu = cpu_with(&[
            enc_u(0x2, 10, 0x37),     // lui x10, 0x2 -> 0x2000
            enc_i(-1, 0, 0, 1, 0x13), // addi x1, x0, -1
            enc_s(0, 1, 10, 0),       // sb x1, 0(x10)
            enc_s(2, 1, 10, 1),       // sh x1, 2(x10)
            enc_s(4, 1, 10, 2),       // sw x1, 4(x10)
            enc_s(8, 1, 10, 3),       // sd x1, 8(x10)
        ]);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        let mut buf = [0u8; 16];
        assert!(cpu.bus.read_bytes(0x2000, &mut buf));
        assert_eq!(&buf[0..2], &[0xff, 0x00]);
        assert_eq!(&buf[2..4], &[0xff, 0xff]);
        assert_eq!(&buf[4..8], &[0xff, 0xff, 0xff, 0xff]);
        assert_eq!(&buf[8..16], &[0xff; 8]);
    }

    #[test]
    fn w_variants_sign_extend() {
        let mut cpu = cpu_with(&[
            enc_i(0x7ff, 0, 0, 1, 0x13), // addi x1, x0, 0x7ff
            enc_i(1, 1, 0, 1, 0x1b),     // addiw x1, x1, 1 -> 0x800 (positive)
            enc_i(1, 1, 0, 1, 0x1b),     // addiw x1, x1, 1 -> 0x801
            enc_i(0x7ff, 1, 0, 1, 0x1b), // addiw x1, x1, 0x7ff -> 0x1000
        ]);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0x1000);
        // addiw that overflows 32 bits sign-extends: 0x7fffffff + 1.
        let mut cpu = cpu_with(&[
            enc_u(0x7ffff, 1, 0x37),    // lui x1, 0x7ffff -> 0x7ffff000
            enc_i(2047, 1, 0, 1, 0x1b), // addiw x1, x1, 2047 -> 0x7ffff7ff
            enc_i(2047, 1, 0, 1, 0x1b), // addiw x1, x1, 2047 -> 0x7ffffffe
            enc_i(1, 1, 0, 1, 0x1b),    // addiw x1, x1, 1 -> 0x7fffffff
            enc_i(1, 1, 0, 1, 0x1b),    // addiw x1, x1, 1 -> 0x80000000 -> sext
        ]);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0xffff_ffff_8000_0000);
    }

    #[test]
    fn shifts_and_logic() {
        let mut cpu = cpu_with(&[
            enc_i(1, 0, 0, 1, 0x13),       // addi x1, x0, 1
            enc_i(63, 1, 1, 1, 0x13),      // slli x1, x1, 63
            enc_i(63, 1, 5, 1, 0x13),      // srli x1, x1, 63 -> 1
            enc_i(0, 1, 0, 2, 0x13),       // addi x2, x1, 0
            enc_r(0, 2, 1, 5, 3, 0x33),    // srl x3, x1, x2 (shift by 1)
            enc_r(0x20, 2, 1, 5, 4, 0x33), // sra x4, x1, x2
        ]);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 1);
        assert_eq!(cpu.reg(3), 0); // 1 >> 1
        assert_eq!(cpu.reg(4), 0); // arithmetic same for positive
                                   // srai on a negative value keeps the sign.
        let mut cpu = cpu_with(&[
            enc_i(-8, 0, 0, 1, 0x13),              // addi x1, x0, -8
            enc_i((0x20 << 5) | 2, 1, 5, 1, 0x13), // srai x1, x1, 2 -> -2
        ]);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), (-2i64) as u64);
    }

    #[test]
    fn slti_and_sltiu() {
        let mut cpu = cpu_with(&[
            enc_i(-1, 0, 0, 1, 0x13), // addi x1, x0, -1
            enc_i(0, 1, 2, 2, 0x13),  // slti x2, x1, 0 -> 1 (-1 < 0 signed)
            enc_i(0, 1, 3, 3, 0x13),  // sltiu x3, x1, 0 -> 0 (huge unsigned)
            enc_i(1, 1, 3, 4, 0x13),  // sltiu x4, x1, 1 -> 0
        ]);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(2), 1);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(cpu.reg(4), 0);
    }

    #[test]
    fn fence_is_a_noop() {
        let mut cpu = cpu_with(&[0x0000_000f, 0x0000_100f]); // fence, fence.i
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.pc, 0x1008);
    }

    #[test]
    fn ecall_reports_privilege() {
        // Round 6a: an ECALL is a taken trap now — mepc is the ECALL's
        // own address, mcause is 8/9/11 by mode, pc is the handler
        // (mtvec, 0 by default), and the privilege is M with MPP
        // saving the mode the ECALL came from.
        let mut cpu = cpu_with(&[0x0000_0073]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallU));
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 8);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0);
        assert_eq!(cpu.pc, 0);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(
            cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_MPP_MASK,
            (PrivilegeMode::User as u64) << MSTATUS_MPP_SHIFT
        );
        let mut cpu = cpu_with(&[0x0000_0073]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallS));
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 9);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        let mut cpu = cpu_with(&[0x0000_0073]);
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallM));
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 11);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
    }

    #[test]
    fn ebreak_reports_event() {
        // Round 6a: an EBREAK is a taken trap — mepc/mtval are the
        // EBREAK's address, mcause is 3, pc is the handler.
        let mut cpu = cpu_with(&[0x0010_0073]);
        assert_eq!(cpu.step(), StepOutcome::Ebreak);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 3);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0x1000);
        assert_eq!(cpu.pc, 0);
    }

    #[test]
    fn illegal_instruction_traps() {
        // funct7 0x79 with rs2=2 is reserved — permanently
        // illegal. (fmv.d.x f1, x2, rs2=0, used to be the example
        // here; it turned out to be a real D instruction, so the
        // reserved rs2=2 form is the stand-in now — Stage 2.)
        let bad_fp = enc_fp(0x79, 2, 2, 0, 1);
        let mut cpu = cpu_with(&[bad_fp]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, bad_fp as u64))
        );
        // Round 6a: the trap is taken — mepc is the faulting
        // instruction, pc is the handler (mtvec, 0 by default).
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 2);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), bad_fp as u64);
        assert_eq!(cpu.pc, 0);
        // run() stops on the trap
        let mut cpu = cpu_with(&[bad_fp]);
        assert_eq!(
            cpu.run(10),
            RunOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, bad_fp as u64))
        );
    }

    #[test]
    fn misaligned_and_unmapped_faults() {
        // lw from a misaligned address
        let mut cpu = cpu_with(&[
            enc_u(0x2, 10, 0x37),     // lui x10, 0x2 -> 0x2000
            enc_i(2, 10, 2, 1, 0x03), // lw x1, 2(x10)
        ]);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2002))
        );
        // lw from unmapped memory (0x0 is outside the FlatMemory region)
        let mut cpu = cpu_with(&[enc_i(0, 0, 2, 1, 0x03)]);
        assert_eq!(
            cpu.run(1),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAccessFault, 0))
        );
        // store to a read-only page
        let mut cpu = cpu_with(&[
            enc_u(0x2, 10, 0x37), // lui x10, 0x2 -> 0x2000
            enc_s(0, 0, 10, 3),   // sd x0, 0(x10)
        ]);
        cpu.bus.map(0x2000, 0x1000, Perms::R);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAccessFault, 0x2000))
        );
    }

    #[test]
    fn fetch_from_unmapped_memory_faults() {
        let mut cpu = Cpu::new(FlatMemory::new(0x1000, 0x10000));
        cpu.pc = 0x0; // outside the FlatMemory region
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::InstructionAccessFault, 0))
        );
    }

    #[test]
    fn misaligned_pc_traps() {
        // An odd pc still faults (IALIGN=16: 2-byte alignment only).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.pc = 0x1001;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::InstructionAddressMisaligned, 0x1001))
        );
        // ...but a 2-byte-aligned pc is a valid fetch address now: the
        // upper half of this word is c.nop (0x0001).
        let mut cpu = cpu_with(&[0x0001_0095]);
        cpu.pc = 0x1002;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
    }

    #[test]
    fn csr_read_write_set_clear() {
        // csrrw x1, mtvec, x2 ; csrrs x3, mtvec, x4 ; csrrc x5, mtvec, x6
        let mut cpu = cpu_with(&[
            enc_i(CSR_MTVEC as i32, 2, 1, 1, 0x73), // csrrw
            enc_i(CSR_MTVEC as i32, 4, 2, 3, 0x73), // csrrs
            enc_i(CSR_MTVEC as i32, 6, 3, 5, 0x73), // csrrc
        ]);
        cpu.set_reg(2, 0x1000);
        cpu.set_reg(4, 0x00f0);
        cpu.set_reg(6, 0x00f0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        // csrrw returned old (0), wrote 0x1000
        assert_eq!(cpu.reg(1), 0);
        // csrrs returned 0x1000, set 0x00f0 -> 0x10f0
        assert_eq!(cpu.reg(3), 0x1000);
        // csrrc returned 0x10f0, cleared 0x00f0 -> 0x1000
        assert_eq!(cpu.reg(5), 0x10f0);
        assert_eq!(cpu.csrs.raw(CSR_MTVEC), 0x1000);
    }

    #[test]
    fn csr_immediate_forms_and_zero_source_no_write() {
        // csrrwi x1, mtvec, 7 ; csrrsi x2, mtvec, 0 (no write) ; csrrci x3, mtvec, 0
        let mut cpu = cpu_with(&[
            enc_i(CSR_MTVEC as i32, 7, 5, 1, 0x73), // csrrwi
            enc_i(CSR_MTVEC as i32, 0, 6, 2, 0x73), // csrrsi x2, mtvec, 0
            enc_i(CSR_MTVEC as i32, 0, 7, 3, 0x73), // csrrci x3, mtvec, 0
        ]);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0); // old mtvec
                                   // mtvec MODE is WARL: writing 7 (BASE 4, reserved MODE 3)
                                   // legalizes to 4 (direct); the zero-source forms then
                                   // read it back without writing.
        assert_eq!(cpu.reg(2), 4);
        assert_eq!(cpu.reg(3), 4);
        assert_eq!(cpu.csrs.raw(CSR_MTVEC), 4);
    }

    #[test]
    fn csr_read_only_counter_write_faults() {
        // csrrw x1, cycle, x2 faults; csrrs x1, cycle, x0 reads fine.
        let mut cpu = cpu_with(&[enc_i(0xc00, 2, 1, 1, 0x73)]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0xc00, 2, 1, 1, 0x73) as u64
            ))
        );
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.cycles = 40; // step() increments first, so the read sees 41
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 41); // cycle read
    }

    #[test]
    fn csr_read_only_write_faults_for_all_write_forms() {
        // Round 5: CSRRS/CSRRC with a nonzero source is a write, so
        // it faults on a read-only CSR just like CSRRW does.
        // csrrs x1, cycle, x2 (rs1 = x2 != 0) faults.
        let mut cpu = cpu_with(&[enc_i(0xc00, 2, 2, 1, 0x73)]);
        cpu.set_reg(2, 1);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0xc00, 2, 2, 1, 0x73) as u64
            ))
        );
        // csrrc x1, cycle, x2 faults too.
        let mut cpu = cpu_with(&[enc_i(0xc00, 2, 3, 1, 0x73)]);
        cpu.set_reg(2, 1);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0xc00, 2, 3, 1, 0x73) as u64
            ))
        );
        // csrrsi x1, cycle, 1 (immediate form, nonzero) faults.
        let mut cpu = cpu_with(&[enc_i(0xc00, 1, 6, 1, 0x73)]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0xc00, 1, 6, 1, 0x73) as u64
            ))
        );
        // csrrs x1, cycle, x0 (zero source) is a pure read: fine.
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.cycles = 40;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 41);
        // csrrw to mhartid (0xf14, read-only, M-level) faults in
        // M-mode too — not just the counters.
        let mut cpu = cpu_with(&[enc_i(0xf14, 2, 1, 1, 0x73)]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0xf14, 2, 1, 1, 0x73) as u64
            ))
        );
        // ...but csrrs mhartid, x0 still reads fine.
        let mut cpu = cpu_with(&[enc_i(0xf14, 0, 2, 1, 0x73)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 0);
    }

    #[test]
    fn counter_enable_gating() {
        // Zihpm / Sscounterenw (Stage 6): csrrs x1, cycle, x0.
        // U-mode with scounteren clear faults, even though
        // mcounteren resets to all-ones.
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0xc00, 0, 2, 1, 0x73) as u64
            ))
        );
        // Enabling the CY bit in scounteren (S-mode, plain
        // storage — Sscounterenw) lets the U-mode read through.
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.write(CSR_SCOUNTEREN, 1);
        cpu.cycles = 40;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 41);
        // S-mode reads work with mcounteren set (the reset
        // value), and fault when M clears the CY bit.
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.cycles = 40;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 41);
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.write(CSR_MCOUNTEREN, 0);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0xc00, 0, 2, 1, 0x73) as u64
            ))
        );
        // M-mode is never gated, even with mcounteren clear.
        let mut cpu = cpu_with(&[enc_i(0xc00, 0, 2, 1, 0x73)]);
        cpu.csrs.write(CSR_MCOUNTEREN, 0);
        cpu.cycles = 40;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 41);
    }

    #[test]
    fn mcycle_minstret_are_live_and_writable() {
        // mcycle/minstret (0xB00/0xB02) are the M-mode views of
        // the same counters cycle/instret shadow: reads are live
        // (not dead storage) and writes move the shadow too.
        let code = [
            enc_i(0xb00, 2, 1, 1, 0x73), // csrrw x1, mcycle, x2
            enc_i(0xc00, 0, 2, 3, 0x73), // csrrs x3, cycle, x0
            enc_i(0xb02, 5, 1, 4, 0x73), // csrrw x4, minstret, x5
            enc_i(0xc02, 0, 2, 6, 0x73), // csrrs x6, instret, x0
        ];
        let mut cpu = cpu_with(&code);
        cpu.cycles = 40; // step() increments first: old mcycle 41
        cpu.set_reg(2, 1000);
        cpu.set_reg(5, 5000);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 41);
        assert_eq!(cpu.reg(3), 1001); // write landed, then +1 cycle
        assert_eq!(cpu.reg(4), 2); // two instructions retired so far
        assert_eq!(cpu.reg(6), 5001); // write landed, then it retired
        assert_eq!(cpu.cycles, 1003);
        assert_eq!(cpu.instret, 5002);
    }

    #[test]
    fn mcountinhibit_freezes_cycle_and_instret() {
        // CY (bit 0) freezes mcycle/cycle, IR (bit 2) freezes
        // minstret/instret; TM (bit 1) is read-only zero (time
        // cannot be inhibited). Clearing the bits resumes both.
        let code = [
            enc_i(0x320, 2, 1, 1, 0x73), // csrrw x1, mcountinhibit, x2
            enc_i(0x320, 0, 2, 3, 0x73), // csrrs x3, mcountinhibit, x0
            0x0000_0013,                 // nop
            0x0000_0013,                 // nop
            enc_i(0x320, 0, 1, 4, 0x73), // csrrw x4, mcountinhibit, x0
            0x0000_0013,                 // nop
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(2, 0b111);
        // Cycles tick at step start (counted); instret ticks at
        // retire, when IR is already set (not counted).
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 0);
        let (c, i) = (cpu.cycles, cpu.instret);
        assert_eq!(cpu.run(3), RunOutcome::Completed); // read + 2 nops
        assert_eq!(cpu.reg(3), 0b101); // TM dropped on write
        assert_eq!((cpu.cycles, cpu.instret), (c, i)); // frozen
        assert_eq!(cpu.step(), StepOutcome::Ran); // clear inhibit
        assert_eq!(cpu.reg(4), 0b101);
        // Mirror image: the clearing instruction's cycle tick
        // was still inhibited (step start), its retire tick is
        // not (IR already clear).
        assert_eq!((cpu.cycles, cpu.instret), (c, i + 1));
        assert_eq!(cpu.step(), StepOutcome::Ran); // nop counts again
        assert_eq!((cpu.cycles, cpu.instret), (c + 1, i + 2));
    }

    #[test]
    fn csr_privilege_check() {
        // U-mode may not touch mstatus (0x300 needs M).
        // mtval is the faulting instruction word, not the CSR.
        let mut cpu = cpu_with(&[enc_i(0x300, 0, 2, 1, 0x73)]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0x300, 0, 2, 1, 0x73) as u64
            ))
        );
        // ...but may read fflags (0x001, U-level).
        let mut cpu = cpu_with(&[enc_i(0x001, 0, 2, 1, 0x73)]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(cpu.step(), StepOutcome::Ran);
    }

    #[test]
    fn pmp_odd_cfg_csr_traps_illegal() {
        // (Stage 8) On RV64, pmpcfg1 (0x3A1) does not exist:
        // entries 8-15 live in pmpcfg2. Any access traps.
        let word = enc_i(0x3a1, 0, 2, 1, 0x73);
        let mut cpu = cpu_with(&[word]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, word as u64))
        );
        // pmpcfg2 (0x3A2) is real: the same access runs.
        let word = enc_i(0x3a2, 0, 2, 1, 0x73);
        let mut cpu = cpu_with(&[word]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // S-mode may not touch pmpcfg0 at all (M-level CSR).
        let word = enc_i(0x3a0, 0, 2, 1, 0x73);
        let mut cpu = cpu_with(&[word]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, word as u64))
        );
    }

    #[test]
    fn pmp_s_mode_load_faults_without_grant() {
        // (Stage 8) End to end: M-mode configures PMP entries
        // that cover the code page (0x1000) and the page
        // tables (0x3000-0x7000 — PTE reads are PMP-checked,
        // so the tables need a grant too) but not the data
        // page (0x2000); the S-mode load then faults with a
        // load access fault, mtval = the faulting VA.
        let mut cpu = cpu_sv39(&[enc_u(0x40000, 10, 0x37), enc_i(0, 10, 3, 1, 0x03)]);
        // Entry 0: NAPOT 4 KiB RWX at 0x1000 (code).
        // Entry 1: NAPOT 16 KiB R at 0x4000 (L1/L0/L1b/L0b).
        // Entry 2: NAPOT 4 KiB R at 0x3000 (root).
        cpu.csrs.write(crate::csr::CSR_PMPCFG0, 0x19_191f);
        cpu.csrs.write(crate::csr::CSR_PMPADDR0, 0x5ff);
        cpu.csrs.write(crate::csr::CSR_PMPADDR0 + 1, 0x17ff);
        cpu.csrs.write(crate::csr::CSR_PMPADDR0 + 2, 0xdff);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAccessFault, 0x4000_0000))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1004);
    }

    #[test]
    fn pmp_firmware_grant_lets_s_mode_run() {
        // (Stage 8) The firmware grant (one unlocked NAPOT
        // RWX entry over all memory) makes the same program
        // run to completion in S-mode.
        let mut cpu = cpu_sv39(&[enc_u(0x40000, 10, 0x37), enc_i(0, 10, 3, 1, 0x03)]);
        cpu.csrs.apply_firmware_pmp();
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0x1234_5678_9abc_def0);
    }

    #[test]
    fn csr_sstatus_and_satp_behaviour() {
        // csrrw sstatus, then csrrw satp, from M-mode.
        let mut cpu = cpu_with(&[
            enc_i(CSR_SSTATUS as i32, 2, 1, 1, 0x73),
            enc_i(CSR_SATP as i32, 2, 1, 1, 0x73),
        ]);
        cpu.set_reg(2, u64::MAX);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK, MSTATUS_FS_MASK);
        // satp: Sv39 accepted, Sv57 ignored (via csrrw).
        cpu.set_reg(2, 8u64 << 60);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.csrs.raw(CSR_SATP), 8u64 << 60);
        let mut cpu = cpu_with(&[enc_i(CSR_SATP as i32, 2, 1, 1, 0x73)]);
        cpu.set_reg(2, 10u64 << 60); // Sv57
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.csrs.raw(CSR_SATP), 0); // write ignored
    }

    #[test]
    fn fcsr_and_nan_boxing() {
        let mut cpu = cpu_with(&[enc_i(CSR_FCSR as i32, 2, 1, 1, 0x73)]);
        cpu.set_reg(2, 0b101_10011);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.fcsr(), 0b101_10011);
        // NaN-boxing: canonical f32 NaN boxes with all-ones upper half.
        cpu.set_f32(1, f32::from_bits(0x7fc0_0000));
        assert_eq!(cpu.fregs[1], 0xffff_ffff_7fc0_0000);
        assert_eq!(cpu.f32_of(1).to_bits(), 0x7fc0_0000);
        // A plain f32 value boxes the same way.
        cpu.set_f32(2, 1.5);
        assert_eq!(cpu.fregs[2], 0xffff_ffff_3fc0_0000);
        // FP state marks FS dirty in mstatus.
        assert_eq!(cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK, MSTATUS_FS_MASK);
        // f64 stores raw bits.
        cpu.set_f64(3, 2.5);
        assert_eq!(cpu.fregs[3], 2.5f64.to_bits());
        assert_eq!(cpu.f64_of(3), 2.5);
    }

    #[test]
    fn run_executes_a_small_program() {
        // x1 = 0; loop: x1 += 1; x2 += 1; blt x2, 5, loop; ebreak
        // addi x1, x0, 0 @0x1000
        // addi x2, x0, 0 @0x1004
        // addi x1, x1, 1 @0x1008
        // addi x2, x2, 1 @0x100c
        // addi x3, x0, 5 @0x1010
        // blt x2, x3, -12 @0x1014 (back to 0x1008)
        // ebreak @0x1018
        let code = [
            enc_i(0, 0, 0, 1, 0x13),
            enc_i(0, 0, 0, 2, 0x13),
            enc_i(1, 1, 0, 1, 0x13),
            enc_i(1, 2, 0, 2, 0x13),
            enc_i(5, 0, 0, 3, 0x13),
            enc_b(-12, 3, 2, 4),
            0x0010_0073,
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(100), RunOutcome::Ebreak);
        assert_eq!(cpu.reg(1), 5);
        assert_eq!(cpu.reg(2), 5);
        // 2 setup + 5 iterations x 4 instructions + ebreak.
        assert_eq!(cpu.instret, 2 + 5 * 4 + 1);
    }

    // ------------------------------------------------------------------
    // Round 3: M extension
    // ------------------------------------------------------------------

    #[test]
    fn mul_and_mulh_variants() {
        // x1 = INT64_MIN (lui 0x80000, then slli 32), x2 = -1.
        // MUL low = INT64_MIN * -1 = 2^63 -> 0x8000...0.
        // MULH (signed x signed): product 2^63, high = 0.
        // MULHSU (signed x unsigned): INT64_MIN * (2^64-1) = -2^127+2^63,
        //   high = -2^63 = 0x8000...0 — this is what distinguishes it
        //   from MULH (0) and from the proven core's zero-extended
        //   MULH (which would give MULHU's 0x7fff...f).
        // MULHU (unsigned x unsigned): 2^63 * (2^64-1), high = 2^63-1.
        let code = [
            enc_u(0x80000, 1, 0x37),       // lui x1, 0x80000
            enc_i(32, 1, 1, 1, 0x13),      // slli x1, x1, 32 -> INT64_MIN
            enc_i(-1, 0, 0, 2, 0x13),      // addi x2, x0, -1
            enc_r(0x01, 2, 1, 0, 3, 0x33), // mul x3, x1, x2
            enc_r(0x01, 2, 1, 1, 4, 0x33), // mulh x4, x1, x2
            enc_r(0x01, 2, 1, 2, 5, 0x33), // mulhsu x5, x1, x2
            enc_r(0x01, 2, 1, 3, 6, 0x33), // mulhu x6, x1, x2
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(7), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 0x8000_0000_0000_0000);
        assert_eq!(cpu.reg(4), 0);
        assert_eq!(cpu.reg(5), 0x8000_0000_0000_0000);
        assert_eq!(cpu.reg(6), 0x7fff_ffff_ffff_ffff);
        // A small positive product: 6 * 7 = 42, high 0 in all forms.
        let code = [
            enc_i(6, 0, 0, 1, 0x13),
            enc_i(7, 0, 0, 2, 0x13),
            enc_r(0x01, 2, 1, 0, 3, 0x33),
            enc_r(0x01, 2, 1, 1, 4, 0x33),
            enc_r(0x01, 2, 1, 3, 5, 0x33),
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 42);
        assert_eq!(cpu.reg(4), 0);
        assert_eq!(cpu.reg(5), 0);
    }

    #[test]
    fn div_and_rem_edge_cases() {
        // x1 = -7, x2 = 2, x3 = 0, x4 = INT64_MIN, x5 = -1.
        let code = [
            enc_i(-7, 0, 0, 1, 0x13),
            enc_i(2, 0, 0, 2, 0x13),
            enc_u(0x80000, 4, 0x37),  // lui x4, 0x80000
            enc_i(32, 4, 1, 4, 0x13), // slli x4, x4, 32 -> INT64_MIN
            enc_i(-1, 0, 0, 5, 0x13),
            enc_r(0x01, 2, 1, 4, 6, 0x33),  // div x6, x1, x2 -> -3
            enc_r(0x01, 2, 1, 6, 7, 0x33),  // rem x7, x1, x2 -> -1
            enc_r(0x01, 3, 1, 4, 8, 0x33),  // div x8, x1, x0 -> -1
            enc_r(0x01, 3, 1, 6, 9, 0x33),  // rem x9, x1, x0 -> -7
            enc_r(0x01, 2, 1, 5, 10, 0x33), // divu x10, x1, x2 -> (2^64-7)/2
            enc_r(0x01, 2, 1, 7, 11, 0x33), // remu x11, x1, x2 -> 1
            enc_r(0x01, 5, 4, 4, 12, 0x33), // div x12, x4, x5 -> INT64_MIN
            enc_r(0x01, 5, 4, 6, 13, 0x33), // rem x13, x4, x5 -> 0
            enc_r(0x01, 3, 1, 5, 14, 0x33), // divu x14, x1, x0 -> MAX
            enc_r(0x01, 3, 1, 7, 15, 0x33), // remu x15, x1, x0 -> -7
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(15), RunOutcome::Completed);
        assert_eq!(cpu.reg(6), (-3i64) as u64);
        assert_eq!(cpu.reg(7), (-1i64) as u64);
        assert_eq!(cpu.reg(8), u64::MAX);
        assert_eq!(cpu.reg(9), (-7i64) as u64);
        assert_eq!(cpu.reg(10), (u64::MAX - 6) / 2);
        assert_eq!(cpu.reg(11), 1);
        assert_eq!(cpu.reg(12), i64::MIN as u64);
        assert_eq!(cpu.reg(13), 0);
        assert_eq!(cpu.reg(14), u64::MAX);
        assert_eq!(cpu.reg(15), (-7i64) as u64);
    }

    #[test]
    fn mulw_divw_remw() {
        // x1 = -1 (low32 0xffffffff), x2 = 2, x3 = INT32_MIN.
        let code = [
            enc_i(-1, 0, 0, 1, 0x13),
            enc_i(2, 0, 0, 2, 0x13),
            enc_u(0x80000, 3, 0x37), // lui x3, 0x80000 -> sext(0x80000000)
            enc_r(0x01, 2, 1, 0, 6, 0x3b), // mulw x6, x1, x2 -> sext(0xfffffffe)
            enc_r(0x01, 2, 1, 4, 7, 0x3b), // divw x7, x1, x2 -> 0
            enc_r(0x01, 2, 1, 6, 8, 0x3b), // remw x8, x1, x2 -> -1
            enc_r(0x01, 0, 1, 4, 9, 0x3b), // divw x9, x1, x0 -> -1
            enc_r(0x01, 0, 1, 6, 10, 0x3b), // remw x10, x1, x0 -> -1
            enc_r(0x01, 1, 3, 4, 11, 0x3b), // divw x11, x3, x1 -> INT32_MIN
            enc_r(0x01, 1, 3, 6, 12, 0x3b), // remw x12, x3, x1 -> 0
            enc_r(0x01, 2, 1, 5, 13, 0x3b), // divuw x13, x1, x2 -> 0x7fffffff
            enc_r(0x01, 2, 1, 7, 14, 0x3b), // remuw x14, x1, x2 -> 1
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(cpu.run(12), RunOutcome::Completed);
        assert_eq!(cpu.reg(6), 0xffff_ffff_ffff_fffe);
        assert_eq!(cpu.reg(7), 0);
        assert_eq!(cpu.reg(8), u64::MAX);
        assert_eq!(cpu.reg(9), u64::MAX);
        assert_eq!(cpu.reg(10), u64::MAX);
        assert_eq!(cpu.reg(11), 0xffff_ffff_8000_0000);
        assert_eq!(cpu.reg(12), 0);
        assert_eq!(cpu.reg(13), 0x7fff_ffff);
        assert_eq!(cpu.reg(14), 1);
    }

    // ------------------------------------------------------------------
    // Round 3: A extension
    // ------------------------------------------------------------------

    #[test]
    fn amo_ops_d() {
        // x10 = 0x2000, mem[0x2000] starts at 10.
        let code = [
            enc_u(0x2, 10, 0x37),          // lui x10, 0x2
            enc_i(5, 0, 0, 2, 0x13),       // addi x2, x0, 5
            enc_amo(0, 0, 2, 10, 3, 1),    // amoadd.d x1, x2, (x10)
            enc_i(7, 0, 0, 3, 0x13),       // addi x3, x0, 7
            enc_amo(1, 0, 3, 10, 3, 4),    // amoswap.d x4, x3, (x10)
            enc_i(0b1010, 0, 0, 5, 0x13),  // addi x5, x0, 0b1010
            enc_amo(4, 0, 5, 10, 3, 6),    // amoxor.d x6, x5, (x10)
            enc_i(0b1100, 0, 0, 7, 0x13),  // addi x7, x0, 0b1100
            enc_amo(8, 0, 7, 10, 3, 8),    // amoor.d x8, x7, (x10)
            enc_i(0b0110, 0, 0, 9, 0x13),  // addi x9, x0, 0b0110
            enc_amo(12, 0, 9, 10, 3, 11),  // amoand.d x11, x9, (x10)
            enc_i(-3, 0, 0, 12, 0x13),     // addi x12, x0, -3
            enc_amo(16, 0, 12, 10, 3, 13), // amomin.d x13, x12, (x10)
            enc_i(100, 0, 0, 14, 0x13),    // addi x14, x0, 100
            enc_amo(20, 0, 14, 10, 3, 15), // amomax.d x15, x14, (x10)
            enc_i(-1, 0, 0, 16, 0x13),     // addi x16, x0, -1
            enc_amo(24, 0, 16, 10, 3, 17), // amominu.d x17, x16, (x10)
            enc_i(200, 0, 0, 18, 0x13),    // addi x18, x0, 200
            enc_amo(28, 0, 18, 10, 3, 19), // amomaxu.d x19, x18, (x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &10u64.to_le_bytes());
        assert_eq!(cpu.run(19), RunOutcome::Completed);
        // amoadd: rd=10, mem 10+5=15
        assert_eq!(cpu.reg(1), 10);
        // amoswap: rd=15, mem=7
        assert_eq!(cpu.reg(4), 15);
        // amoxor: rd=7, mem=7^10=13
        assert_eq!(cpu.reg(6), 7);
        // amoor: rd=13, mem=13|12=13
        assert_eq!(cpu.reg(8), 13);
        // amoand: rd=13, mem=13&6=4
        assert_eq!(cpu.reg(11), 13);
        // amomin (signed): rd=4, mem=min(4,-3)=-3
        assert_eq!(cpu.reg(13), 4);
        // amomax (signed): rd=-3, mem=max(-3,100)=100
        assert_eq!(cpu.reg(15), (-3i64) as u64);
        // amominu (unsigned): rd=100, mem=min(100, 2^64-1)=100
        assert_eq!(cpu.reg(17), 100);
        // amomaxu (unsigned): rd=100, mem=max(100,200)=200
        assert_eq!(cpu.reg(19), 100);
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(200));
    }

    #[test]
    fn amo_ops_w_sign_extend() {
        // W forms operate on 32 bits and sign-extend the old value
        // into rd. mem[0x2000] = 0x8000_0000 (INT32_MIN).
        let code = [
            enc_u(0x2, 10, 0x37),        // lui x10, 0x2
            enc_i(-1, 0, 0, 2, 0x13),    // addi x2, x0, -1
            enc_amo(0, 0, 2, 10, 2, 1),  // amoadd.w x1, x2, (x10)
            enc_amo(1, 0, 2, 10, 2, 3),  // amoswap.w x3, x2, (x10)
            enc_amo(16, 0, 2, 10, 2, 4), // amomin.w x4, x2, (x10)
            enc_amo(20, 0, 2, 10, 2, 5), // amomax.w x5, x2, (x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &0x8000_0000u32.to_le_bytes());
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        // amoadd.w: rd=sext(0x80000000), mem=0x7fffffff
        assert_eq!(cpu.reg(1), 0xffff_ffff_8000_0000);
        // amoswap.w: rd=sext(0x7fffffff), mem=0xffffffff
        assert_eq!(cpu.reg(3), 0x7fff_ffff);
        // amomin.w (signed): min(-1, -1) = -1; rd=sext(0xffffffff)
        assert_eq!(cpu.reg(4), 0xffff_ffff_ffff_ffff);
        // amomax.w (signed): max(-1, -1) = -1; rd=sext(0xffffffff)
        assert_eq!(cpu.reg(5), 0xffff_ffff_ffff_ffff);
        assert_eq!(cpu.bus.read_u32(0x2000), Ok(0xffff_ffff));
    }

    #[test]
    fn amo_aq_rl_bits_accepted() {
        // amoadd.d with aq=1, rl=1 (aqrl=0b11) behaves like plain amoadd.
        let code = [
            enc_u(0x2, 10, 0x37),
            enc_i(5, 0, 0, 2, 0x13),
            enc_amo(0, 0b11, 2, 10, 3, 1),
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &10u64.to_le_bytes());
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 10);
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(15));
    }

    #[test]
    fn lr_sc_success_and_failure() {
        // lr.d / sc.d success, then sc.d to another address fails,
        // then lr.d + intervening store clears the reservation.
        let code = [
            enc_u(0x2, 10, 0x37),          // lui x10, 0x2 -> 0x2000
            enc_i(8, 0, 0, 11, 0x13),      // addi x11, x0, 8
            enc_r(0, 11, 10, 0, 10, 0x33), // add x10, x10, x11 -> 0x2008
            enc_amo(2, 0, 0, 10, 3, 1),    // lr.d x1, (x10)
            enc_i(42, 0, 0, 2, 0x13),      // addi x2, x0, 42
            enc_amo(3, 0, 2, 10, 3, 3),    // sc.d x3, x2, (x10) -> 0
            enc_amo(2, 0, 0, 10, 3, 4),    // lr.d x4, (x10) again
            enc_u(0x2, 12, 0x37),          // lui x12, 0x2 -> 0x2000
            enc_amo(3, 0, 2, 12, 3, 5),    // sc.d x5, x2, (x12) -> 1 (wrong addr)
            enc_amo(2, 0, 0, 10, 3, 6),    // lr.d x6, (x10)
            enc_s(0, 0, 10, 3),            // sd x0, 0(x10): intervening store
            enc_amo(3, 0, 2, 10, 3, 7),    // sc.d x7, x2, (x10) -> 1
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2008, &99u64.to_le_bytes());
        assert_eq!(cpu.run(12), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 99); // lr.d read 99
        assert_eq!(cpu.reg(3), 0); // sc.d succeeded
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(0)); // sd x0 overwrote the 42
        assert_eq!(cpu.reg(4), 42); // lr.d read the stored 42
        assert_eq!(cpu.reg(5), 1); // sc.d to 0x2000 failed
        assert_eq!(cpu.reg(6), 42);
        assert_eq!(cpu.reg(7), 1); // sc.d after intervening store failed
    }

    #[test]
    fn lr_sc_w_variants() {
        let code = [
            enc_u(0x2, 10, 0x37),       // lui x10, 0x2 -> 0x2000
            enc_amo(2, 0, 0, 10, 2, 1), // lr.w x1, (x10)
            enc_i(-5, 0, 0, 2, 0x13),   // addi x2, x0, -5
            enc_amo(3, 0, 2, 10, 2, 3), // sc.w x3, x2, (x10) -> 0
            enc_amo(3, 0, 2, 10, 2, 5), // sc.w x5, x2, (x10) -> 1 (no lr)
            enc_amo(2, 0, 0, 10, 2, 4), // lr.w x4, (x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &0x8000_0000u32.to_le_bytes());
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0xffff_ffff_8000_0000); // lr.w sign-extends
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(cpu.bus.read_u32(0x2000), Ok(0xffff_fffb)); // -5 stored
        assert_eq!(cpu.reg(5), 1); // second sc.w without lr fails
        assert_eq!(cpu.reg(4), 0xffff_ffff_ffff_fffb); // lr.w read -5
    }

    #[test]
    fn amo_misaligned_traps() {
        // amoadd.d at 0x2002 and amoadd.w at 0x2002 both fault as
        // Store/AMO address misaligned (cause 6).
        let code = [
            enc_u(0x2, 10, 0x37),       // lui x10, 0x2
            enc_i(2, 10, 0, 10, 0x13),  // addi x10, x10, 2 -> 0x2002
            enc_amo(0, 0, 0, 10, 3, 1), // amoadd.d x1, x0, (x10)
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
        let code = [
            enc_u(0x2, 10, 0x37),
            enc_i(2, 10, 0, 10, 0x13),
            enc_amo(2, 0, 0, 10, 3, 1), // lr.d x1, (x10) at 0x2002
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
    }

    #[test]
    fn amo_to_unmapped_traps_and_reservation_cleared() {
        // lr.d from unmapped memory traps; the failed lr leaves no
        // reservation, so the following sc.d fails (returns 1).
        let code = [
            enc_amo(2, 0, 0, 0, 3, 1), // lr.d x1, (x0) — unmapped
            enc_amo(3, 0, 0, 0, 3, 2), // sc.d x2, x0, (x0)
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::LoadAccessFault, 0))
        );
        assert_eq!(cpu.reservation, None);
    }

    #[test]
    fn amo_ops_bh_sign_extend() {
        // Zabha: B/H AMOs operate on 8/16 bits and sign-extend
        // the old value into rd; the operand's upper bits are
        // ignored.
        let code = [
            enc_u(0x2, 10, 0x37),         // lui x10, 0x2 -> 0x2000
            enc_i(1, 0, 0, 2, 0x13),      // addi x2, x0, 1
            enc_amo(0, 0, 2, 10, 0, 1),   // amoadd.b x1, x2, (x10)
            enc_i(0x7f, 0, 0, 4, 0x13),   // addi x4, x0, 0x7f
            enc_amo(1, 0, 4, 10, 0, 3),   // amoswap.b x3, x4, (x10)
            enc_i(0x10, 10, 0, 11, 0x13), // addi x11, x10, 0x10 -> 0x2010
            enc_amo(0, 0, 2, 11, 1, 5),   // amoadd.h x5, x2, (x11)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &[0x80]); // byte -128
        cpu.bus.write_bytes(0x2010, &0x8000u16.to_le_bytes());
        assert_eq!(cpu.run(7), RunOutcome::Completed);
        // amoadd.b: rd = sext8(0x80) (mem was 0x81 after the add,
        // before the swap below — the rd values are the record).
        assert_eq!(cpu.reg(1), 0xffff_ffff_ffff_ff80);
        // amoswap.b: rd = sext8(0x81), mem byte ends at 0x7f.
        assert_eq!(cpu.reg(3), 0xffff_ffff_ffff_ff81);
        assert_eq!(cpu.bus.read_u8(0x2000), Ok(0x7f));
        // amoadd.h: rd = sext16(0x8000), mem half = 0x8001.
        assert_eq!(cpu.reg(5), 0xffff_ffff_ffff_8000);
        assert_eq!(cpu.bus.read_u16(0x2010), Ok(0x8001));
    }

    #[test]
    fn amocas_wd_success_and_failure() {
        // Zacas: rd is the compare value (in) and the old value
        // (out); rs2 is the swap value. A match stores, a miss
        // leaves memory alone but still returns the old value.
        let code = [
            enc_u(0x2, 10, 0x37),         // lui x10, 0x2 -> 0x2000
            enc_i(42, 0, 0, 5, 0x13),     // addi x5, x0, 42 (compare)
            enc_i(99, 0, 0, 4, 0x13),     // addi x4, x0, 99 (swap)
            enc_amo(5, 0, 4, 10, 3, 5),   // amocas.d x5, x4, (x10)
            enc_amo(5, 0, 4, 10, 3, 5),   // amocas.d again: x5 is 42, mem is 99
            enc_u(0x80000, 6, 0x37),      // lui x6, 0x80000 -> 0x8000_0000
            enc_i(7, 0, 0, 7, 0x13),      // addi x7, x0, 7
            enc_i(0x10, 10, 0, 11, 0x13), // addi x11, x10, 0x10 -> 0x2010
            enc_amo(5, 0, 7, 11, 2, 6),   // amocas.w x6, x7, (x11)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.write_bytes(0x2000, &42u64.to_le_bytes());
        cpu.bus.write_bytes(0x2010, &0x8000_0000u32.to_le_bytes());
        assert_eq!(cpu.run(9), RunOutcome::Completed);
        // First amocas.d matched: mem = 99, rd = old 42.
        // Second amocas.d missed (compare 42, mem 99): mem
        // stays 99, rd = old 99.
        assert_eq!(cpu.reg(5), 99);
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(99));
        // amocas.w matched: mem = 7, rd = sext(0x8000_0000).
        assert_eq!(cpu.reg(6), 0xffff_ffff_8000_0000);
        assert_eq!(cpu.bus.read_u32(0x2010), Ok(7));
    }

    #[test]
    fn amocas_q_pair_and_odd_reg_illegal() {
        // Zacas Q: register pairs (rd/rd+1 compare+result,
        // rs2/rs2+1 swap), 16-byte aligned. Odd registers are
        // reserved encodings and trap as illegal.
        let code = [
            enc_u(0x2, 10, 0x37),       // lui x10, 0x2 -> 0x2000
            enc_amo(5, 0, 4, 10, 4, 2), // amocas.q x2, x4, (x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus
            .write_bytes(0x2000, &0x1111_2222_3333_4444u64.to_le_bytes());
        cpu.bus
            .write_bytes(0x2008, &0x5555_6666_7777_8888u64.to_le_bytes());
        cpu.set_reg(2, 0x1111_2222_3333_4444); // compare lo
        cpu.set_reg(3, 0x5555_6666_7777_8888); // compare hi
        cpu.set_reg(4, 0xaaaa_bbbb_cccc_dddd); // swap lo
        cpu.set_reg(5, 0xeeee_ffff_0000_1111); // swap hi
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(0xaaaa_bbbb_cccc_dddd));
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(0xeeee_ffff_0000_1111));
        assert_eq!(cpu.reg(2), 0x1111_2222_3333_4444); // old lo
        assert_eq!(cpu.reg(3), 0x5555_6666_7777_8888); // old hi
                                                       // Odd rd (3) is reserved: illegal instruction.
        let raw = enc_amo(5, 0, 4, 10, 4, 3);
        let mut cpu = cpu_with(&[raw]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, raw as u64))
        );
        // Odd rs2 (5) is reserved too.
        let raw = enc_amo(5, 0, 5, 10, 4, 2);
        let mut cpu = cpu_with(&[raw]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, raw as u64))
        );
        // Q at an 8-byte (not 16-byte) aligned address faults.
        let code = [
            enc_u(0x2, 10, 0x37),
            enc_i(8, 10, 0, 10, 0x13), // addi x10, x10, 8 -> 0x2008
            enc_amo(5, 0, 4, 10, 4, 2),
        ];
        let mut cpu = cpu_with(&code);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2008))
        );
    }

    // ------------------------------------------------------------------
    // Round 3: C extension
    // ------------------------------------------------------------------

    #[test]
    fn compressed_addi_nop_and_pc_plus_two() {
        // c.addi x1, 5; c.nop; c.addi x1, 3 — pc advances by 2 each.
        let bytes = halves_to_bytes(&[c_ci(0, 1, 5, 1), 0x0001, c_ci(0, 1, 3, 1)]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1002);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1006);
        assert_eq!(cpu.reg(1), 8);
        assert_eq!(cpu.instret, 3);
    }

    #[test]
    fn compressed_addi4spn_writes_the_right_register() {
        // lui x2, 0x2 (sp = 0x2000); c.addi4spn x8, 0x40.
        // The proven core's bug #16 wrote x9 instead of x8.
        let mut bytes = words_to_bytes(&[enc_u(0x2, 2, 0x37)]);
        bytes.extend_from_slice(&c_addi4spn(0, 0x40).to_le_bytes());
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(8), 0x2040);
        assert_eq!(cpu.reg(9), 0);
        assert_eq!(cpu.pc, 0x1006);
    }

    #[test]
    fn compressed_loads_and_stores() {
        // lui x8, 0x2 (base 0x2000); addi x9, x0, 42; then c.sd/c.ld,
        // c.sw/c.lw, c.sdsp/c.ldsp, c.swsp/c.lwsp round-trips.
        let mut bytes = words_to_bytes(&[
            enc_u(0x2, 8, 0x37),      // lui x8, 0x2
            enc_i(42, 0, 0, 9, 0x13), // addi x9, x0, 42
        ]);
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_cl(7, 1, 0, 16), // c.sd x9, 16(x8)
            c_cl(3, 2, 0, 16), // c.ld x10, 16(x8)
            c_clw(6, 1, 0, 4), // c.sw x9, 4(x8)
            c_clw(2, 3, 0, 4), // c.lw x11, 4(x8)
        ]));
        bytes.extend_from_slice(&words_to_bytes(&[
            enc_u(0x2, 2, 0x37), // lui x2, 0x2 (sp = 0x2000)
        ]));
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_sdsp(9, 8),   // c.sdsp x9, 8(sp)
            c_ldsp(13, 8),  // c.ldsp x13, 8(sp) — bug #8: offset is 8, not 64
            c_swsp(9, 24),  // c.swsp x9, 24(sp)
            c_lwsp(14, 24), // c.lwsp x14, 24(sp)
        ]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(11), RunOutcome::Completed);
        assert_eq!(cpu.reg(10), 42);
        assert_eq!(cpu.reg(11), 42);
        assert_eq!(cpu.reg(13), 42);
        assert_eq!(cpu.reg(14), 42);
        assert_eq!(cpu.bus.read_u64(0x2010), Ok(42));
        assert_eq!(cpu.bus.read_u32(0x2004), Ok(42));
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(42));
        assert_eq!(cpu.bus.read_u32(0x2018), Ok(42));
    }

    #[test]
    fn compressed_immediate_and_shift_ops() {
        // c.li x1, -5; c.addiw x1, 2; then x11 as the shift working
        // register (rd' fields only cover x8..x15, so rd_p=3 is x11):
        // c.lui x11, 1; c.slli x11, 3; c.srli x11, 2; c.srai x11, 1;
        // c.andi x11, 0xf.
        let bytes = halves_to_bytes(&[
            c_ci(2, 1, (-5i16 as u16) & 0x3f, 1), // c.li x1, -5
            c_ci(1, 1, 2, 1),                     // c.addiw x1, 2
            c_ci(3, 11, 1, 1),                    // c.lui x11, 1
            c_ci(0, 11, 3, 2),                    // c.slli x11, 3
            c_cb_shift(0, 3, 2),                  // c.srli x11, 2
            c_cb_shift(1, 3, 1),                  // c.srai x11, 1
            c_andi(3, 0xf),                       // c.andi x11, 0xf
        ]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), (-5i64) as u64);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), (-3i64) as u64); // -5 + 2, sign-extended
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x1000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x8000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x2000); // srli
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x1000); // srai
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0); // andi 0xf
    }

    #[test]
    fn compressed_ca_arithmetic() {
        // x8 = 6, x9 = 4 via 32-bit setup; then c.sub/c.xor/c.or/c.and
        // and c.subw/c.addw on x8/x9.
        let mut bytes = words_to_bytes(&[
            enc_i(6, 0, 0, 8, 0x13), // addi x8, x0, 6
            enc_i(4, 0, 0, 9, 0x13), // addi x9, x0, 4
        ]);
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_ca(0, 0, 0, 1), // c.sub x8, x9 -> 2
            c_ca(1, 0, 0, 1), // c.xor x8, x9 -> 6
            c_ca(2, 0, 0, 1), // c.or x8, x9 -> 6
            c_ca(3, 0, 0, 1), // c.and x8, x9 -> 4
            c_ca(0, 1, 0, 1), // c.subw x8, x9 -> 0
            c_ca(1, 1, 0, 1), // c.addw x8, x9 -> 4
        ]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(8), RunOutcome::Completed);
        assert_eq!(cpu.reg(8), 4);
        // Intermediate results, checked by re-running stepwise:
        let mut bytes = words_to_bytes(&[enc_i(6, 0, 0, 8, 0x13), enc_i(4, 0, 0, 9, 0x13)]);
        bytes.extend_from_slice(&halves_to_bytes(&[c_ca(0, 0, 0, 1)]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(8), 2); // 6 - 4
    }

    #[test]
    fn compressed_addi16sp_and_lui_sign_extension() {
        // lui x2, 0x2 (sp = 0x2000); c.addi16sp 32 -> 0x2020;
        // c.addi16sp -16 -> 0x2010; c.lui x1, -1 -> 0xffff...f000.
        let mut bytes = words_to_bytes(&[enc_u(0x2, 2, 0x37)]);
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_addi16sp(32),
            c_addi16sp(-16),
            c_ci(3, 1, 0x3f, 1), // c.lui x1, -1 (imm6 0x3f = -1)
        ]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(2), 0x2010);
        assert_eq!(cpu.reg(1), 0xffff_ffff_ffff_f000);
    }

    #[test]
    fn compressed_mv_and_add() {
        // c.mv x1, x2 (x2 = 7); c.add x1, x3 (x3 = 5) -> 12.
        let bytes = halves_to_bytes(&[
            c_ci(2, 2, 7, 1), // c.li x2, 7
            c_ci(2, 3, 5, 1), // c.li x3, 5
            c_cr(1, 2, 0),    // c.mv x1, x2
            c_cr(1, 3, 1),    // c.add x1, x3
        ]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 12);
    }

    #[test]
    fn compressed_control_flow() {
        // c.j +6 skips two c.addi; c.beqz/c.bnez taken and not taken;
        // c.jr and c.jalr land and set the link to pc+2.
        let bytes = halves_to_bytes(&[
            c_cj(5, 6),           // 0x1000: c.j +6 -> 0x1006
            c_ci(0, 1, 1, 1),     // 0x1002: c.addi x1, 1 (skipped)
            c_ci(0, 2, 1, 1),     // 0x1004: c.addi x2, 1 (skipped)
            c_ci(0, 3, 7, 1),     // 0x1006: c.addi x3, 7
            c_cb_branch(6, 0, 4), // 0x1008: c.beqz x8, +4 (x8==0, taken)
            c_ci(0, 4, 1, 1),     // 0x100a: c.addi x4, 1 (skipped)
            c_ci(0, 5, 9, 1),     // 0x100c: c.addi x5, 9
            c_cb_branch(7, 0, 4), // 0x100e: c.bnez x8, +4 (x8==0, not taken)
            c_ci(0, 6, 3, 1),     // 0x1010: c.addi x6, 3
        ]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0);
        assert_eq!(cpu.reg(2), 0);
        assert_eq!(cpu.reg(3), 7);
        assert_eq!(cpu.reg(4), 0);
        assert_eq!(cpu.reg(5), 9);
        assert_eq!(cpu.reg(6), 3);
        assert_eq!(cpu.pc, 0x1012);
    }

    #[test]
    fn compressed_jr_and_jalr() {
        // Layout: lui x1 / addi x1, 0x10 (@0x1000..0x1008),
        // c.jr x1 (@0x1008) -> 0x1010, three c.nop padding halves
        // (@0x100a..0x1010), c.addi x3, 9 (@0x1010), lui x4 / addi x4,
        // 0x1c (@0x1012..0x101a), c.jalr x1, x4 (@0x101a) -> 0x101c
        // with link pc+2, c.nop (@0x101c), c.addi x5, 1 (@0x101e).
        let mut bytes = words_to_bytes(&[
            enc_u(0x1, 1, 0x37),        // lui x1, 0x1 -> 0x1000
            enc_i(0x10, 1, 0, 1, 0x13), // addi x1, x1, 0x10 -> 0x1010
        ]);
        bytes.extend_from_slice(&halves_to_bytes(&[c_cr(1, 0, 0)])); // c.jr x1
        bytes.extend_from_slice(&halves_to_bytes(&[0x0001, 0x0001, 0x0001]));
        bytes.extend_from_slice(&halves_to_bytes(&[
            c_ci(0, 3, 9, 1), // 0x1010: c.addi x3, 9
        ]));
        bytes.extend_from_slice(&words_to_bytes(&[
            enc_u(0x1, 4, 0x37),        // 0x1012: lui x4, 0x1 -> 0x1000
            enc_i(0x1c, 4, 0, 4, 0x13), // 0x1016: addi x4, x4, 0x1c -> 0x101c
        ]));
        bytes.extend_from_slice(&halves_to_bytes(&[c_cr(4, 0, 1)])); // 0x101a: c.jalr x1, x4 (rs1=x4 in bits[11:7], rs2=0)
        bytes.extend_from_slice(&halves_to_bytes(&[
            0x0001,           // 0x101c: c.nop (jalr landing spot)
            c_ci(0, 5, 1, 1), // 0x101e: c.addi x5, 1
        ]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.pc, 0x1010);
        assert_eq!(cpu.step(), StepOutcome::Ran); // c.addi x3, 9
        assert_eq!(cpu.reg(3), 9);
        assert_eq!(cpu.step(), StepOutcome::Ran); // lui x4
        assert_eq!(cpu.step(), StepOutcome::Ran); // addi x4
        assert_eq!(cpu.reg(4), 0x101c);
        assert_eq!(cpu.step(), StepOutcome::Ran); // c.jalr x1, x4
        assert_eq!(cpu.pc, 0x101c);
        assert_eq!(cpu.reg(1), 0x101c); // link = pc+2, not pc+4
        assert_eq!(cpu.step(), StepOutcome::Ran); // c.nop
        assert_eq!(cpu.pc, 0x101e);
        assert_eq!(cpu.step(), StepOutcome::Ran); // c.addi x5, 1
        assert_eq!(cpu.reg(5), 1);
    }

    #[test]
    fn compressed_ebreak_taken_as_trap() {
        // Round 6a: c.ebreak is a taken trap (not a pc+2 advance) —
        // mepc is the halfword's address, mcause 3, pc the handler.
        let bytes = halves_to_bytes(&[0x9002]); // c.ebreak
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.step(), StepOutcome::Ebreak);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 3);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0x1000);
        assert_eq!(cpu.pc, 0);
    }

    #[test]
    fn compressed_illegal_traps_with_halfword_tval() {
        // c.fldsp with rd==0 (0x2002) is reserved, so it traps as
        // illegal with the halfword (not an expanded word) as tval.
        // (c.fld 0x2000 used to be the example here; D landed in
        // Round 4b.)
        let bytes = halves_to_bytes(&[0x2002]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0x2002))
        );
        // Round 6a: the trap is taken — mepc is the faulting
        // halfword, pc is the handler (mtvec, 0 by default).
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.pc, 0);
        // All-zero halfword: permanently reserved.
        let bytes = halves_to_bytes(&[0x0000]);
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, 0))
        );
    }

    #[test]
    fn mixed_width_fetch_at_two_byte_boundary() {
        // c.addi x1, 1 (2 bytes @0x1000), then a 32-bit addi at
        // 0x1002 (2-byte-aligned, not 4-byte-aligned), then c.addi.
        let mut bytes = halves_to_bytes(&[c_ci(0, 1, 1, 1)]);
        bytes.extend_from_slice(&words_to_bytes(&[enc_i(5, 2, 0, 2, 0x13)]));
        bytes.extend_from_slice(&halves_to_bytes(&[c_ci(0, 3, 2, 1)]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 1);
        assert_eq!(cpu.reg(2), 5);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.pc, 0x1008);
        // And a 32-bit jal landing on a compressed instruction at a
        // 2-byte boundary: jal x0, +8 from 0x1000 lands at 0x1008.
        let mut bytes = words_to_bytes(&[enc_j(8, 0)]);
        bytes.extend_from_slice(&halves_to_bytes(&[c_ci(0, 1, 1, 1), c_ci(0, 2, 1, 1)]));
        bytes.extend_from_slice(&halves_to_bytes(&[c_ci(0, 3, 4, 1)]));
        let mut cpu = cpu_with_bytes(&bytes);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0);
        assert_eq!(cpu.reg(2), 0);
        assert_eq!(cpu.reg(3), 4);
        assert_eq!(cpu.pc, 0x100a);
    }

    #[test]
    fn misa_reports_mac() {
        let cpu = cpu_with(&[]);
        let misa = cpu.csrs.raw(CSR_MISA);
        // MXL=2 (64-bit) and A/B/C/D/F/I/M/S/U bits set.
        assert_eq!(misa >> 62, 2);
        for bit in [0, 1, 2, 3, 5, 8, 12, 18, 20] {
            assert_ne!(misa & (1 << bit), 0, "misa bit {bit} should be set");
        }
    }

    // ------------------------------------------------------------------
    // Round 4a: F extension
    // ------------------------------------------------------------------

    #[test]
    fn f_arith_basic() {
        let code = [
            enc_fp(0x00, 2, 1, 0, 3), // fadd.s f3, f1, f2
            enc_fp(0x04, 1, 2, 0, 4), // fsub.s f4, f2, f1
            enc_fp(0x08, 2, 1, 0, 5), // fmul.s f5, f1, f2
            enc_fp(0x0c, 1, 2, 0, 6), // fdiv.s f6, f2, f1
            enc_fp(0x2c, 0, 2, 0, 7), // fsqrt.s f7, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, 2.25);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 3.75);
        assert_eq!(cpu.f32_of(4), 0.75);
        assert_eq!(cpu.f32_of(5), 3.375);
        assert_eq!(cpu.f32_of(6), 1.5);
        assert_eq!(cpu.f32_of(7), 1.5);
        assert_eq!(fflags(&cpu), 0);
        // FS marks dirty after FP arithmetic.
        assert_eq!(cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_FS_MASK, MSTATUS_FS_MASK);
    }

    #[test]
    fn f_arith_specials_and_fflags() {
        // (-0) + (-0) = -0; (+0) + (-0) = +0 (RNE).
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]);
        cpu.set_f32(1, -0.0);
        cpu.set_f32(2, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(cpu.f32_of(3).is_sign_negative() && cpu.f32_of(3) == 0.0);
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]);
        cpu.set_f32(1, 0.0);
        cpu.set_f32(2, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(!cpu.f32_of(3).is_sign_negative() && cpu.f32_of(3) == 0.0);
        // inf - inf = canonical NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x04, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::INFINITY);
        cpu.set_f32(2, f32::INFINITY);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // 1 / 0 = +inf + DZ; 0 / 0 = NaN + NV; sqrt(-1) = NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x0c, 2, 1, 0, 3)]);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), f32::INFINITY);
        assert_eq!(fflags(&cpu), 0x08);
        let mut cpu = cpu_with(&[enc_fp(0x0c, 2, 1, 0, 3)]);
        cpu.set_f32(1, 0.0);
        cpu.set_f32(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(cpu.f32_of(3).is_nan());
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x2c, 0, 1, 0, 3)]);
        cpu.set_f32(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // inf * 0 = NaN + NV; signaling NaN -> canonical NaN + NV;
        // quiet NaN -> canonical NaN, no flag.
        let mut cpu = cpu_with(&[enc_fp(0x08, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::INFINITY);
        cpu.set_f32(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // signaling NaN
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7fc0_0001)); // quiet NaN, payload 1
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0);
        // 1e38 * 1e38 overflows to +inf: OF + NX.
        let mut cpu = cpu_with(&[enc_fp(0x08, 2, 1, 0, 3)]);
        cpu.set_f32(1, 1e38);
        cpu.set_f32(2, 1e38);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), f32::INFINITY);
        assert_eq!(fflags(&cpu), 0x04 | 0x01);
        // 2^-149 * 0.5 = 2^-150 underflows to +0 (ties to even): UF + NX.
        let mut cpu = cpu_with(&[enc_fp(0x08, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x0000_0001));
        cpu.set_f32(2, 0.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0);
        assert_eq!(fflags(&cpu), 0x02 | 0x01);
        // 1 / 3 is inexact: NX only.
        let mut cpu = cpu_with(&[enc_fp(0x0c, 2, 1, 0, 3)]);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 3.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), 1.0f32 / 3.0);
        assert_eq!(fflags(&cpu), 0x01);
    }

    #[test]
    fn fma_single_rounding() {
        // a=1.6875, b=0x3fdd1c50, c=-2^-100: a*b is exactly at an f32
        // midpoint (odd kept mantissa), so single rounding of (a*b+c)
        // goes DOWN to 0x403a8fe3 while double rounding (f64 then f32)
        // goes UP to 0x403a8fe4.
        let code = [
            enc_fma(0x43, 3, 2, 1, 0, 4), // fmadd.s f4, f1, f2, f3
            enc_fma(0x47, 3, 2, 1, 0, 5), // fmsub.s f5, f1, f2, f3
            enc_fma(0x4b, 3, 2, 1, 0, 6), // fnmsub.s f6, f1, f2, f3
            enc_fma(0x4f, 3, 2, 1, 0, 7), // fnmadd.s f7, f1, f2, f3
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.6875);
        cpu.set_f32(2, f32::from_bits(0x3fdd_1c50));
        cpu.set_f32(3, f32::from_bits(0x8d80_0000)); // -2^-100
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(4).to_bits(), 0x403a_8fe3); // single rounding
        assert_eq!(cpu.f32_of(5).to_bits(), 0x403a_8fe4); // just above midpoint
        assert_eq!(cpu.f32_of(6).to_bits(), 0xc03a_8fe4); // -(a*b)+c
        assert_eq!(cpu.f32_of(7).to_bits(), 0xc03a_8fe3); // -(a*b)-c
                                                          // The double-rounded value really does differ from fmadd's.
        let dbl = ((1.6875f64 * f32::from_bits(0x3fdd_1c50) as f64
            + f32::from_bits(0x8d80_0000) as f64) as f32)
            .to_bits();
        assert_eq!(dbl, 0x403a_8fe4);
        assert_ne!(cpu.f32_of(4).to_bits(), dbl);
        // Every result here is inexact (exact differs from the f32
        // result by 2^-100), so NX is set — single rounding is proven
        // by the bit patterns above, not by a zero fflags.
        assert_eq!(fflags(&cpu), 0x01);
    }

    #[test]
    fn f_conversions() {
        // FCVT.W.S, RNE ties-to-even: 2.5 -> 2, 3.5 -> 4, -2.5 -> -2.
        let code = [
            enc_fp(0x60, 0, 1, 0, 3), // fcvt.w.s x3, f1 (rm=RNE)
            enc_fp(0x60, 0, 1, 1, 4), // fcvt.w.s x4, f1 (rm=RTZ)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(4), 2);
        assert_eq!(fflags(&cpu), 0x01); // 2.5 -> 2 is inexact (NX)
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 3.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 4);
        assert_eq!(cpu.reg(4), 3);
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, -2.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), (-2i64) as u64);
        assert_eq!(cpu.reg(4), (-2i64) as u64);
        // 2.9: RNE -> 3, RTZ -> 2.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.9);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 3);
        assert_eq!(cpu.reg(4), 2);
        // Overflow / NaN saturate with NV: 1e30 -> i32::MAX, NaN -> i32::MAX.
        let mut cpu = cpu_with(&[enc_fp(0x60, 0, 1, 0, 3)]);
        cpu.set_f32(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), i32::MAX as i64 as u64);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x60, 0, 1, 0, 3)]);
        cpu.set_f32(1, f32::NAN);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), i32::MAX as i64 as u64);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.WU.S -1.0 -> 0 + NV (unsigned saturation of a
        // negative input is 0, not u32::MAX — Stage 2).
        let mut cpu = cpu_with(&[enc_fp(0x60, 1, 1, 0, 3)]);
        cpu.set_f32(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.L.S 2^62 exact; FCVT.LU.S 1e30 -> u64::MAX + NV.
        let mut cpu = cpu_with(&[enc_fp(0x60, 2, 1, 0, 3)]);
        cpu.set_f32(1, 4611686018427387904.0); // 2^62
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 1 << 62);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x60, 3, 1, 0, 3)]);
        cpu.set_f32(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), u64::MAX);
        assert_eq!(fflags(&cpu), 0x10);
        // Int -> float: 16777217 -> 16777216.0 + NX; -1 exact, no flag.
        let code = [
            enc_fp(0x68, 0, 1, 0, 3), // fcvt.s.w f3, x1
            enc_fp(0x68, 3, 2, 0, 4), // fcvt.s.lu f4, x2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 16_777_217);
        cpu.set_reg(2, u64::MAX);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 16_777_216.0);
        assert_eq!(cpu.f32_of(4), 18446744073709551616.0); // 2^64
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x68, 0, 1, 0, 3)]);
        cpu.set_reg(1, (-1i64) as u64);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), -1.0);
        assert_eq!(fflags(&cpu), 0);
    }

    #[test]
    fn f_comparisons_and_fclass() {
        let code = [
            enc_fp(0x50, 2, 1, 2, 3), // feq x3, f1, f2
            enc_fp(0x50, 2, 1, 1, 4), // flt x4, f1, f2
            enc_fp(0x50, 2, 1, 0, 5), // fle x5, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, 1.5);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 1); // eq
        assert_eq!(cpu.reg(4), 0); // lt
        assert_eq!(cpu.reg(5), 1); // le
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, 2.25);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(cpu.reg(4), 1);
        assert_eq!(cpu.reg(5), 1);
        // NaN compares false. FLE/FLT are signaling (any NaN sets
        // NV); FEQ is quiet (NV only for a signaling NaN), so a
        // quiet NaN still sets NV here because FLT/FLE ran too.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 0, 0));
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // sNaN
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 0, 0));
        assert_eq!(fflags(&cpu), 0x10);
        // FEQ alone with a quiet NaN sets no flag.
        let mut cpu = cpu_with(&[enc_fp(0x50, 2, 1, 2, 3)]);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(fflags(&cpu), 0);
        // FLEQ/FLTQ (Zfa) are quiet: a quiet NaN sets no flag,
        // a signaling NaN sets NV.
        let qcode = [
            enc_fp(0x50, 2, 1, 4, 3), // fleq x3, f1, f2
            enc_fp(0x50, 2, 1, 5, 4), // fltq x4, f1, f2
        ];
        let mut cpu = cpu_with(&qcode);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4)), (0, 0));
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&qcode);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // sNaN
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4)), (0, 0));
        assert_eq!(fflags(&cpu), 0x10);
        // FCLASS.S across all ten classes.
        let cases: [(u32, u64); 10] = [
            (0xff80_0000, 1),      // -inf
            (0xbf80_0000, 1 << 1), // -normal
            (0x8000_0001, 1 << 2), // -subnormal
            (0x8000_0000, 1 << 3), // -0
            (0x0000_0000, 1 << 4), // +0
            (0x0000_0001, 1 << 5), // +subnormal
            (0x3f80_0000, 1 << 6), // +normal
            (0x7f80_0000, 1 << 7), // +inf
            (0x7f80_0001, 1 << 8), // signaling NaN
            (0x7fc0_0000, 1 << 9), // quiet NaN
        ];
        for (bits, want) in cases {
            // FCLASS.S is funct3 1, rs2 0 (Stage 2: rs2 1 here
            // before was a reserved encoding, not FCLASS).
            let mut cpu = cpu_with(&[enc_fp(0x70, 0, 1, 1, 3)]);
            cpu.set_f32(1, f32::from_bits(bits));
            assert_eq!(cpu.step(), StepOutcome::Ran);
            assert_eq!(cpu.reg(3), want, "fclass of {bits:#x}");
        }
    }

    #[test]
    fn f_sign_injection_min_max() {
        // FSGNJ takes f2's sign, FSGNJN its opposite, FSGNJX the xor.
        let code = [
            enc_fp(0x10, 2, 1, 0, 3), // fsgnj f3, f1, f2
            enc_fp(0x10, 2, 1, 1, 4), // fsgnjn f4, f1, f2
            enc_fp(0x10, 2, 1, 2, 5), // fsgnjx f5, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, -2.25);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3).to_bits(), 0xbfc0_0000); // -1.5
        assert_eq!(cpu.f32_of(4).to_bits(), 0x3fc0_0000); // +1.5
        assert_eq!(cpu.f32_of(5).to_bits(), 0xbfc0_0000); // signs differ
                                                          // FSGNJ preserves a NaN payload (bit op, no canonicalization).
        let mut cpu = cpu_with(&[enc_fp(0x10, 2, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7fc0_0001));
        cpu.set_f32(2, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.fregs[3], 0xffff_ffff_ffc0_0001);
        assert_eq!(fflags(&cpu), 0);
        // FMIN/FMAX with NaN: the non-NaN operand wins; both NaN gives
        // the canonical NaN; sNaN gives NV + canonical NaN.
        let code = [
            enc_fp(0x14, 2, 1, 0, 3), // fmin f3, f1, f2
            enc_fp(0x14, 2, 1, 1, 4), // fmax f4, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 1.0);
        assert_eq!(cpu.f32_of(4), 1.0);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, f32::NAN);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(cpu.f32_of(4).to_bits(), 0x7fc0_0000);
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // sNaN
        cpu.set_f32(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        // A signaling NaN sets NV but FMIN/FMAX still return the
        // other operand (Stage 2: the old code gave canonical NaN).
        assert_eq!(cpu.f32_of(3).to_bits(), 0x3f80_0000);
        assert_eq!(cpu.f32_of(4).to_bits(), 0x3f80_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // Signed zeros: FMIN(-0, +0) = -0, FMAX(-0, +0) = +0.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, -0.0);
        cpu.set_f32(2, 0.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x8000_0000);
        assert_eq!(cpu.f32_of(4).to_bits(), 0x0000_0000);
        // Plain values.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        cpu.set_f32(2, 2.25);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 1.5);
        assert_eq!(cpu.f32_of(4), 2.25);
    }

    #[test]
    fn f_fflags_accumulate_and_frm_dyn() {
        // DZ then OF+NX accumulate in fcsr (0x08 | 0x04 | 0x01).
        let code = [
            enc_fp(0x0c, 2, 1, 0, 3), // fdiv.s f3, f1, f2 (1/0 -> DZ)
            enc_fp(0x08, 5, 4, 0, 6), // fmul.s f6, f4, f5 (1e38^2 -> OF+NX)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 0.0);
        cpu.set_f32(4, 1e38);
        cpu.set_f32(5, 1e38);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(fflags(&cpu), 0x08 | 0x04 | 0x01);
        // rm=7 (DYN) takes frm: frm=1 (RTZ) truncates 2.9 -> 2, while
        // rm=0 (RNE) rounds 2.9 -> 3.
        let code = [
            enc_fp(0x60, 0, 1, 7, 3), // fcvt.w.s x3, f1 (rm=DYN)
            enc_fp(0x60, 0, 1, 0, 4), // fcvt.w.s x4, f1 (rm=RNE)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.9);
        cpu.csrs.write(CSR_FRM, 1);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(4), 3);
        // frm=0 + DYN behaves as RNE.
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.9);
        cpu.csrs.write(CSR_FRM, 0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 3);
    }

    #[test]
    fn f_nan_boxing_roundtrip() {
        // FMV.W.X -> FADD.S -> FMV.X.W: 1.5 + 1.5 = 3.0, NaN-boxed
        // in the fregs throughout.
        let code = [
            enc_fp(0x78, 0, 1, 0, 1), // fmv.w.x f1, x1
            enc_fp(0x00, 1, 1, 0, 2), // fadd.s f2, f1, f1
            enc_fp(0x70, 0, 2, 0, 2), // fmv.x.w x2, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 0x3fc0_0000); // 1.5f bits
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.fregs[1], 0xffff_ffff_3fc0_0000);
        assert_eq!(cpu.fregs[2], 0xffff_ffff_4040_0000); // 3.0f, boxed
        assert_eq!(cpu.reg(2), 0x4040_0000);
        // A quiet NaN survives FMV.W.X and canonicalizes on FADD.
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 0xffff_ffff); // qNaN bits 0xffffffff
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.fregs[2], 0xffff_ffff_7fc0_0000);
        assert_eq!(fflags(&cpu), 0);
        // FMV.X.W sign-extends the low 32 bits (-0.0 -> 0xffff...80000000).
        let mut cpu = cpu_with(&[enc_fp(0x70, 0, 1, 0, 2)]);
        cpu.set_f32(1, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0xffff_ffff_8000_0000);
    }

    #[test]
    fn f_load_store_roundtrip_and_misaligned_trap() {
        let code = [
            enc_u(0x2, 10, 0x37), // lui x10, 0x2 -> 0x2000
            enc_fsw(0, 1, 10),    // fsw f1, 0(x10)
            enc_flw(0, 10, 2),    // flw f2, 0(x10)
            enc_fsw(4, 1, 10),    // fsw f1, 4(x10)
            enc_flw(4, 10, 3),    // flw f3, 4(x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.5);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(2), 1.5);
        assert_eq!(cpu.f32_of(3), 1.5);
        assert_eq!(cpu.bus.read_u32(0x2000), Ok(0x3fc0_0000));
        assert_eq!(cpu.bus.read_u32(0x2004), Ok(0x3fc0_0000));
        // Misaligned FLW / FSW trap with the faulting address.
        let mut cpu = cpu_with(&[enc_u(0x2, 10, 0x37), enc_flw(2, 10, 2)]);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2002))
        );
        let mut cpu = cpu_with(&[enc_u(0x2, 10, 0x37), enc_fsw(2, 1, 10)]);
        cpu.set_f32(1, 1.5);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
    }

    #[test]
    fn fsw_stores_raw_low_bits_of_non_nanboxed_register() {
        // riscv-tests ldst test 3 (Stage 2 regression): fld
        // loads a double (not NaN-boxed), and fsw stores its
        // raw low 32 bits — not the canonical NaN that a value
        // read (f32_of) would give.
        let code = [
            enc_u(0x2, 10, 0x37), // lui x10, 0x2 -> 0x2000
            enc_fsw(0, 2, 10),    // fsw f2, 0(x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(2, f64::from_bits(0x4000_0000_bf80_0000));
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.bus.read_u32(0x2000), Ok(0xbf80_0000));
    }

    #[test]
    fn fmvdx_moves_bits() {
        // FMV.D.X (funct7 0x79, rs2 0) exists: it moves the 64
        // integer bits into the FP register, no conversion.
        // (Stage 2: the old code rejected it as illegal, which
        // broke riscv-tests fclass/fcvt/move.)
        let mut cpu = cpu_with(&[enc_fp(0x79, 0, 2, 0, 1)]);
        cpu.set_reg(2, 0xfff0_0000_0000_0000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(1).to_bits(), 0xfff0_0000_0000_0000);
        // The reserved rs2=2 form of funct7 0x79 still traps.
        let mut cpu = cpu_with(&[enc_fp(0x79, 2, 2, 0, 1)]);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_fp(0x79, 2, 2, 0, 1) as u64
            ))
        );
    }

    #[test]
    fn fcvt_int_directed_rounding() {
        // FCVT.W.S / FCVT.W.D honour all five rounding modes, not
        // just RNE/RTZ: 2.5 -> RNE 2, RTZ 2, RDN 2, RUP 3, RMM 3;
        // -2.5 -> RNE -2, RTZ -2, RDN -3, RUP -2, RMM -3.
        for (rm, pos, neg) in [
            (0u32, 2u64, (-2i64) as u64),
            (1, 2, (-2i64) as u64),
            (2, 2, (-3i64) as u64),
            (3, 3, (-2i64) as u64),
            (4, 3, (-3i64) as u64),
        ] {
            let code = [
                enc_fp(0x60, 0, 1, rm, 3), // fcvt.w.s x3, f1
                enc_fp(0x60, 0, 2, rm, 4), // fcvt.w.s x4, f2
            ];
            let mut cpu = cpu_with(&code);
            cpu.set_f32(1, 2.5);
            cpu.set_f32(2, -2.5);
            assert_eq!(cpu.run(2), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.reg(3), pos, "rm={rm} +2.5");
            assert_eq!(cpu.reg(4), neg, "rm={rm} -2.5");
        }
        // DYN with frm=RUP rounds up.
        let code = [enc_fp(0x60, 0, 1, 7, 3)];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 2.1);
        cpu.csrs.write(CSR_FRM, 3);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 3);
    }

    #[test]
    fn fp_arith_directed_rounding() {
        // FADD.S exact midpoint 1.0 + 2^-24: RNE/RTZ/RDN keep
        // 1.0, RUP/RMM step to 1.0 + 2^-23. Quarter-ulp
        // 1.0 + 2^-25: only RUP steps. Negative mirrors for RDN.
        for (rm, want) in [
            (0u32, 1.0f32),
            (1, 1.0),
            (2, 1.0),
            (3, 1.0 + f32::EPSILON),
            (4, 1.0 + f32::EPSILON),
        ] {
            let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, rm, 3)]); // fadd.s f3, f1, f2
            cpu.set_f32(1, 1.0);
            cpu.set_f32(2, 2f32.powi(-24));
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f32_of(3), want, "rm={rm} midpoint");
            assert_eq!(fflags(&cpu), FF_NX, "rm={rm}");
        }
        for (rm, want) in [
            (0u32, 1.0f32),
            (1, 1.0),
            (2, 1.0),
            (3, 1.0 + f32::EPSILON),
            (4, 1.0),
        ] {
            let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, rm, 3)]);
            cpu.set_f32(1, 1.0);
            cpu.set_f32(2, 2f32.powi(-25));
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f32_of(3), want, "rm={rm} quarter-ulp");
        }
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 2, 3)]); // RDN
        cpu.set_f32(1, -1.0);
        cpu.set_f32(2, -2f32.powi(-25));
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), -1.0 - f32::EPSILON);

        // FDIV.D 1/3 and FSQRT.S 2: RUP/RDN bracket the RNE
        // result by one ulp, RTZ truncates toward zero.
        let mut results = Vec::new();
        for rm in 0..5u32 {
            let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, rm, 3)]); // fdiv.d f3, f1, f2
            cpu.set_f64(1, 1.0);
            cpu.set_f64(2, 3.0);
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            results.push(cpu.f64_of(3));
        }
        assert_eq!(results[3], results[2].next_up()); // RUP = RDN + 1 ulp
        assert!(results[0] == results[2] || results[0] == results[3]); // RNE is one end
        assert_eq!(results[1], results[2]); // RTZ = RDN for positive
        assert_eq!(results[4], results[0]); // no tie: RMM = RNE
        let mut cpu = cpu_with(&[enc_fp(0x2c, 0, 1, 3, 3)]); // fsqrt.s f3, f1 (RUP)
        cpu.set_f32(1, 2.0);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 2f32.sqrt().next_up());
        let mut cpu = cpu_with(&[enc_fp(0x2d, 0, 1, 2, 3)]); // fsqrt.d f3, f1 (RDN)
        cpu.set_f64(1, 2.0);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 2f64.sqrt().next_down());

        // Overflow: MAX + MAX under RTZ/RDN delivers MAX with
        // OF|NX; MAX + half-ulp (exact midpoint to infinity)
        // under RTZ delivers MAX with NX only; RNE/RMM/RUP give
        // infinity with OF|NX.
        for (b, rm, want, flags) in [
            (f32::MAX, 1u32, f32::MAX, FF_OF | FF_NX),
            (f32::MAX, 2, f32::MAX, FF_OF | FF_NX),
            (f32::MAX, 0, f32::INFINITY, FF_OF | FF_NX),
            (2f32.powi(103), 1, f32::MAX, FF_NX),
            (2f32.powi(103), 0, f32::INFINITY, FF_OF | FF_NX),
            (2f32.powi(103), 4, f32::INFINITY, FF_OF | FF_NX),
            (2f32.powi(103), 3, f32::INFINITY, FF_OF | FF_NX),
        ] {
            let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, rm, 3)]);
            cpu.set_f32(1, f32::MAX);
            cpu.set_f32(2, b);
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f32_of(3), want, "rm={rm} b={b:e}");
            assert_eq!(fflags(&cpu), flags, "rm={rm} b={b:e}");
        }
        // Same for D: MAX + MAX under RTZ.
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 1, 3)]); // fadd.d RTZ
        cpu.set_f64(1, f64::MAX);
        cpu.set_f64(2, f64::MAX);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), f64::MAX);
        assert_eq!(fflags(&cpu), FF_OF | FF_NX);

        // Underflow tie: min-subnormal * 0.5 is exactly half the
        // smallest subnormal: RNE/RTZ/RDN give +0, RUP/RMM the
        // smallest subnormal, all UF|NX. Negative: RDN/RMM step.
        let min_sub = f32::from_bits(1);
        for (a, rm, want) in [
            (min_sub, 0u32, 0.0f32),
            (min_sub, 1, 0.0),
            (min_sub, 2, 0.0),
            (min_sub, 3, min_sub),
            (min_sub, 4, min_sub),
            (-min_sub, 2, -min_sub),
            (-min_sub, 3, -0.0),
            (-min_sub, 4, -min_sub),
        ] {
            let mut cpu = cpu_with(&[enc_fp(0x08, 2, 1, rm, 3)]); // fmul.s
            cpu.set_f32(1, a);
            cpu.set_f32(2, 0.5);
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f32_of(3).to_bits(), want.to_bits(), "rm={rm} a={a:e}");
            assert_eq!(fflags(&cpu), FF_UF | FF_NX, "rm={rm}");
        }

        // FMADD.D with a far-tiny addend: 2^-600 * 2^-600 + 1 is
        // 1 + 2^-1200 exactly; RUP steps one ulp, RNE/RMM stay.
        for (rm, want) in [(0u32, 1.0f64), (3, 1.0 + f64::EPSILON), (4, 1.0), (2, 1.0)] {
            let mut cpu = cpu_with(&[enc_fma(0x43, 3, 2, 1, rm, 4) | (1 << 25)]); // fmadd.d f4, f1, f2, f3
            cpu.set_f64(1, 2f64.powi(-600));
            cpu.set_f64(2, 2f64.powi(-600));
            cpu.set_f64(3, 1.0);
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f64_of(4), want, "rm={rm} fmadd tiny");
        }
        // FMADD.D exact midpoint: (1 + 2^-52) * 1 - 2^-53 is
        // halfway between 1.0 (even) and 1 + 2^-52: RNE gives
        // 1.0, RMM/RUP give 1 + 2^-52, RTZ/RDN give 1.0.
        for (rm, want) in [
            (0u32, 1.0f64),
            (1, 1.0),
            (2, 1.0),
            (3, 1.0 + f64::EPSILON),
            (4, 1.0 + f64::EPSILON),
        ] {
            let mut cpu = cpu_with(&[enc_fma(0x47, 3, 2, 1, rm, 4) | (1 << 25)]); // fmsub.d f4, f1, f2, f3
            cpu.set_f64(1, 1.0 + f64::EPSILON);
            cpu.set_f64(2, 1.0);
            cpu.set_f64(3, 2f64.powi(-53));
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f64_of(4), want, "rm={rm} fmadd midpoint");
        }
        // FMADD.S directed: 1*1 + 2^-25 under RUP steps.
        let mut cpu = cpu_with(&[enc_fma(0x43, 3, 2, 1, 3, 4)]);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 1.0);
        cpu.set_f32(3, 2f32.powi(-25));
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(4), 1.0 + f32::EPSILON);
    }

    #[test]
    fn fp_convert_directed_rounding() {
        // FCVT.S.D midpoint 1.0 + 2^-24 (f64): RNE/RTZ/RDN give
        // 1.0, RUP/RMM give 1.0 + 2^-23.
        for (rm, want) in [
            (0u32, 1.0f32),
            (1, 1.0),
            (2, 1.0),
            (3, 1.0 + f32::EPSILON),
            (4, 1.0 + f32::EPSILON),
        ] {
            let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, rm, 3)]); // fcvt.s.d f3, f1
            cpu.set_f64(1, 1.0 + 2f64.powi(-24));
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f32_of(3), want, "rm={rm} fcvt.s.d");
            assert_eq!(fflags(&cpu), FF_NX, "rm={rm}");
        }
        // FCVT.S.D overflow: 1e300 under RTZ gives MAX OF|NX,
        // under RNE infinity OF|NX. Underflow: 1e-320 under RUP
        // gives the smallest f32 subnormal UF|NX, RNE gives 0.
        let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, 1, 3)]);
        cpu.set_f64(1, 1e300);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), f32::MAX);
        assert_eq!(fflags(&cpu), FF_OF | FF_NX);
        let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, 3, 3)]); // RUP
        cpu.set_f64(1, 1e-320);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3).to_bits(), 1);
        assert_eq!(fflags(&cpu), FF_UF | FF_NX);

        // FCVT.S.L tie and just-above-tie at 2^60 (f32 spacing
        // 2^37 there): tie RNE stays, RMM/RUP step; +1 above the
        // tie RNE steps too (an f64 intermediate would lose the
        // +1 and double-round back down).
        let base = 1u64 << 60;
        let tie = base + (1 << 36);
        for (x, rm, want) in [
            (tie, 0u32, base),
            (tie, 4, base + (1 << 37)),
            (tie, 1, base),
            (tie + 1, 0, base + (1 << 37)),
            (tie + 1, 1, base),
        ] {
            let mut cpu = cpu_with(&[enc_fp(0x68, 2, 1, rm, 3)]); // fcvt.s.l f3, x1
            cpu.set_reg(1, x);
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f32_of(3) as u64, want, "rm={rm} x={x:#x}");
            assert_eq!(fflags(&cpu), FF_NX, "rm={rm}");
        }
        // FCVT.D.LU directed: u64::MAX RNE gives 2^64, RTZ/RDN
        // give 2^64 - 1024 (one ulp below), RUP gives 2^64.
        for (rm, want) in [
            (0u32, 18446744073709551616.0f64),
            (1, 18446744073709549568.0),
            (2, 18446744073709549568.0),
            (3, 18446744073709551616.0),
        ] {
            let mut cpu = cpu_with(&[enc_fp(0x69, 3, 1, rm, 3)]); // fcvt.d.lu f3, x1
            cpu.set_reg(1, u64::MAX);
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f64_of(3), want, "rm={rm} fcvt.d.lu");
            assert_eq!(fflags(&cpu), FF_NX, "rm={rm}");
        }

        // FCVT.H.S: 2^-25 is exactly half the smallest half
        // subnormal: RNE gives +0, RUP/RMM the smallest
        // subnormal, all UF|NX. 65520 is the overflow midpoint:
        // RNE/RMM/RUP infinity OF|NX, RTZ MAX(0x7bff) NX only.
        for (a, rm, want, flags) in [
            (2f32.powi(-25), 0u32, 0x0000u16, FF_UF | FF_NX),
            (2f32.powi(-25), 3, 0x0001, FF_UF | FF_NX),
            (2f32.powi(-25), 4, 0x0001, FF_UF | FF_NX),
            (65520.0, 0, 0x7c00, FF_OF | FF_NX),
            (65520.0, 4, 0x7c00, FF_OF | FF_NX),
            (65520.0, 1, 0x7bff, FF_NX),
            (70000.0, 1, 0x7bff, FF_OF | FF_NX),
            (70000.0, 2, 0x7bff, FF_OF | FF_NX),
            (-70000.0, 3, 0xfbff, FF_OF | FF_NX),
        ] {
            let mut cpu = cpu_with(&[enc_fp(0x22, 0, 1, rm, 3)]); // fcvt.h.s f3, f1
            cpu.set_f32(1, a);
            assert_eq!(cpu.run(1), RunOutcome::Completed, "rm={rm}");
            assert_eq!(cpu.f16_of(3), want, "rm={rm} a={a}");
            assert_eq!(fflags(&cpu), flags, "rm={rm} a={a}");
        }
        // FCVT.H.D no double rounding: 1 + 2^-11 + 2^-40 is just
        // above the half midpoint 1 + 2^-11, so RNE gives
        // 1 + 2^-10 (0x3c01); an f32 intermediate would land
        // exactly on the midpoint and tie-to-even back to 1.0.
        let mut cpu = cpu_with(&[enc_fp(0x22, 1, 1, 0, 3)]); // fcvt.h.d f3, f1
        cpu.set_f64(1, 1.0 + 2f64.powi(-11) + 2f64.powi(-40));
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.f16_of(3), 0x3c01);
    }

    #[test]
    fn vector_fp_directed_rounding() {
        // vfadd.vv e32 under frm=RUP: 1.0 + 2^-25 steps one ulp
        // and sets NX; under frm=RNE it stays and still sets NX.
        for (frm, want) in [(3u64, 1.0f32 + f32::EPSILON), (0, 1.0)] {
            let code = [
                enc_vsetvli(5, 0, 16),               // e32, vl 4
                enc_vop(0b000000, 1, true, 1, 3, 2), // vfadd.vv v1, v2, v3
            ];
            let mut cpu = cpu_vec(&code);
            cpu.csrs.write(CSR_FRM, frm);
            for i in 0..4u64 {
                cpu.vec.set_elem(2, 4, i, 1.0f32.to_bits() as u64);
                cpu.vec.set_elem(3, 4, i, 2f32.powi(-25).to_bits() as u64);
            }
            assert_eq!(cpu.run(2), RunOutcome::Completed, "frm={frm}");
            assert_eq!(
                f32::from_bits(cpu.vec.elem(1, 4, 0) as u32),
                want,
                "frm={frm}"
            );
            assert_eq!(fflags(&cpu), FF_NX, "frm={frm}");
        }
        // vfadd.vv e16 under frm=RUP: 1.0 + 2^-12 (quarter ulp)
        // steps to 1.0 + 2^-10 (0x3c01).
        let code = [
            enc_vsetvli(5, 0, 8),                // e16, vl 8
            enc_vop(0b000000, 1, true, 1, 3, 2), // vfadd.vv v1, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        cpu.csrs.write(CSR_FRM, 3);
        for i in 0..8u64 {
            cpu.vec.set_elem(2, 2, i, 0x3c00); // 1.0
            cpu.vec.set_elem(3, 2, i, 0x0c00); // 2^-12
        }
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 2, 0), 0x3c01);
        assert_eq!(fflags(&cpu), FF_NX);
        // vfsqrt.v e32 under frm=RUP: sqrt(2) steps up.
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b010011, 1, true, 1, 0, 2), // vfsqrt.v v1, v2
        ];
        let mut cpu = cpu_vec(&code);
        cpu.csrs.write(CSR_FRM, 3);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, 2.0f32.to_bits() as u64);
        }
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(
            f32::from_bits(cpu.vec.elem(1, 4, 0) as u32),
            2f32.sqrt().next_up()
        );
        assert_eq!(fflags(&cpu), FF_NX);
        // vfcvt.xu.f.v e32 under frm=RUP: 2.1 -> 3 with NX;
        // under frm=RTZ (via the .rtz form, vs1=6) -> 2.
        for (vs1, frm, want) in [(0u32, 3u64, 3u64), (6, 3, 2), (0, 0, 2)] {
            let code = [
                enc_vsetvli(5, 0, 16),
                enc_vop(0b010010, 1, true, 1, vs1, 2), // vfcvt.xu.f.v v1, v2
            ];
            let mut cpu = cpu_vec(&code);
            cpu.csrs.write(CSR_FRM, frm);
            for i in 0..4u64 {
                cpu.vec.set_elem(2, 4, i, 2.1f32.to_bits() as u64);
            }
            assert_eq!(cpu.run(2), RunOutcome::Completed, "vs1={vs1} frm={frm}");
            assert_eq!(cpu.vec.elem(1, 4, 0), want, "vs1={vs1} frm={frm}");
            assert_eq!(fflags(&cpu), FF_NX, "vs1={vs1} frm={frm}");
        }
        // vfncvt.rod.f.f.w (sew e32, source f64): the midpoint
        // 1 + 2^-24 rounds to the odd neighbour 1 + 2^-23, and
        // 1 + 3*2^-24 (midpoint above the odd neighbour) also
        // rounds to 1 + 2^-23, both NX.
        for a in [1.0 + 2f64.powi(-24), 1.0 + 3.0 * 2f64.powi(-24)] {
            let code = [
                enc_vsetvli(5, 0, 16),
                enc_vop(0b010010, 1, true, 1, 21, 2), // vfncvt.rod.f.f.w v1, v2
            ];
            let mut cpu = cpu_vec(&code);
            for i in 0..4u64 {
                cpu.vec.set_elem(2, 8, i, a.to_bits());
            }
            assert_eq!(cpu.run(2), RunOutcome::Completed);
            assert_eq!(
                f32::from_bits(cpu.vec.elem(1, 4, 0) as u32),
                1.0 + f32::EPSILON,
                "a={a}"
            );
            assert_eq!(fflags(&cpu), FF_NX, "a={a}");
        }
    }

    #[test]
    fn reserved_dyn_rounding_mode_traps() {
        // frm = 5 (reserved): a DYN-rm FP op traps illegal, a
        // static-rm op and a non-rounding op still execute.
        let dyn_add = enc_fp(0x00, 2, 1, 7, 3); // fadd.s f3, f1, f2 (DYN)
        let mut cpu = cpu_with(&[dyn_add]);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 2.0);
        cpu.csrs.write(CSR_FRM, 5);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, dyn_add as u64))
        );
        let code = [
            enc_fp(0x00, 2, 1, 0, 3), // fadd.s (RNE)
            enc_fp(0x14, 2, 1, 0, 4), // fmin.s f4, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f32(1, 1.0);
        cpu.set_f32(2, 2.0);
        cpu.csrs.write(CSR_FRM, 7);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 3.0);
        // Vector FP arithmetic rounds per frm: frm = 6 traps.
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b000000, 1, true, 1, 3, 2), // vfadd.vv v1, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        cpu.csrs.write(CSR_FRM, 6);
        assert_eq!(cpu.run(1), RunOutcome::Completed); // vsetvli
        assert!(matches!(cpu.step(), StepOutcome::Trapped(_)));
    }

    // ------------------------------------------------------------------
    // Round 6a: trap machinery, interrupts, WFI, Sv39 integration
    // ------------------------------------------------------------------

    /// MRET / SRET / WFI / SFENCE.VMA encodings (SYSTEM, funct3 0).
    const MRET: u32 = 0x3020_0073;
    const SRET: u32 = 0x1020_0073;
    const WFI: u32 = 0x1050_0073;
    const SFENCE_VMA: u32 = 0x1200_0073;

    #[test]
    fn trap_entry_m_mode_direct() {
        // M-mode, MIE=1, mtvec direct 0x8000: an illegal instruction
        // writes mepc/mcause/mtval, saves MPP=M and MPIE=1, clears
        // MIE, and jumps to the handler. The faulting instruction
        // does not retire.
        let bad_fp = enc_fp(0x79, 2, 2, 0, 1);
        let mut cpu = cpu_with(&[bad_fp]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, bad_fp as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 2);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), bad_fp as u64);
        assert_eq!(cpu.pc, 0x8000);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        let ms = cpu.csrs.raw(CSR_MSTATUS);
        assert_eq!(ms & MSTATUS_MPP_MASK, 3u64 << MSTATUS_MPP_SHIFT);
        assert_ne!(ms & MSTATUS_MPIE, 0);
        assert_eq!(ms & MSTATUS_MIE, 0);
        assert_eq!(cpu.instret, 0);
    }

    #[test]
    fn trap_entry_from_s_saves_mpp() {
        // From S-mode with SIE=1: MPP=S, MPIE=old MIE (0 here), and
        // the S bits (SIE/SPIE/SPP) are untouched by an M trap.
        let bad_fp = enc_fp(0x79, 2, 2, 0, 1);
        let mut cpu = cpu_with(&[bad_fp]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_SIE);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, bad_fp as u64))
        );
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
        let ms = cpu.csrs.raw(CSR_MSTATUS);
        assert_eq!(ms & MSTATUS_MPP_MASK, 1u64 << MSTATUS_MPP_SHIFT);
        assert_eq!(ms & MSTATUS_MPIE, 0);
        assert_ne!(ms & MSTATUS_SIE, 0);
    }

    #[test]
    fn trap_vectored_tvec_only_for_interrupts() {
        // Vectored mtvec (mode 1): exceptions still go to the base...
        let bad_fp = enc_fp(0x79, 2, 2, 0, 1);
        let mut cpu = cpu_with(&[bad_fp]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000 | 1);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, bad_fp as u64))
        );
        assert_eq!(cpu.pc, 0x8000);
        // ...but interrupts go to base + 4*cause.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000 | 1);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(7));
        assert_eq!(cpu.pc, 0x8000 + 4 * 7);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), (1u64 << 63) | 7);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000); // not yet executed
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0);
    }

    #[test]
    fn mret_restores_privilege_pc_and_mie() {
        // MPP=U, MPIE=1, MIE=0, mepc=0x2000: MRET returns to U at
        // 0x2000 with MIE=1, MPIE=1, MPP=U.
        let mut cpu = cpu_with(&[MRET]);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MPIE);
        cpu.csrs.raw_write(CSR_MEPC, 0x2000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::User);
        assert_eq!(cpu.pc, 0x2000);
        let ms = cpu.csrs.raw(CSR_MSTATUS);
        assert_ne!(ms & MSTATUS_MIE, 0);
        assert_ne!(ms & MSTATUS_MPIE, 0);
        assert_eq!(ms & MSTATUS_MPP_MASK, 0);
        // MPP=S returns to S; MPIE=0 leaves MIE=0.
        let mut cpu = cpu_with(&[MRET]);
        cpu.csrs.raw_write(CSR_MSTATUS, 1u64 << MSTATUS_MPP_SHIFT);
        cpu.csrs.raw_write(CSR_MEPC, 0x3000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x3000);
        assert_eq!(cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_MIE, 0);
        // MRET from S-mode is an illegal instruction (taken to M).
        let mut cpu = cpu_with(&[MRET]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, MRET as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 2);
    }

    #[test]
    fn sret_restores_privilege_pc_and_sie() {
        // SPP=S, SPIE=1, SIE=0, sepc=0x3000: SRET returns to S at
        // 0x3000 with SIE=1, SPIE=1, SPP=U.
        let mut cpu = cpu_with(&[SRET]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs
            .raw_write(CSR_MSTATUS, MSTATUS_SPIE | (1u64 << MSTATUS_SPP_SHIFT));
        cpu.csrs.raw_write(CSR_SEPC, 0x3000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x3000);
        let ms = cpu.csrs.raw(CSR_MSTATUS);
        assert_ne!(ms & MSTATUS_SIE, 0);
        assert_ne!(ms & MSTATUS_SPIE, 0);
        assert_eq!(ms & (1 << MSTATUS_SPP_SHIFT), 0);
        // SPP=U returns to U.
        let mut cpu = cpu_with(&[SRET]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_SEPC, 0x4000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::User);
        assert_eq!(cpu.pc, 0x4000);
        // SRET from U-mode is an illegal instruction.
        let mut cpu = cpu_with(&[SRET]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, SRET as u64))
        );
    }

    #[test]
    fn fs_off_traps_fp_instructions() {
        // Stage 2: FP instructions were never gated on
        // mstatus.FS, so riscv-tests csr test 13 (fsw with FS
        // off must not store) stored 0.0 into fsw_data.
        let mut cpu = cpu_with(&[enc_fp(0x00, 2, 1, 0, 3)]); // fadd.s f3, f1, f2
        cpu.csrs.raw_write(CSR_MSTATUS, 0); // FS=Off
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_fp(0x00, 2, 1, 0, 3) as u64
            ))
        );
        // An FP CSR read with FS off traps too (mtval is the
        // faulting instruction word).
        let mut cpu = cpu_with(&[enc_i(0x001, 0, 2, 5, 0x73)]); // csrr t0, fflags
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0x001, 0, 2, 5, 0x73) as u64
            ))
        );
    }

    #[test]
    fn f32_read_of_non_nanboxed_register_is_canonical_nan() {
        // Stage 2: f32_of returned the raw low 32 bits of a
        // non-NaN-boxed register; the spec reads the canonical
        // NaN there (riscv-tests move test 40: fsgnj.s on a
        // register filled by fmv.d.x with 0x7ffffffe12345678).
        let mut cpu = cpu_with(&[enc_fp(0x10, 2, 1, 0, 0)]); // fsgnj.s f0, f1, f2
        cpu.set_f64(1, f64::from_bits(0x7fff_fffe_1234_5678));
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.fregs[0], 0xffff_ffff_7fc0_0000); // boxed canonical NaN
                                                         // f32_of itself canonicalizes (compare bits: NaN != NaN).
        let mut cpu = cpu_with(&[0x0000_0013]);
        cpu.set_f64(1, f64::from_bits(0x7fff_fffe_1234_5678));
        assert_eq!(cpu.f32_of(1).to_bits(), 0x7fc0_0000);
        // FMV.X.H still moves the raw low 16 bits (a bit move,
        // not a value read).
        let mut cpu = cpu_with(&[enc_fp(0x72, 0, 1, 0, 2)]); // fmv.x.h x2, f1
        cpu.set_f64(1, f64::from_bits(0x0000_0000_0000_8000));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0xffff_ffff_ffff_8000); // sign-extended 0x8000
    }

    #[test]
    fn fcvt_unsigned_negative_saturates_to_zero() {
        // Stage 2: FCVT.WU/LU of a negative value returned the
        // max (0xffffffff / 0xffffffffffffffff); the spec
        // saturates unsigned conversions of negatives to 0
        // (riscv-tests fcvt_w test 12: fcvt.wu.d of -3.0).
        let mut cpu = cpu_with(&[enc_fp(0x61, 1, 1, 1, 2)]); // fcvt.wu.d x2, f1, rtz
        cpu.set_f64(1, -3.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0);
        assert_eq!(fflags(&cpu), FF_NV);
        // And the .S form.
        let mut cpu = cpu_with(&[enc_fp(0x60, 1, 1, 1, 2)]); // fcvt.wu.s x2, f1, rtz
        cpu.set_f32(1, -3.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0);
        assert_eq!(fflags(&cpu), FF_NV);
        // FCVT.LU.D of a negative value likewise gives 0.
        let mut cpu = cpu_with(&[enc_fp(0x61, 3, 1, 1, 2)]); // fcvt.lu.d x2, f1, rtz
        cpu.set_f64(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0);
        assert_eq!(fflags(&cpu), FF_NV);
    }

    #[test]
    fn fmin_fmax_signaling_nan_returns_other_operand() {
        // Stage 2: FMIN/FMAX with a signaling NaN returned the
        // canonical NaN; the spec sets NV and returns the other
        // operand (riscv-tests fmin test 20: fmax(1.0, sNaN)
        // must give 1.0 with NV set).
        let snan = f64::from_bits(0x7ff0_0000_0000_0001);
        let mut cpu = cpu_with(&[enc_fp(0x15, 2, 1, 1, 3)]); // fmax.d f3, f1, f2
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, snan);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), 1.0);
        assert_eq!(fflags(&cpu), FF_NV);
        // The .S form: fmin(-2.0, sNaN) gives -2.0 with NV.
        let snan_s = f32::from_bits(0x7f80_0001);
        let mut cpu = cpu_with(&[enc_fp(0x14, 2, 1, 0, 3)]); // fmin.s f3, f1, f2
        cpu.set_f32(1, -2.0);
        cpu.set_f32(2, snan_s);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), -2.0);
        assert_eq!(fflags(&cpu), FF_NV);
    }

    #[test]
    fn fcvtmod_out_of_range_sets_nv() {
        // Stage 2: FCVTMOD.W.D never set NV for out-of-range
        // finite values (riscv-tests fcvtmod test 8: 2^31 must
        // give NV with 0xffffffff80000000).
        let mut cpu = cpu_with(&[enc_fp(0x61, 8, 1, 1, 2)]); // fcvtmod.w.d x2, f1, rtz
        cpu.set_f64(1, 2_147_483_648.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0xffff_ffff_8000_0000);
        assert_eq!(fflags(&cpu), FF_NV);
        // In-range: -2^31 fits exactly, no NV, no NX.
        let mut cpu = cpu_with(&[enc_fp(0x61, 8, 1, 1, 2)]);
        cpu.set_f64(1, -2_147_483_648.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0xffff_ffff_8000_0000);
        assert_eq!(fflags(&cpu), 0);
    }

    #[test]
    fn data_privilege_mprv_uses_mpp() {
        // Stage 2: MPRV was unimplemented, so an M-mode guest
        // with MPRV=1/MPP=S accessed data bare.
        let mut cpu = cpu_with(&[0x0000_0013]); // nop
        assert_eq!(cpu.data_privilege(), 3);
        // MPRV=1, MPP=S: data privilege is S.
        cpu.csrs
            .raw_write(CSR_MSTATUS, MSTATUS_MPRV | (1 << MSTATUS_MPP_SHIFT));
        assert_eq!(cpu.data_privilege(), 1);
        // MPRV=1, MPP=U: data privilege is U.
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MPRV);
        assert_eq!(cpu.data_privilege(), 0);
        // MPRV=1, MPP=2 (reserved): reads as U, matching mret.
        cpu.csrs
            .raw_write(CSR_MSTATUS, MSTATUS_MPRV | (2 << MSTATUS_MPP_SHIFT));
        assert_eq!(cpu.data_privilege(), 0);
        // MPRV=1 but in S-mode: MPRV only applies in M-mode.
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs
            .raw_write(CSR_MSTATUS, MSTATUS_MPRV | (1 << MSTATUS_MPP_SHIFT));
        assert_eq!(cpu.data_privilege(), 1);
    }

    #[test]
    fn mprv_fetch_stays_bare_while_data_translates() {
        // Regression (riscv-tests napot test 1, si dirty step
        // budget): `sync_vm_state` pushed the MPRV effective
        // privilege as the bus's fetch privilege, so with
        // MPRV=1/MPP=S every M-mode instruction fetch was
        // translated through satp as S-mode. Code that is not
        // identity-mapped faulted on every fetch and the guest
        // crawled through its trap handler. Fetch must stay
        // bare in M-mode; only loads/stores use MPP.
        let build = |code: &[u32], leaf_flags: u64| {
            let mut phys = FlatMemory::new(0, 0x10000);
            let mut bytes = Vec::new();
            for w in code {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            assert!(phys.write_bytes(0x1000, &bytes));
            let w = |m: &mut FlatMemory, addr: u64, v: u64| {
                m.write_u64(addr, v).unwrap();
            };
            // VA 0x4000_0000 -> PA 0x2000; the code page at PA
            // 0x1000 is deliberately NOT mapped in satp.
            w(&mut phys, 0x3008, (6u64 << 10) | 1); // root[1] -> L1b
            w(&mut phys, 0x6000, (7u64 << 10) | 1); // L1b[0] -> L0b
            w(&mut phys, 0x7000, (2u64 << 10) | leaf_flags); // L0b[0] -> PA 0x2000
            w(&mut phys, 0x2000, 0x1234_5678_9abc_def0);
            let mut cpu = Cpu::new(Sv39Memory::new(phys));
            cpu.pc = 0x1000;
            cpu.csrs.raw_write(CSR_SATP, (8u64 << 60) | 3);
            cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
            cpu.csrs.apply_firmware_pmp();
            cpu.csrs
                .raw_write(CSR_MSTATUS, MSTATUS_MPRV | (1 << MSTATUS_MPP_SHIFT));
            cpu
        };
        // Load through the S-mode translation, then keep
        // fetching bare M-mode code afterwards.
        let mut cpu = build(
            &[
                enc_u(0x40000, 10, 0x37), // lui x10, 0x40000
                enc_i(0, 10, 3, 1, 0x03), // ld x1, 0(x10)
                enc_i(1, 1, 0, 2, 0x13),  // addi x2, x1, 1
            ],
            0xc7, // V|R|W|A|D
        );
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0x1234_5678_9abc_def0);
        assert_eq!(cpu.reg(2), 0x1234_5678_9abc_def1);
        // Svade: a store through a D=0 leaf faults (the
        // rv64si-p-dirty shape), taken to M with mtval = VA.
        let mut cpu = build(
            &[
                enc_u(0x40000, 10, 0x37), // lui x10, 0x40000
                enc_s(0, 1, 10, 3),       // sd x1, 0(x10)
            ],
            0x47, // V|R|W|A, D clear
        );
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::StorePageFault, 0x4000_0000))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 15);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0x4000_0000);
    }

    #[test]
    fn sdtrig_csrs_do_not_exist() {
        // Sdtrig is not implemented or advertised, so the
        // trigger CSRs trap as illegal instead of behaving as
        // plain storage that reads back whatever was written
        // (riscv-tests rv64mi-p-breakpoint test 2 is the
        // expected failure until Sdtrig is implemented).
        for csr in 0x7a0..=0x7a5u16 {
            let raw = enc_i(csr as i32, 0, 2, 1, 0x73); // csrr x1, csr
            let mut cpu = cpu_with(&[raw]);
            assert_eq!(
                cpu.step(),
                StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, raw as u64)),
                "csr {csr:#x} read"
            );
            let raw = enc_i(csr as i32, 1, 1, 0, 0x73); // csrw csr, x1
            let mut cpu = cpu_with(&[raw]);
            assert_eq!(
                cpu.step(),
                StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, raw as u64)),
                "csr {csr:#x} write"
            );
        }
    }

    #[test]
    fn tvm_traps_sfence_vma_and_satp_from_s() {
        // Stage 2: TVM was unenforced, so riscv-tests illegal
        // test 2 fell through past bad6's sfence.vma and bad7's
        // satp read instead of trapping.
        let mut cpu = cpu_with(&[SFENCE_VMA]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_TVM);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, SFENCE_VMA as u64))
        );
        // TVM=0: sfence.vma runs.
        let mut cpu = cpu_with(&[SFENCE_VMA]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // TVM=1: a satp read from S-mode traps (csrr t0, satp).
        // mtval is the faulting instruction word.
        let mut cpu = cpu_with(&[enc_i(0x180, 0, 2, 5, 0x73)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_TVM);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_i(0x180, 0, 2, 5, 0x73) as u64
            ))
        );
        // TVM=1 in M-mode: satp is still accessible.
        let mut cpu = cpu_with(&[enc_i(0x180, 0, 2, 5, 0x73)]);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_TVM);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(5), 0);
    }

    #[test]
    fn tsr_traps_sret_from_s() {
        // Stage 2: TSR was unenforced, so riscv-tests illegal
        // test 2 fell through past bad8's sret instead of trapping.
        let mut cpu = cpu_with(&[SRET]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_TSR);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, SRET as u64))
        );
        // TSR=0: sret runs.
        let mut cpu = cpu_with(&[SRET]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_SEPC, 0x4000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x4000);
    }

    #[test]
    fn delegation_to_s_mode() {
        // medeleg bit 2 (illegal instruction) set: an S-mode illegal
        // instruction traps to S (stvec), not M. The illegal
        // instruction is the reserved rs2=2 form of funct7 0x79.
        let bad_fp = enc_fp(0x79, 2, 2, 0, 1);
        let mut cpu = cpu_with(&[bad_fp]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MEDELEG, 1 << 2);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, bad_fp as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 2);
        assert_eq!(cpu.csrs.raw(CSR_STVAL), bad_fp as u64);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0); // M untouched
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        assert_ne!(cpu.csrs.raw(CSR_MSTATUS) & (1 << MSTATUS_SPP_SHIFT), 0); // SPP=S
                                                                             // Same trap with the medeleg bit clear goes to M.
        let mut cpu = cpu_with(&[bad_fp]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MEDELEG, 0);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, bad_fp as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
        // ECALL-U with medeleg bit 8 set traps to S (scause 8).
        let mut cpu = cpu_with(&[0x0000_0073]);
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_MEDELEG, 1 << 8);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallU));
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 8);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        // A delegated timer interrupt (mideleg bit 7) goes to S.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MIDELEG, 1 << 7);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_SIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(7));
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), (1u64 << 63) | 7);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
    }

    #[test]
    fn store_misaligned_delegated_to_s_with_handoff() {
        // Round 6 (Linux 7.4.0-rc6 faulted at 1.299B instructions,
        // pc=0, after a non-delegated trap in an on_each_cpu func):
        // a misaligned STORE in S-mode must trap to S (stvec), where
        // the OS's misaligned-store handler lives — not to M. The
        // handoff delegates medeleg bit 6 for exactly this reason:
        // this emulator has no M-mode misaligned emulation (real
        // OpenSBI emulates it in M-mode), so with bit 6 clear the
        // store traps to M with mtvec=0 and the guest dies at pc=0.
        let code = [
            enc_u(0x2, 10, 0x37),      // lui x10, 0x2
            enc_i(2, 10, 0, 10, 0x13), // addi x10, x10, 2 -> 0x2002
            enc_s(0, 1, 10, 3),        // sd x1, 0(x10) at 0x2002
        ];
        let mut cpu = cpu_with(&code);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.apply_handoff_delegation();
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1008);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 6);
        assert_eq!(cpu.csrs.raw(CSR_STVAL), 0x2002);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0); // M untouched
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        // Contrast: the old OpenSBI value (0xb109, bit 6 clear)
        // sends the same store to M — the exact failure mode.
        let mut cpu = cpu_with(&code);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MEDELEG, 0xb109);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2002))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1008);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
    }

    #[test]
    fn load_misaligned_delegated_to_s_with_handoff() {
        // Round 7: the round-6 fix (delegate bit 6, stores) did NOT
        // cover misaligned LOADS. Linux 7.4.0-rc6 re-faulted at the
        // same 1,299,170,682 instructions with `trap
        // LoadAddressMisaligned (tval 0xfffffc60000bc11) taken to
        // address 0`: the unaligned-access probe's `ld tmp, 1(&tmp)`
        // trapped to M because medeleg 0xb149 still left bit 4
        // clear — and 0xb109 never delegated bit 4 at all (its bits
        // are 0, 3, 8, 12, 13, 15; the old comment's "4, 8, 9, 11"
        // was a mis-decode). Same gap as stores: real OpenSBI
        // emulates misaligned loads in M-mode, this emulator does
        // not, so bit 4 must be delegated to the OS's S-mode
        // handler like bit 6. Mirror of the store test above.
        let code = [
            enc_u(0x2, 10, 0x37),      // lui x10, 0x2
            enc_i(2, 10, 0, 10, 0x13), // addi x10, x10, 2 -> 0x2002
            enc_i(0, 10, 3, 1, 0x03),  // ld x1, 0(x10) at 0x2002
        ];
        let mut cpu = cpu_with(&code);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.apply_handoff_delegation();
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2002))
        );
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x1008);
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 4);
        assert_eq!(cpu.csrs.raw(CSR_STVAL), 0x2002);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0); // M untouched
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        // Contrast: the old OpenSBI value (0xb109, bit 4 clear)
        // sends the same load to M — the exact failure mode.
        let mut cpu = cpu_with(&code);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MEDELEG, 0xb109);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(
            cpu.run(3),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2002))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1008);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
    }

    #[test]
    fn interrupt_priority_mei_first() {
        // All six pending + enabled in M-mode with MIE=1: taken in
        // the spec order MEI(11) > MSI(3) > MTI(7) > SEI(9) > SSI(1)
        // > STI(5). An illegal instruction sits at pc so the run
        // ends in a trap once no interrupt is left.
        let bad_fp = enc_fp(0x79, 2, 2, 0, 1);
        let mut cpu = cpu_with(&[bad_fp]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(
            CSR_MIE,
            MIP_MEIP | MIP_MSIP | MIP_MTIP | MIP_SEIP | MIP_SSIP | MIP_STIP,
        );
        cpu.set_interrupt_pending(
            MIP_MEIP | MIP_MSIP | MIP_MTIP | MIP_SEIP | MIP_SSIP | MIP_STIP,
            true,
        );
        let mut order = Vec::new();
        for _ in 0..6 {
            cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
            cpu.pc = 0x1000;
            match cpu.step() {
                StepOutcome::Interrupt(cause) => {
                    // Clear the taken bit (bit == 1 << cause).
                    cpu.set_interrupt_pending(1u64 << cause, false);
                    order.push(cause);
                }
                other => panic!("expected an interrupt, got {other:?}"),
            }
        }
        assert_eq!(order, vec![11, 3, 7, 9, 1, 5]);
        // No interrupt left: the illegal instruction traps.
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.pc = 0x1000;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, bad_fp as u64))
        );
    }

    #[test]
    fn interrupt_masking_and_take_rules() {
        // A pending interrupt whose mie bit is clear is not taken,
        // and a lower-priority enabled one is taken instead.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_STIP); // MTI masked out
        cpu.set_interrupt_pending(MIP_MTIP | MIP_STIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(5));
        // Nothing pending+enabled: the instruction executes.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, 0);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // M-mode with MIE=0: no interrupt is taken.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // S-mode, SIE=0, MIE=1: a non-delegated MTI is taken to M
        // regardless of MIE (current privilege is below the target).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(7));
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
        // S-mode, SIE=0: a delegated STI is NOT taken (its target is
        // S and SIE is clear).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_MIDELEG, 1 << 5);
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_MIE, MIP_STIP);
        cpu.set_interrupt_pending(MIP_STIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // U-mode, SIE=0 and MIE=0: a delegated STI is still taken to
        // S (U is below both targets).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_MIDELEG, 1 << 5);
        cpu.csrs.raw_write(CSR_STVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MSTATUS, 0);
        cpu.csrs.raw_write(CSR_MIE, MIP_STIP);
        cpu.set_interrupt_pending(MIP_STIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(5));
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(cpu.pc, 0x9000);
        // SSIP set through the sip CSR (not raw MIP) still fires.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_SSIP);
        cpu.csrs.write(CSR_SIP, MIP_SSIP);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(1));
    }

    #[test]
    fn guest_external_interrupts_fire_via_hgeip() {
        // SGEI (12): hgeip & hgeie nonzero raises hip.SGEIP and
        // the interrupt actually fires (previously hip showed
        // it but effective_mip never did, so it could not be
        // taken). Guest external #1 (bit 0 does not exist).
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_SGEIP);
        cpu.csrs.raw_write(CSR_HGEIP, 1 << 1);
        cpu.csrs.write(CSR_HGEIE, 1 << 1);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(12));
        // Enabled bit clear: no SGEI even with hgeip pending.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_SGEIP);
        cpu.csrs.raw_write(CSR_HGEIP, 1 << 1);
        cpu.csrs.write(CSR_HGEIE, 0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // VSEI via hstatus.VGEIN selecting hgeip bit 3, taken
        // to VS from VU when mideleg+hideleg delegate it.
        let mut cpu = cpu_with(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.virt = true;
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_VSTVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MIDELEG, MIP_VSEIP);
        cpu.csrs.raw_write(CSR_HIDELEG, MIP_VSEIP);
        cpu.csrs.raw_write(CSR_MIE, MIP_VSEIP);
        cpu.csrs.raw_write(CSR_HGEIP, 1 << 3);
        cpu.csrs.write(CSR_HSTATUS, 3 << 12); // VGEIN=3
        assert_eq!(cpu.step(), StepOutcome::Interrupt(10));
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert!(cpu.virt);
        assert_eq!(cpu.pc, 0x9000); // vstvec MODE=direct
    }

    #[test]
    fn wfi_sleeps_until_interrupt() {
        // WFI at 0x1000, addi at 0x1004. M-mode, MIE=1, MTI enabled.
        let mut cpu = cpu_with(&[WFI, enc_i(1, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        cpu.csrs.raw_write(CSR_MSTATUS, MSTATUS_MIE);
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        assert_eq!(cpu.step(), StepOutcome::Ran); // WFI executes
        assert_eq!(cpu.pc, 0x1004);
        assert!(cpu.wfi);
        assert_eq!(cpu.step(), StepOutcome::Waiting); // asleep
        assert_eq!(cpu.pc, 0x1004);
        assert_eq!(cpu.instret, 1);
        assert_eq!(cpu.step(), StepOutcome::Waiting); // still asleep
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(7));
        assert!(!cpu.wfi);
        assert_eq!(cpu.pc, 0x8000);
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1004); // next instruction
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), (1u64 << 63) | 7);
    }

    #[test]
    fn wfi_wakes_without_taking_when_masked() {
        // WFI wakes on any enabled pending interrupt, even one that
        // cannot be taken right now (M-mode, MIE=0): execution
        // resumes at the next instruction without taking it.
        let mut cpu = cpu_with(&[WFI, enc_i(1, 0, 0, 1, 0x13)]);
        cpu.csrs.raw_write(CSR_MSTATUS, 0); // MIE=0
        cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        cpu.set_interrupt_pending(MIP_MTIP, true);
        assert_eq!(cpu.step(), StepOutcome::Ran); // WFI executes
        assert!(cpu.wfi);
        assert_eq!(cpu.step(), StepOutcome::Ran); // wakes, runs addi
        assert!(!cpu.wfi);
        assert_eq!(cpu.pc, 0x1008);
        assert_eq!(cpu.reg(1), 1);
    }

    #[test]
    fn sfence_vma_is_a_noop() {
        // sfence.vma with rs1/rs2 set executes and advances pc.
        let mut cpu = cpu_with(&[0x1220_8073]); // sfence.vma x1, x2
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x1004);
        // Legal in S-mode too...
        let mut cpu = cpu_with(&[SFENCE_VMA]);
        cpu.privilege = PrivilegeMode::Supervisor;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // ...but illegal in U-mode.
        let mut cpu = cpu_with(&[SFENCE_VMA]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, SFENCE_VMA as u64))
        );
    }

    #[test]
    fn sfence_vma_flushes_tlb() {
        // lui x10, 0x40000; ld x1, 0(x10); sfence.vma; ld x1, 0(x10).
        // Walks: code page (instr 1 fetch lo), data page (instr 2
        // load), then the fence drops both entries, so the second
        // load re-walks both pages: 4 walks in 10 translates (4
        // fetches x 2 halves + 2 loads).
        let mut cpu = cpu_sv39(&[
            enc_u(0x40000, 10, 0x37),
            enc_i(0, 10, 3, 1, 0x03),
            SFENCE_VMA,
            enc_i(0, 10, 3, 1, 0x03),
        ]);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0x1234_5678_9abc_def0);
        assert_eq!(cpu.bus.translate_stats(), (10, 4));
    }

    #[test]
    fn ecall_taken_as_trap_and_bridge_return() {
        // The user-mode syscall bridge's path: ECALL-U is taken
        // (mepc = the ECALL, MPP = U), then return_from_ecall
        // advances past it and restores U-mode.
        let mut cpu = cpu_with(&[0x0000_0073, enc_i(1, 0, 0, 1, 0x13)]);
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallU));
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1000);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert_eq!(cpu.pc, 0x8000);
        cpu.return_from_ecall();
        assert_eq!(cpu.privilege, PrivilegeMode::User);
        assert_eq!(cpu.pc, 0x1004);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(1), 1);
    }

    /// A CPU over an Sv39 bus: physical memory with page tables that
    /// identity-map the code page (VA 0x1000 -> PA 0x1000, V|R|W|X)
    /// and map VA 0x4000_0000 -> PA 0x2000 (V|R|W) through a second
    /// 3-level chain. S-mode, satp = Sv39 root PPN 3, mtvec 0x8000.
    /// Pages are S-only (no U bit), so no SUM is needed. Leaf
    /// PTEs carry A|D, as a Svade OS sets them at map time.
    fn cpu_sv39(code: &[u32]) -> Cpu<Sv39Memory<FlatMemory>> {
        let mut phys = FlatMemory::new(0, 0x10000);
        let mut bytes = Vec::new();
        for w in code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert!(phys.write_bytes(0x1000, &bytes));
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        w(&mut phys, 0x3000, (4u64 << 10) | 1); // root[0] -> L1
        w(&mut phys, 0x3008, (6u64 << 10) | 1); // root[1] -> L1b
        w(&mut phys, 0x4000, (5u64 << 10) | 1); // L1[0] -> L0
        w(&mut phys, 0x5008, (1u64 << 10) | 0xcf); // L0[1] -> PA 0x1000, V|R|W|X|A|D
        w(&mut phys, 0x5010, (2u64 << 10) | 0xc7); // L0[2] -> PA 0x2000, V|R|W|A|D
        w(&mut phys, 0x6000, (7u64 << 10) | 1); // L1b[0] -> L0b
        w(&mut phys, 0x7000, (2u64 << 10) | 0xc7); // L0b[0] -> PA 0x2000, V|R|W|A|D
        w(&mut phys, 0x2000, 0x1234_5678_9abc_def0); // data at PA 0x2000
        let mut cpu = Cpu::new(Sv39Memory::new(phys));
        cpu.pc = 0x1000;
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_SATP, (8u64 << 60) | 3);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        // (Stage 8, PMP): like the real firmware handoff, the
        // hart enters S-mode with the firmware PMP grant in
        // place — without it, the CPU's per-step PMP push (an
        // all-OFF table) would deny every S-mode access.
        cpu.csrs.apply_firmware_pmp();
        cpu
    }

    #[test]
    fn sv39_fetch_and_load_through_translation() {
        // lui x10, 0x40000 (x10 = 0x4000_0000); ld x1, 0(x10).
        let mut cpu = cpu_sv39(&[enc_u(0x40000, 10, 0x37), enc_i(0, 10, 3, 1, 0x03)]);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(1), 0x1234_5678_9abc_def0);
    }

    #[test]
    fn sv39_page_fault_trap_entry() {
        // lui x10, 0x50000 (x10 = 0x5000_0000, unmapped: L1b[0x80]
        // is 0); ld x1, 0(x10) faults as a load page fault, taken to
        // M with mtval = the faulting VA.
        let mut cpu = cpu_sv39(&[enc_u(0x50000, 10, 0x37), enc_i(0, 10, 3, 1, 0x03)]);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadPageFault, 0x5000_0000))
        );
        assert_eq!(cpu.csrs.raw(CSR_MEPC), 0x1004);
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 13);
        assert_eq!(cpu.csrs.raw(CSR_MTVAL), 0x5000_0000);
        assert_eq!(cpu.pc, 0x8000);
    }

    #[test]
    fn sv39_fetch_from_non_x_page_faults() {
        // Code at VA 0x1000 is X; point pc at VA 0x2000 (mapped
        // V|R|W, no X) instead: the fetch faults as an instruction
        // page fault.
        let mut cpu = cpu_sv39(&[enc_i(0, 0, 0, 1, 0x13)]);
        cpu.pc = 0x2000;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::InstructionPageFault, 0x2000))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 12);
    }

    #[test]
    fn sv39_satp_warl_rejects_sv57_through_cpu() {
        // Start Bare, try to enable Sv57 via csrrw: the WARL write
        // is ignored, satp stays 0, and a load from 0x4000_0000
        // faults as a physical access fault (not a translated load).
        let mut cpu = cpu_sv39(&[
            enc_i(CSR_SATP as i32, 2, 1, 1, 0x73), // csrrw x1, satp, x2
            enc_u(0x40000, 10, 0x37),              // lui x10, 0x40000
            enc_i(0, 10, 3, 1, 0x03),              // ld x1, 0(x10)
        ]);
        cpu.csrs.raw_write(CSR_SATP, 0); // Bare
        cpu.set_reg(2, 10u64 << 60); // Sv57
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.csrs.raw(CSR_SATP), 0); // write ignored
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::LoadAccessFault, 0x4000_0000))
        );
    }

    // ------------------------------------------------------------------
    // Round 4b: D extension
    // ------------------------------------------------------------------

    #[test]
    fn d_arith_basic() {
        let code = [
            enc_fp(0x01, 2, 1, 0, 3), // fadd.d f3, f1, f2
            enc_fp(0x05, 1, 2, 0, 4), // fsub.d f4, f2, f1
            enc_fp(0x09, 2, 1, 0, 5), // fmul.d f5, f1, f2
            enc_fp(0x0d, 1, 2, 0, 6), // fdiv.d f6, f2, f1
            enc_fp(0x2d, 0, 2, 0, 7), // fsqrt.d f7, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, 2.25);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 3.75);
        assert_eq!(cpu.f64_of(4), 0.75);
        assert_eq!(cpu.f64_of(5), 3.375);
        assert_eq!(cpu.f64_of(6), 1.5);
        assert_eq!(cpu.f64_of(7), 1.5);
        assert_eq!(fflags(&cpu), 0);
        // Doubles are stored raw, not NaN-boxed.
        assert_eq!(cpu.fregs[3], 3.75f64.to_bits());
    }

    #[test]
    fn d_arith_specials_and_fflags() {
        // (-0) + (-0) = -0; (+0) + (-0) = +0 (RNE).
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, -0.0);
        cpu.set_f64(2, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(cpu.f64_of(3).is_sign_negative() && cpu.f64_of(3) == 0.0);
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, 0.0);
        cpu.set_f64(2, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(!cpu.f64_of(3).is_sign_negative() && cpu.f64_of(3) == 0.0);
        // inf - inf = canonical NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x05, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::INFINITY);
        cpu.set_f64(2, f64::INFINITY);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // 1 / 0 = +inf + DZ; 0 / 0 = NaN + NV; sqrt(-1) = NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), f64::INFINITY);
        assert_eq!(fflags(&cpu), 0x08);
        let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, 0, 3)]);
        cpu.set_f64(1, 0.0);
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert!(cpu.f64_of(3).is_nan());
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x2d, 0, 1, 0, 3)]);
        cpu.set_f64(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // inf * 0 = NaN + NV; signaling NaN -> canonical NaN + NV;
        // quiet NaN -> canonical NaN, no flag.
        let mut cpu = cpu_with(&[enc_fp(0x09, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::INFINITY);
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // signaling NaN
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x7ff8_0000_0000_0001)); // quiet NaN, payload 1
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0);
        // inf + 1 is exact (no OF/NX); inf * 2 is exact too.
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::INFINITY);
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), f64::INFINITY);
        assert_eq!(fflags(&cpu), 0);
        // 1e308 * 1e308 overflows to +inf: OF + NX.
        let mut cpu = cpu_with(&[enc_fp(0x09, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1e308);
        cpu.set_f64(2, 1e308);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), f64::INFINITY);
        assert_eq!(fflags(&cpu), 0x04 | 0x01);
        // 2^-1074 * 0.5 = 2^-1075 underflows to +0: UF + NX.
        let mut cpu = cpu_with(&[enc_fp(0x09, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x0000_0000_0000_0001));
        cpu.set_f64(2, 0.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0);
        assert_eq!(fflags(&cpu), 0x02 | 0x01);
        // 1 / 3 is inexact: NX only. 1 / 2 is exact: no flag.
        let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 3.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), 1.0f64 / 3.0);
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x0d, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 2.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(fflags(&cpu), 0);
        // sqrt(2) is inexact (NX); sqrt(4) is exact.
        let mut cpu = cpu_with(&[enc_fp(0x2d, 0, 1, 0, 3)]);
        cpu.set_f64(1, 2.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), 2.0f64.sqrt());
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x2d, 0, 1, 0, 3)]);
        cpu.set_f64(1, 4.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(fflags(&cpu), 0);
        // 1 + 2^-53 is inexact (NX); 1 + 2^-52 is exact.
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 2.0f64.powi(-53));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), 1.0);
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x01, 2, 1, 0, 3)]);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 2.0f64.powi(-52));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(fflags(&cpu), 0);
    }

    #[test]
    fn fmad_single_rounding() {
        // a=1.6875, b=1+2^-49 (bits 0x3ff0000000000008), c=-2^-52:
        // a*b is exactly at an f64 midpoint (13.5 ulps above 1.6875),
        // so single rounding of (a*b+c) goes DOWN to ...0c while
        // double rounding (round a*b first, then add c) goes UP to
        // ...0d. (Values checked against exact Fraction arithmetic.)
        let code = [
            enc_fma(0x43, 3, 2, 1, 0, 4) | (1 << 25), // fmadd.d f4, f1, f2, f3
            enc_fma(0x47, 3, 2, 1, 0, 5) | (1 << 25), // fmsub.d f5, f1, f2, f3
            enc_fma(0x4b, 3, 2, 1, 0, 6) | (1 << 25), // fnmsub.d f6, f1, f2, f3
            enc_fma(0x4f, 3, 2, 1, 0, 7) | (1 << 25), // fnmadd.d f7, f1, f2, f3
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.6875);
        cpu.set_f64(2, f64::from_bits(0x3ff0_0000_0000_0008));
        cpu.set_f64(3, -2.0f64.powi(-52));
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(4).to_bits(), 0x3ffb_0000_0000_000c); // single rounding
        assert_eq!(cpu.f64_of(5).to_bits(), 0x3ffb_0000_0000_000e); // midpoint+1ulp -> even 14
        assert_eq!(cpu.f64_of(6).to_bits(), 0xbffb_0000_0000_000e); // -(a*b)+c
        assert_eq!(cpu.f64_of(7).to_bits(), 0xbffb_0000_0000_000c); // -(a*b)-c
                                                                    // The double-rounded value really does differ from fmadd's:
                                                                    // round a*b first, then add c and round again.
        let ab = 1.6875f64 * f64::from_bits(0x3ff0_0000_0000_0008);
        let dbl = (ab + -2.0f64.powi(-52)).to_bits();
        assert_eq!(dbl, 0x3ffb_0000_0000_000d);
        assert_ne!(cpu.f64_of(4).to_bits(), dbl);
        // Every result here is inexact, so NX is set.
        assert_eq!(fflags(&cpu), 0x01);
    }

    #[test]
    fn d_conversions_int() {
        // FCVT.W.D, RNE ties-to-even: 2.5 -> 2, 3.5 -> 4, -2.5 -> -2.
        let code = [
            enc_fp(0x61, 0, 1, 0, 3), // fcvt.w.d x3, f1 (rm=RNE)
            enc_fp(0x61, 0, 1, 1, 4), // fcvt.w.d x4, f1 (rm=RTZ)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 2.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(4), 2);
        assert_eq!(fflags(&cpu), 0x01); // 2.5 -> 2 is inexact (NX)
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 3.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 4);
        assert_eq!(cpu.reg(4), 3);
        // 2.9: RNE -> 3, RTZ -> 2.
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 2.9);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 3);
        assert_eq!(cpu.reg(4), 2);
        // Overflow / NaN saturate with NV: 1e30 -> i32::MAX, NaN -> i32::MAX.
        let mut cpu = cpu_with(&[enc_fp(0x61, 0, 1, 0, 3)]);
        cpu.set_f64(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), i32::MAX as i64 as u64);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x61, 0, 1, 0, 3)]);
        cpu.set_f64(1, f64::NAN);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), i32::MAX as i64 as u64);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.WU.D -1.0 -> 0 + NV (unsigned saturation of a
        // negative input is 0, not u32::MAX — Stage 2).
        let mut cpu = cpu_with(&[enc_fp(0x61, 1, 1, 0, 3)]);
        cpu.set_f64(1, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.L.D 2^62 exact; FCVT.LU.D 1e30 -> u64::MAX + NV.
        let mut cpu = cpu_with(&[enc_fp(0x61, 2, 1, 0, 3)]);
        cpu.set_f64(1, 4611686018427387904.0); // 2^62
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 1 << 62);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x61, 3, 1, 0, 3)]);
        cpu.set_f64(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), u64::MAX);
        assert_eq!(fflags(&cpu), 0x10);
        // Int -> double: 2^53+3 -> 2^53+4 + NX (RNE, tie to even);
        // RTZ -> 2^53+2 + NX.
        let code = [
            enc_fp(0x69, 2, 1, 0, 3), // fcvt.d.l f3, x1 (RNE)
            enc_fp(0x69, 2, 1, 1, 4), // fcvt.d.l f4, x1 (RTZ)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, (1u64 << 53) + 3);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 9007199254740996.0); // 2^53+4
        assert_eq!(cpu.f64_of(4), 9007199254740994.0); // 2^53+2
        assert_eq!(fflags(&cpu), 0x01);
        // u64::MAX -> 2^64 + NX (RNE); RTZ -> 2^64-2^11 + NX.
        let code = [
            enc_fp(0x69, 3, 1, 0, 3), // fcvt.d.lu f3, x1 (RNE)
            enc_fp(0x69, 3, 1, 1, 4), // fcvt.d.lu f4, x1 (RTZ)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, u64::MAX);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 18446744073709551616.0); // 2^64
        assert_eq!(cpu.f64_of(4), 18446744073709549568.0); // 2^64-2^11
        assert_eq!(fflags(&cpu), 0x01);
        // i32/u32 sources are always exact: -1 -> -1.0, no flag.
        let mut cpu = cpu_with(&[enc_fp(0x69, 0, 1, 0, 3)]);
        cpu.set_reg(1, (-1i64) as u64);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), -1.0);
        assert_eq!(fflags(&cpu), 0);
    }

    #[test]
    fn d_conversions_float() {
        // FCVT.S.D: 1.5 exact; 1.0/3.0 rounds to f32 + NX; 1e300
        // overflows f32 -> +inf + OF + NX; sNaN -> canonical NaN + NV.
        let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, 0, 3)]);
        cpu.set_f64(1, 1.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), 1.5);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, 0, 3)]);
        cpu.set_f64(1, 1.0 / 3.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), (1.0f64 / 3.0) as f32);
        assert_eq!(fflags(&cpu), 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, 0, 3)]);
        cpu.set_f64(1, 1e300);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), f32::INFINITY);
        assert_eq!(fflags(&cpu), 0x04 | 0x01);
        let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // sNaN
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // FCVT.S.D with rm=RTZ truncates: 1.0 + 2^-24 + 2^-40 is just
        // above the f32 midpoint, so RNE gives 1+2^-23 but RTZ gives
        // 1.0.
        let mut cpu = cpu_with(&[enc_fp(0x20, 1, 1, 1, 3)]);
        cpu.set_f64(1, 1.0 + 2.0f64.powi(-24) + 2.0f64.powi(-40));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x3f80_0000); // 1.0, truncated
        assert_eq!(fflags(&cpu), 0x01);
        // FCVT.D.S: exact widening, incl. -0 and subnormals; a quiet
        // NaN canonicalizes to the f64 canonical NaN, sNaN adds NV.
        let mut cpu = cpu_with(&[enc_fp(0x21, 0, 1, 0, 3)]);
        cpu.set_f32(1, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x21, 0, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x0000_0001)); // smallest subnormal
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), f32::from_bits(0x0000_0001) as f64);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x21, 0, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7fc0_0001)); // qNaN, payload 1
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x21, 0, 1, 0, 3)]);
        cpu.set_f32(1, f32::from_bits(0x7f80_0001)); // sNaN
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // D -> S -> D round-trip preserves the value when it fits.
        let code = [
            enc_fp(0x20, 1, 1, 0, 3), // fcvt.s.d f3, f1
            enc_fp(0x21, 0, 3, 0, 4), // fcvt.d.s f4, f3
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 3.25);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(4), 3.25);
    }

    #[test]
    fn d_comparisons_and_fclass() {
        let code = [
            enc_fp(0x51, 2, 1, 2, 3), // feq.d x3, f1, f2
            enc_fp(0x51, 2, 1, 1, 4), // flt.d x4, f1, f2
            enc_fp(0x51, 2, 1, 0, 5), // fle.d x5, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, 1.5);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (1, 0, 1));
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, 2.25);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 1, 1));
        // NaN compares false. FLE.D/FLT.D are signaling (any NaN
        // sets NV); FEQ.D is quiet, so a quiet NaN still sets NV
        // here because FLT.D/FLE.D ran too.
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::NAN);
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 0, 0));
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // sNaN
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4), cpu.reg(5)), (0, 0, 0));
        assert_eq!(fflags(&cpu), 0x10);
        // FLEQ.D/FLTQ.D (Zfa) are quiet: a quiet NaN sets no
        // flag, a signaling NaN sets NV.
        let qcode = [
            enc_fp(0x51, 2, 1, 4, 3), // fleq.d x3, f1, f2
            enc_fp(0x51, 2, 1, 5, 4), // fltq.d x4, f1, f2
        ];
        let mut cpu = cpu_with(&qcode);
        cpu.set_f64(1, f64::NAN);
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4)), (0, 0));
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&qcode);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // sNaN
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!((cpu.reg(3), cpu.reg(4)), (0, 0));
        assert_eq!(fflags(&cpu), 0x10);
        // FCLASS.D across all ten classes.
        let cases: [(u64, u64); 10] = [
            (0xfff0_0000_0000_0000, 1),      // -inf
            (0xbff0_0000_0000_0000, 1 << 1), // -normal
            (0x8000_0000_0000_0001, 1 << 2), // -subnormal
            (0x8000_0000_0000_0000, 1 << 3), // -0
            (0x0000_0000_0000_0000, 1 << 4), // +0
            (0x0000_0000_0000_0001, 1 << 5), // +subnormal
            (0x3ff0_0000_0000_0000, 1 << 6), // +normal
            (0x7ff0_0000_0000_0000, 1 << 7), // +inf
            (0x7ff0_0000_0000_0001, 1 << 8), // signaling NaN
            (0x7ff8_0000_0000_0000, 1 << 9), // quiet NaN
        ];
        for (bits, want) in cases {
            // FCLASS.D is funct3 1, rs2 0 (Stage 2: rs2 1 here
            // before was a reserved encoding, not FCLASS).
            let mut cpu = cpu_with(&[enc_fp(0x71, 0, 1, 1, 3)]);
            cpu.set_f64(1, f64::from_bits(bits));
            assert_eq!(cpu.step(), StepOutcome::Ran);
            assert_eq!(cpu.reg(3), want, "fclass.d of {bits:#x}");
        }
    }

    #[test]
    fn d_sign_injection_min_max() {
        // FSGNJ.D takes f2's sign, FSGNJN.D its opposite, FSGNJX.D
        // the xor.
        let code = [
            enc_fp(0x11, 2, 1, 0, 3), // fsgnj.d f3, f1, f2
            enc_fp(0x11, 2, 1, 1, 4), // fsgnjn.d f4, f1, f2
            enc_fp(0x11, 2, 1, 2, 5), // fsgnjx.d f5, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, -2.25);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3).to_bits(), 0xbff8_0000_0000_0000); // -1.5
        assert_eq!(cpu.f64_of(4).to_bits(), 0x3ff8_0000_0000_0000); // +1.5
        assert_eq!(cpu.f64_of(5).to_bits(), 0xbff8_0000_0000_0000); // signs differ
                                                                    // FSGNJ.D preserves a NaN payload (bit op, no canonicalization).
        let mut cpu = cpu_with(&[enc_fp(0x11, 2, 1, 0, 3)]);
        cpu.set_f64(1, f64::from_bits(0x7ff8_0000_0000_0001));
        cpu.set_f64(2, -1.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.fregs[3], 0xfff8_0000_0000_0001);
        assert_eq!(fflags(&cpu), 0);
        // FMIN.D/FMAX.D with NaN: the non-NaN operand wins; both NaN
        // gives the canonical NaN; sNaN gives NV + canonical NaN.
        let code = [
            enc_fp(0x15, 2, 1, 0, 3), // fmin.d f3, f1, f2
            enc_fp(0x15, 2, 1, 1, 4), // fmax.d f4, f1, f2
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::NAN);
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 1.0);
        assert_eq!(cpu.f64_of(4), 1.0);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::NAN);
        cpu.set_f64(2, f64::NAN);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(cpu.f64_of(4).to_bits(), 0x7ff8_0000_0000_0000);
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, f64::from_bits(0x7ff0_0000_0000_0001)); // sNaN
        cpu.set_f64(2, 1.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        // A signaling NaN sets NV but FMIN/FMAX still return the
        // other operand (Stage 2: the old code gave canonical NaN).
        assert_eq!(cpu.f64_of(3).to_bits(), 0x3ff0_0000_0000_0000);
        assert_eq!(cpu.f64_of(4).to_bits(), 0x3ff0_0000_0000_0000);
        assert_eq!(fflags(&cpu), 0x10);
        // Signed zeros: FMIN(-0, +0) = -0, FMAX(-0, +0) = +0.
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, -0.0);
        cpu.set_f64(2, 0.0);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(cpu.f64_of(4).to_bits(), 0x0000_0000_0000_0000);
        // Plain values.
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        cpu.set_f64(2, 2.25);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(3), 1.5);
        assert_eq!(cpu.f64_of(4), 2.25);
    }

    #[test]
    fn d_load_store_and_fmvxd() {
        let code = [
            enc_u(0x2, 10, 0x37), // lui x10, 0x2 -> 0x2000
            enc_fsd(0, 1, 10),    // fsd f1, 0(x10)
            enc_fld(0, 10, 2),    // fld f2, 0(x10)
            enc_fsd(8, 1, 10),    // fsd f1, 8(x10)
            enc_fld(8, 10, 3),    // fld f3, 8(x10)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.5);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.f64_of(2), 1.5);
        assert_eq!(cpu.f64_of(3), 1.5);
        assert_eq!(cpu.bus.read_u64(0x2000), Ok(0x3ff8_0000_0000_0000));
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(0x3ff8_0000_0000_0000));
        // Misaligned FLD / FSD trap with the faulting address.
        let mut cpu = cpu_with(&[enc_u(0x2, 10, 0x37), enc_fld(4, 10, 2)]);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::LoadAddressMisaligned, 0x2004))
        );
        let mut cpu = cpu_with(&[enc_u(0x2, 10, 0x37), enc_fsd(4, 1, 10)]);
        cpu.set_f64(1, 1.5);
        assert_eq!(
            cpu.run(2),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAddressMisaligned, 0x2004))
        );
        // FMV.X.D is bit-exact (full 64 bits, no sign extension):
        // -0.0 -> 0x8000_0000_0000_0000, a NaN payload survives.
        let mut cpu = cpu_with(&[enc_fp(0x71, 0, 1, 0, 2)]);
        cpu.set_f64(1, -0.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0x8000_0000_0000_0000);
        let mut cpu = cpu_with(&[enc_fp(0x71, 0, 1, 0, 2)]);
        cpu.set_f64(1, f64::from_bits(0x7ff8_0000_0000_1234));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0x7ff8_0000_0000_1234);
        // FMV.X.D of a value whose low 32 bits have bit 31 set does
        // NOT sign-extend (unlike FMV.X.W).
        let mut cpu = cpu_with(&[enc_fp(0x71, 0, 1, 0, 2)]);
        cpu.set_f64(1, f64::from_bits(0x0000_0000_8000_0000));
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(2), 0x0000_0000_8000_0000);
    }

    #[test]
    fn d_compressed_load_store() {
        // c.fld f8, 8(x9) is halfword 0x2480 (quadrant 0, funct3 1:
        // rd'=0 -> f8, rs1'=1 -> f9, uimm 8); c.fsd f8, 8(x9) is
        // 0xa480. c.fldsp f1, 16(x2) is 0x20c2 (quadrant 2, funct3 1);
        // c.fsdsp f1, 16(x2) is 0xa806.
        let mut cpu = cpu_with_bytes(&halves_to_bytes(&[0x2480])); // c.fld f8, 8(x9)
        cpu.set_reg(9, 0x2000);
        // Put a double at 0x2008 via the bus directly.
        cpu.bus.write_u64(0x2008, 2.5f64.to_bits()).unwrap();
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(8), 2.5);
        assert_eq!(cpu.pc, 0x1002); // 2-byte fall-through
        let mut cpu = cpu_with_bytes(&halves_to_bytes(&[0xa480])); // c.fsd f8, 8(x9)
        cpu.set_reg(9, 0x2000);
        cpu.set_f64(8, 2.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.bus.read_u64(0x2008), Ok(2.5f64.to_bits()));
        assert_eq!(cpu.pc, 0x1002);
        // c.fldsp f1, 16(x2): sp = 0x2000, double at 0x2010.
        let mut cpu = cpu_with_bytes(&halves_to_bytes(&[0x20c2])); // c.fldsp f1, 16(sp)
        cpu.set_reg(2, 0x2000);
        cpu.bus.write_u64(0x2010, 3.5f64.to_bits()).unwrap();
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(1), 3.5);
        // c.fsdsp f1, 16(x2): store f1 at sp+16.
        let mut cpu = cpu_with_bytes(&halves_to_bytes(&[0xa806])); // c.fsdsp f1, 16(sp)
        cpu.set_reg(2, 0x2000);
        cpu.set_f64(1, 3.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.bus.read_u64(0x2010), Ok(3.5f64.to_bits()));
    }

    #[test]
    fn d_fflags_accumulate_and_frm_dyn() {
        // DZ then OF+NX accumulate in fcsr (0x08 | 0x04 | 0x01).
        let code = [
            enc_fp(0x0d, 2, 1, 0, 3), // fdiv.d f3, f1, f2 (1/0 -> DZ)
            enc_fp(0x09, 5, 4, 0, 6), // fmul.d f6, f4, f5 (1e308^2 -> OF+NX)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 1.0);
        cpu.set_f64(2, 0.0);
        cpu.set_f64(4, 1e308);
        cpu.set_f64(5, 1e308);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(fflags(&cpu), 0x08 | 0x04 | 0x01);
        // rm=7 (DYN) takes frm: frm=1 (RTZ) truncates 2.9 -> 2, while
        // rm=0 (RNE) rounds 2.9 -> 3.
        let code = [
            enc_fp(0x61, 0, 1, 7, 3), // fcvt.w.d x3, f1 (rm=DYN)
            enc_fp(0x61, 0, 1, 0, 4), // fcvt.w.d x4, f1 (rm=RNE)
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f64(1, 2.9);
        cpu.csrs.write(CSR_FRM, 1);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 2);
        assert_eq!(cpu.reg(4), 3);
    }

    #[test]
    fn b_zba_shifted_add_and_add_uw() {
        // sh1add/sh2add/sh3add, add.uw, sh*.uw, slli.uw.
        let code = [
            enc_r(0x10, 2, 1, 2, 3, 0x33), // sh1add x3, x1, x2
            enc_r(0x10, 2, 1, 4, 4, 0x33), // sh2add x4, x1, x2
            enc_r(0x10, 2, 1, 6, 5, 0x33), // sh3add x5, x1, x2
            enc_r(0x04, 7, 6, 0, 8, 0x3b), // add.uw x8, x6, x7
            enc_r(0x10, 7, 6, 2, 9, 0x3b), // sh1add.uw x9, x6, x7
            enc_i(0x85, 6, 1, 10, 0x1b),   // slli.uw x10, x6, 5
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 5);
        cpu.set_reg(2, 3);
        cpu.set_reg(6, 0xffff_ffff);
        cpu.set_reg(7, 1);
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 13); // (5<<1) + 3
        assert_eq!(cpu.reg(4), 23); // (5<<2) + 3
        assert_eq!(cpu.reg(5), 43); // (5<<3) + 3
        assert_eq!(cpu.reg(8), 0x1_0000_0000); // 0xffffffff + 1
        assert_eq!(cpu.reg(9), 0x1_ffff_ffff); // (0xffffffff<<1) + 1
        assert_eq!(cpu.reg(10), 0x1fffffffe0); // (0xffffffff<<5), no sext
    }

    #[test]
    fn b_zbb_count_rotate_and_minmax() {
        // clz/ctz/cpop, rol/ror (+w), min/max/minu/maxu, andn/orn/xnor.
        let code = [
            enc_i(0x600, 1, 1, 3, 0x13),      // clz x3, x1
            enc_i(0x601, 1, 1, 4, 0x13),      // ctz x4, x1
            enc_i(0x602, 1, 1, 5, 0x13),      // cpop x5, x1
            enc_r(0x30, 2, 1, 1, 6, 0x33),    // rol x6, x1, x2
            enc_r(0x30, 2, 1, 5, 7, 0x33),    // ror x7, x1, x2
            enc_r(0x30, 2, 1, 1, 8, 0x3b),    // rolw x8, x1, x2
            enc_r(0x30, 2, 1, 5, 9, 0x3b),    // rorw x9, x1, x2
            enc_r(0x05, 11, 10, 4, 12, 0x33), // min x12, x10, x11
            enc_r(0x05, 11, 10, 6, 13, 0x33), // max x13, x10, x11
            enc_r(0x05, 11, 10, 5, 14, 0x33), // minu x14, x10, x11
            enc_r(0x05, 11, 10, 7, 15, 0x33), // maxu x15, x10, x11
            enc_r(0x20, 11, 10, 7, 16, 0x33), // andn x16, x10, x11
            enc_r(0x20, 11, 10, 6, 17, 0x33), // orn x17, x10, x11
            enc_r(0x20, 11, 10, 4, 18, 0x33), // xnor x18, x10, x11
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 0x8000_0000_0000_0001);
        cpu.set_reg(2, 1);
        cpu.set_reg(10, (-5i64) as u64);
        cpu.set_reg(11, 3);
        assert_eq!(cpu.run(14), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 0); // clz: top bit set
        assert_eq!(cpu.reg(4), 0); // ctz: low bit set
        assert_eq!(cpu.reg(5), 2); // cpop: two bits
        assert_eq!(cpu.reg(6), 3); // rol by 1
        assert_eq!(cpu.reg(7), 0xc000_0000_0000_0000); // ror by 1
        assert_eq!(cpu.reg(8), 2); // rolw: low word 1 rol 1 -> 2, sext32
        assert_eq!(cpu.reg(9), 0xffff_ffff_8000_0000); // rorw
        assert_eq!(cpu.reg(12), (-5i64) as u64); // min
        assert_eq!(cpu.reg(13), 3); // max
        assert_eq!(cpu.reg(14), 3); // minu
        assert_eq!(cpu.reg(15), (-5i64) as u64); // maxu
        assert_eq!(cpu.reg(16), (-5i64) as u64 & !3); // andn
        assert_eq!(cpu.reg(17), (-5i64) as u64 | !3); // orn
        assert_eq!(cpu.reg(18), !((-5i64) as u64 ^ 3)); // xnor
    }

    #[test]
    fn b_zbb_sext_zext_orc_rev8_and_word_counts() {
        // sext.b/sext.h, zext.h, orc.b, rev8, rori/roriw, clzw/ctzw/cpopw.
        let code = [
            enc_i(0x604, 1, 1, 3, 0x13),   // sext.b x3, x1
            enc_i(0x605, 1, 1, 4, 0x13),   // sext.h x4, x1
            enc_r(0x04, 0, 1, 4, 5, 0x3b), // zext.h x5, x1
            enc_i(0x287, 1, 5, 6, 0x13),   // orc.b x6, x1 (funct7 0x14, rs2 7)
            enc_i(0x6b8, 1, 5, 7, 0x13),   // rev8 x7, x1 (funct7 0x35, rs2 24)
            enc_i(0x604, 1, 5, 8, 0x13),   // rori x8, x1, 4 (funct7 0x30)
            enc_i(0x604, 1, 5, 9, 0x1b),   // roriw x9, x1, 4
            enc_i(0x600, 1, 1, 10, 0x1b),  // clzw x10, x1
            enc_i(0x601, 1, 1, 11, 0x1b),  // ctzw x11, x1
            enc_i(0x602, 1, 1, 12, 0x1b),  // cpopw x12, x1
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 0x0001_0002_0003_8004);
        assert_eq!(cpu.run(10), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 4); // sext.b of 0x04 -> 4
        assert_eq!(cpu.reg(4), 0xffff_ffff_ffff_8004); // sext.h of 0x8004
        assert_eq!(cpu.reg(5), 0x8004); // zext.h
        assert_eq!(cpu.reg(6), 0x00ff_00ff_00ff_ffff); // orc.b
        assert_eq!(cpu.reg(7), 0x0480_0300_0200_0100); // rev8
        assert_eq!(cpu.reg(8), 0x4000_1000_2000_3800); // rori by 4
        assert_eq!(cpu.reg(9), 0x4000_3800); // roriw by 4, sext32 (positive)
        assert_eq!(cpu.reg(10), 14); // clzw of 0x00038004
        assert_eq!(cpu.reg(11), 2); // ctzw
        assert_eq!(cpu.reg(12), 4); // cpopw of 0x00038004
    }

    #[test]
    fn b_zbs_bit_ops_and_zicond() {
        // bset/bclr/bext/binv (+immediate forms) and czero.eqz/nez.
        let code = [
            enc_r(0x14, 2, 1, 1, 3, 0x33),  // bset x3, x1, x2
            enc_r(0x24, 2, 1, 1, 4, 0x33),  // bclr x4, x1, x2
            enc_r(0x24, 2, 1, 5, 5, 0x33),  // bext x5, x1, x2
            enc_r(0x34, 2, 1, 1, 6, 0x33),  // binv x6, x1, x2
            enc_i(0x285, 1, 1, 7, 0x13),    // bseti x7, x1, 5
            enc_i(0x485, 1, 1, 8, 0x13),    // bclri x8, x1, 5
            enc_i(0x685, 1, 1, 9, 0x13),    // binvi x9, x1, 5
            enc_i(0x485, 1, 5, 10, 0x13),   // bexti x10, x1, 5 (funct7 0x24, funct3 5)
            enc_r(0x07, 2, 1, 5, 11, 0x33), // czero.eqz x11, x1, x2
            enc_r(0x07, 2, 1, 7, 12, 0x33), // czero.nez x12, x1, x2
            enc_r(0x07, 0, 1, 5, 13, 0x33), // czero.eqz x13, x1, x0
            enc_r(0x07, 0, 1, 7, 14, 0x33), // czero.nez x14, x1, x0
            // High shamt (>= 32): funct7 bit 0 is shamt[5], so
            // these have funct7 0x15/0x25/0x31/0x25, not
            // 0x14/0x24/0x30/0x24 (Stage 2: the old decoder
            // trapped them as illegal).
            enc_i(0x2bf, 1, 1, 15, 0x13), // bseti x15, x1, 63
            enc_i(0x4a8, 1, 1, 16, 0x13), // bclri x16, x1, 40
            enc_i(0x628, 1, 5, 17, 0x13), // rori x17, x1, 40
            enc_i(0x4a1, 1, 5, 18, 0x13), // bexti x18, x1, 33
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 0b1010);
        cpu.set_reg(2, 1);
        assert_eq!(cpu.run(16), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), 0b1010); // bset bit 1 (already set)
        assert_eq!(cpu.reg(4), 0b1000); // bclr bit 1
        assert_eq!(cpu.reg(5), 1); // bext bit 1
        assert_eq!(cpu.reg(6), 0b1000); // binv bit 1
        assert_eq!(cpu.reg(7), 0b10_1010); // bseti bit 5
        assert_eq!(cpu.reg(8), 0b1010); // bclri bit 5 (already clear)
        assert_eq!(cpu.reg(9), 0b10_1010); // binvi bit 5
        assert_eq!(cpu.reg(10), 0); // bexti bit 5
        assert_eq!(cpu.reg(11), 0b1010); // czero.eqz, rs2 != 0
        assert_eq!(cpu.reg(12), 0); // czero.nez, rs2 != 0
        assert_eq!(cpu.reg(13), 0); // czero.eqz, rs2 == 0
        assert_eq!(cpu.reg(14), 0b1010); // czero.nez, rs2 == 0
        assert_eq!(cpu.reg(15), 0x8000_0000_0000_000a); // bseti bit 63
        assert_eq!(cpu.reg(16), 0b1010); // bclri bit 40 (already clear)
        assert_eq!(cpu.reg(17), 0x0a00_0000); // rori by 40: bits 1,3 -> 25,27
        assert_eq!(cpu.reg(18), 0); // bexti bit 33
    }

    #[test]
    fn b_reserved_encodings_trap() {
        // zext.h with rs2 != 0, clz with rs2 = 3, orc.b with rs2 != 7,
        // rev8 with rs2 != 24 are all illegal.
        let words = [
            enc_r(0x04, 1, 1, 4, 3, 0x3b), // zext.h with rs2=1
            enc_i(0x603, 1, 1, 3, 0x13),   // clz-like with rs2=3
            enc_i(0x286, 1, 5, 3, 0x13),   // orc.b-like with rs2=6
            enc_i(0x6b7, 1, 5, 3, 0x13),   // rev8-like with rs2=23
        ];
        for w in words {
            let mut cpu = cpu_with(&[w]);
            cpu.set_reg(1, 0xff);
            assert!(matches!(
                cpu.step(),
                StepOutcome::Trapped(Trap {
                    kind: TrapKind::IllegalInstruction,
                    ..
                })
            ));
        }
    }

    #[test]
    fn cbo_zero_zeroes_a_block_and_cbo_clean_is_nop() {
        // cbo.zero (funct12 4) zeroes 64 bytes at rs1; cbo.clean
        // (funct12 1) leaves memory alone. Both go through the
        // bus. (The old test encoded funct12 0x80/0x20, which
        // are reserved — the real op is rs2 with funct7 0.)
        let mut cpu = cpu_with(&[
            (4 << 20) | (10 << 15) | (2 << 12) | 0x0f, // cbo.zero (x10)
            (1 << 20) | (10 << 15) | (2 << 12) | 0x0f, // cbo.clean (x10)
        ]);
        cpu.bus.map(0x2000, 0x1000, Perms::RW);
        cpu.bus.write_bytes(0x2000, &[0xaa; 64]);
        cpu.set_reg(10, 0x2000);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        let mut buf = [0u8; 64];
        assert!(cpu.bus.read_bytes(0x2000, &mut buf));
        assert_eq!(buf, [0u8; 64]);
    }

    #[test]
    fn cbo_clean_faults_as_store() {
        // Zicbom: CBO.CLEAN on an unmapped address raises a
        // store/AMO access fault, not a load access fault.
        let code = [(1 << 20) | (10 << 15) | (2 << 12) | 0x0f]; // cbo.clean (x10)
        let mut cpu = cpu_with(&code);
        cpu.set_reg(10, 0x9000_0000);
        assert_eq!(
            cpu.run(1),
            RunOutcome::Trapped(Trap::new(TrapKind::StoreAccessFault, 0x9000_0000))
        );
    }

    #[test]
    fn zfhmin_load_store_and_moves() {
        // flh/fsh round-trip a half, fmv.x.h / fmv.h.x move the bits.
        // flh f1, 0(x2): opcode 0x07 funct3 1; fsh f1, 0(x2): 0x27 funct3 1.
        let flh = (2 << 15) | (1 << 12) | (1 << 7) | 0x07;
        let fsh = (1 << 20) | (2 << 15) | (1 << 12) | 0x27;
        let code = [
            flh,
            enc_fp(0x72, 0, 1, 0, 3), // fmv.x.h x3, f1
            enc_fp(0x7a, 0, 3, 0, 4), // fmv.h.x f4, x3
            fsh,
        ];
        let mut cpu = cpu_with(&code);
        cpu.bus.map(0x2000, 0x1000, Perms::RW);
        cpu.bus.write_bytes(0x2000, &0x3c00u16.to_le_bytes()); // 1.0 as f16
        cpu.set_reg(2, 0x2000);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.f16_of(1), 0x3c00);
        assert_eq!(cpu.reg(3), 0x3c00); // fmv.x.h sign-extends 0x3c00
        assert_eq!(cpu.f16_of(4), 0x3c00); // fmv.h.x round-trips
        let mut buf = [0u8; 2];
        assert!(cpu.bus.read_bytes(0x2000, &mut buf));
        assert_eq!(buf, 0x3c00u16.to_le_bytes());
    }

    #[test]
    fn zfhmin_fcvt_half() {
        // fcvt.s.h (0x20 rs2=2), fcvt.h.s (0x22 rs2=0), fcvt.d.h
        // (0x21 rs2=2), fcvt.h.d (0x22 rs2=1).
        let code = [
            enc_fp(0x20, 2, 1, 0, 3), // fcvt.s.h f3, f1
            enc_fp(0x22, 0, 3, 0, 4), // fcvt.h.s f4, f3
            enc_fp(0x21, 2, 1, 0, 5), // fcvt.d.h f5, f1
            enc_fp(0x22, 1, 5, 0, 6), // fcvt.h.d f6, f5
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_f16(1, 0x3c00); // 1.0
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 1.0);
        assert_eq!(cpu.f16_of(4), 0x3c00);
        assert_eq!(cpu.f64_of(5), 1.0);
        assert_eq!(cpu.f16_of(6), 0x3c00);
        // 1.5 as f32 -> f16 0x3e00; overflow 1e30 -> inf + OF/NX.
        let mut cpu = cpu_with(&[enc_fp(0x22, 0, 1, 0, 3)]);
        cpu.set_f32(1, 1.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f16_of(3), 0x3e00);
        let mut cpu = cpu_with(&[enc_fp(0x22, 0, 1, 0, 3)]);
        cpu.set_f32(1, 1e30);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f16_of(3), 0x7c00);
        assert_eq!(fflags(&cpu), 0x04 | 0x01); // OF | NX
    }

    #[test]
    fn zfa_fminm_fround_fli_fcvmod() {
        // FMINM.S: any NaN input yields the canonical NaN (NV
        // only if signaling); otherwise the min.
        let mut cpu = cpu_with(&[enc_fp(0x14, 2, 1, 2, 3)]);
        cpu.set_f32(1, f32::NAN);
        cpu.set_f32(2, 1.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3).to_bits(), 0x7fc0_0000);
        assert_eq!(fflags(&cpu), 0);
        let mut cpu = cpu_with(&[enc_fp(0x14, 2, 1, 2, 3)]);
        cpu.set_f32(1, 2.5);
        cpu.set_f32(2, 1.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f32_of(3), 1.5);
        // FMINM.H: same, on halves.
        let mut cpu = cpu_with(&[enc_fp(0x16, 2, 1, 2, 3)]);
        cpu.set_f16(1, 0x7e00); // qNaN
        cpu.set_f16(2, 0x3c00); // 1.0
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f16_of(3), 0x7e00);
        assert_eq!(fflags(&cpu), 0);
        // FROUND.S (RNE): 2.5 -> 2.0, 3.5 -> 4.0, no flags.
        // FROUNDNX.S: same values, but NX is set when inexact.
        let mut cpu = cpu_with(&[
            enc_fp(0x20, 4, 1, 0, 3), // fround.s f3, f1
            enc_fp(0x20, 5, 2, 0, 4), // froundnx.s f4, f2
        ]);
        cpu.set_f32(1, 2.5);
        cpu.set_f32(2, 3.5);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 2.0);
        assert_eq!(cpu.f32_of(4), 4.0);
        assert_eq!(fflags(&cpu), 0x01); // NX from FROUNDNX only
                                        // FROUND.D (RTZ, funct3 1): -2.5 -> -2.0.
        let mut cpu = cpu_with(&[enc_fp(0x21, 4, 1, 1, 3)]);
        cpu.set_f64(1, -2.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), -2.0);
        assert_eq!(fflags(&cpu), 0);
        // FROUND.H (RNE): 1.5 (0x3e00) stays 1.5? No — 1.5 rounds
        // to 2.0 (0x4000); FROUNDNX.H sets NX.
        let mut cpu = cpu_with(&[
            enc_fp(0x22, 4, 1, 0, 3), // fround.h f3, f1
            enc_fp(0x22, 5, 1, 0, 4), // froundnx.h f4, f1
        ]);
        cpu.set_f16(1, 0x3e00); // 1.5
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.f16_of(3), 0x4000); // 2.0
        assert_eq!(cpu.f16_of(4), 0x4000);
        assert_eq!(fflags(&cpu), 0x01);
        // FLI.S: index 16 -> 1.0, index 0 -> -1.0, index 30 -> inf.
        let mut cpu = cpu_with(&[
            enc_fp(0x78, 1, 16, 0, 3),
            enc_fp(0x78, 1, 0, 0, 4),
            enc_fp(0x78, 1, 30, 0, 5),
        ]);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(3), 1.0);
        assert_eq!(cpu.f32_of(4), -1.0);
        assert_eq!(cpu.f32_of(5), f32::INFINITY);
        assert_eq!(fflags(&cpu), 0);
        // FLI.D index 1 is the f64 min normal (2^-1022); FLI.H
        // index 16 is 1.0 (0x3c00).
        let mut cpu = cpu_with(&[enc_fp(0x79, 1, 1, 0, 3)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f64_of(3), 2f64.powi(-1022));
        let mut cpu = cpu_with(&[enc_fp(0x7a, 1, 16, 0, 3)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.f16_of(3), 0x3c00);
        // FCVTMOD.W.D: 2^32 + 5 -> 5, but out of range so NV is
        // set (Stage 2: the old code set no flags here); -1.5 ->
        // -1 with NX (inexact); inf -> 0 + NV.
        let mut cpu = cpu_with(&[enc_fp(0x61, 8, 1, 1, 3)]);
        cpu.set_f64(1, 4_294_967_301.0);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 5);
        assert_eq!(fflags(&cpu), 0x10);
        let mut cpu = cpu_with(&[enc_fp(0x61, 8, 1, 1, 3)]);
        cpu.set_f64(1, -1.5);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), (-1i64) as u64);
        assert_eq!(fflags(&cpu), 0x01); // NX: inexact
        let mut cpu = cpu_with(&[enc_fp(0x61, 8, 1, 1, 3)]);
        cpu.set_f64(1, f64::INFINITY);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(fflags(&cpu), 0x10); // NV
                                        // FLEQ.H: 1.0 <= 1.0 -> 1; qNaN -> 0, no flag.
        let mut cpu = cpu_with(&[enc_fp(0x52, 2, 1, 4, 3)]);
        cpu.set_f16(1, 0x3c00);
        cpu.set_f16(2, 0x3c00);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 1);
        let mut cpu = cpu_with(&[enc_fp(0x52, 2, 1, 4, 3)]);
        cpu.set_f16(1, 0x7e00);
        cpu.set_f16(2, 0x3c00);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 0);
        assert_eq!(fflags(&cpu), 0);
    }

    #[test]
    fn zimop_mop_writes_zero() {
        // MOP.R.0 (SYSTEM funct3 4, funct7 0x40): writes 0 to rd.
        let mop = (0x40u32 << 25) | (4 << 12) | (3 << 7) | 0x73;
        let mut cpu = cpu_with(&[mop]);
        cpu.set_reg(3, 42);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 0);
        // MOP.RR.0 (funct7 0x41, bit 25 set) also writes 0.
        let mop_rr = (0x41u32 << 25) | (4 << 12) | (3 << 7) | 0x73;
        let mut cpu = cpu_with(&[mop_rr]);
        cpu.set_reg(3, 42);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(3), 0);
        // SYSTEM funct3 4 with funct7 bit 6 clear is illegal.
        let bad = (4 << 12) | (3 << 7) | 0x73;
        let mut cpu = cpu_with(&[bad]);
        assert!(matches!(cpu.step(), StepOutcome::Trapped(_)));
    }

    #[test]
    fn sstc_stimecmp_drives_stip() {
        // stimecmp defaults to u64::MAX (never pending). Writing 0
        // makes time >= stimecmp immediately, so a mip read shows
        // STIP; writing MAX again clears it. time == cycles here
        // (the test bus has no CLINT).
        let code = [
            enc_i(0x14d, 1, 1, 3, 0x73), // csrrw x3, stimecmp, x1
            enc_i(0x344, 0, 2, 4, 0x73), // csrr x4, mip, x0
            enc_i(0x14d, 2, 1, 5, 0x73), // csrrw x5, stimecmp, x2
            enc_i(0x344, 0, 2, 6, 0x73), // csrr x6, mip, x0
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, 0);
        cpu.set_reg(2, u64::MAX);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.reg(3), u64::MAX); // old stimecmp
        assert_ne!(cpu.reg(4) & MIP_STIP, 0); // STIP pending
        assert_eq!(cpu.reg(5), 0); // old stimecmp
        assert_eq!(cpu.reg(6) & MIP_STIP, 0); // STIP clear again
    }

    #[test]
    fn sv48_satp_accepted_through_cpu() {
        // Sv48 (mode 9) is accepted via csrrw; Sv57 (mode 10) is
        // still ignored (see sv39_satp_warl_rejects_sv57_through_cpu).
        let code = [
            enc_i(0x180, 1, 1, 3, 0x73), // csrrw x3, satp, x1
            enc_i(0x180, 0, 2, 4, 0x73), // csrr x4, satp, x0
        ];
        let mut cpu = cpu_with(&code);
        cpu.set_reg(1, (9u64 << 60) | 0x42);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.reg(4), (9u64 << 60) | 0x42);
    }

    // --- Vector (RVV 1.0, Stage 3) ---

    fn enc_vop(funct6: u32, funct3: u32, vm: bool, vd: u32, vs1: u32, vs2: u32) -> u32 {
        (funct6 << 26)
            | ((vm as u32) << 25)
            | (vs2 << 20)
            | (vs1 << 15)
            | (funct3 << 12)
            | (vd << 7)
            | 0x57
    }

    fn enc_vsetvli(rd: u32, rs1: u32, vtype: u32) -> u32 {
        (vtype << 20) | (rs1 << 15) | (7 << 12) | (rd << 7) | 0x57
    }

    fn enc_vsetivli(rd: u32, uimm: u32, vtype: u32) -> u32 {
        // vsetivli: funct7 0x60 (bits 31 and 30 set) — funct7
        // 0x40 alone is vsetvl (verified with the assembler).
        (0x60 << 25) | (vtype << 20) | (uimm << 15) | (7 << 12) | (rd << 7) | 0x57
    }

    fn enc_vsetvl(rd: u32, rs1: u32, rs2: u32) -> u32 {
        (0x40 << 25) | (rs2 << 20) | (rs1 << 15) | (7 << 12) | (rd << 7) | 0x57
    }

    fn enc_vload(f3: u32, nf: u32, mop: u32, vm: bool, vd: u32, rs1: u32, vs2: u32) -> u32 {
        (nf << 29)
            | (mop << 26)
            | ((vm as u32) << 25)
            | (vs2 << 20)
            | (rs1 << 15)
            | (f3 << 12)
            | (vd << 7)
            | 0x07
    }

    fn enc_vstore(f3: u32, nf: u32, mop: u32, vm: bool, vd: u32, rs1: u32, vs2: u32) -> u32 {
        (nf << 29)
            | (mop << 26)
            | ((vm as u32) << 25)
            | (vs2 << 20)
            | (rs1 << 15)
            | (f3 << 12)
            | (vd << 7)
            | 0x27
    }

    /// A CPU with VS enabled (VS=Dirty), like `cpu_with` but
    /// with the vector unit on.
    fn cpu_vec(code: &[u32]) -> Cpu<FlatMemory> {
        let mut cpu = cpu_with(code);
        cpu.csrs
            .write(CSR_MSTATUS, cpu.csrs.raw(CSR_MSTATUS) | MSTATUS_VS_DIRTY);
        cpu
    }

    #[test]
    fn vector_vsetvli_vsetivli_vsetvl() {
        // vsetvli x5, x0, e32/m1 (vtype 16): avl 0 -> VLMAX 4.
        // vsetivli x6, 3, e8/m2 (vtype 1): vl = 3.
        // vsetvl x7, x8, x9 (e16/m1, vtype 8): avl 5 -> vl 5
        // (vlmax 8).
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vsetivli(6, 3, 1),
            enc_vsetvl(7, 8, 9),
        ];
        let mut cpu = cpu_vec(&code);
        cpu.set_reg(8, 5);
        cpu.set_reg(9, 8);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.reg(5), 4);
        assert_eq!(cpu.reg(6), 3);
        assert_eq!(cpu.reg(7), 5);
        assert_eq!(cpu.vec.vl, 5);
        assert_eq!(cpu.vec.vtype, 8);
        assert_eq!(cpu.vec.vstart, 0);
    }

    #[test]
    fn vector_vs_off_traps_and_vill() {
        // With VS off, vsetvli traps as illegal.
        let code = [enc_vsetvli(5, 0, 16)];
        let mut cpu = cpu_with(&code);
        assert!(matches!(cpu.step(), StepOutcome::Trapped(_)));
        // With VS on, an illegal vtype (SEW code 4) sets
        // vl = 0 and vtype.vill, and a later vadd traps.
        let code = [
            enc_vsetvli(5, 0, 0x20),      // sew code 4 -> vill
            enc_vop(0, 0, true, 1, 3, 2), // vadd.vv v1, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.reg(5), 0);
        assert_eq!(cpu.vec.vl, 0);
        assert_ne!(cpu.vec.vtype & (1 << 63), 0);
        assert!(matches!(cpu.step(), StepOutcome::Trapped(_)));
    }

    #[test]
    fn vector_int_add_sub_and_scalar_forms() {
        let code = [
            enc_vsetvli(5, 0, 16),                // e32, m1, vl 4
            enc_vop(0b000000, 0, true, 1, 3, 2),  // vadd.vv v1, v2, v3
            enc_vop(0b000010, 0, true, 4, 3, 2),  // vsub.vv v4, v2, v3
            enc_vop(0b000000, 4, true, 5, 10, 2), // vadd.vx v5, v2, x10
            enc_vop(0b000000, 3, true, 6, 29, 2), // vadd.vi v6, v2, -3
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, 10 + i);
            cpu.vec.set_elem(3, 4, i, 1 + i);
        }
        cpu.set_reg(10, 100);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        for i in 0..4u64 {
            assert_eq!(cpu.vec.elem(1, 4, i), 11 + 2 * i);
            assert_eq!(cpu.vec.elem(4, 4, i), 9);
            assert_eq!(cpu.vec.elem(5, 4, i), 110 + i);
            assert_eq!(cpu.vec.elem(6, 4, i), 7 + i);
        }
        assert_eq!(cpu.vec.vstart, 0);
        // VS is Dirty after vector instructions.
        assert_eq!(
            cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_VS_MASK,
            MSTATUS_VS_DIRTY
        );
    }

    #[test]
    fn vector_masking_leaves_inactive_elements() {
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b000000, 0, false, 1, 3, 2), // vadd.vv v1, v2, v3, v0.t
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, 10);
            cpu.vec.set_elem(3, 4, i, 1);
            cpu.vec.set_elem(1, 4, i, 0xdead);
        }
        cpu.vec.set_mask_bit(0, true);
        cpu.vec.set_mask_bit(1, false);
        cpu.vec.set_mask_bit(2, true);
        cpu.vec.set_mask_bit(3, false);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 11);
        assert_eq!(cpu.vec.elem(1, 4, 1), 0xdead);
        assert_eq!(cpu.vec.elem(1, 4, 2), 11);
        assert_eq!(cpu.vec.elem(1, 4, 3), 0xdead);
    }

    #[test]
    fn vector_mclass_mul_and_mac() {
        // vmul family (funct3 2) and vmacc family (funct3 2),
        // plus the VX forms (funct3 6). a = vs2, b = vs1.
        let code = [
            enc_vsetvli(5, 0, 16),                // e32, vl 4
            enc_vop(0b100101, 2, true, 1, 3, 2),  // vmul.vv v1, v2, v3
            enc_vop(0b100111, 2, true, 4, 3, 2),  // vmulh.vv v4, v2, v3
            enc_vop(0b100100, 2, true, 5, 3, 2),  // vmulhu.vv v5, v2, v3
            enc_vop(0b101101, 2, true, 6, 3, 2),  // vmacc.vv v6, v2, v3
            enc_vop(0b101001, 2, true, 7, 3, 2),  // vmadd.vv v7, v2, v3
            enc_vop(0b100101, 6, true, 8, 10, 2), // vmul.vx v8, v2, x10
        ];
        let mut cpu = cpu_vec(&code);
        // v2 = [-2, 3, -4, 5], v3 = [3, -2, 7, 2].
        let a = [-2i64, 3, -4, 5];
        let b = [3i64, -2, 7, 2];
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, a[i as usize] as u64);
            cpu.vec.set_elem(3, 4, i, b[i as usize] as u64);
            cpu.vec.set_elem(6, 4, i, 100);
            cpu.vec.set_elem(7, 4, i, 100);
        }
        cpu.set_reg(10, 3);
        assert_eq!(cpu.run(7), RunOutcome::Completed);
        for i in 0..4u64 {
            let (x, y) = (a[i as usize], b[i as usize]);
            assert_eq!(
                cpu.vec.elem(1, 4, i),
                (x.wrapping_mul(y)) as u64 & 0xffff_ffff
            );
            // vmulh: high 32 bits of signed * signed.
            assert_eq!(
                cpu.vec.elem(4, 4, i),
                (((x as i128 * y as i128) >> 32) as u64) & 0xffff_ffff
            );
            // vmulhu: high 32 bits of unsigned * unsigned
            // (of the 32-bit element values).
            assert_eq!(
                cpu.vec.elem(5, 4, i),
                (((x as u32 as u128 * y as u32 as u128) >> 32) as u64) & 0xffff_ffff
            );
            // vmacc: 100 + a*b.
            assert_eq!(cpu.vec.elem(6, 4, i), (100 + x * y) as u64 & 0xffff_ffff);
            // vmadd: b*100 + a.
            assert_eq!(cpu.vec.elem(7, 4, i), (y * 100 + x) as u64 & 0xffff_ffff);
            // vmul.vx: a * 3.
            assert_eq!(cpu.vec.elem(8, 4, i), (x * 3) as u64 & 0xffff_ffff);
        }
    }

    #[test]
    fn vector_shifts_and_narrowing() {
        let code = [
            enc_vsetvli(5, 0, 16),               // e32, vl 4
            enc_vop(0b100101, 0, true, 1, 3, 2), // vsll.vv v1, v2, v3
            enc_vop(0b101000, 0, true, 4, 3, 2), // vsrl.vv v4, v2, v3
            enc_vop(0b101001, 0, true, 5, 3, 2), // vsra.vv v5, v2, v3
            enc_vop(0b101010, 0, true, 7, 3, 2), // vssrl.vv v7, v2, v3
            enc_vop(0b101100, 3, true, 8, 8, 2), // vnsrl.wi v8, v2, 8
        ];
        let mut cpu = cpu_vec(&code);
        // v2 = [0x100, 0x200, -16, -1] (e32), v3 = shifts [1,2,3,4].
        let a = [0x100u64, 0x200, (-16i64) as u64, (-1i64) as u64];
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, a[i as usize]);
            cpu.vec.set_elem(3, 4, i, i + 1);
        }
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 0x200);
        assert_eq!(cpu.vec.elem(1, 4, 1), 0x800);
        assert_eq!(cpu.vec.elem(1, 4, 2), (-16i64 << 3) as u64 & 0xffff_ffff);
        assert_eq!(cpu.vec.elem(1, 4, 3), (-1i64 << 4) as u64 & 0xffff_ffff);
        assert_eq!(cpu.vec.elem(4, 4, 0), 0x80);
        assert_eq!(cpu.vec.elem(4, 4, 1), 0x80);
        assert_eq!(cpu.vec.elem(4, 4, 2), 0x1fff_fffe); // 0xfffffff0 >> 3
        assert_eq!(cpu.vec.elem(4, 4, 3), 0x0fff_ffff);
        assert_eq!(cpu.vec.elem(5, 4, 0), 0x80);
        assert_eq!(cpu.vec.elem(5, 4, 1), 0x80);
        assert_eq!(cpu.vec.elem(5, 4, 2), (-2i64) as u64 & 0xffff_ffff);
        assert_eq!(cpu.vec.elem(5, 4, 3), (-1i64) as u64 & 0xffff_ffff);
        // vssrl: (a >> s) with RNE rounding; no remainder here.
        assert_eq!(cpu.vec.elem(7, 4, 0), 0x80);
        assert_eq!(cpu.vec.elem(7, 4, 1), 0x80);
        // vnsrl.wi v8, v2, 8: narrow the wide view of v2.
        // Wide element 0 = 0x0000020000000100 -> >> 8 = 0x200000001
        // -> low 32 bits = 1.
        assert_eq!(cpu.vec.elem(8, 4, 0), 1);
    }

    #[test]
    fn vector_vsmul_rounding() {
        // vsmul: (a * b) >> SEW with RNE (vxrm) rounding.
        let code = [
            enc_vsetvli(5, 0, 16),               // e32, vl 4
            enc_vop(0b100111, 0, true, 1, 3, 2), // vsmul.vv v1, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        // Products: 2^30, 2^31, 3*2^30, 2^32 -> >> 32 gives
        // 0.25 -> 0, 0.5 -> 0 (ties to even), 0.75 -> 1, 1 -> 1.
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, 0x4000_0000);
            cpu.vec.set_elem(3, 4, i, i + 1);
        }
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 0);
        assert_eq!(cpu.vec.elem(1, 4, 1), 0);
        assert_eq!(cpu.vec.elem(1, 4, 2), 1);
        assert_eq!(cpu.vec.elem(1, 4, 3), 1);
    }

    #[test]
    fn vector_fp_fma_sgnj_moves() {
        let code = [
            enc_vsetvli(5, 0, 16),               // e32, vl 4
            enc_vop(0b101100, 1, true, 1, 3, 2), // vfmacc.vv v1, v2, v3
            enc_vop(0b101000, 1, true, 4, 3, 2), // vfmadd.vv v4, v2, v3
            enc_vop(0b001000, 1, true, 5, 3, 2), // vfsgnj.vv v5, v2, v3
            enc_vop(0b001001, 1, true, 6, 3, 2), // vfsgnjn.vv v6, v2, v3
            enc_vop(0b001010, 1, true, 7, 3, 2), // vfsgnjx.vv v7, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        // v2 = [1.5, -2.0, 3.0, -4.0], v3 = [2.0, 2.0, -2.0, -2.0].
        let a = [1.5f32, -2.0, 3.0, -4.0];
        let b = [2.0f32, 2.0, -2.0, -2.0];
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, a[i as usize].to_bits() as u64);
            cpu.vec.set_elem(3, 4, i, b[i as usize].to_bits() as u64);
            cpu.vec.set_elem(1, 4, i, 10.0f32.to_bits() as u64);
            cpu.vec.set_elem(4, 4, i, 10.0f32.to_bits() as u64);
        }
        assert_eq!(cpu.run(6), RunOutcome::Completed);
        for i in 0..4u64 {
            // vfmacc: 10 + a*b.
            assert_eq!(
                f32::from_bits(cpu.vec.elem(1, 4, i) as u32),
                10.0 + a[i as usize] * b[i as usize]
            );
            // vfmadd: b*10 + a.
            assert_eq!(
                f32::from_bits(cpu.vec.elem(4, 4, i) as u32),
                b[i as usize] * 10.0 + a[i as usize]
            );
            // vfsgnj: sign of b (vs1), magnitude of a (vs2).
            let want = a[i as usize].abs()
                * if b[i as usize].is_sign_negative() {
                    -1.0
                } else {
                    1.0
                };
            assert_eq!(f32::from_bits(cpu.vec.elem(5, 4, i) as u32), want);
            // vfsgnjn: negated sign of b.
            let want = a[i as usize].abs()
                * if b[i as usize].is_sign_negative() {
                    1.0
                } else {
                    -1.0
                };
            assert_eq!(f32::from_bits(cpu.vec.elem(6, 4, i) as u32), want);
            // vfsgnjx: sign of a XOR sign of b.
            let neg = a[i as usize].is_sign_negative() ^ b[i as usize].is_sign_negative();
            let want = a[i as usize].abs() * if neg { -1.0 } else { 1.0 };
            assert_eq!(f32::from_bits(cpu.vec.elem(7, 4, i) as u32), want);
        }
        // vfmv.f.s / vfmv.s.f round trip.
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b010000, 1, true, 10, 0, 2), // vfmv.f.s f10, v2
            enc_vop(0b010000, 5, true, 1, 10, 0), // vfmv.s.f v1, f10
        ];
        let mut cpu = cpu_vec(&code);
        cpu.vec.set_elem(2, 4, 0, 2.5f32.to_bits() as u64);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.f32_of(10), 2.5);
        assert_eq!(f32::from_bits(cpu.vec.elem(1, 4, 0) as u32), 2.5);
    }

    #[test]
    fn vector_unmasked_ma_does_not_clobber() {
        // Regression: fill_masked_off_ones used to fill by
        // v0's bits even for unmasked (vm == 1) operations, so
        // with ma set and v0 all zero it overwrote every freshly
        // written element with 0xFF. v0 is not a mask for an
        // unmasked op, so the results must survive.
        let code = [
            enc_vsetvli(5, 0, 208),              // e32, m1, ta, ma
            enc_vop(0b000000, 0, true, 1, 3, 2), // vadd.vv v1, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, 10);
            cpu.vec.set_elem(3, 4, i, 1);
        }
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        for i in 0..4u64 {
            assert_eq!(cpu.vec.elem(1, 4, i), 11);
        }
    }

    #[test]
    fn vector_unit_load_store_round_trip() {
        let code = [
            enc_u(2, 10, 0x37),                  // lui x10, 2 (0x2000)
            enc_u(3, 11, 0x37),                  // lui x11, 3 (0x3000)
            enc_vsetvli(5, 0, 16),               // e32, vl 4
            enc_vload(6, 0, 0, true, 1, 10, 0),  // vle32.v v1, (x10)
            enc_vstore(6, 0, 0, true, 1, 11, 0), // vse32.v v1, (x11)
        ];
        let mut cpu = cpu_vec(&code);
        let data: Vec<u8> = (0..4u32)
            .flat_map(|i| (100 + i * 10).to_le_bytes())
            .collect();
        assert!(cpu.bus.write_bytes(0x2000, &data));
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        for i in 0..4u64 {
            assert_eq!(cpu.vec.elem(1, 4, i), 100 + i * 10);
            assert_eq!(
                cpu.bus.read_u32(0x3000 + i * 4).unwrap(),
                100 + i as u32 * 10
            );
        }
    }

    #[test]
    fn vector_strided_and_indexed_loads() {
        let code = [
            enc_u(2, 10, 0x37),                  // lui x10, 2
            enc_vsetvli(5, 0, 16),               // e32, vl 4
            enc_vload(6, 0, 2, true, 1, 10, 11), // vlse32.v v1, (x10), x11
            enc_vload(6, 0, 1, true, 4, 10, 2),  // vluxei32.v v4, (x10), v2
        ];
        let mut cpu = cpu_vec(&code);
        cpu.set_reg(11, 8); // stride 8
        for i in 0..8u64 {
            assert!(cpu.bus.write_u32(0x2000 + i * 4, 1000 + i as u32).is_ok());
        }
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, (3 - i) * 8); // indices 24, 16, 8, 0
        }
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 1000);
        assert_eq!(cpu.vec.elem(1, 4, 1), 1002);
        assert_eq!(cpu.vec.elem(1, 4, 2), 1004);
        assert_eq!(cpu.vec.elem(1, 4, 3), 1006);
        assert_eq!(cpu.vec.elem(4, 4, 0), 1006);
        assert_eq!(cpu.vec.elem(4, 4, 1), 1004);
        assert_eq!(cpu.vec.elem(4, 4, 2), 1002);
        assert_eq!(cpu.vec.elem(4, 4, 3), 1000);
    }

    #[test]
    fn vector_indexed_sew_differs_from_index_eew() {
        // vluxei32/vsuxei32 with SEW=8: encoded EEW (32) is the
        // index width; data elements are SEW-wide bytes. Using
        // EEW for the data width reads/writes 4-byte elements.
        let code = [
            enc_u(2, 10, 0x37),                  // lui x10, 2 (0x2000)
            enc_u(3, 11, 0x37),                  // lui x11, 3 (0x3000)
            enc_vsetvli(5, 12, 2),               // e8/m4, avl x12=16
            enc_vload(6, 0, 1, true, 0, 10, 4),  // vluxei32.v v0, (x10), v4
            enc_vstore(6, 0, 1, true, 0, 11, 4), // vsuxei32.v v0, (x11), v4
        ];
        let mut cpu = cpu_vec(&code);
        cpu.set_reg(12, 16);
        for i in 0..16u64 {
            cpu.vec.set_elem(4, 4, i, i * 8); // byte offsets
            assert!(cpu.bus.write_u8(0x2000 + i * 8, 0x40 + i as u8).is_ok());
            assert!(cpu.bus.write_u8(0x3000 + i * 8, 0xa5).is_ok());
        }
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        for i in 0..16u64 {
            assert_eq!(cpu.vec.elem(0, 1, i), 0x40 + i);
            assert_eq!(cpu.bus.read_u8(0x3000 + i * 8).unwrap(), 0x40 + i as u8);
            // Neighbour byte must not be written by a wider store.
            assert_eq!(cpu.bus.read_u8(0x3000 + i * 8 + 1).unwrap(), 0);
        }
    }

    #[test]
    fn vector_vset_avl_zero_and_keep_vl() {
        // RVV 6.2 AVL semantics: x[rs1]=0 with rs1 != x0 gives
        // vl=0 (a vector memcpy entered with n=0 must copy
        // nothing); rs1=x0, rd!=x0 gives VLMAX; rs1=x0, rd=x0
        // keeps vl. Collapsing AVL=0 to VLMAX corrupted memory
        // in exactly the kernel memcpy shape.
        let code = [
            enc_vsetvli(5, 12, 3), // vsetvli x5, x12, e8/m8; x12=0
            enc_vsetivli(6, 0, 0), // vsetivli x6, 0, e8/m1
            enc_vsetvli(5, 13, 3), // vsetvli x5, x13, e8/m8; x13=5
            enc_vsetvli(0, 0, 3),  // vsetvli x0, x0, e8/m8 (keep vl)
            enc_vsetvli(7, 0, 3),  // vsetvli x7, x0, e8/m8 (VLMAX)
        ];
        let mut cpu = cpu_vec(&code);
        cpu.set_reg(12, 0);
        cpu.set_reg(13, 5);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.reg(5), 0);
        assert_eq!(cpu.vec.vl, 0);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.reg(6), 0);
        assert_eq!(cpu.vec.vl, 0);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.reg(5), 5);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.vec.vl, 5, "keep-vl reconfiguration");
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.reg(7), 128);
        assert_eq!(cpu.vec.vl, 128);
    }

    #[test]
    fn vector_segment_lmul2_field_stride() {
        // vlseg2e8 at LMUL=2: fields are EMUL=2 registers
        // apart (v8/v9 = field 0, v10/v11 = field 1), not
        // vd+f. Writing field 1 at v9 clobbered field 0.
        let code = [
            enc_u(2, 10, 0x37),                 // lui x10, 2
            enc_vsetvli(5, 12, 1),              // e8/m2, avl x12=32
            enc_vload(0, 1, 0, true, 8, 10, 0), // vlseg2e8.v v8, (x10)
        ];
        let mut cpu = cpu_vec(&code);
        cpu.set_reg(12, 32);
        for i in 0..64u64 {
            assert!(cpu.bus.write_u8(0x2000 + i, i as u8).is_ok());
        }
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        for i in 0..32u64 {
            assert_eq!(cpu.vec.elem(8, 1, i), (2 * i), "field0[{i}]");
            assert_eq!(cpu.vec.elem(10, 1, i), (2 * i + 1), "field1[{i}]");
        }
    }

    #[test]
    fn vector_segment_load_store() {
        let code = [
            enc_u(2, 10, 0x37),                  // lui x10, 2
            enc_u(3, 11, 0x37),                  // lui x11, 3
            enc_vsetvli(5, 0, 16),               // e32, vl 4
            enc_vload(6, 1, 0, true, 4, 10, 0),  // vlseg2e32.v v4, (x10)
            enc_vstore(6, 1, 0, true, 4, 11, 0), // vsseg2e32.v v4, (x11)
        ];
        let mut cpu = cpu_vec(&code);
        // Interleaved: a0 b0 a1 b1 a2 b2 a3 b3.
        let mut data = Vec::new();
        for i in 0..4u32 {
            data.extend_from_slice(&(10 + i).to_le_bytes());
            data.extend_from_slice(&(20 + i).to_le_bytes());
        }
        assert!(cpu.bus.write_bytes(0x2000, &data));
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        for i in 0..4u64 {
            assert_eq!(cpu.vec.elem(4, 4, i), 10 + i);
            assert_eq!(cpu.vec.elem(5, 4, i), 20 + i);
            assert_eq!(cpu.bus.read_u32(0x3000 + i * 8).unwrap(), 10 + i as u32);
            assert_eq!(cpu.bus.read_u32(0x3000 + i * 8 + 4).unwrap(), 20 + i as u32);
        }
    }

    #[test]
    fn vector_fp_add_mul() {
        let code = [
            enc_vsetvli(5, 0, 16),               // e32, vl 4
            enc_vop(0b000000, 1, true, 1, 3, 2), // vfadd.vv v1, v2, v3
            enc_vop(0b100100, 1, true, 4, 3, 2), // vfmul.vv v4, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec
                .set_elem(2, 4, i, (1.5f32 + i as f32).to_bits() as u64);
            cpu.vec.set_elem(3, 4, i, 2.0f32.to_bits() as u64);
        }
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        for i in 0..4u64 {
            assert_eq!(f32::from_bits(cpu.vec.elem(1, 4, i) as u32), 3.5 + i as f32);
            assert_eq!(
                f32::from_bits(cpu.vec.elem(4, 4, i) as u32),
                (1.5 + i as f32) * 2.0
            );
        }
        // Half precision: 1.0..8.0 plus 1.0 -> 2.0..9.0.
        // (f16 bits: 1.0 = 0x3c00, 2.0 = 0x4000, 3.0 = 0x4200,
        // 4.0 = 0x4400, 5.0 = 0x4500, 6.0 = 0x4600, 7.0 = 0x4700,
        // 8.0 = 0x4800, 9.0 = 0x4900.)
        let code = [
            enc_vsetvli(5, 0, 8),                // e16, m1, vl 8
            enc_vop(0b000000, 1, true, 1, 3, 2), // vfadd.vv v1, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        let h = [
            0x3c00u64, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800,
        ];
        let want = [
            0x4000u64, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0x4880,
        ];
        for i in 0..8u64 {
            cpu.vec.set_elem(2, 2, i, h[i as usize]);
            cpu.vec.set_elem(3, 2, i, 0x3c00);
        }
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        for i in 0..8u64 {
            assert_eq!(cpu.vec.elem(1, 2, i), want[i as usize]);
        }
    }

    #[test]
    fn vector_vstart_resumes_and_clears() {
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b000000, 0, true, 1, 3, 2), // vadd.vv v1, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, 10);
            cpu.vec.set_elem(3, 4, i, 1);
            cpu.vec.set_elem(1, 4, i, 0xdead);
        }
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        cpu.vec.vstart = 2;
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 0xdead);
        assert_eq!(cpu.vec.elem(1, 4, 1), 0xdead);
        assert_eq!(cpu.vec.elem(1, 4, 2), 11);
        assert_eq!(cpu.vec.elem(1, 4, 3), 11);
        assert_eq!(cpu.vec.vstart, 0);
    }

    #[test]
    fn vector_compare_and_mask_logic() {
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b011000, 0, true, 1, 3, 2), // vmseq.vv v1, v2, v3
            enc_vop(0b011001, 2, true, 4, 6, 5), // vmand.mm v4, v5, v6
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, i);
            cpu.vec.set_elem(3, 4, i, if i % 2 == 0 { i } else { 99 });
        }
        // Mask operands for vmand live in their own registers
        // (mask bits share bytes with element data, so writing
        // them into v2/v3 would corrupt the vmseq operands):
        // v5 bits 0,1 set; v6 bits 1,2 set.
        cpu.vec.set_mask_bit_in(5, 0, true);
        cpu.vec.set_mask_bit_in(5, 1, true);
        cpu.vec.set_mask_bit_in(6, 1, true);
        cpu.vec.set_mask_bit_in(6, 2, true);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        // vmseq: elements 0 and 2 equal.
        assert!(cpu.v_mask_of(1, 0));
        assert!(!cpu.v_mask_of(1, 1));
        assert!(cpu.v_mask_of(1, 2));
        assert!(!cpu.v_mask_of(1, 3));
        // vmand: only bit 1 is set in both.
        assert!(!cpu.v_mask_of(4, 0));
        assert!(cpu.v_mask_of(4, 1));
        assert!(!cpu.v_mask_of(4, 2));
        assert!(!cpu.v_mask_of(4, 3));
    }

    #[test]
    fn vector_reduction_and_widening() {
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b000000, 2, true, 1, 3, 2), // vredsum.vs v1, v2, v3
            enc_vop(0b110000, 2, true, 4, 3, 2), // vwaddu.vv v4, v2, v3
            enc_vop(0b110000, 6, true, 7, 10, 2), // vwaddu.vx v7, v2, x10
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, i + 1);
            cpu.vec.set_elem(3, 4, i, 10);
        }
        cpu.set_reg(10, 100);
        assert_eq!(cpu.run(4), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 20); // 10 + 1+2+3+4
        for i in 0..4u64 {
            assert_eq!(cpu.vec.elem(4, 8, i), 11 + i);
            assert_eq!(cpu.vec.elem(7, 8, i), 101 + i);
        }
    }

    #[test]
    fn vector_carry_add_uses_v0_as_operand() {
        // vadc/vmadc take the carry-in from v0 and write every
        // element (v0 is an operand, not a predication mask).
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b010000, 0, false, 1, 3, 2), // vadc.vvm v1, v2, v3, v0
            enc_vop(0b010001, 0, false, 4, 3, 2), // vmadc.vvm v4, v2, v3, v0
        ];
        let mut cpu = cpu_vec(&code);
        cpu.vec.set_elem(2, 4, 0, 0xffff_ffff);
        cpu.vec.set_elem(3, 4, 0, 1);
        for i in 1..4u64 {
            cpu.vec.set_elem(2, 4, i, 5);
            cpu.vec.set_elem(3, 4, i, 1);
        }
        cpu.vec.set_mask_bit(1, true); // carry-in for element 1
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 0); // 0xffffffff + 1 wraps
        assert_eq!(cpu.vec.elem(1, 4, 1), 7); // 5 + 1 + carry 1
        assert_eq!(cpu.vec.elem(1, 4, 2), 6);
        assert_eq!(cpu.vec.elem(1, 4, 3), 6);
        assert!(cpu.v_mask_of(4, 0)); // carry out of element 0
        assert!(!cpu.v_mask_of(4, 1));
        assert!(!cpu.v_mask_of(4, 2));
        assert!(!cpu.v_mask_of(4, 3));
    }

    #[test]
    fn vector_slide_and_gather() {
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b001110, 4, true, 1, 10, 2), // vslideup.vx v1, v2, x10
            enc_vop(0b001100, 0, true, 4, 3, 2),  // vrgather.vv v4, v2, v3
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, 10 + i);
            cpu.vec.set_elem(3, 4, i, 3 - i);
            cpu.vec.set_elem(1, 4, i, 0xdead);
        }
        cpu.set_reg(10, 2);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 0xdead);
        assert_eq!(cpu.vec.elem(1, 4, 1), 0xdead);
        assert_eq!(cpu.vec.elem(1, 4, 2), 10);
        assert_eq!(cpu.vec.elem(1, 4, 3), 11);
        assert_eq!(cpu.vec.elem(4, 4, 0), 13);
        assert_eq!(cpu.vec.elem(4, 4, 1), 12);
        assert_eq!(cpu.vec.elem(4, 4, 2), 11);
        assert_eq!(cpu.vec.elem(4, 4, 3), 10);
    }

    #[test]
    fn vector_merge_and_move() {
        let code = [
            enc_vsetvli(5, 0, 16),
            enc_vop(0b010111, 0, false, 1, 3, 2), // vmerge.vvm v1, v2, v3, v0
            enc_vop(0b010111, 4, true, 4, 10, 0), // vmv.v.x v4, x10
        ];
        let mut cpu = cpu_vec(&code);
        for i in 0..4u64 {
            cpu.vec.set_elem(2, 4, i, 100 + i);
            cpu.vec.set_elem(3, 4, i, 200 + i);
        }
        cpu.vec.set_mask_bit(0, true);
        cpu.vec.set_mask_bit(1, false);
        cpu.vec.set_mask_bit(2, true);
        cpu.vec.set_mask_bit(3, false);
        cpu.set_reg(10, 42);
        assert_eq!(cpu.run(3), RunOutcome::Completed);
        assert_eq!(cpu.vec.elem(1, 4, 0), 200);
        assert_eq!(cpu.vec.elem(1, 4, 1), 101);
        assert_eq!(cpu.vec.elem(1, 4, 2), 202);
        assert_eq!(cpu.vec.elem(1, 4, 3), 103);
        for i in 0..4u64 {
            assert_eq!(cpu.vec.elem(4, 4, i), 42);
        }
    }

    #[test]
    fn vector_csrs_vlenb_vl_vtype_vstart() {
        let code = [
            enc_i(0xc22, 0, 2, 5, 0x73), // csrr x5, vlenb
            enc_vsetvli(6, 0, 16),       // e32, vl 4
            enc_i(0xc20, 0, 2, 7, 0x73), // csrr x7, vl
            enc_i(0xc21, 0, 2, 8, 0x73), // csrr x8, vtype
            enc_i(0x008, 0, 2, 9, 0x73), // csrr x9, vstart
        ];
        let mut cpu = cpu_vec(&code);
        assert_eq!(cpu.run(5), RunOutcome::Completed);
        assert_eq!(cpu.reg(5), 16); // vlenb, readable with VS on
        assert_eq!(cpu.reg(6), 4); // vl from vsetvli
        assert_eq!(cpu.reg(7), 4);
        assert_eq!(cpu.reg(8), 16);
        assert_eq!(cpu.reg(9), 0);
        // vlenb is readable even with VS off; vl is not.
        let mut cpu = cpu_with(&[enc_i(0xc22, 0, 2, 5, 0x73)]);
        assert_eq!(cpu.run(1), RunOutcome::Completed);
        assert_eq!(cpu.reg(5), 16);
        let mut cpu = cpu_with(&[enc_i(0xc20, 0, 2, 5, 0x73)]);
        assert!(matches!(cpu.step(), StepOutcome::Trapped(_)));
    }

    #[test]
    fn vector_load_fault_sets_vstart() {
        let code = [
            enc_u(0x20, 10, 0x37),              // lui x10, 0x20 (0x20000, unmapped)
            enc_vsetvli(5, 0, 16),              // e32, vl 4
            enc_vload(6, 0, 0, true, 1, 10, 0), // vle32.v v1, (x10)
        ];
        let mut cpu = cpu_vec(&code);
        assert_eq!(cpu.run(2), RunOutcome::Completed);
        assert!(matches!(cpu.step(), StepOutcome::Trapped(_)));
        assert_eq!(cpu.vec.vstart, 0); // faulted on element 0
    }

    #[test]
    fn vector_decode_encodings() {
        use crate::decode::decode;
        // vadd.vv v1, v2, v3
        assert!(matches!(
            decode(enc_vop(0, 0, true, 1, 3, 2)),
            Instruction::VOp {
                funct6: 0,
                funct3: 0,
                ..
            }
        ));
        // vle32.v v1, (x10)
        assert!(matches!(
            decode(enc_vload(6, 0, 0, true, 1, 10, 0)),
            Instruction::VLoad {
                eew: 32,
                mop: 0,
                ..
            }
        ));
        // vse32.v v1, (x10)
        assert!(matches!(
            decode(enc_vstore(6, 0, 0, true, 1, 10, 0)),
            Instruction::VStore { eew: 32, .. }
        ));
        // vsetvli / vsetivli / vsetvl
        assert!(matches!(
            decode(enc_vsetvli(5, 0, 16)),
            Instruction::VSet { kind: 0, .. }
        ));
        assert!(matches!(
            decode(enc_vsetivli(5, 3, 16)),
            Instruction::VSet { kind: 1, .. }
        ));
        assert!(matches!(
            decode(enc_vsetvl(5, 6, 7)),
            Instruction::VSet { kind: 2, .. }
        ));
        // misa has the V bit after Cpu::new.
        let cpu = cpu_vec(&[]);
        assert_ne!(cpu.csrs.raw(CSR_MISA) & (1 << 21), 0);
    }

    const HRET: u32 = 0x2020_0073;

    /// HLV encoding: funct7 (bits 31:25), rs2 sub-opcode, rs1,
    /// funct3 4, rd, opcode 0x73.
    fn enc_hlv(funct7: u32, rs2: u32, rs1: u32, rd: u32) -> u32 {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (4 << 12) | (rd << 7) | 0x73
    }

    /// HSV encoding: funct7, rs2 (data), rs1, funct3 4, rd=0.
    fn enc_hsv(funct7: u32, rs2: u32, rs1: u32) -> u32 {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (4 << 12) | 0x73
    }

    /// HFENCE encoding: funct7, rs1, rs2, funct3 0, rd=0.
    fn enc_hfence(funct7: u32, rs1: u32, rs2: u32) -> u32 {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | 0x73
    }

    fn pte(ppn: u64, flags: u64) -> u64 {
        (ppn << 10) | flags
    }

    /// A CPU in HS-mode on a translating bus, with a guest set
    /// up: VS-stage (vsatp Sv39, root PPN 3) maps VA 0x1000 ->
    /// GPA 0x1000 (guest data, byte 0x42 at PA 0x2000) and VA
    /// 0x2000 -> GPA 0x2000 (guest code, the program itself at
    /// PA 0x1000); the G-stage (hgatp Sv39x4, root PPN 12)
    /// maps GPA 0x1000 -> PA 0x2000, GPA 0x2000 -> PA 0x1000,
    /// and identity-maps the VS table pages. Code runs at
    /// 0x1000 in HS-mode (satp Bare) or at 0x2000 in VS-mode.
    fn cpu_hyp(code: &[u32]) -> Cpu<Sv39Memory<FlatMemory>> {
        let mut phys = FlatMemory::new(0, 0x10000);
        let mut bytes = Vec::new();
        for word in code {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        assert!(phys.write_bytes(0x1000, &bytes));
        let w = |m: &mut FlatMemory, addr: u64, v: u64| {
            m.write_u64(addr, v).unwrap();
        };
        // S-page leaf (no U): a VS-mode fetch may not come
        // from a U page, and HLV at VS effective privilege
        // needs no SUM for an S page.
        let s_leaf = 1 | 2 | 4 | 8 | 0x40 | 0x80;
        // G-stage leaves need U (privilege is always U there).
        let g_leaf = s_leaf | 16;
        w(&mut phys, 0x3000, pte(4, 1)); // VS root[0] -> L1
        w(&mut phys, 0x4000, pte(5, 1)); // VS L1[0] -> L0
        w(&mut phys, 0x5008, pte(1, s_leaf)); // VA 0x1000 -> GPA 0x1000
        w(&mut phys, 0x5010, pte(2, s_leaf)); // VA 0x2000 -> GPA 0x2000
        w(&mut phys, 0xc000, pte(13, 1)); // G root[0] -> L1
        w(&mut phys, 0xd000, pte(14, 1)); // G L1[0] -> L0
        w(&mut phys, 0xe008, pte(2, g_leaf)); // GPA 0x1000 -> PA 0x2000
        w(&mut phys, 0xe010, pte(1, g_leaf)); // GPA 0x2000 -> PA 0x1000
        w(&mut phys, 0xe018, pte(3, g_leaf)); // VS tables identity
        w(&mut phys, 0xe020, pte(4, g_leaf));
        w(&mut phys, 0xe028, pte(5, g_leaf));
        phys.write_u8(0x2000, 0x42).unwrap();
        let mut cpu = Cpu::new(Sv39Memory::new(phys));
        cpu.pc = 0x1000;
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu.csrs.raw_write(CSR_HGATP, (8u64 << 60) | 12);
        cpu.csrs.raw_write(CSR_VSATP, (8u64 << 60) | 3);
        cpu.csrs.raw_write(CSR_HSTATUS, HSTATUS_SPVP);
        cpu.csrs.raw_write(CSR_VSSTATUS, MSTATUS_SUM);
        cpu.csrs.raw_write(CSR_MTVEC, 0x8000);
        // (Stage 8, PMP): the firmware grant, as in cpu_sv39 —
        // without it the per-step PMP push (all-OFF) would deny
        // every HS/VS-mode access.
        cpu.csrs.apply_firmware_pmp();
        cpu
    }

    #[test]
    fn hypervisor_hlv_reads_guest_memory() {
        // lui x10, 1 (x10 = 0x1000); hlv.b x11, (x10).
        let mut cpu = cpu_hyp(&[enc_u(1, 10, 0x37), enc_hlv(0x30, 0, 10, 11)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x42);
        // hlv.bu of the same byte is also 0x42; hlv.w reads
        // the word at PA 0x2000 (0x42 followed by zeros).
        let mut cpu = cpu_hyp(&[enc_u(1, 10, 0x37), enc_hlv(0x34, 0, 10, 11)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x42);
    }

    #[test]
    fn hypervisor_hsv_writes_guest_memory() {
        // lui x10, 1; addi x12, x0, 0x77; hsv.b x12, (x10).
        let mut cpu = cpu_hyp(&[
            enc_u(1, 10, 0x37),
            enc_i(0x77, 0, 0, 12, 0x13),
            enc_hsv(0x31, 12, 10),
        ]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.bus.inner().read_u8(0x2000), Ok(0x77));
        // The host's own page at PA 0x1000 is untouched.
        assert_ne!(cpu.bus.inner().read_u8(0x1000), Ok(0x77));
    }

    #[test]
    fn hypervisor_hlv_traps_in_vs_and_u_modes() {
        // HLV in VS-mode is a virtual-instruction exception (22).
        let mut cpu = cpu_hyp(&[enc_hlv(0x30, 0, 10, 11)]);
        cpu.bus
            .inner()
            .write_u32(0x2000, enc_hlv(0x30, 0, 10, 11))
            .unwrap();
        cpu.virt = true;
        cpu.pc = 0x2000;
        cpu.set_reg(10, 0x1000);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::VirtualInstruction,
                enc_hlv(0x30, 0, 10, 11) as u64
            ))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 22);
        assert_eq!(cpu.pc, 0x8000);
        // HLV in U-mode with HU=0 is illegal (2).
        let mut cpu = cpu_hyp(&[enc_u(1, 10, 0x37), enc_hlv(0x30, 0, 10, 11)]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_hlv(0x30, 0, 10, 11) as u64
            ))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 2);
        // HLV in U-mode with HU=1 works like HS-mode.
        let mut cpu = cpu_hyp(&[enc_u(1, 10, 0x37), enc_hlv(0x30, 0, 10, 11)]);
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_HSTATUS, HSTATUS_SPVP | HSTATUS_HU);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11), 0x42);
    }

    #[test]
    fn hypervisor_hlv_hupmm_pointer_masking() {
        // Ssnpm HUPMM (hstatus bits 49:48): an HLV/HSV
        // executed in U-mode (HU=1) at VU effective privilege
        // (SPVP=0) is pointer-masked by HUPMM, not by
        // senvcfg.PMM — in U-mode senvcfg holds the U-mode
        // setting, so the VU setting lives in HUPMM. The same
        // HLV executed from HS/M at SPVP=0 uses senvcfg.PMM,
        // and at SPVP=1 (VS) henvcfg.PMM governs regardless
        // of the executing privilege.
        let tagged = (0x2au64 << 57) | 0x1000;
        // One HLV.B x11, (x10) with x10 = tagged guest VA.
        // The guest data leaf gains U so VU accesses pass.
        let setup = |privilege: PrivilegeMode, hstatus: u64, senvcfg: u64, henvcfg: u64| {
            let mut cpu = cpu_hyp(&[enc_hlv(0x30, 0, 10, 11)]);
            cpu.bus.inner().write_u64(0x5008, pte(1, 0xdf)).unwrap();
            cpu.privilege = privilege;
            cpu.csrs.raw_write(CSR_HSTATUS, hstatus);
            cpu.csrs.raw_write(CSR_SENVCFG, senvcfg);
            cpu.csrs.raw_write(CSR_HENVCFG, henvcfg);
            cpu.set_reg(10, tagged);
            cpu
        };
        let pmm7 = 2u64 << 32;
        let hupmm7 = 2u64 << 48;
        // U + HU, SPVP=0: senvcfg.PMM alone does not mask.
        let mut cpu = setup(PrivilegeMode::User, HSTATUS_HU, pmm7, 0);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::LoadPageFault, tagged)),
            "U-mode HLV must not use senvcfg.PMM"
        );
        // U + HU, SPVP=0: HUPMM=10 masks.
        let mut cpu = setup(PrivilegeMode::User, HSTATUS_HU | hupmm7, 0, 0);
        assert_eq!(cpu.step(), StepOutcome::Ran, "HUPMM masks U-mode HLV");
        assert_eq!(cpu.reg(11), 0x42);
        // HS, SPVP=0: senvcfg.PMM masks, HUPMM is ignored.
        let mut cpu = setup(PrivilegeMode::Supervisor, 0, pmm7, 0);
        assert_eq!(cpu.step(), StepOutcome::Ran, "senvcfg masks HS HLV at VU");
        assert_eq!(cpu.reg(11), 0x42);
        let mut cpu = setup(PrivilegeMode::Supervisor, hupmm7, 0, 0);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::LoadPageFault, tagged)),
            "HUPMM must not mask HS-executed HLV"
        );
        // U + HU, SPVP=1 (VS): henvcfg.PMM masks.
        let mut cpu = setup(PrivilegeMode::User, HSTATUS_HU | HSTATUS_SPVP, 0, pmm7);
        assert_eq!(cpu.step(), StepOutcome::Ran, "henvcfg masks VS HLV");
        assert_eq!(cpu.reg(11), 0x42);
        // HSV shares the selection: U + HU, SPVP=0, HUPMM=10
        // stores through the tagged guest VA.
        let mut cpu = cpu_hyp(&[enc_hsv(0x31, 12, 10)]);
        cpu.bus.inner().write_u64(0x5008, pte(1, 0xdf)).unwrap();
        cpu.privilege = PrivilegeMode::User;
        cpu.csrs.raw_write(CSR_HSTATUS, HSTATUS_HU | hupmm7);
        cpu.set_reg(10, tagged);
        cpu.set_reg(12, 0x77);
        assert_eq!(cpu.step(), StepOutcome::Ran, "HUPMM masks U-mode HSV");
        assert_eq!(cpu.bus.inner().read_u8(0x2000), Ok(0x77));
    }

    #[test]
    fn hypervisor_hfence_privilege_rules() {
        // HFENCE.VVMA in HS-mode just flushes: Ran.
        let mut cpu = cpu_hyp(&[enc_hfence(0x11, 0, 0)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // HFENCE.GVMA in HS-mode with TVM=0: Ran.
        let mut cpu = cpu_hyp(&[enc_hfence(0x31, 0, 0)]);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        // HFENCE.GVMA in HS-mode with TVM=1: illegal.
        let mut cpu = cpu_hyp(&[enc_hfence(0x31, 0, 0)]);
        cpu.csrs
            .raw_write(CSR_MSTATUS, cpu.csrs.raw(CSR_MSTATUS) | MSTATUS_TVM);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_hfence(0x31, 0, 0) as u64
            ))
        );
        // HFENCE.VVMA in VS-mode: virtual instruction.
        let mut cpu = cpu_hyp(&[enc_hfence(0x11, 0, 0)]);
        cpu.bus
            .inner()
            .write_u32(0x2000, enc_hfence(0x11, 0, 0))
            .unwrap();
        cpu.virt = true;
        cpu.pc = 0x2000;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::VirtualInstruction,
                enc_hfence(0x11, 0, 0) as u64
            ))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 22);
        // HFENCE.VVMA in U-mode: illegal.
        let mut cpu = cpu_hyp(&[enc_hfence(0x11, 0, 0)]);
        cpu.privilege = PrivilegeMode::User;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::IllegalInstruction,
                enc_hfence(0x11, 0, 0) as u64
            ))
        );
    }

    #[test]
    fn hypervisor_virtual_timer_interrupt_to_vs() {
        // A VS timer interrupt (VSTIP from vstimecmp) delegated
        // by mideleg + hideleg goes to VS, reported in vscause
        // as the S-level timer code (5), not the VS code (6).
        let mut cpu = cpu_hyp(&[enc_i(0, 0, 0, 0, 0x13)]);
        cpu.virt = true;
        cpu.pc = 0x2000;
        cpu.csrs.raw_write(CSR_VSSTATUS, MSTATUS_SIE);
        cpu.csrs.raw_write(CSR_VSTVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MIDELEG, 1 << 6);
        cpu.csrs.raw_write(CSR_HIDELEG, 1 << 6);
        cpu.csrs.raw_write(CSR_MIE, MIP_VSTIP);
        cpu.csrs.raw_write(CSR_VSTIMECMP, 0);
        assert_eq!(cpu.step(), StepOutcome::Interrupt(6));
        assert_eq!(cpu.pc, 0x9000);
        assert_eq!(cpu.csrs.raw(CSR_VSCAUSE), (1u64 << 63) | 5);
        assert_eq!(cpu.csrs.raw(CSR_VSEPC), 0x2000);
        assert!(cpu.virt);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
    }

    #[test]
    fn hypervisor_trap_delegated_to_vs() {
        // A VS load page fault (cause 13) delegated by medeleg
        // + hedeleg goes to VS: vsepc/vscause/vstval written,
        // pc = vstvec, V stays 1.
        let mut cpu = cpu_hyp(&[enc_i(0, 0, 2, 11, 0x03)]);
        cpu.virt = true;
        cpu.pc = 0x2000;
        cpu.csrs.raw_write(CSR_VSTVEC, 0x9000);
        cpu.csrs.raw_write(CSR_MEDELEG, 1 << 13);
        cpu.csrs.raw_write(CSR_HEDELEG, 1 << 13);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::LoadPageFault, 0))
        );
        assert_eq!(cpu.csrs.raw(CSR_VSCAUSE), 13);
        assert_eq!(cpu.csrs.raw(CSR_VSEPC), 0x2000);
        assert_eq!(cpu.csrs.raw(CSR_VSTVAL), 0);
        assert_eq!(cpu.pc, 0x9000);
        assert!(cpu.virt);
    }

    #[test]
    fn hypervisor_guest_page_fault_to_hs_with_htval() {
        // A G-stage fault (cause 21) is never delegated to VS,
        // even with hedeleg bit 21 set: it goes to HS with
        // stval = the guest VA, htval = GPA>>2, hstatus SPV=1
        // (was a guest) and SPVP=1 (was VS), GVA=1.
        let mut cpu = cpu_hyp(&[enc_u(1, 10, 0x37), enc_i(0, 10, 2, 11, 0x03)]);
        cpu.virt = true;
        cpu.pc = 0x2000;
        cpu.bus.inner().write_u64(0xe008, 0).unwrap();
        cpu.csrs.raw_write(CSR_MEDELEG, 1 << 21);
        cpu.csrs.raw_write(CSR_HEDELEG, 1 << 21);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::LoadGuestPageFault, 0x1000))
        );
        assert_eq!(cpu.csrs.raw(CSR_SCAUSE), 21);
        assert_eq!(cpu.csrs.raw(CSR_SEPC), 0x2004);
        assert_eq!(cpu.csrs.raw(CSR_STVAL), 0x1000);
        assert_eq!(cpu.csrs.raw(CSR_HTVAL), 0x400);
        let hs = cpu.csrs.raw(CSR_HSTATUS);
        assert_ne!(hs & HSTATUS_SPV, 0);
        assert_ne!(hs & HSTATUS_SPVP, 0);
        assert_ne!(hs & HSTATUS_GVA, 0);
        assert!(!cpu.virt);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
    }

    #[test]
    fn hypervisor_sret_and_hret_return_to_vs() {
        // SRET in HS-mode sets V from hstatus.SPV.
        let mut cpu = cpu_hyp(&[SRET]);
        cpu.csrs.raw_write(CSR_SEPC, 0x2000);
        cpu.csrs
            .raw_write(CSR_MSTATUS, (1u64 << MSTATUS_SPP_SHIFT) | MSTATUS_SPIE);
        cpu.csrs.raw_write(CSR_HSTATUS, HSTATUS_SPV);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x2000);
        assert!(cpu.virt);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        // HRET does the same.
        let mut cpu = cpu_hyp(&[HRET]);
        cpu.csrs.raw_write(CSR_SEPC, 0x2000);
        cpu.csrs
            .raw_write(CSR_MSTATUS, (1u64 << MSTATUS_SPP_SHIFT) | MSTATUS_SPIE);
        cpu.csrs.raw_write(CSR_HSTATUS, HSTATUS_SPV);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x2000);
        assert!(cpu.virt);
        // HRET in VS-mode is a virtual instruction.
        let mut cpu = cpu_hyp(&[HRET]);
        cpu.bus.inner().write_u32(0x2000, HRET).unwrap();
        cpu.virt = true;
        cpu.pc = 0x2000;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(TrapKind::VirtualInstruction, HRET as u64))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 22);
    }

    #[test]
    fn hypervisor_mret_restores_v_from_mpv() {
        // MRET with MPP=S and MPV=1 returns to VS-mode.
        let mut cpu = cpu_with(&[MRET]);
        cpu.csrs.raw_write(
            CSR_MSTATUS,
            MSTATUS_MPIE | (1u64 << MSTATUS_MPP_SHIFT) | MSTATUS_MPV,
        );
        cpu.csrs.raw_write(CSR_MEPC, 0x2000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.pc, 0x2000);
        assert_eq!(cpu.privilege, PrivilegeMode::Supervisor);
        assert!(cpu.virt);
        // MRET with MPP=M and MPV=1 stays in M-mode with V=0.
        let mut cpu = cpu_with(&[MRET]);
        cpu.csrs.raw_write(
            CSR_MSTATUS,
            MSTATUS_MPIE | (3u64 << MSTATUS_MPP_SHIFT) | MSTATUS_MPV,
        );
        cpu.csrs.raw_write(CSR_MEPC, 0x2000);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.privilege, PrivilegeMode::Machine);
        assert!(!cpu.virt);
    }

    #[test]
    fn hypervisor_ecall_vs_is_cause_10() {
        // ECALL from VS-mode traps with cause 10 (not 9).
        let mut cpu = cpu_hyp(&[0x0000_0073]);
        cpu.virt = true;
        cpu.pc = 0x2000;
        assert_eq!(cpu.step(), StepOutcome::Ecall(TrapKind::EcallVS));
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 10);
    }

    #[test]
    fn hypervisor_vs_csr_access_rules() {
        // In VS-mode, reading sstatus redirects to vsstatus.
        let mut cpu = cpu_hyp(&[enc_i(0x100, 0, 2, 11, 0x73)]);
        cpu.virt = true;
        cpu.pc = 0x2000;
        cpu.csrs.raw_write(CSR_VSSTATUS, MSTATUS_SUM);
        assert_eq!(cpu.step(), StepOutcome::Ran);
        assert_eq!(cpu.reg(11) & MSTATUS_SUM, MSTATUS_SUM);
        // In VS-mode, reading hstatus directly is a virtual
        // instruction exception.
        let mut cpu = cpu_hyp(&[enc_i(0x600, 0, 2, 11, 0x73)]);
        cpu.virt = true;
        cpu.pc = 0x2000;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::VirtualInstruction,
                enc_i(0x600, 0, 2, 11, 0x73) as u64
            ))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 22);
        // In VS-mode, reading vsstatus directly is also a
        // virtual instruction exception.
        let mut cpu = cpu_hyp(&[enc_i(0x200, 0, 2, 11, 0x73)]);
        cpu.bus
            .inner()
            .write_u32(0x2000, enc_i(0x200, 0, 2, 11, 0x73))
            .unwrap();
        // The helper wrote csrrs x11, vsstatus (0x200) at 0x1000
        // too — but the VS fetch reads from PA 0x2000, which now
        // holds the same instruction, so this also traps.
        cpu.virt = true;
        cpu.pc = 0x2000;
        assert_eq!(
            cpu.step(),
            StepOutcome::Trapped(Trap::new(
                TrapKind::VirtualInstruction,
                enc_i(0x200, 0, 2, 11, 0x73) as u64
            ))
        );
        assert_eq!(cpu.csrs.raw(CSR_MCAUSE), 22);
    }

    // ------------------------------------------------------------------
    // Stage 9 (JIT): differential tests — the same program run
    // under the interpreter and under the JIT must produce the
    // same guest-visible state (registers, pc, instret, cycles).
    // The JIT is the differential oracle's opposite: the
    // interpreter is the oracle, the JIT must match it.
    // ------------------------------------------------------------------

    /// Run `code` to completion (or `max_steps` steps) with the
    /// JIT on or off, and return (regs, pc, instret, cycles).
    fn run_with_jit(code: &[u32], jit: bool, max_steps: u64) -> ([u64; 32], u64, u64, u64) {
        let mut cpu = cpu_with(code);
        cpu.block_enabled = true;
        cpu.jit_enabled = jit;
        // The last instruction is a `jal x0, 0` self-loop:
        // stop when pc reaches it, before executing it.
        let end_pc = 0x1000 + (code.len() - 1) as u64 * 4;
        let mut steps = 0u64;
        while steps < max_steps {
            if cpu.pc == end_pc {
                break;
            }
            match cpu.step() {
                StepOutcome::Ran => {}
                // A trap / halt / wait ends the run for these
                // tests (the programs below do not trap).
                other => panic!("unexpected step outcome {other:?} with jit={jit}"),
            }
            steps += 1;
        }
        assert_eq!(cpu.pc, end_pc, "run did not reach the end (jit={jit})");
        (cpu.regs, cpu.pc, cpu.instret, cpu.cycles)
    }

    #[test]
    fn jit_matches_interpreter_integer_program() {
        // addi loop + mul/div/shifts/branches + a jal, all in
        // one program. x2 = loop bound (5 iterations of the
        // 2-instruction loop), then straight-line integer ops.
        // Encodings use the enc_* helpers above.
        let code = [
            enc_i(0, 0, 0, 2, 0x13),        // addi x2, x0, 0 (placeholder, patched below)
            0x0010_8093,                    // addi x1, x1, 1
            0xfe20_9ee3,                    // bne x1, x2, -4
            enc_i(100, 0, 0, 3, 0x13),      // addi x3, x0, 100
            enc_i(7, 0, 0, 4, 0x13),        // addi x4, x0, 7
            enc_r(0x00, 4, 3, 0, 8, 0x33),  // add x8, x3, x4
            enc_r(0x20, 4, 3, 0, 9, 0x33),  // sub x9, x3, x4
            enc_r(0x01, 4, 3, 0, 10, 0x33), // mul x10, x3, x4
            enc_r(0x01, 4, 3, 4, 11, 0x33), // div x11, x3, x4
            enc_r(0x01, 5, 3, 6, 12, 0x33), // rem x12, x3, x5 (x5 = 0)
            enc_r(0x00, 4, 3, 1, 13, 0x33), // sll x13, x3, x4
            enc_r(0x20, 4, 3, 5, 14, 0x33), // sra x14, x3, x4
            0x0000_006f,                    // jal x0, 0 (self-loop at the end)
        ];
        // The loop bound lives in x2: set it before running
        // by patching the first instruction to addi x2, x0, 5.
        let mut code = code;
        code[0] = enc_i(5, 0, 0, 2, 0x13);
        // The trailing jal self-loops forever; run_with_jit
        // stops when pc reaches the jal's address, before
        // executing it — so the run is bounded and both
        // engines retire the same instructions. (Without
        // the jal, execution would fall off the end of the
        // code into zero bytes and trap as illegal.)
        let (regs_i, pc_i, instret_i, cycles_i) = run_with_jit(&code, false, 100);
        let (regs_j, pc_j, instret_j, cycles_j) = run_with_jit(&code, true, 100);
        assert_eq!(regs_i, regs_j, "registers differ: interp vs JIT");
        assert_eq!(pc_i, pc_j);
        assert_eq!(instret_i, instret_j);
        assert_eq!(cycles_i, cycles_j);
        assert_eq!(regs_j[1], 5);
        assert_eq!(regs_j[8], 107);
        assert_eq!(regs_j[9], 93);
        assert_eq!(regs_j[10], 700);
        assert_eq!(regs_j[11], 14);
        assert_eq!(regs_j[12], 100); // rem by zero -> dividend
        assert_eq!(regs_j[13], 100 << 7);
        assert_eq!(regs_j[14], 100 >> 7);
    }

    #[test]
    fn jit_matches_interpreter_with_load_store_fallback() {
        // A program that mixes JIT-compilable integer ops with
        // a load/store (not compilable): the JIT must run the
        // integer parts natively and fall back to the
        // interpreter for the memory part, with identical
        // results. x10 = 42 stored to 0x2000 and loaded back
        // into x11, with integer ops before and after.
        let code = [
            enc_i(42, 0, 0, 10, 0x13),        // addi x10, x0, 42
            enc_u(2, 11, 0x37),               // lui x11, 2 (0x2000)
            0x00a5_b023,                      // sd x10, 0(x11)
            0x0005_b583,                      // ld x11, 0(x11)
            enc_i(1, 11, 0, 12, 0x13),        // addi x12, x11, 1
            enc_r(0x00, 12, 11, 0, 13, 0x33), // add x13, x11, x12
            0x0000_006f,                      // jal x0, 0 (self-loop, run stops here)
        ];
        let (regs_i, pc_i, instret_i, cycles_i) = run_with_jit(&code, false, 100);
        let (regs_j, pc_j, instret_j, cycles_j) = run_with_jit(&code, true, 100);
        assert_eq!(regs_i, regs_j, "registers differ: interp vs JIT");
        assert_eq!(pc_i, pc_j);
        assert_eq!(instret_i, instret_j);
        assert_eq!(cycles_i, cycles_j);
        assert_eq!(regs_j[11], 42);
        assert_eq!(regs_j[12], 43);
        assert_eq!(regs_j[13], 85);
    }

    #[test]
    fn jit_diff_agreement_checks_every_native_instruction() {
        // 100 iterations of addi/add/mul/bne, all JIT-lowerable:
        // diff mode must agree on every native instruction and
        // report a non-trivial checked count. On a host with
        // no native backend the same program still runs (the
        // interpreter executes everything) with checked == 0.
        let code = [
            enc_i(100, 0, 0, 2, 0x13),     // addi x2, x0, 100
            0x0010_8093,                   // loop: addi x1, x1, 1
            enc_r(0x00, 1, 3, 0, 3, 0x33), // add x3, x3, x1
            enc_r(0x01, 1, 3, 0, 4, 0x33), // mul x4, x3, x1
            enc_b(-12, 2, 1, 1),           // bne x1, x2, loop
            enc_i(7, 3, 0, 5, 0x13),       // addi x5, x3, 7
            0x0000_006f,                   // jal x0, 0 (stop here)
        ];
        let mut cpu = cpu_with(&code);
        cpu.block_enabled = true;
        cpu.jit_enabled = true;
        cpu.jit_diff_enabled = true;
        let end_pc = 0x1000 + (code.len() - 1) as u64 * 4;
        let mut steps = 0;
        while cpu.pc != end_pc {
            assert_eq!(cpu.step(), StepOutcome::Ran);
            steps += 1;
            assert!(steps < 100, "diff run did not terminate");
        }
        assert!(cpu.jit_diff_divergence.is_none());
        assert_eq!(cpu.reg(1), 100);
        assert_eq!(cpu.reg(3), 5050);
        assert_eq!(cpu.reg(5), 5057);
        if crate::jit::jit_backend_available() {
            assert_eq!(cpu.jit_diff_checked, cpu.instret);
            assert!(
                cpu.jit_diff_checked > 300,
                "checked={}",
                cpu.jit_diff_checked
            );
        } else {
            assert_eq!(cpu.jit_diff_checked, 0);
        }
    }

    #[test]
    fn jit_diff_checks_b_zicond_ops() {
        // Stage 2 coverage evidence: a straight-line program
        // touching every B/Zicond family must be checked
        // instruction-for-instruction in diff mode — checked
        // == instret proves none of these silently fell back
        // to the unchecked interpreter path. (The exhaustive
        // per-op semantics live in jit.rs tests; here the
        // interpreter shadow is the oracle. Jal separators
        // keep any fetched block from containing the final
        // ebreak, which would fall back whole-block.)
        let code = [
            enc_u(0x12345, 10, 0x37),      // lui x10, 0x12345
            enc_i(0x678, 10, 0, 10, 0x13), // addi x10, x10, 0x678
            enc_i(32, 10, 1, 10, 0x13),    // slli x10, x10, 32
            enc_i(-1, 0, 0, 11, 0x13),     // addi x11, x0, -1
            enc_i(63, 0, 0, 12, 0x13),     // addi x12, x0, 63
            enc_i(0, 0, 0, 13, 0x13),      // addi x13, x0, 0
            // OP-IMM B forms (x10 is the operand).
            enc_i(0x600, 10, 1, 15, 0x13), // clz x15, x10
            enc_i(0x601, 10, 1, 16, 0x13), // ctz x16, x10
            enc_i(0x602, 10, 1, 17, 0x13), // cpop x17, x10
            enc_i(0x604, 10, 1, 18, 0x13), // sext.b x18, x10
            enc_i(0x605, 10, 1, 19, 0x13), // sext.h x19, x10
            enc_i(0x2bc, 10, 1, 20, 0x13), // bseti x20, x10, 60
            enc_i(0x4bc, 11, 1, 21, 0x13), // bclri x21, x11, 60
            enc_i(0x6bc, 10, 1, 22, 0x13), // binvi x22, x10, 60
            enc_i(0x4bc, 11, 5, 23, 0x13), // bexti x23, x11, 60
            enc_i(0x63f, 10, 5, 24, 0x13), // rori x24, x10, 63
            enc_i(0x287, 10, 5, 25, 0x13), // orc.b x25, x10
            enc_i(0x6b8, 10, 5, 26, 0x13), // rev8 x26, x10
            // OP-IMM-32 B forms.
            enc_i(0x600, 10, 1, 27, 0x1b), // clzw x27, x10
            enc_i(0x601, 10, 1, 28, 0x1b), // ctzw x28, x10
            enc_i(0x602, 11, 1, 29, 0x1b), // cpopw x29, x11
            enc_i(0x61f, 11, 5, 30, 0x1b), // roriw x30, x11, 31
            enc_j(8, 0),                   // jal x0, +8 (block break)
            enc_i(999, 0, 0, 13, 0x13),    // unreachable filler
            // OP B/Zicond forms.
            enc_r(0x10, 11, 10, 2, 15, 0x33), // sh1add x15, x10, x11
            enc_r(0x10, 11, 10, 4, 16, 0x33), // sh2add x16, x10, x11
            enc_r(0x10, 11, 10, 6, 17, 0x33), // sh3add x17, x10, x11
            enc_r(0x05, 11, 10, 4, 18, 0x33), // min x18, x10, x11
            enc_r(0x05, 11, 10, 5, 19, 0x33), // minu x19, x10, x11
            enc_r(0x05, 11, 10, 6, 20, 0x33), // max x20, x10, x11
            enc_r(0x05, 11, 10, 7, 21, 0x33), // maxu x21, x10, x11
            enc_r(0x07, 13, 10, 5, 22, 0x33), // czero.eqz x22, x10, x13
            enc_r(0x07, 12, 10, 7, 23, 0x33), // czero.nez x23, x10, x12
            enc_r(0x14, 12, 10, 1, 24, 0x33), // bset x24, x10, x12
            enc_r(0x24, 12, 11, 1, 25, 0x33), // bclr x25, x11, x12
            enc_r(0x24, 12, 11, 5, 26, 0x33), // bext x26, x11, x12
            enc_r(0x34, 12, 10, 1, 27, 0x33), // binv x27, x10, x12
            enc_r(0x30, 12, 10, 1, 28, 0x33), // rol x28, x10, x12
            enc_r(0x30, 12, 10, 5, 29, 0x33), // ror x29, x10, x12
            enc_r(0x20, 11, 10, 4, 30, 0x33), // xnor x30, x10, x11
            enc_r(0x20, 11, 10, 6, 31, 0x33), // orn x31, x10, x11
            enc_r(0x20, 11, 10, 7, 15, 0x33), // andn x15, x10, x11
            enc_j(8, 0),                      // jal x0, +8 (block break)
            enc_i(999, 0, 0, 13, 0x13),       // unreachable filler
            // OP-32 B forms.
            enc_r(0x04, 11, 10, 0, 16, 0x3b), // add.uw x16, x10, x11
            enc_r(0x04, 0, 10, 4, 17, 0x3b),  // zext.h x17, x10
            enc_r(0x10, 11, 10, 2, 18, 0x3b), // sh1add.uw x18, x10, x11
            enc_r(0x10, 11, 10, 4, 19, 0x3b), // sh2add.uw x19, x10, x11
            enc_r(0x10, 11, 10, 6, 20, 0x3b), // sh3add.uw x20, x10, x11
            enc_r(0x30, 12, 11, 1, 21, 0x3b), // rolw x21, x11, x12
            enc_r(0x30, 12, 11, 5, 22, 0x3b), // rorw x22, x11, x12
            enc_j(8, 0),                      // jal x0, +8 (block break)
            enc_i(999, 0, 0, 13, 0x13),       // unreachable filler
            0x0010_0073,                      // ebreak (stop here)
        ];
        let mut cpu = cpu_with(&code);
        cpu.block_enabled = true;
        cpu.jit_enabled = true;
        cpu.jit_diff_enabled = true;
        let mut steps = 0;
        loop {
            match cpu.step() {
                StepOutcome::Ran => {}
                StepOutcome::Ebreak => break,
                other => panic!("unexpected step outcome {other:?}"),
            }
            steps += 1;
            assert!(steps < 200, "diff B run did not terminate");
        }
        assert!(cpu.jit_diff_divergence.is_none());
        // 54 words, 3 unreachable fillers, ebreak included.
        assert_eq!(cpu.instret, 51);
        if crate::jit::jit_backend_available() {
            // Every instruction except the final ebreak was
            // native and checked; nothing fell back.
            assert_eq!(cpu.jit_diff_checked, cpu.instret - 1);
            assert_eq!(cpu.jit_diff_checked, 50);
        } else {
            assert_eq!(cpu.jit_diff_checked, 0);
        }
    }

    #[test]
    fn jit_diff_fallback_block_is_not_checked() {
        // Coverage honesty: the lui/sd/ld/jal block contains
        // memory ops, so it falls back whole-block to the
        // interpreter and none of its instructions are
        // differentially checked. Only the pure-integer
        // blocks before and after it count.
        let code = [
            enc_i(42, 0, 0, 10, 0x13),  // addi x10, x0, 42
            enc_j(8, 0),                // jal x0, +8
            enc_i(999, 0, 0, 13, 0x13), // unreachable filler
            enc_u(2, 11, 0x37),         // lui x11, 2 (0x2000)
            0x00a5_b023,                // sd x10, 0(x11)
            0x0005_b583,                // ld x11, 0(x11)
            enc_j(8, 0),                // jal x0, +8
            enc_i(999, 0, 0, 13, 0x13), // unreachable filler
            enc_i(1, 11, 0, 12, 0x13),  // addi x12, x11, 1
            enc_j(8, 0),                // jal x0, +8
            enc_i(999, 0, 0, 13, 0x13), // unreachable filler
            0x0010_0073,                // ebreak (stop here)
        ];
        let mut cpu = cpu_with(&code);
        cpu.block_enabled = true;
        cpu.jit_enabled = true;
        cpu.jit_diff_enabled = true;
        let mut steps = 0;
        loop {
            match cpu.step() {
                StepOutcome::Ran => {}
                StepOutcome::Ebreak => break,
                other => panic!("unexpected step outcome {other:?}"),
            }
            steps += 1;
            assert!(steps < 20, "diff fallback run did not terminate");
        }
        assert!(cpu.jit_diff_divergence.is_none());
        assert_eq!(cpu.reg(11), 42);
        assert_eq!(cpu.reg(12), 43);
        assert_eq!(cpu.instret, 9);
        if crate::jit::jit_backend_available() {
            // addi + jal before, addi + jal after; the 4
            // fallback instructions and the ebreak are
            // unchecked.
            assert_eq!(cpu.jit_diff_checked, 4);
            assert!(cpu.jit_diff_checked < cpu.instret);
        } else {
            assert_eq!(cpu.jit_diff_checked, 0);
        }
    }

    #[test]
    fn jit_diff_fault_injection_stops_and_reports() {
        // Corrupt the native result for x5 (7 -> 6) through
        // the test-only hook: the harness must stop on that
        // exact instruction, not commit it, and report the
        // differing register with both values.
        let code = [
            enc_i(7, 0, 0, 5, 0x13), // addi x5, x0, 7
            enc_i(1, 5, 0, 6, 0x13), // addi x6, x5, 1
            0x0000_006f,             // jal x0, 0
        ];
        let mut cpu = cpu_with(&code);
        cpu.block_enabled = true;
        cpu.jit_enabled = true;
        cpu.jit_diff_enabled = true;
        cpu.jit_diff_fault = Some((5, 1));
        if !crate::jit::jit_backend_available() {
            // No native code runs, so there is nothing for
            // the hook to corrupt and nothing checked.
            assert_eq!(cpu.step(), StepOutcome::Ran);
            assert_eq!(cpu.jit_diff_checked, 0);
            assert!(cpu.jit_diff_divergence.is_none());
            return;
        }
        assert_eq!(cpu.step(), StepOutcome::JitDiffDiverged);
        assert!(cpu.halted, "guest stops cleanly on divergence");
        assert_eq!(cpu.pc, 0x1000, "divergent instruction not committed");
        assert_eq!(cpu.reg(5), 0, "pre-instruction state restored");
        assert_eq!(cpu.instret, 0);
        assert_eq!(cpu.retired_this_step, 1);
        assert_eq!(cpu.jit_diff_checked, 1);
        let report = cpu
            .jit_diff_divergence
            .clone()
            .expect("divergence report stored");
        assert_eq!(report.hart, 0);
        assert_eq!(report.pc, 0x1000);
        assert_eq!(report.raw, code[0]);
        assert_eq!(report.len, 4);
        assert_eq!(report.jit_pc, 0x1004);
        assert_eq!(report.interpreter_pc, 0x1004);
        assert_eq!(report.jit_retired, 1);
        assert_eq!(report.checked_before, 0);
        assert_eq!(report.instret_before, 0);
        assert_eq!(
            report.registers,
            vec![crate::jit::JitDiffRegister {
                index: 5,
                jit: 6,
                interpreter: 7,
            }]
        );
        let text = report.to_string();
        assert!(text.contains("engine=JIT + diff"), "{text}");
        assert!(text.contains("x5 (t0) JIT=0x0000000000000006"), "{text}");
        assert!(text.contains("interpreter=0x0000000000000007"), "{text}");
        // Halted: further steps do not resume past the bug.
        assert_eq!(cpu.step(), StepOutcome::Halted);
    }

    #[test]
    fn jit_benchmark_synthetic_loop() {
        // The Stage 6 synthetic loop: 8 addi + 1 bne, run for
        // 200_000 iterations (1.8M instructions) under the
        // interpreter and under the JIT, on FlatMemory. This
        // is a synthetic loop, not a kernel boot — it measures
        // the JIT on its best case (a hot pure-integer loop),
        // and it is printed, not asserted on speed (timing
        // is machine-dependent): the assertion is only that
        // both engines retire the same instructions with the
        // same final state.
        use std::time::Instant;
        // bne x1, x2, -32: branch at 0x1020 back to 0x1000.
        let bne = enc_b(-32, 2, 1, 1);
        let mut code = vec![0x0010_8093u32; 8];
        code.push(bne);
        // jal x0, 0 at 0x1024: the loop exits here, and the
        // run stops (the JIT's budget exit also stops a
        // self-loop block after CHAIN_MAX retired).
        code.push(0x0000_006fu32);
        let bound = 8 * 200_000u64;
        let run = |jit: bool| -> ([u64; 32], u64, u128) {
            let mut cpu = cpu_with(&code);
            cpu.set_reg(2, bound);
            cpu.block_enabled = true;
            cpu.jit_enabled = jit;
            let start = Instant::now();
            let mut steps = 0u64;
            while cpu.reg(1) < bound {
                assert_eq!(cpu.step(), StepOutcome::Ran);
                steps += 1;
                assert!(steps < 1_000_000, "loop did not terminate (jit={jit})");
            }
            (cpu.regs, cpu.instret, start.elapsed().as_nanos())
        };
        let (regs_i, instret_i, nanos_i) = run(false);
        let (regs_j, instret_j, nanos_j) = run(true);
        assert_eq!(regs_i, regs_j);
        assert_eq!(instret_i, instret_j);
        assert_eq!(regs_j[1], bound);
        // Exactly the loop's instructions, plus the trailing
        // `jal` self-loop repeats from the final step (at
        // most one step's worth, CHAIN_MAX).
        assert!(instret_i >= 200_000 * 9);
        assert!(instret_i < 200_000 * 9 + 128);
        eprintln!(
            "Stage 9 benchmark (synthetic 8-addi+bne loop, FlatMemory, {} instr): interp {:.1}M instr/s, JIT {:.1}M instr/s, speedup {:.2}x",
            instret_i,
            instret_i as f64 / nanos_i as f64 * 1e3,
            instret_j as f64 / nanos_j as f64 * 1e3,
            nanos_i as f64 / nanos_j as f64,
        );
    }
}
