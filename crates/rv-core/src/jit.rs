//! JIT (DBT) backend, Stage 9 — optional, interpreter kept.
//!
//! What this is: a narrow, real native-code backend for pure
//! integer blocks. A decoded block is lowered to the IR in
//! [`crate::ir`]; if every instruction lowers, this module
//! translates the IR to x86-64 machine code, caches it, and
//! runs it. Anything the IR refuses (loads, stores, CSR, FP,
//! vector, AMO, traps) never reaches the code generator —
//! the interpreter runs that block instead. The compiled
//! set is RV64IM core plus every implemented B/Zicond
//! integer op; MULHSU still falls back.
//!
//! What this is not: a full JIT. There is no Cranelift/LLVM,
//! no register allocation beyond the guest registers living
//! in memory, and no translation-block chaining at the native
//! level (native code runs one block, then returns to the
//! interpreter dispatcher, which chains to the next block
//! exactly as the Stage 6 interpreter does). The interpreter
//! remains the only engine for everything else, and the only
//! differential oracle: every JIT result is checked against
//! it in tests.
//!
//! Design, and why it is safe:
//!
//! * Guest state for native code is [`JitState`]: the 32
//!   integer registers (x0 hardwired to 0 — native code
//!   never stores to `regs[0]`) plus `pc`. The CPU copies
//!   its registers into the state, calls the compiled block,
//!   and copies them back. A compiled block's only observable
//!   effects are register writes and the exit pc.
//! * A compiled block cannot trap: the IR contains no memory
//!   access, no CSR access, and no FP/vector op, and every
//!   division is emitted with its RISC-V div-by-zero and
//!   overflow cases handled in native code (native `idiv`
//!   would fault on those; the emitted code checks first).
//!   A branch/JALR to an unmapped address is not a trap
//!   either — native code just exits with that pc, and the
//!   interpreter takes the fetch fault on the next step.
//! * Invalidation is by content, not by epoch: a cache entry
//!   stores the raw instruction words it was compiled from,
//!   and [`JitCache::run_block`] only calls it when the
//!   freshly fetched block's raw words match exactly. A code
//!   write, a FENCE.I, a satp remap, or a snapshot restore
//!   can therefore never run stale native code — at worst
//!   the block is recompiled from the new bytes. (The
//!   fetched block itself is already validated by the Stage
//!   6 block cache's epochs/generation; the raw-word check
//!   is a second, independent line of defence.)
//! * Native code runs at most one block (<= 32 instructions)
//!   per call, and the CPU checks interrupts at every block
//!   boundary, so JIT execution never delays an interrupt
//!   by more than one block — the same bound as the
//!   interpreter's chaining.
//! * The code generator is x86-64 Linux only, behind the
//!   `jit` Cargo feature (on by default in `rv-core`; the
//!   runtime `--jit` flag is what actually enables it, and
//!   it is off by default). On any other host, or with the
//!   feature off, [`JitCache::run_block`] always returns
//!   `None` and the interpreter runs everything — the same
//!   code paths, the same results.
//! * JIT + diff mode (`--jit-diff` / the GUI's third Engine
//!   option) is a lockstep check of native code against the
//!   interpreter. The CPU caps each native call at one
//!   instruction, shadow-executes that same decoded
//!   instruction through the interpreter from the same
//!   pre-state, and compares the exit pc plus all 32 GPRs.
//!   That per-instruction granularity is possible because
//!   native code checks its retired-instruction budget at
//!   every instruction label. Only instructions in a block
//!   the JIT actually lowers are checked: a block containing
//!   a load/store/AMO/CSR/FP/vector/trap instruction (or
//!   MULHSU) falls back whole-block to the identical
//!   interpreter path, so those instructions cannot diverge
//!   between engines and are not differentially checked.
//!   FPRs and CSRs are not compared because lowered integer
//!   ALU/control code cannot write them. Diff mode therefore
//!   catches JIT lowering/code-generation bugs, but not bugs
//!   shared with the interpreter or bugs in fallback
//!   execution. It runs at interpreter speed or slower.
//! * No host-feature detection exists, so code generation
//!   uses only baseline x86-64 instructions. In particular
//!   CLZ/CTZ are BSR/BSF with an explicit zero case (not
//!   LZCNT/TZCNT) and CPOP is a SWAR sequence (not POPCNT),
//!   so no emitted instruction needs ABM/BMI/POPCNT.
//! * Executable memory comes from `mmap` with
//!   `PROT_READ|PROT_WRITE|PROT_EXEC` via a direct syscall
//!   (no libc, no new dependency — `rv-core` stays zero
//!   dependency). The memory is `munmap`ped when a cache
//!   entry is replaced or the cache is dropped. x86-64 is
//!   instruction-cache coherent, so no icache flush is
//!   needed after writing code.
//!
//! Exit protocol: a compiled function has the signature
//! `extern "C" fn(*mut JitState) -> u64` and returns
//! `(retired << 8) | reason`, where `retired` is the number
//! of guest instructions it executed and `reason` is 0 for
//! "block completed, fall through to `pc`" or 1 for "exited
//! early to `pc`" (a control transfer whose target is
//! outside the block). `state.pc` is written by the native
//! code on every exit.

use crate::ir::{block_raw_words, lower_block, IrBlock, IrOp};
use crate::mmu::{BlockInfo, Decoded, BLOCK_INSTRS};

/// Guest state a compiled block operates on. `#[repr(C)]`
/// so the native code can address it by fixed offsets:
/// `regs[i]` at `i * 8`, `pc` at offset 256.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JitState {
    pub regs: [u64; 32],
    /// Exit pc, written by the native code (offset 256).
    pub pc: u64,
    /// Retired-instruction budget for this call (offset
    /// 264): the native code exits (reason 3) as soon as
    /// it has retired this many instructions, so a
    /// guest self-loop (`jal x0, 0`) cannot spin forever
    /// in native code — the interpreter's per-step cap
    /// (CHAIN_MAX) is honoured by the JIT too.
    pub budget: u64,
}

impl JitState {
    pub fn new(regs: [u64; 32], pc: u64) -> Self {
        let mut regs = regs;
        regs[0] = 0;
        Self {
            regs,
            pc,
            budget: 128,
        }
    }
}

/// What a compiled-block call returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JitExit {
    /// Instructions the native code executed.
    pub retired: u64,
    /// Guest pc after the block (fall-through end, or the
    /// control transfer's target).
    pub pc: u64,
    /// True when the block ran to its fall-through end.
    pub completed: bool,
}

/// Counters for the JIT, for `--stats` and for tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Blocks compiled (code generated) so far.
    pub compiled: u64,
    /// Cache hits (a compiled block was reused).
    pub hits: u64,
    /// Cache misses that compiled a new block.
    pub misses: u64,
    /// Blocks the JIT declined (not IR-lowerable, or no
    /// native backend on this host) — run by the interpreter.
    pub fallbacks: u64,
    /// Blocks actually executed natively.
    pub blocks_run: u64,
    /// Guest instructions actually executed natively.
    pub instrs_run: u64,
}

/// True when this build/host has the native JIT backend
/// (Linux x86-64 with the `jit` feature). Frontends use this
/// to state honestly when a configured JIT / JIT + diff
/// engine will actually execute on the interpreter.
pub const fn jit_backend_available() -> bool {
    cfg!(all(
        feature = "jit",
        target_os = "linux",
        target_arch = "x86_64"
    ))
}

/// One GPR whose JIT and interpreter results differ in a
/// [`JitDiffDivergence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JitDiffRegister {
    /// Register index, 0..=31.
    pub index: usize,
    /// Value produced by native code.
    pub jit: u64,
    /// Value produced by shadow interpreter execution.
    pub interpreter: u64,
}

/// First disagreement found by JIT + diff lockstep checking.
///
/// The CPU stops cleanly with the divergent instruction not
/// committed: architectural registers and pc are restored to
/// the pre-instruction state, so the guest remains
/// inspectable at `pc`. `checked_before` is the number of
/// native instructions that agreed before this one;
/// `instret_before` is the hart's retired-instruction count
/// before this instruction. Together with `hart`, the
/// instruction address/encoding, and the engine mode named
/// in the `Display` form, that is the reproduction context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JitDiffDivergence {
    pub hart: usize,
    pub pc: u64,
    /// Instruction encoding. For a compressed instruction
    /// this is the expanded 32-bit encoding the decoder and
    /// JIT consumed; `len` distinguishes that case (2).
    pub raw: u32,
    pub len: u64,
    pub instruction: crate::decode::Instruction,
    pub jit_pc: u64,
    pub interpreter_pc: u64,
    /// Instructions native code claimed to retire for the
    /// checked unit. Diff mode budgets one, so anything else
    /// is itself a divergence.
    pub jit_retired: u64,
    /// Shadow interpreter outcome: normally `next`; anything
    /// else means the interpreter trapped / ecalled /
    /// ebreaked on an instruction the JIT retired.
    pub interpreter_outcome: String,
    pub registers: Vec<JitDiffRegister>,
    pub checked_before: u64,
    pub instret_before: u64,
}

impl std::fmt::Display for JitDiffDivergence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const REG_NAMES: [&str; 32] = [
            "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3",
            "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
            "t3", "t4", "t5", "t6",
        ];
        write!(
            f,
            "JIT + diff divergence: engine=JIT + diff hart={} step={} checked_before={} pc={:#x} encoding={:#010x} len={} instruction={:?} jit_pc={:#x} interpreter_pc={:#x} jit_retired={} interpreter_outcome={}",
            self.hart,
            self.instret_before,
            self.checked_before,
            self.pc,
            self.raw,
            self.len,
            self.instruction,
            self.jit_pc,
            self.interpreter_pc,
            self.jit_retired,
            self.interpreter_outcome,
        )?;
        if self.registers.is_empty() {
            write!(f, "; registers agree")?;
        } else {
            for reg in &self.registers {
                let name = REG_NAMES.get(reg.index).copied().unwrap_or("x?");
                write!(
                    f,
                    "; x{} ({}) JIT={:#018x} interpreter={:#018x}",
                    reg.index, name, reg.jit, reg.interpreter
                )?;
            }
        }
        Ok(())
    }
}

/// Direct-mapped compiled-block cache size (power of two).
pub const JIT_CACHE_SIZE: usize = 256;

struct JitEntry {
    valid: bool,
    start_pc: u64,
    len: usize,
    raw: [u32; BLOCK_INSTRS],
    code: Option<JitCode>,
}

impl JitEntry {
    const INVALID: Self = Self {
        valid: false,
        start_pc: 0,
        len: 0,
        raw: [0; BLOCK_INSTRS],
        code: None,
    };
}

/// The JIT cache: compiled blocks, keyed by block-start pc,
/// validated by the raw instruction words on every use.
pub struct JitCache {
    entries: Vec<JitEntry>,
    stats: JitStats,
}

impl Default for JitCache {
    fn default() -> Self {
        Self::new()
    }
}

impl JitCache {
    pub fn new() -> Self {
        let mut entries = Vec::with_capacity(JIT_CACHE_SIZE);
        for _ in 0..JIT_CACHE_SIZE {
            entries.push(JitEntry::INVALID);
        }
        Self {
            entries,
            stats: JitStats::default(),
        }
    }

    pub fn stats(&self) -> &JitStats {
        &self.stats
    }

    /// Drop every compiled block (e.g. on snapshot restore).
    pub fn flush(&mut self) {
        for e in self.entries.iter_mut() {
            *e = JitEntry::INVALID;
        }
    }

    /// Try to run the block described by the fetched decoded
    /// block (`decoded[0..info.len]`, starting at `start_pc`)
    /// natively. Returns `Some(exit)` when native code ran,
    /// `None` when the block is not JIT-compilable or there
    /// is no native backend — the caller must then run the
    /// block with the interpreter. `state` is updated in
    /// place (registers and exit pc) on success.
    pub fn run_block(
        &mut self,
        state: &mut JitState,
        decoded: &[Decoded; BLOCK_INSTRS],
        info: &BlockInfo,
        start_pc: u64,
        budget: u64,
    ) -> Option<JitExit> {
        state.budget = budget;
        let ir = lower_block(decoded, info, start_pc)?;
        let raw = block_raw_words(decoded, info);
        let idx = ((start_pc >> 1) as usize) & (JIT_CACHE_SIZE - 1);
        // Hit: the entry's raw words match the freshly
        // fetched block's, so the native code is for these
        // exact bytes. Copy the code pointer out first —
        // the call must not hold a borrow of the cache.
        let hit_ptr = {
            let entry = &self.entries[idx];
            if entry.valid
                && entry.start_pc == start_pc
                && entry.len == info.len
                && entry.raw == raw
            {
                entry.code.as_ref().map(|c| c.ptr)
            } else {
                None
            }
        };
        if let Some(ptr) = hit_ptr {
            self.stats.hits += 1;
            return Some(self.call_ptr(ptr, state));
        }
        // Miss: compile (or decline, on a host without a
        // native backend, or if code generation fails).
        let code = compile_ir(&ir)?;
        self.stats.misses += 1;
        self.stats.compiled += 1;
        let ptr = code.ptr;
        self.entries[idx] = JitEntry {
            valid: true,
            start_pc,
            len: info.len,
            raw,
            code: Some(code),
        };
        Some(self.call_ptr(ptr, state))
    }

    fn call_ptr(&mut self, ptr: *mut u8, state: &mut JitState) -> JitExit {
        let ret = unsafe { JitCode::call_ptr(ptr, state) };
        let retired = ret >> 8;
        let reason = ret & 0xff;
        self.stats.blocks_run += 1;
        self.stats.instrs_run += retired;
        JitExit {
            retired,
            pc: state.pc,
            completed: reason == 0,
        }
    }
}

/// A compiled block: executable memory holding native code.
/// Freed with `munmap` on drop.
struct JitCode {
    ptr: *mut u8,
    /// Bytes of code (the mmap allocation is page-rounded).
    alloc_len: usize,
}

// The code is immutable after creation and is only ever
// called from the hart that owns its cache; the pointer is
// never shared across threads.
unsafe impl Send for JitCode {}
unsafe impl Send for JitCache {}

impl Drop for JitCode {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            munmap(self.ptr, self.alloc_len);
        }
    }
}

type JitFn = unsafe extern "C" fn(*mut JitState) -> u64;

impl JitCode {
    /// Allocate executable memory, copy `code` in, return it.
    /// `None` on allocation failure.
    fn new(code: &[u8]) -> Option<Self> {
        let alloc_len = (code.len() + 4095) & !4095;
        let ptr = mmap_exec(alloc_len)?;
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
        }
        Some(Self { ptr, alloc_len })
    }

    unsafe fn call_ptr(ptr: *mut u8, state: *mut JitState) -> u64 {
        let f: JitFn = unsafe { std::mem::transmute(ptr) };
        unsafe { f(state) }
    }
}

/// Compile an IR block to native code. On a host without a
/// native backend (or with the `jit` feature off) this
/// returns `None` — the interpreter runs the block.
fn compile_ir(ir: &IrBlock) -> Option<JitCode> {
    let bytes = emit_block(ir)?;
    JitCode::new(&bytes)
}

// ------------------------------------------------------------------
// Executable memory: mmap / munmap via direct syscalls (Linux
// x86-64 only; no libc, no new dependency).
// ------------------------------------------------------------------

#[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
fn mmap_exec(len: usize) -> Option<*mut u8> {
    let ret: u64;
    unsafe {
        std::arch::asm!(
            "syscall",
            inlateout("rax") 9u64 => ret, // __NR_mmap
            in("rdi") 0u64,               // addr: let the kernel choose
            in("rsi") len as u64,
            in("rdx") 7u64,               // PROT_READ | PROT_WRITE | PROT_EXEC
            in("r10") 0x22u64,            // MAP_PRIVATE | MAP_ANONYMOUS
            in("r8") -1i64 as u64,        // fd
            in("r9") 0u64,                // offset
            out("rcx") _,
            out("r11") _,
        );
    }
    if (ret as i64) < 0 {
        None
    } else {
        Some(ret as *mut u8)
    }
}

#[cfg(not(all(feature = "jit", target_os = "linux", target_arch = "x86_64")))]
fn mmap_exec(_len: usize) -> Option<*mut u8> {
    None
}

#[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
fn munmap(ptr: *mut u8, len: usize) {
    unsafe {
        std::arch::asm!(
            "syscall",
            inlateout("rax") 11u64 => _, // __NR_munmap
            in("rdi") ptr as u64,
            in("rsi") len as u64,
            out("rcx") _,
            out("r11") _,
        );
    }
}

#[cfg(not(all(feature = "jit", target_os = "linux", target_arch = "x86_64")))]
fn munmap(_ptr: *mut u8, _len: usize) {}

// ------------------------------------------------------------------
// x86-64 code generator. Only compiled on Linux x86-64 with
// the `jit` feature; elsewhere `emit_block` returns None.
// ------------------------------------------------------------------

/// Host register numbers (rax=0 .. rdi=7, r8=8 .. r15=15).
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const R8: u8 = 8;
const R10: u8 = 10;
const R11: u8 = 11;
const RDI: u8 = 7;

#[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
fn emit_block(ir: &IrBlock) -> Option<Vec<u8>> {
    let mut e = Emitter::new();
    // One label per instruction (branch/JAL targets inside
    // the block jump to these), plus labels allocated on
    // demand for division slow paths and out-of-block exits.
    let mut labels = Vec::with_capacity(ir.instrs.len());
    for _ in 0..ir.instrs.len() {
        labels.push(e.new_label());
    }
    // One budget-exit label per instruction: when the
    // retired counter (r11) reaches the call's budget, the
    // native code exits here, with pc = that instruction's
    // pc (the next instruction to execute).
    let mut budget_labels = Vec::with_capacity(ir.instrs.len());
    for _ in 0..ir.instrs.len() {
        budget_labels.push(e.new_label());
    }
    // r11 = retired counter, r10 = budget (from JitState).
    // The counter is checked at every instruction label,
    // so a native loop can never retire more than the
    // budget in one call, and every exit returns the
    // dynamic count in r11 — not a compile-time constant
    // (a loop's exit happens after an unknown number of
    // iterations, so a constant would be wrong).
    e.xor_reg(R11, R11);
    e.mov_budget_to_r10();
    // pc -> instruction index, for in-block targets.
    let target_index =
        |target: u64| -> Option<usize> { ir.instrs.iter().position(|i| i.pc == target) };
    // Out-of-block exits: (label, target pc).
    let mut pending_exits: Vec<(usize, u64)> = Vec::new();
    let exit_for = |e: &mut Emitter, pending: &mut Vec<(usize, u64)>, target: u64| -> usize {
        let label = e.new_label();
        pending.push((label, target));
        label
    };

    for (i, instr) in ir.instrs.iter().enumerate() {
        e.bind(labels[i]);
        // Budget check, then count this instruction.
        e.cmp_r11_r10();
        e.jcc(0x83, budget_labels[i]); // jae budget exit
        e.inc_r11();
        let next_pc = instr.pc.wrapping_add(instr.len);
        match instr.op {
            IrOp::Lui { rd, imm } => {
                if rd != 0 {
                    e.movabs(RAX, imm);
                    e.store_reg(RAX, rd);
                }
            }
            IrOp::Auipc { rd, imm } => {
                if rd != 0 {
                    e.movabs(RAX, instr.pc.wrapping_add(imm));
                    e.store_reg(RAX, rd);
                }
            }
            IrOp::Jal { rd, imm } => {
                if rd != 0 {
                    e.movabs(RAX, next_pc);
                    e.store_reg(RAX, rd);
                }
                let target = instr.pc.wrapping_add(imm as u64);
                if let Some(t) = target_index(target) {
                    e.jmp(labels[t]);
                } else {
                    let label = exit_for(&mut e, &mut pending_exits, target);
                    e.jmp(label);
                }
            }
            IrOp::Jalr { rd, rs1, imm } => {
                // Target first (execute() computes it before
                // writing rd, so rd == rs1 still works).
                e.load_reg(RAX, rs1);
                e.movabs(RCX, imm as u64);
                e.add_reg(RAX, RCX);
                e.and_imm(RAX, -2); // clear bit 0
                e.store_pc_from(RAX);
                if rd != 0 {
                    e.movabs(RCX, next_pc);
                    e.store_reg(RCX, rd);
                }
                e.emit_exit(1);
            }
            IrOp::Branch {
                funct3,
                rs1,
                rs2,
                imm,
            } => {
                e.load_reg(RAX, rs1);
                e.load_reg(RCX, rs2);
                e.cmp_reg(RAX, RCX);
                let target = instr.pc.wrapping_add(imm as u64);
                let cc = match funct3 {
                    0 => 0x84, // BEQ: je
                    1 => 0x85, // BNE: jne
                    4 => 0x8c, // BLT: jl
                    5 => 0x8d, // BGE: jge
                    6 => 0x82, // BLTU: jb
                    7 => 0x83, // BGEU: jae
                    _ => return None,
                };
                if let Some(t) = target_index(target) {
                    e.jcc(cc, labels[t]);
                } else {
                    let label = exit_for(&mut e, &mut pending_exits, target);
                    e.jcc(cc, label);
                }
            }
            IrOp::OpImm {
                funct3,
                funct7,
                rd,
                rs1,
                imm,
            } => {
                if rd == 0 {
                    continue;
                }
                e.load_reg(RAX, rs1);
                let shamt = (imm as u64) & 0x3f;
                let selector = (imm as u64) & 0x1f;
                match (funct7, funct3) {
                    (_, 0) => e.add_imm(RAX, imm),                        // ADDI
                    (0x00, 1) | (0x01, 1) => e.shl_imm(RAX, shamt as u8), // SLLI
                    (0x30, 1) => match selector {
                        0 => e.emit_clz64(),         // CLZ
                        1 => e.emit_ctz64(),         // CTZ
                        2 => e.emit_popcount64(),    // CPOP
                        4 => e.movsx_byte(RAX, RAX), // SEXT.B
                        5 => e.movsx_half(RAX, RAX), // SEXT.H
                        _ => return None,
                    },
                    (0x14, 1) | (0x15, 1) => {
                        // BSETI
                        e.movabs(RCX, 1u64 << shamt);
                        e.or_reg(RAX, RCX);
                    }
                    (0x24, 1) | (0x25, 1) => {
                        // BCLRI
                        e.movabs(RCX, !(1u64 << shamt));
                        e.and_reg(RAX, RCX);
                    }
                    (0x34, 1) | (0x35, 1) => {
                        // BINVI
                        e.movabs(RCX, 1u64 << shamt);
                        e.xor_reg(RAX, RCX);
                    }
                    (_, 2) => {
                        // SLTI: signed compare against imm.
                        e.movabs(RCX, imm as u64);
                        e.cmp_reg(RAX, RCX);
                        e.setcc(0x9c, RAX); // setl
                    }
                    (_, 3) => {
                        // SLTIU
                        e.movabs(RCX, imm as u64);
                        e.cmp_reg(RAX, RCX);
                        e.setcc(0x92, RAX); // setb
                    }
                    (_, 4) => e.xor_imm(RAX, imm), // XORI
                    (0x00, 5) | (0x01, 5) => e.shr_imm(RAX, shamt as u8), // SRLI
                    (0x20, 5) | (0x21, 5) => e.sar_imm(RAX, shamt as u8), // SRAI
                    (0x30, 5) | (0x31, 5) => e.ror_imm(RAX, shamt as u8), // RORI
                    (0x24, 5) | (0x25, 5) => {
                        // BEXTI
                        e.shr_imm(RAX, shamt as u8);
                        e.and_imm(RAX, 1);
                    }
                    (0x14, 5) if selector == 7 => e.emit_orc_b(), // ORC.B
                    (0x35, 5) if selector == 24 => e.bswap(RAX),  // REV8
                    (_, 6) => e.or_imm(RAX, imm),                 // ORI
                    (_, 7) => e.and_imm(RAX, imm),                // ANDI
                    _ => return None,
                }
                e.store_reg(RAX, rd);
            }
            IrOp::OpImmW {
                funct3,
                funct7,
                rd,
                rs1,
                imm,
            } => {
                if rd == 0 {
                    continue;
                }
                let shamt = (imm as u64) & 0x1f;
                let shamt6 = (imm as u64) & 0x3f;
                let selector = (imm as u64) & 0x1f;
                match funct3 {
                    0 => {
                        // ADDIW
                        e.load_reg32(RAX, rs1);
                        e.add_imm32(RAX, imm as i32);
                        e.movsxd(RAX, RAX);
                    }
                    1 => {
                        e.load_reg32(RAX, rs1);
                        if funct7 == 0x04 || funct7 == 0x05 {
                            // SLLI.UW: zero-extended 32-bit rs1,
                            // 64-bit shift, no sign-extension.
                            e.shl_imm(RAX, shamt6 as u8);
                        } else if funct7 == 0x30 {
                            // CLZW/CTZW/CPOPW: 32-bit count,
                            // sign-extended (counts fit in i32,
                            // so this only fixes the upper bits).
                            match selector {
                                0 => e.emit_clz32(),
                                1 => e.emit_ctz32(),
                                2 => e.emit_popcount64(),
                                _ => return None,
                            }
                            e.movsxd(RAX, RAX);
                        } else {
                            // SLLIW
                            e.shl_imm32(RAX, shamt as u8);
                            e.movsxd(RAX, RAX);
                        }
                    }
                    5 => {
                        e.load_reg32(RAX, rs1);
                        if funct7 == 0x30 {
                            e.ror_imm32(RAX, shamt as u8); // RORIW
                        } else if funct7 & 0x20 != 0 {
                            e.sar_imm32(RAX, shamt as u8); // SRAIW
                        } else {
                            e.shr_imm32(RAX, shamt as u8); // SRLIW
                        }
                        e.movsxd(RAX, RAX);
                    }
                    _ => return None,
                }
                e.store_reg(RAX, rd);
            }
            IrOp::Op {
                funct3,
                funct7,
                rd,
                rs1,
                rs2,
            } => {
                if rd == 0 {
                    continue;
                }
                e.load_reg(RAX, rs1);
                e.load_reg(RCX, rs2);
                match (funct7, funct3) {
                    (0x00, 0) => e.add_reg(RAX, RCX), // ADD
                    (0x00, 1) => {
                        e.and_imm(RCX, 63);
                        e.shl_cl(RAX); // SLL
                    }
                    (0x00, 2) => {
                        e.cmp_reg(RAX, RCX);
                        e.setcc(0x9c, RAX); // SLT
                    }
                    (0x00, 3) => {
                        e.cmp_reg(RAX, RCX);
                        e.setcc(0x92, RAX); // SLTU
                    }
                    (0x00, 4) => e.xor_reg(RAX, RCX),
                    (0x00, 5) => {
                        e.and_imm(RCX, 63);
                        e.shr_cl(RAX); // SRL
                    }
                    (0x00, 6) => e.or_reg(RAX, RCX),
                    (0x00, 7) => e.and_reg(RAX, RCX),
                    (0x20, 0) => e.sub_reg(RAX, RCX), // SUB
                    (0x20, 5) => {
                        e.and_imm(RCX, 63);
                        e.sar_cl(RAX); // SRA
                    }
                    (0x20, 4) => {
                        e.xor_reg(RAX, RCX);
                        e.not_reg(RAX); // XNOR
                    }
                    (0x20, 6) => {
                        e.not_reg(RCX);
                        e.or_reg(RAX, RCX); // ORN
                    }
                    (0x20, 7) => {
                        e.not_reg(RCX);
                        e.and_reg(RAX, RCX); // ANDN
                    }
                    (0x10, 2) => {
                        e.shl_imm(RAX, 1);
                        e.add_reg(RAX, RCX); // SH1ADD
                    }
                    (0x10, 4) => {
                        e.shl_imm(RAX, 2);
                        e.add_reg(RAX, RCX); // SH2ADD
                    }
                    (0x10, 6) => {
                        e.shl_imm(RAX, 3);
                        e.add_reg(RAX, RCX); // SH3ADD
                    }
                    (0x05, 4) => {
                        // MIN: pick rs2 when rs1 > rs2 (signed).
                        e.cmp_reg(RAX, RCX);
                        e.cmovcc(0x4f, RAX, RCX); // cmovg
                    }
                    (0x05, 5) => {
                        // MINU: pick rs2 when rs1 > rs2 (unsigned).
                        e.cmp_reg(RAX, RCX);
                        e.cmovcc(0x47, RAX, RCX); // cmova
                    }
                    (0x05, 6) => {
                        // MAX: pick rs2 when rs1 < rs2 (signed).
                        e.cmp_reg(RAX, RCX);
                        e.cmovcc(0x4c, RAX, RCX); // cmovl
                    }
                    (0x05, 7) => {
                        // MAXU: pick rs2 when rs1 < rs2 (unsigned).
                        e.cmp_reg(RAX, RCX);
                        e.cmovcc(0x42, RAX, RCX); // cmovb
                    }
                    (0x07, 5) => {
                        // CZERO.EQZ: 0 when rs2 == 0, else rs1.
                        e.movabs(R8, 0);
                        e.test_reg(RCX);
                        e.cmovcc(0x44, RAX, R8); // cmove
                    }
                    (0x07, 7) => {
                        // CZERO.NEZ: 0 when rs2 != 0, else rs1.
                        e.movabs(R8, 0);
                        e.test_reg(RCX);
                        e.cmovcc(0x45, RAX, R8); // cmovne
                    }
                    (0x14, 1) => {
                        // BSET
                        e.and_imm(RCX, 63);
                        e.movabs(R8, 1);
                        e.shl_cl(R8);
                        e.or_reg(RAX, R8);
                    }
                    (0x24, 1) => {
                        // BCLR
                        e.and_imm(RCX, 63);
                        e.movabs(R8, 1);
                        e.shl_cl(R8);
                        e.not_reg(R8);
                        e.and_reg(RAX, R8);
                    }
                    (0x24, 5) => {
                        // BEXT
                        e.and_imm(RCX, 63);
                        e.shr_cl(RAX);
                        e.and_imm(RAX, 1);
                    }
                    (0x34, 1) => {
                        // BINV
                        e.and_imm(RCX, 63);
                        e.movabs(R8, 1);
                        e.shl_cl(R8);
                        e.xor_reg(RAX, R8);
                    }
                    (0x30, 1) => {
                        e.and_imm(RCX, 63);
                        e.rol_cl(RAX); // ROL
                    }
                    (0x30, 5) => {
                        e.and_imm(RCX, 63);
                        e.ror_cl(RAX); // ROR
                    }
                    (0x01, 0) => e.imul_reg(RAX, RCX), // MUL
                    (0x01, 1) => {
                        // MULH: signed x signed, high 64.
                        e.imul_one(RCX);
                        e.mov_reg(RAX, RDX); // rdx:rax -> rax = high
                    }
                    (0x01, 3) => {
                        // MULHU: unsigned x unsigned, high 64.
                        e.mul_one(RCX);
                        e.mov_reg(RAX, RDX);
                    }
                    (0x01, 4) => e.emit_div(&mut labels, true, false)?, // DIV
                    (0x01, 5) => e.emit_div(&mut labels, false, false)?, // DIVU
                    (0x01, 6) => e.emit_div(&mut labels, true, true)?,  // REM
                    (0x01, 7) => e.emit_div(&mut labels, false, true)?, // REMU
                    _ => return None,
                }
                e.store_reg(RAX, rd);
            }
            IrOp::OpW {
                funct3,
                funct7,
                rd,
                rs1,
                rs2,
            } => {
                if rd == 0 {
                    continue;
                }
                // ADD.UW / SH*.UW read the full 64-bit rs2;
                // every other OpW form reads 32-bit operands.
                e.load_reg32(RAX, rs1);
                if matches!((funct7, funct3), (0x04, 0) | (0x10, 2 | 4 | 6)) {
                    e.load_reg(RCX, rs2);
                } else {
                    e.load_reg32(RCX, rs2);
                }
                match (funct7, funct3) {
                    (0x00, 0) => {
                        e.add_reg32(RAX, RCX); // ADDW
                        e.movsxd(RAX, RAX);
                    }
                    (0x00, 1) => {
                        e.and_imm32(RCX, 31);
                        e.shl_cl32(RAX); // SLLW
                        e.movsxd(RAX, RAX);
                    }
                    (0x00, 5) => {
                        e.and_imm32(RCX, 31);
                        e.shr_cl32(RAX); // SRLW
                        e.movsxd(RAX, RAX);
                    }
                    (0x20, 0) => {
                        e.sub_reg32(RAX, RCX); // SUBW
                        e.movsxd(RAX, RAX);
                    }
                    (0x20, 5) => {
                        e.and_imm32(RCX, 31);
                        e.sar_cl32(RAX); // SRAW
                        e.movsxd(RAX, RAX);
                    }
                    (0x01, 0) => {
                        e.imul_reg32(RAX, RCX); // MULW
                        e.movsxd(RAX, RAX);
                    }
                    // DIVW/DIVUW/REMW/REMUW: like every W-form
                    // op, the 32-bit result is sign-extended to
                    // 64 bits — including the unsigned ones
                    // (riscv-tests divuw test 6: 0x80000000 / 1
                    // must give 0xFFFFFFFF80000000, not
                    // 0x0000000080000000). emit_div32 leaves the
                    // 32-bit result in eax (rax zero-extended),
                    // so movsxd it here before the store.
                    (0x01, 4) => {
                        e.emit_div32(&mut labels, true, false)?; // DIVW
                        e.movsxd(RAX, RAX);
                    }
                    (0x01, 5) => {
                        e.emit_div32(&mut labels, false, false)?; // DIVUW
                        e.movsxd(RAX, RAX);
                    }
                    (0x01, 6) => {
                        e.emit_div32(&mut labels, true, true)?; // REMW
                        e.movsxd(RAX, RAX);
                    }
                    (0x01, 7) => {
                        e.emit_div32(&mut labels, false, true)?; // REMUW
                        e.movsxd(RAX, RAX);
                    }
                    // B: ADD.UW / SH*.UW add the zero-extended
                    // 32-bit rs1 (shifted) to full 64-bit rs2;
                    // no sign-extension of the sum.
                    (0x04, 0) => e.add_reg(RAX, RCX),    // ADD.UW
                    (0x04, 4) => e.movzx_half(RAX, RAX), // ZEXT.H
                    (0x10, 2) => {
                        e.shl_imm(RAX, 1);
                        e.add_reg(RAX, RCX); // SH1ADD.UW
                    }
                    (0x10, 4) => {
                        e.shl_imm(RAX, 2);
                        e.add_reg(RAX, RCX); // SH2ADD.UW
                    }
                    (0x10, 6) => {
                        e.shl_imm(RAX, 3);
                        e.add_reg(RAX, RCX); // SH3ADD.UW
                    }
                    (0x30, 1) => {
                        e.and_imm32(RCX, 31);
                        e.rol_cl32(RAX); // ROLW
                        e.movsxd(RAX, RAX);
                    }
                    (0x30, 5) => {
                        e.and_imm32(RCX, 31);
                        e.ror_cl32(RAX); // RORW
                        e.movsxd(RAX, RAX);
                    }
                    _ => return None,
                }
                e.store_reg(RAX, rd);
            }
        }
    }
    // Fall-through exit: pc = end_pc, reason 0.
    e.movabs(RAX, ir.end_pc);
    e.store_pc_from(RAX);
    e.emit_exit(0);
    // Out-of-block exits collected above.
    for (label, target) in pending_exits {
        e.bind(label);
        e.movabs(RAX, target);
        e.store_pc_from(RAX);
        e.emit_exit(1);
    }
    // Budget exits: pc = the instruction that would have
    // run next, reason 3, retired = r11.
    for (i, label) in budget_labels.iter().enumerate() {
        e.bind(*label);
        e.movabs(RAX, ir.instrs[i].pc);
        e.store_pc_from(RAX);
        e.emit_exit(3);
    }
    Some(e.finish())
}

#[cfg(not(all(feature = "jit", target_os = "linux", target_arch = "x86_64")))]
fn emit_block(_ir: &IrBlock) -> Option<Vec<u8>> {
    None
}

/// Byte emitter with label fixups for rel32 jumps.
#[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
struct Emitter {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>, // (rel32 field offset, label)
}

#[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
impl Emitter {
    fn new() -> Self {
        Self {
            code: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    fn new_label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }

    fn bind(&mut self, label: usize) {
        self.labels[label] = Some(self.code.len());
        // Patch any fixups already recorded for this label.
        let pos = self.code.len();
        for (field, l) in self.fixups.iter() {
            if *l == label {
                let rel = (pos as i64 - (*field as i64 + 4)) as i32;
                self.code[*field..*field + 4].copy_from_slice(&rel.to_le_bytes());
            }
        }
        self.fixups.retain(|(_, l)| *l != label);
    }

    fn finish(mut self) -> Vec<u8> {
        // Every label must have been bound by now; unbound
        // labels would leave a zero rel32, which is a bug —
        // debug-assert rather than emit wrong code.
        debug_assert!(self.fixups.is_empty(), "unbound JIT label");
        std::mem::take(&mut self.code)
    }

    fn byte(&mut self, b: u8) {
        self.code.push(b);
    }

    fn bytes(&mut self, bs: &[u8]) {
        self.code.extend_from_slice(bs);
    }

    fn u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    /// REX prefix: W set for 64-bit ops; R extends the reg
    /// field, B extends the r/m field.
    fn rex(&mut self, w: bool, reg: u8, rm: u8) {
        let mut b = 0x40u8;
        if w {
            b |= 0x08;
        }
        if reg >= 8 {
            b |= 0x04;
        }
        if rm >= 8 {
            b |= 0x01;
        }
        self.byte(b);
    }

    /// modrm byte: mod=3 (register) or mod=2 (disp32).
    fn modrm(&mut self, mode: u8, reg: u8, rm: u8) {
        self.byte((mode << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    fn ret(&mut self) {
        self.byte(0xc3);
    }

    /// mov dst, imm64 (REX.W + B8+rd).
    fn movabs(&mut self, dst: u8, imm: u64) {
        self.rex(true, 0, dst);
        self.byte(0xb8 + (dst & 7));
        self.u64(imm);
    }

    /// mov r10, [rdi + 264] — load the call's budget from
    /// JitState into r10.
    fn mov_budget_to_r10(&mut self) {
        // mov r10, [rdi+264]: REX.W+R, 8B, modrm(2, r10, rdi).
        self.byte(0x4c);
        self.byte(0x8b);
        self.modrm(2, R10, RDI);
        self.u32(264);
    }

    /// cmp r11, r10.
    fn cmp_r11_r10(&mut self) {
        // cmp r/m64, r64 with reg=r10, rm=r11: REX.W+R+B.
        self.byte(0x4d);
        self.byte(0x39);
        self.modrm(3, R10, R11);
    }

    /// inc r11.
    fn inc_r11(&mut self) {
        // inc r11: REX.W+B, FF /0.
        self.byte(0x49);
        self.byte(0xff);
        self.modrm(3, 0, R11);
    }

    /// Return from the compiled function with
    /// `(r11 << 8) | reason` in rax: r11 is the dynamic
    /// retired count. The exit pc must already be stored
    /// in state.pc by the caller.
    fn emit_exit(&mut self, reason: u64) {
        self.mov_reg(RAX, R11);
        self.shl_imm(RAX, 8);
        self.or_imm(RAX, reason as i64);
        self.ret();
    }

    /// mov dst, src (64-bit, register-register).
    fn mov_reg(&mut self, dst: u8, src: u8) {
        self.rex(true, src, dst);
        self.byte(0x89);
        self.modrm(3, src, dst);
    }

    /// mov dst, [rdi + reg*8] (64-bit load from JitState).
    fn load_reg(&mut self, dst: u8, reg: usize) {
        self.rex(true, dst, RDI);
        self.byte(0x8b);
        self.modrm(2, dst, RDI);
        self.u32((reg * 8) as u32);
    }

    /// mov dst32, [rdi + reg*8] (32-bit load, zero-extends).
    fn load_reg32(&mut self, dst: u8, reg: usize) {
        self.rex(false, dst, RDI);
        self.byte(0x8b);
        self.modrm(2, dst, RDI);
        self.u32((reg * 8) as u32);
    }

    /// mov [rdi + reg*8], src (64-bit store to JitState).
    fn store_reg(&mut self, src: u8, reg: usize) {
        self.rex(true, src, RDI);
        self.byte(0x89);
        self.modrm(2, src, RDI);
        self.u32((reg * 8) as u32);
    }

    /// mov [rdi + 256], src — store the exit pc.
    fn store_pc_from(&mut self, src: u8) {
        self.rex(true, src, RDI);
        self.byte(0x89);
        self.modrm(2, src, RDI);
        self.u32(256);
    }

    /// ALU reg,imm with /ext in the 0x83 (imm8) or 0x81
    /// (imm32) form, 64-bit. `imm` is an i64; the 0x83 form
    /// is only used when it fits in i8.
    fn alu_imm(&mut self, ext: u8, dst: u8, imm: i64) {
        self.rex(true, 0, dst);
        if (-128..128).contains(&imm) {
            self.byte(0x83);
            self.modrm(3, ext, dst);
            self.byte(imm as u8);
        } else {
            self.byte(0x81);
            self.modrm(3, ext, dst);
            self.u32(imm as u32);
        }
    }

    fn add_imm(&mut self, dst: u8, imm: i64) {
        self.alu_imm(0, dst, imm);
    }
    fn or_imm(&mut self, dst: u8, imm: i64) {
        self.alu_imm(1, dst, imm);
    }
    fn and_imm(&mut self, dst: u8, imm: i64) {
        self.alu_imm(4, dst, imm);
    }
    fn xor_imm(&mut self, dst: u8, imm: i64) {
        self.alu_imm(6, dst, imm);
    }

    /// add dst32, imm32 (0x81 /0, 32-bit).
    fn add_imm32(&mut self, dst: u8, imm: i32) {
        self.rex(false, 0, dst);
        self.byte(0x81);
        self.modrm(3, 0, dst);
        self.u32(imm as u32);
    }

    /// and dst32, imm8/imm32.
    fn and_imm32(&mut self, dst: u8, imm: i32) {
        if (-128..128).contains(&imm) {
            self.rex(false, 0, dst);
            self.byte(0x83);
            self.modrm(3, 4, dst);
            self.byte(imm as u8);
        } else {
            self.rex(false, 0, dst);
            self.byte(0x81);
            self.modrm(3, 4, dst);
            self.u32(imm as u32);
        }
    }

    /// ALU dst,src (64-bit, /r form, reg=src, rm=dst).
    fn alu_reg(&mut self, opcode: u8, dst: u8, src: u8) {
        self.rex(true, src, dst);
        self.byte(opcode);
        self.modrm(3, src, dst);
    }

    fn add_reg(&mut self, dst: u8, src: u8) {
        self.alu_reg(0x01, dst, src);
    }
    fn or_reg(&mut self, dst: u8, src: u8) {
        self.alu_reg(0x09, dst, src);
    }
    fn and_reg(&mut self, dst: u8, src: u8) {
        self.alu_reg(0x21, dst, src);
    }
    fn xor_reg(&mut self, dst: u8, src: u8) {
        self.alu_reg(0x31, dst, src);
    }
    fn sub_reg(&mut self, dst: u8, src: u8) {
        self.alu_reg(0x29, dst, src);
    }

    /// cmp dst, src (64-bit).
    fn cmp_reg(&mut self, dst: u8, src: u8) {
        self.alu_reg(0x39, dst, src);
    }

    /// 32-bit ALU dst,src.
    fn alu_reg32(&mut self, opcode: u8, dst: u8, src: u8) {
        self.rex(false, src, dst);
        self.byte(opcode);
        self.modrm(3, src, dst);
    }

    fn add_reg32(&mut self, dst: u8, src: u8) {
        self.alu_reg32(0x01, dst, src);
    }
    fn sub_reg32(&mut self, dst: u8, src: u8) {
        self.alu_reg32(0x29, dst, src);
    }

    /// Shift dst by imm8: 0xC1 /ext ib (64-bit with REX.W).
    fn shift_imm(&mut self, ext: u8, dst: u8, imm: u8) {
        self.rex(true, 0, dst);
        self.byte(0xc1);
        self.modrm(3, ext, dst);
        self.byte(imm);
    }

    fn shl_imm(&mut self, dst: u8, imm: u8) {
        self.shift_imm(4, dst, imm);
    }
    fn shr_imm(&mut self, dst: u8, imm: u8) {
        self.shift_imm(5, dst, imm);
    }
    fn sar_imm(&mut self, dst: u8, imm: u8) {
        self.shift_imm(7, dst, imm);
    }

    /// Shift dst32 by imm8 (no REX.W).
    fn shift_imm32(&mut self, ext: u8, dst: u8, imm: u8) {
        self.rex(false, 0, dst);
        self.byte(0xc1);
        self.modrm(3, ext, dst);
        self.byte(imm);
    }

    fn shl_imm32(&mut self, dst: u8, imm: u8) {
        self.shift_imm32(4, dst, imm);
    }
    fn shr_imm32(&mut self, dst: u8, imm: u8) {
        self.shift_imm32(5, dst, imm);
    }
    fn sar_imm32(&mut self, dst: u8, imm: u8) {
        self.shift_imm32(7, dst, imm);
    }

    /// Shift dst by CL: 0xD3 /ext (64-bit).
    fn shift_cl(&mut self, ext: u8, dst: u8) {
        self.rex(true, 0, dst);
        self.byte(0xd3);
        self.modrm(3, ext, dst);
    }

    fn shl_cl(&mut self, dst: u8) {
        self.shift_cl(4, dst);
    }
    fn shr_cl(&mut self, dst: u8) {
        self.shift_cl(5, dst);
    }
    fn sar_cl(&mut self, dst: u8) {
        self.shift_cl(7, dst);
    }

    fn shift_cl32(&mut self, ext: u8, dst: u8) {
        self.rex(false, 0, dst);
        self.byte(0xd3);
        self.modrm(3, ext, dst);
    }

    fn shl_cl32(&mut self, dst: u8) {
        self.shift_cl32(4, dst);
    }
    fn shr_cl32(&mut self, dst: u8) {
        self.shift_cl32(5, dst);
    }
    fn sar_cl32(&mut self, dst: u8) {
        self.shift_cl32(7, dst);
    }

    /// setcc al, then movzx rax, al. `cc` is the 0x9x opcode
    /// byte (0x9c setl, 0x92 setb).
    fn setcc(&mut self, cc: u8, dst: u8) {
        debug_assert_eq!(dst, RAX);
        self.bytes(&[0x0f, cc, 0xc0]);
        self.bytes(&[0x48, 0x0f, 0xb6, 0xc0]); // movzx rax, al
    }

    /// imul dst, src (two-operand, 64-bit).
    fn imul_reg(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, src);
        self.bytes(&[0x0f, 0xaf]);
        self.modrm(3, dst, src);
    }

    /// imul dst32, src32.
    fn imul_reg32(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, src);
        self.bytes(&[0x0f, 0xaf]);
        self.modrm(3, dst, src);
    }

    /// One-operand imul/mul: F7 /5 (imul) or /4 (mul),
    /// rdx:rax = rax * src.
    fn one_op(&mut self, ext: u8, src: u8) {
        self.rex(true, 0, src);
        self.byte(0xf7);
        self.modrm(3, ext, src);
    }

    fn imul_one(&mut self, src: u8) {
        self.one_op(5, src);
    }
    fn mul_one(&mut self, src: u8) {
        self.one_op(4, src);
    }

    /// test src, src (64-bit): 85 /r with reg=src, rm=src.
    fn test_reg(&mut self, src: u8) {
        self.rex(true, src, src);
        self.byte(0x85);
        self.modrm(3, src, src);
    }

    /// test src32, src32.
    fn test_reg32(&mut self, src: u8) {
        self.rex(false, src, src);
        self.byte(0x85);
        self.modrm(3, src, src);
    }

    /// Conditional jump (0F 8x rel32) to a label.
    fn jcc(&mut self, cc: u8, label: usize) {
        self.byte(0x0f);
        self.byte(cc);
        let field = self.code.len();
        self.u32(0);
        if let Some(pos) = self.labels[label] {
            let rel = (pos as i64 - (field as i64 + 4)) as i32;
            self.code[field..field + 4].copy_from_slice(&rel.to_le_bytes());
        } else {
            self.fixups.push((field, label));
        }
    }

    /// Unconditional jump (E9 rel32) to a label.
    fn jmp(&mut self, label: usize) {
        self.byte(0xe9);
        let field = self.code.len();
        self.u32(0);
        if let Some(pos) = self.labels[label] {
            let rel = (pos as i64 - (field as i64 + 4)) as i32;
            self.code[field..field + 4].copy_from_slice(&rel.to_le_bytes());
        } else {
            self.fixups.push((field, label));
        }
    }

    /// movsxd dst64, src32: 48 63 /r.
    fn movsxd(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, src);
        self.byte(0x63);
        self.modrm(3, dst, src);
    }

    /// not dst (64-bit): F7 /2.
    fn not_reg(&mut self, dst: u8) {
        self.rex(true, 0, dst);
        self.byte(0xf7);
        self.modrm(3, 2, dst);
    }

    /// cmovcc dst, src (64-bit): 0F 4x /r. `cc` is the
    /// second opcode byte (0x44 cmove, 0x45 cmovne, 0x42
    /// cmovb, 0x47 cmova, 0x4c cmovl, 0x4f cmovg). CMOV is
    /// part of the x86-64 baseline.
    fn cmovcc(&mut self, cc: u8, dst: u8, src: u8) {
        self.rex(true, dst, src);
        self.bytes(&[0x0f, cc]);
        self.modrm(3, dst, src);
    }

    /// bswap dst (64-bit): REX.W 0F C8+rd.
    fn bswap(&mut self, dst: u8) {
        self.rex(true, 0, dst);
        self.bytes(&[0x0f, 0xc8 + (dst & 7)]);
    }

    fn ror_imm(&mut self, dst: u8, imm: u8) {
        self.shift_imm(1, dst, imm);
    }
    fn rol_cl(&mut self, dst: u8) {
        self.shift_cl(0, dst);
    }
    fn ror_cl(&mut self, dst: u8) {
        self.shift_cl(1, dst);
    }
    fn ror_imm32(&mut self, dst: u8, imm: u8) {
        self.shift_imm32(1, dst, imm);
    }
    fn rol_cl32(&mut self, dst: u8) {
        self.shift_cl32(0, dst);
    }
    fn ror_cl32(&mut self, dst: u8) {
        self.shift_cl32(1, dst);
    }

    /// movsx dst64, src8: REX.W 0F BE /r.
    fn movsx_byte(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, src);
        self.bytes(&[0x0f, 0xbe]);
        self.modrm(3, dst, src);
    }

    /// movsx dst64, src16: REX.W 0F BF /r.
    fn movsx_half(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, src);
        self.bytes(&[0x0f, 0xbf]);
        self.modrm(3, dst, src);
    }

    /// movzx dst32, src16 (zero-extends into 64 bits):
    /// 0F B7 /r.
    fn movzx_half(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, src);
        self.bytes(&[0x0f, 0xb7]);
        self.modrm(3, dst, src);
    }

    /// imul dst, src, imm32: 69 /r id.
    fn imul_imm(&mut self, dst: u8, src: u8, imm: i32) {
        self.rex(true, dst, src);
        self.byte(0x69);
        self.modrm(3, dst, src);
        self.u32(imm as u32);
    }

    // CLZ/CTZ/CPOP without ABM/BMI/POPCNT: this JIT does no
    // host-feature detection, so it must never emit LZCNT
    // (decodes as BSR without ABM, wrong for zero), TZCNT
    // (decodes as BSF without BMI1 — actually identical
    // except the zero case, but still not baseline), or
    // POPCNT (needs the POPCNT feature). BSR/BSF themselves
    // are x86-64 baseline; only their zero-input result is
    // undefined, so zero is branched around explicitly.
    // CPOP is a SWAR sequence over baseline ALU ops.

    /// CLZ: rax = leading zeros of rax (64 for zero).
    fn emit_clz64(&mut self) {
        let nonzero = self.new_label();
        let done = self.new_label();
        self.test_reg(RAX);
        self.jcc(0x85, nonzero); // jne
        self.movabs(RAX, 64);
        self.jmp(done);
        self.bind(nonzero);
        // bsr rax, rax: REX.W 0F BD /r.
        self.rex(true, RAX, RAX);
        self.bytes(&[0x0f, 0xbd]);
        self.modrm(3, RAX, RAX);
        self.xor_imm(RAX, 63);
        self.bind(done);
    }

    /// CTZ: rax = trailing zeros of rax (64 for zero).
    fn emit_ctz64(&mut self) {
        let nonzero = self.new_label();
        let done = self.new_label();
        self.test_reg(RAX);
        self.jcc(0x85, nonzero); // jne
        self.movabs(RAX, 64);
        self.jmp(done);
        self.bind(nonzero);
        // bsf rax, rax: REX.W 0F BC /r.
        self.rex(true, RAX, RAX);
        self.bytes(&[0x0f, 0xbc]);
        self.modrm(3, RAX, RAX);
        self.bind(done);
    }

    /// CLZW: eax = leading zeros of eax (32 for zero).
    /// Caller sign-extends.
    fn emit_clz32(&mut self) {
        let nonzero = self.new_label();
        let done = self.new_label();
        self.test_reg32(RAX);
        self.jcc(0x85, nonzero); // jne
        self.movabs(RAX, 32);
        self.jmp(done);
        self.bind(nonzero);
        // bsr eax, eax: 0F BD /r (zero-extends into rax).
        self.rex(false, RAX, RAX);
        self.bytes(&[0x0f, 0xbd]);
        self.modrm(3, RAX, RAX);
        self.xor_imm(RAX, 31);
        self.bind(done);
    }

    /// CTZW: eax = trailing zeros of eax (32 for zero).
    /// Caller sign-extends.
    fn emit_ctz32(&mut self) {
        let nonzero = self.new_label();
        let done = self.new_label();
        self.test_reg32(RAX);
        self.jcc(0x85, nonzero); // jne
        self.movabs(RAX, 32);
        self.jmp(done);
        self.bind(nonzero);
        // bsf eax, eax: 0F BC /r.
        self.rex(false, RAX, RAX);
        self.bytes(&[0x0f, 0xbc]);
        self.modrm(3, RAX, RAX);
        self.bind(done);
    }

    /// CPOP: rax = population count of rax (SWAR).
    /// Clobbers rcx and r8. For CPOPW the caller loads the
    /// zero-extended 32-bit operand first, so the count is
    /// the 32-bit count.
    fn emit_popcount64(&mut self) {
        // x -= (x >> 1) & 0x5555...
        self.mov_reg(RCX, RAX);
        self.shr_imm(RCX, 1);
        self.movabs(R8, 0x5555_5555_5555_5555);
        self.and_reg(RCX, R8);
        self.sub_reg(RAX, RCX);
        // x = (x & 0x3333...) + ((x >> 2) & 0x3333...)
        self.mov_reg(RCX, RAX);
        self.shr_imm(RCX, 2);
        self.movabs(R8, 0x3333_3333_3333_3333);
        self.and_reg(RAX, R8);
        self.and_reg(RCX, R8);
        self.add_reg(RAX, RCX);
        // x = (x + (x >> 4)) & 0x0f0f...
        self.mov_reg(RCX, RAX);
        self.shr_imm(RCX, 4);
        self.add_reg(RAX, RCX);
        self.movabs(R8, 0x0f0f_0f0f_0f0f_0f0f);
        self.and_reg(RAX, R8);
        // x += x >> 8; x += x >> 16; x += x >> 32; x &= 0x7f
        for shift in [8u8, 16, 32] {
            self.mov_reg(RCX, RAX);
            self.shr_imm(RCX, shift);
            self.add_reg(RAX, RCX);
        }
        self.and_imm(RAX, 0x7f);
    }

    /// ORC.B: each byte of rax becomes 0x00 or 0xff.
    /// Clobbers rcx and r8.
    fn emit_orc_b(&mut self) {
        // t = (((x & 0x7f7f...) + 0x7f7f...) | x) & 0x8080...
        // leaves 0x80 in exactly the nonzero bytes.
        self.mov_reg(RCX, RAX);
        self.movabs(R8, 0x7f7f_7f7f_7f7f_7f7f);
        self.and_reg(RAX, R8);
        self.add_reg(RAX, R8);
        self.or_reg(RAX, RCX);
        self.movabs(R8, 0x8080_8080_8080_8080);
        self.and_reg(RAX, R8);
        // (t >> 7) has a 1 at each nonzero byte's bit 0;
        // multiplying by 0xff fills each such byte. The
        // shifted copies cannot carry into a neighbouring
        // byte's field beyond its own 0xff.
        self.mov_reg(RCX, RAX);
        self.shr_imm(RCX, 7);
        self.imul_imm(RCX, RCX, 0xff);
        self.mov_reg(RAX, RCX);
    }

    /// 64-bit DIV/REM with the RISC-V edge cases handled in
    /// native code (native idiv faults on /0 and on
    /// INT64_MIN / -1). On entry rax = dividend, rcx =
    /// divisor. `signed` selects idiv/div; `is_rem` selects
    /// the remainder (in rdx) over the quotient (in rax).
    /// `labels` is the emitter's label pool (labels are
    /// allocated here, so the caller passes it mutably).
    /// Divisions never exit early (their RISC-V edge cases
    /// are handled in native code), so no exit code is
    /// needed here.
    fn emit_div(&mut self, _labels: &mut Vec<usize>, signed: bool, is_rem: bool) -> Option<()> {
        let div0 = self.new_label();
        let done = self.new_label();
        self.test_reg(RCX);
        self.jcc(0x84, div0); // je div0
        if signed {
            // Overflow: INT64_MIN / -1. Compare rax with
            // INT64_MIN and rcx with -1 via r8 — NOT r10,
            // which holds the call's budget (clobbering it
            // would make the budget check never fire and a
            // guest self-loop spin forever in native code).
            self.movabs(R8, i64::MIN as u64);
            // cmp rax, r8: REX.W+R, 39 /r (reg=r8, rm=rax).
            self.byte(0x4c);
            self.byte(0x39);
            self.modrm(3, R8, RAX);
            let not_min = self.new_label();
            self.jcc(0x85, not_min); // jne not_min
            self.movabs(R8, u64::MAX);
            self.byte(0x4c);
            self.byte(0x39);
            self.modrm(3, R8, RCX);
            let not_neg1 = self.new_label();
            self.jcc(0x85, not_neg1); // jne not_neg1
                                      // Overflow case: DIV -> INT64_MIN (already in
                                      // rax), REM -> 0.
            if is_rem {
                self.movabs(RAX, 0);
            }
            self.jmp(done);
            self.bind(not_neg1);
            self.bind(not_min);
            // cqo; idiv rcx
            self.bytes(&[0x48, 0x99]);
            self.rex(true, 0, RCX);
            self.byte(0xf7);
            self.modrm(3, 7, RCX);
        } else {
            // xor edx, edx; div rcx
            self.bytes(&[0x31, 0xd2]);
            self.rex(true, 0, RCX);
            self.byte(0xf7);
            self.modrm(3, 6, RCX);
        }
        if is_rem {
            self.mov_reg(RAX, RDX);
        }
        self.jmp(done);
        // div0: DIV/DIVU -> -1; REM/REMU -> dividend (rax
        // is unchanged, so just fall to done).
        self.bind(div0);
        if !is_rem {
            self.movabs(RAX, u64::MAX);
        }
        self.bind(done);
        Some(())
    }

    /// 32-bit DIVW/REMW with the same edge cases, on i32/u32
    /// operands in eax/ecx. Result is sign-extended into rax
    /// by the caller via movsxd — except the div0/overflow
    /// paths, which set eax directly; the caller's movsxd
    /// after this call handles both.
    fn emit_div32(&mut self, _labels: &mut Vec<usize>, signed: bool, is_rem: bool) -> Option<()> {
        let div0 = self.new_label();
        let done = self.new_label();
        self.test_reg32(RCX);
        self.jcc(0x84, div0); // je div0
        if signed {
            // Overflow: INT32_MIN / -1. cmp eax, 0x80000000.
            self.rex(false, 0, RAX);
            self.byte(0x81);
            self.modrm(3, 7, RAX);
            self.u32(0x8000_0000);
            let not_min = self.new_label();
            self.jcc(0x85, not_min);
            // cmp ecx, -1 (83 /7 ib).
            self.rex(false, 0, RCX);
            self.byte(0x83);
            self.modrm(3, 7, RCX);
            self.byte(0xff);
            let not_neg1 = self.new_label();
            self.jcc(0x85, not_neg1);
            if is_rem {
                // REMW overflow -> 0.
                self.byte(0x31); // xor eax, eax
                self.byte(0xc0);
            }
            // DIVW overflow -> INT32_MIN, already in eax.
            self.jmp(done);
            self.bind(not_neg1);
            self.bind(not_min);
            self.byte(0x99); // cdq
            self.rex(false, 0, RCX);
            self.byte(0xf7);
            self.modrm(3, 7, RCX); // idiv ecx
        } else {
            self.bytes(&[0x31, 0xd2]); // xor edx, edx
            self.rex(false, 0, RCX);
            self.byte(0xf7);
            self.modrm(3, 6, RCX); // div ecx
        }
        if is_rem {
            // mov eax, edx
            self.byte(0x89);
            self.modrm(3, RDX, RAX);
        }
        self.jmp(done);
        self.bind(div0);
        if !is_rem {
            // DIVW/DIVUW /0 -> -1 (as a 32-bit value).
            self.byte(0xb8); // mov eax, -1
            self.u32(u32::MAX);
        }
        // REMW/REMUW /0 -> dividend: eax is unchanged.
        self.bind(done);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{decode, expand_compressed};
    use crate::mmu::{BlockInfo, Decoded};

    fn dec(word: u32) -> Decoded {
        // Word 0 is a compressed-lookalike that does not
        // expand; use it only as an Illegal filler.
        if word == 0 {
            return Decoded {
                instr: crate::decode::Instruction::Illegal(0),
                raw: 0,
                len: 4,
                cached: false,
            };
        }
        let instr = if word & 0x3 != 0x3 {
            decode(expand_compressed(word as u16).unwrap())
        } else {
            decode(word)
        };
        Decoded {
            instr,
            raw: word,
            len: if word & 0x3 != 0x3 { 2 } else { 4 },
            cached: false,
        }
    }

    fn enc_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    }

    fn enc_i(imm: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
        ((imm & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    }

    // The native tests below only run where the backend
    // exists (Linux x86-64, `jit` feature on); elsewhere
    // the JIT is a no-op fallback and there is no native
    // code to test.
    #[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
    fn run_ir(words: &[u32], regs: [u64; 32]) -> (JitState, JitExit) {
        let mut cache = JitCache::new();
        let mut state = JitState::new(regs, 0x1000);
        let mut decoded = [dec(0); BLOCK_INSTRS];
        for (i, w) in words.iter().enumerate() {
            decoded[i] = dec(*w);
        }
        let info = BlockInfo {
            len: words.len(),
            ends_control: false,
            ends_terminator: false,
            fault: None,
        };
        let exit = cache
            .run_block(&mut state, &decoded, &info, 0x1000, 128)
            .expect("JIT should run on x86-64 Linux with the jit feature");
        (state, exit)
    }

    #[test]
    #[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
    fn jit_addi_loop_counts() {
        // addi x1, x1, 1; bne x1, x2, -4. With x2 = 5 the
        // loop runs 5 times, then falls through.
        let words = [0x0010_8093u32, 0xfe20_9ee3u32];
        let mut regs = [0u64; 32];
        regs[2] = 5;
        let mut cache = JitCache::new();
        let mut state = JitState::new(regs, 0x1000);
        // Run the block repeatedly, as the CPU would: each
        // call retires one block; the branch exits to the
        // loop head (0x1000) until x1 == 5.
        let mut calls = 0;
        loop {
            let mut decoded = [dec(0); BLOCK_INSTRS];
            for (i, w) in words.iter().enumerate() {
                decoded[i] = dec(*w);
            }
            let info = BlockInfo {
                len: words.len(),
                ends_control: true,
                ends_terminator: false,
                fault: None,
            };
            let pc = state.pc;
            let exit = cache
                .run_block(&mut state, &decoded, &info, pc, 128)
                .unwrap();
            calls += 1;
            state.pc = exit.pc;
            if exit.completed {
                break;
            }
            assert!(calls < 100, "loop did not terminate");
        }
        assert_eq!(state.regs[1], 5);
        assert_eq!(state.pc, 0x1008);
        // The native code loops internally: one call runs
        // the whole 5-iteration loop (10 instructions).
        assert_eq!(calls, 1);
        assert_eq!(cache.stats().blocks_run, 1);
        assert_eq!(cache.stats().instrs_run, 10);
        assert_eq!(cache.stats().hits, 0);
    }

    #[test]
    #[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
    fn jit_integer_ops_match_interpreter_semantics() {
        // A straight-line block exercising ADD/SUB/MUL/DIV/
        // shifts/SLT/SLTU/XOR/OR/AND and the W forms, with
        // div-by-zero and INT64_MIN/-1 in the inputs.
        // x3 = 100, x4 = 7, x5 = 0, x6 = INT64_MIN, x7 = -1
        // addi x3, x0, 100; addi x4, x0, 7
        // add x8, x3, x4; sub x9, x3, x4; mul x10, x3, x4
        // div x11, x3, x4; div x12, x3, x5; rem x13, x3, x5
        // div x14, x6, x7; rem x15, x6, x7
        // sll x16, x3, x4; srl x17, x3, x4; sra x18, x6, x4
        // slt x19, x4, x3; sltu x20, x4, x3
        // addiw x21, x3, 1; mulw x22, x3, x4; divw x23, x3, x5
        let words = [
            0x0640_0193u32, // addi x3, x0, 100
            0x0070_0213u32, // addi x4, x0, 7
            0x0041_8433u32, // add x8, x3, x4
            0x4041_84b3u32, // sub x9, x3, x4
            0x0241_8533u32, // mul x10, x3, x4
            0x0241_c5b3u32, // div x11, x3, x4
            0x0251_c633u32, // div x12, x3, x5 (div by zero)
            0x0251_e6b3u32, // rem x13, x3, x5 (rem by zero)
            0x0273_4733u32, // div x14, x6, x7 (INT64_MIN / -1)
            0x0273_67b3u32, // rem x15, x6, x7
            0x0041_9833u32, // sll x16, x3, x4
            0x0041_d8b3u32, // srl x17, x3, x4
            0x4043_5933u32, // sra x18, x6, x4
            0x0032_29b3u32, // slt x19, x4, x3
            0x0032_3a33u32, // sltu x20, x4, x3
            0x0011_8a9bu32, // addiw x21, x3, 1
            0x0241_8b33u32, // mulw x22, x3, x4
            0x0251_cbb3u32, // divw x23, x3, x5 (divw by zero)
        ];
        let mut regs = [0u64; 32];
        regs[6] = i64::MIN as u64;
        regs[7] = u64::MAX;
        let (state, exit) = run_ir(&words, regs);
        assert!(exit.completed);
        assert_eq!(exit.retired, words.len() as u64);
        assert_eq!(state.regs[3], 100);
        assert_eq!(state.regs[8], 107);
        assert_eq!(state.regs[9], 93);
        assert_eq!(state.regs[10], 700);
        assert_eq!(state.regs[11], 14);
        assert_eq!(state.regs[12], u64::MAX); // div by zero -> -1
        assert_eq!(state.regs[13], 100); // rem by zero -> dividend
        assert_eq!(state.regs[14], i64::MIN as u64); // overflow
        assert_eq!(state.regs[15], 0); // rem overflow -> 0
        assert_eq!(state.regs[16], 100 << 7);
        assert_eq!(state.regs[17], 0);
        assert_eq!(state.regs[18], (i64::MIN >> 7) as u64);
        assert_eq!(state.regs[19], 1);
        assert_eq!(state.regs[20], 1);
        assert_eq!(state.regs[21], 101);
        assert_eq!(state.regs[22], 700);
        assert_eq!(state.regs[23], u64::MAX);
        assert_eq!(state.regs[0], 0);
    }

    #[test]
    #[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
    fn jit_w_div_sign_extension() {
        // W-form div/rem: the 32-bit result is sign-extended
        // to 64 bits, including the unsigned ops. This is
        // what riscv-tests divuw test 6 checks (0x80000000
        // / 1 must give 0xFFFFFFFF80000000) and what the
        // first JIT version got wrong (it left rax
        // zero-extended, so divw/divuw/remw/remuw all
        // failed their riscv-tests suites).
        // x3 = 0x80000000, x4 = 1, x5 = -1, x6 = 2, x7 = -7
        let words = [
            0x8000_01b7u32, // lui x3, 0x80000
            0x0010_0213u32, // addi x4, x0, 1
            0xfff0_0293u32, // addi x5, x0, -1
            0x0020_0313u32, // addi x6, x0, 2
            0xff90_0393u32, // addi x7, x0, -7
            0x0251_c43bu32, // divw x8, x3, x5 (INT32_MIN / -1)
            0x0241_d4bbu32, // divuw x9, x3, x4 (0x80000000 / 1)
            0x0251_d53bu32, // divuw x10, x3, x5 (0x80000000 / 0xFFFFFFFF)
            0x0263_e5bbu32, // remw x11, x7, x6 (-7 rem 2)
            0x0261_f63bu32, // remuw x12, x3, x6 (0x80000000 rem 2)
            0x0241_c6bbu32, // divw x13, x3, x4 (0x80000000 / 1)
            0x0251_e73bu32, // remw x14, x3, x5 (INT32_MIN rem -1)
            0x0201_c7bbu32, // divw x15, x3, x0 (divw by zero)
            0x0201_d83bu32, // divuw x16, x3, x0 (divuw by zero)
            0x0203_e8bbu32, // remw x17, x7, x0 (remw by zero)
            0x0201_f93bu32, // remuw x18, x3, x0 (remuw by zero)
        ];
        let (state, exit) = run_ir(&words, [0u64; 32]);
        assert!(exit.completed);
        assert_eq!(exit.retired, words.len() as u64);
        assert_eq!(state.regs[8], 0xffff_ffff_8000_0000); // divw overflow
        assert_eq!(state.regs[9], 0xffff_ffff_8000_0000); // divuw high bit
        assert_eq!(state.regs[10], 0);
        assert_eq!(state.regs[11], u64::MAX); // remw -1
        assert_eq!(state.regs[12], 0);
        assert_eq!(state.regs[13], 0xffff_ffff_8000_0000); // divw high bit
        assert_eq!(state.regs[14], 0); // remw overflow -> 0
        assert_eq!(state.regs[15], u64::MAX); // divw /0 -> -1
        assert_eq!(state.regs[16], u64::MAX); // divuw /0 -> 0xFFFFFFFF, sign-extended
        assert_eq!(state.regs[17], (-7i64) as u64); // remw /0 -> dividend
        assert_eq!(state.regs[18], 0xffff_ffff_8000_0000); // remuw /0 -> dividend
    }

    #[test]
    #[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
    fn jit_b_zicond_ops_match_spec() {
        // Every B/Zicond op the decoder accepts, run natively
        // one instruction at a time (x10 = a, x11 = b,
        // x12 = result) against the spec formula computed
        // here. run_block returning Some is itself part of
        // the assertion: a silent fallback would panic.
        let mut cache = JitCache::new();
        let mut run_one = |word: u32, a: u64, b: u64| -> u64 {
            let mut regs = [0u64; 32];
            regs[10] = a;
            regs[11] = b;
            let mut state = JitState::new(regs, 0x1000);
            let mut decoded = [dec(0); BLOCK_INSTRS];
            decoded[0] = dec(word);
            let info = BlockInfo {
                len: 1,
                ends_control: false,
                ends_terminator: false,
                fault: None,
            };
            let exit = cache
                .run_block(&mut state, &decoded, &info, 0x1000, 128)
                .unwrap_or_else(|| panic!("word {word:#010x} did not compile"));
            assert!(exit.completed);
            assert_eq!(exit.retired, 1);
            state.regs[12]
        };
        let a_values: [u64; 12] = [
            0,
            1,
            0x80,
            0x8000,
            0x0123_4567_89ab_cdef,
            0x0102_0304_0506_0708,
            0x0000_0000_ffff_ffff,
            0xffff_ffff_0000_0000,
            0x7fff_ffff_ffff_ffff,
            0x8000_0000_0000_0000,
            0xffff_ffff_ffff_ffff,
            0x8000_0001_7fff_ff80,
        ];
        let b_values: [u64; 10] = [0, 1, 7, 31, 32, 63, 64, 65, 127, 0xffff_ffff_ffff_ffff];
        let sext32 = |v: u32| v as i32 as i64 as u64;

        // --- OP-IMM B forms ---
        for &a in &a_values {
            for shamt in [0u32, 1, 31, 32, 63] {
                let mask = 1u64 << shamt;
                assert_eq!(
                    run_one(enc_i(0x280 | shamt, 10, 1, 12, 0x13), a, 0),
                    a | mask,
                    "bseti {a:#x} {shamt}"
                );
                assert_eq!(
                    run_one(enc_i(0x480 | shamt, 10, 1, 12, 0x13), a, 0),
                    a & !mask,
                    "bclri {a:#x} {shamt}"
                );
                assert_eq!(
                    run_one(enc_i(0x680 | shamt, 10, 1, 12, 0x13), a, 0),
                    a ^ mask,
                    "binvi {a:#x} {shamt}"
                );
                assert_eq!(
                    run_one(enc_i(0x480 | shamt, 10, 5, 12, 0x13), a, 0),
                    (a >> shamt) & 1,
                    "bexti {a:#x} {shamt}"
                );
                assert_eq!(
                    run_one(enc_i(0x600 | shamt, 10, 5, 12, 0x13), a, 0),
                    a.rotate_right(shamt),
                    "rori {a:#x} {shamt}"
                );
            }
            assert_eq!(
                run_one(enc_i(0x600, 10, 1, 12, 0x13), a, 0),
                a.leading_zeros() as u64,
                "clz {a:#x}"
            );
            assert_eq!(
                run_one(enc_i(0x601, 10, 1, 12, 0x13), a, 0),
                a.trailing_zeros() as u64,
                "ctz {a:#x}"
            );
            assert_eq!(
                run_one(enc_i(0x602, 10, 1, 12, 0x13), a, 0),
                a.count_ones() as u64,
                "cpop {a:#x}"
            );
            assert_eq!(
                run_one(enc_i(0x604, 10, 1, 12, 0x13), a, 0),
                a as u8 as i8 as i64 as u64,
                "sext.b {a:#x}"
            );
            assert_eq!(
                run_one(enc_i(0x605, 10, 1, 12, 0x13), a, 0),
                a as u16 as i16 as i64 as u64,
                "sext.h {a:#x}"
            );
            let mut orc = 0u64;
            for i in 0..8 {
                if (a >> (i * 8)) & 0xff != 0 {
                    orc |= 0xffu64 << (i * 8);
                }
            }
            assert_eq!(
                run_one(enc_i(0x287, 10, 5, 12, 0x13), a, 0),
                orc,
                "orc.b {a:#x}"
            );
            assert_eq!(
                run_one(enc_i(0x6b8, 10, 5, 12, 0x13), a, 0),
                a.swap_bytes(),
                "rev8 {a:#x}"
            );
            // OP-IMM-32 counts/rotate: upper bits of rs1 ignored.
            let w = a as u32;
            assert_eq!(
                run_one(enc_i(0x600, 10, 1, 12, 0x1b), a, 0),
                sext32(w.leading_zeros()),
                "clzw {a:#x}"
            );
            assert_eq!(
                run_one(enc_i(0x601, 10, 1, 12, 0x1b), a, 0),
                sext32(w.trailing_zeros()),
                "ctzw {a:#x}"
            );
            assert_eq!(
                run_one(enc_i(0x602, 10, 1, 12, 0x1b), a, 0),
                sext32(w.count_ones()),
                "cpopw {a:#x}"
            );
            for shamt in [0u32, 1, 31] {
                assert_eq!(
                    run_one(enc_i(0x600 | shamt, 10, 5, 12, 0x1b), a, 0),
                    sext32(w.rotate_right(shamt)),
                    "roriw {a:#x} {shamt}"
                );
            }
        }

        // --- OP B/Zicond forms ---
        for &a in &a_values {
            for &b in &b_values {
                let sh = (b & 63) as u32;
                assert_eq!(
                    run_one(enc_r(0x10, 11, 10, 2, 12, 0x33), a, b),
                    (a << 1).wrapping_add(b),
                    "sh1add {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x10, 11, 10, 4, 12, 0x33), a, b),
                    (a << 2).wrapping_add(b),
                    "sh2add {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x10, 11, 10, 6, 12, 0x33), a, b),
                    (a << 3).wrapping_add(b),
                    "sh3add {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x05, 11, 10, 4, 12, 0x33), a, b),
                    if (a as i64) < (b as i64) { a } else { b },
                    "min {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x05, 11, 10, 5, 12, 0x33), a, b),
                    if a < b { a } else { b },
                    "minu {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x05, 11, 10, 6, 12, 0x33), a, b),
                    if (a as i64) > (b as i64) { a } else { b },
                    "max {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x05, 11, 10, 7, 12, 0x33), a, b),
                    if a > b { a } else { b },
                    "maxu {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x07, 11, 10, 5, 12, 0x33), a, b),
                    if b == 0 { 0 } else { a },
                    "czero.eqz {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x07, 11, 10, 7, 12, 0x33), a, b),
                    if b != 0 { 0 } else { a },
                    "czero.nez {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x14, 11, 10, 1, 12, 0x33), a, b),
                    a | (1u64 << sh),
                    "bset {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x24, 11, 10, 1, 12, 0x33), a, b),
                    a & !(1u64 << sh),
                    "bclr {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x24, 11, 10, 5, 12, 0x33), a, b),
                    (a >> sh) & 1,
                    "bext {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x34, 11, 10, 1, 12, 0x33), a, b),
                    a ^ (1u64 << sh),
                    "binv {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x30, 11, 10, 1, 12, 0x33), a, b),
                    a.rotate_left(sh),
                    "rol {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x30, 11, 10, 5, 12, 0x33), a, b),
                    a.rotate_right(sh),
                    "ror {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x20, 11, 10, 4, 12, 0x33), a, b),
                    !(a ^ b),
                    "xnor {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x20, 11, 10, 6, 12, 0x33), a, b),
                    a | !b,
                    "orn {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x20, 11, 10, 7, 12, 0x33), a, b),
                    a & !b,
                    "andn {a:#x} {b:#x}"
                );
            }
        }

        // --- OP-32 B forms ---
        for &a in &a_values {
            assert_eq!(
                run_one(enc_r(0x04, 0, 10, 4, 12, 0x3b), a, 0),
                a & 0xffff,
                "zext.h {a:#x}"
            );
            for &b in &b_values {
                let uw = a as u32 as u64;
                assert_eq!(
                    run_one(enc_r(0x04, 11, 10, 0, 12, 0x3b), a, b),
                    uw.wrapping_add(b),
                    "add.uw {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x10, 11, 10, 2, 12, 0x3b), a, b),
                    (uw << 1).wrapping_add(b),
                    "sh1add.uw {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x10, 11, 10, 4, 12, 0x3b), a, b),
                    (uw << 2).wrapping_add(b),
                    "sh2add.uw {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x10, 11, 10, 6, 12, 0x3b), a, b),
                    (uw << 3).wrapping_add(b),
                    "sh3add.uw {a:#x} {b:#x}"
                );
                let sh = (b & 31) as u32;
                assert_eq!(
                    run_one(enc_r(0x30, 11, 10, 1, 12, 0x3b), a, b),
                    sext32((a as u32).rotate_left(sh)),
                    "rolw {a:#x} {b:#x}"
                );
                assert_eq!(
                    run_one(enc_r(0x30, 11, 10, 5, 12, 0x3b), a, b),
                    sext32((a as u32).rotate_right(sh)),
                    "rorw {a:#x} {b:#x}"
                );
            }
        }
    }

    #[test]
    #[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
    fn jit_stale_code_never_runs() {
        // Compile a block, then change one instruction word
        // (as a code write would) and run again: the cache
        // must recompile, not run the old native code.
        let words = [0x0010_8093u32]; // addi x1, x1, 1
        let mut cache = JitCache::new();
        let mut decoded = [dec(0); BLOCK_INSTRS];
        decoded[0] = dec(words[0]);
        let info = BlockInfo {
            len: 1,
            ends_control: false,
            ends_terminator: false,
            fault: None,
        };
        let mut state = JitState::new([0u64; 32], 0x1000);
        let exit = cache
            .run_block(&mut state, &decoded, &info, 0x1000, 128)
            .unwrap();
        assert_eq!(state.regs[1], 1);
        assert!(exit.completed);
        // Rewrite the block to addi x1, x1, 5.
        let words2 = [0x0050_8093u32];
        let mut decoded2 = [dec(0); BLOCK_INSTRS];
        decoded2[0] = dec(words2[0]);
        let mut state2 = JitState::new([0u64; 32], 0x1000);
        let exit2 = cache
            .run_block(&mut state2, &decoded2, &info, 0x1000, 128)
            .unwrap();
        assert!(exit2.completed);
        assert_eq!(state2.regs[1], 5);
        assert_eq!(cache.stats().compiled, 2);
    }

    #[test]
    fn jit_unavailable_without_backend_is_a_fallback() {
        // On a host without the native backend, run_block
        // returns None. On this host it runs; the test just
        // documents the contract either way.
        let words = [0x0010_8093u32];
        let mut decoded = [dec(0); BLOCK_INSTRS];
        decoded[0] = dec(words[0]);
        let info = BlockInfo {
            len: 1,
            ends_control: false,
            ends_terminator: false,
            fault: None,
        };
        let mut cache = JitCache::new();
        let mut state = JitState::new([0u64; 32], 0x1000);
        let _ = cache.run_block(&mut state, &decoded, &info, 0x1000, 128);
    }
}
