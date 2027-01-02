//! System-mode runner: bare-metal ELF boot + Linux kernel boot.
//!
//! [`SystemEmulator`] owns N [`SystemCpu`]s (`Cpu` over
//! [`Sv39Memory`](rv_core::Sv39Memory) over a shared [`SharedBus`])
//! and drives them the way a machine would. Hart 0 is `pub cpu`
//! (the field the GUI and tests have always used); harts 1..N-1
//! live in `extra_cpus`.
//!
//! * `load_elf` — bare-metal ELF: PT_LOAD segments to their physical
//!   addresses, BSS zeroed, CPU reset to M-mode, PC = entry, SP =
//!   top of RAM. No delegation (reset leaves medeleg/mideleg 0).
//!   Only hart 0 is started; the others stay stopped until the
//!   guest starts them with SBI HSM.
//! * `load_linux_kernel` — a Linux kernel, ELF (vmlinux) or flat
//!   Image (magic `RSC\x05` at 0x38, loaded at 0x80200000), plus an
//!   optional initrd placed just below the DTB; the DTB (see
//!   [`crate::dtb`]) sits 1 MiB below the top of RAM and lists all
//!   N harts. OpenSBI-style handoff: a0 = hartid 0, a1 = DTB
//!   address, delegation applied (`apply_handoff_delegation`),
//!   S-mode entry. A real vmlinux stores its PT_LOAD `p_paddr` as
//!   offsets from the start of RAM and `e_entry` as a kernel
//!   virtual address; those are relocated to physical RAM (see
//!   `relocate_linux_kernel_elf`) — a bare-metal ELF already
//!   uses absolute physical addresses and is left alone.
//! * The run loop steps the harts **round-robin, one step per hart
//!   per round, strictly in hart order** — deterministic, no
//!   wall-clock dependence: the same guest and the same input
//!   always produce the same interleaving. Each round ticks the
//!   CLINT once (1 mtime tick per round) and pumps the devices
//!   once. A hart asleep in WFI gets its cycle count resynced to
//!   `mtime` so `time` == `mtime` holds on every hart; if every
//!   running hart is waiting, time advances 10,000 ticks per round
//!   (the old single-hart behaviour).
//!
//! Two run modes exist. The sequential mode above steps the harts
//! round-robin on the calling thread; it is the default. The
//! parallel mode (`parallel: true`, set with
//! [`SystemEmulator::set_parallel`]) runs one OS thread per hart,
//! with the shared bus providing the synchronization (lock-free
//! RAM, a mutex-guarded device block, atomic CLINT) — see
//! [`crate::bus::SharedBus`]. Single-threaded stays the default
//! until the threaded path proves itself faster AND correct; both
//! modes must produce the same guest-visible behavior (the thread
//! interleaving itself is nondeterministic — the same guest and
//! input can interleave differently run to run — but the guest
//! may not observe a difference in any single-hart-visible state).
//! * ECALL-S/U is intercepted as an SBI call (see [`crate::sbi`]),
//!   including HSM hart-start (the runner applies the queued start
//!   before the target hart's next step) and IPI (MSIP per hart).
//!   The run halts on the proven core's EBREAK convention (a0 =
//!   0xdead, exit code in a1), and emulates the minimal M-mode
//!   firmware a kernel needs: a machine timer interrupt taken with
//!   no M handler installed (mtvec=0) is forwarded to STIP and
//!   returned from with MRET, so the kernel's delegated STI handler
//!   runs. MTIP is suppressed after a forward until the guest
//!   programs a new mtimecmp, or the M-trap would retake forever
//!   and STI would never run.
//!
//! A trap or interrupt taken to address 0 (no handler installed) is
//! a guest failure, not a hang: the run stops with `Failed`.

use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rv_core::{
    pmp_entries_from_csrs, Cpu, CsrFile, JitDiffDivergence, MemoryBus, PrivilegeMode, PteWalk,
    StepOutcome, Sv39Memory, TrapKind, CSR_FCSR, CSR_MCAUSE, CSR_MEPC, CSR_MIE, CSR_MIP, CSR_MISA,
    CSR_MSTATUS, CSR_MTVAL, CSR_MTVEC, CSR_SATP, CSR_SCAUSE, CSR_SEPC, CSR_SIE, CSR_SIP,
    CSR_SSTATUS, CSR_STVAL, MIP_MEIP, MIP_MSIP, MIP_MTIP, MIP_SEIP, MIP_SSIP, MIP_STIP,
    MSTATUS_MXR, MSTATUS_SUM,
};

use crate::bus::{HartState, PowerRequest, SharedBus, WakeSource};
use crate::gdb::{
    GdbServer, GdbTarget, CSR_REGS, GDB_REG_COUNT, GDB_REG_CSR_BASE, GDB_REG_FCSR, GDB_REG_PC,
};
use crate::sbi::SystemCpu;
use crate::snapshot::{
    restore_virtio_slot, virtio_slot_snapshot, CpuSnapshot, Snapshot, SnapshotError,
};
use crate::{DTB_OFFSET_FROM_TOP, RAM_BASE, RAM_SIZE_DEFAULT};
use rv_core::{Watchpoint, WatchpointHit};

/// Where a flat kernel Image loads (RAM_BASE + 0x200000).
pub const KERNEL_FLAT_LOAD: u64 = RAM_BASE + 0x200_000;

/// misa for a reset CPU: MXL=2 (64-bit) | A | C | D | F | I | M | S | U
/// (same bits [`Cpu::new`] writes).
const MISA_RESET: u64 = (2u64 << 62)
    | (1 << 0)
    | (1 << 2)
    | (1 << 3)
    | (1 << 5)
    | (1 << 8)
    | (1 << 12)
    | (1 << 18)
    | (1 << 20);

/// One loaded PT_LOAD segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub paddr: u64,
    pub file_offset: u64,
    pub file_size: u64,
    pub mem_size: u64,
}

/// What a load produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadInfo {
    pub entry: u64,
    pub segments: Vec<Segment>,
}

/// A load failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    BadElf(&'static str),
    SegmentOutOfRam,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::BadElf(msg) => write!(f, "bad ELF: {msg}"),
            LoadError::SegmentOutOfRam => write!(f, "segment outside RAM"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Minimal ELF64 LE RISC-V program-header parser: entry + PT_LOAD
/// segments (physical addresses). A standalone copy of the shape
/// `rv-linux-user`'s loader parses — this crate cannot depend on
/// `rv-linux-user` (it depends on `rv-devices`).
fn parse_elf(data: &[u8]) -> Result<(u64, Vec<Segment>), LoadError> {
    if data.len() < 64 {
        return Err(LoadError::BadElf("file too short to be an ELF"));
    }
    if &data[0..4] != b"\x7fELF" {
        return Err(LoadError::BadElf("bad magic"));
    }
    if data[4] != 2 {
        return Err(LoadError::BadElf("not a 64-bit ELF"));
    }
    if data[5] != 1 {
        return Err(LoadError::BadElf("not little-endian"));
    }
    let u16at = |off: usize| u16::from_le_bytes(data[off..off + 2].try_into().unwrap());
    let u64at = |off: usize| u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
    if u16at(18) != 243 {
        return Err(LoadError::BadElf("not a RISC-V ELF"));
    }
    let entry = u64at(24);
    let phoff = u64at(32) as usize;
    let phentsize = u16at(54) as usize;
    let phnum = u16at(56) as usize;
    if phentsize < 56 {
        return Err(LoadError::BadElf("program header entry too small"));
    }
    if phoff.checked_add(phentsize * phnum).is_none() || phoff + phentsize * phnum > data.len() {
        return Err(LoadError::BadElf("truncated program headers"));
    }
    let mut segments = Vec::new();
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        let p_type = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        if p_type != 1 {
            continue; // PT_LOAD only
        }
        let p_offset = u64at(off + 8);
        let p_paddr = u64at(off + 24);
        let p_filesz = u64at(off + 32);
        let p_memsz = u64at(off + 40);
        if p_offset.checked_add(p_filesz).is_none() || p_offset + p_filesz > data.len() as u64 {
            return Err(LoadError::BadElf("segment data outside file"));
        }
        segments.push(Segment {
            paddr: p_paddr,
            file_offset: p_offset,
            file_size: p_filesz,
            mem_size: p_memsz,
        });
    }
    Ok((entry, segments))
}

/// RISC-V Linux `PAGE_OFFSET`: the base of the kernel's direct map.
/// A real vmlinux stores every PT_LOAD `p_paddr` as an *offset* from
/// the start of the image (`p_paddr = vaddr - PAGE_OFFSET`) and
/// `e_entry` as a kernel virtual address (`0xffffffff80000000`),
/// not as absolute physical addresses — loading them verbatim writes
/// every segment below RAM_BASE and fails with `SegmentOutOfRam`.
/// (the reference `readelf -l` on the reference vmlinux build: p_paddr 0x0, 0xe00000,
/// 0x1000000, 0x1200000, 0x1800000, 0x1a00000 — all below RAM_BASE.)
/// The image loads at `KERNEL_FLAT_LOAD` (RAM_BASE + 0x200000 =
/// 0x80200000): that is where a flat Image loads, where QEMU's
/// `-kernel` puts it, and where the kernel's link-time addresses
/// (e.g. `gp`) are only valid — so the true physical address is
/// `KERNEL_FLAT_LOAD + p_paddr`, and the entry is
/// `KERNEL_FLAT_LOAD + (e_entry - PAGE_OFFSET)`. Relocating by
/// RAM_BASE instead lands the whole image 2 MiB too low and the
/// kernel dies in its first instructions.
const LINUX_PAGE_OFFSET: u64 = 0xffff_ffff_8000_0000;

/// Relocate a Linux-kernel ELF from kernel-virtual offsets to
/// physical RAM addresses. Linux-kernel path ONLY — `load_elf`
/// (bare-metal) never calls this.
///
/// All-or-nothing per ELF: segments are relocated only when *every*
/// PT_LOAD `p_paddr` is below RAM_BASE (the vmlinux shape — a
/// bare-metal kernel like RustOS already uses absolute physical
/// addresses and is left alone). The entry is translated
/// independently whenever it lies in the kernel virtual range
/// (>= `LINUX_PAGE_OFFSET`); an entry that is already a RAM
/// address is left alone. The image base is `KERNEL_FLAT_LOAD`
/// (0x80200000), the same address the flat-Image path uses, so an
/// ELF kernel and a flat Image of the same kernel start at the same
/// address. Returned segments carry the relocated physical
/// addresses and the returned entry is the physical entry point, so
/// `LoadInfo` describes what was actually written and where the CPU
/// starts.
fn relocate_linux_kernel_elf(entry: u64, segments: Vec<Segment>) -> (u64, Vec<Segment>) {
    let relocate = !segments.is_empty() && segments.iter().all(|s| s.paddr < RAM_BASE);
    let segments = if relocate {
        segments
            .into_iter()
            .map(|mut s| {
                s.paddr += KERNEL_FLAT_LOAD;
                s
            })
            .collect()
    } else {
        segments
    };
    let entry = if entry >= LINUX_PAGE_OFFSET {
        KERNEL_FLAT_LOAD + (entry - LINUX_PAGE_OFFSET)
    } else {
        entry
    };
    (entry, segments)
}

/// A flat RISC-V kernel Image has its header magic `RSC\x05` at
/// offset 0x38 (right after the two branch instructions, text
/// offset, image size and flags).
fn is_flat_image(data: &[u8]) -> bool {
    data.len() > 0x3c && &data[0x38..0x3c] == b"RSC\x05"
}

/// Execution engine for system-mode bulk runs.
///
/// `JitDiff` runs the JIT with per-instruction lockstep
/// checking against the interpreter (see `rv_core::jit`):
/// only JIT-lowered integer (RV64IM + B/Zicond)
/// instructions are checked, fallback blocks run the
/// identical interpreter path unchecked, and speed is
/// interpreter speed or
/// slower. On a host without the native backend both JIT
/// variants execute on the interpreter; frontends must say
/// so rather than claim native execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionEngine {
    #[default]
    Interpreter,
    Jit,
    JitDiff,
}

impl ExecutionEngine {
    pub const fn label(self) -> &'static str {
        match self {
            ExecutionEngine::Interpreter => "Interpreter",
            ExecutionEngine::Jit => "JIT",
            ExecutionEngine::JitDiff => "JIT + diff",
        }
    }

    /// True when native JIT execution is requested (plain
    /// JIT or JIT + diff).
    pub const fn uses_jit(self) -> bool {
        matches!(self, ExecutionEngine::Jit | ExecutionEngine::JitDiff)
    }

    pub const fn is_diff(self) -> bool {
        matches!(self, ExecutionEngine::JitDiff)
    }
}

/// Outcome of a system run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SystemOutcome {
    /// The guest halted (EBREAK with a0 = 0xdead): the value is a1,
    /// the guest exit code.
    Halted(i64),
    /// The guest wrote a nonzero value to the armed tohost address
    /// (see [`SystemEmulator::set_tohost`]): the value is the raw
    /// `tohost` word. riscv-tests writes 1 for pass and
    /// `(test_number << 1) | 1` for a failure, so the CLI decodes
    /// it into pass / failing-test-number.
    Tohost(u64),
    /// The step budget ran out.
    MaxSteps,
    /// The run saved a snapshot at the `--snapshot-at` checkpoint
    /// and stopped (the CLI exits 0). The step count is in
    /// [`SystemRunResult::steps`].
    Snapshotted,
    /// The guest did something the machine cannot serve (trap to an
    /// uninstalled handler, ECALL from M-mode, ...). The message
    /// names the failure.
    Failed(String),
    /// The guest powered itself off (SBI SRST shutdown or the
    /// legacy shutdown extension — Linux `poweroff` lands here).
    /// A clean end, not a failure: the frontend lands the
    /// machine in its powered-off state.
    PoweredOff,
    /// The guest asked to reboot (SBI SRST cold/warm reboot —
    /// Linux `reboot` lands here). The frontend reloads the
    /// boot image; `cold` distinguishes the SRST reset type
    /// the guest asked for.
    Reboot { cold: bool },
    /// The guest suspended the system to RAM (SBI SUSP): all
    /// harts parked, RAM and device state preserved. The
    /// frontend polls [`SystemEmulator::poll_wake`] (advancing
    /// time meanwhile) and resumes the run on wake.
    Suspended,
    /// JIT + diff found its first disagreement and stopped
    /// the guest cleanly at the divergent instruction (not
    /// committed). The report names the hart, instruction,
    /// and differing registers with JIT vs interpreter
    /// values.
    JitDiffDiverged(Box<JitDiffDivergence>),
}

/// Result of [`SystemEmulator::run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemRunResult {
    pub outcome: SystemOutcome,
    pub steps: u64,
}

/// What a snapshot restore loaded (for the CLI's report).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotInfo {
    pub harts: usize,
    pub ram_size: u64,
    pub steps_at_save: u64,
    pub disk_path: Option<String>,
}

/// Aggregate profiling counters across all harts (see
/// [`SystemEmulator::perf_stats`]).
#[derive(Debug, Default, Clone)]
pub struct PerfStats {
    /// Instructions retired (sum of `instret` over harts).
    pub instret: u64,
    /// `decode()` calls (one per fetched instruction today).
    pub decode_calls: u64,
    /// Page translations requested (fetch + load + store + AMO).
    pub translate_calls: u64,
    /// Full page-table walks actually done (a TLB hit counts in
    /// `translate_calls` but not here).
    pub translate_walks: u64,
    /// JIT (Stage 9): blocks compiled so far.
    pub jit_compiled: u64,
    /// JIT cache hits (a compiled block was reused).
    pub jit_hits: u64,
    /// JIT blocks executed natively.
    pub jit_blocks_run: u64,
    /// Guest instructions executed natively by the JIT.
    pub jit_instrs_run: u64,
    /// Blocks the JIT declined (not IR-lowerable, or no
    /// native backend) — run by the interpreter.
    pub jit_fallbacks: u64,
    /// Native instructions checked by JIT + diff since load
    /// (all harts), including a divergent one. Fallback
    /// instructions are not counted: they are unchecked.
    pub jit_diff_checked: u64,
    /// First JIT + diff divergence since load, if any.
    pub jit_diff_divergence: Option<JitDiffDivergence>,
}

/// Options for [`SystemEmulator::run`].
#[derive(Debug, Clone, Copy)]
pub struct SystemRunOptions {
    pub max_steps: u64,
    pub trace: bool,
}

/// One hart's debugger summary (see
/// [`SystemEmulator::debug_hart_summaries`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugHartSummary {
    pub hart: usize,
    pub pc: u64,
    pub privilege: String,
    pub halted: bool,
    pub stopped: bool,
}

impl Default for SystemRunOptions {
    fn default() -> Self {
        Self {
            max_steps: 10_000_000,
            trace: false,
        }
    }
}

/// State shared between the per-hart threads in parallel mode (and
/// the sequential runner, which uses the same helpers so the two
/// modes cannot drift apart). The shared bus owns the RAM, the
/// devices and the CLINT; this struct owns only the runner-side
/// coordination: the per-hart MTIP-suppression table, the stop
/// flag, the per-hart waiting flags, and the lock that serializes
/// "all harts are waiting" time advances.
pub struct HartShared {
    /// The shared bus (RAM + devices + CLINT + HSM).
    pub bus: SharedBus,
    /// Per hart: the mtimecmp value whose timer firing was already
    /// forwarded to STIP (`u64::MAX` = none forwarded yet — a
    /// genuine mtimecmp of MAX never fires, so the sentinel cannot
    /// collide with a real forward). MTIP stays suppressed until
    /// the guest programs a different mtimecmp (see
    /// [`forward_machine_interrupt`]). Plain atomics, not a mutex:
    /// this table is read on EVERY step (see
    /// [`refresh_interrupts`]), and a lock there would tax the hot
    /// path; each hart only ever touches its own slot, and a reset
    /// rewrites the whole table while no hart runs.
    pub mtip_forwarded_mtimecmp: Vec<AtomicU64>,
    /// Set when a run ends (halt / fault / budget exhausted):
    /// hart threads check it once per step and exit promptly.
    pub stop: AtomicBool,
    /// Per hart: true while the hart is asleep in WFI.
    pub waiting: Vec<AtomicBool>,
    /// Serializes the all-waiting time advance: exactly one thread
    /// advances the time base while every running hart waits, so
    /// the advance is exactly 10,000 per round (as in sequential
    /// mode), not 10,000 per waiting hart.
    pub advance_lock: Mutex<()>,
}

impl HartShared {
    fn new(bus: SharedBus, harts: usize) -> Self {
        let mut waiting = Vec::with_capacity(harts);
        for _ in 0..harts {
            waiting.push(AtomicBool::new(false));
        }
        let mut mtip_forwarded_mtimecmp = Vec::with_capacity(harts);
        for _ in 0..harts {
            mtip_forwarded_mtimecmp.push(AtomicU64::new(u64::MAX));
        }
        Self {
            bus,
            mtip_forwarded_mtimecmp,
            stop: AtomicBool::new(false),
            waiting,
            advance_lock: Mutex::new(()),
        }
    }
}

/// Apply one queued SBI HSM hart-start request to `cpu`: the hart
/// enters S-mode at the requested address with a0 = hartid and
/// a1 = the opaque value the caller passed (the DTB address, for a
/// kernel boot). Its cycle counter is set to the current `mtime`
/// so `time` == `mtime` holds from its first step.
fn apply_start(
    cpu: &mut SystemCpu,
    hart: usize,
    start_addr: u64,
    opaque: u64,
    mtime: u64,
    ram_size: u64,
) {
    cpu.regs = [0; 32];
    cpu.fregs = [0; 32];
    cpu.pc = start_addr;
    cpu.privilege = PrivilegeMode::Supervisor;
    cpu.reservation = None;
    cpu.csrs = CsrFile::new();
    cpu.csrs.raw_write(CSR_MISA, MISA_RESET);
    cpu.csrs.apply_handoff_delegation();
    // PMP (Stage 8): this handoff enters S-mode, and with PMP
    // present an S/U access with no matching entry faults — so
    // the firmware grant (one unlocked NAPOT RWX entry over
    // all memory) goes in before the hart starts, like OpenSBI.
    cpu.csrs.apply_firmware_pmp();
    cpu.cycles = mtime;
    cpu.instret = 0;
    cpu.halted = false;
    cpu.wfi = false;
    cpu.clear_jit_diff_divergence();
    cpu.set_reg(10, hart as u64); // a0 = hartid
    cpu.set_reg(11, opaque); // a1 = opaque (DTB address)
    cpu.set_reg(2, RAM_BASE + ram_size - 16);
}

/// Step one hart once and account the retired instruction to the
/// shared time base (`mtime` is derived from the busiest hart's
/// step count, so the busiest hart sets the machine time — see
/// [`crate::bus::SharedBus`]).
fn step_one(cpu: &mut SystemCpu, bus: &SharedBus) -> StepOutcome {
    let outcome = cpu.step();
    // The step may have retired a whole chain of blocks (up to
    // CHAIN_MAX instructions, Stage 6); advance the shared clock
    // by the block count, not by 1, so `mtime` stays exact.
    bus.note_steps(cpu.hart_id, cpu.retired_this_step);
    outcome
}

/// Translate a hart's step outcome into a run outcome
/// (`Some` ends the run). Shared by the sequential and parallel
/// runners so the two modes cannot drift apart. The Ecall arm is
/// the SBI dispatch (a delegated ECALL already went to the
/// S-mode handler and is not SBI); the Ebreak arm is the proven
/// core's 0xdead halt convention (unless the guest installed its
/// own mtvec, in which case the breakpoint belongs to its handler);
/// the Interrupt arm forwards a
/// machine interrupt taken to address 0 (no M handler installed)
/// to its S-level bit and MRETs, exactly as the old sequential
/// loop did.
fn handle_step_outcome(
    cpu: &mut SystemCpu,
    outcome: StepOutcome,
    hart: usize,
    shared: &HartShared,
) -> Option<SystemOutcome> {
    match outcome {
        StepOutcome::Ran | StepOutcome::Waiting => None,
        StepOutcome::Trapped(trap) => {
            // The trap was already taken to the handler. If there
            // is no handler (pc == 0: *tvec unset), the guest is
            // lost — fail loudly, don't spin.
            if cpu.pc == 0 {
                Some(SystemOutcome::Failed(format!(
                    "hart {hart}: trap {:?} (tval {:#x}) taken to address 0 — no handler installed",
                    trap.kind, trap.tval
                )))
            } else {
                None
            }
        }
        StepOutcome::Ecall(kind) => {
            // Only an ECALL that actually trapped to M-mode is an
            // SBI call for this runner. A delegated ECALL —
            // ECALL-U with medeleg bit 8 set, as Linux/RustOS set
            // it — was already delivered to the S-mode handler at
            // stvec by take_trap, and the kernel owns it: it is a
            // syscall, not SBI. M-mode after the step means
            // firmware call; S-mode means delegated to the kernel
            // — just keep running.
            if cpu.privilege != PrivilegeMode::Machine {
                return None;
            }
            // A guest that installed its own M-mode trap handler
            // (mtvec base != 0) owns the ECALL: take_trap already
            // delivered it to that handler, and the next step runs
            // it. The runner must NOT intercept it as SBI — that
            // is what riscv-tests found (Stage 2): the tests run
            // bare-metal in M-mode with their own mtvec, and their
            // RVTEST_PASS ecall (a7=93) was swallowed by the SBI
            // dispatch, which answered SBI_ERR_NOT_SUPPORTED and
            // returned past the ecall, so the test's handler never
            // ran and every test "failed" with tohost 1337
            // (unhandled exception). SBI dispatch only applies
            // when no guest M handler exists (mtvec base == 0),
            // which is the Linux/RustOS boot shape: the kernel
            // runs in S-mode and risky itself is the firmware.
            if cpu.csrs.raw(CSR_MTVEC) & !0x3 != 0 {
                return None;
            }
            match kind {
                TrapKind::EcallS | TrapKind::EcallU => {
                    if crate::sbi::handle_sbi(cpu) {
                        // The ECALL was taken as a trap (mepc =
                        // the ECALL, MPP = the caller). Advance
                        // past it and return to the caller.
                        cpu.return_from_ecall();
                        // Power calls recorded a request instead
                        // of completing: the guest never resumes
                        // past a successful SRST/SUSP call, so
                        // the run ends with the matching outcome
                        // (the pc advance above only keeps the
                        // inspectable state sane).
                        let bus = cpu.bus.inner();
                        if let Some(req) = bus.take_power_request() {
                            return Some(match req {
                                PowerRequest::Shutdown => SystemOutcome::PoweredOff,
                                PowerRequest::ColdReboot => SystemOutcome::Reboot { cold: true },
                                PowerRequest::WarmReboot => SystemOutcome::Reboot { cold: false },
                            });
                        }
                        if bus.system_suspend().is_some() {
                            return Some(SystemOutcome::Suspended);
                        }
                        None
                    } else {
                        Some(SystemOutcome::Failed("SBI call not handled".to_string()))
                    }
                }
                _ => Some(SystemOutcome::Failed(
                    "ECALL from M-mode with no firmware".to_string(),
                )),
            }
        }
        StepOutcome::Ebreak => {
            // The proven core's halt convention: a0 = 0xdead,
            // exit code in a1 — but only when no guest M-mode
            // handler is installed. A guest that installed its
            // own mtvec owns the breakpoint: take_trap already
            // delivered it to that handler, and the next step
            // runs it (Stage 2: riscv-tests rv64mi/si-p-sbreak
            // use EBREAK as a breakpoint to test, not as a
            // halt; intercepting it here failed both tests).
            // The 0xdead check still applies first: a guest
            // with a handler that halts with a0 = 0xdead
            // still halts.
            if cpu.reg(10) == 0xdead {
                Some(SystemOutcome::Halted(cpu.reg(11) as i64))
            } else if cpu.csrs.raw(CSR_MTVEC) & !0x3 != 0 {
                None
            } else {
                Some(SystemOutcome::Failed(
                    "EBREAK (not the 0xdead halt convention)".to_string(),
                ))
            }
        }
        StepOutcome::Interrupt(cause) => {
            // The interrupt was already taken to *tvec. When there
            // is no M-mode handler (pc == 0), emulate the minimal
            // M-mode firmware (forward + MRET); otherwise the
            // guest's own handler runs — keep stepping.
            if cpu.pc == 0 && !forward_taken_machine_interrupt(cpu, shared, cause) {
                Some(SystemOutcome::Failed(format!(
                    "hart {hart}: machine interrupt {cause} with no handler installed"
                )))
            } else {
                None
            }
        }
        StepOutcome::JitDiffDiverged => Some(match cpu.jit_diff_divergence.clone() {
            Some(report) => SystemOutcome::JitDiffDiverged(Box::new(report)),
            None => {
                SystemOutcome::Failed("JIT + diff diverged but no report was stored".to_string())
            }
        }),
        StepOutcome::Halted => Some(SystemOutcome::Halted(0)),
    }
}

/// Forward a machine interrupt that the CPU already took to
/// address 0 (no M handler installed) to its S-level pending bit
/// and MRET back to the interrupted code. Returns false for an
/// interrupt this firmware cannot forward (the run then fails
/// rather than spinning on it). The MRET is correct here because
/// a trap WAS taken (mepc/MPP hold the interrupted code); the
/// proactive [`forward_machine_interrupt`] must NOT mret, because
/// no trap was taken there.
fn forward_taken_machine_interrupt(cpu: &mut SystemCpu, shared: &HartShared, cause: u64) -> bool {
    let hart = cpu.hart_id;
    match cause {
        7 => {
            // Machine timer: remember which mtimecmp this firing
            // belongs to, so the pump does not re-assert MTIP
            // until the guest programs a new timer.
            let mtimecmp = shared.bus.mtimecmp(hart);
            if let Some(slot) = shared.mtip_forwarded_mtimecmp.get(hart) {
                slot.store(mtimecmp, Ordering::Relaxed);
            }
            cpu.set_interrupt_pending(MIP_MTIP, false);
            cpu.set_interrupt_pending(MIP_STIP, true);
        }
        11 => {
            // Machine external: forward to the S-level bit.
            cpu.set_interrupt_pending(MIP_SEIP, true);
        }
        3 => {
            // Machine software: forward to the S-level bit.
            cpu.set_interrupt_pending(MIP_SSIP, true);
        }
        _ => return false,
    }
    cpu.mret();
    true
}

/// Proactively forward pending machine interrupts to S-mode
/// for a hart sitting in M-mode with mtvec == 0 (no M handler
/// installed): the machine bit is cleared and the S-level bit
/// set, so the CPU never takes the interrupt to address 0 in the
/// first place. No trap was taken here, so there is deliberately
/// NO step and NO mret — the hart simply continues at its current
/// pc with the S-level bit pending, which is exactly the state
/// the post-trap forward leaves it in (see
/// [`forward_taken_machine_interrupt`]).
///
/// MTIP is suppressed after a forward until the guest programs a
/// new mtimecmp, or the M-trap would retake forever and STI would
/// never run. The suppression also lives in
/// [`refresh_interrupts`], so the cleared MTIP is not re-asserted
/// on the next step.
fn forward_machine_interrupt(cpu: &mut SystemCpu, shared: &HartShared) {
    let hart = cpu.hart_id;
    if cpu.privilege != PrivilegeMode::Machine || cpu.csrs.raw(CSR_MTVEC) != 0 {
        return;
    }
    if cpu.csrs.raw(CSR_MIP) & MIP_MTIP != 0 {
        let cmp = shared.bus.mtimecmp(hart);
        let forwarded = shared
            .mtip_forwarded_mtimecmp
            .get(hart)
            .map(|a| a.load(Ordering::Relaxed))
            .unwrap_or(u64::MAX);
        if forwarded != cmp {
            cpu.set_interrupt_pending(MIP_MTIP, false);
            cpu.set_interrupt_pending(MIP_STIP, true);
            if let Some(slot) = shared.mtip_forwarded_mtimecmp.get(hart) {
                slot.store(cmp, Ordering::Relaxed);
            }
        }
    }
    if cpu.csrs.raw(CSR_MIP) & MIP_MEIP != 0 {
        cpu.set_interrupt_pending(MIP_MEIP, false);
        cpu.set_interrupt_pending(MIP_SEIP, true);
    }
    if cpu.csrs.raw(CSR_MIP) & MIP_MSIP != 0 {
        cpu.set_interrupt_pending(MIP_MSIP, false);
        cpu.set_interrupt_pending(MIP_SSIP, true);
    }
}

/// Refresh a hart's pending-interrupt state from the shared bus
/// before its next step: timer (lock-free, from the atomic CLINT)
/// and PLIC (only when the PLIC generation counter moved, so the
/// device mutex is not taken on every step).
fn refresh_interrupts(cpu: &mut SystemCpu, shared: &HartShared, last_plic_gen: &mut u64) {
    let hart = cpu.hart_id;
    let (meip, seip) = if shared.bus.plic_generation() != *last_plic_gen {
        *last_plic_gen = shared.bus.plic_generation();
        shared.bus.plic_irq_pending_both(hart)
    } else {
        let mip = cpu.csrs.raw(CSR_MIP);
        (mip & MIP_MEIP != 0, mip & MIP_SEIP != 0)
    };
    // MTIP is suppressed while the guest's current mtimecmp is
    // the one already forwarded to STIP (see
    // `forward_machine_interrupt`); without this, the cleared
    // MTIP would be re-asserted on every step and an M-mode hart
    // with mtvec == 0 would retake the interrupt forever.
    let forwarded = shared
        .mtip_forwarded_mtimecmp
        .get(hart)
        .map(|a| a.load(Ordering::Relaxed))
        .unwrap_or(u64::MAX);
    let mtip = shared.bus.timer_pending(hart) && forwarded != shared.bus.mtimecmp(hart);
    // STIP is LEVEL-DRIVEN from the timer (like the old pump,
    // which set `stip = timer_pending` every round) — it must
    // NOT depend on the MTIP forward. The RustOS kernel never
    // sets MIE.MTIE (it enables the timer via sie.STIE only), so
    // MTIP is never taken and the forward never runs; without a
    // level-driven STIP the tick never reaches S-mode and the boot
    // hart idles in WFI forever after "scheduler live" (the
    // round-11 boot stall: 2B steps, no prompt, pc in the idle
    // loop). The SBI set_timer handler clears STIP when the guest
    // re-arms, and this re-asserts it only once the new deadline
    // passes — the same contract the old pump had.
    let stip = shared.bus.timer_pending(hart);
    let msip = shared.bus.clint().msip(hart) != 0;
    cpu.set_interrupt_pending(MIP_MTIP, mtip);
    cpu.set_interrupt_pending(MIP_STIP, stip);
    cpu.set_interrupt_pending(MIP_MSIP, msip);
    cpu.set_interrupt_pending(MIP_MEIP, meip);
    cpu.set_interrupt_pending(MIP_SEIP, seip);
}

/// Are all currently-started harts asleep in WFI? Used by a
/// waiting hart to decide whether to advance the time base (the
/// all-waiting advance): with nobody stepping, the clock would
/// otherwise never move and a timer could never wake a sleeper.
/// HSM-suspended harts count as waiting participants: if every
/// hart is suspended or WFI-waiting, time still advances so a
/// suspended hart's timer wake can fire.
fn all_running_waiting(shared: &HartShared) -> bool {
    let n = shared.waiting.len();
    let mut any_alive = false;
    for hart in 0..n {
        match shared.bus.hart_state(hart) {
            HartState::Started => {
                any_alive = true;
                if !shared.waiting[hart].load(Ordering::Relaxed) {
                    return false;
                }
            }
            HartState::Suspended => {
                any_alive = true;
            }
            HartState::Stopped => {}
        }
    }
    any_alive
}

/// Is a wake interrupt pending for an HSM-suspended hart?
/// The SBI hart_suspend wake condition mirrors WFI: an
/// interrupt that is both pending and enabled (mip & mie),
/// regardless of the global interrupt-enable bits. The
/// caller refreshes mip first (pump / refresh_interrupts).
fn hart_wake_pending(cpu: &SystemCpu) -> bool {
    cpu.csrs.raw(CSR_MIP) & cpu.csrs.raw(CSR_MIE) != 0
}

/// Claim a batch of shared steps for one hart thread: the
/// returned count is at most `remaining` and at most
/// `BATCH_STEPS`, and the shared total advances by exactly the
/// claimed amount, so `--max-instructions` keeps total-step
/// semantics across threads.
fn claim_batch(shared_total: &AtomicU64, remaining: u64) -> u64 {
    const BATCH_STEPS: u64 = 4096;
    let want = remaining.min(BATCH_STEPS);
    loop {
        let cur = shared_total.load(Ordering::Relaxed);
        if cur >= remaining {
            return 0;
        }
        let take = want.min(remaining - cur);
        match shared_total.compare_exchange_weak(
            cur,
            cur + take,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return take,
            Err(_) => continue,
        }
    }
}

/// One hart's loop in parallel mode. `cpu` is this hart's CPU
/// (owned by the thread for the whole chunk); `shared` is the
/// runner coordination; `shared_total`/`budget` are the batched
/// step budget; `result` is the first-wins run-outcome slot.
/// Returns the hart's final state (halted / failed / out of
/// budget / still running when stopped by another hart).
fn hart_thread_loop(
    cpu: &mut SystemCpu,
    shared: &HartShared,
    shared_total: &AtomicU64,
    budget: u64,
    result: &Mutex<Option<SystemOutcome>>,
) {
    let hart = cpu.hart_id;
    let mut last_plic_gen = shared.bus.plic_generation();
    let mut my_budget: u64 = 0;
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        // Apply a queued HSM start for this hart before its
        // next step (a start can arrive while the hart runs).
        if let Some((start_addr, opaque)) = shared.bus.take_hart_start_req(hart) {
            let mtime = shared.bus.mtime();
            let ram_size = shared.bus.ram_size();
            apply_start(cpu, hart, start_addr, opaque, mtime, ram_size);
        }
        if shared.bus.hart_state(hart) == HartState::Suspended {
            // HSM-suspended: park until a wake interrupt
            // (mip & mie), refreshing mip in slices. Counts
            // as waiting so the all-waiting advance moves
            // time toward a timer wake. No budget is claimed
            // while parked.
            shared.waiting[hart].store(true, Ordering::Relaxed);
            refresh_interrupts(cpu, shared, &mut last_plic_gen);
            if hart_wake_pending(cpu) {
                if let Some(record) = shared.bus.wake_hart(hart) {
                    if record.non_retentive {
                        let mtime = shared.bus.mtime();
                        let ram_size = shared.bus.ram_size();
                        apply_start(
                            cpu,
                            hart,
                            record.resume_addr,
                            record.opaque,
                            mtime,
                            ram_size,
                        );
                    }
                }
                shared.waiting[hart].store(false, Ordering::Relaxed);
                cpu.cycles = shared.bus.mtime();
                continue;
            }
            if all_running_waiting(shared) {
                if let Ok(_guard) = shared.advance_lock.try_lock() {
                    shared.bus.advance_time(10_000);
                }
            }
            std::thread::sleep(Duration::from_micros(100));
            continue;
        }
        if shared.bus.hart_state(hart) != HartState::Started {
            // Not started yet (or stopped by the guest): idle
            // briefly and re-check; the supervisor spawns this
            // hart's thread only once it starts, but a hart can
            // also be stopped again by SBI HSM.
            std::thread::sleep(Duration::from_micros(100));
            continue;
        }
        if my_budget == 0 {
            my_budget = claim_batch(shared_total, budget);
            if my_budget == 0 {
                return;
            }
        }
        refresh_interrupts(cpu, shared, &mut last_plic_gen);
        forward_machine_interrupt(cpu, shared);
        if shared.bus.hart_state(hart) != HartState::Started {
            continue;
        }
        if cpu.wfi {
            shared.waiting[hart].store(true, Ordering::Relaxed);
            // Sleep in 100 us slices and re-check: an interrupt
            // (timer, UART, IPI) or a stop wakes the hart. When
            // every running hart waits, advance the time base so
            // a timer can fire.
            let mut slept = 0u32;
            while cpu.wfi && !shared.stop.load(Ordering::Relaxed) {
                if all_running_waiting(shared) {
                    // Exactly one thread advances the time base
                    // (the lock serializes it); the next loop
                    // iteration re-checks the timer.
                    if let Ok(_guard) = shared.advance_lock.try_lock() {
                        shared.bus.advance_time(10_000);
                    }
                }
                std::thread::sleep(Duration::from_micros(100));
                slept += 1;
                if slept >= 100 {
                    // Re-check interrupts every ~10 ms even
                    // without a wake, so a missed wake cannot
                    // park the hart forever.
                    break;
                }
                refresh_interrupts(cpu, shared, &mut last_plic_gen);
                // Wake promptly: `cpu.wfi` only clears when the CPU
                // steps, so a pending interrupt would otherwise
                // wait out the full ~10 ms sleep. Any mip bit set
                // is a conservative wake — the outer loop steps,
                // and if nothing is actually enabled the CPU
                // re-enters WFI immediately. (Without this, a guest
                // that idles in WFI between virtio completions ran
                // at half speed: every completion waited up to
                // 10 ms for the periodic re-check.)
                if cpu.csrs.raw(CSR_MIP)
                    & (MIP_MTIP | MIP_MSIP | MIP_MEIP | MIP_STIP | MIP_SSIP | MIP_SEIP)
                    != 0
                {
                    break;
                }
            }
            shared.waiting[hart].store(false, Ordering::Relaxed);
            // Keep the hart's cycle count in step with `mtime` so
            // a deadline computed from `time` does not land in the
            // past the moment it wakes (same resync as the
            // sequential loop).
            cpu.cycles = shared.bus.mtime();
            // The WFI wait itself does not retire an
            // instruction; loop around and step (or sleep again).
            continue;
        }
        let outcome = step_one(cpu, &shared.bus);
        // A step may have retired a whole block; spend the block
        // count from this hart's claimed budget (saturating — a
        // trap on the last claimed instruction must not underflow).
        my_budget = my_budget.saturating_sub(cpu.retired_this_step);
        if let Some(run_outcome) = handle_step_outcome(cpu, outcome, hart, shared) {
            let mut slot = result.lock().unwrap();
            if slot.is_none() {
                *slot = Some(run_outcome);
            }
            shared.stop.store(true, Ordering::Relaxed);
            return;
        }
    }
}

pub struct SystemEmulator {
    /// Hart 0 — the field the GUI and tests have always used.
    pub cpu: SystemCpu,
    /// Harts 1..N-1, in hart order.
    pub extra_cpus: Vec<SystemCpu>,
    pub ram_size: u64,
    /// Address of the DTB built for a Linux boot, if any.
    pub dtb_addr: Option<u64>,
    /// Runner-side coordination shared with the per-hart
    /// threads in parallel mode (MTIP-suppression table, stop
    /// flag, waiting flags, time-advance lock). The shared bus
    /// itself lives inside it (`shared.bus`); the CPUs hold their
    /// own clones of the same `SharedBus`.
    shared: Arc<HartShared>,
    /// Run one OS thread per hart (`run_parallel`) instead of
    /// stepping the harts round-robin on the calling thread.
    /// Default false — single-threaded stays the default until
    /// the threaded path proves itself faster AND correct.
    parallel: bool,
    /// Execution engine for bulk runs: interpreter by
    /// default, optional JIT, or JIT + diff lockstep
    /// checking.
    engine: ExecutionEngine,
    /// Snapshot checkpoint: (retired instructions, file path).
    /// When the sequential run's step count reaches `at`, the
    /// run saves a snapshot to the path and stops with
    /// [`SystemOutcome::Snapshotted`]. Sequential mode only (see
    /// [`SystemEmulator::run`]).
    snapshot_checkpoint: Option<(u64, String)>,
    /// tohost address for riscv-tests style guests (see
    /// [`Self::set_tohost`]): when armed, the sequential runner
    /// polls this RAM word after every hart step and stops with
    /// [`SystemOutcome::Tohost`] as soon as it becomes nonzero.
    /// `None` (the default) means no polling at all.
    tohost_addr: Option<u64>,
    /// Diagnostic stall detector (`--dump-on-stall N`, sequential
    /// mode only): when the aggregate `instret` over all harts has
    /// not changed for this many consecutive hart-step checks, dump
    /// the machine state (see [`SystemEmulator::stall_dump`]) to
    /// stderr and end the run as `Failed`. `None` (the default)
    /// disables it; the check costs nothing then. Set with
    /// [`SystemEmulator::set_dump_on_stall`] — a setter, not a
    /// `SystemRunOptions` field, so existing option literals
    /// (CLI, GUI, tests) keep compiling.
    dump_on_stall: Option<u64>,
    /// Path the virtio-blk disk image was loaded from, if any —
    /// recorded in snapshots so a restore can demand the same
    /// disk (see [`crate::snapshot`]).
    disk_path: Option<String>,
    /// Last PLIC generation the sequential pump saw (see
    /// [`SystemEmulator::pump`]): the PLIC bits are recomputed
    /// from the bus only when the generation moved, so a quiet
    /// PLIC costs no device-mutex lock per round. Starts at
    /// `u64::MAX` so the first pump always recomputes.
    last_plic_gen: u64,
    /// ISA profile advertised in the DTB (see
    /// [`crate::dtb::IsaProfile`]). Default Full.
    isa_profile: crate::dtb::IsaProfile,
}

impl SystemEmulator {
    /// One hart, `ram_size` bytes of RAM.
    pub fn new(ram_size: u64) -> Self {
        Self::with_harts(ram_size, 1)
    }

    /// `harts` CPUs sharing one bus/devices (1..=16; values outside
    /// that range clamp to it, matching the CLI/GUI/snapshot limits
    /// and the CLINT's 32-bit MSIP mask). Hart 0 starts; harts
    /// 1..N-1 are stopped until the guest starts them with SBI HSM
    /// hart-start.
    pub fn with_harts(ram_size: u64, harts: usize) -> Self {
        let harts = harts.clamp(1, 16);
        let shared_bus = SharedBus::with_harts(ram_size, harts);
        let shared = Arc::new(HartShared::new(shared_bus.clone(), harts));
        let mut cpu0 = Cpu::new(Sv39Memory::new(shared_bus.clone()));
        cpu0.hart_id = 0;
        let mut extra = Vec::with_capacity(harts - 1);
        for i in 1..harts {
            let mut c = Cpu::new(Sv39Memory::new(shared_bus.clone()));
            c.hart_id = i;
            extra.push(c);
        }
        Self {
            cpu: cpu0,
            extra_cpus: extra,
            ram_size,
            dtb_addr: None,
            shared,
            parallel: false,
            engine: ExecutionEngine::Interpreter,
            snapshot_checkpoint: None,
            tohost_addr: None,
            dump_on_stall: None,
            disk_path: None,
            last_plic_gen: u64::MAX,
            isa_profile: crate::dtb::IsaProfile::Full,
        }
    }

    /// A system emulator with the default RAM size and one
    /// hart — the shape the CLI and GUI start from before
    /// applying machine configuration.
    pub fn with_default_ram() -> Self {
        Self::new(RAM_SIZE_DEFAULT)
    }

    /// A system emulator with the default RAM size and the
    /// given hart count.
    pub fn with_default_ram_harts(harts: usize) -> Self {
        Self::with_harts(RAM_SIZE_DEFAULT, harts)
    }

    /// Number of harts in this emulator.
    pub fn hart_count(&self) -> usize {
        1 + self.extra_cpus.len()
    }

    /// Mutable access to hart `hart`'s CPU (0 = `self.cpu`).
    fn cpu_for(&mut self, hart: usize) -> &mut SystemCpu {
        if hart == 0 {
            &mut self.cpu
        } else {
            &mut self.extra_cpus[hart - 1]
        }
    }

    /// Running state of hart `hart` (from the shared bus).
    fn hart_state(&self, hart: usize) -> HartState {
        self.shared.bus.hart_state(hart)
    }

    /// Enable or disable parallel mode: one OS thread per hart
    /// instead of round-robin stepping on the calling thread.
    /// Single-threaded stays the default until the threaded path
    /// proves itself faster AND correct.
    pub fn set_parallel(&mut self, parallel: bool) {
        self.parallel = parallel;
    }

    /// Set the execution engine for bulk runs. Takes effect
    /// in the next `run()` (live switching between chunks is
    /// therefore safe, guest state carried over); single-
    /// stepping (`step_hart`) and tracing never use the JIT
    /// because blocks are off there anyway. Switching engine
    /// does not clear the JIT + diff checked count or last
    /// divergence — those are since-load evidence, cleared
    /// by load/reset/restore.
    pub fn set_engine(&mut self, engine: ExecutionEngine) {
        self.engine = engine;
    }

    /// The configured execution engine for bulk runs.
    pub fn engine(&self) -> ExecutionEngine {
        self.engine
    }

    /// Enable or disable the plain JIT (Stage 9, `--jit`):
    /// compatibility wrapper over [`Self::set_engine`].
    pub fn set_jit(&mut self, jit: bool) {
        self.engine = if jit {
            ExecutionEngine::Jit
        } else {
            ExecutionEngine::Interpreter
        };
    }

    /// Is native JIT execution requested (plain JIT or
    /// JIT + diff)?
    pub fn is_jit(&self) -> bool {
        self.engine.uses_jit()
    }

    /// Is JIT + diff lockstep checking requested?
    pub fn is_jit_diff(&self) -> bool {
        self.engine.is_diff()
    }

    /// Derive every hart's block/JIT/diff flags from the
    /// configured engine for a bulk run.
    fn apply_engine_flags(&mut self, blocks: bool) {
        self.cpu.block_enabled = blocks;
        self.cpu.jit_enabled = self.engine.uses_jit();
        self.cpu.jit_diff_enabled = self.engine.is_diff();
        for c in &mut self.extra_cpus {
            c.block_enabled = blocks;
            c.jit_enabled = self.engine.uses_jit();
            c.jit_diff_enabled = self.engine.is_diff();
        }
    }

    /// Is parallel mode enabled?
    pub fn is_parallel(&self) -> bool {
        self.parallel
    }

    /// Arm (or clear, with `None`) the diagnostic stall detector:
    /// in sequential mode, if the aggregate `instret` over all
    /// harts does not change for `steps` consecutive hart-steps,
    /// the run dumps the machine state to stderr and ends as
    /// `Failed("dump-on-stall: ...")`. This catches the frozen-
    /// `instret` shapes — a hart parked in WFI with nothing armed
    /// to wake it, or a trap/interrupt loop that never retires —
    /// and the dump carries the evidence that separates them
    /// (pc/wfi, CSR `time` vs `mtime`/`mtimecmp`, mip/mie/sie,
    /// the bytes at pc and the Sv39 PTE chain for pc). It does
    /// NOT catch a busy loop (e.g. a spinning `__delay`): that
    /// retires instructions, so `instret` advances. Parallel mode
    /// rejects the detector (see [`SystemEmulator::run`]): its
    /// interleaving is nondeterministic, and a stall hunt wants
    /// the deterministic runner anyway.
    /// A setter, not a `SystemRunOptions` field, so existing
    /// option literals (CLI, GUI, tests) keep compiling.
    pub fn set_dump_on_stall(&mut self, steps: Option<u64>) {
        self.dump_on_stall = steps.filter(|&n| n > 0);
    }

    /// Aggregate retired instructions over all harts.
    fn total_instret(&self) -> u64 {
        std::iter::once(&self.cpu)
            .chain(self.extra_cpus.iter())
            .map(|c| c.instret)
            .fold(0u64, u64::wrapping_add)
    }

    /// One stall-detector check (see `set_dump_on_stall`): compare
    /// the aggregate `instret` against `last`; a change resets
    /// `count`, otherwise `count` grows by one hart-step check.
    /// At the armed limit, dump to stderr and return the `Failed`
    /// result for the caller to return. `steps` is the run's
    /// current retired-instruction count, carried into the result.
    /// Called after a retiring step and from the HSM-suspended
    /// branch (a parked hart is a frozen-instret shape too);
    /// stopped harts are not checked.
    fn stall_check(&self, last: &mut u64, count: &mut u64, steps: u64) -> Option<SystemRunResult> {
        let limit = self.dump_on_stall?;
        let now = self.total_instret();
        if now != *last {
            *last = now;
            *count = 0;
            return None;
        }
        *count += 1;
        if *count < limit {
            return None;
        }
        eprint!("{}", self.stall_dump(*count));
        self.dump_all_regs();
        Some(SystemRunResult {
            outcome: SystemOutcome::Failed(format!(
                "dump-on-stall: aggregate instret unchanged for {count} hart-steps (dump above)"
            )),
            steps,
        })
    }

    /// Format the stall dump: one block per hart (pc, privilege,
    /// wfi, instret, cycles, CSR `time`, `mtime`/`mtimecmp`,
    /// mip/mie/sie/sip, mstatus/sstatus, satp, trap CSRs), the
    /// bytes at the translated pc, and the Sv39 PTE chain for pc
    /// (walked by hand over RAM snapshots — no A/D-bit writes, no
    /// TLB/translate-counter side effects, unlike a fetch).
    pub fn stall_dump(&self, steps_without_instret: u64) -> String {
        use std::fmt::Write as _;
        let bus = &self.shared.bus;
        let mtime = bus.mtime();
        let mut out = String::new();
        let _ = writeln!(
            out,
            "dump-on-stall: aggregate instret unchanged for {steps_without_instret} hart-steps; mtime={mtime} ({mtime:#x})"
        );
        for hart in 0..self.hart_count() {
            let cpu = if hart == 0 {
                &self.cpu
            } else {
                &self.extra_cpus[hart - 1]
            };
            let csr = |n: u16| cpu.csrs.read(n, cpu.cycles, cpu.instret, cpu.time_value());
            let _ = writeln!(
                out,
                "hart {hart}: state={:?} pc={:#018x} priv={:?} wfi={} instret={} cycles={} time={} mtimecmp={:#x} timer_pending={} mtip_forwarded_mtimecmp={:#x}",
                bus.hart_state(hart),
                cpu.pc,
                cpu.privilege,
                cpu.wfi,
                cpu.instret,
                cpu.cycles,
                cpu.time_value(),
                bus.mtimecmp(hart),
                bus.timer_pending(hart),
                self.shared.mtip_forwarded_mtimecmp[hart].load(Ordering::Relaxed),
            );
            let _ = writeln!(
                out,
                "  mip={:#x} mie={:#x} sie={:#x} sip={:#x} mstatus={:#x} sstatus={:#x} satp={:#018x}",
                csr(CSR_MIP),
                csr(CSR_MIE),
                csr(CSR_SIE),
                csr(CSR_SIP),
                csr(CSR_MSTATUS),
                csr(CSR_SSTATUS),
                csr(CSR_SATP),
            );
            let _ = writeln!(
                out,
                "  mepc={:#018x} mcause={:#x} mtval={:#x} sepc={:#018x} scause={:#x} stval={:#x}",
                csr(CSR_MEPC),
                csr(CSR_MCAUSE),
                csr(CSR_MTVAL),
                csr(CSR_SEPC),
                csr(CSR_SCAUSE),
                csr(CSR_STVAL),
            );
            out.push_str(&self.pc_bytes_and_pte_chain(cpu));
        }
        out
    }

    /// Bytes at pc (translated) plus the Sv39 PTE chain for pc,
    /// for [`SystemEmulator::stall_dump`]. Bare mode / M-mode:
    /// PA = VA, no chain. A broken chain stops at the level that
    /// broke and says why, mirroring `Sv39Memory::translate`.
    fn pc_bytes_and_pte_chain(&self, cpu: &SystemCpu) -> String {
        use std::fmt::Write as _;
        let bus = &self.shared.bus;
        let va = cpu.pc;
        let satp = cpu.csrs.raw(CSR_SATP);
        let mut out = String::new();
        let pa = if cpu.privilege == PrivilegeMode::Machine || (satp >> 60) & 0xf != 8 {
            let _ = writeln!(out, "  pc translation: identity (bare/M-mode), pa={va:#x}");
            Some(va)
        } else if rv_core::sext(va, 39) != va {
            let _ = writeln!(out, "  pc translation: non-canonical Sv39 va {va:#x}");
            None
        } else {
            let mut pte_addr = (satp & 0x0000_00ff_ffff_ffff) * 4096;
            let vpn = [(va >> 12) & 0x1ff, (va >> 21) & 0x1ff, (va >> 30) & 0x1ff];
            let mut pa = None;
            for level in (0..=2usize).rev() {
                let addr = pte_addr + vpn[level] * 8;
                let Some(bytes) = bus.ram_snapshot(addr, 8) else {
                    let _ = writeln!(out, "  pte L{level} @{addr:#x}: outside RAM");
                    break;
                };
                let pte = u64::from_le_bytes(bytes.try_into().unwrap());
                let (v, r, w, x, u, a, d) = (
                    pte & 1 != 0,
                    pte & 2 != 0,
                    pte & 4 != 0,
                    pte & 8 != 0,
                    pte & 16 != 0,
                    pte & 64 != 0,
                    pte & 128 != 0,
                );
                let _ = writeln!(
                    out,
                    "  pte L{level} @{addr:#x} vpn={} pte={pte:#018x} V={v} R={r} W={w} X={x} U={u} A={a} D={d}",
                    vpn[level]
                );
                if !v || (!r && w) {
                    let _ = writeln!(out, "  pc translation: invalid PTE at L{level}");
                    break;
                }
                let ppn = (pte >> 10) & 0x00ff_ffff_ffff;
                if r || x {
                    pa = Some(match level {
                        2 => ((ppn & !0x3ffff) << 12) | (va & 0x3fff_ffff),
                        1 => ((ppn & !0x1ff) << 12) | (va & 0x1f_ffff),
                        _ => (ppn << 12) | (va & 0xfff),
                    });
                    let _ = writeln!(
                        out,
                        "  pc translation: leaf L{level}, pa={:#x}",
                        pa.unwrap()
                    );
                    break;
                }
                if level == 0 {
                    let _ = writeln!(out, "  pc translation: non-leaf PTE at L0");
                    break;
                }
                pte_addr = ppn * 4096;
            }
            pa
        };
        if let Some(pa) = pa {
            // 4 bytes before pc through 8 after: the settling
            // evidence for a wrong-fetch/aliasing stall is the
            // instruction word the hart is stuck on (and its
            // predecessor, in case pc is one instruction late).
            for (label, addr) in [("pa-4", pa.wrapping_sub(4)), ("pa", pa)] {
                match bus.ram_snapshot(addr, 8) {
                    Some(b) => {
                        let word = u32::from_le_bytes(b[..4].try_into().unwrap());
                        let _ = writeln!(
                            out,
                            "  bytes {label} @{addr:#x}: {b:02x?} word={word:#010x}"
                        );
                    }
                    None => {
                        let _ = writeln!(out, "  bytes {label} @{addr:#x}: outside RAM");
                    }
                }
            }
        }
        out
    }

    /// PCs of all harts, in hart order (for `--dump-regs` and
    /// failure reports).
    pub fn hart_pcs(&self) -> Vec<u64> {
        let mut pcs = vec![self.cpu.pc];
        pcs.extend(self.extra_cpus.iter().map(|c| c.pc));
        pcs
    }

    /// Per-hart debugger summaries (GUI stage 4 hart picker):
    /// pc, privilege, halted, and whether the hart is stopped
    /// (not yet started via SBI HSM), in hart order.
    pub fn debug_hart_summaries(&self) -> Vec<DebugHartSummary> {
        std::iter::once(&self.cpu)
            .chain(self.extra_cpus.iter())
            .enumerate()
            .map(|(hart, cpu)| DebugHartSummary {
                hart,
                pc: cpu.pc,
                privilege: format!("{:?}", cpu.privilege),
                halted: cpu.halted,
                stopped: self.hart_state(hart) == HartState::Stopped,
            })
            .collect()
    }

    /// Set the block-loop / JIT execution flags on every hart
    /// directly (GUI stage 4). The debugger runs with both off
    /// while breakpoints or watchpoints are armed: a chained
    /// block (or a JIT block) can retire straight through a
    /// breakpoint pc without the pc ever being observed at a
    /// step boundary, so exact stops need one instruction per
    /// step. JIT + diff is off here too — exact stepping is
    /// interpreter execution, so there is no native result to
    /// check. `run()` re-derives the flags from the
    /// configured engine on the next bulk run, so this never
    /// leaks into normal execution.
    pub fn set_debug_execution(&mut self, blocks: bool, jit: bool) {
        self.cpu.block_enabled = blocks;
        self.cpu.jit_enabled = jit;
        self.cpu.jit_diff_enabled = false;
        for c in &mut self.extra_cpus {
            c.block_enabled = blocks;
            c.jit_enabled = jit;
            c.jit_diff_enabled = false;
        }
    }

    /// Aggregate profiling counters across all harts (for
    /// `--stats`): retired instructions, `decode()` calls, page
    /// translations requested, and page-table walks actually
    /// done (the gap is the TLB hit count once a TLB is present).
    pub fn perf_stats(&self) -> PerfStats {
        let mut s = PerfStats::default();
        for cpu in std::iter::once(&self.cpu).chain(self.extra_cpus.iter()) {
            s.instret += cpu.instret;
            s.decode_calls += cpu.decode_calls;
            let (calls, walks) = cpu.bus.translate_stats();
            s.translate_calls += calls;
            s.translate_walks += walks;
            let js = cpu.jit_cache.stats();
            s.jit_compiled += js.compiled;
            s.jit_hits += js.hits;
            s.jit_blocks_run += js.blocks_run;
            s.jit_instrs_run += js.instrs_run;
            s.jit_fallbacks += js.fallbacks;
            s.jit_diff_checked += cpu.jit_diff_checked;
            if s.jit_diff_divergence.is_none() {
                s.jit_diff_divergence = cpu.jit_diff_divergence.clone();
            }
        }
        s
    }

    /// Load a bare-metal ELF: segments to their physical addresses,
    /// BSS zeroed, CPU reset to M-mode, PC = entry, SP = top of RAM.
    /// No delegation: reset leaves medeleg/mideleg at 0. Only hart
    /// 0 is started; the others are reset to stopped.
    pub fn load_elf(&mut self, data: &[u8]) -> Result<LoadInfo, LoadError> {
        let (entry, segments) = parse_elf(data)?;
        if segments.is_empty() {
            return Err(LoadError::BadElf("no PT_LOAD segments"));
        }
        self.write_segments(data, &segments)?;
        self.reset_cpu(entry);
        Ok(LoadInfo { entry, segments })
    }

    /// Write PT_LOAD segments into RAM: file bytes, then BSS zeroing
    /// for `mem_size` past `file_size`. Shared by the bare-metal
    /// and Linux-kernel ELF paths — only the addresses differ (the
    /// kernel path relocates first, see
    /// [`relocate_linux_kernel_elf`]).
    fn write_segments(&mut self, data: &[u8], segments: &[Segment]) -> Result<(), LoadError> {
        for seg in segments {
            if seg.file_size > 0 {
                let off = seg.file_offset as usize;
                let len = seg.file_size as usize;
                let bytes = &data[off..off + len];
                if !self.shared.bus.write_ram(seg.paddr, bytes) {
                    return Err(LoadError::SegmentOutOfRam);
                }
            }
            if seg.mem_size > seg.file_size {
                let bss_addr = seg.paddr + seg.file_size;
                if !self
                    .shared
                    .bus
                    .zero_ram(bss_addr, seg.mem_size - seg.file_size)
                {
                    return Err(LoadError::SegmentOutOfRam);
                }
            }
        }
        Ok(())
    }

    /// ELF load for a Linux kernel: like `load_elf`, but a vmlinux's
    /// segments/entry are relocated from kernel-virtual offsets to
    /// physical RAM first (see [`relocate_linux_kernel_elf`]).
    /// Bare-metal kernels already use absolute physical addresses,
    /// so relocation leaves them untouched.
    fn load_kernel_elf(&mut self, data: &[u8]) -> Result<LoadInfo, LoadError> {
        let (entry, segments) = parse_elf(data)?;
        if segments.is_empty() {
            return Err(LoadError::BadElf("no PT_LOAD segments"));
        }
        let (entry, segments) = relocate_linux_kernel_elf(entry, segments);
        self.write_segments(data, &segments)?;
        self.reset_cpu(entry);
        Ok(LoadInfo { entry, segments })
    }

    /// Load a flat binary at `addr` and jump to it.
    pub fn load_binary(&mut self, data: &[u8], addr: u64) -> bool {
        if !self.shared.bus.write_ram(addr, data) {
            return false;
        }
        self.reset_cpu(addr);
        true
    }

    /// Load a disk image for virtio-blk (slot 0).
    pub fn load_disk(&mut self, image: Vec<u8>) {
        self.shared.bus.load_disk(image);
    }

    /// The virtio-net device MAC (slot 3).
    pub fn net_mac(&self) -> [u8; 6] {
        self.shared.bus.net_mac()
    }

    /// Set the virtio-net device MAC (slot 3), before the guest
    /// reads it at bring-up (`--net-mac`). A snapshot restore
    /// overrides this with the snapshot's MAC.
    pub fn set_net_mac(&mut self, mac: [u8; 6]) {
        self.shared.bus.set_net_mac(mac);
    }

    /// Set the virtio-net backend (slot 3), before the guest
    /// runs (`--net-backend`). A snapshot restore overrides
    /// this with the snapshot's backend.
    /// Set the ISA profile advertised in the DTB built for a
    /// Linux boot. Must be set before `load_linux_kernel`.
    pub fn set_isa_profile(&mut self, profile: crate::dtb::IsaProfile) {
        self.isa_profile = profile;
    }

    /// Select the virtio-net backend (gateway or loopback);
    /// the GUI Hardware pane and CLI `--net-backend` both
    /// land here before the guest boots.
    pub fn set_net_backend(&mut self, backend: crate::virtio::NetBackend) {
        self.shared.bus.set_net_backend(backend);
    }

    /// Set the virtio-snd backend (slot 5), before the guest
    /// runs (`--sound-backend`). A snapshot restore overrides
    /// this with the snapshot's backend.
    pub fn set_sound_backend(&mut self, backend: crate::virtio::SoundBackend) {
        self.shared.bus.set_sound_backend(backend);
    }

    /// Load a Linux kernel plus an optional initrd, build a DTB, and
    /// set up the boot registers (a0 = hartid 0, a1 = DTB address).
    /// `bootargs` is the kernel command line.
    ///
    /// The kernel may be an ELF (vmlinux) or a flat RISC-V Image
    /// binary (Debian's riscv64 kernels ship as PE/EFI-stubbed
    /// Images — the Image header magic `RSC\x05` at offset 0x38 is
    /// detected and the file is loaded flat at 0x80200000). A
    /// vmlinux ELF is relocated from kernel-virtual offsets to
    /// physical RAM (see [`relocate_linux_kernel_elf`]); the image
    /// must end below the DTB/initrd reservation at the top of RAM.
    /// Either way the kernel is entered in S-mode, as if handed off
    /// by SBI firmware (OpenSBI): a bare-metal ELF loaded with
    /// `load_elf` starts in M-mode instead.
    pub fn load_linux_kernel(
        &mut self,
        kernel: &[u8],
        initrd: Option<&[u8]>,
        bootargs: &str,
    ) -> Result<LoadInfo, LoadError> {
        let info = match self.load_kernel_elf(kernel) {
            Ok(info) => info,
            Err(_) if is_flat_image(kernel) => {
                // Flat Image: load at 0x80200000 (RAM_BASE + 0x200000).
                let addr = KERNEL_FLAT_LOAD;
                if !self.shared.bus.write_ram(addr, kernel) {
                    return Err(LoadError::SegmentOutOfRam);
                }
                self.reset_cpu(addr);
                LoadInfo {
                    entry: addr,
                    segments: vec![Segment {
                        paddr: addr,
                        file_offset: 0,
                        file_size: kernel.len() as u64,
                        mem_size: kernel.len() as u64,
                    }],
                }
            }
            Err(e) => return Err(e),
        };
        // The DTB (and the initrd, when present) live at the top of
        // RAM; the kernel image must not reach them, or the DTB /
        // initrd write below would silently overwrite kernel bytes.
        // A relocated vmlinux is ~30-40 MiB and ends far below the
        // DTB at 1 MiB below the top of RAM, but check it instead
        // of assuming it.
        let dtb_addr = RAM_BASE + self.ram_size - DTB_OFFSET_FROM_TOP;
        let reserved_start = match &initrd {
            Some(initrd) => dtb_addr
                .checked_sub(initrd.len() as u64)
                .ok_or(LoadError::SegmentOutOfRam)?,
            None => dtb_addr,
        };
        if info
            .segments
            .iter()
            .any(|seg| seg.paddr.saturating_add(seg.mem_size) > reserved_start)
        {
            return Err(LoadError::SegmentOutOfRam);
        }
        // Initrd goes just below the DTB.
        let mut initrd_range = None;
        if let Some(initrd) = initrd {
            let start = reserved_start;
            if !self.shared.bus.write_ram(start, initrd) {
                return Err(LoadError::SegmentOutOfRam);
            }
            initrd_range = Some((start, start + initrd.len() as u64));
        }
        let dtb = crate::dtb::build_dtb_profile(
            self.ram_size,
            bootargs,
            initrd_range,
            self.hart_count(),
            self.isa_profile,
        );
        if !self.shared.bus.write_ram(dtb_addr, &dtb) {
            return Err(LoadError::SegmentOutOfRam);
        }
        self.cpu.set_reg(10, 0); // a0 = hartid
        self.cpu.set_reg(11, dtb_addr); // a1 = DTB
                                        // Firmware handoff: the kernel runs in S-mode, not M-mode.
                                        // Like OpenSBI, delegate to S the exceptions S-mode can handle
                                        // and the supervisor interrupts.
        self.cpu.csrs.apply_handoff_delegation();
        // PMP (Stage 8): grant S/U access to all memory before
        // entering S-mode (see apply_start above) — without it
        // the kernel's first S-mode access would fault, since
        // PMP denies S/U accesses with no matching entry.
        self.cpu.csrs.apply_firmware_pmp();
        self.cpu.privilege = PrivilegeMode::Supervisor;
        self.dtb_addr = Some(dtb_addr);
        Ok(info)
    }

    /// Reset hart 0 to `entry` (M-mode, fresh CSRs, SP = top of
    /// RAM) and reset every other hart to stopped with fresh state,
    /// so a second load after a run starts clean. Also resets the
    /// bus hart states and clears any queued HSM start requests.
    fn reset_cpu(&mut self, entry: u64) {
        self.cpu.regs = [0; 32];
        self.cpu.fregs = [0; 32];
        self.cpu.pc = entry;
        self.cpu.privilege = PrivilegeMode::Machine;
        self.cpu.reservation = None;
        self.cpu.csrs = CsrFile::new();
        self.cpu.csrs.raw_write(CSR_MISA, MISA_RESET);
        // PMP (Stage 8): this emulator IS the M-mode firmware,
        // and a reset hart starts from the firmware state — so
        // the firmware PMP grant goes in here, not only at the
        // kernel handoff. Without it, any payload that drops
        // itself to S-mode (the hello demo does exactly that:
        // it writes mstatus and mrets to S-mode before its
        // first SBI call) would fault on its first S-mode
        // fetch, because an all-OFF PMP denies S/U. A payload
        // that wants a tighter PMP can rewrite pmpcfg0 from
        // M-mode; the grant is unlocked, so nothing is pinned.
        self.cpu.csrs.apply_firmware_pmp();
        self.cpu.cycles = 0;
        self.cpu.instret = 0;
        self.cpu.halted = false;
        self.cpu.wfi = false;
        self.cpu.reset_jit_diff_state();
        self.cpu.set_reg(2, RAM_BASE + self.ram_size - 16);
        for cpu in &mut self.extra_cpus {
            cpu.regs = [0; 32];
            cpu.fregs = [0; 32];
            cpu.pc = 0;
            cpu.privilege = PrivilegeMode::Machine;
            cpu.reservation = None;
            cpu.csrs = CsrFile::new();
            cpu.csrs.raw_write(CSR_MISA, MISA_RESET);
            cpu.csrs.apply_firmware_pmp();
            cpu.cycles = 0;
            cpu.instret = 0;
            cpu.halted = false;
            cpu.wfi = false;
            cpu.reset_jit_diff_state();
        }
        self.shared.bus.reset_hart_states();
        for slot in &self.shared.mtip_forwarded_mtimecmp {
            slot.store(u64::MAX, Ordering::Relaxed);
        }
        self.dtb_addr = None;
    }

    /// Apply queued SBI HSM hart-start requests: a started hart
    /// enters S-mode at the requested address with a0 = hartid and
    /// a1 = the opaque value the caller passed (the DTB address,
    /// for a kernel boot). Its cycle counter is set to the current
    /// `mtime` so `time` == `mtime` holds from its first step.
    fn apply_hart_start_requests(&mut self) {
        let mtime = self.shared.bus.mtime();
        let ram_size = self.ram_size;
        for hart in 0..self.hart_count() {
            if let Some((start_addr, opaque)) = self.shared.bus.take_hart_start_req(hart) {
                let cpu = self.cpu_for(hart);
                apply_start(cpu, hart, start_addr, opaque, mtime, ram_size);
            }
        }
    }

    /// Feed a byte to the guest UART (keyboard / terminal input).
    pub fn push_input(&mut self, b: u8) {
        self.shared.bus.push_input(b);
    }

    /// Wire host stdin into the guest UART: a detached drain
    /// thread owns the receiver and forwards each byte to the
    /// UART as it arrives (raising its PLIC IRQ, as
    /// `push_input` does). The reader thread lives in the caller
    /// (the CLI spawns one that blocks on stdin and forwards
    /// bytes over the channel); the drain thread never blocks
    /// the emulation loop. Drop the sender (or just never send)
    /// and the guest runs headless exactly as before. CLI-only:
    /// the GUI never sets a stdin receiver.
    pub fn set_stdin_receiver(&mut self, rx: Receiver<u8>) {
        let bus = self.shared.bus.clone();
        std::thread::spawn(move || {
            while let Ok(b) = rx.recv() {
                bus.push_input(b);
            }
        });
    }

    /// Mirror the guest UART output to host stdout (the CLI enables
    /// this for `--system` / `--kernel` runs).
    pub fn set_uart_echo(&mut self, echo: bool) {
        self.shared.bus.set_uart_echo(echo);
    }

    /// Bytes the guest has written to the UART so far (also the SBI
    /// console output). A copy: the UART output lives behind the
    /// shared bus's device mutex.
    pub fn uart_output(&mut self) -> Vec<u8> {
        self.shared.bus.uart_output()
    }

    /// Feed host bytes to the guest virtio-console (slot 6,
    /// hvc0). Returns how many bytes were accepted (the device
    /// queue is bounded); typing wakes a suspended guest.
    pub fn push_console_input(&mut self, bytes: &[u8]) -> usize {
        self.shared.bus.push_console_input(bytes)
    }

    /// Take the guest virtio-console output waiting for the
    /// host frontend (the GUI Console pane drains this).
    pub fn drain_console_output(&mut self) -> Vec<u8> {
        self.shared.bus.drain_console_output()
    }

    /// The retained tail of guest virtio-console output
    /// (checkpoint restore shows it, like UART history).
    pub fn console_output(&mut self) -> Vec<u8> {
        self.shared.bus.console_output()
    }

    /// Mirror guest console output to host stdout (the CLI
    /// enables this; the GUI drains instead).
    pub fn set_console_echo(&mut self, echo: bool) {
        self.shared.bus.set_console_echo(echo);
    }

    /// Is the guest system-suspended (SBI SUSP suspend-to-RAM)?
    pub fn is_system_suspended(&self) -> bool {
        self.shared.bus.system_suspend().is_some()
    }

    /// Ask to wake a system-suspended guest (the GUI Wake
    /// button). A no-op while the guest is awake; the wake
    /// itself is applied by [`SystemEmulator::poll_wake`].
    pub fn request_wake(&self) {
        self.shared.bus.note_wake(WakeSource::HostRequest);
    }

    /// Advance the machine clock by `ticks` while the guest
    /// is suspended, so a timer wake deadline can expire.
    /// The frontend calls this at its run pacing rate.
    pub fn advance_time(&self, ticks: u64) {
        self.shared.bus.advance_time(ticks);
    }

    /// If the guest is system-suspended and a wake source has
    /// fired — a recorded host-input/host-request wake, the
    /// resume hart's timer deadline, or a pending PLIC source
    /// for it — apply the resume (S-mode at the suspend
    /// record's resume address, a0 = hartid, a1 = opaque,
    /// satp cleared by the fresh CSR file) and return the
    /// source. `None` while still asleep or not suspended.
    /// The caller then resumes the run where it left off.
    pub fn poll_wake(&mut self) -> Option<WakeSource> {
        let susp = self.shared.bus.system_suspend()?;
        let source = self.shared.bus.wake_pending().or_else(|| {
            if self.shared.bus.timer_pending(susp.hart) {
                Some(WakeSource::Timer)
            } else if self.shared.bus.plic_irq_pending_both(susp.hart).1 {
                Some(WakeSource::ExternalInterrupt)
            } else {
                None
            }
        })?;
        self.shared.bus.clear_system_suspend();
        self.shared.bus.resume_hart(susp.hart);
        let mtime = self.shared.bus.mtime();
        let ram_size = self.ram_size;
        let cpu = self.cpu_for(susp.hart);
        apply_start(
            cpu,
            susp.hart,
            susp.resume_addr,
            susp.opaque,
            mtime,
            ram_size,
        );
        Some(source)
    }

    /// Wake an HSM-suspended hart if a wake interrupt is
    /// pending for it (mip & mie, refreshed by the pump).
    /// Retentive suspends resume past the ECALL with registers
    /// intact; non-retentive apply the hart-start handoff at
    /// the resume address. Returns true when it woke.
    fn try_wake_hart(&mut self, hart: usize) -> bool {
        if self.hart_state(hart) != HartState::Suspended {
            return false;
        }
        if !hart_wake_pending(self.cpu_for(hart)) {
            return false;
        }
        let Some(record) = self.shared.bus.wake_hart(hart) else {
            return false;
        };
        if record.non_retentive {
            let mtime = self.shared.bus.mtime();
            let ram_size = self.ram_size;
            let cpu = self.cpu_for(hart);
            apply_start(
                cpu,
                hart,
                record.resume_addr,
                record.opaque,
                mtime,
                ram_size,
            );
        }
        true
    }

    /// Arm a snapshot checkpoint: when the sequential run's total
    /// retired-instruction count reaches `at`, the run saves a
    /// snapshot to `path` and stops with
    /// [`SystemOutcome::Snapshotted`]. Sequential mode only — a
    /// parallel run with a checkpoint armed fails immediately
    /// (see [`SystemEmulator::run`]).
    pub fn set_snapshot_checkpoint(&mut self, at: u64, path: String) {
        self.snapshot_checkpoint = Some((at, path));
    }

    /// Arm the tohost poll for riscv-tests style guests: `addr`
    /// is the physical address of the guest's `tohost` word (an
    /// 8-byte RAM location the guest writes once it finishes).
    /// riscv-tests writes 1 for pass and `(test_number << 1) | 1`
    /// for a failure, then spins; the sequential runner polls
    /// this word after every hart step and stops with
    /// [`SystemOutcome::Tohost`] as soon as it is nonzero. The
    /// address must lie in RAM (an 8-byte word must fit), else an
    /// error is returned and nothing is armed. Sequential mode
    /// only — a parallel run with tohost armed fails immediately
    /// (see [`SystemEmulator::run`]), like snapshots. When
    /// nothing is armed the runner does no extra work at all, so
    /// ordinary boots pay nothing for this.
    pub fn set_tohost(&mut self, addr: u64) -> Result<(), String> {
        let (lo, hi) = self.shared.bus.ram_range();
        if addr < lo || addr.checked_add(8).is_none_or(|end| end > hi) {
            return Err(format!(
                "--tohost address {addr:#x} is outside RAM ({lo:#x}..{hi:#x})"
            ));
        }
        self.tohost_addr = Some(addr);
        Ok(())
    }

    /// A plain snapshot of a RAM range after a run (the CLI's
    /// `--sig-dump`: the RISCOF/ACT signature region). Returns
    /// `None` if any part lies outside RAM.
    pub fn ram_snapshot(&self, addr: u64, len: usize) -> Option<Vec<u8>> {
        self.shared.bus.ram_snapshot(addr, len)
    }

    /// Record the path the virtio-blk disk image was loaded from,
    /// so snapshots name the disk they need on restore.
    pub fn set_disk_path(&mut self, path: String) {
        self.disk_path = Some(path);
    }

    /// Capture the full emulator state as snapshot file bytes
    /// (see [`crate::snapshot`]). Takes effect with the harts
    /// stopped (between run rounds, or before/after a run) — the
    /// caller must not call this while a parallel run is in
    /// flight.
    pub fn save_snapshot_bytes(&self) -> Vec<u8> {
        let bus = &self.shared.bus;
        let (hart_steps, mtime_base) = bus.time_state();
        let (hart_states, pending_starts) = bus.hsm_state();
        let (msip_bits, mtimecmp) = bus.clint().snapshot_state();
        let steps_at_save: u64 =
            self.cpu.instret + self.extra_cpus.iter().map(|c| c.instret).sum::<u64>();
        let cpus: Vec<CpuSnapshot> = std::iter::once(&self.cpu)
            .chain(self.extra_cpus.iter())
            .map(|cpu| CpuSnapshot {
                regs: cpu.regs,
                fregs: cpu.fregs,
                pc: cpu.pc,
                privilege: cpu.privilege as u8,
                hart_id: cpu.hart_id as u64,
                reservation: cpu.reservation,
                csrs: cpu.csrs.raw_regs(),
                cycles: cpu.cycles,
                instret: cpu.instret,
                halted: cpu.halted,
                wfi: cpu.wfi,
                decode_calls: cpu.decode_calls,
                vregs: cpu.vec.regs,
                vstart: cpu.vec.vstart,
                vl: cpu.vec.vl,
                vtype: cpu.vec.vtype,
                vxsat: cpu.vec.vxsat,
                vxrm: cpu.vec.vxrm,
                virt: cpu.virt,
            })
            .collect();
        let mut snap = Snapshot {
            harts: self.hart_count(),
            ram_size: self.ram_size,
            steps_at_save,
            dtb_addr: self.dtb_addr,
            disk_path: self.disk_path.clone(),
            disk_capacity_sectors: 0,
            cpus,
            ram: bus.ram_bytes(),
            hart_steps,
            mtime_base,
            hart_states: hart_states
                .iter()
                .map(|s| match s {
                    HartState::Started => 1,
                    HartState::Stopped => 0,
                    HartState::Suspended => 2,
                })
                .collect(),
            power: bus.power_snapshot(),
            pending_starts,
            reservations: bus.reservation_state(),
            msip_bits,
            mtimecmp,
            mtip_forwarded: self
                .shared
                .mtip_forwarded_mtimecmp
                .iter()
                .map(|a| a.load(Ordering::Relaxed))
                .collect(),
            plic_generation: bus.plic_generation(),
            uart_ier: 0,
            uart_lcr: 0,
            uart_mcr: 0,
            uart_scr: 0,
            uart_divisor_latch: 0,
            uart_input: Vec::new(),
            uart_output: Vec::new(),
            plic_priorities: [0; 96],
            plic_pending: 0,
            plic_enable: Vec::new(),
            plic_threshold: Vec::new(),
            fb_width: 0,
            fb_height: 0,
            fb_stride: 0,
            fb_format: 0,
            fb_enabled: false,
            fb_pixels: Vec::new(),
            virtio: Vec::new(),
            pci: Vec::new(),
        };
        bus.with_devices(|d| {
            snap.disk_capacity_sectors = d.virtio[0]
                .blk
                .as_ref()
                .map(|b| b.capacity_sectors)
                .unwrap_or(0);
            snap.uart_ier = d.uart.ier;
            snap.uart_lcr = d.uart.lcr;
            snap.uart_mcr = d.uart.mcr;
            snap.uart_scr = d.uart.scr;
            snap.uart_divisor_latch = d.uart.divisor_latch;
            snap.uart_input = d.uart.input.iter().copied().collect();
            snap.uart_output = d.uart.output.clone();
            snap.plic_priorities = d.plic.priorities;
            snap.plic_pending = d.plic.pending;
            snap.plic_enable = d.plic.enable.clone();
            snap.plic_threshold = d.plic.threshold.clone();
            snap.fb_width = d.fb.width;
            snap.fb_height = d.fb.height;
            snap.fb_stride = d.fb.stride;
            snap.fb_format = d.fb.format;
            snap.fb_enabled = d.fb.enabled;
            snap.fb_pixels = d.fb.pixels.clone();
            snap.virtio = d.virtio.iter().map(virtio_slot_snapshot).collect();
            snap.pci = d.pci.snapshot();
        });
        crate::snapshot::encode(&snap)
    }

    /// Capture the full emulator state and write it to `path`
    /// (snapshot file bytes, see [`crate::snapshot`]).
    pub fn save_snapshot_to(&self, path: &str) -> Result<(), String> {
        let bytes = self.save_snapshot_bytes();
        std::fs::write(path, bytes).map_err(|e| format!("cannot write snapshot {path}: {e}"))
    }

    /// Restore emulator state previously captured with
    /// [`SystemEmulator::save_snapshot_bytes`] (or
    /// [`SystemEmulator::save_snapshot_to`]).
    ///
    /// The emulator must already have the right shape: the same
    /// hart count and RAM size, or the restore fails with
    /// `Mismatch`. A snapshot taken with a disk needs that disk
    /// loaded first (same capacity in sectors — the CLI loads
    /// `--disk` before restoring); `disk_path` is the path the
    /// caller loaded the disk from, recorded on the emulator when
    /// the snapshot itself names no disk. The Tier 1 caches (TLB
    /// + decode cache) are dropped on every hart, never restored.
    pub fn restore_snapshot_bytes(
        &mut self,
        bytes: &[u8],
        disk_path: Option<&str>,
    ) -> Result<SnapshotInfo, SnapshotError> {
        let snap = crate::snapshot::decode(bytes)?;
        if snap.harts != self.hart_count() {
            return Err(SnapshotError::Mismatch(format!(
                "snapshot has {} harts, this emulator has {}",
                snap.harts,
                self.hart_count()
            )));
        }
        if snap.ram_size != self.ram_size {
            return Err(SnapshotError::Mismatch(format!(
                "snapshot RAM size is {} bytes, this emulator has {}",
                snap.ram_size, self.ram_size
            )));
        }
        if snap.disk_capacity_sectors > 0 {
            let loaded = self.shared.bus.with_devices(|d| {
                d.virtio[0]
                    .blk
                    .as_ref()
                    .map(|b| b.capacity_sectors)
                    .unwrap_or(0)
            });
            if loaded != snap.disk_capacity_sectors {
                return Err(SnapshotError::Mismatch(format!(
                    "snapshot was taken with a disk of {} sectors ({}); load that disk with --disk before restoring",
                    snap.disk_capacity_sectors,
                    snap.disk_path.as_deref().unwrap_or("<unknown path>")
                )));
            }
        }
        // The saved gpu/input presence must match this machine's
        // slots (a mismatch means a corrupt file — the slots are
        // fixed by construction).
        for (slot_idx, saved) in snap.virtio.iter().enumerate() {
            let (has_gpu, has_input) = self.shared.bus.with_devices(|d| {
                (
                    d.virtio[slot_idx].gpu.is_some(),
                    d.virtio[slot_idx].input.is_some(),
                )
            });
            if has_gpu != saved.gpu.is_some() || has_input != saved.input.is_some() {
                return Err(SnapshotError::Corrupt(format!(
                    "virtio slot {slot_idx} device presence differs from this machine"
                )));
            }
        }
        let bus = self.shared.bus.clone();
        if !bus.restore_ram(&snap.ram) {
            return Err(SnapshotError::Corrupt(
                "RAM length differs from RAM size".to_string(),
            ));
        }
        bus.restore_time(&snap.hart_steps, snap.mtime_base);
        let states: Vec<HartState> = snap
            .hart_states
            .iter()
            .map(|&v| match v {
                1 => HartState::Started,
                2 => HartState::Suspended,
                _ => HartState::Stopped,
            })
            .collect();
        bus.restore_hsm(&states, &snap.pending_starts);
        // Power state (format v8+; older snapshots decode with
        // an empty record): a sleeping guest restores sleeping.
        bus.restore_power(&snap.power);
        bus.restore_reservations(&snap.reservations);
        bus.clint().restore_state(snap.msip_bits, &snap.mtimecmp);
        bus.set_plic_generation(snap.plic_generation);
        bus.with_devices(|d| {
            d.uart.ier = snap.uart_ier;
            d.uart.lcr = snap.uart_lcr;
            d.uart.mcr = snap.uart_mcr;
            d.uart.scr = snap.uart_scr;
            d.uart.divisor_latch = snap.uart_divisor_latch;
            d.uart.input = snap.uart_input.iter().copied().collect();
            d.uart.output = snap.uart_output.clone();
            d.plic.priorities = snap.plic_priorities;
            d.plic.pending = snap.plic_pending;
            d.plic.enable = snap.plic_enable.clone();
            d.plic.threshold = snap.plic_threshold.clone();
            d.fb.width = snap.fb_width;
            d.fb.height = snap.fb_height;
            d.fb.stride = snap.fb_stride;
            d.fb.format = snap.fb_format;
            d.fb.enabled = snap.fb_enabled;
            d.fb.pixels = snap.fb_pixels.clone();
            for (slot, saved) in d.virtio.iter_mut().zip(snap.virtio.iter()) {
                restore_virtio_slot(slot, saved);
            }
            // Slots the snapshot predates (an older format with
            // fewer slots — e.g. no console before v8) reset to
            // a fresh device: restoring into a reused emulator
            // must not leave the previous guest's device state
            // (typed console input, sound stream) behind.
            for slot in d.virtio.iter_mut().skip(snap.virtio.len()) {
                *slot = crate::virtio::VirtioMmio::new(slot.kind);
            }
        });
        // PCI restore is a separate step so a device-count or
        // slot mismatch is a real restore error, not silently
        // skipped state.
        bus.with_devices(|d| d.pci.restore(&snap.pci))
            .map_err(SnapshotError::Corrupt)?;
        for (i, cpu) in std::iter::once(&mut self.cpu)
            .chain(self.extra_cpus.iter_mut())
            .enumerate()
        {
            let saved = &snap.cpus[i];
            cpu.regs = saved.regs;
            cpu.fregs = saved.fregs;
            cpu.pc = saved.pc;
            cpu.privilege = match saved.privilege {
                0 => PrivilegeMode::User,
                1 => PrivilegeMode::Supervisor,
                3 => PrivilegeMode::Machine,
                v => {
                    return Err(SnapshotError::Corrupt(format!(
                        "bad privilege encoding {v} in CPU record"
                    )));
                }
            };
            cpu.hart_id = saved.hart_id as usize;
            cpu.reservation = saved.reservation;
            cpu.csrs.restore_raw_regs(saved.csrs);
            cpu.cycles = saved.cycles;
            cpu.instret = saved.instret;
            cpu.halted = saved.halted;
            cpu.wfi = saved.wfi;
            cpu.decode_calls = saved.decode_calls;
            cpu.vec.regs = saved.vregs;
            cpu.vec.vstart = saved.vstart;
            cpu.vec.vl = saved.vl;
            cpu.vec.vtype = saved.vtype;
            cpu.vec.vxsat = saved.vxsat;
            cpu.vec.vxrm = saved.vxrm;
            cpu.virt = saved.virt;
            cpu.block_enabled = false;
            cpu.jit_enabled = false;
            cpu.jit_diff_enabled = false;
            // Diff counters/report are session evidence, not
            // guest state: a restore starts a fresh count
            // rather than resurrecting a stale report.
            cpu.reset_jit_diff_state();
            cpu.retired_this_step = 0;
            // Re-sync the translating bus from the restored CSRs,
            // then drop the derived caches: the TLB and the decode
            // cache rebuild from the restored RAM and page tables
            // (see `crate::snapshot` — never serialized).
            let mstatus = cpu.csrs.raw(CSR_MSTATUS);
            cpu.bus.set_vm_state(
                cpu.csrs.raw(CSR_SATP),
                cpu.privilege as u64,
                mstatus & MSTATUS_SUM != 0,
                mstatus & MSTATUS_MXR != 0,
            );
            cpu.bus.invalidate_caches();
            // The JIT cache is derived state too (compiled
            // from RAM bytes): drop it on restore. Its
            // raw-word validation would catch stale code
            // anyway, but a flush is cheaper than a
            // recompile-by-mismatch on every hot block.
            cpu.jit_cache.flush();
        }
        for (slot, v) in self
            .shared
            .mtip_forwarded_mtimecmp
            .iter()
            .zip(snap.mtip_forwarded.iter())
        {
            slot.store(*v, Ordering::Relaxed);
        }
        // Force the sequential pump to recompute every hart's PLIC
        // bits from the restored PLIC on the first round.
        self.last_plic_gen = u64::MAX;
        self.dtb_addr = snap.dtb_addr;
        self.disk_path = snap
            .disk_path
            .clone()
            .or_else(|| disk_path.map(|s| s.to_string()));
        Ok(SnapshotInfo {
            harts: snap.harts,
            ram_size: snap.ram_size,
            steps_at_save: snap.steps_at_save,
            disk_path: snap.disk_path.clone(),
        })
    }

    /// Push the device pending bits into every hart's MIP.
    /// Called once per run round (sequential mode). There is no
    /// CLINT tick any more: `mtime` is derived from the busiest
    /// hart's step count (see [`crate::bus::SharedBus`]), and the
    /// UART input queue is drained when an event arrives (see
    /// [`SharedBus::push_input_event`]) or by the stdin drain
    /// thread — never by the run loop. MTIP is suppressed while
    /// the guest's current mtimecmp is the one already forwarded
    /// to STIP on that hart; STIP itself is level-driven from the
    /// timer, so it clears when the guest programs a new (future)
    /// timer via SBI TIME set_timer. SEIP comes straight from the
    /// PLIC's S context for that hart — a kernel enables S-context
    /// sources, and there is no M firmware to set M-context enables
    /// — while MEIP comes from the M context.
    fn pump(&mut self) {
        let shared = self.shared.clone();
        // The PLIC bits are recomputed from the bus only when the
        // generation moved since the last pump, so a quiet PLIC
        // costs no device-mutex lock at all. The cursor must NOT
        // be shared across harts inside one pump: the bits live in
        // each hart's own mip, so when the generation moved every
        // hart gets a fresh sentinel (forcing its own recompute);
        // when it did not move, every hart keeps its own bits.
        // The cursor starts at u64::MAX so the first pump always
        // recomputes.
        let gen = shared.bus.plic_generation();
        let moved = gen != self.last_plic_gen;
        self.last_plic_gen = gen;
        for h in 0..self.hart_count() {
            // A stopped hart does not step, so its mip bits are
            // dead state until it starts (a start resets its
            // CSRs); refreshing it every round is pure overhead —
            // in an smp4 boot where only hart 0 runs, that was
            // three quarters of the pump's work.
            if self.hart_state(h) == HartState::Stopped {
                continue;
            }
            let cpu = self.cpu_for(h);
            let mut cursor = if moved { u64::MAX } else { gen };
            refresh_interrupts(cpu, &shared, &mut cursor);
        }
    }

    /// Step hart 0 once (the single-hart entry point; `run` steps
    /// every hart through [`SystemEmulator::step_hart`]).
    pub fn step(&mut self) -> StepOutcome {
        self.step_hart(0)
    }

    /// Step hart `hart` once. A stopped hart does nothing
    /// (`StepOutcome::Waiting`, so the run loop's time-advance
    /// treats it like a sleeper rather than a runner). A hart with
    /// a queued-but-not-yet-applied HSM start request also waits:
    /// `handle_sbi` marks it Started the moment hart_start
    /// returns, but its pc is only initialized by
    /// `apply_hart_start_requests` at the top of the next round —
    /// stepping it in between would fetch at pc 0.
    pub fn step_hart(&mut self, hart: usize) -> StepOutcome {
        // Single-stepping means exactly one instruction: blocks
        // stay off even if a bulk `run()` enabled them before.
        self.cpu_for(hart).block_enabled = false;
        let bus = self.shared.bus.clone();
        self.step_hart_with_bus(hart, &bus)
    }

    /// Like [`SystemEmulator::step_hart`], but reuses the caller's
    /// bus handle instead of cloning the `Arc` per step — the
    /// sequential run loop calls this once per hart per round, and
    /// an `Arc` clone + drop per retired instruction is measurable
    /// there (it was ~a third of the sequential path's time).
    fn step_hart_with_bus(&mut self, hart: usize, bus: &SharedBus) -> StepOutcome {
        if self.hart_state(hart) != HartState::Started {
            // Stopped harts never step; HSM-suspended harts park
            // until the runner's wake check resumes them.
            return StepOutcome::Waiting;
        }
        if bus.has_pending_start(hart) {
            return StepOutcome::Waiting;
        }
        let cpu = self.cpu_for(hart);
        step_one(cpu, bus)
    }

    /// Run until the guest halts, the step budget runs out, or the
    /// guest fails (trap to an uninstalled handler, ECALL from
    /// M-mode, ...). Dispatches to the sequential or the parallel
    /// runner by the `parallel` flag (see
    /// [`SystemEmulator::set_parallel`]).
    pub fn run(&mut self, opts: SystemRunOptions) -> SystemRunResult {
        // A snapshot checkpoint needs the sequential runner: the
        // parallel runner's hart threads own their CPUs, so there
        // is no quiescent point to capture. Fail fast instead of
        // silently never snapshotting.
        if self.parallel && self.snapshot_checkpoint.is_some() {
            return SystemRunResult {
                outcome: SystemOutcome::Failed(
                    "snapshots need sequential mode: --snapshot-at cannot be used with --parallel"
                        .to_string(),
                ),
                steps: 0,
            };
        }
        if self.parallel && self.tohost_addr.is_some() {
            return SystemRunResult {
                outcome: SystemOutcome::Failed(
                    "tohost needs sequential mode: --tohost cannot be used with --parallel"
                        .to_string(),
                ),
                steps: 0,
            };
        }
        if self.parallel && self.dump_on_stall.is_some() {
            return SystemRunResult {
                outcome: SystemOutcome::Failed(
                    "dump-on-stall needs sequential mode: --dump-on-stall cannot be used with --parallel"
                        .to_string(),
                ),
                steps: 0,
            };
        }
        if opts.trace && self.engine.is_diff() {
            // Tracing forces single-step interpreter execution;
            // silently running unchecked would make JIT + diff
            // a dead flag. Fail fast instead.
            return SystemRunResult {
                outcome: SystemOutcome::Failed(
                    "JIT + diff cannot be used with tracing (tracing forces exact interpreter stepping)"
                        .to_string(),
                ),
                steps: 0,
            };
        }
        // Blocks (the inline straight-line loop in `Cpu::step`) are
        // on for bulk runs and off for tracing — a trace must show
        // every instruction, and a block retires up to 32 per step.
        // Single-stepping (`step_hart`) clears the flag itself.
        let blocks = !opts.trace;
        self.apply_engine_flags(blocks);
        if self.parallel {
            self.run_parallel(opts)
        } else {
            self.run_sequential(opts)
        }
    }

    /// Sequential runner: the harts step round-robin, one step per
    /// hart per round, in hart order; `steps` counts hart-steps (a
    /// round of 4 harts is 4 steps, including WFI waits). A hart
    /// asleep in WFI gets its cycle count resynced to `mtime`
    /// before its step, so `time` == `mtime` holds on every hart.
    /// Deterministic: the same guest and the same input always
    /// produce the same interleaving.
    fn run_sequential(&mut self, opts: SystemRunOptions) -> SystemRunResult {
        let mut steps = 0u64;
        // Stall detector state (see `set_dump_on_stall`): the last
        // aggregate instret seen and how many consecutive hart-steps
        // it has been unchanged for. Any change resets the count —
        // including a decrease, which a hart (re)start causes by
        // zeroing that hart's instret.
        let mut last_instret = self.total_instret();
        let mut steps_without_instret = 0u64;
        let harts = self.hart_count();
        // Hoisted out of the loop: cloning either `Arc` per retired
        // instruction cost ~a third of this loop's time.
        let shared = self.shared.clone();
        let bus = shared.bus.clone();
        while steps < opts.max_steps {
            self.apply_hart_start_requests();
            self.pump();
            let mut all_waiting = true;
            for hart in 0..harts {
                if self.hart_state(hart) == HartState::Stopped {
                    continue;
                }
                if self.hart_state(hart) == HartState::Suspended {
                    // HSM-suspended: park until a wake interrupt
                    // (the pump refreshed mip). Counts as a
                    // waiting round like WFI, so the all-waiting
                    // advance moves time toward a timer wake and
                    // the step budget still bounds the run.
                    if self.try_wake_hart(hart) {
                        all_waiting = false;
                    } else {
                        steps += 1;
                        if let Some(result) =
                            self.stall_check(&mut last_instret, &mut steps_without_instret, steps)
                        {
                            return result;
                        }
                    }
                    continue;
                }
                if opts.trace {
                    self.trace_pc_hart(hart);
                }
                // A hart asleep in WFI wakes on a pending interrupt;
                // keep its `time` CSR in step with `mtime` so a
                // deadline computed from `time` does not land in
                // the past the moment it wakes.
                let wfi = self.cpu_for(hart).wfi;
                if wfi {
                    let mtime = bus.mtime();
                    self.cpu_for(hart).cycles = mtime;
                }
                // Proactively forward machine interrupts for a
                // hart sitting in M-mode with no handler installed,
                // so the step never takes one to address 0.
                {
                    let cpu = self.cpu_for(hart);
                    forward_machine_interrupt(cpu, &shared);
                }
                let outcome = self.step_hart_with_bus(hart, &bus);
                // A step may have retired a whole block; the run's
                // step count advances by the block count (0 for a
                // halted step, which executed nothing — the
                // `is_halted` special case below is subsumed).
                let retired = self.cpu_for(hart).retired_this_step;
                let is_waiting = outcome == StepOutcome::Waiting;
                if !is_waiting {
                    all_waiting = false;
                }
                // The outcome handler needs the CPU and the shared
                // state at once; the hoisted `Arc` clone keeps the
                // two borrows disjoint.
                let run_outcome = {
                    let cpu = self.cpu_for(hart);
                    handle_step_outcome(cpu, outcome, hart, &shared)
                };
                if let Some(run_outcome) = run_outcome {
                    // The faulting step counts, except a halted
                    // CPU, which executed nothing (`retired` is 0
                    // there, so adding it changes nothing).
                    let steps = steps + retired;
                    return SystemRunResult {
                        outcome: run_outcome,
                        steps,
                    };
                }
                steps += retired;
                // Stall check before the tohost/snapshot/budget
                // exits: a frozen-instret dump at this step wins.
                if let Some(result) =
                    self.stall_check(&mut last_instret, &mut steps_without_instret, steps)
                {
                    return result;
                }
                // tohost poll (only when armed — the `if let`
                // keeps unarmed runs at zero cost): riscv-tests
                // writes its result word then spins forever, so
                // the first nonzero read ends the run with the
                // raw word as the outcome.
                if let Some(addr) = self.tohost_addr {
                    if let Some(value) = bus.read_ram_u64(addr) {
                        if value != 0 {
                            return SystemRunResult {
                                outcome: SystemOutcome::Tohost(value),
                                steps,
                            };
                        }
                    }
                }
                // Snapshot checkpoint: save and stop once the
                // total retired count reaches the armed point
                // (checked before the budget break, so a
                // checkpoint at exactly the budget still fires).
                if let Some(path) = self
                    .snapshot_checkpoint
                    .as_ref()
                    .filter(|(at, _)| steps >= *at)
                    .map(|(_, path)| path.clone())
                {
                    return match self.save_snapshot_to(&path) {
                        Ok(()) => SystemRunResult {
                            outcome: SystemOutcome::Snapshotted,
                            steps,
                        },
                        Err(e) => SystemRunResult {
                            outcome: SystemOutcome::Failed(format!("snapshot save failed: {e}")),
                            steps,
                        },
                    };
                }
                if steps >= opts.max_steps {
                    break;
                }
            }
            if all_waiting {
                // No hart made progress: advance time so a timer can
                // wake a sleeper (10,000 ticks per waiting round).
                // `time` is derived from the shared clock, so
                // advancing the base moves `time` and `mtime`
                // together — the old code had to bump every hart's
                // cycle counter by the same amount to keep them in
                // step, which the derived clock makes unnecessary.
                bus.advance_time(10_000);
            }
        }
        SystemRunResult {
            outcome: SystemOutcome::MaxSteps,
            steps,
        }
    }

    /// Parallel runner: one OS thread per hart (`thread::scope`,
    /// so no thread outlives the run). A supervisor loop on the
    /// calling thread spawns a thread for each hart as it starts
    /// (hart 0 is started at load; the rest arrive via SBI HSM),
    /// and stops the run when the step budget is exhausted, a
    /// hart halts or fails, or no hart is running any more. `steps`
    /// counts retired instructions across all harts (batched
    /// claims of at most 4096 per hart keep `--max-instructions`
    /// total-step semantics); unlike the sequential runner it does
    /// NOT count WFI waits. The interleaving is nondeterministic
    /// by nature — the same guest and input can interleave
    /// differently run to run — but no single-hart-visible state
    /// may differ from the sequential run.
    fn run_parallel(&mut self, opts: SystemRunOptions) -> SystemRunResult {
        let harts = self.hart_count();
        let shared = self.shared.clone();
        shared.stop.store(false, Ordering::Relaxed);
        for w in &shared.waiting {
            w.store(false, Ordering::Relaxed);
        }
        let shared_total = AtomicU64::new(0);
        let result: Mutex<Option<SystemOutcome>> = Mutex::new(None);
        // Split the CPUs into disjoint borrows (hart 0 is
        // `self.cpu`, the rest are `extra_cpus` in hart order) so
        // each thread owns one CPU for the whole run.
        let mut cpus: Vec<Option<&mut SystemCpu>> = Vec::with_capacity(harts);
        cpus.push(Some(&mut self.cpu));
        for c in &mut self.extra_cpus {
            cpus.push(Some(c));
        }
        std::thread::scope(|scope| {
            let mut spawned = vec![false; harts];
            loop {
                // Spawn a thread for each newly-started hart.
                for hart in 0..harts {
                    if !spawned[hart] && shared.bus.hart_state(hart) == HartState::Started {
                        if let Some(cpu) = cpus[hart].take() {
                            spawned[hart] = true;
                            let shared = &shared;
                            let shared_total = &shared_total;
                            let result = &result;
                            let budget = opts.max_steps;
                            scope.spawn(move || {
                                hart_thread_loop(cpu, shared, shared_total, budget, result);
                            });
                        }
                    }
                }
                if shared.stop.load(Ordering::Relaxed) {
                    break;
                }
                if shared_total.load(Ordering::Relaxed) >= opts.max_steps {
                    shared.stop.store(true, Ordering::Relaxed);
                    break;
                }
                if result.lock().unwrap().is_some() {
                    shared.stop.store(true, Ordering::Relaxed);
                    break;
                }
                // Nobody left to run: no hart can issue the SBI
                // call that would start another one, so the run
                // ends (as MaxSteps, like the sequential runner
                // spinning to its budget with every hart stopped).
                // An HSM-suspended hart still counts as alive: a
                // wake interrupt can resume it.
                if !(0..harts).any(|h| {
                    matches!(
                        shared.bus.hart_state(h),
                        HartState::Started | HartState::Suspended
                    )
                }) {
                    shared.stop.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_micros(500));
            }
            // Scope exit joins every spawned thread. The stop flag
            // is set on every break above, so a thread asleep in
            // WFI or idling on an unstarted hart wakes and returns
            // within ~100 us.
        });
        let steps = shared_total.load(Ordering::Relaxed);
        let outcome = result
            .lock()
            .unwrap()
            .take()
            .unwrap_or(SystemOutcome::MaxSteps);
        SystemRunResult { outcome, steps }
    }

    /// Trace one instruction (pc + decoded form) to stderr, in the
    /// user-mode runner's format.
    fn trace_pc_hart(&mut self, hart: usize) {
        let cpu = self.cpu_for(hart);
        let pc = cpu.pc;
        match cpu.bus.fetch_u16(pc) {
            Ok(half) if half & 0x3 != 0x3 => {
                // Compressed instruction: expand, then decode.
                match rv_core::decode::expand_compressed(half) {
                    Some(expanded) => eprintln!(
                        "trace hart={hart} pc={pc:#x} raw={half:#06x} {:?}",
                        rv_core::decode(expanded)
                    ),
                    None => {
                        eprintln!("trace hart={hart} pc={pc:#x} raw={half:#06x} Illegal")
                    }
                }
            }
            Ok(half) => match cpu.bus.fetch_u16(pc.wrapping_add(2)) {
                Ok(hi) => {
                    let raw = half as u32 | ((hi as u32) << 16);
                    eprintln!(
                        "trace hart={hart} pc={pc:#x} raw={raw:#010x} {:?}",
                        rv_core::decode(raw)
                    );
                }
                Err(_) => eprintln!("trace hart={hart} pc={pc:#x} <unmapped>"),
            },
            Err(_) => eprintln!("trace hart={hart} pc={pc:#x} <unmapped>"),
        }
    }

    /// Dump all integer registers + pc to stderr (for `--dump-regs`).
    pub fn dump_regs(&self) {
        self.dump_regs_hart(0);
    }

    /// Dump every hart's registers + pc to stderr.
    pub fn dump_all_regs(&self) {
        for hart in 0..self.hart_count() {
            eprintln!("--- hart {hart} ---");
            self.dump_regs_hart(hart);
        }
    }

    /// Print one hart's registers to stderr for `--dump-regs`
    /// and stall diagnostics.
    fn dump_regs_hart(&self, hart: usize) {
        let names = [
            "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3",
            "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
            "t3", "t4", "t5", "t6",
        ];
        let cpu = if hart == 0 {
            &self.cpu
        } else {
            &self.extra_cpus[hart - 1]
        };
        eprintln!("pc  = {:#018x}", cpu.pc);
        for (i, name) in names.iter().enumerate() {
            eprintln!("x{i:<2} {name:<4} = {:#018x}", cpu.reg(i));
        }
    }

    // ---- GDB stub surface (Tier 2, Stage 1) ----
    //
    // These are the [`GdbTarget`] operations, exposed as `pub`
    // methods so the stub (and tests) can inspect and drive the
    // machine while it is stopped. All memory access here is
    // byte-wise through the translating bus (`read_va`) or the
    // physical bus (`read_pa`); see `crate::gdb` for the
    // protocol side.

    /// Push this hart's satp / privilege / SUM / MXR into its
    /// translating bus (the same sync `Cpu::step` does at the
    /// top of every step), so a GDB read/walk after a register
    /// write sees the current translation state.
    fn sync_vm_hart(&mut self, hart: usize) {
        let cpu = self.cpu_for(hart);
        let mstatus = cpu.csrs.raw(CSR_MSTATUS);
        cpu.bus.set_vm_state(
            cpu.csrs.raw(CSR_SATP),
            cpu.privilege as u64,
            mstatus & MSTATUS_SUM != 0,
            mstatus & MSTATUS_MXR != 0,
        );
        // PMP (Stage 8) + Smepmp: push the entries and
        // mseccfg too, so a GDB read/walk after a register
        // write sees the current PMP state (the VA access
        // itself bypasses PMP below — this push is for the
        // bus's stored entries).
        let entries = pmp_entries_from_csrs(&cpu.csrs);
        cpu.bus.set_pmp(&entries, cpu.csrs.mseccfg());
    }

    /// All GDB registers of `hart` (x0-x31, pc, f0-f31, fcsr,
    /// then the CSRs in [`CSR_REGS`] order — Stage 7), or
    /// `None` when the hart does not exist. CSR values come
    /// from the CSR file's masked views (`sstatus` is the
    /// masked `mstatus`, `cycle`/`time`/`instret` are live),
    /// exactly as a guest `csrr` would read them.
    pub fn gdb_regs(&self, hart: usize) -> Option<Vec<u64>> {
        let cpu = if hart == 0 {
            &self.cpu
        } else {
            self.extra_cpus.get(hart - 1)?
        };
        let mut regs = Vec::with_capacity(GDB_REG_COUNT);
        for i in 0..32 {
            regs.push(cpu.reg(i));
        }
        regs.push(cpu.pc);
        regs.extend_from_slice(&cpu.fregs);
        regs.push(cpu.fcsr());
        for &(_, addr) in CSR_REGS {
            regs.push(
                cpu.csrs
                    .read(addr, cpu.cycles, cpu.instret, cpu.time_value()),
            );
        }
        debug_assert_eq!(regs.len(), GDB_REG_COUNT);
        Some(regs)
    }

    /// Write one GDB register on `hart`; false when the hart or
    /// the register number is out of range (x0 writes are
    /// ignored, as in hardware). CSR writes (registers
    /// `GDB_REG_CSR_BASE..`) go through the CSR file's WARL /
    /// read-only rules, so writing `misa` or `cycle` is a
    /// no-op that still returns true (the value simply does
    /// not change — a guest `csrw` behaves the same way).
    pub fn gdb_set_reg(&mut self, hart: usize, n: usize, value: u64) -> bool {
        if hart >= self.hart_count() || n >= GDB_REG_COUNT {
            return false;
        }
        let cpu = self.cpu_for(hart);
        match n {
            0..=31 => cpu.set_reg(n, value),
            GDB_REG_PC => cpu.pc = value,
            33..=64 => cpu.fregs[n - 33] = value,
            GDB_REG_FCSR => cpu.csrs.write(CSR_FCSR, value),
            _ => {
                let (_, addr) = CSR_REGS[n - GDB_REG_CSR_BASE];
                cpu.csrs.write(addr, value);
            }
        }
        true
    }

    /// Install `wps` as the watchpoints on every hart's
    /// translating bus (Stage 7, Z3/Z4).
    pub fn gdb_set_watchpoints(&mut self, wps: &[Watchpoint]) {
        self.cpu.bus.set_watchpoints(wps);
        for cpu in &mut self.extra_cpus {
            cpu.bus.set_watchpoints(wps);
        }
    }

    /// `Some((hart, hit))` when any hart's last data access hit
    /// an installed watchpoint, else `None`. Hart 0 is checked
    /// first, then the extra harts in order.
    pub fn gdb_watch_hit(&self) -> Option<(usize, WatchpointHit)> {
        if let Some(hit) = self.cpu.bus.watch_hit() {
            return Some((0, hit));
        }
        for (i, cpu) in self.extra_cpus.iter().enumerate() {
            if let Some(hit) = cpu.bus.watch_hit() {
                return Some((i + 1, hit));
            }
        }
        None
    }

    /// Read `len` bytes at virtual `addr` on `hart`, through
    /// Sv39 translation (byte-wise, so a read may cross a page).
    /// Watchpoint recording is suppressed for the duration:
    /// a debugger read is not a guest access and must not trip
    /// a watchpoint (Stage 7). PMP is bypassed too (Stage 8):
    /// a debugger access is not a guest access, like a real
    /// debug module — it still translates, it just is not
    /// PMP-checked.
    pub fn gdb_read_va(&mut self, hart: usize, addr: u64, len: usize) -> Result<Vec<u8>, String> {
        if hart >= self.hart_count() {
            return Err(format!("no hart {hart}"));
        }
        self.sync_vm_hart(hart);
        let cpu = self.cpu_for(hart);
        cpu.bus.set_watchpoints_enabled(false);
        cpu.bus.set_pmp_enabled(false);
        let mut out = Vec::with_capacity(len);
        let mut result = Ok(());
        for i in 0..len as u64 {
            match cpu.bus.read_u8(addr.wrapping_add(i)) {
                Ok(b) => out.push(b),
                Err(e) => {
                    result = Err(format!("VA read fault at {:#x}: {:?}", addr + i, e.kind));
                    break;
                }
            }
        }
        self.cpu_for(hart).bus.set_watchpoints_enabled(true);
        self.cpu_for(hart).bus.set_pmp_enabled(true);
        result?;
        Ok(out)
    }

    /// Write bytes at virtual `addr` on `hart`, through Sv39
    /// translation (stores invalidate the decode cache, exactly
    /// like a guest store). Watchpoint recording is suppressed
    /// for the duration, as for reads above (Stage 7).
    pub fn gdb_write_va(&mut self, hart: usize, addr: u64, data: &[u8]) -> Result<(), String> {
        if hart >= self.hart_count() {
            return Err(format!("no hart {hart}"));
        }
        self.sync_vm_hart(hart);
        let cpu = self.cpu_for(hart);
        cpu.bus.set_watchpoints_enabled(false);
        cpu.bus.set_pmp_enabled(false);
        let mut result = Ok(());
        for (i, &b) in data.iter().enumerate() {
            if let Err(e) = cpu.bus.write_u8(addr.wrapping_add(i as u64), b) {
                result = Err(format!(
                    "VA write fault at {:#x}: {:?}",
                    addr + i as u64,
                    e.kind
                ));
                break;
            }
        }
        self.cpu_for(hart).bus.set_watchpoints_enabled(true);
        self.cpu_for(hart).bus.set_pmp_enabled(true);
        result
    }

    /// Read `len` bytes at physical `addr` (no translation).
    /// RAM fast path first; MMIO / unmapped addresses fall back
    /// to per-byte physical reads (which may have device side
    /// effects, e.g. popping a UART byte — the caller's choice).
    pub fn gdb_read_pa(&mut self, hart: usize, addr: u64, len: usize) -> Result<Vec<u8>, String> {
        if hart >= self.hart_count() {
            return Err(format!("no hart {hart}"));
        }
        let cpu = self.cpu_for(hart);
        let inner = cpu.bus.inner();
        let mut out = vec![0u8; len];
        if inner.read_ram(addr, &mut out) {
            return Ok(out);
        }
        out.clear();
        for i in 0..len as u64 {
            match inner.read_u8(addr.wrapping_add(i)) {
                Ok(b) => out.push(b),
                Err(e) => return Err(format!("PA read fault at {:#x}: {:?}", addr + i, e.kind)),
            }
        }
        Ok(out)
    }

    /// Write bytes at physical `addr` (no translation).
    pub fn gdb_write_pa(&mut self, hart: usize, addr: u64, data: &[u8]) -> Result<(), String> {
        if hart >= self.hart_count() {
            return Err(format!("no hart {hart}"));
        }
        let cpu = self.cpu_for(hart);
        let inner = cpu.bus.inner();
        if inner.write_ram(addr, data) {
            return Ok(());
        }
        for (i, &b) in data.iter().enumerate() {
            inner
                .write_u8(addr.wrapping_add(i as u64), b)
                .map_err(|e| format!("PA write fault at {:#x}: {:?}", addr + i as u64, e.kind))?;
        }
        Ok(())
    }

    /// Read-only Sv39 walk for `va` on `hart` (no A/D writes,
    /// no TLB traffic — see `Sv39Memory::walk_pte_chain`).
    pub fn gdb_walk(&mut self, hart: usize, va: u64) -> PteWalk {
        self.sync_vm_hart(hart);
        self.cpu_for(hart).bus.walk_pte_chain(va)
    }

    /// Current `satp` of `hart`.
    pub fn gdb_satp(&self, hart: usize) -> u64 {
        if hart == 0 {
            self.cpu.csrs.raw(CSR_SATP)
        } else {
            self.extra_cpus
                .get(hart - 1)
                .map(|c| c.csrs.raw(CSR_SATP))
                .unwrap_or(0)
        }
    }

    /// `Some(hart)` when a hart's pc is in `breakpoints`.
    pub fn gdb_breakpoint_hit(&self, breakpoints: &HashSet<u64>) -> Option<usize> {
        for (i, pc) in self.hart_pcs().iter().enumerate() {
            if breakpoints.contains(pc) {
                return Some(i);
            }
        }
        None
    }

    /// One round-robin round over all started harts, exactly
    /// as [`SystemEmulator::run_sequential`] does one round
    /// (hart-start requests, interrupt pump, one step per hart,
    /// outcome handling, all-waiting time advance). Returns
    /// (`Some(outcome)`, retired) when the run ended.
    pub fn gdb_step_round(&mut self) -> (Option<SystemOutcome>, u64) {
        // A system-suspended guest cannot be stepped: report
        // the suspend so the stub session ends honestly
        // instead of spinning on a parked machine.
        if self.is_system_suspended() {
            return (Some(SystemOutcome::Suspended), 0);
        }
        self.apply_hart_start_requests();
        self.pump();
        let harts = self.hart_count();
        let shared = self.shared.clone();
        let bus = shared.bus.clone();
        let mut all_waiting = true;
        let mut retired_total = 0u64;
        for hart in 0..harts {
            if self.hart_state(hart) == HartState::Stopped {
                continue;
            }
            if self.hart_state(hart) == HartState::Suspended {
                if self.try_wake_hart(hart) {
                    all_waiting = false;
                }
                continue;
            }
            let wfi = self.cpu_for(hart).wfi;
            if wfi {
                let mtime = bus.mtime();
                self.cpu_for(hart).cycles = mtime;
            }
            {
                let cpu = self.cpu_for(hart);
                forward_machine_interrupt(cpu, &shared);
            }
            let outcome = self.step_hart_with_bus(hart, &bus);
            let retired = self.cpu_for(hart).retired_this_step;
            if outcome != StepOutcome::Waiting {
                all_waiting = false;
            }
            let run_outcome = {
                let cpu = self.cpu_for(hart);
                handle_step_outcome(cpu, outcome, hart, &shared)
            };
            retired_total += retired;
            if let Some(run_outcome) = run_outcome {
                return (Some(run_outcome), retired_total);
            }
        }
        if all_waiting {
            bus.advance_time(10_000);
        }
        (None, retired_total)
    }

    /// Step `hart` once with blocks off (exactly one
    /// instruction), with the same hart-start / pump / forward
    /// prologue as a round. `blocks` is the bulk-run setting
    /// restored afterwards. Returns (`Some(outcome)`, retired)
    /// when the run ended.
    pub fn gdb_step_single(&mut self, hart: usize, blocks: bool) -> (Option<SystemOutcome>, u64) {
        if self.is_system_suspended() {
            return (Some(SystemOutcome::Suspended), 0);
        }
        if hart >= self.hart_count() || self.hart_state(hart) != HartState::Started {
            return (None, 0);
        }
        self.apply_hart_start_requests();
        self.pump();
        let shared = self.shared.clone();
        let bus = shared.bus.clone();
        let wfi = self.cpu_for(hart).wfi;
        if wfi {
            let mtime = bus.mtime();
            self.cpu_for(hart).cycles = mtime;
        }
        {
            let cpu = self.cpu_for(hart);
            forward_machine_interrupt(cpu, &shared);
        }
        self.cpu_for(hart).block_enabled = false;
        let outcome = self.step_hart_with_bus(hart, &bus);
        let retired = self.cpu_for(hart).retired_this_step;
        let run_outcome = {
            let cpu = self.cpu_for(hart);
            handle_step_outcome(cpu, outcome, hart, &shared)
        };
        self.cpu_for(hart).block_enabled = blocks;
        (run_outcome, retired)
    }

    /// Run under the GDB stub: listen on `127.0.0.1:port`,
    /// accept one client, and serve it until the run ends.
    /// Single-threaded only: `--parallel` is ignored here (the
    /// stub steps the harts round-robin itself), with a warning.
    pub fn run_gdb(&mut self, opts: SystemRunOptions, port: u16) -> SystemRunResult {
        if self.engine.is_diff() {
            // The stub owns execution and single-steps exactly;
            // there is no bulk native execution to check.
            // Refuse rather than silently run unchecked.
            return SystemRunResult {
                outcome: SystemOutcome::Failed(
                    "JIT + diff cannot be used with the GDB stub (exact stepping forces the interpreter)"
                        .to_string(),
                ),
                steps: 0,
            };
        }
        if self.parallel {
            eprintln!(
                "rv64-emu: --parallel is ignored with --gdb-port (the GDB stub steps harts round-robin)"
            );
            self.parallel = false;
        }
        let blocks = !opts.trace;
        self.apply_engine_flags(blocks);
        let mut server = match GdbServer::listen(port) {
            Ok(s) => s,
            Err(e) => {
                return SystemRunResult {
                    outcome: SystemOutcome::Failed(format!(
                        "GDB listen on 127.0.0.1:{port} failed: {e}"
                    )),
                    steps: 0,
                };
            }
        };
        server.serve(self, opts.max_steps, blocks)
    }
}

/// The GDB stub's view of the machine: register/memory
/// access and stepping for the Debug pane and external
/// gdb clients. Each method forwards to the hart/bus
/// state the run loop owns; none of them run the guest
/// beyond the explicit step methods.
impl GdbTarget for SystemEmulator {
    fn hart_count(&self) -> usize {
        self.hart_count()
    }
    fn regs(&self, hart: usize) -> Option<Vec<u64>> {
        self.gdb_regs(hart)
    }
    fn set_reg(&mut self, hart: usize, n: usize, value: u64) -> bool {
        self.gdb_set_reg(hart, n, value)
    }
    fn read_va(&mut self, hart: usize, addr: u64, len: usize) -> Result<Vec<u8>, String> {
        self.gdb_read_va(hart, addr, len)
    }
    fn write_va(&mut self, hart: usize, addr: u64, data: &[u8]) -> Result<(), String> {
        self.gdb_write_va(hart, addr, data)
    }
    fn read_pa(&mut self, hart: usize, addr: u64, len: usize) -> Result<Vec<u8>, String> {
        self.gdb_read_pa(hart, addr, len)
    }
    fn write_pa(&mut self, hart: usize, addr: u64, data: &[u8]) -> Result<(), String> {
        self.gdb_write_pa(hart, addr, data)
    }
    fn walk_pte(&mut self, hart: usize, va: u64) -> PteWalk {
        self.gdb_walk(hart, va)
    }
    fn satp(&self, hart: usize) -> u64 {
        self.gdb_satp(hart)
    }
    fn pc(&self, hart: usize) -> u64 {
        self.hart_pcs().get(hart).copied().unwrap_or(0)
    }
    fn step_round(&mut self) -> (Option<SystemOutcome>, u64) {
        self.gdb_step_round()
    }
    fn step_single(&mut self, hart: usize, blocks: bool) -> (Option<SystemOutcome>, u64) {
        self.gdb_step_single(hart, blocks)
    }
    fn breakpoint_hit(&self, breakpoints: &HashSet<u64>) -> Option<usize> {
        self.gdb_breakpoint_hit(breakpoints)
    }
    fn set_watchpoints(&mut self, wps: &[Watchpoint]) {
        self.gdb_set_watchpoints(wps);
    }
    fn watch_hit(&self) -> Option<(usize, WatchpointHit)> {
        self.gdb_watch_hit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtb::build_dtb;

    /// Read physical RAM bytes in tests (through the shared bus
    /// snapshot — the old `bus.inner().borrow().ram[..]` indexing
    /// is gone with the RefCell bus).
    fn ram(emu: &SystemEmulator, addr: u64, len: usize) -> Vec<u8> {
        emu.shared.bus.ram_snapshot(addr, len).unwrap()
    }
    use rv_core::{
        CSR_MEDELEG, CSR_MEPC, CSR_MIDELEG, CSR_MIE, CSR_MIP, CSR_MSTATUS, CSR_SCAUSE, CSR_SIE,
        CSR_STVEC, MIP_MTIP, MIP_STIP, MSTATUS_MPP_SHIFT,
    };

    /// The sample hello ELF from the proven core's workspace. It
    /// prints three lines (UART, SBI putchar, SBI DBCN) and halts
    /// with exit code 0. The path is relative to this crate's
    /// manifest dir in the monorepo layout (`crates/rv-devices`
    /// under the repo root, three levels below the workspace
    /// parent, which holds `riscv-emulator-android` as a sibling
    /// of the repo checkout).
    fn hello_elf_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../riscv-emulator-android/sample/hello/hello.elf")
    }

    #[test]
    fn with_harts_clamps_to_documented_1_to_16() {
        // The 1..=16 limit was documented here and enforced by the
        // CLI, GUI and snapshot loader, but the library constructor
        // only clamped the low end: 17+ (and 32+, past the CLINT's
        // u32 MSIP mask) built an out-of-spec machine.
        assert_eq!(SystemEmulator::with_harts(1024 * 1024, 0).hart_count(), 1);
        assert_eq!(SystemEmulator::with_harts(1024 * 1024, 1).hart_count(), 1);
        assert_eq!(SystemEmulator::with_harts(1024 * 1024, 16).hart_count(), 16);
        assert_eq!(SystemEmulator::with_harts(1024 * 1024, 17).hart_count(), 16);
        assert_eq!(SystemEmulator::with_harts(1024 * 1024, 64).hart_count(), 16);
    }

    #[test]
    fn hello_elf_boots_and_prints_three_lines() {
        let path = hello_elf_path();
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("cannot read hello ELF at {}: {e}", path.display()));
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu.load_elf(&bytes).expect("hello ELF loads");
        assert_eq!(info.entry, RAM_BASE);
        // Bare-metal: no delegation, M-mode entry.
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIDELEG), 0);
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Machine);
        let result = emu.run(SystemRunOptions {
            max_steps: 1_000_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(
            emu.uart_output(),
            b"hello from rv64emu\r\nsbi: hello\r\ndbcn: hello\r\n"
        );
    }

    // -- GUI stage 7 power guests (hand-assembled, S-mode) ----
    //
    // Tiny encoders for the synthetic power guests below.
    // Registers: t0=5, t1=6, t2=7, a0=10, a1=11, a2=12,
    // a6=16, a7=17.
    fn enc_addi(rd: u32, rs1: u32, imm: i32) -> u32 {
        ((imm as u32 & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13
    }
    fn enc_lui(rd: u32, imm20: u32) -> u32 {
        (imm20 << 12) | (rd << 7) | 0x37
    }
    fn enc_auipc(rd: u32, imm20: u32) -> u32 {
        (imm20 << 12) | (rd << 7) | 0x17
    }
    fn enc_add(rd: u32, rs1: u32, rs2: u32) -> u32 {
        (rs2 << 20) | (rs1 << 15) | (rd << 7) | 0x33
    }
    fn enc_csrr(rd: u32, csr: u32) -> u32 {
        (csr << 20) | (2 << 12) | (rd << 7) | 0x73
    }
    fn enc_csrw(csr: u32, rs1: u32) -> u32 {
        (csr << 20) | (rs1 << 15) | (1 << 12) | 0x73
    }
    fn enc_sd(rs2: u32, rs1: u32, imm: i32) -> u32 {
        let imm = imm as u32;
        ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | ((imm & 0x1f) << 7) | 0x23
    }
    fn enc_sb(rs2: u32, rs1: u32, imm: i32) -> u32 {
        let imm = imm as u32;
        ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | ((imm & 0x1f) << 7) | 0x23
    }
    fn enc_bne(rs1: u32, rs2: u32, imm: i32) -> u32 {
        let imm = imm as u32;
        (((imm >> 12) & 1) << 31)
            | (((imm >> 5) & 0x3f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (1 << 12)
            | (((imm >> 1) & 0xf) << 8)
            | (((imm >> 11) & 1) << 7)
            | 0x63
    }
    fn put32(buf: &mut [u8], off: usize, w: u32) {
        buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    /// Halt sequence at `off`: a0 = 0xdead, a1 = code, ebreak.
    fn put_halt(buf: &mut [u8], off: usize, code: i32) {
        put32(buf, off, enc_lui(10, 0xe));
        put32(buf, off + 4, enc_addi(10, 10, -0x153));
        put32(buf, off + 8, enc_addi(11, 0, code));
        put32(buf, off + 12, 0x0010_0073); // ebreak
    }
    /// Write one byte to the UART at `off`.
    fn put_uart(buf: &mut [u8], off: usize, byte: u8) {
        put32(buf, off, enc_lui(5, 0x10000)); // t0 = UART
        put32(buf, off + 4, enc_addi(6, 0, byte as i32));
        put32(buf, off + 8, enc_sb(6, 5, 0));
    }
    /// Arm hart 0's mtimecmp `ticks` in the future at `off`
    /// (7 instructions). CLINT mtimecmp hart 0 = 0x2004000.
    fn put_arm_timer(buf: &mut [u8], off: usize, ticks: u32) {
        put32(buf, off, enc_csrr(6, 0xc01)); // t1 = time
        put32(buf, off + 4, enc_lui(7, ticks >> 12)); // t2 = ticks hi
        put32(buf, off + 8, enc_addi(7, 7, (ticks & 0xfff) as i32));
        put32(buf, off + 12, enc_add(6, 6, 7)); // t1 += t2
        put32(buf, off + 16, enc_lui(5, 0x2004)); // t0 = mtimecmp
        put32(buf, off + 20, enc_sd(6, 5, 0));
    }
    /// Load a power guest at RAM_BASE in S-mode (the Linux
    /// boot shape: risky is the firmware, ECALL-S is SBI).
    fn power_guest(blob: &[u8]) -> SystemEmulator {
        let mut emu = SystemEmulator::with_default_ram();
        assert!(emu.load_binary(blob, RAM_BASE));
        emu.cpu.pc = RAM_BASE;
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // Firmware handoff state, as load_linux_kernel leaves
        // it: S-level interrupts delegated to S-mode and the
        // PMP grant in place.
        emu.cpu.csrs.apply_handoff_delegation();
        emu.cpu.csrs.apply_firmware_pmp();
        emu
    }
    /// SBI SUSP guest: arm the timer, suspend-to-RAM with
    /// resume at +0x100 and opaque 0x77; the resume entry
    /// checks a0 = hartid / a1 = opaque, writes 'W', halts 0.
    /// Falling through the ECALL (suspend returned) halts 9.
    fn susp_guest(timer_ticks: u32) -> Vec<u8> {
        let mut blob = vec![0u8; 0x200];
        put_arm_timer(&mut blob, 0x00, timer_ticks);
        // a7 = SUSP (0x53555350), a6 = 0, a0 = 0 (to RAM),
        // a1 = resume (+0x100), a2 = 0x77.
        put32(&mut blob, 0x18, enc_lui(17, 0x53555));
        put32(&mut blob, 0x1c, enc_addi(17, 17, 0x350));
        put32(&mut blob, 0x20, enc_addi(16, 0, 0));
        put32(&mut blob, 0x24, enc_addi(10, 0, 0));
        put32(&mut blob, 0x28, enc_auipc(11, 0));
        put32(&mut blob, 0x2c, enc_addi(11, 11, 0x100 - 0x28));
        put32(&mut blob, 0x30, enc_addi(12, 0, 0x77));
        put32(&mut blob, 0x34, 0x0000_0073); // ecall
        put_halt(&mut blob, 0x38, 9);
        // Resume entry at +0x100.
        put32(&mut blob, 0x100, enc_bne(10, 0, 0x28)); // a0 != 0 -> fail
        put32(&mut blob, 0x104, enc_addi(5, 0, 0x77));
        put32(&mut blob, 0x108, enc_bne(11, 5, 0x20)); // a1 != 0x77 -> fail
        put_uart(&mut blob, 0x10c, b'W');
        put_halt(&mut blob, 0x118, 0);
        put_halt(&mut blob, 0x128, 3); // fail
        blob
    }

    #[test]
    fn susp_guest_sleeps_and_wakes_on_timer() {
        let mut emu = power_guest(&susp_guest(50_000));
        let result = emu.run(SystemRunOptions {
            max_steps: 100_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Suspended);
        assert!(emu.is_system_suspended());
        assert!(emu.uart_output().is_empty());
        // Deadline not reached: still asleep.
        assert_eq!(emu.poll_wake(), None);
        // Time passes while asleep; the timer wake fires.
        emu.advance_time(60_000);
        assert_eq!(emu.poll_wake(), Some(WakeSource::Timer));
        assert!(!emu.is_system_suspended());
        let result = emu.run(SystemRunOptions {
            max_steps: 100_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(emu.uart_output(), b"W");
    }

    #[test]
    fn susp_guest_wakes_on_uart_input() {
        // Timer effectively never: only the typing wakes it.
        let mut emu = power_guest(&susp_guest(0x9890_0000));
        let result = emu.run(SystemRunOptions {
            max_steps: 100_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Suspended);
        assert_eq!(emu.poll_wake(), None);
        emu.push_input(b'x');
        assert_eq!(emu.poll_wake(), Some(WakeSource::UartInput));
        let result = emu.run(SystemRunOptions {
            max_steps: 100_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(emu.uart_output(), b"W");
    }

    #[test]
    fn srst_guest_powers_off_and_reboots() {
        for (reset_type, want) in [
            (0, SystemOutcome::PoweredOff),
            (1, SystemOutcome::Reboot { cold: true }),
            (2, SystemOutcome::Reboot { cold: false }),
        ] {
            let mut blob = vec![0u8; 0x100];
            // a7 = SRST (0x53525354), a6 = 0, a0 = type, a1 = 0.
            put32(&mut blob, 0x00, enc_lui(17, 0x53525));
            put32(&mut blob, 0x04, enc_addi(17, 17, 0x354));
            put32(&mut blob, 0x08, enc_addi(16, 0, 0));
            put32(&mut blob, 0x0c, enc_addi(10, 0, reset_type));
            put32(&mut blob, 0x10, enc_addi(11, 0, 0));
            put32(&mut blob, 0x14, 0x0000_0073); // ecall
            put_halt(&mut blob, 0x18, 9); // returned: failure
            let mut emu = power_guest(&blob);
            let result = emu.run(SystemRunOptions {
                max_steps: 100_000,
                trace: false,
            });
            assert_eq!(result.outcome, want, "reset_type {reset_type}");
        }
    }

    #[test]
    fn hsm_hart_suspend_retentive_wakes_on_timer() {
        let mut blob = vec![0u8; 0x200];
        // Enable STIE (sie bit 5) so the timer is a wake source.
        put32(&mut blob, 0x00, enc_addi(5, 0, 0x20));
        put32(&mut blob, 0x04, enc_csrw(0x104, 5)); // csrw sie, t0
        put_arm_timer(&mut blob, 0x08, 50_000);
        // a7 = HSM (0x48534d), a6 = 3, a0 = 0 (retentive).
        put32(&mut blob, 0x20, enc_lui(17, 0x485));
        put32(&mut blob, 0x24, enc_addi(17, 17, 0x34d));
        put32(&mut blob, 0x28, enc_addi(16, 0, 3));
        put32(&mut blob, 0x2c, enc_addi(10, 0, 0));
        put32(&mut blob, 0x30, 0x0000_0073); // ecall (parks here)
                                             // Resume past the ECALL with a0 = 0.
        put32(&mut blob, 0x34, enc_bne(10, 0, 0x20));
        put_uart(&mut blob, 0x38, b'H');
        put_halt(&mut blob, 0x44, 0);
        put_halt(&mut blob, 0x54, 3); // fail
        let mut emu = power_guest(&blob);
        let result = emu.run(SystemRunOptions {
            max_steps: 1_000_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(emu.uart_output(), b"H");
        assert_eq!(emu.hart_state(0), HartState::Started);
    }

    #[test]
    fn hsm_hart_suspend_non_retentive_resumes_at_address() {
        let mut blob = vec![0u8; 0x200];
        put32(&mut blob, 0x00, enc_addi(5, 0, 0x20));
        put32(&mut blob, 0x04, enc_csrw(0x104, 5)); // csrw sie, t0
        put_arm_timer(&mut blob, 0x08, 50_000);
        // a7 = HSM, a6 = 3, a0 = 1 (non-retentive),
        // a1 = resume (+0x100), a2 = 0x55.
        put32(&mut blob, 0x20, enc_lui(17, 0x485));
        put32(&mut blob, 0x24, enc_addi(17, 17, 0x34d));
        put32(&mut blob, 0x28, enc_addi(16, 0, 3));
        put32(&mut blob, 0x2c, enc_addi(10, 0, 1));
        put32(&mut blob, 0x30, enc_auipc(11, 0));
        put32(&mut blob, 0x34, enc_addi(11, 11, 0x100 - 0x30));
        put32(&mut blob, 0x38, enc_addi(12, 0, 0x55));
        put32(&mut blob, 0x3c, 0x0000_0073); // ecall (parks here)
        put_halt(&mut blob, 0x40, 9); // fell through: failure
                                      // Resume entry: a0 = hartid, a1 = opaque.
        put32(&mut blob, 0x100, enc_bne(10, 0, 0x28));
        put32(&mut blob, 0x104, enc_addi(5, 0, 0x55));
        put32(&mut blob, 0x108, enc_bne(11, 5, 0x20));
        put_uart(&mut blob, 0x10c, b'N');
        put_halt(&mut blob, 0x118, 0);
        put_halt(&mut blob, 0x128, 3); // fail
        let mut emu = power_guest(&blob);
        let result = emu.run(SystemRunOptions {
            max_steps: 1_000_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(emu.uart_output(), b"N");
    }

    #[test]
    fn snapshot_of_sleeping_guest_restores_sleeping() {
        let mut emu = power_guest(&susp_guest(0x9890_0000));
        let result = emu.run(SystemRunOptions {
            max_steps: 100_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Suspended);
        // Console input typed while asleep: queued in the
        // device and recorded as the wake source. Both must
        // survive the snapshot.
        assert_eq!(emu.push_console_input(b"hi"), 2);
        let bytes = emu.save_snapshot_bytes();
        let decoded = crate::snapshot::decode(&bytes).expect("snapshot decodes");
        assert_eq!(decoded.virtio.len(), 7);
        let con = decoded.virtio[6]
            .console
            .as_ref()
            .expect("console state saved");
        assert_eq!(con.pending_rx, b"hi");
        assert!(decoded.power.system.is_some());
        // Restore into a fresh emulator: lands sleeping, the
        // recorded console wake fires, the guest resumes.
        let mut emu2 = SystemEmulator::with_default_ram();
        emu2.restore_snapshot_bytes(&bytes, None)
            .expect("snapshot restores");
        assert!(emu2.is_system_suspended());
        assert_eq!(emu2.poll_wake(), Some(WakeSource::ConsoleInput));
        let result = emu2.run(SystemRunOptions {
            max_steps: 100_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(emu2.uart_output(), b"W");
    }

    #[test]
    fn delegated_ecall_u_reaches_the_s_mode_handler() {
        // Regression: a delegated ECALL-U is a syscall to the
        // S-mode kernel, NOT an SBI call. The runner used to
        // treat every ECALL as SBI: handle_sbi answered
        // NOT_SUPPORTED for the syscall number and
        // return_from_ecall jumped to the stale MEPC+4 in
        // U-mode (RustOS init died on its first getpid with an
        // instruction page fault at the kernel's last SBI
        // return address). Hand-assembled guest (bare mode,
        // satp=0): S-mode installs stvec, drops to U-mode with
        // sepc=ucode; U-mode does one ECALL; the S handler
        // writes 'S' to the UART, advances sepc by 4 and srets;
        // U-mode then halts with exit code 0.
        fn put(buf: &mut [u8], off: usize, w: u32) {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut blob = vec![0u8; 0x214];
        // S-mode setup at 0x80200000.
        put(&mut blob, 0x000, 0x0000_0297); // auipc t0, 0
        put(&mut blob, 0x004, 0x1002_8293); // addi t0, t0, 0x100 (handler)
        put(&mut blob, 0x008, 0x1052_9073); // csrw stvec, t0
        put(&mut blob, 0x00c, 0x0000_0297); // auipc t0, 0 (t0 = 0x8020000c)
        put(&mut blob, 0x010, 0x1f42_8293); // addi t0, t0, 0x1f4 (ucode)
        put(&mut blob, 0x014, 0x1412_9073); // csrw sepc, t0
        put(&mut blob, 0x018, 0x0200_0313); // addi t1, x0, 0x20 (SPIE)
        put(&mut blob, 0x01c, 0x1003_1073); // csrw sstatus, t1
        put(&mut blob, 0x020, 0x1020_0073); // sret
                                            // S-mode handler at 0x80200100.
        put(&mut blob, 0x100, 0x1000_0537); // lui a0, 0x10000 (UART)
        put(&mut blob, 0x104, 0x0530_0593); // addi a1, x0, 'S'
        put(&mut blob, 0x108, 0x00b5_0023); // sb a1, 0(a0)
        put(&mut blob, 0x10c, 0x1410_22f3); // csrr t0, sepc
        put(&mut blob, 0x110, 0x0042_8293); // addi t0, t0, 4
        put(&mut blob, 0x114, 0x1412_9073); // csrw sepc, t0
        put(&mut blob, 0x118, 0x1020_0073); // sret
                                            // U-mode code at 0x80200200.
        put(&mut blob, 0x200, 0x0000_0073); // ecall
        put(&mut blob, 0x204, 0x0000_e537); // lui a0, 0xe (a0 = 0xe000)
        put(&mut blob, 0x208, 0xead5_0513); // addi a0, a0, -0x153 (0xdead)
        put(&mut blob, 0x20c, 0x0000_0593); // addi a1, x0, 0
        put(&mut blob, 0x210, 0x0010_0073); // ebreak (halt 0)
        let mut emu = SystemEmulator::with_default_ram();
        assert!(emu.load_binary(&blob, 0x8020_0000));
        emu.cpu.pc = 0x8020_0000;
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // Firmware delegates ECALL-U to S-mode, as Linux/RustOS expect.
        emu.cpu.csrs.raw_write(CSR_MEDELEG, 0x100);
        let result = emu.run(SystemRunOptions {
            max_steps: 1_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(emu.uart_output(), b"S");
    }

    #[test]
    fn load_linux_kernel_flat_image_layout() {
        // A fake flat Image: magic RSC\x05 at 0x38, 0x1000 bytes.
        let mut image = vec![0u8; 0x1000];
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        let initrd = b"fake-initrd";
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&image, Some(initrd), "console=ttyS0")
            .expect("flat Image loads");
        assert_eq!(info.entry, KERNEL_FLAT_LOAD);
        assert_eq!(emu.cpu.pc, KERNEL_FLAT_LOAD);
        // OpenSBI-style handoff: S-mode, delegation, a0/a1.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIDELEG), 0x222);
        assert_eq!(emu.cpu.reg(10), 0); // a0 = hartid
        let dtb_addr = RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP;
        assert_eq!(emu.cpu.reg(11), dtb_addr); // a1 = DTB
        assert_eq!(emu.dtb_addr, Some(dtb_addr));
        // The DTB sits at dtb_addr with the FDT magic bytes
        // (0xd00dfeed, big-endian on the wire).
        assert_eq!(
            ram(&emu, dtb_addr, 4),
            vec![0xd0, 0x0d, 0xfe, 0xed],
            "DTB magic at the DTB address"
        );
        // The initrd sits just below the DTB.
        let initrd_start = dtb_addr - initrd.len() as u64;
        assert_eq!(ram(&emu, initrd_start, initrd.len()), initrd.to_vec());
    }

    #[test]
    fn load_linux_kernel_flat_image_installs_firmware_pmp() {
        // (Stage 8, PMP): the kernel handoff enters S-mode, and
        // with PMP present S/U accesses fault unless firmware
        // grants them — so the handoff installs one unlocked
        // NAPOT RWX entry over all memory, like OpenSBI.
        let mut image = vec![0u8; 0x1000];
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        let mut emu = SystemEmulator::with_default_ram();
        emu.load_linux_kernel(&image, None, "console=ttyS0")
            .expect("flat Image loads");
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(
            emu.cpu.csrs.raw(rv_core::CSR_PMPCFG0),
            rv_core::PMP_FIRMWARE_CFG
        );
        assert_eq!(
            emu.cpu.csrs.raw(rv_core::CSR_PMPADDR0),
            rv_core::PMPADDR_MASK
        );
    }

    #[test]
    fn load_linux_kernel_elf_kernel_gets_sbi_handoff() {
        // The hello ELF stands in for a vmlinux: it is a valid ELF
        // kernel as far as the loader is concerned.
        let bytes = std::fs::read(hello_elf_path()).expect("hello ELF present");
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&bytes, None, "console=ttyS0")
            .expect("ELF kernel loads");
        assert_eq!(info.entry, RAM_BASE);
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(emu.cpu.reg(10), 0);
        assert_eq!(
            emu.cpu.reg(11),
            RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP
        );
    }

    /// Build a minimal ELF64-LE RISC-V executable in memory for
    /// loader tests. `segments` are (p_vaddr, p_paddr, file bytes,
    /// mem_size); file bytes are laid out in file order after the
    /// program headers.
    fn make_test_elf(entry: u64, segments: &[(u64, u64, &[u8], u64)]) -> Vec<u8> {
        let phnum = segments.len();
        let phoff = 64u64;
        let mut data_off = phoff + 56 * phnum as u64;
        let mut offsets = Vec::with_capacity(phnum);
        for (_, _, bytes, _) in segments {
            offsets.push(data_off);
            data_off += bytes.len() as u64;
        }
        let mut elf = vec![0u8; data_off as usize];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // 64-bit
        elf[5] = 1; // little-endian
        elf[6] = 1; // ELF version
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&243u16.to_le_bytes()); // EM_RISCV
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[24..32].copy_from_slice(&entry.to_le_bytes());
        elf[32..40].copy_from_slice(&phoff.to_le_bytes());
        elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&(phnum as u16).to_le_bytes());
        for (i, (vaddr, paddr, bytes, memsz)) in segments.iter().enumerate() {
            let off = phoff as usize + i * 56;
            elf[off..off + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
            elf[off + 4..off + 8].copy_from_slice(&5u32.to_le_bytes()); // R+X
            elf[off + 8..off + 16].copy_from_slice(&offsets[i].to_le_bytes());
            elf[off + 16..off + 24].copy_from_slice(&vaddr.to_le_bytes());
            elf[off + 24..off + 32].copy_from_slice(&paddr.to_le_bytes());
            elf[off + 32..off + 40].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            elf[off + 40..off + 48].copy_from_slice(&memsz.to_le_bytes());
            elf[off + 48..off + 56].copy_from_slice(&0x1000u64.to_le_bytes());
            let start = offsets[i] as usize;
            elf[start..start + bytes.len()].copy_from_slice(bytes);
        }
        elf
    }

    #[test]
    fn load_linux_kernel_relocates_vmlinux_offsets() {
        // the reference vmlinux (`readelf -l`): every PT_LOAD p_paddr
        // is an offset from the image start (0x0, 0xe00000,
        // 0x1000000, 0x1200000, 0x1800000, 0x1a00000) and e_entry is
        // the kernel virtual address of the image start
        // (0xffffffff80000000). The image base is KERNEL_FLAT_LOAD
        // (0x80200000) — the same address the flat-Image path and
        // QEMU use. Relocating by RAM_BASE instead landed the whole
        // image 2 MiB too low (entry 0x80000000) and the kernel died
        // in its first ~24 instructions.
        let elf = make_test_elf(
            0xffff_ffff_8000_0000,
            &[
                // First segment: real file bytes at the image start,
                // 2 MiB mostly BSS.
                (0xffff_ffff_8000_0000, 0x0, &[0x11; 0x100], 0x200000),
                (0xffff_ffff_80e0_0000, 0xe00000, &[0xAA; 0x1000], 0x1000),
                (0xffff_ffff_8100_0000, 0x1000000, &[0xBB; 0x2000], 0x3000),
                (0xffff_ffff_8120_0000, 0x1200000, &[0xCC; 0x100], 0x100),
            ],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "console=ttyS0")
            .expect("vmlinux-shaped ELF loads");
        assert_eq!(info.entry, KERNEL_FLAT_LOAD);
        assert_eq!(emu.cpu.pc, KERNEL_FLAT_LOAD);
        assert_eq!(
            info.segments.iter().map(|s| s.paddr).collect::<Vec<_>>(),
            vec![
                KERNEL_FLAT_LOAD,
                KERNEL_FLAT_LOAD + 0xe00000,
                KERNEL_FLAT_LOAD + 0x1000000,
                KERNEL_FLAT_LOAD + 0x1200000,
            ]
        );
        // File bytes landed at the relocated addresses; BSS zeroed.
        // No collision with the DTB reservation at the top of RAM,
        // and the DTB is really there.
        let dtb_addr = RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP;
        assert!(info
            .segments
            .iter()
            .all(|s| s.paddr + s.mem_size <= dtb_addr));
        {
            // The 2 MiB below the image start stays zero.
            assert!(ram(&emu, RAM_BASE, 0x200000).iter().all(|&b| b == 0));
            assert_eq!(ram(&emu, RAM_BASE + 0x200000, 0x100), vec![0x11; 0x100]);
            assert!(ram(&emu, RAM_BASE + 0x200100, 0x400000 - 0x200100)
                .iter()
                .all(|&b| b == 0));
            assert_eq!(ram(&emu, RAM_BASE + 0x1000000, 0x1000), vec![0xAA; 0x1000]);
            assert_eq!(ram(&emu, RAM_BASE + 0x1200000, 0x2000), vec![0xBB; 0x2000]);
            assert_eq!(ram(&emu, RAM_BASE + 0x1400000, 0x100), vec![0xCC; 0x100]);
            assert!(ram(&emu, RAM_BASE + 0x1202000, 0x1000)
                .iter()
                .all(|&b| b == 0));
            assert_eq!(ram(&emu, dtb_addr, 4), vec![0xd0, 0x0d, 0xfe, 0xed]);
        }
        // S-mode handoff as usual.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.csrs.raw(CSR_MEDELEG), 0xb159);
        assert_eq!(emu.cpu.reg(10), 0);
        assert_eq!(emu.cpu.reg(11), dtb_addr);
    }

    #[test]
    fn load_linux_kernel_entry_offset_within_image() {
        // The entry translation is an offset from the image start
        // too: an entry 2 MiB into the image starts 2 MiB past
        // KERNEL_FLAT_LOAD, not at RAM_BASE + 2 MiB.
        let elf = make_test_elf(
            0xffff_ffff_8020_0000,
            &[(0xffff_ffff_8000_0000, 0x0, &[0x11; 0x10], 0x10)],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "")
            .expect("mid-image entry loads");
        assert_eq!(info.entry, KERNEL_FLAT_LOAD + 0x200000);
        assert_eq!(emu.cpu.pc, KERNEL_FLAT_LOAD + 0x200000);
        assert_eq!(info.segments[0].paddr, KERNEL_FLAT_LOAD);
    }

    #[test]
    fn load_linux_kernel_elf_and_flat_image_agree_on_load_address() {
        // The ELF path and the flat-Image path must start the same
        // kernel at the same address: KERNEL_FLAT_LOAD. Before the
        // fix the ELF path started 2 MiB lower (RAM_BASE), so the
        // same kernel booted flat but died instantly as an ELF.
        let mut image = vec![0u8; 0x1000];
        image[0..0x10].copy_from_slice(&[0x5A; 0x10]);
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        let elf = make_test_elf(
            0xffff_ffff_8000_0000,
            &[(0xffff_ffff_8000_0000, 0x0, &[0x5A; 0x10], 0x10)],
        );
        let mut flat_emu = SystemEmulator::with_default_ram();
        let flat_info = flat_emu
            .load_linux_kernel(&image, None, "")
            .expect("flat image loads");
        let mut elf_emu = SystemEmulator::with_default_ram();
        let elf_info = elf_emu
            .load_linux_kernel(&elf, None, "")
            .expect("ELF loads");
        assert_eq!(flat_info.entry, KERNEL_FLAT_LOAD);
        assert_eq!(elf_info.entry, KERNEL_FLAT_LOAD);
        assert_eq!(elf_emu.cpu.pc, flat_emu.cpu.pc);
        assert_eq!(
            ram(&flat_emu, RAM_BASE + 0x200000, 0x10),
            ram(&elf_emu, RAM_BASE + 0x200000, 0x10)
        );
    }

    #[test]
    fn load_linux_kernel_keeps_absolute_addresses() {
        // RustOS-shaped ELF: absolute p_paddr, RAM entry — the
        // relocation must leave it exactly as before.
        let elf = make_test_elf(
            0x8020_0000,
            &[(0x8020_0000, 0x8020_0000, &[0x11; 0x80], 0x100)],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "")
            .expect("absolute ELF loads");
        assert_eq!(info.entry, 0x8020_0000);
        assert_eq!(emu.cpu.pc, 0x8020_0000);
        assert_eq!(info.segments[0].paddr, 0x8020_0000);
        assert_eq!(ram(&emu, RAM_BASE + 0x200000, 0x80), vec![0x11; 0x80]);
        assert!(ram(&emu, RAM_BASE + 0x200080, 0x80).iter().all(|&b| b == 0));
    }

    #[test]
    fn load_linux_kernel_places_dtb_below_top_of_chosen_ram() {
        // The DTB sits 1 MiB below the top of RAM — at 512 MiB
        // that is 0x9ff00000, not the 128 MiB address 0x87f00000.
        // A guest that trusts the DTB for its RAM size (RustV's
        // M7 faulted on a store to 0x88000000, one past 128 MiB)
        // must be handed the size the machine actually has.
        let elf = make_test_elf(
            0x8020_0000,
            &[(0x8020_0000, 0x8020_0000, &[0x11; 0x80], 0x100)],
        );
        let mut emu = SystemEmulator::new(512 * 1024 * 1024);
        emu.load_linux_kernel(&elf, None, "").expect("ELF loads");
        assert_eq!(
            emu.dtb_addr,
            Some(RAM_BASE + 512 * 1024 * 1024 - DTB_OFFSET_FROM_TOP)
        );
        assert_eq!(emu.cpu.regs[11], emu.dtb_addr.unwrap(), "a1 = DTB address");
        assert_eq!(emu.ram_size, 512 * 1024 * 1024);
    }

    #[test]
    fn load_linux_kernel_keeps_ram_entry_when_segments_relocate() {
        // Mixed shape: segments are RAM offsets but the entry is
        // already a physical RAM address — the entry is left alone.
        let elf = make_test_elf(
            0x8020_0000,
            &[(0xffff_ffff_80e0_0000, 0xe00000, &[0xAA; 0x10], 0x10)],
        );
        let mut emu = SystemEmulator::with_default_ram();
        let info = emu
            .load_linux_kernel(&elf, None, "")
            .expect("mixed-shape ELF loads");
        assert_eq!(info.entry, 0x8020_0000);
        assert_eq!(emu.cpu.pc, 0x8020_0000);
        assert_eq!(info.segments[0].paddr, KERNEL_FLAT_LOAD + 0xe00000);
    }

    #[test]
    fn load_elf_does_not_relocate_vmlinux_offsets() {
        // The relocation is Linux-kernel-path only: bare-metal
        // load_elf still takes p_paddr literally, so a
        // vmlinux-shaped ELF is still refused there.
        let elf = make_test_elf(
            0xffff_ffff_8020_0000,
            &[(0xffff_ffff_8000_0000, 0x0, &[], 0x200000)],
        );
        let mut emu = SystemEmulator::with_default_ram();
        assert_eq!(emu.load_elf(&elf), Err(LoadError::SegmentOutOfRam));
    }

    #[test]
    fn load_linux_kernel_rejects_image_reaching_the_dtb() {
        // A segment whose memory image runs into the DTB reservation
        // at the top of RAM is refused instead of letting the DTB
        // write clobber it.
        let elf = make_test_elf(
            0xffff_ffff_8020_0000,
            &[(
                0xffff_ffff_8000_0000,
                0x0,
                &[0xAA; 0x10],
                0x8000000, // 128 MiB image
            )],
        );
        let mut emu = SystemEmulator::with_default_ram();
        assert_eq!(
            emu.load_linux_kernel(&elf, None, ""),
            Err(LoadError::SegmentOutOfRam)
        );
    }

    #[test]
    fn load_elf_rejects_bad_files() {
        let mut emu = SystemEmulator::with_default_ram();
        assert_eq!(
            emu.load_elf(b"not an elf"),
            Err(LoadError::BadElf("file too short to be an ELF"))
        );
        assert_eq!(
            emu.load_elf(&[0u8; 64]),
            Err(LoadError::BadElf("bad magic"))
        );
        // A flat Image is not an ELF either — but load_linux_kernel
        // accepts it; load_elf must not.
        let mut image = vec![0u8; 0x1000];
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        assert!(emu.load_elf(&image).is_err());
        assert!(emu.load_linux_kernel(&image, None, "").is_ok());
    }

    #[test]
    fn stdin_receiver_feeds_the_uart() {
        let mut emu = SystemEmulator::with_default_ram();
        let (tx, rx) = std::sync::mpsc::channel::<u8>();
        emu.set_stdin_receiver(rx);
        tx.send(b'k').unwrap();
        tx.send(b'\n').unwrap();
        // The drain thread forwards asynchronously: wait (bounded)
        // for both bytes to land in the UART FIFO.
        let start = std::time::Instant::now();
        while emu.shared.bus.uart_input_len() < 2 {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "stdin drain thread did not deliver the bytes"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Both bytes reached the UART FIFO and raised its IRQ.
        assert_eq!(emu.shared.bus.uart_input_len(), 2);
        assert_ne!(emu.shared.bus.plic_pending_bits() & (1 << 10), 0);
        // A second pump with nothing queued changes nothing.
        emu.pump();
        assert_eq!(emu.shared.bus.uart_input_len(), 2);
    }

    #[test]
    fn dtb_builds_valid_header() {
        let dtb = build_dtb(128 * 1024 * 1024, "console=ttyS0", None);
        let magic = u32::from_be_bytes(dtb[0..4].try_into().unwrap());
        assert_eq!(magic, 0xd00dfeed);
        let totalsize = u32::from_be_bytes(dtb[4..8].try_into().unwrap()) as usize;
        assert_eq!(totalsize, dtb.len());
        let version = u32::from_be_bytes(dtb[20..24].try_into().unwrap());
        assert_eq!(version, 17);
        assert!(dtb.len() > 40);
    }

    #[test]
    fn ebreak_dead_halts_with_exit_code() {
        let mut emu = SystemEmulator::with_default_ram();
        // ebreak at RAM_BASE; a0/a1 preset by the test harness.
        emu.shared
            .bus
            .write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.set_reg(10, 0xdead);
        emu.cpu.set_reg(11, 42);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(42));
    }

    #[test]
    fn ebreak_without_dead_magic_fails() {
        let mut emu = SystemEmulator::with_default_ram();
        emu.shared
            .bus
            .write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert!(matches!(result.outcome, SystemOutcome::Failed(_)));
    }

    #[test]
    fn trap_to_uninstalled_handler_fails() {
        let mut emu = SystemEmulator::with_default_ram();
        // 0xffffffff is an illegal instruction; mtvec is 0, so the
        // trap has nowhere to go.
        emu.shared
            .bus
            .write_ram(RAM_BASE, &0xffff_ffffu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert!(
            matches!(result.outcome, SystemOutcome::Failed(_)),
            "got {:?} after {} steps",
            result.outcome,
            result.steps
        );
    }

    /// Craft the post-take_interrupt state by hand (M-mode, pc == 0
    /// because mtvec is unset, MEPC = the interrupted address, MPP =
    /// S) and check the firmware forward.
    fn forward_setup() -> SystemEmulator {
        let mut emu = SystemEmulator::with_default_ram();
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Machine;
        emu.cpu.pc = 0;
        emu.cpu.csrs.raw_write(CSR_MEPC, RAM_BASE + 0x100);
        let mstatus = emu.cpu.csrs.raw(CSR_MSTATUS);
        emu.cpu.csrs.raw_write(
            CSR_MSTATUS,
            (mstatus & !((0b11) << MSTATUS_MPP_SHIFT)) | (1 << MSTATUS_MPP_SHIFT),
        );
        emu
    }

    #[test]
    fn machine_timer_forward_returns_to_supervisor() {
        let mut emu = forward_setup();
        emu.shared.bus.clint().set_mtimecmp(0, 100);
        assert!(forward_taken_machine_interrupt(
            &mut emu.cpu,
            &emu.shared.clone(),
            7
        ));
        // MRET back to the interrupted S-mode code.
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.pc, RAM_BASE + 0x100);
        // STIP is set for the kernel; MTIP is suppressed for this
        // mtimecmp value.
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        // The pump does not re-assert MTIP for the same mtimecmp...
        emu.shared.bus.set_mtime(200); // timer still pending
        emu.pump();
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        // ...but a new mtimecmp re-arms it.
        emu.shared.bus.clint().set_mtimecmp(0, 300);
        emu.pump();
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0); // mtime 200 < 300
        emu.shared.bus.set_mtime(300);
        emu.pump();
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
    }

    #[test]
    fn machine_interrupt_forward_other_causes() {
        let mut emu = forward_setup();
        assert!(forward_taken_machine_interrupt(
            &mut emu.cpu,
            &emu.shared.clone(),
            11
        )); // MEI -> SEIP
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_SEIP, 0);
        let mut emu = forward_setup();
        assert!(forward_taken_machine_interrupt(
            &mut emu.cpu,
            &emu.shared.clone(),
            3
        )); // MSI -> SSIP
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_SSIP, 0);
        let mut emu = forward_setup();
        assert!(!forward_taken_machine_interrupt(
            &mut emu.cpu,
            &emu.shared.clone(),
            9
        )); // SEI: not forwardable
    }

    #[test]
    fn timer_interrupt_reaches_supervisor_through_the_run_loop() {
        let mut emu = SystemEmulator::with_default_ram();
        // `j .` at RAM_BASE: the CPU spins here until interrupted.
        emu.shared
            .bus
            .write_ram(RAM_BASE, &0x0000_006fu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // Enable the machine timer interrupt; the timer is already
        // pending (mtime 0 >= mtimecmp 0).
        emu.cpu.csrs.raw_write(CSR_MIE, MIP_MTIP);
        emu.shared.bus.clint().set_mtimecmp(0, 0);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        // No guest timer handler exists (stvec is 0 and STI is not
        // taken without SIE), so the run just spins to the budget —
        // but the forward must have happened: STIP set, MTIP
        // suppressed, still in S-mode at the loop.
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        assert_ne!(emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP, 0);
        assert_eq!(emu.cpu.csrs.raw(CSR_MIP) & MIP_MTIP, 0);
        assert_eq!(emu.cpu.privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.cpu.pc, RAM_BASE);
    }

    #[test]
    fn timer_tick_reaches_supervisor_without_mtie() {
        // Regression test for the round-11 boot stall: the boot
        // hart idled in WFI forever after "scheduler live" (2B
        // steps, no `rustos> ` prompt, pc in the idle loop). Root
        // cause: STIP was only ever set by the MTIP forward, but
        // the RustOS kernel never sets MIE.MTIE — it enables the
        // timer via sie.STIE only — so MTIP is never taken, the
        // forward never runs, and the tick never reaches S-mode.
        // STIP must be level-driven from the timer (as the old
        // pump did), independent of the MTIP forward.
        let mut emu = SystemEmulator::with_default_ram();
        // `j .` at RAM_BASE: the CPU spins here until interrupted.
        emu.shared
            .bus
            .write_ram(RAM_BASE, &0x0000_006fu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        // The OpenSBI-style handoff delegation (mideleg 0x222):
        // STI is delegated to S, as in the real kernel boot.
        emu.cpu.csrs.apply_handoff_delegation();
        // The kernel's enable: sie.STIE only — MIE.MTIE is NEVER
        // set (mie stays 0), exactly as the real kernel runs.
        // (Use `write`, not `raw_write`: only the aliasing write
        // routes sie.STIE into mie.STIE.)
        emu.cpu.csrs.write(CSR_SIE, MIP_STIP);
        emu.cpu.csrs.raw_write(CSR_MSTATUS, 0x2); // SIE
        emu.shared.bus.clint().set_mtimecmp(0, 0); // timer already pending
                                                   // A plain pump must assert STIP from the timer alone — no
                                                   // MTIP take, no forward.
        emu.pump();
        assert_ne!(
            emu.cpu.csrs.raw(CSR_MIP) & MIP_STIP,
            0,
            "STIP must be level-driven from the timer"
        );
        // And the tick is actually taken: stvec points at a `sret`
        // (0x10200073) at RAM_BASE+0x100, so the hart bounces
        // between the loop and the handler instead of idling.
        emu.shared
            .bus
            .write_ram(RAM_BASE + 0x100, &0x1020_0073u32.to_le_bytes());
        emu.cpu.csrs.raw_write(CSR_STVEC, RAM_BASE + 0x100);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        // The hart took the STI: scause holds the supervisor
        // timer interrupt (cause 5, interrupt bit set). (pc alone
        // cannot prove it — the hart bounces between the `j .`
        // loop and the `sret` handler, so it may end on either.)
        assert_eq!(
            emu.cpu.csrs.raw(CSR_SCAUSE),
            5 | (1u64 << 63),
            "the tick never preempted the idle loop"
        );
    }

    #[test]
    fn sstc_future_deadline_tick_preempts_a_calibrate_like_loop() {
        // Regression probe for the on-box Linux 7.4.0-rc6 boot
        // stall (2026-12-10): the kernel spins in __delay for
        // 2B instructions (interpreter) and 500M (--jit), ending
        // at the same pc, with zero console output — the shape of
        // calibrate_delay waiting for a jiffy that never comes.
        // This guest is that shape in miniature: an S-mode hart
        // arms a FUTURE stimecmp deadline (rdtime + 1000, as the
        // riscv timer driver does with Sstc), enables sie.STIE
        // and sstatus.SIE, then spins in a `j .` loop; the
        // handler counts ticks in RAM and re-arms +1000. The
        // CLINT mtimecmp stays at MAX, so the tick can only come
        // from the Sstc derived STIP — if the tick is taken, the
        // whole Sstc path (deadline, derived STIP, take to S,
        // re-arm) works end to end through the run loop, blocks
        // included. Words assembled with riscv-none-elf-as
        // (.option norvc) from /tmp/sstc_guest.s.
        // NOTE: the handler/counter addresses are built pc-relative
        // (auipc + addi), NOT with `lui`: on RV64 `lui t0, 0x80000`
        // sign-extends to 0xffffffff80000000, which is a kernel VA,
        // not the physical 0x80000000 — the guest would then fault
        // on its first handler fetch (Bare mode, no such PA).
        let setup: [u32; 12] = [
            0x00000297, 0x10028293, 0x10529073, 0x02000293, 0x10429073, 0x00200293, 0x10029073,
            0xc01022f3, 0x3e800313, 0x006282b3, 0x14d29073, 0x0000006f,
        ];
        let handler: [u32; 10] = [
            0x00000297, 0x10028293, 0x0002a303, 0x00130313, 0x0062a023, 0xc01022f3, 0x3e800313,
            0x006282b3, 0x14d29073, 0x10200073,
        ];
        let mut emu = SystemEmulator::with_default_ram();
        for (i, w) in setup.iter().enumerate() {
            emu.shared
                .bus
                .write_ram(RAM_BASE + (i as u64) * 4, &w.to_le_bytes());
        }
        for (i, w) in handler.iter().enumerate() {
            emu.shared
                .bus
                .write_ram(RAM_BASE + 0x100 + (i as u64) * 4, &w.to_le_bytes());
        }
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        emu.cpu.csrs.apply_handoff_delegation();
        let result = emu.run(SystemRunOptions {
            max_steps: 200_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        // At ~1000 ticks per tick plus handler overhead, 200k
        // steps must deliver many ticks; zero means the Sstc
        // tick never preempted the loop.
        let ticks = emu.shared.bus.read_ram_u64(RAM_BASE + 0x200).unwrap_or(0) as u32;
        assert!(
            ticks >= 5,
            "Sstc tick never fired: {ticks} ticks in 200k steps"
        );
        assert_eq!(
            emu.cpu.csrs.raw(CSR_SCAUSE),
            5 | (1u64 << 63),
            "the last take was not the supervisor timer interrupt"
        );
    }

    #[test]
    fn sstc_tick_preempts_a_calibrate_like_loop_under_sv48() {
        // Same Sstc shape as the test above, but the way Linux
        // actually runs it: Sv48 on, and `stvec` a kernel-style
        // VA (0xffffffff80000100) that only resolves through the
        // page tables. The guest builds a 4-level Sv48 tree in
        // Rust (2 MB superpage leaves, A|D set so Svade never
        // faults the walk): VA 0x80000000..0x81000000 identity
        // mapped, and VA 0xffffffff80000000..0xffffffff81000000
        // mapped to the same physical 16 MB. If the tick still
        // fires and the handler (fetched at the high VA, counting
        // through the high VA) runs, then Sstc delivery survives
        // translation exactly as the Linux boot needs it — and a
        // failure here, not in the Bare test, points at the
        // walker / TLB / interrupt-take-under-translation path.
        // Guest words assembled with riscv-none-elf-as
        // (.option norvc) from /tmp/sstc_sv48.s.
        let setup: [u32; 19] = [
            0x800002b7, 0x10028293, 0x10529073, 0x02000293, 0x10429073, 0x00200293, 0x10029073,
            0x00900293, 0x03c29293, 0x00080337, 0x00130313, 0x0062e2b3, 0x18029073, 0x12000073,
            0xc01022f3, 0x3e800313, 0x006282b3, 0x14d29073, 0x0000006f,
        ];
        let handler: [u32; 10] = [
            0x800002b7, 0x20028293, 0x0002a303, 0x00130313, 0x0062a023, 0xc01022f3, 0x3e800313,
            0x006282b3, 0x14d29073, 0x10200073,
        ];
        let mut emu = SystemEmulator::with_default_ram();
        for (i, w) in setup.iter().enumerate() {
            emu.shared
                .bus
                .write_ram(RAM_BASE + (i as u64) * 4, &w.to_le_bytes());
        }
        for (i, w) in handler.iter().enumerate() {
            emu.shared
                .bus
                .write_ram(RAM_BASE + 0x100 + (i as u64) * 4, &w.to_le_bytes());
        }
        // Sv48 tree: L3 root 0x80001000, L2 0x80002000 (low VA) /
        // 0x80005000 (high VA), L1 0x80003000 / 0x80006000.
        fn pte_table(pa: u64) -> u64 {
            ((pa >> 12) << 10) | 0x1
        }
        fn pte_leaf_2m(pa: u64) -> u64 {
            // V|R|W|X|A|D
            ((pa >> 12) << 10) | 0xcf
        }
        let write_pte = |emu: &mut SystemEmulator, table: u64, idx: u64, pte: u64| {
            emu.shared
                .bus
                .write_ram(table + idx * 8, &pte.to_le_bytes());
        };
        let low_va = RAM_BASE; // 0x80000000
        let high_va = 0xffff_ffff_8000_0000u64;
        let vpn = |va: u64, level: u32| (va >> (12 + 9 * level)) & 0x1ff;
        write_pte(&mut emu, 0x80001000, vpn(low_va, 3), pte_table(0x80002000));
        write_pte(&mut emu, 0x80001000, vpn(high_va, 3), pte_table(0x80005000));
        write_pte(&mut emu, 0x80002000, vpn(low_va, 2), pte_table(0x80003000));
        write_pte(&mut emu, 0x80005000, vpn(high_va, 2), pte_table(0x80006000));
        for i in 0..8u64 {
            let pa = RAM_BASE + i * 0x20_0000;
            write_pte(&mut emu, 0x80003000, i, pte_leaf_2m(pa));
            write_pte(&mut emu, 0x80006000, i, pte_leaf_2m(pa));
        }
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        emu.cpu.csrs.apply_handoff_delegation();
        let result = emu.run(SystemRunOptions {
            max_steps: 200_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        let ticks = emu.shared.bus.read_ram_u64(RAM_BASE + 0x200).unwrap_or(0) as u32;
        assert!(
            ticks >= 5,
            "Sstc tick never fired under Sv48: {ticks} ticks in 200k steps"
        );
        assert_eq!(
            emu.cpu.csrs.raw(CSR_SCAUSE),
            5 | (1u64 << 63),
            "the last take was not the supervisor timer interrupt"
        );
    }

    #[test]
    fn dump_on_stall_fires_for_wfi_parked_hart() {
        // WFI with no interrupt enabled/armed: instret freezes at
        // 1 (the WFI itself) and pc parks on the next instruction.
        // The detector must fire long before the step budget, and
        // the dump must show the separating evidence: wfi=true,
        // mtimecmp never armed, time == mtime still advancing.
        let mut emu = SystemEmulator::with_default_ram();
        let mut blob = vec![0u8; 8];
        blob[0..4].copy_from_slice(&0x1050_0073u32.to_le_bytes()); // wfi
        blob[4..8].copy_from_slice(&0x0000_006fu32.to_le_bytes()); // j .
        assert!(emu.load_binary(&blob, RAM_BASE));
        emu.set_dump_on_stall(Some(100));
        let result = emu.run(SystemRunOptions {
            max_steps: 1_000_000,
            trace: false,
        });
        match &result.outcome {
            SystemOutcome::Failed(msg) => assert!(msg.starts_with("dump-on-stall:"), "{msg}"),
            other => panic!("expected dump-on-stall failure, got {other:?}"),
        }
        assert!(result.steps < 1_000, "fired at {} steps", result.steps);
        let dump = emu.stall_dump(100);
        assert!(dump.contains("wfi=true"), "{dump}");
        assert!(dump.contains("mtimecmp=0xffffffffffffffff"), "{dump}");
        assert!(dump.contains("timer_pending=false"), "{dump}");
        // Identity translation in M-mode: bytes at pc are the `j .`.
        assert!(dump.contains("word=0x0000006f"), "{dump}");
    }

    #[test]
    fn dump_on_stall_ignores_busy_loop() {
        // `j .` retires every step: instret advances, so even a
        // tiny stall limit must not fire — the run ends on budget.
        // (A spinning __delay is this shape; the detector is for
        // frozen-instret stalls only.)
        let mut emu = SystemEmulator::with_default_ram();
        emu.shared
            .bus
            .write_ram(RAM_BASE, &0x0000_006fu32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.set_dump_on_stall(Some(10));
        let result = emu.run(SystemRunOptions {
            max_steps: 1_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        // `steps` counts retired instructions now and a block step
        // can retire a chain, so the budget break can overshoot.
        assert!(result.steps >= 1_000);
    }

    #[test]
    fn stall_dump_walks_sv39_pte_chain() {
        // Hand-built Sv39: root @0x80100000 -> L1 @0x80101000 ->
        // leaf 2 MiB superpage mapping VA 0xffffffff80c00000.. to
        // PA 0x80200000, so pc 0xffffffff80c02f5c (the __delay
        // stall pc shape) lands at PA 0x80202f5c. The dump must
        // print both PTE levels and the word at that PA.
        let mut emu = SystemEmulator::with_default_ram();
        let bus = emu.shared.bus.clone();
        let pte = |pa: u64, flags: u64| ((pa >> 12) << 10) | flags;
        // VPN[2] for 0xffffffff80c02f5c is 0x1fe (bits 30..38).
        bus.write_ram(
            0x8010_0000 + 0x1fe * 8,
            &pte(0x8010_1000, 0x1).to_le_bytes(),
        );
        // VPN[1] is 0x006 (bits 21..29); leaf R|W|X|A|D|V.
        bus.write_ram(
            0x8010_1000 + 0x006 * 8,
            &pte(0x8020_0000, 0xcf).to_le_bytes(),
        );
        bus.write_ram(0x8020_2f5c, &0xdead_beefu32.to_le_bytes());
        emu.reset_cpu(0xffff_ffff_80c0_2f5c);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        emu.cpu
            .csrs
            .raw_write(CSR_SATP, (8u64 << 60) | (0x8010_0000 >> 12));
        let dump = emu.stall_dump(42);
        assert!(dump.contains("pte L2"), "{dump}");
        assert!(dump.contains("pte L1"), "{dump}");
        assert!(dump.contains("leaf L1, pa=0x80202f5c"), "{dump}");
        assert!(dump.contains("word=0xdeadbeef"), "{dump}");
    }

    #[test]
    fn smp_four_harts_boot_stopped_and_share_the_bus() {
        let mut emu = SystemEmulator::with_default_ram_harts(4);
        assert_eq!(emu.hart_count(), 4);
        assert_eq!(emu.extra_cpus.len(), 3);
        assert_eq!(emu.cpu.hart_id, 0);
        assert_eq!(emu.extra_cpus[0].hart_id, 1);
        assert_eq!(emu.extra_cpus[2].hart_id, 3);
        // Hart 0 started, the rest stopped.
        assert_eq!(emu.hart_state(0), HartState::Started);
        assert_eq!(emu.hart_state(1), HartState::Stopped);
        assert_eq!(emu.hart_state(3), HartState::Stopped);
        // All harts share one bus: a RAM write through hart 0's
        // view is visible through hart 3's view.
        emu.shared.bus.write_ram(RAM_BASE + 0x100, b"shared");
        assert_eq!(ram(&emu, RAM_BASE + 0x100, 6), b"shared".to_vec());
        // A stopped hart steps as Waiting and never runs: load a
        // halting ebreak at RAM_BASE and run — hart 0 halts, but
        // the stopped harts never even stepped.
        emu.shared
            .bus
            .write_ram(RAM_BASE, &0x0010_0073u32.to_le_bytes());
        emu.reset_cpu(RAM_BASE);
        emu.cpu.set_reg(10, 0xdead);
        emu.cpu.set_reg(11, 7);
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(7));
        assert_eq!(emu.extra_cpus[0].pc, 0);
        assert_eq!(emu.extra_cpus[0].cycles, 0);
    }

    #[test]
    fn smp_linux_kernel_dtb_lists_all_harts() {
        let mut image = vec![0u8; 0x1000];
        image[0x38..0x3c].copy_from_slice(b"RSC\x05");
        let mut emu = SystemEmulator::with_default_ram_harts(4);
        emu.load_linux_kernel(&image, None, "console=ttyS0")
            .expect("flat Image loads");
        let dtb_addr = RAM_BASE + emu.ram_size - DTB_OFFSET_FROM_TOP;
        let off = (dtb_addr - RAM_BASE) as usize;
        let dtb = ram(&emu, dtb_addr, 0x1000);
        // Node names are plain strings in the DTB: cpu@0..cpu@3
        // present, cpu@4 absent.
        for h in 0..4 {
            let name = format!("cpu@{h}\0");
            assert!(
                dtb.windows(name.len()).any(|w| w == name.as_bytes()),
                "DTB lacks {name}"
            );
        }
        assert!(!dtb.windows(6).any(|w| w == b"cpu@4\0"));
        // Hart 0 still gets the OpenSBI handoff.
        assert_eq!(emu.cpu.reg(10), 0);
        assert_eq!(emu.cpu.reg(11), dtb_addr);
    }

    #[test]
    fn hsm_start_enters_s_mode_with_a1_opaque() {
        // Hand-assembled two-hart guest. Hart 0 (S-mode, no
        // delegation, so its ECALL traps to the M firmware) calls
        // SBI HSM hart_start(1, 0x80200100, 0x87000000), then
        // writes '0' to the UART and spins. Hart 1's code at
        // 0x80200100 writes '1' to the UART and spins. If HSM
        // works, both bytes appear and hart 1 ends up in S-mode
        // spinning at its own loop.
        fn put(buf: &mut [u8], off: usize, w: u32) {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut blob = vec![0u8; 0x110];
        // Hart 0 code at 0x80200000.
        put(&mut blob, 0x000, 0x0048_58b7); // lui a7, 0x485 (SBI_HSM = 0x48534d)
        put(&mut blob, 0x004, 0x34d8_8893); // addi a7, a7, 0x34d
        put(&mut blob, 0x008, 0x0000_0813); // addi a6, x0, 0 (hart_start)
        put(&mut blob, 0x00c, 0x0010_0513); // addi a0, x0, 1 (hartid 1)
                                            // a1 = 0x80200100 via auipc (pc-relative, no LUI sign
                                            // extension: lui 0x80200 would sign-extend bit 31 and
                                            // give 0xFFFFFFFF80200000).
        put(&mut blob, 0x010, 0x0000_0597); // auipc a1, 0 (a1 = 0x80200010)
        put(&mut blob, 0x014, 0x0f05_8593); // addi a1, a1, 0xF0 (0x80200100)
        put(&mut blob, 0x018, 0x8700_0637); // lui a2, 0x87000 (opaque)
        put(&mut blob, 0x01c, 0x0000_0073); // ecall
        put(&mut blob, 0x020, 0x1000_0537); // lui a0, 0x10000 (UART)
        put(&mut blob, 0x024, 0x0300_0593); // addi a1, x0, '0'
        put(&mut blob, 0x028, 0x00b5_0023); // sb a1, 0(a0)
        put(&mut blob, 0x02c, 0x0000_006f); // j .
                                            // Hart 1 code at 0x80200100.
        put(&mut blob, 0x100, 0x1000_0537); // lui a0, 0x10000 (UART)
        put(&mut blob, 0x104, 0x0310_0593); // addi a1, x0, '1'
        put(&mut blob, 0x108, 0x00b5_0023); // sb a1, 0(a0)
        put(&mut blob, 0x10c, 0x0000_006f); // j .
        let mut emu = SystemEmulator::with_default_ram_harts(2);
        assert!(emu.load_binary(&blob, 0x8020_0000));
        emu.cpu.pc = 0x8020_0000;
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        let result = emu.run(SystemRunOptions {
            max_steps: 10_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
        let out = emu.uart_output();
        assert!(out.contains(&b'0'), "hart 0 never printed: {out:?}");
        assert!(out.contains(&b'1'), "hart 1 never printed: {out:?}");
        // Hart 1 entered S-mode and is spinning at its own loop.
        assert_eq!(emu.extra_cpus[0].privilege, PrivilegeMode::Supervisor);
        assert_eq!(emu.extra_cpus[0].pc, 0x8020_010c);
        assert_eq!(emu.cpu.pc, 0x8020_002c);
        assert_eq!(emu.hart_pcs(), vec![0x8020_002c, 0x8020_010c]);
    }

    /// Linux 7.4.0-rc6's virtio-mmio probe, driven end to end the
    /// way the driver does it (round 8: the kernel panicked with
    /// `VFS: Unable to mount root fs on unknown-block(254,0)` after
    /// `EXT4-fs (vda): unable to read superblock`, error -5).
    ///
    /// Two gaps, both on the Linux path only — RustOS's driver
    /// writes GuestPageSize AFTER its device reset, and polls the
    /// used ring instead of waiting for a PLIC interrupt, so it
    /// never hit either:
    ///
    /// 1. Linux writes GuestPageSize in `virtio_mmio_probe`,
    ///    BEFORE `register_virtio_device` resets the device, and
    ///    never writes it again. A device reset must therefore
    ///    NOT wipe the guest page shift — QEMU's soft reset
    ///    (`virtio_mmio_soft_reset`, the Status=0 path) doesn't
    ///    touch it; only a full system reset does. Wiping it makes
    ///    QueuePFN land at `PFN << 0` instead of the queue block,
    ///    so the device never sees a request and the superblock
    ///    read times out with EIO.
    /// 2. A completed queue must raise the PLIC line for the slot
    ///    (blk = irq 1), or Linux's `vm_interrupt` never runs and
    ///    `virtblk_done` never completes the request — same EIO.
    #[test]
    fn linux_legacy_blk_sequence_reads_superblock_and_raises_irq() {
        // 1 MiB patterned disk with an ext2 magic at the superblock.
        let mut image = vec![0u8; 1024 * 1024];
        for (i, b) in image.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        image[1080] = 0x53;
        image[1081] = 0xef;
        let mut emu = SystemEmulator::with_default_ram();
        emu.load_disk(image.clone());
        let base = crate::VIRTIO_BASE; // slot 0 = blk
        let mut bus = emu.shared.bus.clone();
        // Probe registers.
        assert_eq!(bus.read_u32(base).unwrap(), crate::virtio::VIRTIO_MAGIC);
        assert_eq!(bus.read_u32(base + 0x004).unwrap(), 1); // version: legacy
        assert_eq!(bus.read_u32(base + 0x008).unwrap(), 2); // blk
                                                            // Linux mmio probe writes GuestPageSize BEFORE the reset
                                                            // in register_virtio_device.
        bus.write_u32(base + 0x028, 4096).unwrap();
        bus.write_u32(base + 0x070, 0).unwrap(); // reset
        bus.write_u32(base + 0x070, 1).unwrap(); // ACK
        bus.write_u32(base + 0x070, 3).unwrap(); // ACK|DRIVER
                                                 // Feature negotiation, low bank then high bank.
        bus.write_u32(base + 0x014, 0).unwrap();
        let flo = bus.read_u32(base + 0x010).unwrap();
        bus.write_u32(base + 0x014, 1).unwrap();
        let fhi = bus.read_u32(base + 0x010).unwrap();
        bus.write_u32(base + 0x024, 0).unwrap();
        bus.write_u32(base + 0x020, flo).unwrap();
        bus.write_u32(base + 0x024, 1).unwrap();
        bus.write_u32(base + 0x020, fhi).unwrap();
        bus.write_u32(base + 0x070, 11).unwrap(); // ACK|DRIVER|FEATURES_OK
        assert_ne!(
            bus.read_u32(base + 0x070).unwrap() & 8,
            0,
            "FEATURES_OK must stick"
        );
        // Queue setup (vm_setup_vq): sel, num_max, num, align, pfn.
        bus.write_u32(base + 0x030, 0).unwrap();
        assert_eq!(bus.read_u32(base + 0x034).unwrap(), 256);
        let block = RAM_BASE + 0x10000;
        bus.write_u32(base + 0x038, 128).unwrap();
        bus.write_u32(base + 0x03c, 4096).unwrap();
        bus.write_u32(base + 0x040, (block >> 12) as u32).unwrap();
        bus.write_u32(base + 0x070, 15).unwrap(); // DRIVER_OK
                                                  // The QueuePFN must land at the block the driver allocated:
                                                  // PFN << guest_page_shift, with the shift surviving the
                                                  // device reset above.
        assert_eq!(bus.with_devices(|d| d.virtio[0].queues[0].desc_addr), block);
        assert_eq!(
            bus.with_devices(|d| d.virtio[0].queues[0].avail_addr),
            block + 128 * 16
        );
        assert_eq!(
            bus.with_devices(|d| d.virtio[0].queues[0].used_addr),
            block + crate::virtio::legacy_used_offset(128) as u64
        );
        // Capacity via byte-wise config reads, as the legacy vm_get does.
        let mut cap = [0u8; 8];
        for i in 0..8u64 {
            cap[i as usize] = bus.read_u8(base + 0x100 + i).unwrap();
        }
        assert_eq!(u64::from_le_bytes(cap), 2048, "1 MiB = 2048 sectors");
        // A Linux-shaped superblock read: three descriptors
        // [outhdr(16, readable), data(1024, writable),
        //  status(1, writable)] for sector 2 (byte 1024).
        let hdr = RAM_BASE + 0x20000;
        let data = RAM_BASE + 0x21000;
        let status = RAM_BASE + 0x22000;
        let mut desc = [0u8; 48];
        desc[0..8].copy_from_slice(&hdr.to_le_bytes());
        desc[8..12].copy_from_slice(&16u32.to_le_bytes());
        desc[12..14].copy_from_slice(&1u16.to_le_bytes()); // F_NEXT
        desc[14..16].copy_from_slice(&1u16.to_le_bytes());
        desc[16..24].copy_from_slice(&data.to_le_bytes());
        desc[24..28].copy_from_slice(&1024u32.to_le_bytes());
        desc[28..30].copy_from_slice(&3u16.to_le_bytes()); // F_NEXT|F_WRITE
        desc[30..32].copy_from_slice(&2u16.to_le_bytes());
        desc[32..40].copy_from_slice(&status.to_le_bytes());
        desc[40..44].copy_from_slice(&1u32.to_le_bytes());
        desc[44..46].copy_from_slice(&2u16.to_le_bytes()); // F_WRITE
        bus.write_ram(block, &desc);
        let mut avail = [0u8; 6];
        avail[2..4].copy_from_slice(&1u16.to_le_bytes()); // idx = 1
        avail[4..6].copy_from_slice(&0u16.to_le_bytes()); // ring[0] = head 0
        bus.write_ram(block + 128 * 16, &avail);
        let mut h = [0u8; 16];
        h[0..4].copy_from_slice(&0u32.to_le_bytes()); // READ
        h[8..16].copy_from_slice(&2u64.to_le_bytes()); // sector 2
        bus.write_ram(hdr, &h);
        // QueueNotify drains the queue synchronously.
        bus.write_u32(base + 0x050, 0).unwrap();
        // The data buffer holds the disk bytes, status byte is 0.
        assert_eq!(
            bus.ram_snapshot(data, 1024).unwrap(),
            image[1024..2048].to_vec()
        );
        assert_eq!(bus.ram_snapshot(status, 1).unwrap()[0], 0);
        // The used ring has one entry: id 0, len 1024 + 1 (status).
        let used = block + crate::virtio::legacy_used_offset(128) as u64;
        let used_bytes = bus.ram_snapshot(used, 12).unwrap();
        assert_eq!(u16::from_le_bytes([used_bytes[2], used_bytes[3]]), 1);
        assert_eq!(u32::from_le_bytes(used_bytes[4..8].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(used_bytes[8..12].try_into().unwrap()),
            1025
        );
        // Completion is visible to the guest two ways: the
        // device's InterruptStatus bit, and the PLIC line for
        // the slot (blk = irq 1). Without the PLIC line Linux
        // never runs virtio_blk's completion handler.
        assert_ne!(bus.with_devices(|d| d.virtio[0].interrupt_status) & 1, 0);
        assert_ne!(
            bus.plic_pending_bits() & (1 << 1),
            0,
            "virtio-blk completion must raise PLIC irq 1"
        );
    }

    #[test]
    fn blk_read_with_no_disk_attached_fails_fast_with_ioerr() {
        // Round 9: Linux 7.4.0-rc6 panicked at mount_root with
        // `VFS: Unable to mount root fs on unknown-block(254,0)`
        // ~60ms after the superblock read was issued — far too
        // fast for the 30s block-layer timeout, so the read had
        // COMPLETED with an error, not timed out. The cause was
        // an empty disk image (the GUI had loaded the kernel
        // before the disk was picked, and picking a disk did not
        // reload): a read past the end of the disk completes
        // immediately with status VIRTIO_BLK_S_IOERR (1), the used
        // ring advances, and the PLIC line fires — exactly the
        // signature the guest showed. This locks that in: an
        // empty disk must fail fast, never hang the guest.
        let mut emu = SystemEmulator::with_default_ram();
        // No load_disk call: the device keeps its default empty image.
        let base = crate::VIRTIO_BASE;
        let mut bus = emu.shared.bus.clone();
        bus.write_u32(base + 0x028, 4096).unwrap();
        bus.write_u32(base + 0x070, 0).unwrap();
        bus.write_u32(base + 0x070, 1).unwrap();
        bus.write_u32(base + 0x070, 3).unwrap();
        bus.write_u32(base + 0x014, 0).unwrap();
        let flo = bus.read_u32(base + 0x010).unwrap();
        bus.write_u32(base + 0x024, 0).unwrap();
        bus.write_u32(base + 0x020, flo).unwrap();
        bus.write_u32(base + 0x070, 11).unwrap();
        bus.write_u32(base + 0x030, 0).unwrap();
        let block = RAM_BASE + 0x10000;
        bus.write_u32(base + 0x038, 128).unwrap();
        bus.write_u32(base + 0x03c, 4096).unwrap();
        bus.write_u32(base + 0x040, (block >> 12) as u32).unwrap();
        bus.write_u32(base + 0x070, 15).unwrap();
        let hdr = RAM_BASE + 0x20000;
        let data = RAM_BASE + 0x21000;
        let status = RAM_BASE + 0x22000;
        let mut desc = [0u8; 48];
        desc[0..8].copy_from_slice(&hdr.to_le_bytes());
        desc[8..12].copy_from_slice(&16u32.to_le_bytes());
        desc[12..14].copy_from_slice(&1u16.to_le_bytes());
        desc[14..16].copy_from_slice(&1u16.to_le_bytes());
        desc[16..24].copy_from_slice(&data.to_le_bytes());
        desc[24..28].copy_from_slice(&1024u32.to_le_bytes());
        desc[28..30].copy_from_slice(&3u16.to_le_bytes());
        desc[30..32].copy_from_slice(&2u16.to_le_bytes());
        desc[32..40].copy_from_slice(&status.to_le_bytes());
        desc[40..44].copy_from_slice(&1u32.to_le_bytes());
        desc[44..46].copy_from_slice(&2u16.to_le_bytes());
        bus.write_ram(block, &desc);
        let mut avail = [0u8; 6];
        avail[2..4].copy_from_slice(&1u16.to_le_bytes());
        avail[4..6].copy_from_slice(&0u16.to_le_bytes());
        bus.write_ram(block + 128 * 16, &avail);
        let mut h = [0u8; 16];
        h[0..4].copy_from_slice(&0u32.to_le_bytes());
        h[8..16].copy_from_slice(&2u64.to_le_bytes());
        bus.write_ram(hdr, &h);
        // Data buffer pre-filled so a device write would show; the
        // status byte starts as 0xFF so a device write of 1 is visible.
        bus.write_ram(data, &[0xAA; 1024]);
        bus.write_ram(status, &[0xFF]);
        bus.write_u32(base + 0x050, 0).unwrap();
        // The request completed (used ring advanced) with IOERR,
        // the data buffer untouched, the interrupt raised.
        let used = block + crate::virtio::legacy_used_offset(128) as u64;
        let used_bytes = bus.ram_snapshot(used, 4).unwrap();
        assert_eq!(u16::from_le_bytes([used_bytes[2], used_bytes[3]]), 1);
        assert_eq!(bus.ram_snapshot(status, 1).unwrap()[0], 1);
        assert_eq!(bus.ram_snapshot(data, 1).unwrap()[0], 0xAA);
        assert_ne!(bus.with_devices(|d| d.virtio[0].interrupt_status) & 1, 0);
        assert_ne!(bus.plic_pending_bits() & (1 << 1), 0);
    }

    #[test]
    fn gdb_accessors_read_write_regs_and_memory() {
        // One NOP at the RAM base, M-mode (Bare): VA == PA.
        let mut emu = SystemEmulator::new(4 * 1024 * 1024);
        assert!(emu.load_binary(&[0x13, 0x00, 0x00, 0x00], RAM_BASE));
        let regs = emu.gdb_regs(0).unwrap();
        assert_eq!(regs.len(), crate::gdb::GDB_REG_COUNT);
        assert_eq!(regs[crate::gdb::GDB_REG_PC], RAM_BASE);
        // Physical read sees the loaded bytes; physical write
        // changes them; virtual read (Bare) sees the same bytes.
        assert_eq!(
            emu.gdb_read_pa(0, RAM_BASE, 4).unwrap(),
            vec![0x13, 0, 0, 0]
        );
        emu.gdb_write_pa(0, RAM_BASE, &[0xaa, 0xbb]).unwrap();
        assert_eq!(emu.gdb_read_pa(0, RAM_BASE, 2).unwrap(), vec![0xaa, 0xbb]);
        assert_eq!(emu.gdb_read_va(0, RAM_BASE, 2).unwrap(), vec![0xaa, 0xbb]);
        emu.gdb_write_va(0, RAM_BASE, &[0x01, 0x02, 0x03, 0x04])
            .unwrap();
        assert_eq!(emu.gdb_read_pa(0, RAM_BASE, 4).unwrap(), vec![1, 2, 3, 4]);
        // Register write: pc moves, x0 stays 0, out-of-range fails.
        assert!(emu.gdb_set_reg(0, crate::gdb::GDB_REG_PC, RAM_BASE + 4));
        assert_eq!(
            emu.gdb_regs(0).unwrap()[crate::gdb::GDB_REG_PC],
            RAM_BASE + 4
        );
        assert!(emu.gdb_set_reg(0, 0, 0xdead));
        assert_eq!(emu.gdb_regs(0).unwrap()[0], 0);
        // Register 66 is now the first CSR (`cycle`, Stage 7):
        // the write is accepted but ignored (counters are
        // read-only), and out-of-range is now GDB_REG_COUNT.
        assert!(emu.gdb_set_reg(0, 66, 1));
        assert_eq!(emu.gdb_regs(0).unwrap()[66], 0);
        assert!(!emu.gdb_set_reg(0, crate::gdb::GDB_REG_COUNT, 1));
        // A writable CSR goes through: mscratch is CSR reg 91
        // (66 + 25: see `CSR_REGS` in gdb.rs).
        assert!(emu.gdb_set_reg(0, 91, 0x77));
        assert_eq!(emu.gdb_regs(0).unwrap()[91], 0x77);
        assert!(emu.gdb_regs(9).is_none());
        // Walk in Bare mode: VA is physical, no steps.
        let walk = emu.gdb_walk(0, RAM_BASE + 0x100);
        assert!(walk.bare);
        assert_eq!(walk.pa, Some(RAM_BASE + 0x100));
        // Breakpoint hit detection on the (moved) pc.
        let mut bps = std::collections::HashSet::new();
        assert_eq!(emu.gdb_breakpoint_hit(&bps), None);
        bps.insert(RAM_BASE + 4);
        assert_eq!(emu.gdb_breakpoint_hit(&bps), Some(0));
        // Out-of-RAM physical / virtual reads fault, not panic.
        assert!(emu.gdb_read_pa(0, 0x1000_0000_0000, 4).is_err());
        assert!(emu.gdb_read_va(0, 0x1000_0000_0000, 4).is_err());
    }

    /// Hand-assembled M-mode guest for snapshot tests (loaded at
    /// 0x80200000, 25 instructions): writes 'A' to the UART,
    /// stores 0xdeadbeef at 0x80200800, writes 0x77 to mscratch,
    /// programs CLINT mtimecmp[0] = 0x34, sets PLIC priority[10]
    /// = 1 and the S-context enable bit 10, then halts with exit
    /// code 0 (the 0xdead EBREAK convention). Note the scratch
    /// address is built with auipc+addi: a `lui` of any address
    /// at or above 0x80000000 sign-extends (bit 19 of the
    /// immediate is set) and lands in 0xffffffff... instead.
    fn snapshot_guest_blob() -> Vec<u8> {
        fn put(buf: &mut [u8], off: usize, w: u32) {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut blob = vec![0u8; 25 * 4];
        put(&mut blob, 0x00, 0x1000_0537); // lui a0, 0x10000 (UART)
        put(&mut blob, 0x04, 0x0410_0593); // addi a1, x0, 'A'
        put(&mut blob, 0x08, 0x00b5_0023); // sb a1, 0(a0)
        put(&mut blob, 0x0c, 0x0000_0297); // auipc t0, 0
        put(&mut blob, 0x10, 0x7f42_8293); // addi t0, t0, 0x7f4
        put(&mut blob, 0x14, 0xdead_c337); // lui t1, 0xdeadc
        put(&mut blob, 0x18, 0xeef3_0313); // addi t1, t1, 0xeef
        put(&mut blob, 0x1c, 0x0062_b023); // sd t1, 0(t0)
        put(&mut blob, 0x20, 0x0770_0393); // addi t2, x0, 0x77
        put(&mut blob, 0x24, 0x3403_9173); // csrw mscratch, t2
        put(&mut blob, 0x28, 0x0200_4337); // lui t1, 0x2004 (CLINT)
        put(&mut blob, 0x2c, 0x0340_0393); // addi t2, x0, 0x34
        put(&mut blob, 0x30, 0x0073_3023); // sd t2, 0(t1) (mtimecmp)
        put(&mut blob, 0x34, 0x0c00_0337); // lui t1, 0xc000 (PLIC)
        put(&mut blob, 0x38, 0x0283_0313); // addi t1, t1, 0x28
        put(&mut blob, 0x3c, 0x0010_0393); // addi t2, x0, 1
        put(&mut blob, 0x40, 0x0073_2023); // sw t2, 0(t1) (prio[10])
        put(&mut blob, 0x44, 0x0c00_2337); // lui t1, 0xc002
        put(&mut blob, 0x48, 0x0803_0313); // addi t1, t1, 0x80
        put(&mut blob, 0x4c, 0x4000_0393); // addi t2, x0, 0x400
        put(&mut blob, 0x50, 0x0073_2023); // sw t2, 0(t1) (S enable)
        put(&mut blob, 0x54, 0x0000_e537); // lui a0, 0xe
        put(&mut blob, 0x58, 0xead5_0513); // addi a0, a0, -0x153
        put(&mut blob, 0x5c, 0x0000_0593); // addi a1, x0, 0
        put(&mut blob, 0x60, 0x0010_0073); // ebreak (halt 0)
        blob
    }

    /// A minimal guest that writes one byte `ch` to the UART and
    /// halts (7 instructions) — the cache-invalidation test's
    /// two blobs differ only in that byte.
    fn uart_halt_blob(ch: u8) -> Vec<u8> {
        fn put(buf: &mut [u8], off: usize, w: u32) {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut blob = vec![0u8; 7 * 4];
        put(&mut blob, 0x00, 0x1000_0537); // lui a0, 0x10000
        put(&mut blob, 0x04, ((ch as u32) << 20) | (11 << 7) | 0x13); // addi a1, x0, ch
        put(&mut blob, 0x08, 0x00b5_0023); // sb a1, 0(a0)
        put(&mut blob, 0x0c, 0x0000_e537); // lui a0, 0xe
        put(&mut blob, 0x10, 0xead5_0513); // addi a0, a0, -0x153
        put(&mut blob, 0x14, 0x0000_0593); // addi a1, x0, 0
        put(&mut blob, 0x18, 0x0010_0073); // ebreak (halt 0)
        blob
    }

    #[test]
    fn snapshot_round_trip_small_guest() {
        use crate::snapshot::SnapshotError;
        use rv_core::CSR_MSCRATCH;
        // Control: run the guest straight through to the halt.
        let mut control = SystemEmulator::new(4 * 1024 * 1024);
        control.load_disk(vec![0u8; 8192]);
        control.push_input(b'Z');
        assert!(control.load_binary(&snapshot_guest_blob(), 0x8020_0000));
        let result = control.run(SystemRunOptions {
            max_steps: 1000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(control.uart_output(), b"A");
        // Partial run: 13 single steps (step_hart retires exactly
        // one instruction each), then snapshot. At that point the
        // UART byte, the RAM store, mscratch and mtimecmp are
        // done; the PLIC writes are not.
        let mut partial = SystemEmulator::new(4 * 1024 * 1024);
        partial.load_disk(vec![0u8; 8192]);
        partial.push_input(b'Z');
        assert!(partial.load_binary(&snapshot_guest_blob(), 0x8020_0000));
        for _ in 0..13 {
            partial.step_hart(0);
        }
        assert_eq!(partial.cpu.pc, 0x8020_0000 + 13 * 4);
        let bytes = partial.save_snapshot_bytes();
        // Restore into a fresh emulator (same disk) and run on.
        let mut restored = SystemEmulator::new(4 * 1024 * 1024);
        restored.load_disk(vec![0u8; 8192]);
        let info = restored
            .restore_snapshot_bytes(&bytes, None)
            .expect("snapshot restores");
        assert_eq!(info.harts, 1);
        assert_eq!(info.steps_at_save, 13);
        // Device state survived: the queued input byte, the UART
        // IRQ still pending, the programmed timer deadline.
        assert_eq!(restored.shared.bus.uart_input_len(), 1);
        assert_ne!(restored.shared.bus.plic_pending_bits() & (1 << 10), 0);
        assert_eq!(restored.shared.bus.mtimecmp(0), 0x34);
        let result = restored.run(SystemRunOptions {
            max_steps: 1000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        // CPU + RAM + device state match the control run exactly,
        // including the UART transcript and the retired count.
        assert_eq!(restored.uart_output(), control.uart_output());
        assert_eq!(restored.cpu.regs, control.cpu.regs);
        assert_eq!(restored.cpu.pc, control.cpu.pc);
        assert_eq!(restored.cpu.csrs.raw(CSR_MSCRATCH), 0x77);
        assert_eq!(
            ram(&restored, 0x8020_0800, 8),
            ram(&control, 0x8020_0800, 8)
        );
        assert_eq!(ram(&restored, 0x8020_0800, 4), vec![0xef, 0xbe, 0xad, 0xde]);
        assert_eq!(
            restored.shared.bus.mtimecmp(0),
            control.shared.bus.mtimecmp(0)
        );
        assert_eq!(
            restored.shared.bus.plic_pending_bits(),
            control.shared.bus.plic_pending_bits()
        );
        assert_eq!(restored.perf_stats().instret, control.perf_stats().instret);
        // A snapshot from a different-shaped emulator is refused.
        let mut wrong_shape = SystemEmulator::with_harts(4 * 1024 * 1024, 2);
        assert!(matches!(
            wrong_shape.restore_snapshot_bytes(&bytes, None),
            Err(SnapshotError::Mismatch(_))
        ));
    }

    #[test]
    fn snapshot_restore_drops_tlb_and_decode_cache() {
        // Two guests identical except for the UART byte. Run 'X'
        // two steps (its addi is decoded into the decode cache),
        // then restore a 'Y' snapshot taken after one step: the
        // next fetch is at the same physical address the 'X'
        // decode was cached under. A stale cache prints 'X'.
        let mut first = SystemEmulator::new(4 * 1024 * 1024);
        assert!(first.load_binary(&uart_halt_blob(b'X'), 0x8020_0000));
        first.step_hart(0);
        first.step_hart(0);
        let mut second = SystemEmulator::new(4 * 1024 * 1024);
        assert!(second.load_binary(&uart_halt_blob(b'Y'), 0x8020_0000));
        second.step_hart(0);
        let bytes = second.save_snapshot_bytes();
        first
            .restore_snapshot_bytes(&bytes, None)
            .expect("Y snapshot restores into X emulator");
        let result = first.run(SystemRunOptions {
            max_steps: 1000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(first.uart_output(), b"Y");
    }

    /// A riscv-tests style guest: write `value` to the tohost
    /// word at 0x80010000, then spin forever (`jal x0, 0`).
    /// `lui` sign-extends its 20-bit immediate, so 0x80010000
    /// cannot be loaded with one `lui` (0x80010 would extend to
    /// 0xffffffff80010000 and fault): load 0x08001000 and shift
    /// left 4 instead.
    fn tohost_blob(value: u32) -> Vec<u8> {
        let mut blob = vec![0u8; 5 * 4];
        let put = |buf: &mut [u8], off: usize, w: u32| {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        put(&mut blob, 0x00, 0x0800_12b7); // lui t0, 0x08001 (t0 = 0x08001000)
        put(&mut blob, 0x04, 0x0042_9293); // slli t0, t0, 4 (t0 = 0x80010000)
        put(&mut blob, 0x08, (value << 20) | (6 << 7) | 0x13); // addi t1, x0, value
        put(&mut blob, 0x0c, 0x0062_b023); // sd t1, 0(t0)
        put(&mut blob, 0x10, 0x0000_006f); // jal x0, 0 (spin)
        blob
    }

    #[test]
    fn tohost_pass_value_stops_run() {
        let mut emu = SystemEmulator::new(4 * 1024 * 1024);
        assert!(emu.load_binary(&tohost_blob(1), RAM_BASE));
        emu.set_tohost(0x8001_0000).expect("tohost in RAM");
        let result = emu.run(SystemRunOptions {
            max_steps: 1000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Tohost(1));
        assert!(result.steps < 1000, "run must stop at the write");
    }

    #[test]
    fn tohost_fail_value_reports_raw_word() {
        // riscv-tests failure for test 2: (2 << 1) | 1 = 5.
        let mut emu = SystemEmulator::new(4 * 1024 * 1024);
        assert!(emu.load_binary(&tohost_blob(5), RAM_BASE));
        emu.set_tohost(0x8001_0000).expect("tohost in RAM");
        let result = emu.run(SystemRunOptions {
            max_steps: 1000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Tohost(5));
    }

    #[test]
    fn tohost_unarmed_spins_to_budget() {
        let mut emu = SystemEmulator::new(4 * 1024 * 1024);
        assert!(emu.load_binary(&tohost_blob(1), RAM_BASE));
        let result = emu.run(SystemRunOptions {
            max_steps: 100,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::MaxSteps);
    }

    #[test]
    fn tohost_outside_ram_is_refused() {
        let mut emu = SystemEmulator::new(4 * 1024 * 1024);
        assert!(emu.set_tohost(0x1000_0000).is_err());
        assert!(emu.set_tohost(0x8040_0000).is_err());
    }

    #[test]
    fn snapshot_restore_requires_matching_disk() {
        use crate::snapshot::SnapshotError;
        let mut emu = SystemEmulator::new(4 * 1024 * 1024);
        emu.load_disk(vec![0u8; 8192]);
        assert!(emu.load_binary(&snapshot_guest_blob(), 0x8020_0000));
        emu.step_hart(0);
        let bytes = emu.save_snapshot_bytes();
        // No disk loaded: restore fails.
        let mut bare = SystemEmulator::new(4 * 1024 * 1024);
        assert!(matches!(
            bare.restore_snapshot_bytes(&bytes, None),
            Err(SnapshotError::Mismatch(_))
        ));
        // Wrong-size disk: restore fails.
        let mut wrong = SystemEmulator::new(4 * 1024 * 1024);
        wrong.load_disk(vec![0u8; 4096]);
        assert!(matches!(
            wrong.restore_snapshot_bytes(&bytes, None),
            Err(SnapshotError::Mismatch(_))
        ));
        // The same disk: restores.
        let mut same = SystemEmulator::new(4 * 1024 * 1024);
        same.load_disk(vec![0u8; 8192]);
        assert!(same.restore_snapshot_bytes(&bytes, None).is_ok());
    }

    #[test]
    fn snapshot_checkpoint_stops_run_with_snapshot() {
        // Trace mode disables blocks, so one step retires exactly
        // one instruction and the checkpoint at 5 fires after
        // exactly 5 steps (with blocks on, the whole 25-instruction
        // guest retires in one step and halts first).
        let mut emu = SystemEmulator::new(4 * 1024 * 1024);
        assert!(emu.load_binary(&snapshot_guest_blob(), 0x8020_0000));
        let path = std::env::temp_dir().join("rv64emu-snapshot-checkpoint-test.bin");
        emu.set_snapshot_checkpoint(5, path.to_string_lossy().into_owned());
        let result = emu.run(SystemRunOptions {
            max_steps: 1000,
            trace: true,
        });
        assert_eq!(result.outcome, SystemOutcome::Snapshotted);
        assert_eq!(result.steps, 5);
        let bytes = std::fs::read(&path).expect("checkpoint file written");
        let mut restored = SystemEmulator::new(4 * 1024 * 1024);
        restored
            .restore_snapshot_bytes(&bytes, None)
            .expect("checkpoint restores");
        let result = restored.run(SystemRunOptions {
            max_steps: 1000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(0));
        assert_eq!(restored.uart_output(), b"A");
        let _ = std::fs::remove_file(&path);
    }

    /// Hand-encoded calibrate guest for
    /// `calibrate_delay_converge_exits_on_sstc_ticks`: setup at
    /// RAM_BASE, handler at RAM_BASE+0x100, jiffies counter at
    /// RAM_BASE+0x200, lpj at +0x208, done flag at +0x210.
    /// Every word was encoded by hand from the RISC-V spec (no
    /// assembler exists in this sandbox) and verified word by
    /// word against the repo's own decoder before the test was
    /// kept; two of the first drafts were wrong
    /// (`addi t3, t3, -1` and `bnez t3, -4`) and were caught
    /// that way, not by the test failing.
    fn calibrate_guest_setup() -> [u32; 31] {
        [
            0x0000_0297, // auipc t0, 0
            0x1002_8293, // addi t0, t0, 0x100
            0x1052_9073, // csrw stvec, t0
            0x0200_0293, // addi t1, zero, 0x20 (STIE)
            0x1042_9073, // csrw sie, t1
            0x0020_0293, // addi t1, zero, 0x2 (SIE)
            0x1002_9073, // csrw sstatus, t1
            0xc010_2e73, // csrr t3, time
            0x0000_a3b7, // lui t2, 0xA
            0xc403_8393, // addi t2, t2, -960 -> t2 = 40000
            0x007e_03b3, // add t2, t3, t2 -> time + 40000
            0x14d3_9073, // csrw stimecmp, t2
            0x0000_0297, // auipc t0, 0
            0x1d02_8293, // addi t0, t0, 0x1d0 -> jiffies ptr
            0x0000_1337, // lui t1, 0x1 -> lpj = 4096
            0x0002_a383, // lw t2, 0(t0) ; ticks0 (loop head)
            0x0003_0e13, // addi t3, t1, 0 ; delay counter = lpj
            0xfffe_0e13, // addi t3, t3, -1 ; __delay loop
            0xfe0e_1ee3, // bnez t3, -4
            0x0002_ae83, // lw t4, 0(t0) ; ticks1
            0x01d3_9863, // bne t2, t4, +16 ; -> done
            0x0013_1313, // slli t1, t1, 1 ; lpj <<= 1
            0x0003_0c63, // beqz t1, +24 ; -> fail
            0xfe1f_f06f, // j -32 ; -> loop head
            0x0062_a423, // sw t1, 8(t0) ; lpj_out (done)
            0x0010_0393, // addi t2, zero, 1
            0x0072_a823, // sw t2, 16(t0) ; done = 1
            0x0000_006f, // j .
            0x0020_0393, // addi t2, zero, 2 (fail)
            0x0072_a823, // sw t2, 16(t0) ; done = 2
            0x0000_006f, // j .
        ]
    }

    /// Timer handler for the calibrate guest: bumps the jiffies
    /// counter at RAM_BASE+0x200 and re-arms
    /// stimecmp = rdtime + 40000, preserving t0-t3 on the stack
    /// (the main loop keeps lpj in t1 and the delay counter in
    /// t3 live across ticks, so the handler must not clobber
    /// them — unlike the earlier `j .` guests, which had no live
    /// registers). The save/restore is sd/ld, not sw/lw: t0 holds
    /// a 64-bit RAM pointer (0x80000200), and a 32-bit save would
    /// sign-extend it back to 0xffffffff80000200 on restore.
    fn calibrate_guest_handler() -> [u32; 21] {
        [
            0x0000_0297, // auipc t0, 0
            0x1002_8293, // addi t0, t0, 0x100 -> jiffies ptr
            0xfe01_0113, // addi sp, sp, -32
            0x0051_3023, // sd t0, 0(sp)
            0x0061_3423, // sd t1, 8(sp)
            0x0071_3823, // sd t2, 16(sp)
            0x01c1_3c23, // sd t3, 24(sp)
            0x0002_a303, // lw t1, 0(t0)
            0x0013_0313, // addi t1, t1, 1
            0x0062_a023, // sw t1, 0(t0)
            0xc010_2e73, // csrr t3, time
            0x0000_a3b7, // lui t2, 0xA
            0xc403_8393, // addi t2, t2, -960 -> t2 = 40000
            0x007e_03b3, // add t2, t3, t2 -> time + 40000
            0x14d3_9073, // csrw stimecmp, t2
            0x0001_3283, // ld t0, 0(sp)
            0x0081_3303, // ld t1, 8(sp)
            0x0101_3383, // ld t2, 16(sp)
            0x0181_3e03, // ld t3, 24(sp)
            0x0201_0113, // addi sp, sp, 32
            0x1020_0073, // sret
        ]
    }

    #[test]
    fn calibrate_delay_converge_exits_on_sstc_ticks() {
        // Interpreter / block path (default).
        run_calibrate_converge(false);
    }

    #[test]
    fn calibrate_delay_converge_exits_on_sstc_ticks_jit() {
        // Same guest under the optional JIT (Stage 9): the
        // __delay loop is RV64I, so it is JIT-compiled, while
        // the handler's CSR ops fall back to the interpreter.
        // This checks the JIT block does not starve the tick
        // while it chews through the counted loop natively —
        // The on-box `--jit` run stalled at the same pc as
        // the interpreter, so the JIT path needs the same
        // proof, not an assumption.
        run_calibrate_converge(true);
    }

    #[test]
    fn jit_diff_system_run_checks_and_reset_clears_count() {
        // Pure-integer loop (50 iterations) then the halt
        // sequence. The halt block contains ebreak, so it
        // falls back whole-block and is unchecked; the loop
        // instructions are the checked ones.
        let mut blob = vec![0u8; 0x40];
        put32(&mut blob, 0x00, enc_addi(1, 0, 0)); // x1 = 0
        put32(&mut blob, 0x04, enc_addi(2, 0, 50)); // x2 = 50
        put32(&mut blob, 0x08, enc_addi(1, 1, 1)); // loop: x1 += 1
        put32(&mut blob, 0x0c, enc_add(3, 3, 1)); // x3 += x1
        put32(&mut blob, 0x10, enc_bne(1, 2, -8)); // bne x1, x2, loop
        put_halt(&mut blob, 0x14, 7);

        let mut emu = SystemEmulator::with_default_ram();
        assert!(emu.load_binary(&blob, RAM_BASE));
        emu.set_engine(ExecutionEngine::JitDiff);
        assert!(emu.is_jit());
        assert!(emu.is_jit_diff());
        let result = emu.run(SystemRunOptions {
            max_steps: 100_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(7));
        assert_eq!(emu.cpu.reg(3), 1275);
        let stats = emu.perf_stats();
        assert!(stats.jit_diff_divergence.is_none());
        if rv_core::jit_backend_available() {
            // 2 setup + 50 * (addi + add + bne); halt block
            // fallback unchecked.
            assert_eq!(stats.jit_diff_checked, 152);
        } else {
            assert_eq!(stats.jit_diff_checked, 0);
        }

        // Tracing + diff is refused, never silently unchecked.
        let traced = emu.run(SystemRunOptions {
            max_steps: 10,
            trace: true,
        });
        assert_eq!(traced.steps, 0);
        assert!(
            matches!(&traced.outcome, SystemOutcome::Failed(msg) if msg.contains("tracing")),
            "{:?}",
            traced.outcome
        );

        // Reload clears the since-load count; plain
        // interpreter execution does not check anything.
        assert!(emu.load_binary(&blob, RAM_BASE));
        assert_eq!(emu.perf_stats().jit_diff_checked, 0);
        emu.set_engine(ExecutionEngine::Interpreter);
        let result = emu.run(SystemRunOptions {
            max_steps: 100_000,
            trace: false,
        });
        assert_eq!(result.outcome, SystemOutcome::Halted(7));
        assert_eq!(emu.perf_stats().jit_diff_checked, 0);
    }

    fn run_calibrate_converge(jit: bool) {
        // Linux-shaped calibrate_delay_converge (init/calibrate.c):
        // S-mode, stvec set, sie.STIE + sstatus.SIE, stimecmp
        // armed one jiffy (40000 ticks at the 10 MHz timebase)
        // ahead, handler re-arms stimecmp = rdtime + 40000 and
        // bumps a jiffies counter in RAM. The main loop is the
        // doubling phase verbatim: lpj = 1<<12, then while the
        // jiffies counter does not change across __delay(lpj),
        // lpj <<= 1. It exits only when a jiffy passes during a
        // delay — i.e. only if the Sstc tick is actually delivered
        // and taken while the guest is inside a counted loop.
        // The earlier hand guests spun in `j .` (a branch, so
        // every iteration was its own block/step and the tick was
        // checked constantly); __delay is a counted loop of
        // addi/bnez, which is the shape Linux actually runs in
        // calibrate_delay_converge. If the tick never lands,
        // `done` stays 0 and the doubling runs to the budget.
        let mut emu = SystemEmulator::with_default_ram();
        emu.set_jit(jit);
        for (i, w) in calibrate_guest_setup().iter().enumerate() {
            emu.shared
                .bus
                .write_ram(RAM_BASE + 4 * i as u64, &w.to_le_bytes());
        }
        for (i, w) in calibrate_guest_handler().iter().enumerate() {
            emu.shared
                .bus
                .write_ram(RAM_BASE + 0x100 + 4 * i as u64, &w.to_le_bytes());
        }
        emu.reset_cpu(RAM_BASE);
        emu.cpu.privilege = PrivilegeMode::Supervisor;
        emu.cpu.csrs.apply_handoff_delegation();
        let result = emu.run(SystemRunOptions {
            max_steps: 200_000,
            trace: false,
        });
        let done = emu
            .shared
            .bus
            .read_ram_u64(RAM_BASE + 0x210)
            .expect("done flag");
        let lpj = emu.shared.bus.read_ram_u64(RAM_BASE + 0x208).expect("lpj");
        let jiffies = emu
            .shared
            .bus
            .read_ram_u64(RAM_BASE + 0x200)
            .expect("jiffies");
        assert_eq!(
            done, 1,
            "converge loop never exited: lpj={lpj} jiffies={jiffies} outcome={:?} steps={} scause={:#x}",
            result.outcome,
            result.steps,
            emu.cpu.csrs.raw(CSR_SCAUSE),
        );
        assert!(
            (4096..=262_144).contains(&lpj),
            "converged lpj out of range: lpj={lpj} jiffies={jiffies}"
        );
        assert!(jiffies >= 1, "no timer tick was taken: jiffies={jiffies}");
    }
}
