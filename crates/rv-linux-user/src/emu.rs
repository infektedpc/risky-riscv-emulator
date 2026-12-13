//! `UserEmulator`: a loaded ELF running in user mode.
//!
//! Owns a [`Cpu<FlatMemory>`] plus the syscall bridge state. The
//! run loop steps the CPU and dispatches `ECALL`s to the bridge
//! until the guest exits, traps, or the step budget runs out.
//!
//! Guest address-space layout (256 MiB flat region at address 0):
//!
//! ```text
//! 0x0000_0000  loaded PT_LOAD segments (from the ELF)
//! ...         heap (grows up from the initial brk)
//! 0x0800_0000 heap limit / mmap floor
//! ...         mmap area (grows down)
//! 0x0F7F_F000 stack bottom (8 MiB stack)
//! 0x0FFF_F000 stack top (one guard page above it)
//! 0x1000_0000 end of guest memory
//! ```

use rv_core::mmu::{FlatMemory, MemoryBus};
use rv_core::{Cpu, PrivilegeMode, StepOutcome, Trap, TrapKind, CSR_MEPC};

use crate::elf::{self, ElfError, LoadInfo};
use crate::stack::{self, InitialStack, STACK_SIZE};
use crate::syscall::{SyscallOutcome, SyscallState};

/// Default guest memory size: 256 MiB.
pub const DEFAULT_MEM_SIZE: usize = 0x1000_0000;

/// Heap may grow up to this address (also the mmap floor).
pub const HEAP_LIMIT: u64 = 0x0800_0000;

/// The stack grows down from this address (one guard page sits
/// above it, at the very top of guest memory).
pub fn stack_top(mem_size: usize) -> u64 {
    mem_size as u64 - 0x1000
}

/// Bottom of the 8 MiB stack reservation (mmap ceiling).
pub fn stack_bottom(mem_size: usize) -> u64 {
    stack_top(mem_size) - STACK_SIZE
}

#[derive(Debug)]
pub enum LoadError {
    Elf(ElfError),
    /// The ELF's segments do not fit the configured guest memory.
    OutOfMemory,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Elf(e) => write!(f, "{e}"),
            LoadError::OutOfMemory => write!(f, "program does not fit in guest memory"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<ElfError> for LoadError {
    fn from(e: ElfError) -> Self {
        LoadError::Elf(e)
    }
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunOutcome {
    /// The guest called `exit` / `exit_group` (code masked to 0..255).
    Exited(i32),
    /// A CPU trap (illegal instruction, access fault, ...). `pc` is
    /// available on the CPU afterwards.
    Trapped(Trap),
    /// The guest executed `EBREAK`.
    Ebreak,
    /// The step budget ran out without the guest exiting.
    MaxSteps,
}

/// Result of [`UserEmulator::run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunResult {
    pub outcome: RunOutcome,
    /// Instructions executed.
    pub steps: u64,
}

/// Options for [`UserEmulator::run`].
#[derive(Debug, Clone, Copy)]
pub struct RunOptions {
    /// Maximum instructions to execute.
    pub max_steps: u64,
    /// Log `pc` + decoded instruction to stderr on every step.
    pub trace: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            max_steps: 10_000_000,
            trace: false,
        }
    }
}

pub struct UserEmulator {
    pub cpu: Cpu<FlatMemory>,
    syscalls: SyscallState,
    mem_size: usize,
    load_info: Option<LoadInfo>,
    stack: Option<InitialStack>,
}

impl UserEmulator {
    pub fn new() -> Self {
        Self::with_mem_size(DEFAULT_MEM_SIZE)
    }

    pub fn with_mem_size(mem_size: usize) -> Self {
        let mut cpu = Cpu::new(FlatMemory::new(0, mem_size));
        // A Linux user process runs with FP enabled: the kernel
        // lazily enables the FP unit on the first FP access, so
        // from the process's point of view FP is simply available.
        // The bare CPU resets with mstatus.FS = Off (correct for
        // the system path, where the trap is how Linux learns to
        // enable it), so the user emulator starts Dirty instead —
        // otherwise every FP program traps on its first FP
        // instruction. (Stage 2: the FS gate in the CPU broke the
        // f/d corpus tests until this was added.)
        cpu.csrs.set_fs_dirty();
        // Placeholder bridge state; replaced by load_elf with the
        // real heap/mmap bounds.
        let syscalls = SyscallState::new(0, HEAP_LIMIT, stack_bottom(mem_size));
        Self {
            cpu,
            syscalls,
            mem_size,
            load_info: None,
            stack: None,
        }
    }

    pub fn load_info(&self) -> Option<&LoadInfo> {
        self.load_info.as_ref()
    }

    pub fn stack(&self) -> Option<InitialStack> {
        self.stack
    }

    pub fn brk(&self) -> u64 {
        self.syscalls.brk()
    }

    /// Capture guest stdout/stderr in memory instead of writing to
    /// host stdio (differential mode and corpus tests). Call before
    /// [`Self::run`]; read the buffers with [`Self::captured_stdout`]
    /// / [`Self::captured_stderr`] afterwards.
    pub fn enable_capture(&mut self) {
        self.syscalls.enable_capture();
    }

    /// Guest bytes written to fd 1 since capture was enabled.
    pub fn captured_stdout(&self) -> &[u8] {
        self.syscalls.captured_stdout()
    }

    /// Guest bytes written to fd 2 since capture was enabled.
    pub fn captured_stderr(&self) -> &[u8] {
        self.syscalls.captured_stderr()
    }

    /// Load an ELF, set up the initial stack + auxv, and point the
    /// CPU at the entry point in user mode. `argv[0]` should be the
    /// program name as invoked; `envp` entries are `KEY=VALUE`.
    pub fn load_elf(
        &mut self,
        bytes: &[u8],
        argv: &[String],
        envp: &[String],
    ) -> Result<LoadInfo, LoadError> {
        let info = elf::load(&mut self.cpu.bus, bytes)?;
        let st = stack::setup_stack(
            &mut self.cpu.bus,
            stack_top(self.mem_size),
            argv,
            envp,
            &info,
        );
        // Fresh bridge state bounded by the real heap start. Capture
        // is a harness setting, not per-program state: if it was
        // enabled before the load, keep it (Round 5: the CLI enables
        // capture before loading, and losing it silently emptied
        // every differential comparison).
        let capturing = self.syscalls.capturing();
        self.syscalls = SyscallState::new(info.brk, HEAP_LIMIT, stack_bottom(self.mem_size));
        if capturing {
            self.syscalls.enable_capture();
        }
        self.cpu.pc = info.entry;
        self.cpu.privilege = PrivilegeMode::User;
        // a0 = argc, a1 = argv (the program also reads them off the
        // stack, but the ABI passes them in registers too).
        self.cpu.set_reg(10, argv.len() as u64);
        self.cpu.set_reg(11, st.argv);
        self.cpu.set_reg(2, st.sp);
        self.stack = Some(st);
        self.load_info = Some(info.clone());
        Ok(info)
    }

    /// Handle one user-mode ECALL through the syscall bridge.
    /// Returns `Some(code)` when the guest exited.
    pub fn handle_ecall(&mut self) -> Option<i32> {
        match self.syscalls.handle(&mut self.cpu) {
            SyscallOutcome::Continue => None,
            SyscallOutcome::Exited(code) => Some(code),
        }
    }

    /// Run until the guest exits, traps, hits `EBREAK`, or the step
    /// budget runs out.
    pub fn run(&mut self, opts: RunOptions) -> RunResult {
        let mut steps = 0u64;
        while steps < opts.max_steps {
            if opts.trace {
                let pc = self.cpu.pc;
                match self.cpu.bus.fetch_u16(pc) {
                    Ok(half) if half & 0x3 != 0x3 => {
                        // Compressed instruction: expand, then decode.
                        match rv_core::decode::expand_compressed(half) {
                            Some(expanded) => eprintln!(
                                "trace pc={pc:#x} raw={half:#06x} {:?}",
                                rv_core::decode(expanded)
                            ),
                            None => {
                                eprintln!("trace pc={pc:#x} raw={half:#06x} Illegal")
                            }
                        }
                    }
                    Ok(half) => match self.cpu.bus.fetch_u16(pc.wrapping_add(2)) {
                        Ok(hi) => {
                            let raw = half as u32 | ((hi as u32) << 16);
                            eprintln!(
                                "trace pc={pc:#x} raw={raw:#010x} {:?}",
                                rv_core::decode(raw)
                            );
                        }
                        Err(_) => eprintln!("trace pc={pc:#x} <unmapped>"),
                    },
                    Err(_) => eprintln!("trace pc={pc:#x} <unmapped>"),
                }
            }
            match self.cpu.step() {
                StepOutcome::Ran => {}
                StepOutcome::Ecall(TrapKind::EcallU) => {
                    if let Some(code) = self.handle_ecall() {
                        return RunResult {
                            outcome: RunOutcome::Exited(code),
                            steps: steps + 1,
                        };
                    }
                    // The ECALL was taken as a trap (mepc = the
                    // ECALL, MPP = U, pc = mtvec). Advance past it
                    // and return to user mode.
                    self.cpu.return_from_ecall();
                }
                StepOutcome::Ecall(kind) => {
                    // ECALL from a non-user mode should not happen in
                    // user-mode emulation; treat it as a trap. The
                    // trap was taken, so mepc (not pc, which is now
                    // the handler) names the ECALL.
                    return RunResult {
                        outcome: RunOutcome::Trapped(Trap::new(kind, self.cpu.csrs.raw(CSR_MEPC))),
                        steps: steps + 1,
                    };
                }
                StepOutcome::Ebreak => {
                    return RunResult {
                        outcome: RunOutcome::Ebreak,
                        steps: steps + 1,
                    };
                }
                StepOutcome::Trapped(trap) => {
                    return RunResult {
                        outcome: RunOutcome::Trapped(trap),
                        steps: steps + 1,
                    };
                }
                StepOutcome::Interrupt(_) => {
                    // No device raises interrupts in user mode; if
                    // one ever fires, the trap was taken and execution
                    // continues at the handler — keep stepping.
                }
                StepOutcome::Waiting => {
                    // WFI with no device to wake it: keep stepping
                    // against the budget (the run ends at MaxSteps).
                }
                StepOutcome::JitDiffDiverged => {
                    // User mode never enables the JIT or diff
                    // checking, so this cannot happen; if a
                    // future change wires it up, stop rather
                    // than continue past a known divergence.
                    return RunResult {
                        outcome: RunOutcome::Trapped(Trap::new(
                            TrapKind::IllegalInstruction,
                            self.cpu.pc,
                        )),
                        steps: steps + 1,
                    };
                }
                StepOutcome::Halted => {
                    return RunResult {
                        outcome: RunOutcome::Ebreak,
                        steps,
                    };
                }
            }
            steps += 1;
        }
        RunResult {
            outcome: RunOutcome::MaxSteps,
            steps,
        }
    }

    /// Dump all integer registers + pc to stderr (for `--dump-regs`).
    pub fn dump_regs(&self) {
        let names = [
            "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3",
            "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
            "t3", "t4", "t5", "t6",
        ];
        eprintln!("pc  = {:#018x}", self.cpu.pc);
        for (i, name) in names.iter().enumerate() {
            eprintln!("x{i:<2} {name:<4} = {:#018x}", self.cpu.reg(i));
        }
    }
}

impl Default for UserEmulator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testelf;

    fn load_hello() -> UserEmulator {
        let mut emu = UserEmulator::new();
        let elf = testelf::hello_elf(0, 1);
        emu.load_elf(&elf, &["hello".to_string()], &["FOO=bar".to_string()])
            .expect("load hello");
        emu
    }

    #[test]
    fn hello_runs_to_exit_zero() {
        let mut emu = load_hello();
        let result = emu.run(RunOptions::default());
        assert_eq!(
            result.outcome,
            RunOutcome::Exited(0),
            "hello should exit 0, got {:?} after {} steps",
            result.outcome,
            result.steps
        );
        // Nine instructions: auipc, addi, addi, addi, addi, ecall,
        // addi, addi, ecall.
        assert_eq!(result.steps, 9);
    }

    #[test]
    fn initial_state_is_user_mode_at_entry_with_sp() {
        let emu = load_hello();
        assert_eq!(emu.cpu.privilege, PrivilegeMode::User);
        assert_eq!(emu.cpu.pc, 0x10000 + testelf::header_size(1));
        let st = emu.stack().unwrap();
        assert_eq!(emu.cpu.reg(2), st.sp);
        assert_eq!(emu.cpu.reg(10), 1); // argc
        assert_eq!(emu.cpu.reg(11), st.argv);
        // sp is 16-byte aligned.
        assert_eq!(st.sp % 16, 0);
    }

    #[test]
    fn stack_argv_and_auxv_readable_from_guest_memory() {
        let emu = load_hello();
        let st = emu.stack().unwrap();
        let mut buf = [0u8; 8];
        // argc
        assert!(emu.cpu.bus.read_bytes(st.sp, &mut buf));
        assert_eq!(u64::from_le_bytes(buf), 1);
        // argv[0] -> "hello"
        assert!(emu.cpu.bus.read_bytes(st.argv, &mut buf));
        let arg0 = u64::from_le_bytes(buf);
        let mut s = [0u8; 5];
        assert!(emu.cpu.bus.read_bytes(arg0, &mut s));
        assert_eq!(&s, b"hello");
        // envp: "FOO=bar" follows the argv NULL.
        assert!(emu.cpu.bus.read_bytes(st.argv + 16, &mut buf));
        let env0 = u64::from_le_bytes(buf);
        let mut e = [0u8; 7];
        assert!(emu.cpu.bus.read_bytes(env0, &mut e));
        assert_eq!(&e, b"FOO=bar");
        // Scan auxv for AT_PHDR / AT_ENTRY / AT_NULL.
        let mut addr = st.argv + 32; // past argv[0], NULL, envp[0], NULL
        let mut saw_phdr = false;
        let mut saw_entry = false;
        loop {
            assert!(emu.cpu.bus.read_bytes(addr, &mut buf));
            let ty = u64::from_le_bytes(buf);
            assert!(emu.cpu.bus.read_bytes(addr + 8, &mut buf));
            let val = u64::from_le_bytes(buf);
            if ty == stack::AT_NULL {
                assert_eq!(val, 0);
                break;
            }
            if ty == stack::AT_PHDR {
                saw_phdr = true;
                assert_eq!(val, emu.load_info().unwrap().phdr_addr.unwrap());
            }
            if ty == stack::AT_ENTRY {
                saw_entry = true;
                assert_eq!(val, 0x10000 + testelf::header_size(1));
            }
            addr += 16;
        }
        assert!(saw_phdr && saw_entry);
    }

    #[test]
    fn trap_stops_the_run() {
        let mut emu = UserEmulator::new();
        // An ELF whose only instruction is the reserved rs2=2
        // form of funct7 0x79: illegal. (FMV.D.X itself, rs2=0,
        // exists — Stage 2 — so it can no longer serve as the
        // illegal example. FLD used to be the example here; D
        // landed in Round 4b.)
        let fmvdx: u32 = (0x79 << 25) | (2 << 20) | (2 << 15) | (1 << 7) | 0x53;
        let elf = testelf::build_elf(
            0x10000 + testelf::header_size(1),
            &[testelf::SegmentSpec {
                vaddr: 0x10000,
                flags: crate::elf::PF_R | crate::elf::PF_X,
                data: fmvdx.to_le_bytes().to_vec(),
                memsz: 4,
            }],
        );
        emu.load_elf(&elf, &["fmvdx".to_string()], &[]).unwrap();
        let result = emu.run(RunOptions::default());
        assert_eq!(
            result.outcome,
            RunOutcome::Trapped(Trap::new(TrapKind::IllegalInstruction, fmvdx as u64))
        );
    }

    #[test]
    fn max_steps_stops_a_spin_loop() {
        let mut emu = UserEmulator::new();
        // jal x0, 0 — infinite loop at the entry point.
        let elf = testelf::build_elf(
            0x10000 + testelf::header_size(1),
            &[testelf::SegmentSpec {
                vaddr: 0x10000,
                flags: crate::elf::PF_R | crate::elf::PF_X,
                data: 0x0000_006fu32.to_le_bytes().to_vec(),
                memsz: 4,
            }],
        );
        emu.load_elf(&elf, &["spin".to_string()], &[]).unwrap();
        let result = emu.run(RunOptions {
            max_steps: 100,
            trace: false,
        });
        assert_eq!(result.outcome, RunOutcome::MaxSteps);
        assert_eq!(result.steps, 100);
    }

    #[test]
    fn bad_elf_load_fails() {
        let mut emu = UserEmulator::new();
        // 64 zero bytes: long enough to parse, wrong magic.
        assert!(matches!(
            emu.load_elf(&[0u8; 64], &["x".to_string()], &[]),
            Err(LoadError::Elf(ElfError::BadMagic))
        ));
        // Short file: too short to be an ELF at all.
        assert!(matches!(
            emu.load_elf(b"not an elf", &["x".to_string()], &[]),
            Err(LoadError::Elf(ElfError::TooShort))
        ));
    }
}
