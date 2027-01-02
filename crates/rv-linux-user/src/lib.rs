//! `rv-linux-user` — Linux user-mode runner for `rv64-emu`.
//!
//! Round 2: the real work landed.
//!
//! * [`elf`] — ELF64 little-endian RISC-V loader (adapted from the
//!   proven core's `elf.rs`): validates the header, loads `PT_LOAD`
//!   segments with their permissions, zero-fills `.bss`, computes
//!   the program break and the `AT_PHDR` address. `PT_INTERP`
//!   (dynamic binaries) is rejected — only static binaries.
//! * [`stack`] — initial stack + auxv at the top of guest memory
//!   (argc/argv/envp/auxv, 16-byte aligned `sp`, `AT_RANDOM` from
//!   `/dev/urandom` with a fixed-seed fallback).
//! * [`syscall`] — the Linux syscall bridge: `ECALL` from user mode
//!   mapped onto host operations via `std` (exit, read, write,
//!   openat, close, fstat, lseek, mmap, brk, uname, getrandom,
//!   clock_gettime, ioctl, prlimit64, ...). Guest errors return a
//!   negative errno in `a0`; they never crash the emulator.
//! * [`emu`] — [`UserEmulator`], which ties it together: owns a
//!   [`rv_core::Cpu`] over [`rv_core::FlatMemory`], loads an ELF,
//!   runs it.
//! * [`testelf`] — hand-assembled test ELFs. There is no riscv64
//!   cross toolchain in the sandbox, so this stands in for a
//!   cross-compiled static musl binary in tests and the hello-world
//!   gate.

//!
//! Front ends: the CLI runs a user-mode guest directly; the
//! GUI runs one on its emulator thread and shows captured
//! stdout/stderr in the Serial pane. Both go through
//! [`UserEmulator`], so exit codes and trap reporting match.
pub mod elf;
pub mod emu;
pub mod stack;
pub mod syscall;
pub mod testelf;

pub use elf::{ElfError, LoadInfo, Segment};
pub use emu::{LoadError, RunOptions, RunOutcome, RunResult, UserEmulator};
pub use syscall::{SyscallOutcome, SyscallState};
