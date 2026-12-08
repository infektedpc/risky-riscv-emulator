//! Linux user-mode syscall bridge.
//!
//! Intercepts `ECALL` from user mode (`a7` = syscall number,
//! `a0`–`a5` = arguments, `a0` = return value) and maps it onto host
//! operations via `std`. The bridge lives here, in `rv-linux-user`,
//! not in `rv-core` — the core stays OS-agnostic.
//!
//! Rules the bridge follows:
//!
//! * Guest errors never crash the emulator: failures return a
//!   negative Linux errno in `a0` (`-ENOENT`, `-EBADF`, `-EINVAL`,
//!   ...). Unknown syscalls return `-ENOSYS`.
//! * Guest memory access for syscall buffers goes through the
//!   [`MemoryBus`] (permission / range faults become `-EFAULT`).
//! * File descriptors are guest numbers; 0/1/2 are the host
//!   process's stdio, 3+ are host `std::fs::File`s.
//!
//! Implemented: `exit` (93), `exit_group` (94), `write` (64),
//! `read` (63), `openat` (56), `close` (57), `fstat` (80),
//! `newfstatat` (79), `lseek` (62), `mmap` (222), `mprotect` (226),
//! `munmap` (215), `brk` (214), `uname` (160), `getrandom` (278),
//! `clock_gettime` (113), `ioctl` (29, `TIOCGWINSZ` only),
//! `prlimit64` (261).
//!
//! Known limits (see `ROUNDLOG.md`): `mmap` has no `MAP_SHARED`
//! semantics (shared is treated as private), no `MAP_FIXED_NOREPLACE`
//! check, and no guard against overlapping a loaded segment or the
//! stack; `openat` resolves guest-relative paths against the host
//! working directory (or a guest directory fd); `read`/`write` on
//! pipes and sockets is not specially handled.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::time::Instant;

use rv_core::mmu::{FlatMemory, MemoryBus, Perms};
use rv_core::Cpu;

// Linux syscall numbers (riscv64, generic ABI).
pub const SYS_IOCTL: u64 = 29;
pub const SYS_OPENAT: u64 = 56;
pub const SYS_CLOSE: u64 = 57;
pub const SYS_LSEEK: u64 = 62;
pub const SYS_READ: u64 = 63;
pub const SYS_WRITE: u64 = 64;
pub const SYS_NEWFSTATAT: u64 = 79;
pub const SYS_FSTAT: u64 = 80;
pub const SYS_EXIT: u64 = 93;
pub const SYS_EXIT_GROUP: u64 = 94;
pub const SYS_CLOCK_GETTIME: u64 = 113;
pub const SYS_UNAME: u64 = 160;
pub const SYS_BRK: u64 = 214;
pub const SYS_MUNMAP: u64 = 215;
pub const SYS_MMAP: u64 = 222;
pub const SYS_MPROTECT: u64 = 226;
pub const SYS_PRLIMIT64: u64 = 261;
pub const SYS_GETRANDOM: u64 = 278;

// Linux errnos returned (negated) in a0.
pub const EPERM: i64 = 1;
pub const ENOENT: i64 = 2;
pub const ESRCH: i64 = 3;
pub const EIO: i64 = 5;
pub const EBADF: i64 = 9;
pub const EAGAIN: i64 = 11;
pub const ENOMEM: i64 = 12;
pub const EFAULT: i64 = 14;
pub const EINVAL: i64 = 22;
pub const ENOTTY: i64 = 25;
pub const ESPIPE: i64 = 29;
pub const ENOSYS: i64 = 38;
pub const ENOTDIR: i64 = 20;
pub const EISDIR: i64 = 21;
pub const ELOOP: i64 = 40;
pub const ENAMETOOLONG: i64 = 36;

// open(2) flags (riscv64 values are the generic ones).
pub const O_ACCMODE: u64 = 0o3;
pub const O_CREAT: u64 = 0o100;
pub const O_EXCL: u64 = 0o200;
pub const O_TRUNC: u64 = 0o1000;
pub const O_APPEND: u64 = 0o2000;
pub const O_DIRECTORY: u64 = 0o200000;
pub const O_NOFOLLOW: u64 = 0o400000;

// mmap(2) flags.
pub const PROT_READ: u64 = 0x1;
pub const PROT_WRITE: u64 = 0x2;
pub const PROT_EXEC: u64 = 0x4;
pub const MAP_SHARED: u64 = 0x01;
pub const MAP_PRIVATE: u64 = 0x02;
pub const MAP_FIXED: u64 = 0x10;
pub const MAP_ANONYMOUS: u64 = 0x20;

// fstatat(2) flags.
pub const AT_FDCWD: i64 = -100;
pub const AT_SYMLINK_NOFOLLOW: u64 = 0x100;

// ioctl requests.
pub const TIOCGWINSZ: u64 = 0x5413;

// clock_gettime(2) clock ids.
pub const CLOCK_REALTIME: u64 = 0;
pub const CLOCK_MONOTONIC: u64 = 1;
pub const CLOCK_MONOTONIC_RAW: u64 = 4;

// rlimit resources.
pub const RLIMIT_CPU: u32 = 0;
pub const RLIMIT_FSIZE: u32 = 1;
pub const RLIMIT_DATA: u32 = 2;
pub const RLIMIT_STACK: u32 = 3;
pub const RLIMIT_CORE: u32 = 4;
pub const RLIMIT_RSS: u32 = 5;
pub const RLIMIT_NPROC: u32 = 6;
pub const RLIMIT_NOFILE: u32 = 7;
pub const RLIMIT_MEMLOCK: u32 = 8;
pub const RLIMIT_AS: u32 = 9;
pub const RLIMIT_LOCKS: u32 = 10;
pub const RLIMIT_SIGPENDING: u32 = 11;
pub const RLIMIT_MSGQUEUE: u32 = 12;
pub const RLIMIT_NICE: u32 = 13;
pub const RLIMIT_RTPRIO: u32 = 14;
pub const RLIMIT_RTTIME: u32 = 15;

pub const PAGE_SIZE: u64 = 4096;
const RLIM_INFINITY: u64 = u64::MAX;

/// Outcome of handling one ECALL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyscallOutcome {
    /// Keep running.
    Continue,
    /// The guest exited (exit code already masked to 0..255).
    Exited(i32),
}

/// One guest file descriptor.
enum GuestFd {
    Stdin,
    Stdout,
    Stderr,
    File {
        file: File,
        /// Host path the fd was opened from (for dirfd-relative
        /// `openat` / `newfstatat`).
        path: PathBuf,
        is_dir: bool,
    },
}

/// One live `mmap` region.
#[derive(Debug, Clone, Copy)]
struct MmapAlloc {
    addr: u64,
    len: u64,
}

/// Mutable syscall state: file descriptors, heap, mmap area, limits.
pub struct SyscallState {
    fds: HashMap<i32, GuestFd>,
    next_fd: i32,
    /// Current program break.
    brk: u64,
    /// Lowest address the break may shrink to.
    heap_start: u64,
    /// Highest address the break may grow to.
    heap_limit: u64,
    /// Next address for downward `mmap` allocation.
    mmap_top: u64,
    /// Lowest address `mmap` may allocate.
    mmap_floor: u64,
    /// Highest address `mmap` may allocate (initial `mmap_top`).
    mmap_ceiling: u64,
    mmaps: Vec<MmapAlloc>,
    monotonic_start: Instant,
    rlimits: HashMap<u32, (u64, u64)>,
    /// When set (differential mode / corpus tests), guest writes to
    /// fd 1/2 are captured here instead of going to host stdio.
    captured_out: Option<Vec<u8>>,
    captured_err: Option<Vec<u8>>,
}

impl SyscallState {
    pub fn new(heap_start: u64, heap_limit: u64, mmap_top: u64) -> Self {
        let mut fds = HashMap::new();
        fds.insert(0, GuestFd::Stdin);
        fds.insert(1, GuestFd::Stdout);
        fds.insert(2, GuestFd::Stderr);
        let mut rlimits = HashMap::new();
        rlimits.insert(RLIMIT_STACK, (8 * 1024 * 1024, 8 * 1024 * 1024));
        rlimits.insert(RLIMIT_NOFILE, (1024, 1024 * 1024));
        rlimits.insert(RLIMIT_AS, (RLIM_INFINITY, RLIM_INFINITY));
        rlimits.insert(RLIMIT_DATA, (RLIM_INFINITY, RLIM_INFINITY));
        rlimits.insert(RLIMIT_CPU, (RLIM_INFINITY, RLIM_INFINITY));
        rlimits.insert(RLIMIT_FSIZE, (RLIM_INFINITY, RLIM_INFINITY));
        rlimits.insert(RLIMIT_CORE, (0, RLIM_INFINITY));
        rlimits.insert(RLIMIT_RSS, (RLIM_INFINITY, RLIM_INFINITY));
        rlimits.insert(RLIMIT_NPROC, (RLIM_INFINITY, RLIM_INFINITY));
        rlimits.insert(RLIMIT_MEMLOCK, (8 * 1024 * 1024, 8 * 1024 * 1024));
        rlimits.insert(RLIMIT_LOCKS, (RLIM_INFINITY, RLIM_INFINITY));
        rlimits.insert(RLIMIT_SIGPENDING, (RLIM_INFINITY, RLIM_INFINITY));
        rlimits.insert(RLIMIT_MSGQUEUE, (819200, 819200));
        rlimits.insert(RLIMIT_NICE, (0, 0));
        rlimits.insert(RLIMIT_RTPRIO, (0, 0));
        rlimits.insert(RLIMIT_RTTIME, (RLIM_INFINITY, RLIM_INFINITY));
        Self {
            fds,
            next_fd: 3,
            brk: heap_start,
            heap_start,
            heap_limit,
            mmap_top,
            mmap_floor: heap_limit,
            mmap_ceiling: mmap_top,
            mmaps: Vec::new(),
            monotonic_start: Instant::now(),
            rlimits,
            captured_out: None,
            captured_err: None,
        }
    }

    pub fn brk(&self) -> u64 {
        self.brk
    }

    /// Capture guest stdout/stderr in memory instead of writing to
    /// host stdio (differential mode and corpus tests). The buffers
    /// start empty; read them with [`Self::captured_stdout`] /
    /// [`Self::captured_stderr`].
    pub fn enable_capture(&mut self) {
        self.captured_out = Some(Vec::new());
        self.captured_err = Some(Vec::new());
    }

    /// Whether capture is enabled (both buffers present).
    pub fn capturing(&self) -> bool {
        self.captured_out.is_some() && self.captured_err.is_some()
    }

    /// Guest bytes written to fd 1 since capture was enabled (empty
    /// when capture is off).
    pub fn captured_stdout(&self) -> &[u8] {
        self.captured_out.as_deref().unwrap_or(&[])
    }

    /// Guest bytes written to fd 2 since capture was enabled (empty
    /// when capture is off).
    pub fn captured_stderr(&self) -> &[u8] {
        self.captured_err.as_deref().unwrap_or(&[])
    }

    /// Handle one ECALL: read `a7`/`a0`–`a5` from the CPU, dispatch,
    /// write the return value back to `a0`.
    pub fn handle(&mut self, cpu: &mut Cpu<FlatMemory>) -> SyscallOutcome {
        let nr = cpu.reg(17);
        let args = [
            cpu.reg(10),
            cpu.reg(11),
            cpu.reg(12),
            cpu.reg(13),
            cpu.reg(14),
            cpu.reg(15),
        ];
        let (ret, outcome) = self.dispatch(cpu, nr, args);
        cpu.set_reg(10, ret as u64);
        outcome
    }

    fn dispatch(
        &mut self,
        cpu: &mut Cpu<FlatMemory>,
        nr: u64,
        a: [u64; 6],
    ) -> (i64, SyscallOutcome) {
        match nr {
            SYS_EXIT | SYS_EXIT_GROUP => (0, SyscallOutcome::Exited((a[0] as i32) & 0xff)),
            SYS_READ => (
                self.sys_read(cpu, a[0] as i32, a[1], a[2] as usize),
                SyscallOutcome::Continue,
            ),
            SYS_WRITE => (
                self.sys_write(cpu, a[0] as i32, a[1], a[2] as usize),
                SyscallOutcome::Continue,
            ),
            SYS_OPENAT => (
                self.sys_openat(cpu, a[0] as i64, a[1], a[2], a[3] as u32),
                SyscallOutcome::Continue,
            ),
            SYS_CLOSE => (self.sys_close(a[0] as i32), SyscallOutcome::Continue),
            SYS_LSEEK => (
                self.sys_lseek(a[0] as i32, a[1] as i64, a[2] as u32),
                SyscallOutcome::Continue,
            ),
            SYS_NEWFSTATAT => (
                self.sys_newfstatat(cpu, a[0] as i64, a[1], a[2], a[3]),
                SyscallOutcome::Continue,
            ),
            SYS_FSTAT => (
                self.sys_fstat(cpu, a[0] as i32, a[1]),
                SyscallOutcome::Continue,
            ),
            SYS_BRK => (self.sys_brk(cpu, a[0]), SyscallOutcome::Continue),
            SYS_MMAP => (self.sys_mmap(cpu, a), SyscallOutcome::Continue),
            SYS_MUNMAP => (self.sys_munmap(cpu, a[0], a[1]), SyscallOutcome::Continue),
            SYS_MPROTECT => (
                self.sys_mprotect(cpu, a[0], a[1], a[2]),
                SyscallOutcome::Continue,
            ),
            SYS_UNAME => (self.sys_uname(cpu, a[0]), SyscallOutcome::Continue),
            SYS_GETRANDOM => (
                self.sys_getrandom(cpu, a[0], a[1] as usize),
                SyscallOutcome::Continue,
            ),
            SYS_CLOCK_GETTIME => (
                self.sys_clock_gettime(cpu, a[0], a[1]),
                SyscallOutcome::Continue,
            ),
            SYS_IOCTL => (
                self.sys_ioctl(cpu, a[0] as i32, a[1], a[2]),
                SyscallOutcome::Continue,
            ),
            SYS_PRLIMIT64 => (
                self.sys_prlimit64(cpu, a[0] as i64, a[1] as u32, a[2], a[3]),
                SyscallOutcome::Continue,
            ),
            _ => (-ENOSYS, SyscallOutcome::Continue),
        }
    }
}

// --- Guest memory helpers (through the bus, so faults -> -EFAULT) ---

fn read_guest(cpu: &mut Cpu<FlatMemory>, addr: u64, len: usize) -> Result<Vec<u8>, i64> {
    let mut buf = Vec::with_capacity(len);
    for i in 0..len {
        match cpu.bus.read_u8(addr.wrapping_add(i as u64)) {
            Ok(b) => buf.push(b),
            Err(_) => return Err(-EFAULT),
        }
    }
    Ok(buf)
}

fn write_guest(cpu: &mut Cpu<FlatMemory>, addr: u64, data: &[u8]) -> Result<(), i64> {
    for (i, &b) in data.iter().enumerate() {
        cpu.bus
            .write_u8(addr.wrapping_add(i as u64), b)
            .map_err(|_| -EFAULT)?;
    }
    Ok(())
}

fn read_cstring(cpu: &mut Cpu<FlatMemory>, addr: u64) -> Result<Vec<u8>, i64> {
    let mut out = Vec::new();
    for i in 0..4096 {
        match cpu.bus.read_u8(addr.wrapping_add(i)) {
            Ok(0) => return Ok(out),
            Ok(b) => out.push(b),
            Err(_) => return Err(-EFAULT),
        }
    }
    Err(-ENAMETOOLONG)
}

fn io_err_to_errno(e: &std::io::Error) -> i64 {
    -(e.raw_os_error().unwrap_or(EIO as i32) as i64)
}

/// Zero `[addr, addr + len)` in guest memory in bounded chunks
/// (via `write_bytes`, which bypasses permissions — the caller sets
/// the real permissions afterwards).
fn zero_range(bus: &mut FlatMemory, addr: u64, len: u64) -> bool {
    const CHUNK: u64 = 64 * 1024;
    let zeros = [0u8; CHUNK as usize];
    let mut off = 0u64;
    while off < len {
        let n = (len - off).min(CHUNK) as usize;
        if !bus.write_bytes(addr + off, &zeros[..n]) {
            return false;
        }
        off += n as u64;
    }
    true
}

fn align_up(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

fn align_down(v: u64, align: u64) -> u64 {
    v & !(align - 1)
}

impl SyscallState {
    // --- read / write / openat / close / lseek ---

    fn sys_read(&mut self, cpu: &mut Cpu<FlatMemory>, fd: i32, buf: u64, len: usize) -> i64 {
        // Linux returns -EBADF for a bad fd even with count 0, so the
        // fd is validated before the count-0 shortcut. (Round 5:
        // count 0 used to return 0 for any fd, including a bad one
        // or a write-only one.)
        if !matches!(
            self.fds.get(&fd),
            Some(GuestFd::Stdin) | Some(GuestFd::File { .. })
        ) {
            return -EBADF;
        }
        if len == 0 {
            return 0;
        }
        // Read from the host first into a scratch buffer, then copy
        // into guest memory (so a faulting guest pointer does not
        // consume input).
        let mut scratch = vec![0u8; len];
        let n = match self.fds.get_mut(&fd) {
            Some(GuestFd::Stdin) => std::io::stdin().read(&mut scratch),
            Some(GuestFd::File { file, .. }) => file.read(&mut scratch),
            Some(GuestFd::Stdout) | Some(GuestFd::Stderr) => return -EBADF,
            None => return -EBADF,
        };
        match n {
            Ok(n) => {
                scratch.truncate(n);
                match write_guest(cpu, buf, &scratch) {
                    Ok(()) => n as i64,
                    Err(e) => e,
                }
            }
            Err(e) => io_err_to_errno(&e),
        }
    }

    fn sys_write(&mut self, cpu: &mut Cpu<FlatMemory>, fd: i32, buf: u64, len: usize) -> i64 {
        // Same fd-first rule as read: a bad or read-only fd is -EBADF
        // even with count 0 (Round 5; count 0 used to return 0).
        if !matches!(
            self.fds.get(&fd),
            Some(GuestFd::Stdout) | Some(GuestFd::Stderr) | Some(GuestFd::File { .. })
        ) {
            return -EBADF;
        }
        if len == 0 {
            return 0;
        }
        let data = match read_guest(cpu, buf, len) {
            Ok(d) => d,
            Err(e) => return e,
        };
        let r = match self.fds.get_mut(&fd) {
            Some(GuestFd::Stdout) => {
                if let Some(cap) = self.captured_out.as_mut() {
                    cap.extend_from_slice(&data);
                    Ok(())
                } else {
                    std::io::stdout().write_all(&data)
                }
            }
            Some(GuestFd::Stderr) => {
                if let Some(cap) = self.captured_err.as_mut() {
                    cap.extend_from_slice(&data);
                    Ok(())
                } else {
                    std::io::stderr().write_all(&data)
                }
            }
            Some(GuestFd::File { file, .. }) => file.write_all(&data),
            Some(GuestFd::Stdin) => return -EBADF,
            None => return -EBADF,
        };
        match r {
            Ok(()) => len as i64,
            Err(e) => io_err_to_errno(&e),
        }
    }

    /// Resolve a guest path: absolute paths as-is, otherwise relative
    /// to `dirfd` (a guest directory fd) or the host working
    /// directory for `AT_FDCWD`.
    fn resolve_path(&self, dirfd: i64, path: &[u8]) -> Result<PathBuf, i64> {
        let s = String::from_utf8_lossy(path);
        let p = PathBuf::from(s.as_ref());
        if p.is_absolute() {
            return Ok(p);
        }
        if dirfd == AT_FDCWD {
            return Ok(p);
        }
        match self.fds.get(&(dirfd as i32)) {
            Some(GuestFd::File {
                path: base, is_dir, ..
            }) if *is_dir => Ok(base.join(p)),
            Some(GuestFd::File { .. }) => Err(-ENOTDIR),
            _ => Err(-EBADF),
        }
    }

    fn sys_openat(
        &mut self,
        cpu: &mut Cpu<FlatMemory>,
        dirfd: i64,
        path_addr: u64,
        flags: u64,
        mode: u32,
    ) -> i64 {
        let path_bytes = match read_cstring(cpu, path_addr) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let path = match self.resolve_path(dirfd, &path_bytes) {
            Ok(p) => p,
            Err(e) => return e,
        };
        if flags & O_NOFOLLOW != 0 {
            if let Ok(md) = std::fs::symlink_metadata(&path) {
                if md.file_type().is_symlink() {
                    return -ELOOP;
                }
            }
        }
        let mut opts = std::fs::OpenOptions::new();
        match flags & O_ACCMODE {
            0 => {
                opts.read(true);
            }
            1 => {
                opts.write(true);
            }
            2 => {
                opts.read(true).write(true);
            }
            _ => unreachable!(),
        }
        if flags & O_CREAT != 0 {
            if flags & O_EXCL != 0 {
                opts.create_new(true);
            } else {
                opts.create(true);
            }
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(mode);
            }
        }
        if flags & O_TRUNC != 0 {
            opts.truncate(true);
        }
        if flags & O_APPEND != 0 {
            opts.append(true);
        }
        let file = match opts.open(&path) {
            Ok(f) => f,
            Err(e) => return io_err_to_errno(&e),
        };
        let is_dir = file.metadata().map(|m| m.is_dir()).unwrap_or(false);
        if flags & O_DIRECTORY != 0 && !is_dir {
            return -ENOTDIR;
        }
        let fd = self.next_fd;
        self.next_fd += 1;
        self.fds.insert(fd, GuestFd::File { file, path, is_dir });
        fd as i64
    }

    fn sys_close(&mut self, fd: i32) -> i64 {
        match fd {
            0..=2 => 0, // stdio is process-global; pretend success.
            _ => {
                if self.fds.remove(&fd).is_some() {
                    0
                } else {
                    -EBADF
                }
            }
        }
    }

    fn sys_lseek(&mut self, fd: i32, offset: i64, whence: u32) -> i64 {
        let pos = match whence {
            0 => {
                if offset < 0 {
                    return -EINVAL;
                }
                SeekFrom::Start(offset as u64)
            }
            1 => SeekFrom::Current(offset),
            2 => SeekFrom::End(offset),
            _ => return -EINVAL,
        };
        match self.fds.get_mut(&fd) {
            Some(GuestFd::File { file, .. }) => match file.seek(pos) {
                Ok(n) => n as i64,
                Err(e) => io_err_to_errno(&e),
            },
            Some(GuestFd::Stdin) | Some(GuestFd::Stdout) | Some(GuestFd::Stderr) => -ESPIPE,
            None => -EBADF,
        }
    }

    // --- stat ---

    /// Write a riscv64 `struct stat` (asm-generic layout, 128 bytes)
    /// into guest memory from host metadata.
    fn write_stat(cpu: &mut Cpu<FlatMemory>, addr: u64, md: &std::fs::Metadata) -> Result<(), i64> {
        let mut st = [0u8; 128];
        let put64 = |st: &mut [u8; 128], off: usize, v: u64| {
            st[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let put32 = |st: &mut [u8; 128], off: usize, v: u32| {
            st[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        put64(&mut st, 0, md.dev());
        put64(&mut st, 8, md.ino());
        put32(&mut st, 16, md.mode());
        put32(&mut st, 20, md.nlink() as u32);
        put32(&mut st, 24, md.uid());
        put32(&mut st, 28, md.gid());
        put64(&mut st, 32, md.rdev());
        // 40: __pad1 (0)
        put64(&mut st, 48, md.size());
        put32(&mut st, 56, md.blksize() as u32);
        // 60: __pad2 (0)
        put64(&mut st, 64, md.blocks());
        put64(&mut st, 72, md.atime() as u64);
        put64(&mut st, 80, md.atime_nsec() as u64);
        put64(&mut st, 88, md.mtime() as u64);
        put64(&mut st, 96, md.mtime_nsec() as u64);
        put64(&mut st, 104, md.ctime() as u64);
        put64(&mut st, 112, md.ctime_nsec() as u64);
        // 120: __unused[2] (0)
        write_guest(cpu, addr, &st)
    }

    fn sys_fstat(&mut self, cpu: &mut Cpu<FlatMemory>, fd: i32, addr: u64) -> i64 {
        let md = match self.fds.get(&fd) {
            Some(GuestFd::File { file, .. }) => file.metadata(),
            Some(GuestFd::Stdin) | Some(GuestFd::Stdout) | Some(GuestFd::Stderr) => {
                std::fs::metadata(format!("/proc/self/fd/{fd}"))
            }
            None => return -EBADF,
        };
        match md {
            Ok(md) => match Self::write_stat(cpu, addr, &md) {
                Ok(()) => 0,
                Err(e) => e,
            },
            Err(e) => io_err_to_errno(&e),
        }
    }

    fn sys_newfstatat(
        &mut self,
        cpu: &mut Cpu<FlatMemory>,
        dirfd: i64,
        path_addr: u64,
        addr: u64,
        flags: u64,
    ) -> i64 {
        let path_bytes = match read_cstring(cpu, path_addr) {
            Ok(p) => p,
            Err(e) => return e,
        };
        if path_bytes.is_empty() {
            return -ENOENT;
        }
        let path = match self.resolve_path(dirfd, &path_bytes) {
            Ok(p) => p,
            Err(e) => return e,
        };
        let md = if flags & AT_SYMLINK_NOFOLLOW != 0 {
            std::fs::symlink_metadata(&path)
        } else {
            std::fs::metadata(&path)
        };
        match md {
            Ok(md) => match Self::write_stat(cpu, addr, &md) {
                Ok(()) => 0,
                Err(e) => e,
            },
            Err(e) => io_err_to_errno(&e),
        }
    }

    // --- brk / mmap / munmap / mprotect ---

    fn sys_brk(&mut self, cpu: &mut Cpu<FlatMemory>, addr: u64) -> i64 {
        if addr == 0 {
            return self.brk as i64;
        }
        if addr < self.heap_start || addr > self.heap_limit {
            return self.brk as i64;
        }
        if addr > self.brk {
            // Map the newly grown pages RW.
            let from = align_down(self.brk, PAGE_SIZE);
            let to = align_up(addr, PAGE_SIZE);
            cpu.bus.map(from, to - from, Perms::RW);
        } else if addr < self.brk {
            // Unmap whole pages fully above the new break.
            let from = align_up(addr, PAGE_SIZE);
            if from < self.brk {
                cpu.bus.unmap(from, self.brk - from);
            }
        }
        self.brk = addr;
        self.brk as i64
    }

    fn mmap_overlaps(&self, addr: u64, len: u64) -> bool {
        let end = addr + len;
        self.mmaps
            .iter()
            .any(|m| addr < m.addr + m.len && end > m.addr)
    }

    fn sys_mmap(&mut self, cpu: &mut Cpu<FlatMemory>, a: [u64; 6]) -> i64 {
        let addr = a[0];
        let len = a[1];
        let prot = a[2];
        let flags = a[3];
        let fd = a[4] as i32;
        let offset = a[5] as i64;
        if len == 0 {
            return -EINVAL;
        }
        // Nothing can be larger than the whole mmap area.
        if len > self.mmap_ceiling - self.mmap_floor {
            return -ENOMEM;
        }
        let len = align_up(len, PAGE_SIZE);
        let perms = Perms::new(
            prot & PROT_READ != 0,
            prot & PROT_WRITE != 0,
            prot & PROT_EXEC != 0,
        );
        // File-backed: read the file content first (via a clone, so
        // the guest fd's offset is untouched), before any address is
        // picked — a failed read must not consume an allocation.
        // Only the bytes that exist in the file are copied; the rest
        // stays zero.
        let file_data: Option<Vec<u8>> = if flags & MAP_ANONYMOUS == 0 {
            let file = match self.fds.get(&fd) {
                Some(GuestFd::File { file, .. }) => file,
                _ => return -EBADF,
            };
            if offset < 0 {
                return -EINVAL;
            }
            let mut f = match file.try_clone() {
                Ok(f) => f,
                Err(e) => return io_err_to_errno(&e),
            };
            if f.seek(SeekFrom::Start(offset as u64)).is_err() {
                return -EINVAL;
            }
            let mut buf = vec![0u8; len as usize];
            let n = match f.read(&mut buf) {
                Ok(n) => n,
                Err(e) => return io_err_to_errno(&e),
            };
            buf.truncate(n);
            Some(buf)
        } else {
            None
        };
        // Pick the address.
        let target = if flags & MAP_FIXED != 0 {
            if !addr.is_multiple_of(PAGE_SIZE) {
                return -EINVAL;
            }
            if addr < self.mmap_floor
                || addr.checked_add(len).is_none()
                || addr + len > self.mmap_ceiling
            {
                return -ENOMEM;
            }
            // MAP_FIXED replaces whatever was mapped there.
            self.mmaps
                .retain(|m| !(addr < m.addr + m.len && addr + len > m.addr));
            addr
        } else if addr != 0
            && addr.is_multiple_of(PAGE_SIZE)
            && addr >= self.mmap_floor
            && addr.checked_add(len).is_some()
            && addr + len <= self.mmap_top
            && !self.mmap_overlaps(addr, len)
        {
            addr // usable hint
        } else {
            // Allocate downward from mmap_top.
            if self.mmap_top < self.mmap_floor + len {
                return -ENOMEM;
            }
            let base = self.mmap_top - len;
            if base < self.mmap_floor {
                return -ENOMEM;
            }
            self.mmap_top = base;
            base
        };

        // Zero the region, then copy file bytes over it, then set
        // permissions. (Zeroing first matters for MAP_FIXED reuse.)
        if !zero_range(&mut cpu.bus, target, len) {
            return -ENOMEM;
        }
        if let Some(data) = file_data {
            if !cpu.bus.write_bytes(target, &data) {
                return -ENOMEM;
            }
        }
        if !cpu.bus.map(target, len, perms) {
            return -ENOMEM;
        }
        self.mmaps.push(MmapAlloc { addr: target, len });
        target as i64
    }

    fn sys_munmap(&mut self, cpu: &mut Cpu<FlatMemory>, addr: u64, len: u64) -> i64 {
        if len == 0 {
            return -EINVAL;
        }
        if !addr.is_multiple_of(PAGE_SIZE) {
            return -EINVAL;
        }
        let len = align_up(len, PAGE_SIZE);
        if addr.checked_add(len).is_none() {
            return -EINVAL;
        }
        let end = addr + len;
        // Split / drop tracked allocations overlapping [addr, end).
        let mut kept = Vec::new();
        for m in self.mmaps.drain(..) {
            let m_end = m.addr + m.len;
            if m_end <= addr || m.addr >= end {
                kept.push(m);
                continue;
            }
            if m.addr < addr {
                kept.push(MmapAlloc {
                    addr: m.addr,
                    len: addr - m.addr,
                });
            }
            if m_end > end {
                kept.push(MmapAlloc {
                    addr: end,
                    len: m_end - end,
                });
            }
        }
        self.mmaps = kept;
        if !zero_range(&mut cpu.bus, addr, len) {
            return -EINVAL;
        }
        cpu.bus.unmap(addr, len);
        0
    }

    fn sys_mprotect(&mut self, cpu: &mut Cpu<FlatMemory>, addr: u64, len: u64, prot: u64) -> i64 {
        if len == 0 {
            return 0;
        }
        if !addr.is_multiple_of(PAGE_SIZE) {
            return -EINVAL;
        }
        let len = align_up(len, PAGE_SIZE);
        if addr.checked_add(len).is_none() {
            return -ENOMEM;
        }
        let perms = Perms::new(
            prot & PROT_READ != 0,
            prot & PROT_WRITE != 0,
            prot & PROT_EXEC != 0,
        );
        if !cpu.bus.map(addr, len, perms) {
            return -ENOMEM;
        }
        0
    }

    // --- misc ---

    fn sys_uname(&mut self, cpu: &mut Cpu<FlatMemory>, addr: u64) -> i64 {
        // struct utsname: 6 fields of 65 bytes.
        let mut buf = [0u8; 65 * 6];
        let put = |buf: &mut [u8; 65 * 6], idx: usize, s: &str| {
            let dst = &mut buf[idx * 65..(idx + 1) * 65];
            let bytes = s.as_bytes();
            let n = bytes.len().min(64);
            dst[..n].copy_from_slice(&bytes[..n]);
        };
        put(&mut buf, 0, "Linux");
        put(&mut buf, 1, "rv64-emu");
        put(&mut buf, 2, "6.6.0");
        put(&mut buf, 3, "#1 rv64-emu SMP");
        put(&mut buf, 4, "riscv64");
        put(&mut buf, 5, "");
        match write_guest(cpu, addr, &buf) {
            Ok(()) => 0,
            Err(e) => e,
        }
    }

    fn sys_getrandom(&mut self, cpu: &mut Cpu<FlatMemory>, addr: u64, len: usize) -> i64 {
        if len == 0 {
            return 0;
        }
        let mut out = vec![0u8; len];
        // /dev/urandom never EOFs, so read exactly `len` bytes —
        // never `std::fs::read` the whole file.
        let filled = File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut out))
            .is_ok();
        if !filled {
            // Deterministic fallback (same seed note as stack.rs).
            let seed = b"rv64-emu-seed!\0\0";
            for (i, b) in out.iter_mut().enumerate() {
                *b = seed[i % seed.len()];
            }
        }
        match write_guest(cpu, addr, &out) {
            Ok(()) => len as i64,
            Err(e) => e,
        }
    }

    fn sys_clock_gettime(&mut self, cpu: &mut Cpu<FlatMemory>, clockid: u64, addr: u64) -> i64 {
        let (sec, nsec): (i64, i64) = match clockid {
            CLOCK_REALTIME => {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                (now.as_secs() as i64, now.subsec_nanos() as i64)
            }
            CLOCK_MONOTONIC | CLOCK_MONOTONIC_RAW => {
                let el = self.monotonic_start.elapsed();
                (el.as_secs() as i64, el.subsec_nanos() as i64)
            }
            _ => return -EINVAL,
        };
        let mut ts = [0u8; 16];
        ts[0..8].copy_from_slice(&sec.to_le_bytes());
        ts[8..16].copy_from_slice(&nsec.to_le_bytes());
        match write_guest(cpu, addr, &ts) {
            Ok(()) => 0,
            Err(e) => e,
        }
    }

    fn sys_ioctl(&mut self, cpu: &mut Cpu<FlatMemory>, fd: i32, request: u64, arg: u64) -> i64 {
        if !self.fds.contains_key(&fd) {
            return -EBADF;
        }
        match request {
            TIOCGWINSZ => {
                // struct winsize: ws_row, ws_col, ws_xpixel, ws_ypixel.
                let mut ws = [0u8; 8];
                ws[0..2].copy_from_slice(&24u16.to_le_bytes());
                ws[2..4].copy_from_slice(&80u16.to_le_bytes());
                match write_guest(cpu, arg, &ws) {
                    Ok(()) => 0,
                    Err(e) => e,
                }
            }
            _ => -ENOTTY,
        }
    }

    fn sys_prlimit64(
        &mut self,
        cpu: &mut Cpu<FlatMemory>,
        pid: i64,
        resource: u32,
        new_limit: u64,
        old_limit: u64,
    ) -> i64 {
        if pid != 0 {
            return -ESRCH;
        }
        if !self.rlimits.contains_key(&resource) {
            return -EINVAL;
        }
        if new_limit != 0 {
            let bytes = match read_guest(cpu, new_limit, 16) {
                Ok(b) => b,
                Err(e) => return e,
            };
            let cur = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let max = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            if cur != RLIM_INFINITY && max != RLIM_INFINITY && cur > max {
                return -EINVAL;
            }
            self.rlimits.insert(resource, (cur, max));
        }
        if old_limit != 0 {
            let (cur, max) = self.rlimits[&resource];
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&cur.to_le_bytes());
            buf[8..16].copy_from_slice(&max.to_le_bytes());
            if let Err(e) = write_guest(cpu, old_limit, &buf) {
                return e;
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testelf;

    /// An emulator-shaped fixture: a CPU over 256 MiB with a trivial
    /// ELF loaded, so syscalls have a real memory to work against.
    /// Returns (cpu, state, stack_top).
    fn fixture() -> (Cpu<FlatMemory>, SyscallState) {
        let mut mem = FlatMemory::new(0, 0x1000_0000);
        let elf = testelf::hello_elf(0, 1);
        let info = crate::elf::load(&mut mem, &elf).expect("load hello");
        let mut cpu = Cpu::new(mem);
        cpu.pc = info.entry;
        cpu.privilege = rv_core::PrivilegeMode::User;
        let state = SyscallState::new(info.brk, 0x0800_0000, 0x0F7F_F000);
        (cpu, state)
    }

    /// Call a syscall directly: set a7/a0-a5, handle, read a0.
    fn call(state: &mut SyscallState, cpu: &mut Cpu<FlatMemory>, nr: u64, args: [u64; 6]) -> i64 {
        cpu.set_reg(17, nr);
        for (i, v) in args.iter().enumerate() {
            cpu.set_reg(10 + i, *v);
        }
        let outcome = state.handle(cpu);
        assert_eq!(outcome, SyscallOutcome::Continue);
        cpu.reg(10) as i64
    }

    fn guest_str(cpu: &mut Cpu<FlatMemory>, addr: u64, bytes: &[u8]) {
        assert!(cpu.bus.write_bytes(addr, bytes));
    }

    #[test]
    fn unknown_syscall_returns_enosys() {
        let (mut cpu, mut state) = fixture();
        let r = call(&mut state, &mut cpu, 0xFFFF, [0; 6]);
        assert_eq!(r, -ENOSYS);
    }

    #[test]
    fn bad_pointer_returns_efault() {
        let (mut cpu, mut state) = fixture();
        // write(1, <unmapped>, 4)
        let r = call(
            &mut state,
            &mut cpu,
            SYS_WRITE,
            [1, 0xdead_0000, 4, 0, 0, 0],
        );
        assert_eq!(r, -EFAULT);
        // write to a bad fd.
        let r = call(&mut state, &mut cpu, SYS_WRITE, [99, 0x10000, 4, 0, 0, 0]);
        assert_eq!(r, -EBADF);
        // getrandom into unmapped memory.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_GETRANDOM,
            [0xdead_0000, 16, 0, 0, 0, 0],
        );
        assert_eq!(r, -EFAULT);
    }

    #[test]
    fn write_read_round_trip_through_a_file() {
        let (mut cpu, mut state) = fixture();
        let dir = std::env::temp_dir();
        let path = dir.join("rv64-emu-syscall-test.txt");
        let _ = std::fs::remove_file(&path);
        let path_str = path.to_str().unwrap().to_string();

        // Guest-side scratch: use the stack area (mapped RW by the
        // fixture? no — map a scratch page ourselves).
        let scratch = 0x30000u64;
        cpu.bus.map(scratch, 0x1000, Perms::RW);
        guest_str(&mut cpu, scratch, path_str.as_bytes());
        cpu.bus
            .write_u8(scratch + path_str.len() as u64, 0)
            .unwrap();

        // openat(AT_FDCWD, path, O_CREAT|O_RDWR|O_TRUNC, 0o644)
        let fd = call(
            &mut state,
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD as u64, scratch, O_CREAT | 2 | O_TRUNC, 0o644, 0, 0],
        );
        assert!(fd >= 3, "openat failed: {fd}");
        let fd = fd as i32;

        // write(fd, "guest-data", 10)
        let data_addr = scratch + 0x100;
        guest_str(&mut cpu, data_addr, b"guest-data");
        let n = call(
            &mut state,
            &mut cpu,
            SYS_WRITE,
            [fd as u64, data_addr, 10, 0, 0, 0],
        );
        assert_eq!(n, 10);

        // lseek(fd, 0, SEEK_SET) then read it back.
        let pos = call(&mut state, &mut cpu, SYS_LSEEK, [fd as u64, 0, 0, 0, 0, 0]);
        assert_eq!(pos, 0);
        let read_addr = scratch + 0x200;
        let n = call(
            &mut state,
            &mut cpu,
            SYS_READ,
            [fd as u64, read_addr, 10, 0, 0, 0],
        );
        assert_eq!(n, 10);
        let mut back = [0u8; 10];
        assert!(cpu.bus.read_bytes(read_addr, &mut back));
        assert_eq!(&back, b"guest-data");

        // fstat: size must be 10.
        let stat_addr = scratch + 0x300;
        let r = call(
            &mut state,
            &mut cpu,
            SYS_FSTAT,
            [fd as u64, stat_addr, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
        let mut size = [0u8; 8];
        assert!(cpu.bus.read_bytes(stat_addr + 48, &mut size));
        assert_eq!(u64::from_le_bytes(size), 10);

        // close, then close again -> -EBADF.
        assert_eq!(
            call(&mut state, &mut cpu, SYS_CLOSE, [fd as u64, 0, 0, 0, 0, 0]),
            0
        );
        assert_eq!(
            call(&mut state, &mut cpu, SYS_CLOSE, [fd as u64, 0, 0, 0, 0, 0]),
            -EBADF
        );

        // Host-side check: the file really holds the bytes.
        assert_eq!(std::fs::read(&path).unwrap(), b"guest-data");
        let _ = std::fs::remove_file(&path);

        // openat on a missing file -> -ENOENT.
        guest_str(&mut cpu, scratch, b"/nonexistent/rv64-emu-nope\0");
        let r = call(
            &mut state,
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD as u64, scratch, 0, 0, 0, 0],
        );
        assert_eq!(r, -ENOENT);
    }

    #[test]
    fn brk_grow_shrink_and_query() {
        let (mut cpu, mut state) = fixture();
        let start = state.brk();
        // brk(0) queries the current break.
        let r = call(&mut state, &mut cpu, SYS_BRK, [0, 0, 0, 0, 0, 0]);
        assert_eq!(r as u64, start);
        // Grow by 0x2000 and write to the new heap.
        let grown = start + 0x2000;
        let r = call(&mut state, &mut cpu, SYS_BRK, [grown, 0, 0, 0, 0, 0]);
        assert_eq!(r as u64, grown);
        assert!(cpu.bus.write_u64(start + 0x1000, 0xdead_beef).is_ok());
        assert_eq!(cpu.bus.read_u64(start + 0x1000), Ok(0xdead_beef));
        // Shrink back; the page above the new break faults.
        let r = call(&mut state, &mut cpu, SYS_BRK, [start, 0, 0, 0, 0, 0]);
        assert_eq!(r as u64, start);
        assert!(cpu.bus.read_u64(start + 0x1000).is_err());
        // brk past the heap limit is refused (returns current brk).
        let r = call(
            &mut state,
            &mut cpu,
            SYS_BRK,
            [0x0800_0000 + 0x1000, 0, 0, 0, 0, 0],
        );
        assert_eq!(r as u64, start);
    }

    #[test]
    fn mmap_munmap_round_trip() {
        let (mut cpu, mut state) = fixture();
        // Anonymous mmap, 8192 bytes.
        let addr = call(
            &mut state,
            &mut cpu,
            SYS_MMAP,
            [
                0,
                8192,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                u64::MAX,
                0,
            ],
        );
        assert!(addr > 0, "mmap failed: {addr}");
        let addr = addr as u64;
        assert_eq!(addr % PAGE_SIZE, 0);
        // The pages start zeroed, are writable, and hold values.
        assert_eq!(cpu.bus.read_u64(addr), Ok(0));
        assert!(cpu
            .bus
            .write_u64(addr + 0x1000, 0x1122_3344_5566_7788)
            .is_ok());
        assert_eq!(cpu.bus.read_u64(addr + 0x1000), Ok(0x1122_3344_5566_7788));
        // mprotect to read-only: stores fault now.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_MPROTECT,
            [addr, 8192, PROT_READ, 0, 0, 0],
        );
        assert_eq!(r, 0);
        assert!(cpu.bus.write_u64(addr, 1).is_err());
        assert_eq!(cpu.bus.read_u64(addr + 0x1000), Ok(0x1122_3344_5566_7788));
        // munmap the first page only; it faults, the second stays.
        let r = call(&mut state, &mut cpu, SYS_MUNMAP, [addr, 4096, 0, 0, 0, 0]);
        assert_eq!(r, 0);
        assert!(cpu.bus.read_u64(addr).is_err());
        assert_eq!(cpu.bus.read_u64(addr + 0x1000), Ok(0x1122_3344_5566_7788));
        // munmap the rest.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_MUNMAP,
            [addr + 4096, 4096, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
        assert!(cpu.bus.read_u64(addr + 0x1000).is_err());
        // mmap with len 0 -> -EINVAL.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_MMAP,
            [0, 0, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, u64::MAX, 0],
        );
        assert_eq!(r, -EINVAL);
    }

    #[test]
    fn mmap_file_backed() {
        let (mut cpu, mut state) = fixture();
        let dir = std::env::temp_dir();
        let path = dir.join("rv64-emu-mmap-test.bin");
        std::fs::write(&path, b"FILEBACKED").unwrap();
        let path_str = path.to_str().unwrap().to_string();
        let scratch = 0x30000u64;
        cpu.bus.map(scratch, 0x1000, Perms::RW);
        guest_str(&mut cpu, scratch, path_str.as_bytes());
        cpu.bus
            .write_u8(scratch + path_str.len() as u64, 0)
            .unwrap();
        let fd = call(
            &mut state,
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD as u64, scratch, 0, 0, 0, 0],
        );
        assert!(fd >= 3);
        let addr = call(
            &mut state,
            &mut cpu,
            SYS_MMAP,
            [0, 4096, PROT_READ, MAP_PRIVATE, fd as u64, 0],
        );
        assert!(addr > 0, "file mmap failed: {addr}");
        let mut buf = [0u8; 10];
        assert!(cpu.bus.read_bytes(addr as u64, &mut buf));
        assert_eq!(&buf, b"FILEBACKED");
        // Bytes past EOF in the page are zero.
        assert_eq!(cpu.bus.read_u8(addr as u64 + 100), Ok(0));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn uname_clock_getrandom_ioctl_prlimit() {
        let (mut cpu, mut state) = fixture();
        let scratch = 0x30000u64;
        cpu.bus.map(scratch, 0x1000, Perms::RW);

        // uname
        let r = call(&mut state, &mut cpu, SYS_UNAME, [scratch, 0, 0, 0, 0, 0]);
        assert_eq!(r, 0);
        let mut field = [0u8; 65];
        assert!(cpu.bus.read_bytes(scratch, &mut field));
        assert_eq!(&field[..5], b"Linux");
        assert!(cpu.bus.read_bytes(scratch + 4 * 65, &mut field));
        assert_eq!(&field[..7], b"riscv64");

        // clock_gettime(CLOCK_REALTIME)
        let r = call(
            &mut state,
            &mut cpu,
            SYS_CLOCK_GETTIME,
            [CLOCK_REALTIME, scratch + 0x100, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
        let mut sec = [0u8; 8];
        assert!(cpu.bus.read_bytes(scratch + 0x100, &mut sec));
        assert!(u64::from_le_bytes(sec) > 1_700_000_000);
        // clock_gettime(CLOCK_MONOTONIC) twice: non-decreasing.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_CLOCK_GETTIME,
            [CLOCK_MONOTONIC, scratch + 0x100, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
        assert!(cpu.bus.read_bytes(scratch + 0x100, &mut sec));
        let t1 = u64::from_le_bytes(sec);
        let r = call(
            &mut state,
            &mut cpu,
            SYS_CLOCK_GETTIME,
            [CLOCK_MONOTONIC, scratch + 0x100, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
        assert!(cpu.bus.read_bytes(scratch + 0x100, &mut sec));
        assert!(u64::from_le_bytes(sec) >= t1);
        // Unknown clock -> -EINVAL.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_CLOCK_GETTIME,
            [99, scratch + 0x100, 0, 0, 0, 0],
        );
        assert_eq!(r, -EINVAL);

        // getrandom returns the requested count and fills the buffer.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_GETRANDOM,
            [scratch + 0x200, 32, 0, 0, 0, 0],
        );
        assert_eq!(r, 32);

        // ioctl TIOCGWINSZ -> 24x80.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_IOCTL,
            [1, TIOCGWINSZ, scratch + 0x300, 0, 0, 0],
        );
        assert_eq!(r, 0);
        let mut ws = [0u8; 4];
        assert!(cpu.bus.read_bytes(scratch + 0x300, &mut ws));
        assert_eq!(u16::from_le_bytes([ws[0], ws[1]]), 24);
        assert_eq!(u16::from_le_bytes([ws[2], ws[3]]), 80);
        // Unknown ioctl -> -ENOTTY.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_IOCTL,
            [1, 0x1234, scratch + 0x300, 0, 0, 0],
        );
        assert_eq!(r, -ENOTTY);

        // prlimit64 get RLIMIT_STACK -> 8 MiB.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_PRLIMIT64,
            [0, RLIMIT_STACK as u64, 0, scratch + 0x400, 0, 0],
        );
        assert_eq!(r, 0);
        let mut lim = [0u8; 16];
        assert!(cpu.bus.read_bytes(scratch + 0x400, &mut lim));
        assert_eq!(
            u64::from_le_bytes(lim[0..8].try_into().unwrap()),
            8 * 1024 * 1024
        );
        // prlimit64 on another pid -> -ESRCH; unknown resource -> -EINVAL.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_PRLIMIT64,
            [1234, RLIMIT_STACK as u64, 0, scratch + 0x400, 0, 0],
        );
        assert_eq!(r, -ESRCH);
        let r = call(
            &mut state,
            &mut cpu,
            SYS_PRLIMIT64,
            [0, 999, 0, scratch + 0x400, 0, 0],
        );
        assert_eq!(r, -EINVAL);
    }

    #[test]
    fn syscall_edge_cases_round5() {
        let (mut cpu, mut state) = fixture();
        let scratch = 0x30000u64;
        cpu.bus.map(scratch, 0x1000, Perms::RW);

        // write/read with count 0: valid fd -> 0, without touching
        // the (bad) pointer.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_WRITE,
            [1, 0xdead_0000, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
        let r = call(&mut state, &mut cpu, SYS_READ, [0, 0xdead_0000, 0, 0, 0, 0]);
        assert_eq!(r, 0);
        // ...but a bad fd is -EBADF even with count 0 (Round 5 fix:
        // count 0 used to return 0 for any fd).
        let r = call(&mut state, &mut cpu, SYS_WRITE, [99, 0x10000, 0, 0, 0, 0]);
        assert_eq!(r, -EBADF);
        let r = call(&mut state, &mut cpu, SYS_READ, [99, 0x10000, 0, 0, 0, 0]);
        assert_eq!(r, -EBADF);
        // Wrong direction with count 0 is -EBADF too.
        let r = call(&mut state, &mut cpu, SYS_READ, [1, 0x10000, 0, 0, 0, 0]);
        assert_eq!(r, -EBADF);
        let r = call(&mut state, &mut cpu, SYS_WRITE, [0, 0x10000, 0, 0, 0, 0]);
        assert_eq!(r, -EBADF);

        // brk below the heap start is refused (returns current brk).
        let start = state.brk();
        let r = call(
            &mut state,
            &mut cpu,
            SYS_BRK,
            [start - 0x1000, 0, 0, 0, 0, 0],
        );
        assert_eq!(r as u64, start);
        assert_eq!(state.brk(), start);
        // brk(1) (below the heap start, nonzero) is refused too.
        let r = call(&mut state, &mut cpu, SYS_BRK, [1, 0, 0, 0, 0, 0]);
        assert_eq!(r as u64, start);

        // mmap length 0 -> -EINVAL; munmap length 0 -> -EINVAL.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_MMAP,
            [0, 0, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, u64::MAX, 0],
        );
        assert_eq!(r, -EINVAL);
        let r = call(
            &mut state,
            &mut cpu,
            SYS_MUNMAP,
            [0x0F00_0000, 0, 0, 0, 0, 0],
        );
        assert_eq!(r, -EINVAL);
        // munmap of a never-mapped range inside the address space is
        // a no-op success (Linux semantics), not an error.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_MUNMAP,
            [0x0F00_0000, 4096, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
        // munmap outside the address space -> -EINVAL; unaligned -> -EINVAL.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_MUNMAP,
            [0xdead_0000, 4096, 0, 0, 0, 0],
        );
        assert_eq!(r, -EINVAL);
        let r = call(
            &mut state,
            &mut cpu,
            SYS_MUNMAP,
            [0x0F00_0001, 4096, 0, 0, 0, 0],
        );
        assert_eq!(r, -EINVAL);

        // openat of a nonexistent path -> -ENOENT.
        guest_str(&mut cpu, scratch, b"/nonexistent/rv64-emu-nope\0");
        let r = call(
            &mut state,
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD as u64, scratch, 0, 0, 0, 0],
        );
        assert_eq!(r, -ENOENT);

        // Read from a directory fd -> -EISDIR; count 0 on it -> 0.
        guest_str(&mut cpu, scratch, b"/tmp\0");
        let fd = call(
            &mut state,
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD as u64, scratch, O_DIRECTORY, 0, 0, 0],
        );
        assert!(fd >= 3, "openat /tmp failed: {fd}");
        let r = call(
            &mut state,
            &mut cpu,
            SYS_READ,
            [fd as u64, scratch + 0x100, 10, 0, 0, 0],
        );
        assert_eq!(r, -EISDIR);
        let r = call(
            &mut state,
            &mut cpu,
            SYS_READ,
            [fd as u64, scratch + 0x100, 0, 0, 0, 0],
        );
        assert_eq!(r, 0);
        // Write to a directory fd: the fd is O_RDONLY, so Linux
        // returns -EBADF (access mode is checked before file type).
        // A writable directory fd cannot exist: opening a directory
        // O_RDWR fails at open time with -EISDIR.
        guest_str(&mut cpu, scratch + 0x100, b"xx");
        let r = call(
            &mut state,
            &mut cpu,
            SYS_WRITE,
            [fd as u64, scratch + 0x100, 2, 0, 0, 0],
        );
        assert_eq!(r, -EBADF);
        let r = call(
            &mut state,
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD as u64, scratch, 2, 0, 0, 0],
        );
        assert_eq!(r, -EISDIR);

        // clock_gettime with a bad clockid -> -EINVAL.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_CLOCK_GETTIME,
            [999, scratch + 0x200, 0, 0, 0, 0],
        );
        assert_eq!(r, -EINVAL);
        // ...and with a bad timespec pointer -> -EFAULT.
        let r = call(
            &mut state,
            &mut cpu,
            SYS_CLOCK_GETTIME,
            [CLOCK_REALTIME, 0xdead_0000, 0, 0, 0, 0],
        );
        assert_eq!(r, -EFAULT);

        // Unknown syscall -> -ENOSYS (with arbitrary args).
        let r = call(&mut state, &mut cpu, 12345, [1, 2, 3, 4, 5, 6]);
        assert_eq!(r, -ENOSYS);
    }

    #[test]
    fn newfstatat_and_exit() {
        let (mut cpu, mut state) = fixture();
        let scratch = 0x30000u64;
        cpu.bus.map(scratch, 0x1000, Perms::RW);
        // newfstatat on /tmp (a directory that exists).
        guest_str(&mut cpu, scratch, b"/tmp\0");
        let r = call(
            &mut state,
            &mut cpu,
            SYS_NEWFSTATAT,
            [AT_FDCWD as u64, scratch, scratch + 0x100, 0, 0, 0],
        );
        assert_eq!(r, 0);
        // mode at offset 16: directory bit 0o040000 must be set.
        let mut mode = [0u8; 4];
        assert!(cpu.bus.read_bytes(scratch + 0x100 + 16, &mut mode));
        assert_ne!(u32::from_le_bytes(mode) & 0o170000, 0);
        assert_eq!(u32::from_le_bytes(mode) & 0o170000, 0o040000);

        // exit_group(42) reports Exited(42).
        cpu.set_reg(17, SYS_EXIT_GROUP);
        cpu.set_reg(10, 42);
        assert_eq!(state.handle(&mut cpu), SyscallOutcome::Exited(42));
        // exit(300) masks to 8 bits.
        cpu.set_reg(17, SYS_EXIT);
        cpu.set_reg(10, 300);
        assert_eq!(state.handle(&mut cpu), SyscallOutcome::Exited(44));
    }
}
