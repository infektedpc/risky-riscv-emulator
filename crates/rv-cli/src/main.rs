//! `rv64-emu` — command-line runner for the rv64-emu RISC-V emulator.
//!
//! Usage:
//!
//! ```text
//! rv64-emu [--max-instructions N] [--trace] [--dump-regs]
//!          [--env KEY=VAL ...]
//!          [--expect-stdout FILE] [--expect-stderr FILE]
//!          [--expect-exit CODE]
//!          [--] <program> [args...]
//! ```
//!
//! Loads a static riscv64 ELF and runs it in user mode. The
//! process exit code is the guest's exit code; a guest trap,
//! `EBREAK`, or an exhausted step budget exits non-zero with a
//! message on stderr.
//!
//! System mode (`--system` / `--kernel`): instead of user mode,
//! boot a bare-metal ELF (`--system`) or a Linux kernel
//! (`--kernel`, ELF vmlinux or flat Image) on the full machine
//! (RAM + UART + CLINT + PLIC + virtio). Guest UART output goes to
//! this process's stdout, and host stdin is forwarded to the guest
//! UART (type at the guest's prompt; the run stays headless when
//! stdin is empty or ends). Virtio-console (hvc0) output also goes
//! to stdout; stdin still feeds the UART only. A bare-metal guest
//! halts with the EBREAK convention (a0 = 0xdead, exit code in
//! a1); a kernel runs until the step budget runs out (exit 124)
//! or fails. Guest power calls are real: SBI SRST shutdown exits
//! 0, SRST reboot reloads the boot image and runs again, and
//! SBI SUSP suspend-to-RAM parks the run until a wake source
//! (timer deadline, or stdin input) resumes it.
//!
//! Differential mode (`--expect-*`): instead of passing the guest's
//! stdout/stderr through, the runner captures them and compares
//! them (and the exit code) against the given files/code. A mismatch
//! prints a diff (first differing byte/line) and exits 3; a match
//! exits 0. A guest that traps, hits `EBREAK`, or exhausts its step
//! budget never satisfies an expectation. This is the harness later
//! rounds and maintainers use to regression-test guest programs; the
//! corpus in `rv-linux-user/tests/corpus.rs` drives the same checks
//! in-process. There is no QEMU/oracle comparison anywhere —
//! expectations are recorded files, not a second emulator.

use std::process::ExitCode;

use rv_devices::{SystemEmulator, SystemOutcome, SystemRunOptions, RAM_SIZE_DEFAULT};
use rv_linux_user::{RunOptions, RunOutcome, UserEmulator};

const USAGE: &str = "rv64-emu — RISC-V (RV64) emulator for Linux

usage: rv64-emu [options] <program> [args...]

options:
  --max-instructions N   stop after N instructions (default 10000000)
  --trace                log pc + decoded instruction to stderr
  --dump-regs            dump registers to stderr on halt/trap
  --stats                print profiling counters to stderr when the
                         run ends (retired instructions, decodes,
                         translations requested, page-table walks)
  --dump-on-stall N      system mode only: if aggregate instret is
                         unchanged for N consecutive hart-steps,
                         dump pc/time/mtime/mtimecmp/mip/mie/sie,
                         bytes at pc and the Sv39 PTE chain to
                         stderr and exit 1 (sequential only;
                         rejects --parallel). Catches WFI-parked
                         and trap-loop stalls, not busy loops.
  --env KEY=VAL          set a guest environment variable (repeatable)
  --expect-stdout FILE   differential mode: guest stdout must equal
                         the file's bytes
  --expect-stderr FILE   differential mode: guest stderr must equal
                         the file's bytes
  --expect-exit CODE     differential mode: guest exit code must be
                         CODE (0..255)
  --system               system mode: boot <program> as a bare-metal
                         ELF (M-mode entry, no delegation, UART to
                         stdout)
  --kernel               system mode: boot <program> as a Linux kernel
                         (ELF or flat Image, OpenSBI-style S-mode
                         handoff with a DTB)
  --smp N                system mode: boot with N harts (default 1,
                         max 16). The harts share one bus and step
                         round-robin, one step per hart per round;
                         the DTB lists all N harts and secondaries
                         start via SBI HSM hart-start.
  --ram-mb MB            system mode: guest RAM in MiB (default 128,
                         16..65536). The DTB memory node, the DTB
                         placement (1 MiB below the top of RAM) and
                         the initial stack all follow the chosen
                         size; a snapshot restore must match the
                         size the snapshot was taken with, and
                         defaults to it when the flag is absent.
  --jit                system mode: run pure-integer blocks as
                         native x86-64 code (Stage 9 JIT, optional
                         backend; off by default, interpreter stays
                         the fallback for everything else). Linux
                         x86-64 only; silently a no-op elsewhere.
  --jit-diff           system mode: JIT + diff — run the JIT with
                         per-instruction lockstep checking against
                         the interpreter (exit pc + all GPRs).
                         Only JIT-lowered integer (RV64IM +
                         B/Zicond) instructions are checked;
                         fallback blocks run the identical
                         interpreter path and
                         are unchecked. Runs at interpreter speed
                         or slower. First divergence stops the
                         guest, prints a report, and exits 70.
                         Linux x86-64 only (refused elsewhere);
                         cannot be used with --trace or
                         --gdb-port. Implies --jit.
  --parallel           system mode: run one OS thread per hart
                         instead of stepping round-robin on one
                         thread. Single-threaded stays the default
                         until the threaded path proves itself faster
                         AND correct; the threaded interleaving is
                         nondeterministic, but no single-hart-visible
                         state may differ.
  --initrd FILE          initrd image for --kernel
  --disk FILE            disk image for virtio-blk in --system /
                         --kernel runs (e.g. the RustOS disk)
  --net-mac MAC          virtio-net MAC address in --system /
                         --kernel runs, as AA:BB:CC:DD:EE:FF
                         (default 52:54:00:12:34:56). The net
                         device (slot 3, virtio@10004000, irq 4)
                         is always present; this only changes
                         its address. A snapshot restore
                         overrides it with the snapshot's MAC.
  --net-backend BACKEND  virtio-net backend in --system / --kernel
                         runs: gateway (default — a slirp-style
                         peer answering ARP / ICMP echo for
                         10.0.2.2) or loopback (every frame
                         echoed back). A snapshot restore
                         overrides it with the snapshot's
                         backend.
  --dtb-isa-profile PROFILE
                         system mode: ISA advertised in the DTB:
                         full (default, everything implemented),
                         no-vb (hide V and B), or qemu-virt
                         (approximate QEMU virt's default CPU).
                         Only changes what the guest is told, for
                         boot debugging; implementation unchanged.
  --sound-backend BACKEND
                         virtio-snd backend in --system /
                         --kernel runs: sink (default — guest
                         PCM is counted and dropped) or
                         wav:<path> (guest PCM is written to
                         a .wav file at <path>). The sound
                         device (slot 5, virtio@10006000,
                         irq 6) is always present. A snapshot
                         restore overrides it with the
                         snapshot's backend.
  --bootargs ARGS        kernel command line for --kernel
                         (default: earlycon=uart8250,mmio,0x10000000
                         console=ttyS0)
  --gdb-port PORT        system mode only: listen on
                         127.0.0.1:PORT for a GDB remote-protocol
                         client (see crates/rv-devices/src/gdb.rs).
                         The run starts stopped; the client drives
                         continue / step / breakpoints. Single-
                         threaded even with --parallel.
  --snapshot-at N --snapshot-save FILE
                         system mode only: after N retired
                         instructions, save a snapshot of the full
                         emulator state (CPU + RAM + devices, see
                         crates/rv-devices/src/snapshot.rs) to FILE
                         and stop (exit 0). Sequential mode only:
                         refused with --parallel or --gdb-port.
  --snapshot-load FILE   restore a snapshot saved by
                         --snapshot-at instead of booting a kernel:
                         <program> is not needed. The disk image
                         the snapshot was taken with must be loaded
                         first with --disk (same capacity, else the
                         restore fails). With --gdb-port the stub
                         re-listens fresh after the restore,
                         detached. Snapshots are local test
                         artifacts, not part of any push.
  --tohost ADDR        system mode only: poll the RAM word at
                         physical address ADDR (hex, 0x... or
                         plain) after every step and stop when it
                         becomes nonzero — the riscv-tests
                         protocol. Value 1 means pass;
                         (test << 1) | 1 means that test failed.
                         Sequential mode only (refused with
                         --parallel, --gdb-port, --snapshot-at).
  --sig-dump B,E,FILE   system mode only: when the run ends,
                         write the RAM bytes [B, E) (hex
                         addresses) to FILE — the RISCOF/ACT
                         signature dump. The range must lie in
                         RAM; a failed dump exits 1.
  --                     end of options
  -h, --help             show this help
  --version              print the emulator and spec versions
                         (ISA, privileged spec, SBI, RVA status;
                         see rv-core/src/versions.rs) and exit 0

The guest's exit code becomes this process's exit code. A guest
trap, EBREAK, or exhausted step budget exits non-zero.

In differential mode (--expect-*), the guest's output is captured
and compared instead of passed through: a match exits 0, a mismatch
prints a diff to stderr and exits 3. A guest that traps, hits
EBREAK, or exhausts its step budget never satisfies an expectation.";

struct Args {
    program: String,
    guest_args: Vec<String>,
    env: Vec<String>,
    max_instructions: u64,
    trace: bool,
    dump_regs: bool,
    stats: bool,
    dump_on_stall: Option<u64>,
    expect_stdout: Option<String>,
    expect_stderr: Option<String>,
    expect_exit: Option<i32>,
    system: bool,
    kernel: bool,
    smp: usize,
    ram_mb: Option<u64>,
    ram_mb_explicit: bool,
    parallel: bool,
    jit: bool,
    jit_diff: bool,
    initrd: Option<String>,
    disk: Option<String>,
    net_mac: Option<[u8; 6]>,
    net_backend: Option<rv_devices::NetBackend>,
    dtb_isa_profile: Option<rv_devices::dtb::IsaProfile>,
    sound_backend: Option<rv_devices::SoundBackend>,
    bootargs: Option<String>,
    gdb_port: Option<u16>,
    snapshot_at: Option<u64>,
    snapshot_save: Option<String>,
    snapshot_load: Option<String>,
    tohost: Option<u64>,
    sig_dump: Option<(u64, u64, String)>,
    smp_explicit: bool,
    version: bool,
}

/// Parse an `AA:BB:CC:DD:EE:FF` MAC address for
/// `--net-mac`; `None` on any malformed input.
fn parse_mac(s: &str) -> Option<[u8; 6]> {
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() != 6 {
        return None;
    }
    let mut mac = [0u8; 6];
    for (i, p) in parts.iter().enumerate() {
        if p.len() != 2 {
            return None;
        }
        mac[i] = u8::from_str_radix(p, 16).ok()?;
    }
    Some(mac)
}

/// Parse and validate the command line into [`Args`].
/// Every flag combination the runners cannot honour is
/// rejected here with a plain message, before any guest
/// is loaded.
fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        program: String::new(),
        guest_args: Vec::new(),
        env: Vec::new(),
        max_instructions: 10_000_000,
        trace: false,
        dump_regs: false,
        stats: false,
        dump_on_stall: None,
        expect_stdout: None,
        expect_stderr: None,
        expect_exit: None,
        system: false,
        kernel: false,
        smp: 1,
        ram_mb: None,
        ram_mb_explicit: false,
        parallel: false,
        jit: false,
        jit_diff: false,
        initrd: None,
        disk: None,
        net_mac: None,
        net_backend: None,
        dtb_isa_profile: None,
        sound_backend: None,
        bootargs: None,
        gdb_port: None,
        snapshot_at: None,
        snapshot_save: None,
        snapshot_load: None,
        tohost: None,
        sig_dump: None,
        smp_explicit: false,
        version: false,
    };
    let mut i = 0;
    let mut seen_dashdash = false;
    while i < argv.len() {
        let a = &argv[i];
        if !seen_dashdash && a == "--" {
            seen_dashdash = true;
            i += 1;
            continue;
        }
        if args.program.is_empty() && !seen_dashdash && a.starts_with("--") {
            match a.as_str() {
                "--trace" => args.trace = true,
                "--dump-regs" => args.dump_regs = true,
                "--stats" => args.stats = true,
                "--dump-on-stall" => {
                    i += 1;
                    let n = argv.get(i).ok_or("--dump-on-stall needs a step count")?;
                    let n = n
                        .parse::<u64>()
                        .map_err(|_| format!("--dump-on-stall: '{n}' is not a number"))?;
                    if n == 0 {
                        return Err("--dump-on-stall: count must be >= 1".to_string());
                    }
                    args.dump_on_stall = Some(n);
                }
                "--system" => args.system = true,
                "--kernel" => args.kernel = true,
                "--parallel" => args.parallel = true,
                "--jit" => args.jit = true,
                "--jit-diff" => args.jit_diff = true,
                "--smp" => {
                    i += 1;
                    let n = argv.get(i).ok_or("--smp needs a hart count")?;
                    let n = n
                        .parse::<usize>()
                        .map_err(|_| format!("--smp: '{n}' is not a number"))?;
                    if !(1..=16).contains(&n) {
                        return Err("--smp: hart count must be 1..=16".to_string());
                    }
                    args.smp = n;
                    args.smp_explicit = true;
                }
                "--ram-mb" => {
                    i += 1;
                    let n = argv.get(i).ok_or("--ram-mb needs a size in MiB")?;
                    let n = n
                        .parse::<u64>()
                        .map_err(|_| format!("--ram-mb: '{n}' is not a number"))?;
                    if !(16..=65536).contains(&n) {
                        return Err("--ram-mb: size must be 16..=65536 MiB".to_string());
                    }
                    args.ram_mb = Some(n);
                    args.ram_mb_explicit = true;
                }
                "--initrd" => {
                    i += 1;
                    let f = argv.get(i).ok_or("--initrd needs a file")?;
                    args.initrd = Some(f.clone());
                }
                "--disk" => {
                    i += 1;
                    let f = argv.get(i).ok_or("--disk needs a file")?;
                    args.disk = Some(f.clone());
                }
                "--net-mac" => {
                    i += 1;
                    let m = argv.get(i).ok_or("--net-mac needs a MAC address")?;
                    args.net_mac = Some(
                        parse_mac(m).ok_or(format!("--net-mac: '{m}' is not AA:BB:CC:DD:EE:FF"))?,
                    );
                }
                "--net-backend" => {
                    i += 1;
                    let b = argv.get(i).ok_or("--net-backend needs a backend")?;
                    args.net_backend = Some(
                        rv_devices::NetBackend::parse(b)
                            .ok_or(format!("--net-backend: '{b}' is not gateway or loopback"))?,
                    );
                }
                "--dtb-isa-profile" => {
                    i += 1;
                    let p = argv.get(i).ok_or("--dtb-isa-profile needs a profile")?;
                    args.dtb_isa_profile = Some(rv_devices::dtb::IsaProfile::parse(p).ok_or(
                        format!("--dtb-isa-profile: '{p}' is not full, no-vb or qemu-virt"),
                    )?);
                }
                "--sound-backend" => {
                    i += 1;
                    let b = argv.get(i).ok_or("--sound-backend needs a backend")?;
                    args.sound_backend = Some(
                        rv_devices::SoundBackend::parse(b)
                            .ok_or(format!("--sound-backend: '{b}' is not sink or wav:<path>"))?,
                    );
                }
                "--bootargs" => {
                    i += 1;
                    let b = argv.get(i).ok_or("--bootargs needs arguments")?;
                    args.bootargs = Some(b.clone());
                }
                "--gdb-port" => {
                    i += 1;
                    let p = argv.get(i).ok_or("--gdb-port needs a port number")?;
                    let p = p
                        .parse::<u16>()
                        .map_err(|_| format!("--gdb-port: '{p}' is not a port number"))?;
                    args.gdb_port = Some(p);
                }
                "--snapshot-at" => {
                    i += 1;
                    let n = argv.get(i).ok_or("--snapshot-at needs a count")?;
                    args.snapshot_at = Some(
                        n.parse::<u64>()
                            .map_err(|_| format!("--snapshot-at: '{n}' is not a number"))?,
                    );
                }
                "--snapshot-save" => {
                    i += 1;
                    let f = argv.get(i).ok_or("--snapshot-save needs a file")?;
                    args.snapshot_save = Some(f.clone());
                }
                "--snapshot-load" => {
                    i += 1;
                    let f = argv.get(i).ok_or("--snapshot-load needs a file")?;
                    args.snapshot_load = Some(f.clone());
                }
                "--tohost" => {
                    i += 1;
                    let s = argv.get(i).ok_or("--tohost needs an address")?;
                    let addr = u64::from_str_radix(s.strip_prefix("0x").unwrap_or(s), 16)
                        .map_err(|_| format!("--tohost: '{s}' is not a hex address"))?;
                    args.tohost = Some(addr);
                }
                "--sig-dump" => {
                    i += 1;
                    let s = argv.get(i).ok_or("--sig-dump needs BEGIN,END,FILE")?;
                    let mut parts = s.splitn(3, ',');
                    let hex = |p: Option<&str>| -> Result<u64, String> {
                        let p = p.ok_or("--sig-dump needs BEGIN,END,FILE")?;
                        u64::from_str_radix(p.strip_prefix("0x").unwrap_or(p), 16)
                            .map_err(|_| format!("--sig-dump: '{p}' is not a hex address"))
                    };
                    let begin = hex(parts.next())?;
                    let end = hex(parts.next())?;
                    let file = parts
                        .next()
                        .ok_or("--sig-dump needs BEGIN,END,FILE")?
                        .to_string();
                    if end <= begin {
                        return Err("--sig-dump: END must be greater than BEGIN".to_string());
                    }
                    args.sig_dump = Some((begin, end, file));
                }
                "--help" => {
                    println!("{USAGE}");
                    std::process::exit(0);
                }
                "--version" => args.version = true,
                "--max-instructions" => {
                    i += 1;
                    let n = argv.get(i).ok_or("--max-instructions needs a number")?;
                    args.max_instructions = n
                        .parse::<u64>()
                        .map_err(|_| format!("--max-instructions: '{n}' is not a number"))?;
                }
                "--env" => {
                    i += 1;
                    let kv = argv.get(i).ok_or("--env needs KEY=VAL")?;
                    if !kv.contains('=') {
                        return Err(format!("--env: '{kv}' is not KEY=VAL"));
                    }
                    args.env.push(kv.clone());
                }
                "--expect-stdout" => {
                    i += 1;
                    let f = argv.get(i).ok_or("--expect-stdout needs a file")?;
                    args.expect_stdout = Some(f.clone());
                }
                "--expect-stderr" => {
                    i += 1;
                    let f = argv.get(i).ok_or("--expect-stderr needs a file")?;
                    args.expect_stderr = Some(f.clone());
                }
                "--expect-exit" => {
                    i += 1;
                    let n = argv.get(i).ok_or("--expect-exit needs a code")?;
                    let code: i32 = n
                        .parse()
                        .map_err(|_| format!("--expect-exit: '{n}' is not a number"))?;
                    if !(0..=255).contains(&code) {
                        return Err("--expect-exit needs a code in 0..=255".into());
                    }
                    args.expect_exit = Some(code);
                }
                other => return Err(format!("unknown option: {other}")),
            }
            i += 1;
            continue;
        }
        if args.program.is_empty() && !seen_dashdash && a == "-h" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        if args.program.is_empty() {
            args.program = a.clone();
        } else {
            args.guest_args.push(a.clone());
        }
        i += 1;
    }
    // --version prints the versions and exits 0, whatever else
    // was given: it must not fail on a missing program or on
    // flags that only make sense with a program.
    if args.version {
        return Ok(args);
    }
    if args.program.is_empty() && args.snapshot_load.is_none() {
        return Err("no program given".to_string());
    }
    if args.system && args.kernel {
        return Err("--system and --kernel are mutually exclusive".to_string());
    }
    if args.jit && !args.system && !args.kernel && args.snapshot_load.is_none() {
        return Err("--jit needs --system or --kernel".to_string());
    }
    if args.jit_diff && !args.system && !args.kernel && args.snapshot_load.is_none() {
        return Err("--jit-diff needs --system or --kernel".to_string());
    }
    if args.jit_diff && args.trace {
        return Err(
            "--jit-diff cannot be used with --trace (tracing forces exact interpreter stepping)"
                .to_string(),
        );
    }
    if args.jit_diff && args.gdb_port.is_some() {
        return Err(
            "--jit-diff cannot be used with --gdb-port (the stub forces exact stepping)"
                .to_string(),
        );
    }
    if args.jit_diff && !rv_core::jit_backend_available() {
        return Err(
            "--jit-diff needs the Linux x86-64 JIT backend, which is unavailable on this host"
                .to_string(),
        );
    }
    if args.gdb_port.is_some() && !args.system && !args.kernel && args.snapshot_load.is_none() {
        return Err("--gdb-port needs --system or --kernel".to_string());
    }
    if args.snapshot_at.is_some() != args.snapshot_save.is_some() {
        return Err("--snapshot-at and --snapshot-save go together".to_string());
    }
    if args.snapshot_at.is_some() && args.snapshot_load.is_some() {
        return Err("--snapshot-at and --snapshot-load are mutually exclusive".to_string());
    }
    if args.snapshot_at.is_some() && !args.system && !args.kernel {
        return Err("--snapshot-at needs --system or --kernel".to_string());
    }
    if args.snapshot_at.is_some() && args.gdb_port.is_some() {
        return Err(
            "--snapshot-at cannot be used with --gdb-port (the stub drives stepping)".to_string(),
        );
    }
    if args.snapshot_at.is_some() && args.parallel {
        return Err(
            "--snapshot-at cannot be used with --parallel (snapshots need sequential mode)"
                .to_string(),
        );
    }
    if args.snapshot_load.is_some()
        && (args.system || args.kernel || args.initrd.is_some() || args.bootargs.is_some())
    {
        return Err(
            "--snapshot-load restores a snapshot instead of booting: it does not take --system, --kernel, --initrd or --bootargs"
                .to_string(),
        );
    }
    if args.snapshot_load.is_some() && (args.net_mac.is_some() || args.net_backend.is_some()) {
        return Err(
            "--snapshot-load restores a snapshot instead of booting: it does not take --net-mac or --net-backend (the snapshot carries the MAC and backend)"
                .to_string(),
        );
    }
    if args.snapshot_load.is_some() && args.sound_backend.is_some() {
        return Err(
            "--snapshot-load restores a snapshot instead of booting: it does not take --sound-backend (the snapshot carries the backend)"
                .to_string(),
        );
    }
    if args.tohost.is_some() && !args.system && !args.kernel {
        return Err("--tohost needs --system or --kernel".to_string());
    }
    if args.tohost.is_some() && args.parallel {
        return Err(
            "--tohost cannot be used with --parallel (tohost needs sequential mode)".to_string(),
        );
    }
    if args.tohost.is_some() && args.gdb_port.is_some() {
        return Err("--tohost cannot be used with --gdb-port".to_string());
    }
    if args.tohost.is_some() && args.snapshot_at.is_some() {
        return Err("--tohost cannot be used with --snapshot-at".to_string());
    }
    if args.sig_dump.is_some() && !args.system && !args.kernel {
        return Err("--sig-dump needs --system or --kernel".to_string());
    }
    if args.dump_on_stall.is_some() && !(args.system || args.kernel) {
        return Err(
            "--dump-on-stall is system mode only (--system/--kernel; not --snapshot-load)"
                .to_string(),
        );
    }
    if args.dump_on_stall.is_some() && args.parallel {
        return Err("--dump-on-stall needs the sequential runner (drop --parallel)".to_string());
    }
    if args.dump_on_stall.is_some() && args.gdb_port.is_some() {
        return Err(
            "--dump-on-stall cannot be used with --gdb-port (the stub drives stepping)".to_string(),
        );
    }
    if args.dump_on_stall.is_some() && (args.jit || args.jit_diff) {
        return Err(
            "--dump-on-stall cannot be used with --jit/--jit-diff (stepping granularity differs)"
                .to_string(),
        );
    }
    Ok(args)
}

/// Read a differential-mode expectation file; an unreadable
/// file is a usage error (exit code), never a guest result.
fn read_expect(path: &str) -> Result<Vec<u8>, ExitCode> {
    match std::fs::read(path) {
        Ok(b) => Ok(b),
        Err(e) => {
            eprintln!("rv64-emu: cannot read expectation file {path}: {e}");
            Err(ExitCode::from(2))
        }
    }
}

/// Print a clear diff for one stream: first differing byte, the
/// line it is on, and the expected vs actual line text (lossy,
/// truncated).
fn print_stream_diff(label: &str, expected: &[u8], actual: &[u8]) {
    eprintln!(
        "rv64-emu: {label} mismatch: expected {} bytes, got {} bytes",
        expected.len(),
        actual.len()
    );
    let common = expected.len().min(actual.len());
    match expected.iter().zip(actual.iter()).position(|(a, b)| a != b) {
        Some(i) => {
            let line = expected[..i].iter().filter(|&&b| b == b'\n').count() + 1;
            eprintln!(
                "rv64-emu: first difference at byte {i} (line {line}): expected {:#04x}, got {:#04x}",
                expected[i], actual[i]
            );
            let line_start = expected[..i]
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(0, |p| p + 1);
            let line_end = |buf: &[u8]| -> usize {
                buf[line_start..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(buf.len(), |p| line_start + p)
            };
            let trunc = |s: &str| -> String {
                if s.len() > 120 {
                    format!("{}...", &s[..120])
                } else {
                    s.to_string()
                }
            };
            eprintln!(
                "rv64-emu:   expected line {line}: {:?}",
                trunc(&String::from_utf8_lossy(
                    &expected[line_start..line_end(expected)]
                ))
            );
            eprintln!(
                "rv64-emu:   actual   line {line}: {:?}",
                trunc(&String::from_utf8_lossy(
                    &actual[line_start..line_end(actual)]
                ))
            );
        }
        None => {
            if expected.len() != actual.len() {
                eprintln!(
                    "rv64-emu: one side is a prefix of the other (common prefix {common} bytes)"
                );
            }
        }
    }
}

/// Differential mode verdict: 0 when every expectation matches,
/// 3 when any mismatches. A guest that did not exit normally can
/// never satisfy an expectation.
fn differential_exit(
    args: &Args,
    emu: &UserEmulator,
    result: &rv_linux_user::RunResult,
    expected_out: Option<&[u8]>,
    expected_err: Option<&[u8]>,
) -> ExitCode {
    let mut ok = true;
    match result.outcome {
        RunOutcome::Exited(code) => {
            if let Some(exp) = args.expect_exit {
                if code != exp {
                    eprintln!("rv64-emu: exit code mismatch: expected {exp}, got {code}");
                    ok = false;
                }
            }
        }
        RunOutcome::Trapped(ref trap) => {
            eprintln!(
                "rv64-emu: guest trapped: {:?} (tval {:#x}) at pc {:#x} after {} steps; expectations cannot be satisfied",
                trap.kind, trap.tval, emu.cpu.pc, result.steps
            );
            ok = false;
        }
        RunOutcome::Ebreak => {
            eprintln!(
                "rv64-emu: guest hit EBREAK at pc {:#x} after {} steps; expectations cannot be satisfied",
                emu.cpu.pc, result.steps
            );
            ok = false;
        }
        RunOutcome::MaxSteps => {
            eprintln!(
                "rv64-emu: step budget exhausted ({} instructions) at pc {:#x}; expectations cannot be satisfied",
                result.steps, emu.cpu.pc
            );
            ok = false;
        }
    }
    if let Some(exp) = expected_out {
        if emu.captured_stdout() != exp {
            print_stream_diff("stdout", exp, emu.captured_stdout());
            ok = false;
        }
    }
    if let Some(exp) = expected_err {
        if emu.captured_stderr() != exp {
            print_stream_diff("stderr", exp, emu.captured_stderr());
            ok = false;
        }
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    }
}

/// Spawn the host-stdin reader thread (shared by the boot and
/// restore paths): it blocks on stdin and forwards bytes over a
/// channel; the emulator's drain thread forwards each byte to the
/// guest UART as it arrives. When stdin is a pipe that ends (or
/// /dev/null), the thread exits at EOF and the guest runs headless
/// exactly as before.
fn spawn_stdin_channel() -> std::sync::mpsc::Receiver<u8> {
    let (stdin_tx, stdin_rx) = std::sync::mpsc::channel::<u8>();
    std::thread::spawn(move || {
        use std::io::Read;
        let mut stdin = std::io::stdin().lock();
        let mut buf = [0u8; 256];
        loop {
            match stdin.read(&mut buf) {
                Ok(0) => break, // EOF
                Ok(n) => {
                    for &b in &buf[..n] {
                        if stdin_tx.send(b).is_err() {
                            return;
                        }
                    }
                }
                Err(_) => break,
            }
        }
    });
    stdin_rx
}

/// Read a disk image file for virtio-blk (slot 0), or `None`
/// when no `--disk` was given. A read failure is exit 1.
fn read_disk(path: &str) -> Result<Vec<u8>, ExitCode> {
    match std::fs::read(path) {
        Ok(image) => Ok(image),
        Err(e) => {
            eprintln!("rv64-emu: cannot read disk {path}: {e}");
            Err(ExitCode::from(1))
        }
    }
}

/// Shared tail of a system run (boot or restore): print `--stats`
/// when asked, report the outcome. Exit code: the guest's halt
/// code (EBREAK convention), 124 on an exhausted step budget, 0
/// on a snapshot checkpoint, 1 on a guest failure or load error.
fn finish_system_run(
    args: &Args,
    emu: &SystemEmulator,
    result: rv_devices::SystemRunResult,
) -> ExitCode {
    if args.stats {
        let s = emu.perf_stats();
        eprintln!(
            "rv64-emu: stats instret={} decode_calls={} translate_calls={} translate_walks={} jit_compiled={} jit_hits={} jit_blocks_run={} jit_instrs_run={} jit_fallbacks={} jit_diff_checked={} (translate/instr {:.2}, decode/instr {:.2}, walk/instr {:.2})",
            s.instret,
            s.decode_calls,
            s.translate_calls,
            s.translate_walks,
            s.jit_compiled,
            s.jit_hits,
            s.jit_blocks_run,
            s.jit_instrs_run,
            s.jit_fallbacks,
            s.jit_diff_checked,
            s.translate_calls as f64 / s.instret.max(1) as f64,
            s.decode_calls as f64 / s.instret.max(1) as f64,
            s.translate_walks as f64 / s.instret.max(1) as f64,
        );
    }
    // Multi-hart runs report every hart's pc (a single pc hides
    // which hart failed); single-hart runs keep the old format.
    let multi = emu.hart_count() > 1;
    let pcs = if multi {
        format!("hart pcs {:?}", emu.hart_pcs())
    } else {
        format!("pc {:#x}", emu.cpu.pc)
    };
    let dump = |emu: &SystemEmulator| {
        if multi {
            emu.dump_all_regs();
        } else {
            emu.dump_regs();
        }
    };
    let code = match result.outcome {
        SystemOutcome::Halted(code) => {
            if args.dump_regs {
                dump(emu);
            }
            ExitCode::from(code as u8)
        }
        SystemOutcome::MaxSteps => {
            eprintln!(
                "rv64-emu: step budget exhausted ({} instructions) at {pcs}",
                result.steps
            );
            if args.dump_regs {
                dump(emu);
            }
            ExitCode::from(124)
        }
        SystemOutcome::Snapshotted => {
            eprintln!(
                "rv64-emu: snapshot saved after {} instructions",
                result.steps
            );
            ExitCode::SUCCESS
        }
        SystemOutcome::Tohost(value) => {
            // riscv-tests protocol: 1 = pass, (n << 1) | 1 =
            // test n failed. Anything else is a malformed
            // result word, not a pass. The test's trap handler
            // also writes TESTNUM | 1337 (0x539) for an unhandled
            // exception — that is not a test number, so report
            // the raw value instead of decoding a bogus one.
            // (A genuine failure of test 668 would write the
            // same word, 1337 — the protocol cannot tell them
            // apart, and riscv-tests number their cases well
            // below 668.)
            if value == 1 {
                eprintln!("rv64-emu: tohost pass after {} instructions", result.steps);
                ExitCode::SUCCESS
            } else if value & 0x539 == 0x539 {
                eprintln!(
                    "rv64-emu: tohost fail: unhandled exception in the test (tohost {value:#x}) after {} instructions",
                    result.steps
                );
                ExitCode::from(1)
            } else if value & 1 == 1 {
                eprintln!(
                    "rv64-emu: tohost fail: riscv-test {} failed after {} instructions",
                    value >> 1,
                    result.steps
                );
                ExitCode::from(1)
            } else {
                eprintln!(
                    "rv64-emu: tohost: unexpected value {value:#x} after {} instructions",
                    result.steps
                );
                ExitCode::from(1)
            }
        }
        SystemOutcome::PoweredOff => {
            eprintln!(
                "rv64-emu: guest powered off (SBI SRST shutdown) after {} instructions",
                result.steps
            );
            ExitCode::SUCCESS
        }
        SystemOutcome::Reboot { cold } => {
            // The boot path reloads and reruns, so this arm is
            // the restore path (no boot image to reload) and
            // the GDB path: report plainly, never fake a reboot
            // by restoring the snapshot again.
            eprintln!(
                "rv64-emu: guest requested a {} reboot after {} instructions; \
                 no boot image to reload in this mode, exiting",
                if cold { "cold" } else { "warm" },
                result.steps
            );
            ExitCode::SUCCESS
        }
        SystemOutcome::Suspended => {
            // The run loop parks and wakes, so this arm is the
            // GDB path: the stub session ended on a sleeping
            // guest.
            eprintln!(
                "rv64-emu: guest suspended to RAM (SBI SUSP) after {} instructions",
                result.steps
            );
            ExitCode::SUCCESS
        }
        SystemOutcome::Failed(msg) => {
            eprintln!(
                "rv64-emu: guest failed: {msg} at {pcs} after {} steps",
                result.steps
            );
            if args.dump_regs {
                dump(emu);
            }
            ExitCode::from(1)
        }
        SystemOutcome::JitDiffDiverged(report) => {
            eprintln!("rv64-emu: {report}");
            eprintln!(
                "rv64-emu: guest stopped at the divergent instruction (not committed) after {} steps; checked {} native instructions",
                result.steps,
                emu.perf_stats().jit_diff_checked
            );
            if args.dump_regs {
                dump(emu);
            }
            // 70 (EX_SOFTWARE): an emulator bug, distinct
            // from a guest failure (1) or usage error (2).
            ExitCode::from(70)
        }
    };
    // --sig-dump: the RISCOF/ACT signature region, written after
    // the run ends whatever the outcome was. A failed dump exits
    // 1 — without the signature the harness cannot use the run.
    if let Some((begin, end, file)) = &args.sig_dump {
        let len = (*end - *begin) as usize;
        match emu.ram_snapshot(*begin, len) {
            Some(bytes) => match std::fs::write(file, &bytes) {
                Ok(()) => eprintln!(
                    "rv64-emu: sig-dump wrote {len} bytes [{begin:#x}, {end:#x}) to {file}"
                ),
                Err(e) => {
                    eprintln!("rv64-emu: sig-dump: cannot write {file}: {e}");
                    return ExitCode::from(1);
                }
            },
            None => {
                eprintln!("rv64-emu: sig-dump: range [{begin:#x}, {end:#x}) is outside RAM");
                return ExitCode::from(1);
            }
        }
    }
    code
}

/// Run a system guest through its power transitions: SBI
/// SUSP parks the run until a wake source fires (the timer
/// deadline, advanced here in real time, or stdin input
/// arriving through the UART drain thread), then resumes
/// where it left off; SBI SRST reboot reloads the boot image
/// through `reload` and runs again (`None` on the restore
/// path, where there is no boot image — the reboot outcome
/// then reaches `finish_system_run` and is reported, never
/// faked). The step budget spans the whole sequence.
type ReloadFn<'a> = &'a dyn Fn(&mut SystemEmulator) -> Result<(), String>;

/// Run a system guest through its power lifecycle:
/// suspend parks until a wake source fires, reboot
/// reloads the boot image, shutdown/finish returns.
/// The step budget spans the whole sequence.
fn run_with_power(
    emu: &mut SystemEmulator,
    opts: SystemRunOptions,
    reload: Option<ReloadFn<'_>>,
) -> rv_devices::SystemRunResult {
    let mut remaining = opts.max_steps;
    let mut total_steps = 0u64;
    loop {
        let result = emu.run(SystemRunOptions {
            max_steps: remaining,
            trace: opts.trace,
        });
        total_steps += result.steps;
        remaining = remaining.saturating_sub(result.steps);
        match result.outcome {
            SystemOutcome::Suspended => {
                eprintln!("rv64-emu: guest suspended to RAM (SBI SUSP); waiting for a wake source");
                loop {
                    if let Some(source) = emu.poll_wake() {
                        eprintln!("rv64-emu: guest woke ({})", source.label());
                        break;
                    }
                    emu.advance_time(10_000);
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                if remaining == 0 {
                    return rv_devices::SystemRunResult {
                        outcome: SystemOutcome::MaxSteps,
                        steps: total_steps,
                    };
                }
            }
            SystemOutcome::Reboot { cold } => match reload {
                Some(reload) => {
                    eprintln!(
                        "rv64-emu: guest requested a {} reboot (SBI SRST); reloading",
                        if cold { "cold" } else { "warm" }
                    );
                    if let Err(e) = reload(emu) {
                        return rv_devices::SystemRunResult {
                            outcome: SystemOutcome::Failed(format!("reboot reload failed: {e}")),
                            steps: total_steps,
                        };
                    }
                    if remaining == 0 {
                        return rv_devices::SystemRunResult {
                            outcome: SystemOutcome::MaxSteps,
                            steps: total_steps,
                        };
                    }
                }
                None => {
                    return rv_devices::SystemRunResult {
                        outcome: result.outcome,
                        steps: total_steps,
                    };
                }
            },
            outcome => {
                return rv_devices::SystemRunResult {
                    outcome,
                    steps: total_steps,
                };
            }
        }
    }
}

/// System mode, restore path (`--snapshot-load`): rebuild the
/// machine from a snapshot file instead of booting a kernel.
/// The snapshot's hart count and RAM size size the emulator
/// (`--smp` / `--ram-mb` must agree when given explicitly);
/// the disk image the snapshot was taken with must be loaded
/// first with `--disk`.
fn run_system_restore(args: &Args, path: &str) -> ExitCode {
    let snap_bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("rv64-emu: cannot read snapshot {path}: {e}");
            return ExitCode::from(1);
        }
    };
    let header = match rv_devices::snapshot::peek_header(&snap_bytes) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("rv64-emu: cannot load snapshot {path}: {e}");
            return ExitCode::from(1);
        }
    };
    if args.smp_explicit && args.smp != header.harts {
        eprintln!(
            "rv64-emu: --smp {} does not match the snapshot's {} harts",
            args.smp, header.harts
        );
        return ExitCode::from(2);
    }
    // The snapshot's RAM size sizes the emulator, unless
    // --ram-mb was given explicitly (then it must agree, like
    // --smp); a size mismatch fails at restore, so sizing here
    // is what makes restores at non-default sizes work.
    let ram_bytes = match args.ram_mb {
        Some(mb) if args.ram_mb_explicit => {
            let bytes = mb * 1024 * 1024;
            if bytes != header.ram_size {
                eprintln!(
                    "rv64-emu: --ram-mb {mb} does not match the snapshot's {} MiB of RAM",
                    header.ram_size / (1024 * 1024)
                );
                return ExitCode::from(2);
            }
            bytes
        }
        _ => header.ram_size,
    };
    let mut emu = SystemEmulator::with_harts(ram_bytes, header.harts);
    if let Some(disk) = &args.disk {
        match read_disk(disk) {
            Ok(image) => emu.load_disk(image),
            Err(code) => return code,
        }
    }
    emu.set_stdin_receiver(spawn_stdin_channel());
    match emu.restore_snapshot_bytes(&snap_bytes, args.disk.as_deref()) {
        Ok(info) => eprintln!(
            "rv64-emu: restored snapshot: {} harts, {} bytes of RAM, {} instructions at save{}",
            info.harts,
            info.ram_size,
            info.steps_at_save,
            info.disk_path
                .as_deref()
                .map_or(String::new(), |p| format!(", disk {p}"))
        ),
        Err(e) => {
            eprintln!("rv64-emu: cannot restore snapshot {path}: {e}");
            return ExitCode::from(1);
        }
    }
    emu.set_uart_echo(true);
    emu.set_console_echo(true);
    if args.parallel {
        emu.set_parallel(true);
    }
    if args.jit_diff {
        emu.set_engine(rv_devices::ExecutionEngine::JitDiff);
    } else if args.jit {
        emu.set_jit(true);
    }
    let opts = SystemRunOptions {
        max_steps: args.max_instructions,
        trace: args.trace,
    };
    let result = match args.gdb_port {
        // The stub starts detached and re-listens fresh: the
        // snapshot carries no GDB state (see snapshot.rs).
        Some(port) => emu.run_gdb(opts, port),
        // Suspend/wake works from a restore; reboot cannot
        // (no boot image), and is reported as such.
        None => run_with_power(&mut emu, opts, None),
    };
    finish_system_run(args, &emu, result)
}

/// System mode: boot a bare-metal ELF (`--system`) or a Linux
/// kernel (`--kernel`) on the full machine. Guest UART output goes
/// to this process's stdout. Exit code: the guest's halt code
/// (EBREAK convention), 124 on an exhausted step budget, 1 on a
/// guest failure or load error.
fn run_system(args: &Args, bytes: &[u8]) -> ExitCode {
    if let Some(path) = &args.snapshot_load {
        return run_system_restore(args, path);
    }
    let mut emu = SystemEmulator::with_harts(
        args.ram_mb.unwrap_or(RAM_SIZE_DEFAULT / (1024 * 1024)) * 1024 * 1024,
        args.smp,
    );
    // Disk image for virtio-blk (slot 0), if one was given.
    if let Some(path) = &args.disk {
        match read_disk(path) {
            Ok(image) => emu.load_disk(image),
            Err(code) => return code,
        }
        emu.set_disk_path(path.clone());
    }
    // virtio-net (slot 3) is always present; these only change
    // its MAC / backend, before the guest reads them.
    if let Some(mac) = args.net_mac {
        emu.set_net_mac(mac);
    }
    if let Some(backend) = args.net_backend {
        emu.set_net_backend(backend);
    }
    if let Some(profile) = args.dtb_isa_profile {
        emu.set_isa_profile(profile);
    }
    // virtio-snd (slot 5) is always present; this only changes
    // its backend, before the guest runs.
    if let Some(ref backend) = args.sound_backend {
        emu.set_sound_backend(backend.clone());
    }
    emu.set_stdin_receiver(spawn_stdin_channel());
    // The boot image load is a closure so an SBI SRST reboot
    // reloads exactly what booted: same ELF/kernel, initrd and
    // bootargs, disk and device backends untouched (they live
    // in the devices, not the load). RAM is rewritten where
    // the image loads; it is not power-cycle zeroed, for cold
    // or warm reboot alike.
    let initrd: Option<Vec<u8>> = if args.system {
        None
    } else {
        match &args.initrd {
            Some(path) => match std::fs::read(path) {
                Ok(b) => Some(b),
                Err(e) => {
                    eprintln!("rv64-emu: cannot read initrd {path}: {e}");
                    return ExitCode::from(1);
                }
            },
            None => None,
        }
    };
    // CLI default stays `console=ttyS0` only, unlike the GUI
    // default (which adds `console=hvc0` to light up both
    // its Serial and Console panes): here both devices echo
    // to the same host stdout, so naming both would print
    // every kernel message twice, and host stdin feeds the
    // UART only — with `hvc0` last, `/dev/console` (and the
    // login on it) would wait for input the CLI never sends
    // there. Earlycon is different and IS included, as in
    // the GUI default: it writes to the same UART the CLI
    // already echoes, so an early panic is visible on
    // stdout instead of nowhere; the only cost is the
    // earliest lines printing twice (once via earlycon,
    // once replayed when the `ttyS0` console registers),
    // which is normal Linux earlycon behaviour. The
    // explicit MMIO form is required — the DTB `chosen`
    // node has no `stdout-path` for bare `earlycon` to
    // self-configure from. `--bootargs` overrides as always.
    let bootargs = args
        .bootargs
        .clone()
        .unwrap_or_else(|| "earlycon=uart8250,mmio,0x10000000 console=ttyS0".to_string());
    let system = args.system;
    let load_boot = |emu: &mut SystemEmulator| -> Result<(), String> {
        if system {
            emu.load_elf(bytes).map(|_| ()).map_err(|e| e.to_string())
        } else {
            emu.load_linux_kernel(bytes, initrd.as_deref(), &bootargs)
                .map(|_| ())
                .map_err(|e| e.to_string())
        }
    };
    if let Err(e) = load_boot(&mut emu) {
        if args.system {
            eprintln!("rv64-emu: cannot load {}: {e}", args.program);
        } else {
            eprintln!("rv64-emu: cannot load kernel {}: {e}", args.program);
        }
        return ExitCode::from(1);
    }
    emu.set_uart_echo(true);
    emu.set_console_echo(true);
    emu.set_dump_on_stall(args.dump_on_stall);
    if args.parallel {
        emu.set_parallel(true);
    }
    if args.jit_diff {
        emu.set_engine(rv_devices::ExecutionEngine::JitDiff);
    } else if args.jit {
        emu.set_jit(true);
    }
    if let (Some(at), Some(save)) = (args.snapshot_at, &args.snapshot_save) {
        emu.set_snapshot_checkpoint(at, save.clone());
    }
    if let Some(addr) = args.tohost {
        if let Err(e) = emu.set_tohost(addr) {
            eprintln!("rv64-emu: {e}");
            return ExitCode::from(2);
        }
    }
    let opts = SystemRunOptions {
        max_steps: args.max_instructions,
        trace: args.trace,
    };
    let result = match args.gdb_port {
        Some(port) => emu.run_gdb(opts, port),
        None => run_with_power(&mut emu, opts, Some(&load_boot)),
    };
    finish_system_run(args, &emu, result)
}

/// Entry point: parse arguments, dispatch to the user-mode
/// or system-mode runner, and map the guest outcome onto
/// this process's exit code.
fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("rv64-emu: {e}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    if args.version {
        print!("{}", rv_core::version_report());
        return ExitCode::SUCCESS;
    }

    // A snapshot restore needs no program file (there is no
    // kernel to load); every other mode reads it up front.
    let bytes = if args.snapshot_load.is_some() {
        Vec::new()
    } else {
        match std::fs::read(&args.program) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("rv64-emu: cannot read {}: {e}", args.program);
                return ExitCode::from(1);
            }
        }
    };

    // Differential mode: read the expected outputs up front so a
    // missing file is a usage error (exit 2), not a guest failure.
    let differential =
        args.expect_stdout.is_some() || args.expect_stderr.is_some() || args.expect_exit.is_some();
    let expected_out = match &args.expect_stdout {
        Some(f) => match read_expect(f) {
            Ok(b) => Some(b),
            Err(code) => return code,
        },
        None => None,
    };
    let expected_err = match &args.expect_stderr {
        Some(f) => match read_expect(f) {
            Ok(b) => Some(b),
            Err(code) => return code,
        },
        None => None,
    };

    // System mode branches off here: no user-mode emulator, no
    // differential comparison (the guest's UART is its stdout).
    // A snapshot restore is a system-mode run too (it rebuilds
    // the machine from the file instead of booting a kernel).
    if args.system || args.kernel || args.snapshot_load.is_some() {
        if differential {
            eprintln!("rv64-emu: --expect-* (differential mode) is user-mode only");
            return ExitCode::from(2);
        }
        return run_system(&args, &bytes);
    }

    let mut emu = UserEmulator::new();
    if differential {
        emu.enable_capture();
    }
    let mut guest_argv = vec![args.program.clone()];
    guest_argv.extend(args.guest_args.iter().cloned());
    if let Err(e) = emu.load_elf(&bytes, &guest_argv, &args.env) {
        eprintln!("rv64-emu: cannot load {}: {e}", args.program);
        return ExitCode::from(1);
    }

    let opts = RunOptions {
        max_steps: args.max_instructions,
        trace: args.trace,
    };
    let result = emu.run(opts);
    if differential {
        return differential_exit(
            &args,
            &emu,
            &result,
            expected_out.as_deref(),
            expected_err.as_deref(),
        );
    }
    match result.outcome {
        RunOutcome::Exited(code) => {
            if args.dump_regs {
                emu.dump_regs();
            }
            ExitCode::from(code as u8)
        }
        RunOutcome::Trapped(trap) => {
            eprintln!(
                "rv64-emu: guest trapped: {:?} (tval {:#x}) at pc {:#x} after {} steps",
                trap.kind, trap.tval, emu.cpu.pc, result.steps
            );
            if args.dump_regs {
                emu.dump_regs();
            }
            ExitCode::from(1)
        }
        RunOutcome::Ebreak => {
            eprintln!(
                "rv64-emu: guest hit EBREAK at pc {:#x} after {} steps",
                emu.cpu.pc, result.steps
            );
            if args.dump_regs {
                emu.dump_regs();
            }
            ExitCode::from(1)
        }
        RunOutcome::MaxSteps => {
            eprintln!(
                "rv64-emu: step budget exhausted ({} instructions) at pc {:#x}",
                result.steps, emu.cpu.pc
            );
            if args.dump_regs {
                emu.dump_regs();
            }
            ExitCode::from(124)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Result<Args, String> {
        parse_args(&argv.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn net_options_parse() {
        let args = parse(&[
            "--kernel",
            "--net-mac",
            "52:54:00:aa:bb:cc",
            "--net-backend",
            "loopback",
            "kernel",
        ])
        .unwrap();
        assert_eq!(args.net_mac, Some([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]));
        assert_eq!(args.net_backend, Some(rv_devices::NetBackend::Loopback));
        // Defaults: neither flag set.
        let args = parse(&["--kernel", "kernel"]).unwrap();
        assert_eq!(args.net_mac, None);
        assert_eq!(args.net_backend, None);
        // MAC parsing: uppercase hex ok, short / long / bad hex rejected.
        assert_eq!(
            parse(&["--kernel", "--net-mac", "52:54:00:AA:BB:CC", "kernel"])
                .unwrap()
                .net_mac,
            Some([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc])
        );
        assert!(parse(&["--kernel", "--net-mac", "52:54:00:aa:bb", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--net-mac", "52:54:00:aa:bb:cc:dd", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--net-mac", "52:54:00:aa:bb:zz", "kernel"]).is_err());
        // Backend parsing: gateway ok, anything else rejected.
        assert_eq!(
            parse(&["--kernel", "--net-backend", "gateway", "kernel"])
                .unwrap()
                .net_backend,
            Some(rv_devices::NetBackend::Gateway)
        );
        assert!(parse(&["--kernel", "--net-backend", "tap", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--net-backend"]).is_err());
        // Snapshot restore carries the MAC + backend already.
        assert!(parse(&["--snapshot-load", "s", "--net-mac", "52:54:00:aa:bb:cc"]).is_err());
        assert!(parse(&["--snapshot-load", "s", "--net-backend", "loopback"]).is_err());
    }

    #[test]
    fn sig_dump_option_parses() {
        let args = parse(&[
            "--system",
            "--sig-dump",
            "0x80002000,0x80002010,sig.bin",
            "prog",
        ])
        .unwrap();
        assert_eq!(
            args.sig_dump,
            Some((0x8000_2000, 0x8000_2010, "sig.bin".to_string()))
        );
        // Needs system/kernel mode; END must exceed BEGIN.
        assert!(parse(&["--sig-dump", "0x80002000,0x80002010,sig.bin", "prog"]).is_err());
        assert!(parse(&[
            "--system",
            "--sig-dump",
            "0x80002010,0x80002000,sig.bin",
            "prog"
        ])
        .is_err());
    }

    #[test]
    fn tohost_option_parses() {
        let args = parse(&["--system", "--tohost", "0x80010000", "prog"]).unwrap();
        assert_eq!(args.tohost, Some(0x8001_0000));
        // Plain hex without the 0x prefix is accepted too.
        let args = parse(&["--system", "--tohost", "80010000", "prog"]).unwrap();
        assert_eq!(args.tohost, Some(0x8001_0000));
        // Needs system/kernel mode, and refuses parallel, GDB,
        // and snapshots (sequential-only, like the snapshot
        // checkpoint).
        assert!(parse(&["--tohost", "0x80010000", "prog"]).is_err());
        assert!(parse(&["--system", "--tohost", "0x1", "--parallel", "prog"]).is_err());
        assert!(parse(&["--system", "--tohost", "0x1", "--gdb-port", "1234", "prog"]).is_err());
        assert!(parse(&[
            "--system",
            "--tohost",
            "0x1",
            "--snapshot-at",
            "10",
            "--snapshot-save",
            "s",
            "prog"
        ])
        .is_err());
        assert!(parse(&["--system", "--tohost", "zz", "prog"]).is_err());
        assert!(parse(&["--system", "--tohost"]).is_err());
    }

    #[test]
    fn jit_option_parses_and_needs_system() {
        // --jit is off by default.
        let args = parse(&["--system", "prog"]).unwrap();
        assert!(!args.jit);
        // --jit parses in system mode.
        let args = parse(&["--system", "--jit", "prog"]).unwrap();
        assert!(args.jit);
        // --jit without --system/--kernel is a usage error.
        assert!(matches!(
            parse(&["--jit", "prog"]),
            Err(ref e) if e.contains("--jit needs --system or --kernel")
        ));
    }

    #[test]
    fn jit_diff_option_parses_and_validates() {
        let args = parse(&["--system", "prog"]).unwrap();
        assert!(!args.jit_diff);
        // Needs system/kernel/snapshot-restore.
        assert!(matches!(
            parse(&["--jit-diff", "prog"]),
            Err(ref e) if e.contains("--jit-diff needs --system or --kernel")
        ));
        // Exact-stepping modes are refused, never silently
        // unchecked.
        assert!(matches!(
            parse(&["--system", "--jit-diff", "--trace", "prog"]),
            Err(ref e) if e.contains("cannot be used with --trace")
        ));
        assert!(matches!(
            parse(&["--system", "--jit-diff", "--gdb-port", "1234", "prog"]),
            Err(ref e) if e.contains("cannot be used with --gdb-port")
        ));
        if rv_core::jit_backend_available() {
            let args = parse(&["--kernel", "--jit-diff", "kernel"]).unwrap();
            assert!(args.jit_diff);
            // Snapshot restore is a system run too.
            let args = parse(&["--snapshot-load", "s", "--jit-diff"]).unwrap();
            assert!(args.jit_diff);
            // --jit + --jit-diff: diff wins at engine setup.
            let args = parse(&["--system", "--jit", "--jit-diff", "prog"]).unwrap();
            assert!(args.jit && args.jit_diff);
        } else {
            assert!(matches!(
                parse(&["--system", "--jit-diff", "prog"]),
                Err(ref e) if e.contains("unavailable on this host")
            ));
        }
    }

    #[test]
    fn version_option_parses() {
        // --version needs no program and no other flags.
        let args = parse(&["--version"]).unwrap();
        assert!(args.version);
        assert!(args.program.is_empty());
        // It also parses alongside other flags (main() prints
        // the report and exits 0 before using them).
        let args = parse(&["--kernel", "--version", "kernel"]).unwrap();
        assert!(args.version);
        // The printed report is the single source of truth in
        // rv-core/src/versions.rs: it must state the honest
        // privileged version, not full 1.13.
        let report = rv_core::version_report();
        assert!(report.contains("1.12 core"), "{report}");
        assert!(report.contains("not full privileged 1.13"), "{report}");
        assert!(report.contains("subset only"), "{report}");
    }

    #[test]
    fn snapshot_options_parse() {
        let args = parse(&[
            "--kernel",
            "--snapshot-at",
            "1000000",
            "--snapshot-save",
            "snap.bin",
            "kernel",
        ])
        .unwrap();
        assert_eq!(args.snapshot_at, Some(1_000_000));
        assert_eq!(args.snapshot_save.as_deref(), Some("snap.bin"));
        let args = parse(&["--snapshot-load", "snap.bin"]).unwrap();
        assert_eq!(args.snapshot_load.as_deref(), Some("snap.bin"));
        assert!(args.program.is_empty());
        // --snapshot-at needs --snapshot-save, and vice versa.
        assert!(parse(&["--kernel", "--snapshot-at", "10", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--snapshot-save", "s", "kernel"]).is_err());
        assert!(parse(&[
            "--kernel",
            "--snapshot-at",
            "x",
            "--snapshot-save",
            "s",
            "kernel"
        ])
        .is_err());
        // --snapshot-at and --snapshot-load conflict; --snapshot-at
        // needs system mode and refuses --parallel / --gdb-port.
        assert!(parse(&[
            "--kernel",
            "--snapshot-at",
            "10",
            "--snapshot-save",
            "s",
            "--snapshot-load",
            "s2",
            "kernel"
        ])
        .is_err());
        assert!(parse(&["--snapshot-at", "10", "--snapshot-save", "s", "prog"]).is_err());
        assert!(parse(&[
            "--kernel",
            "--parallel",
            "--snapshot-at",
            "10",
            "--snapshot-save",
            "s",
            "kernel"
        ])
        .is_err());
        assert!(parse(&[
            "--kernel",
            "--gdb-port",
            "1234",
            "--snapshot-at",
            "10",
            "--snapshot-save",
            "s",
            "kernel"
        ])
        .is_err());
        // --snapshot-load takes no boot flags and no program.
        assert!(parse(&["--kernel", "--snapshot-load", "s", "kernel"]).is_err());
        assert!(parse(&["--snapshot-load", "s", "--disk", "d.img"]).is_ok());
        // --gdb-port is fine with --snapshot-load (stub re-listens).
        assert!(parse(&["--snapshot-load", "s", "--gdb-port", "1234"]).is_ok());
    }

    #[test]
    fn disk_option_parses() {
        let args = parse(&["--kernel", "--disk", "disk.img", "kernel"]).unwrap();
        assert!(args.kernel);
        assert_eq!(args.disk.as_deref(), Some("disk.img"));
        assert_eq!(args.program, "kernel");
        let args = parse(&["kernel"]).unwrap();
        assert_eq!(args.disk, None);
        assert!(parse(&["--disk"]).is_err());
        assert!(parse(&["--kernel", "--disk", "disk.img"]).is_err());
    }

    #[test]
    fn gdb_port_option_parses() {
        let args = parse(&["--kernel", "--gdb-port", "1234", "kernel"]).unwrap();
        assert_eq!(args.gdb_port, Some(1234));
        assert_eq!(args.program, "kernel");
        let args = parse(&["kernel"]).unwrap();
        assert_eq!(args.gdb_port, None);
        // Needs --system/--kernel, and a real port number.
        assert!(parse(&["--gdb-port", "1234", "prog"]).is_err());
        assert!(parse(&["--kernel", "--gdb-port", "abc", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--gdb-port", "70000", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--gdb-port"]).is_err());
    }

    #[test]
    fn dump_on_stall_option_parses() {
        let args = parse(&["--kernel", "--dump-on-stall", "1000000", "kernel"]).unwrap();
        assert_eq!(args.dump_on_stall, Some(1_000_000));
        assert_eq!(parse(&["kernel"]).unwrap().dump_on_stall, None);
        // System-mode only, sequential only, count >= 1.
        assert!(parse(&["--dump-on-stall", "10", "prog"]).is_err());
        assert!(parse(&["--kernel", "--parallel", "--dump-on-stall", "10", "k"]).is_err());
        assert!(parse(&["--kernel", "--dump-on-stall", "0", "k"]).is_err());
        assert!(parse(&["--kernel", "--dump-on-stall"]).is_err());
        // Not snapshot-restore, gdb, or JIT either.
        assert!(parse(&["--snapshot-load", "s.bin", "--dump-on-stall", "10"]).is_err());
        assert!(parse(&[
            "--kernel",
            "--gdb-port",
            "1234",
            "--dump-on-stall",
            "10",
            "k"
        ])
        .is_err());
        assert!(parse(&["--kernel", "--jit", "--dump-on-stall", "10", "k"]).is_err());
        assert!(parse(&["--kernel", "--jit-diff", "--dump-on-stall", "10", "k"]).is_err());
    }

    #[test]
    fn smp_option_parses() {
        let args = parse(&["--kernel", "--smp", "4", "kernel"]).unwrap();
        assert_eq!(args.smp, 4);
        assert_eq!(args.program, "kernel");
        // Default is 1 (every existing behaviour unchanged).
        let args = parse(&["kernel"]).unwrap();
        assert_eq!(args.smp, 1);
        // Out of range and non-numeric are usage errors.
        assert!(parse(&["--smp", "0", "kernel"]).is_err());
        assert!(parse(&["--smp", "17", "kernel"]).is_err());
        assert!(parse(&["--smp", "four", "kernel"]).is_err());
        assert!(parse(&["--smp"]).is_err());
        // 16 is the max.
        assert_eq!(parse(&["--smp", "16", "kernel"]).unwrap().smp, 16);
    }

    #[test]
    fn ram_mb_option_parses() {
        let args = parse(&["--kernel", "--ram-mb", "512", "kernel"]).unwrap();
        assert_eq!(args.ram_mb, Some(512));
        assert!(args.ram_mb_explicit);
        assert_eq!(args.program, "kernel");
        // Default is unset (128 MiB at the run site — every
        // existing behaviour unchanged).
        let args = parse(&["kernel"]).unwrap();
        assert_eq!(args.ram_mb, None);
        assert!(!args.ram_mb_explicit);
        // Below the 16 MiB floor, above the 64 GiB ceiling, and
        // non-numeric are usage errors.
        assert!(parse(&["--kernel", "--ram-mb", "0", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--ram-mb", "15", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--ram-mb", "65537", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--ram-mb", "lots", "kernel"]).is_err());
        assert!(parse(&["--kernel", "--ram-mb"]).is_err());
        // The bounds themselves are accepted.
        assert_eq!(
            parse(&["--kernel", "--ram-mb", "16", "kernel"])
                .unwrap()
                .ram_mb,
            Some(16)
        );
        assert_eq!(
            parse(&["--kernel", "--ram-mb", "65536", "kernel"])
                .unwrap()
                .ram_mb,
            Some(65536)
        );
    }
}
